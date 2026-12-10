//! Bounded parallel prefetch and LRU cache for canvas raster assets.

use anyhow::Result;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::constants::PREFETCH_CONCURRENCY;
use crate::decode::PreparedImage;
use crate::source::decode_data_uri;
use crate::{AssetEntry, AssetStore};

fn bounded_jobs<J: Sync, T: Send>(
    jobs: &[J],
    concurrency: usize,
    load: impl Fn(&J) -> T + Sync,
) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let workers = concurrency.max(1).min(jobs.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(job) = jobs.get(index) else { break };
                        out.push((index, load(job)));
                    }
                    out
                })
            })
            .collect();
        let mut ordered: Vec<_> = handles
            .into_iter()
            .flat_map(|h| h.join().expect("prefetch worker panicked"))
            .collect();
        ordered.sort_unstable_by_key(|(index, _)| *index);
        ordered.into_iter().map(|(_, result)| result).collect()
    })
}

/// Load canvas raster sources with the renderer's colour decoder, sharing the
/// ordinary asset preparation cache, concurrency and store.
pub fn prefetch_canvas_rasters(
    requests: &BTreeSet<String>,
    source: impl Fn(&str) -> (&str, bool, bool) + Sync,
    published: impl Fn(&str, bool, bool) -> Result<Option<PreparedImage>> + Sync,
    read: impl Fn(&str) -> Result<Vec<u8>> + Sync,
    decode: impl Fn(&str, &[u8], bool, bool) -> Result<PreparedImage> + Sync,
) -> Result<AssetStore> {
    let keys: Vec<_> = requests.iter().collect();
    let results = bounded_jobs(&keys, PREFETCH_CONCURRENCY, |&key| {
        let (src, natural, srgb) = source(key);
        if let Some(image) = published(src, natural, srgb)? {
            return Ok((key, image));
        }
        let bytes = if src.starts_with("data:") {
            decode_data_uri(src)?.1
        } else {
            read(src)?
        };
        let limit = crate::constants::live_max_texture_dimension();
        let mode = if srgb {
            RasterColor::Srgb(limit)
        } else {
            RasterColor::Described(limit)
        };
        cached_raster(&bytes, natural, mode, || decode(src, &bytes, natural, srgb))
            .map(|image| (key, image))
    });
    let mut store = AssetStore::default();
    for result in results {
        let (key, image) = result?;
        store.insert(key.clone(), AssetEntry::Loaded(Arc::new(image)));
    }
    Ok(store)
}

/// Bytes of decoded pixels [`cached_raster`] keeps for reuse across prefetches.
const DECODED_RASTER_BUDGET: usize = 128 << 20;

/// Recently decoded rasters, least recently used first, by the BLAKE3 hash of
/// their source bytes, and their pixel bytes in total.
type RasterKey = ([u8; 32], bool, RasterColor);
static DECODED_RASTERS: std::sync::Mutex<(Vec<(RasterKey, PreparedImage)>, usize)> =
    std::sync::Mutex::new((Vec::new(), 0));

#[derive(Clone, Copy, PartialEq, Eq)]
enum RasterColor {
    Described(u32),
    Srgb(u32),
}

fn cached_raster(
    bytes: &[u8],
    natural: bool,
    color: RasterColor,
    prepare: impl FnOnce() -> Result<PreparedImage>,
) -> Result<PreparedImage> {
    let key = (*blake3::hash(bytes).as_bytes(), natural, color);
    let cache = || DECODED_RASTERS.lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut c = cache();
        if let Some(at) = c.0.iter().position(|(k, _)| *k == key) {
            let hit = c.0.remove(at);
            c.0.push(hit.clone());
            return Ok(hit.1);
        }
    }
    let img = prepare()?;
    let size = img.rgba_premul.len();
    if size <= DECODED_RASTER_BUDGET {
        let mut c = cache();
        if !c.0.iter().any(|(k, _)| *k == key) {
            c.0.push((key, img.clone()));
            c.1 += size;
            while c.1 > DECODED_RASTER_BUDGET {
                let (_, old) = c.0.remove(0);
                c.1 -= old.rgba_premul.len();
            }
        }
    }
    Ok(img)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefetch_canvas_rasters_reuses_same_bytes_and_redecodes_edits() {
        let calls = AtomicUsize::new(0);
        let load = |bytes: &[u8], keys: &[&str]| {
            let set: BTreeSet<String> = keys.iter().map(|s| (*s).to_string()).collect();
            prefetch_canvas_rasters(
                &set,
                |k| (k, false, true),
                |_, _, _| Ok(None),
                |_| Ok(bytes.to_vec()),
                |_, data, _, _| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(PreparedImage::from_premultiplied(
                        vec![data[0], 0, 0, 255],
                        1,
                        1,
                    ))
                },
            )
            .unwrap()
        };
        let first = load(b"same-bytes-v1", &["a.png"]);
        let second = load(b"same-bytes-v1", &["b.png"]);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(Arc::ptr_eq(
            &first.image("a.png").unwrap().rgba_premul,
            &second.image("b.png").unwrap().rgba_premul,
        ));
        let edited = load(b"edited-bytes-v2", &["a.png"]);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(edited.image("a.png").unwrap().rgba_premul[0], b'e');
    }
}
