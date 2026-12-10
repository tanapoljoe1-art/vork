//! Canvas paint source revisions, frame publications and sampler slots.
use std::io::Write as _;
use crate::{
    animation,
    footage::{self, Source},
    footage_canvas::CanvasDecoder,
    texture_source::PaintRaster,
};
use anyhow::{Context, Result};
use moda_assets::{AssetEntry, ImageFrame, ImageSlot};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, Weak},
};
use vork_scene::v2;
use vork_time::exact::Germ;

#[derive(Clone, PartialEq, Eq, Hash)]
enum Revision {
    Movie(vork_media::MediaBinding, bool),
    Sequence(PathBuf, Option<v2::ColorSpace>),
    Still(PathBuf, bool),
}

type FrameSources = Arc<Mutex<HashMap<Revision, Weak<FrameSource>>>>;

/// Scoped to admission. The file handle and its picture index come from the
/// same MediaRevision that supplies the session's media inspection.
#[derive(Clone, Default)]
pub(crate) struct Sources {
    frames: FrameSources,
    previous: Option<FrameSources>,
    brushes: Arc<Mutex<Vec<BrushView>>>,
}

enum BrushPixels {
    Prepared(Weak<Vec<u8>>),
    Device(Weak<wgpu::Texture>),
}
impl BrushPixels {
    fn alive(&self) -> bool {
        match self {
            Self::Prepared(p) => p.strong_count() > 0,
            Self::Device(p) => p.strong_count() > 0,
        }
    }
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Prepared(a), Self::Prepared(b)) => a.ptr_eq(b),
            (Self::Device(a), Self::Device(b)) => a.ptr_eq(b),
            _ => false,
        }
    }
}
struct BrushView {
    pixels: BrushPixels,
    working: v2::WorkingColorSpace,
    straight: bool,
    frame: Weak<ImageFrame>,
}

impl Sources {
    pub(crate) fn next(&self) -> Self {
        Self {
            frames: Default::default(),
            previous: Some(self.frames.clone()),
            brushes: self.brushes.clone(),
        }
    }

    /// Glyph coverage and direct paints share the prepared bytes or device picture.
    /// Memoize the associated, per-level half-rounded interpretation for its lifetime.
    pub(crate) fn brush(
        &self,
        image: &moda_engine::paint::DecodedImage,
        working: v2::WorkingColorSpace,
        prepare: impl FnOnce() -> Result<ImageFrame>,
    ) -> Result<Arc<ImageFrame>> {
        let pixels = match &image.external {
            Some(e) => BrushPixels::Device(Arc::downgrade(
                e.texture()
                    .context("missing published glyph brush texture")?,
            )),
            None => BrushPixels::Prepared(Arc::downgrade(&image.rgba_premultiplied)),
        };
        let mut views = self.brushes.lock().unwrap();
        views.retain(|entry| entry.pixels.alive() && entry.frame.strong_count() != 0);
        if let Some(view) = views.iter().find(|v| {
            v.pixels.same(&pixels) && v.working == working && v.straight == image.straight
        }).and_then(|v| v.frame.upgrade()) {
            return Ok(view);
        }
        let frame = Arc::new(prepare()?);
        views.push(BrushView {
            pixels,
            working,
            straight: image.straight,
            frame: Arc::downgrade(&frame),
        });
        Ok(frame)
    }
    pub(crate) fn direct(
        &self,
        file: &Path,
        explicit: Option<v2::ColorSpace>,
    ) -> Result<Option<image::DynamicImage>> {
        let known = self
            .frames
            .lock()
            .unwrap()
            .get(&Revision::Still(file.to_owned(), explicit.is_none()))
            .and_then(Weak::upgrade);
        known
            .map(|source| source.raw(0, u32::MAX)?.direct(&source, explicit))
            .transpose()
    }
}

pub(crate) struct FrameSource {
    revision: Revision,
    pub(crate) reader: Mutex<Source>,
    describe: bool,
    still: bool,
    interpretations: Mutex<HashMap<Interpretation, usize>>,
    raw: Mutex<RawPictures>,
    direct: Mutex<
        HashMap<(usize, bool, bool, u32, Option<v2::ColorSpace>, Option<wgpu::Device>), Weak<DirectFrame>>,
    >,
}

#[derive(Default)]
struct RawPictures {
    live: HashMap<usize, Weak<RawFrame>>,
    // Static direct paints install before the first material evaluation.
    still: Option<Arc<RawFrame>>,
}

impl Sources {
    pub(crate) fn bind(
        &self,
        opened: &footage::Opened,
        path: &Path,
        explicit: Option<v2::ColorSpace>,
        previous: Option<&Arc<FrameSource>>,
    ) -> Result<Arc<FrameSource>> {
        let still = !footage::is_media(path);
        let (key, inherited) = if still {
            (Revision::Still(opened.files.key(path)?, explicit.is_none()), None)
        } else if footage::is_sequence(path) {
            (Revision::Sequence(opened.files.key(path)?, explicit), None)
        } else {
            let pin = opened.revision(path)?;
            let hdr = opened.read(path, |source| Ok(source.canvas_maps_hdr(explicit)))?;
            let key = Revision::Movie(pin.binding(), hdr);
            // The inode groups aliases within an admission. Across admissions an
            // in-place write keeps that inode, so only inherit its verified pin.
            let inherited = self.previous.as_ref()
                .and_then(|sources| sources.lock().unwrap().get(&key).and_then(Weak::upgrade))
                .filter(|source| matches!(&*source.reader.lock().unwrap(),
                    Source::Video(video) if Arc::ptr_eq(&video.revision, &pin)));
            (key, inherited)
        };
        let mut sources = self.frames.lock().unwrap();
        let existing = sources
            .get(&key)
            .and_then(Weak::upgrade)
            .or(inherited)
            .or_else(|| previous.filter(|p| p.revision == key).cloned());
        let source = match existing {
            Some(source) => source,
            None => {
                let reader = if still {
                    Source::Sequence {
                        files: vec![path.to_owned()],
                        fps: None,
                        inputs: opened.files.clone(),
                    }
                } else {
                    opened.canvas_source(path, explicit)?
                };
                Arc::new(FrameSource {
                    revision: key.clone(),
                    reader: Mutex::new(reader),
                    describe: explicit.is_none(),
                    still,
                    interpretations: Mutex::default(),
                    raw: Mutex::default(),
                    direct: Mutex::default(),
                })
            }
        };
        sources.insert(key, Arc::downgrade(&source));
        Ok(source)
    }
}

enum RawPixels {
    Movie(Arc<image::DynamicImage>),
    Raster(PaintRaster),
    Missing(PathBuf),
}
pub(crate) struct RawFrame {
    pixels: RawPixels,
    views: Mutex<
        Vec<(
            Option<v2::ColorSpace>,
            v2::WorkingColorSpace,
            bool,
            Arc<ImageFrame>,
        )>,
    >,
}
pub(crate) struct DirectFrame {
    pub(crate) entry: AssetEntry,
    _raw: Option<Arc<RawFrame>>,
}

impl FrameSource {
    fn raw(&self, index: usize, limit: u32) -> Result<Arc<RawFrame>> {
        let mut cache = self.raw.lock().unwrap();
        if let Some(frame) = cache.live.get(&index).and_then(Weak::upgrade) {
            return Ok(frame);
        }
        cache.live.retain(|_, frame| frame.strong_count() != 0);
        let mut source = self.reader.lock().unwrap();
        let pixels = match &mut *source {
            Source::Video(video) => {
                if std::env::var_os("MODA_PIPELINE_STATS").is_some() {
                    let _ = writeln!(std::io::stderr(), "canvas movie deep ordinal={index}");
                }
                RawPixels::Movie(video.frame_publication(index, limit)?)
            }
            Source::Sequence { files, inputs, .. } => {
                let path = &files[index];
                match inputs.source(path).read() {
                    Ok(bytes) => RawPixels::Raster(
                        PaintRaster::read(path, &bytes, self.describe, limit).map_err(|error| {
                            crate::texture_source::decode_context(error, "read paint image", path)
                        })?,
                    ),
                    Err(error) if self.still && error.kind() == std::io::ErrorKind::NotFound => {
                        RawPixels::Missing(path.clone())
                    }
                    Err(error) => {
                        return Err(crate::texture_source::decode_context(
                            error.into(),
                            "read paint image",
                            path,
                        ));
                    }
                }
            }
        };
        let frame = Arc::new(RawFrame {
            pixels,
            views: Mutex::default(),
        });
        cache.live.insert(index, Arc::downgrade(&frame));
        if self.still {
            cache.still = Some(frame.clone());
        }
        Ok(frame)
    }

    pub(crate) fn direct(
        &self,
        decoder: Option<&mut CanvasDecoder>,
        index: usize,
        straight: bool,
        limit: u32,
        size: [u32; 2],
        explicit: Option<v2::ColorSpace>,
    ) -> Result<Arc<DirectFrame>> {
        let reads = self.interpretations.lock().unwrap();
        let shared = decoder.is_none() || reads.len() > 1 || reads.contains_key(&Interpretation::Material);
        drop(reads);
        let device = decoder.as_deref().and_then(CanvasDecoder::device).filter(|_| !shared).cloned();
        let key = (index, straight, shared, limit, explicit, device);
        let mut cache = self.direct.lock().unwrap();
        if let Some(frame) = cache.get(&key).and_then(Weak::upgrade) {
            return Ok(frame);
        }
        cache.retain(|_, frame| frame.strong_count() != 0);
        let (entry, raw) = if shared {
            let raw = self.raw(index, limit.max(size[0]).max(size[1]))?;
            let image = raw.direct(self, explicit)?.into_rgba8();
            anyhow::ensure!(
                [image.width(), image.height()] == size,
                "frame dimensions changed; use a sequence with constant dimensions"
            );
            let prepared = moda_assets::decode::prepare_canvas_rgba(image, straight, limit)?;
            (AssetEntry::Loaded(Arc::new(prepared)), Some(raw))
        } else {
            (
                decoder.expect("single direct interpretation").canvas_frame(
                    &mut self.reader.lock().unwrap(),
                    index,
                    straight,
                    limit,
                    size,
                    explicit,
                )?,
                None,
            )
        };
        let frame = Arc::new(DirectFrame { entry, _raw: raw });
        cache.insert(key, Arc::downgrade(&frame));
        Ok(frame)
    }
}

impl RawFrame {
    fn direct(&self, source: &FrameSource, explicit: Option<v2::ColorSpace>) -> Result<image::DynamicImage> {
        match &self.pixels {
            RawPixels::Raster(raster) => raster.direct(explicit),
            RawPixels::Movie(raw) => {
                let reader = source.reader.lock().unwrap();
                let Source::Video(video) = &*reader else { unreachable!() };
                let rgba = crate::footage_canvas::paint_rgba8(raw, video.color_encoding(explicit)?);
                Ok(image::DynamicImage::ImageRgba8(rgba))
            }
            RawPixels::Missing(path) => Ok(crate::texture_source::missing_image(path)),
        }
    }

    fn texture(
        &self,
        source: &FrameSource,
        explicit: Option<v2::ColorSpace>,
        working: v2::WorkingColorSpace,
        mipmapped: bool,
        gpu: Option<&footage::movie_upload::PaintDevice>,
    ) -> Result<Arc<ImageFrame>> {
        let mut views = self.views.lock().unwrap();
        if let Some((_, _, _, frame)) = views.iter().find(|(color, space, mips, frame)| {
            *color == explicit
                && *space == working
                && (*mips || !mipmapped)
                && gpu.is_none_or(|gpu| frame.available_on(&gpu.device))
        }) {
            return Ok(frame.clone());
        }
        let frame = match &self.pixels {
            RawPixels::Movie(raw) => {
                let reader = source.reader.lock().unwrap();
                let Source::Video(video) = &*reader else {
                    unreachable!()
                };
                gpu.context("missing movie paint device")?.publish(
                    footage::movie_upload::PaintPixels::Deep(
                        raw.as_rgba16()
                            .context("movie decoder did not supply RGBA16")?,
                    ),
                    video.color_encoding(explicit)?,
                    working,
                    mipmapped,
                )?
            }
            pixels => {
                let (image, associated) = match pixels {
                    RawPixels::Raster(raster) => raster.material(explicit, working)?,
                    RawPixels::Missing(path) => (crate::texture_source::missing_image(path), false),
                    _ => unreachable!(),
                };
                let mut level = image.into_rgba32f();
                if !associated {
                    for pixel in level.pixels_mut() {
                        let a = pixel[3];
                        for v in &mut pixel.0[..3] {
                            *v *= a;
                        }
                    }
                }
                ImageFrame::new(
                    [level.width(), level.height()],
                    pack_levels(level, mipmapped),
                )
            }
        };
        let frame = Arc::new(frame);
        views.push((explicit, working, mipmapped, frame.clone()));
        Ok(frame)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Interpretation {
    Direct { straight: bool, color: Option<v2::ColorSpace> },
    Material,
}

/// Admission records every pixel interpretation before a decoder chooses its output.
pub(crate) struct FrameReader {
    pub(crate) source: Arc<FrameSource>,
    interpretation: Interpretation,
}

impl FrameSource {
    fn register(self: &Arc<Self>, interpretation: Interpretation) -> FrameReader {
        *self.interpretations.lock().unwrap().entry(interpretation).or_default() += 1;
        FrameReader { source: self.clone(), interpretation }
    }

    pub(crate) fn direct_reader(self: &Arc<Self>, straight: bool, color: Option<v2::ColorSpace>) -> FrameReader {
        self.register(Interpretation::Direct { straight, color })
    }
}

impl Drop for FrameReader {
    fn drop(&mut self) {
        let mut reads = self.source.interpretations.lock().unwrap();
        let count = reads.get_mut(&self.interpretation).expect("registered frame reader");
        *count -= 1;
        if *count == 0 { reads.remove(&self.interpretation); }
    }
}

struct Input {
    name: String,
    time: Option<vork_time::Clock>,
    explicit: Option<v2::ColorSpace>,
    sampler: u32,
    mipmapped: bool,
    reader: FrameReader,
}

#[derive(Default)]
pub(crate) struct FrameImages {
    // Snapshot ownership lasts through worker submission, including when a later
    // evaluation requests the same ordinal again after the planner has advanced.
    live: Vec<Option<Arc<RawFrame>>>,
    tables: Vec<(v2::WorkingColorSpace, Arc<[ImageSlot]>)>,
    empty: Arc<[ImageSlot]>,
}

impl FrameImages {
    pub(crate) fn slots(&self, working: v2::WorkingColorSpace) -> &Arc<[ImageSlot]> {
        if self.live.is_empty() {
            return &self.empty;
        }
        &self.tables.iter().find(|(space, _)| *space == working)
            .expect("paint image table for drawing scope").1
    }
}

#[derive(Default)]
pub(crate) struct MaterialSlots {
    inputs: Vec<Input>,
    indices: Vec<Option<usize>>,
    frame: Arc<FrameImages>,
}

impl MaterialSlots {
    pub(crate) fn bind(
        scene: &v2::Scene,
        base: &Path,
        opened: &footage::Opened,
        names: &[String],
    ) -> Result<Self> {
        let mut inputs = Vec::new();
        for name in names {
            let image = scene
                .images
                .get(name)
                .with_context(|| format!("unknown paint image {name:?}"))?;
            let path = base.join(
                image
                    .file
                    .as_deref()
                    .with_context(|| format!("paint image {name:?}: give a file"))?,
            );
            let source = opened
                .paint_sources
                .bind(opened, &path, image.color_space, None)?;
            let sampler = sampler_flags(moda_scene::value::from_value(
                moda_scene::value::to_value(image.sampler())?,
            )?);
            inputs.push(Input {
                name: name.clone(),
                time: image.time.clone(),
                explicit: image.color_space,
                sampler,
                mipmapped: sampler >> 5 >= 2,
                reader: source.register(Interpretation::Material),
            });
        }
        // Aliases can use different minification filters on one publication.
        let mipped: std::collections::HashSet<_> = inputs
            .iter()
            .filter(|i| i.mipmapped)
            .map(|i| (Arc::as_ptr(&i.reader.source), i.explicit))
            .collect();
        for input in &mut inputs {
            input.mipmapped = mipped.contains(&(Arc::as_ptr(&input.reader.source), input.explicit));
        }
        Ok(Self {
            inputs,
            ..Default::default()
        })
    }
    pub(crate) fn prepare_gpu(&mut self, renderer: &crate::Renderer) {
        if self
            .frame
            .tables
            .iter()
            .flat_map(|(_, slots)| slots.iter())
            .any(|slot| !slot.frame.available_on(&renderer.device))
        {
            self.indices.clear();
            self.frame = Default::default();
        }
        for input in &self.inputs {
            input.reader.source.reader.lock().unwrap().prepare_gpu(renderer);
        }
    }

    pub(crate) fn sample(
        &mut self,
        plan: &animation::Plan,
        samples: &animation::Samples,
        scene: &Germ,
        fps: vork_time::Time,
        spaces: &[v2::WorkingColorSpace],
        gpu: Option<&footage::movie_upload::PaintDevice>,
    ) -> Result<Arc<FrameImages>> {
        if self.inputs.is_empty() {
            return Ok(self.frame.clone());
        }
        let indices = self
            .inputs
            .iter()
            .map(|i| {
                let time = plan.footage_time(samples, scene, &i.name, i.time.as_ref())?;
                time.as_ref()
                    .map(|t| i.reader.source.reader.lock().unwrap().frame_index_exact(t, fps))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        if indices == self.indices {
            return Ok(self.frame.clone());
        }
        let limit = gpu.map_or(u32::MAX, |g| g.device.limits().max_texture_dimension_2d);
        let live = self.inputs.iter().zip(&indices).enumerate().map(|(i, (input, &index))| {
            if self.indices.get(i) == Some(&index) {
                return Ok(self.frame.live[i].clone());
            }
            index.map(|index| input.reader.source.raw(index, limit)
                .map_err(|e| crate::texture_source::for_image(e, &input.name))).transpose()
        }).collect::<Result<Vec<_>>>()?;
        let mut tables = Vec::with_capacity(spaces.len());
        for &working in spaces {
            let previous = self.frame.tables.iter().find(|(space, _)| *space == working);
            let slots = self.inputs.iter().zip(&live).enumerate().map(|(i, (input, raw))| {
                if self.indices.get(i) == Some(&indices[i]) && let Some((_, slots)) = previous {
                    return Ok(slots[i].clone());
                }
                let frame = match raw {
                    Some(raw) => raw.texture(&input.reader.source, input.explicit, working, input.mipmapped, gpu)
                        .map_err(|e| crate::texture_source::for_image(e, &input.name))?,
                    None => Arc::new(ImageFrame::new([1, 1], vec![0, 0])),
                };
                Ok(ImageSlot { frame, sampler: input.sampler })
            }).collect::<Result<Vec<_>>>()?;
            tables.push((working, slots.into()));
        }
        self.indices = indices;
        self.frame = Arc::new(FrameImages { live, tables, empty: self.frame.empty.clone() });
        Ok(self.frame.clone())
    }
}

pub(crate) fn sampler_flags(sampler: moda_scene::paint::ImageSampler) -> u32 {
    use moda_scene::paint::{ImageMagFilter, ImageMinFilter::*, ImageWrap};
    let wrap = |w| match w {
        ImageWrap::Repeat => 0,
        ImageWrap::ClampToEdge => 1,
        ImageWrap::MirroredRepeat => 2,
    };
    let min = match sampler.min_filter {
        Nearest => 0,
        Linear => 1,
        NearestMipmapNearest => 2,
        LinearMipmapNearest => 3,
        NearestMipmapLinear => 4,
        LinearMipmapLinear => 5,
    };
    wrap(sampler.wrap_s)
        | wrap(sampler.wrap_t) << 2
        | u32::from(sampler.mag_filter == ImageMagFilter::Linear) << 4
        | min << 5
}

/// Mips average associated texels in working space. Fractional footprints at
/// odd dimensions give every source texel its share of the smaller image.
pub(crate) fn pack_levels(mut level: image::Rgba32FImage, mipmapped: bool) -> Vec<u32> {
    let mut words = Vec::with_capacity(level.as_raw().len() / 2);
    loop {
        for pair in level.as_raw().chunks_exact(2) {
            words.push(
                u32::from(crate::texture_source::media_half(pair[0]).to_bits())
                    | u32::from(crate::texture_source::media_half(pair[1]).to_bits()) << 16,
            );
        }
        let (width, height) = level.dimensions();
        if !mipmapped || width.max(height) == 1 {
            return words;
        }
        let (w, h) = ((width / 2).max(1), (height / 2).max(1));
        level = image::ImageBuffer::from_fn(w, h, |x, y| {
            let footprint = |p, old, new| {
                let scale = f64::from(old) / f64::from(new);
                (f64::from(p) * scale, f64::from(p + 1) * scale)
            };
            let (left, right) = footprint(x, width, w);
            let (top, bottom) = footprint(y, height, h);
            let mut sums = [(0.0_f64, 0.0_f64); 4];
            for sy in top.floor() as u32..(bottom.ceil() as u32).min(height) {
                for sx in left.floor() as u32..(right.ceil() as u32).min(width) {
                    let area = (f64::from(sx + 1).min(right) - f64::from(sx).max(left))
                        * (f64::from(sy + 1).min(bottom) - f64::from(sy).max(top));
                    for ((sum, correction), v) in sums.iter_mut().zip(level.get_pixel(sx, sy).0) {
                        let term = f64::from(v) * area;
                        let next = *sum + term;
                        // An infinite sum already has its IEEE result. Its residual
                        // would subtract infinities and turn a signed infinity into NaN.
                        if next.is_finite() {
                            *correction += if sum.abs() >= term.abs() {
                                (*sum - next) + term
                            } else {
                                (term - next) + *sum
                            };
                        }
                        *sum = next;
                    }
                }
            }
            let area = (right - left) * (bottom - top);
            image::Rgba(sums.map(|(sum, correction)| ((sum + correction) / area) as f32))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_paint_texels_saturate_at_half_range() {
        let level = image::Rgba32FImage::from_pixel(2, 1, image::Rgba([100_000., -80_000., 4., 1.]));
        let words = pack_levels(level, true);
        assert_eq!(words.len(), 6);
        for pixel in words.chunks_exact(2) {
            assert_eq!(half::f16::from_bits(pixel[0] as u16), half::f16::MAX);
            assert_eq!(half::f16::from_bits((pixel[0] >> 16) as u16), half::f16::MIN);
            assert_eq!(half::f16::from_bits(pixel[1] as u16).to_f32(), 4.);
            assert_eq!(half::f16::from_bits((pixel[1] >> 16) as u16).to_f32(), 1.);
        }
    }

    #[test]
    fn pinned_sources_share_frames_across_readers_and_replacement_gets_new_pixels() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("plate.png");
        let write =
            |r| image::RgbaImage::from_pixel(3, 5, image::Rgba([r, 41, 17, 128])).save(&path);
        write(103)?;
        let opened = footage::Opened::default();
        let first = opened.paint_sources.bind(&opened, &path, None, None)?;
        let worker = opened.pins();
        let second = worker.paint_sources.bind(&worker, &path, None, None)?;
        assert!(Arc::ptr_eq(&first, &second));
        let raw = first.raw(0, 1024)?;
        let alias = second.raw(0, 1024)?;
        assert!(Arc::ptr_eq(&raw, &alias));
        let texture = raw.texture(&first, None, v2::WorkingColorSpace::Srgb, true, None)?;
        let base_only = alias.texture(&second, None, v2::WorkingColorSpace::Srgb, false, None)?;
        assert!(Arc::ptr_eq(&texture, &base_only));
        write(207)?;
        let next = opened.next();
        let replacement = next.paint_sources.bind(&next, &path, None, None)?;
        let changed = replacement.raw(0, 1024)?;
        assert!(!Arc::ptr_eq(&raw, &changed));
        assert_eq!(raw.direct(&first, None)?.to_rgba8().get_pixel(0, 0)[0], 103);
        assert_eq!(changed.direct(&replacement, None)?.to_rgba8().get_pixel(0, 0)[0], 207);
        Ok(())
    }

    #[test]
    fn nonfinite_hdr_mip_matches_uncompensated_mean() {
        for (a, b) in [
            (f32::INFINITY, 1.),
            (f32::NEG_INFINITY, 2.),
            (f32::INFINITY, f32::NEG_INFINITY),
            (f32::NAN, 3.),
            (f32::NEG_INFINITY, f32::NEG_INFINITY),
        ] {
            for samples in [[a, b], [b, a]] {
                let level = image::Rgba32FImage::from_fn(2, 1, |x, _| {
                    image::Rgba([samples[x as usize], 0., 0., 1.])
                });
                let mip = pack_levels(level, true)[4];
                let actual = half::f16::from_bits(mip as u16).to_f32();
                let expected = (samples[0] + samples[1]) / 2.;
                assert!(
                    actual == expected || (actual.is_nan() && expected.is_nan()),
                    "{samples:?} produced {actual}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn signed_hdr_mip_keeps_small_channels_after_cancellation() {
        let large = 2_f32.powi(60);
        for order in [[0, 1, 2], [2, 1, 0], [0, 2, 1], [1, 0, 2]] {
            let red = [large, 3., -large];
            let green = [-f32::MAX, -12., f32::MAX];
            let level = image::Rgba32FImage::from_fn(1, 3, |_, y| {
                let i = order[y as usize];
                image::Rgba([red[i], green[i], 0., 1.])
            });
            let mip = pack_levels(level, true)[6];
            let mean = [mip as u16, (mip >> 16) as u16]
                .map(|bits| half::f16::from_bits(bits).to_f32());
            assert_eq!(mean, [1., -4.], "sample order {order:?}");
        }
    }

    #[test]
    fn signed_hdr_footprint_retains_its_mean() {
        // A 3:1 reduction has a representable mean even though summing
        // the first two channels at source precision would overflow.
        let reds = [f32::MAX, f32::MAX, -f32::MAX];
        let greens = [-f32::MAX, -f32::MAX, f32::MAX];
        let level = image::Rgba32FImage::from_fn(3, 2, |x, y| {
            let sign = if y == 0 { 1. } else { -1. };
            image::Rgba([sign * reds[x as usize], sign * greens[x as usize], 2., 1.])
        });
        let words = pack_levels(level, true);
        let mip = &words[12..];
        assert_eq!(mip.len(), 2);
        assert_eq!(half::f16::from_bits(mip[0] as u16).to_f32(), 0.);
        assert_eq!(half::f16::from_bits((mip[0] >> 16) as u16).to_f32(), 0.);
        assert_eq!(half::f16::from_bits(mip[1] as u16).to_f32(), 2.);
    }
}
