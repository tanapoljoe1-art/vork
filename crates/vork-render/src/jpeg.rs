//! Baseline 4:2:0 JPEG of a display-encoded still. Alpha is discarded.
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

pub const DEFAULT_QUALITY: u8 = 85;
const MCU_SIDE: usize = 16;
pub(crate) const MAX_BANDS: usize = 4;

pub fn encode(w: u32, h: u32, rgba: &[u8], quality: u8) -> Result<Vec<u8>> {
    ensure!((1..=65500).contains(&w) && (1..=65500).contains(&h), "JPEG dimensions must be between 1 and 65500");
    ensure!(u64::from(w) * u64::from(h) * 4 == rgba.len() as u64, "JPEG requires packed RGBA8 pixels");
    ensure!((1..=100).contains(&quality), "JPEG quality must be between 1 and 100");
    let (w, h) = (w as usize, h as usize);
    let stride = w * 4;
    // Each band starts at an MCU row with fresh DC predictors. A restart marker
    // makes that same boundary independently decodable in the combined scan.
    if rgba.len() < 256 * 1024 { return encode_band(w, h, rgba, quality); }
    let workers = rayon::current_num_threads().min(MAX_BANDS);
    let rows = h.div_ceil(MCU_SIDE).div_ceil(workers);
    let interval = rows * w.div_ceil(MCU_SIDE);
    if rows * MCU_SIDE >= h || interval > u16::MAX as usize {
        return encode_band(w, h, rgba, quality);
    }
    let bands = rgba.par_chunks(rows * MCU_SIDE * stride)
        .map(|pixels| encode_band(w, pixels.len() / stride, pixels, quality))
        .collect::<Result<Vec<_>>>()?;
    assemble(bands, h as u16, interval as u16)
}

fn encode_band(w: usize, h: usize, rgba: &[u8], quality: u8) -> Result<Vec<u8>> {
    let mut encoder = mozjpeg::Compress::new(mozjpeg::ColorSpace::JCS_EXT_RGBA);
    encoder.set_fastest_defaults();
    encoder.set_size(w, h);
    // The fastest profile uses Annex K tables. Install their baseline-scaled
    // values explicitly because set_quality permits 16-bit quantizers.
    let q = f32::from(quality);
    encoder.set_luma_qtable(&mozjpeg::qtable::AnnexK_Luma.scaled(q, q));
    encoder.set_chroma_qtable(&mozjpeg::qtable::AnnexK_Chroma.scaled(q, q));
    let mut encoder = encoder.start_compress(Vec::new())?;
    encoder.write_scanlines(rgba)?;
    Ok(encoder.finish()?)
}

// Locate the frame height and the start and end of the scan header in the
// baseline stream produced by encode_band. Entropy-coded bytes are opaque.
fn headers(bytes: &[u8]) -> Result<(usize, usize, usize)> {
    ensure!(bytes.starts_with(&[0xff, 0xd8]) && bytes.ends_with(&[0xff, 0xd9]), "incomplete JPEG band");
    let mut offset = 2;
    let mut height = None;
    while let Some(header) = bytes.get(offset..offset + 4) {
        ensure!(header[0] == 0xff, "invalid JPEG band header");
        let len = u16::from_be_bytes([header[2], header[3]]) as usize;
        let end = offset + 2 + len;
        ensure!(len >= 2 && end <= bytes.len() - 2, "invalid JPEG segment length");
        match header[1] {
            0xc0 if len >= 8 => height = Some(offset + 5),
            0xda => return Ok((height.context("missing baseline JPEG frame")?, offset, end)),
            _ => {}
        }
        offset = end;
    }
    anyhow::bail!("missing JPEG scan")
}

fn assemble(bands: Vec<Vec<u8>>, height: u16, interval: u16) -> Result<Vec<u8>> {
    let mut output = Vec::with_capacity(bands.iter().map(Vec::len).sum());
    for (i, band) in bands.into_iter().enumerate() {
        let (height_at, scan, data) = headers(&band)?;
        if i == 0 {
            output.extend_from_slice(&band[..scan]);
            output[height_at..height_at + 2].copy_from_slice(&height.to_be_bytes());
            output.extend_from_slice(&[0xff, 0xdd, 0, 4]);
            output.extend_from_slice(&interval.to_be_bytes());
            output.extend_from_slice(&band[scan..data]);
        } else {
            output.extend_from_slice(&[0xff, 0xd0 + ((i - 1) % 8) as u8]);
        }
        output.extend_from_slice(&band[data..band.len() - 2]);
    }
    output.extend_from_slice(&[0xff, 0xd9]);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_quality_stills_decode_as_baseline_at_both_band_sizes() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        for (w, h) in [(64, 48), (512, 512)] {
            let rgba = vec![128; (w * h * 4) as usize];
            for quality in [1, 23, 24, 100] {
                let jpeg = pool.install(|| encode(w, h, &rgba, quality))?;
                headers(&jpeg).with_context(|| format!("{w}x{h} at quality {quality}"))?;
                let decoded = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg)?;
                assert_eq!((decoded.width(), decoded.height()), (w, h));
            }
        }
        Ok(())
    }

    #[test]
    fn restart_intervals_preserve_the_decoded_image_across_padded_edges() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        for (w, h) in [(65, 1043), (1025, 77), (1920, 1080)] {
            let rgba: Vec<u8> = (0..w*h).flat_map(|i| [i as u8, (i/w) as u8, (i%19*13) as u8, 61]).collect();
            let encoded = pool.install(|| encode(w, h, &rgba, 85))?;
            assert!(encoded.windows(2).any(|m| m == [0xff, 0xdd]));
            let one = encode_band(w as usize, h as usize, &rgba, 85)?;
            let decode = |bytes: &[u8]| image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg).map(|im| im.into_rgb8());
            assert!(decode(&one)? == decode(&encoded)?, "band seam at {w} × {h}");
        }
        Ok(())
    }
}
