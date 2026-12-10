//! Canvas raster preparation: EXIF orientation/dimensions, premultiplication,
//! coverage tallying, and premultiplied Mitchell downscaling.

use anyhow::{Context, Result};
use fast_image_resize as fir;
use image::ImageDecoder;
use std::sync::Arc;

/// A decoded, premultiplied (or straight), resize-applied image ready for
/// `wgpu::Queue::write_texture` as `rgba8unorm`.
#[derive(Clone)]
pub struct PreparedImage {
    /// Texel dimensions actually uploaded (post sizing cap).
    pub width: u32,
    pub height: u32,
    /// Natural (decode-time) dimensions.
    pub natural_width: u32,
    pub natural_height: u32,
    /// Uploaded / natural dimensions per axis. The pattern instance divides
    /// `fill_pattern_scale` by this factor.
    pub scale_factor: (f64, f64),
    /// Premultiplied sRGB RGBA8, tightly packed (`straight`: unassociated instead).
    pub rgba_premul: Arc<Vec<u8>>,
    /// Whether `rgba_premul` holds straight (unassociated) colour: so for
    /// [`PreparedImage::from_straight`] and float-canvas uploads, whose consumer
    /// converts the texels to another encoding and associates them in floating
    /// point.
    pub straight: bool,
    pub is_svg: bool,
    /// Whether an ICC profile was found and applied.
    pub icc_applied: bool,
    /// Non-zero-alpha pixels per mille; `0` = every pixel is fully transparent.
    /// CEILED (see [`coverage_permille`]), so `0` is exact.
    pub coverage_permille: u16,
    /// Low-cardinality reason a zero-coverage decode came out blank; `""`
    /// whenever `coverage_permille > 0`.
    pub blank_cause: &'static str,
}

impl PreparedImage {
    pub(crate) fn same_layout(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.natural_width == other.natural_width
            && self.natural_height == other.natural_height
            && self.scale_factor == other.scale_factor
            && self.straight == other.straight
            && self.is_svg == other.is_svg
    }

    /// An image made in memory (the pixel graph's sink images): premultiplied sRGB RGBA8, `width × height`,
    /// uploaded as it is (no sizing policy, scale factor 1).
    pub fn from_premultiplied(rgba_premul: Vec<u8>, width: u32, height: u32) -> Self {
        let covered = rgba_premul.chunks_exact(4).filter(|p| p[3] != 0).count() as u64;
        Self::from_premultiplied_with_coverage(rgba_premul, width, height, covered)
    }

    /// Construct from associated pixels whose nontransparent count is already known.
    pub fn from_premultiplied_with_coverage(
        rgba_premul: Vec<u8>,
        width: u32,
        height: u32,
        covered: u64,
    ) -> Self {
        Self {
            width,
            height,
            natural_width: width,
            natural_height: height,
            scale_factor: (1.0, 1.0),
            rgba_premul: Arc::new(rgba_premul),
            straight: false,
            is_svg: false,
            icc_applied: false,
            coverage_permille: coverage_permille(covered, u64::from(width) * u64::from(height)),
            blank_cause: "",
        }
    }

    /// [`PreparedImage::from_premultiplied`] for straight (unassociated) sRGB RGBA8: `straight`.
    pub fn from_straight(rgba: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            straight: true,
            ..Self::from_premultiplied(rgba, width, height)
        }
    }
}

impl std::fmt::Debug for PreparedImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedImage")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("natural", &(self.natural_width, self.natural_height))
            .field("scale_factor", &self.scale_factor)
            .field("is_svg", &self.is_svg)
            .field("icc_applied", &self.icc_applied)
            .field("coverage_permille", &self.coverage_permille)
            .field("blank_cause", &self.blank_cause)
            .finish()
    }
}

/// Generic zero-coverage cause: the decode produced only fully-transparent
/// pixels and nothing more specific is known.
const BLANK_CAUSE_FULLY_TRANSPARENT: &str = "fully_transparent";

/// Non-zero-alpha pixels per mille, CEILED and clamped to 1000.
pub fn coverage_permille(non_transparent: u64, total: u64) -> u16 {
    if total == 0 {
        return 0;
    }
    (non_transparent * 1000).div_ceil(total).min(1000) as u16
}

/// A still's natural size as displayed, read without decoding its pixel payload.
pub fn upright_dimensions(path: &std::path::Path) -> image::ImageResult<(u32, u32)> {
    raster_dimensions(image::ImageReader::open(path)?)
}

pub fn raster_dimensions(
    reader: image::ImageReader<impl std::io::BufRead + std::io::Seek>,
) -> image::ImageResult<(u32, u32)> {
    use image::metadata::Orientation::*;
    let mut decoder = reader.into_decoder()?;
    let (width, height) = decoder.dimensions();
    Ok(match raster_orientation(&mut decoder) {
        Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH => (height, width),
        _ => (width, height),
    })
}

/// Treat an unreadable orientation as ordinary stored pixels, as raster decode does.
pub fn raster_orientation(decoder: &mut impl ImageDecoder) -> image::metadata::Orientation {
    decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms)
}

/// Premultiply straight RGBA8 in place. Integer round-to-nearest
/// (`round(c·a/255)`), matching the GPU conversion within 1 LSB.
/// Returns the number of non-transparent pixels (`a != 0`) seen.
pub fn premultiply_in_place(rgba: &mut [u8]) -> u64 {
    let mut non_transparent = 0u64;
    for px in rgba.chunks_exact_mut(4) {
        let a = px[3] as u32;
        if a != 0 {
            non_transparent += 1;
        }
        if a == 255 {
            continue;
        }
        for c in &mut px[..3] {
            *c = (((*c as u32) * a + 127) / 255) as u8;
        }
    }
    non_transparent
}

/// Resize premultiplied RGBA8 with Mitchell cubic (`use_alpha(false)` avoids
/// double-premultiplying already-associated pixels).
fn resize_premultiplied(
    rgba_premul: Vec<u8>,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    if (src_w, src_h) == (dst_w, dst_h) {
        return Ok(rgba_premul);
    }
    let src = fir::images::Image::from_vec_u8(src_w, src_h, rgba_premul, fir::PixelType::U8x4)
        .context("resize source image")?;
    let mut dst = fir::images::Image::new(dst_w, dst_h, fir::PixelType::U8x4);
    let mut resizer = fir::Resizer::new();
    resizer
        .resize(
            &src,
            &mut dst,
            &fir::ResizeOptions::new()
                .resize_alg(fir::ResizeAlg::Convolution(fir::FilterType::Mitchell))
                .use_alpha(false),
        )
        .context("resize")?;
    Ok(dst.into_vec())
}

/// Canvas stills and numbered frames keep the source grid. Only associated
/// sRGB pixels may be resized here. Float canvases convert before filtering.
pub fn prepare_canvas_rgba(
    image: image::RgbaImage,
    straight: bool,
    limit: u32,
) -> Result<PreparedImage> {
    let (width, height) = image.dimensions();
    let side = width.max(height);
    let target = if !straight && side > limit {
        let scaled = |axis| ((u64::from(axis) * u64::from(limit) / u64::from(side)) as u32).max(1);
        (scaled(width), scaled(height))
    } else {
        (width, height)
    };
    prepare_pixels(image.into_raw(), width, height, target, straight)
}

fn prepare_pixels(
    mut rgba: Vec<u8>,
    nw: u32,
    nh: u32,
    (tw, th): (u32, u32),
    straight: bool,
) -> Result<PreparedImage> {
    let non_transparent = if !straight {
        premultiply_in_place(&mut rgba)
    } else {
        rgba.chunks_exact(4).filter(|px| px[3] != 0).count() as u64
    };
    let coverage = coverage_permille(non_transparent, (nw as u64) * (nh as u64));
    let rgba = resize_premultiplied(rgba, nw, nh, tw, th)?;
    Ok(PreparedImage {
        width: tw,
        height: th,
        natural_width: nw,
        natural_height: nh,
        scale_factor: (tw as f64 / nw.max(1) as f64, th as f64 / nh.max(1) as f64),
        rgba_premul: Arc::new(rgba),
        straight,
        is_svg: false,
        icc_applied: false,
        coverage_permille: coverage,
        blank_cause: if coverage == 0 {
            BLANK_CAUSE_FULLY_TRANSPARENT
        } else {
            ""
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn fully_transparent_raster_reports_zero_coverage() {
        let blank = image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 0, 0, 0]));
        let p = prepare_canvas_rgba(blank, false, 16384).unwrap();
        assert_eq!(p.coverage_permille, 0);
        assert_eq!(p.blank_cause, BLANK_CAUSE_FULLY_TRANSPARENT);

        let opaque = image::RgbaImage::from_pixel(8, 8, image::Rgba([9, 9, 9, 255]));
        let q = prepare_canvas_rgba(opaque, false, 16384).unwrap();
        assert_eq!(q.coverage_permille, 1000);
        assert_eq!(q.blank_cause, "");
    }

    #[test]
    fn one_opaque_pixel_in_a_large_raster_is_never_blank() {
        let mut img = image::RgbaImage::from_pixel(1024, 1024, image::Rgba([0, 0, 0, 0]));
        img.put_pixel(512, 512, image::Rgba([255, 0, 0, 255]));
        let p = prepare_canvas_rgba(img, false, 16384).unwrap();
        assert_eq!(p.coverage_permille, 1, "ceiled permille of 1/1048576");
        assert_eq!(p.blank_cause, "");
    }

    #[test]
    fn coverage_permille_ceils_and_clamps() {
        assert_eq!(coverage_permille(0, 1_000_000), 0);
        assert_eq!(coverage_permille(1, 1_000_000), 1);
        assert_eq!(coverage_permille(1000, 1_000_000), 1);
        assert_eq!(coverage_permille(1001, 1_000_000), 2);
        assert_eq!(coverage_permille(1_000_000, 1_000_000), 1000);
        assert_eq!(coverage_permille(0, 0), 0);
        assert_eq!(coverage_permille(5, 1), 1000);
    }

    #[test]
    fn premultiply_rounds_to_nearest() {
        let mut px = vec![255, 128, 0, 128];
        premultiply_in_place(&mut px);
        assert_eq!(px, vec![128, 64, 0, 128]);
        let mut opaque = vec![10, 20, 30, 255];
        premultiply_in_place(&mut opaque);
        assert_eq!(opaque, vec![10, 20, 30, 255]);
    }

    fn jpeg_with_orientation(img: image::RgbImage, orientation: u16) -> Vec<u8> {
        let mut jpeg = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut jpeg), image::ImageFormat::Jpeg)
            .unwrap();
        let mut tiff = b"MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01".to_vec();
        tiff.extend_from_slice(&orientation.to_be_bytes());
        tiff.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        let mut out = jpeg[..2].to_vec();
        out.extend_from_slice(&[0xFF, 0xE1]);
        out.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&app1);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    #[test]
    fn raster_dimensions_applies_exif_orientation() {
        let img = image::RgbImage::from_pixel(32, 16, image::Rgb([255, 0, 0]));
        for tag in 1..=8 {
            let bytes = jpeg_with_orientation(img.clone(), tag);
            let reader =
                image::ImageReader::with_format(Cursor::new(&bytes), image::ImageFormat::Jpeg);
            let expected = if tag < 5 { (32, 16) } else { (16, 32) };
            assert_eq!(
                raster_dimensions(reader).unwrap(),
                expected,
                "EXIF orientation {tag}"
            );
        }
    }

    #[test]
    fn resize_premultiplies_exactly_once() {
        let img = image::RgbaImage::from_fn(4, 4, |x, _| {
            if x < 2 {
                image::Rgba([255, 0, 0, 255])
            } else {
                image::Rgba([0, 0, 0, 0])
            }
        });
        let p = prepare_canvas_rgba(img, false, 2).unwrap();
        assert_eq!((p.width, p.height), (2, 2));
        for px in p.rgba_premul.chunks_exact(4) {
            let (r, a) = (px[0] as i32, px[3] as i32);
            assert!(
                (r - a).abs() <= 2,
                "premul red must track alpha (single premultiply): {px:?}"
            );
        }
    }
}
