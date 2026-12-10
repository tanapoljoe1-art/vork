//! Install-time image sources. Render names resolve to slots in the material table.
use std::path::PathBuf;

/// A file's own colour description that cannot be read. 0.5.1 read none, and an explicit `color_space`
/// replaces the description, so the one fix is said once here, for every such cause, stills and footage alike.
#[derive(Debug)]
pub(crate) struct DeclaredColour { cause: String, image: Option<String> }
impl std::fmt::Display for DeclaredColour {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The decoder knows a file, not who reads it: each owner of a scene image's pictures names it (`for_image`).
        let field = self.image.as_ref().map_or_else(|| "the image's color_space".to_owned(), |name| vork_scene::v2::diagnostics::member(&vork_scene::v2::diagnostics::member("images", name), "color_space"));
        write!(f, "{}; 0.5.1 read no colour description: set {field} to \"sRGB\" (\"Linear Rec.709\" for an EXR or HDR) \
            for the 0.5.1 picture, or to the space the file is in; see vork help upgrade", self.cause)
    }
}
impl std::error::Error for DeclaredColour {}
pub(crate) fn declared_colour(cause: impl std::fmt::Display) -> anyhow::Error {
    anyhow::Error::new(DeclaredColour { cause: cause.to_string(), image: None })
}
/// Name the scene image a colour-description refusal belongs to. Its owners call this where they decode: the
/// installer of a program image, a resident media image on every frame, an environment's images. The nearest
/// owner's name stands. A hoisted inline image (`~…`) has no authored name.
pub(crate) fn for_image(mut error: anyhow::Error, name: &str) -> anyhow::Error {
    if !name.is_empty() && !name.starts_with('~') && let Some(declared) = error.downcast_mut::<DeclaredColour>()
        && declared.image.is_none() { declared.image = Some(name.to_owned()); }
    error
}
/// The authored location and remedy for a failed image read.
#[derive(Debug)]
pub(crate) struct DecodeLocation {
    path: PathBuf,
    what: &'static str,
    remedy: Option<&'static str>,
}
impl std::fmt::Display for DecodeLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.what, self.path.display())?;
        if let Some(remedy) = self.remedy {
            write!(f, "; {remedy}")?;
        }
        Ok(())
    }
}
impl DecodeLocation {
    pub(crate) fn image_info(path: PathBuf) -> Self {
        Self { path, what: "ask: read image info", remedy: Some("restore a readable image") }
    }
}
pub(crate) fn decode_context(error: anyhow::Error, what: &'static str, path: &std::path::Path) -> anyhow::Error {
    let remedy = (!error.is::<DeclaredColour>()).then_some("restore a valid image or correct its path");
    error.context(DecodeLocation { path: path.to_owned(), what, remedy })
}
pub(crate) fn warn_missing_image(path: &std::path::Path) {
    crate::warnings::dropped("missing_image", serde_json::json!({"file":path}),
        "using a 1x1 magenta texture; restore the image or correct its path.".into());
}

pub(crate) fn missing_image(path: &std::path::Path) -> image::DynamicImage {
    warn_missing_image(path);
    magenta_image()
}

pub(crate) fn magenta_image() -> image::DynamicImage {
    image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(1, 1,
        image::Rgba(vork_slang::registry::DIAGNOSTIC_MAGENTA_RGBA.to_le_bytes())))
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) enum TextureSource {
    File(PathBuf),
    Render(String),
    Media { name: String, file: PathBuf, time: Option<vork_time::Clock> },
    /// A picture of a canvas node, drawn by the 2D engine every frame.
    Canvas(String),
}
impl TextureSource {
    /// Render images are rendered again every frame; file images never change.
    pub(crate) fn changes_between_frames(&self) -> bool { matches!(self, Self::Render(_) | Self::Media {..} | Self::Canvas(_)) }
    /// These file decoders produce integer channels. Texture preparation normalizes
    /// their alpha, and the sampling and colour conversion paths preserve its range.
    pub(crate) fn has_unit_alpha(&self) -> bool {
        matches!(self, Self::File(path)
            if matches!(file_format(path), Ok(image::ImageFormat::Png | image::ImageFormat::Jpeg)))
    }
    pub(crate) fn scene(name: &str, image: &vork_scene::v2::Image) -> Self {
        if image.picture_of.is_some() { return Self::Canvas(name.into()); }
        match &image.render {
            Some(_) => Self::Render(name.into()),
            None => {
                let file = PathBuf::from(image.file.as_ref().expect("validated file image"));
                if crate::footage::is_media(&file) {Self::Media {name:name.into(),file,time:image.time.clone()}}
                else {Self::File(file)}
            },
        }
    }
}

fn file_format(path: &std::path::Path) -> image::ImageResult<image::ImageFormat> {
    image::ImageFormat::from_path(path)
}

/// Decode an image file at its native precision: 8/16-bit integer or 32-bit float
/// channels (PNG, JPEG, TIFF, Radiance HDR, OpenEXR), or IES photometry. Material,
/// program and environment images share this one decoder.
pub(crate) fn decode(
    path: &std::path::Path,
    bytes: &[u8],
    max_side: u32,
) -> anyhow::Result<image::DynamicImage> {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ies")) {
        return crate::ies::decode(bytes);
    }
    decode_format(file_format(path)?, bytes, max_side)
}

/// Decode colour into `destination`, the encoding the caller uploads: any of the working spaces. Explicit
/// declarations bypass embedded descriptions, including Non-Color data. Untagged identity paths retain their
/// native integer precision and exact bytes.
pub(crate) fn decode_color(
    path: &std::path::Path,
    bytes: &[u8],
    max_side: u32,
    explicit: Option<vork_scene::v2::ColorSpace>,
    destination: vork_scene::v2::WorkingColorSpace,
) -> anyhow::Result<image::DynamicImage> {
    crate::failure::contain("the colour decoder", || decode_color_impl(path,bytes,max_side,explicit,destination,false)).map(|(image,_)|image)
}

pub(crate) fn decode_color_format(
    format: image::ImageFormat,
    bytes: &[u8],
    max_side: u32,
    explicit: Option<vork_scene::v2::ColorSpace>,
    destination: vork_scene::v2::WorkingColorSpace,
) -> anyhow::Result<image::DynamicImage> {
    crate::failure::contain("the colour decoder", || {
        let (pixels, description) =
            prepare_format(format, bytes, max_side, explicit.is_none(), RasterColor::Native)?;
        finish_color(pixels, description, explicit, destination, false).map(|(image, _)| image)
    })
}
/// `decode_color`, with the colour type the file stores: its own precision, whatever conversion makes of it.
pub(crate) fn decode_color_stored(
    path: &std::path::Path,
    bytes: &[u8],
    max_side: u32,
    explicit: Option<vork_scene::v2::ColorSpace>,
    destination: vork_scene::v2::WorkingColorSpace,
) -> anyhow::Result<(image::DynamicImage, image::ColorType)> {
    crate::failure::contain("the colour decoder", || decode_color_impl(path,bytes,max_side,explicit,destination,false))
}
/// `decode_color` for an image that is light (an environment), and light is not negative. The file's own
/// negative samples refuse, judged on the stored samples before any conversion. A colour that conversion then
/// carries outside the upload's gamut (a wide-gamut image read into a narrower space has negative
/// coordinates) is limited to that gamut: its negative coordinates become zero. Data (Non-Color) is not colour.
pub(crate) fn decode_light(
    path: &std::path::Path,
    bytes: &[u8],
    max_side: u32,
    explicit: Option<vork_scene::v2::ColorSpace>,
    destination: vork_scene::v2::WorkingColorSpace,
) -> anyhow::Result<image::DynamicImage> {
    crate::failure::contain("the colour decoder", || decode_color_impl(path,bytes,max_side,explicit,destination,true)).map(|(image,_)|image)
}
/// Decode an upright still or numbered frame for canvas paint. The pattern owner keeps the
/// association and sizing policy, including straight texels for float canvases.
pub(crate) fn decode_canvas_paint(
    path: &std::path::Path, bytes: &[u8], max_side: u32, explicit: Option<vork_scene::v2::ColorSpace>,
) -> anyhow::Result<image::DynamicImage> {
    decode_canvas(path, bytes, max_side, explicit, vork_scene::v2::WorkingColorSpace::Srgb, RasterColor::CanvasPaint)
}

/// Canvas compositor textures use the canvas raster policy with floating-point working colour.
pub(crate) fn decode_canvas_graph(
    path: &std::path::Path,
    bytes: &[u8],
    max_side: u32,
    explicit: Option<vork_scene::v2::ColorSpace>,
    destination: vork_scene::v2::WorkingColorSpace,
) -> anyhow::Result<image::DynamicImage> {
    decode_canvas(path, bytes, max_side, explicit, destination, RasterColor::CanvasGraph)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RasterColor {
    Native,
    CanvasPaint,
    CanvasGraph,
    Material,
}

impl RasterColor {
    fn canvas(self) -> bool {
        matches!(self, Self::CanvasPaint | Self::CanvasGraph)
    }
}

pub(crate) enum ColourPixels {
    Raster(image::DynamicImage),
    MaterialHalf { width: u32, height: u32, pixels: Vec<u8> },
}

impl ColourPixels {
    fn raster(self) -> image::DynamicImage {
        match self {
            Self::Raster(image) => image,
            Self::MaterialHalf { .. } => unreachable!("only material textures request packed half"),
        }
    }
}

pub(crate) fn decode_material(
    path: &std::path::Path,
    bytes: &[u8],
    max_side: u32,
    explicit: Option<vork_scene::v2::ColorSpace>,
    destination: vork_scene::v2::WorkingColorSpace,
) -> anyhow::Result<ColourPixels> {
    crate::failure::contain("the colour decoder", || {
        let (decoded, description) = prepare(path, bytes, max_side, explicit.is_none(), RasterColor::Material)?;
        convert_described(decoded, description, explicit, destination, RasterColor::Material)
            .map_err(|error| describe_conversion_error(error, explicit))
    })
}

pub(crate) fn declared_working_space(
    space: vork_scene::v2::ColorSpace,
) -> Option<vork_scene::v2::WorkingColorSpace> {
    use vork_scene::v2::{ColorSpace as C, WorkingColorSpace as S};
    Some(match space {
        C::NonColor => return None,
        C::Srgb => S::Srgb,
        C::LinearRec709 => S::LinearRec709,
        C::LinearRec2020 => S::LinearRec2020,
        C::ACEScg => S::ACEScg,
        C::DisplayP3 => S::DisplayP3,
    })
}

fn describe_conversion_error(
    error: anyhow::Error,
    explicit: Option<vork_scene::v2::ColorSpace>,
) -> anyhow::Error {
    if explicit.is_some() || error.is::<DeclaredColour>() {
        error
    } else {
        declared_colour(format!("the image's colour description is not usable ({error:#})"))
    }
}

fn decode_canvas(
    path: &std::path::Path,
    bytes: &[u8],
    max_side: u32,
    explicit: Option<vork_scene::v2::ColorSpace>,
    destination: vork_scene::v2::WorkingColorSpace,
    color: RasterColor,
) -> anyhow::Result<image::DynamicImage> {
    crate::failure::contain("the colour decoder", || {
        let (decoded, description) = prepare(path, bytes, max_side, explicit.is_none(), color)?;
        convert_described(decoded, description, explicit, destination, color).map(ColourPixels::raster)
    })
}

/// Store a working-space channel in a half-float media texture.
pub(crate) fn media_half(value: f32) -> half::f16 {
    let max = crate::constants::HALF_FLOAT_MAX;
    // Preserve invalid source samples for downstream picture diagnostics.
    half::f16::from_f32(if value.is_finite() { value.clamp(-max, max) } else { value })
}

/// An upright canvas image in the paint's working encoding. PNG and JPEG use
/// the ordinary canvas decoder, including its embedded profile and orientation.
/// High precision inputs retain the compositor decoder's associated EXR values.
/// One upright file revision can supply the browser-style paint and the deep
/// material interpretation. Retain the source samples and their description.
pub(crate) struct PaintRaster {
    pixels: image::DynamicImage,
    description: Description,
}

impl PaintRaster {
    pub(crate) fn read(path: &std::path::Path, bytes: &[u8], describe: bool, limit: u32) -> anyhow::Result<Self> {
        crate::failure::contain("the colour decoder", || {
            let (pixels, description) = prepare(path, bytes, limit, describe, RasterColor::CanvasGraph)?;
            Ok(Self { pixels, description })
        })
    }

    pub(crate) fn material(&self, explicit: Option<vork_scene::v2::ColorSpace>, destination: vork_scene::v2::WorkingColorSpace) -> anyhow::Result<(image::DynamicImage,bool)> {
        let associated = self.description.format == Some(image::ImageFormat::OpenExr);
        let image = convert_described(self.pixels.clone(), self.description.clone(), explicit, destination, RasterColor::CanvasGraph)
            .map_err(|error| if explicit.is_some() || error.is::<DeclaredColour>() { error } else { declared_colour(error) })?
            .raster();
        Ok((image, associated))
    }

    pub(crate) fn direct(&self, explicit: Option<vork_scene::v2::ColorSpace>) -> anyhow::Result<image::DynamicImage> {
        convert_described(self.pixels.clone(), self.description.clone(), explicit, vork_scene::v2::WorkingColorSpace::Srgb, RasterColor::CanvasPaint)
            .map(ColourPixels::raster)
    }
}

/// Whether a float image has a colour sample that is not light: negative, or not finite.
fn not_light(image: &image::DynamicImage) -> bool {
    let bad = |v: &f32| !(*v >= 0. && v.is_finite());
    match image {
        image::DynamicImage::ImageRgb32F(pixels) => pixels.pixels().any(|p| p.0.iter().any(bad)),
        image::DynamicImage::ImageRgba32F(pixels) => pixels.pixels().any(|p| p.0[..3].iter().any(bad)),
        _ => false,
    }
}
/// Negative colour coordinates limited to zero (`decode_light`). Only those: a value that is not finite stays
/// as it is, for the consumer to refuse.
pub(crate) fn limit_to_gamut(image: image::DynamicImage) -> image::DynamicImage {
    let negative = |v: &f32| *v < 0.;
    let any = match &image {
        image::DynamicImage::ImageRgb32F(pixels) => pixels.pixels().any(|p| p.0.iter().any(negative)),
        image::DynamicImage::ImageRgba32F(pixels) => pixels.pixels().any(|p| p.0[..3].iter().any(negative)),
        _ => false,
    };
    if !any {return image;}
    let mut pixels = image.into_rgba32f();
    for pixel in pixels.pixels_mut() {for value in &mut pixel.0[..3] {if *value < 0. {*value = 0.;}}}
    image::DynamicImage::ImageRgba32F(pixels)
}
/// What a file says about its own colour, as its format holds it.
#[derive(Clone, Default)]
struct Description {
    /// The decoder's format, absent for IES photometry.
    format: Option<image::ImageFormat>,
    /// A named space: PNG cICP, or an EXR's `vork:color_space`.
    named: Option<vork_scene::v2::WorkingColorSpace>,
    /// An embedded ICC profile.
    icc: Option<Vec<u8>>,
    /// The PNG sRGB chunk.
    srgb: bool,
    chromaticities: Option<Chromaticities>,
    /// The file gamma: PNG gAMA; one for EXR.
    gamma: Option<f32>,
}

#[derive(Clone)]
enum Chromaticities {
    Png(png::SourceChromaticities),
    /// CIE xy of red, green, blue and white.
    Exr([[f32; 2]; 4]),
}

fn usable_png_chromaticities(points: [(png::ScaledFloat, png::ScaledFloat); 4]) -> bool {
    let points = points.map(|(x, y)| [i64::from(x.into_scaled()), i64::from(y.into_scaled())]);
    let one = png::ScaledFloat::SCALING as i64;
    if points.iter().any(|&[x, y]| y == 0 || x + y > one) {
        return false;
    }

    // The triangle area gives the basis determinant up to a nonzero
    // factor. Substituting white for a primary gives that scale's numerator.
    let area = |[ax, ay]: [i64; 2], [bx, by]: [i64; 2], [cx, cy]: [i64; 2]| {
        (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    };
    let [red, green, blue, white] = points;
    area(red, green, blue) != 0
        && area(white, green, blue) != 0
        && area(red, white, blue) != 0
        && area(red, green, white) != 0
}

/// One preparation of an image for the colour decoder: its bounds, its own description (read only when
/// `describe`: a declaration makes it irrelevant) and its stored pixels. One image decoder supplies the size,
/// the ICC profile and the pixels. The image crate's decoders do not expose a PNG's colour chunks or an EXR's
/// attributes, so those come from one read of the format's header, which also bounds an EXR's data windows;
/// it stands where the dimensions-only decoder of `bounded` stands for other callers.
fn prepare(path: &std::path::Path, bytes: &[u8], max_side: u32, describe: bool, color: RasterColor) -> anyhow::Result<(image::DynamicImage, Description)> {
    let paint = color == RasterColor::CanvasPaint;
    let format = if color.canvas() { vork_std::hdr::guess_format(bytes) } else { file_format(path) };
    if !paint && format.is_err() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ies")) {
        return Ok((crate::ies::decode(bytes)?, Description::default()));
    }
    prepare_format(format?, bytes, max_side, describe, color)
}

fn prepare_format(
    format: image::ImageFormat,
    bytes: &[u8],
    max_side: u32,
    describe: bool,
    color: RasterColor,
) -> anyhow::Result<(image::DynamicImage, Description)> {
    use image::ImageDecoder;
    use vork_scene::v2::WorkingColorSpace as S;
    let canvas = color.canvas();
    let paint = color == RasterColor::CanvasPaint;
    let mut description = Description { format: Some(format), ..Default::default() };
    if format == image::ImageFormat::OpenExr {
        // The EXR decoder allocates each part's data window, which a header may place far outside the image
        // it displays.
        let metadata = exr::meta::MetaData::read_from_buffered(bytes, false)?;
        for header in &metadata.headers {
            side(max_side, "data window", header.layer_size.width(), header.layer_size.height())?;
        }
        let grey = ExrGrey::find(&metadata)?;
        if describe {
            // The part the pixels come from: the image decoder reads the first non-deep part with R, G and B.
            let part = match &grey {
                Some(grey) => metadata.headers.get(grey.part),
                None => metadata.headers.iter().find(|header| !header.deep && ExrGrey::has_rgb(header)),
            };
            description.chromaticities = part.and_then(|h|h.shared_attributes.chromaticities)
                .map(|c| Chromaticities::Exr([c.red,c.green,c.blue,c.white].map(|xy|[xy.0,xy.1])));
            description.gamma = Some(1.);
            if let Some(exr::meta::attribute::AttributeValue::Text(space)) = part
                .and_then(|h|h.own_attributes.other.get(&exr::meta::attribute::Text::from("vork:color_space"))) {
                description.named = Some(serde_json::from_value(serde_json::Value::String(space.to_string()))
                    .map_err(|_|declared_colour(format!("the EXR names its colour encoding {space}, which is not read")))?);
            }
        }
        if let Some(grey) = grey {
            side(max_side, "image", grey.size.0, grey.size.1)?;
            return Ok((grey.decode(bytes)?, description));
        }
    }
    if describe && format == image::ImageFormat::Png {
        let reader = png_decoder(bytes).read_info()?;
        let info = reader.info();
        check_png_iccp(bytes, info.icc_profile.is_some())?;
        description.srgb = info.srgb.is_some();
        description.gamma = info.gama_chunk.map(|g| g.into_value());
        description.chromaticities = info.chrm_chunk.map(Chromaticities::Png);
        // PNG Third Edition: cICP takes precedence over ICC and legacy chunks.
        if let Some(cicp) = info.coding_independent_code_points {
            let named = match (cicp.matrix_coefficients, cicp.is_video_full_range_image,
                cicp.color_primaries, cicp.transfer_function) {
                (0,true,1,13) => Ok(S::Srgb),
                (0,true,12,13) => Ok(S::DisplayP3),
                (0,true,1,8) => Ok(S::LinearRec709),
                (0,true,9,8) => Ok(S::LinearRec2020),
                (0,true,_,16|18) => Err(declared_colour("the image is tagged PQ or HLG, which is not decoded yet")),
                (0,true,_,_) => Err(declared_colour(format!("the image's cICP tag (primaries {}, transfer {}) is not read yet",cicp.color_primaries,cicp.transfer_function))),
                _ => Err(declared_colour("the image's cICP tag is not full-range RGB, which is not read")),
            };
            description.named = match named {
                Ok(space) => Some(space),
                // Preserve paint's ICC-or-stored reading for unsupported tags.
                Err(_) if canvas => {
                    description.gamma = None;
                    description.chromaticities = None;
                    None
                }
                Err(error) => return Err(error),
            };
        }
    }
    let mut decoder = bounded_decoder(format, bytes, max_side, paint)?;
    if describe && description.named.is_none() {
        description.icc = if canvas { decoder.icc_profile().ok().flatten() } else { decoder.icc_profile()? };
    }
    let orientation = canvas.then(|| moda_assets::decode::raster_orientation(&mut decoder));
    let mut decoded = image::DynamicImage::from_decoder(decoder)?;
    if let Some(orientation) = orientation { decoded.apply_orientation(orientation); }
    Ok((decoded, description))
}
fn decode_color_impl(path:&std::path::Path,bytes:&[u8],max_side:u32,explicit:Option<vork_scene::v2::ColorSpace>,destination:vork_scene::v2::WorkingColorSpace,light:bool) -> anyhow::Result<(image::DynamicImage, image::ColorType)> {
    let (decoded, description) = prepare(path, bytes, max_side, explicit.is_none(), RasterColor::Native)?;
    finish_color(decoded, description, explicit, destination, light)
}

fn finish_color(
    decoded: image::DynamicImage,
    description: Description,
    explicit: Option<vork_scene::v2::ColorSpace>,
    destination: vork_scene::v2::WorkingColorSpace,
    light: bool,
) -> anyhow::Result<(image::DynamicImage, image::ColorType)> {
    let stored = decoded.color();
    // Light is finite and not negative. The file's own samples are judged here, as stored, before a conversion
    // can hide them; what conversion then carries outside the gamut is limited to it.
    let light = light && explicit != Some(vork_scene::v2::ColorSpace::NonColor);
    anyhow::ensure!(!(light && not_light(&decoded)), "the image has negative or non-finite colour samples; environment radiance must be finite and nonnegative");
    // Without a declaration the pixels are decoded by now: what fails here is the reading of the file's description.
    let image = convert_described(decoded, description, explicit, destination, RasterColor::Native)
        .map_err(|error| describe_conversion_error(error, explicit))?
        .raster();
    Ok((if light {limit_to_gamut(image)} else {image}, stored))
}

/// Whether an ICC profile describes sRGB itself, read from what the profile holds: a matrix profile (no
/// lookup tables, which a transform would use instead) whose colourants are sRGB's and whose curves are the
/// sRGB curve; a grey profile needs the curve alone. Each is compared in the precision a profile stores it:
/// colourants within 0.002 in XYZ. That is the equivalence policy: makers of sRGB profiles adapt the same
/// primaries to D50 with differently rounded white points and matrices, and their profiles (LittleCMS's
/// built-in one among them, measured on an L4 as identical pictures) sit within it, while the nearest other
/// space in use, Display P3, is 0.08 away;
/// a parametric curve by its parameters, a sampled curve at every one of its samples within two 16-bit steps.
fn icc_has_srgb_transfer(profile: &moxcms::ColorProfile) -> bool {
    use moxcms::{DataColorSpace, ToneReprCurve};
    let srgb = |curve: &Option<ToneReprCurve>| match curve {
        Some(ToneReprCurve::Parametric(p)) => matches!(p.len(), 5 | 7)
            && p[..5].iter().zip([2.4, 1. / 1.055, 0.055 / 1.055, 1. / 12.92, 0.04045]).all(|(a, b): (&f32, f32)| (a - b).abs() < 1e-4)
            && p[5..].iter().all(|v| v.abs() < 1e-6),
        Some(ToneReprCurve::Lut(samples)) => samples.len() >= 256 && samples.iter().enumerate()
            .all(|(i, sample)| (f32::from(*sample) - decode_srgb(i as f32 / (samples.len() - 1) as f32) * 65535.).abs() <= 2.),
        None => false,
    };
    if profile.lut_a_to_b_perceptual.is_some() || profile.lut_a_to_b_colorimetric.is_some() || profile.lut_a_to_b_saturation.is_some() {return false;}
    if profile.color_space == DataColorSpace::Gray {return srgb(&profile.gray_trc);}
    profile.color_space == DataColorSpace::Rgb
        && srgb(&profile.red_trc) && srgb(&profile.green_trc) && srgb(&profile.blue_trc)
}

fn icc_is_srgb(profile: &moxcms::ColorProfile) -> bool {
    use moxcms::{DataColorSpace, TransferCharacteristics};
    // The RGB conversion fast path also needs matching primaries and curves.
    if profile.cicp.as_ref().is_some_and(|cicp| cicp.transfer_characteristics != TransferCharacteristics::Srgb
        || cicp.color_primaries != moxcms::CicpColorPrimaries::Bt709) {return false;}
    if !icc_has_srgb_transfer(profile) { return false; }
    if profile.color_space == DataColorSpace::Gray { return true; }
    let reference = moxcms::ColorProfile::new_srgb();
    let same = |a: moxcms::Xyzd, b: moxcms::Xyzd| (a.x - b.x).abs() < 2e-3 && (a.y - b.y).abs() < 2e-3 && (a.z - b.z).abs() < 2e-3;
    same(profile.red_colorant, reference.red_colorant) && same(profile.green_colorant, reference.green_colorant) && same(profile.blue_colorant, reference.blue_colorant)
}
/// The stored image converted into the upload encoding by what describes it: the declaration, else the file.
fn convert_described(decoded:image::DynamicImage,description:Description,explicit:Option<vork_scene::v2::ColorSpace>,destination:vork_scene::v2::WorkingColorSpace,color:RasterColor) -> anyhow::Result<ColourPixels> {
    use vork_scene::v2::WorkingColorSpace as S;
    use ColourPixels::Raster;
    let paint = color == RasterColor::CanvasPaint;
    let canvas = color.canvas();
    // EXR pixels are stored associated, and stay so.
    let associated = description.format == Some(image::ImageFormat::OpenExr);
    let pack_half = color == RasterColor::Material && description.format == Some(image::ImageFormat::Png)
        && decoded.color().bytes_per_pixel() == 2 * decoded.color().channel_count();
    let convert = |image, source: S, destination| {
        let conversion = source.conversion(destination);
        if conversion.is_identity() {
            Ok(Raster(image))
        } else if pack_half {
            convert_png16_half(&image, destination == S::Srgb, |rgb| conversion.apply(rgb))
        } else if paint {
            Ok(Raster(image::DynamicImage::ImageRgba8(map_straight_rgba8(std::borrow::Cow::Owned(image), |rgb| conversion.apply(rgb)))))
        } else {
            Ok(Raster(convert_associated_image(image, source, destination, associated)))
        }
    };
    if let Some(explicit) = explicit {
        return match declared_working_space(explicit) {
            Some(source) => convert(decoded, source, destination),
            None => Ok(Raster(decoded)),
        };
    }
    let Some(format) = description.format else {return Ok(Raster(decoded))};
    let Description {named: source, icc: profile, srgb: tagged_srgb, chromaticities, gamma, ..} = description;
    if let Some(source) = source {return convert(decoded,source,destination);}
    if let Some(icc) = profile {
        if paint {
            let source = decoded.color();
            let mut pixels = decoded.into_rgba8();
            // Canvas paints have always accepted an unusable profile as stored
            // sRGB. The 8-bit transform also preserves the paint's ICC rounding.
            let _ = apply_icc_to_srgb(pixels.as_mut(), &icc, source);
            return Ok(Raster(image::DynamicImage::ImageRgba8(pixels)));
        }
        return match convert_icc(&decoded, &icc, destination, pack_half) {
            Ok(Some(image)) => Ok(image),
            Ok(None) => convert(decoded, S::Srgb, destination),
            Err(_) if canvas => convert(decoded, S::Srgb, destination),
            Err(error) => Err(error),
        };
    }
    if tagged_srgb {return convert(decoded,S::Srgb,destination);}
    if chromaticities.is_some() || gamma.is_some() {
        let primaries = match chromaticities {
            Some(Chromaticities::Png(c)) => {
                let points = [c.red, c.green, c.blue, c.white];
                if canvas && !usable_png_chromaticities(points) {
                    return convert(decoded, S::Srgb, destination);
                }
                points.map(|(x, y)| [x.into_value(), y.into_value()])
            }
            Some(Chromaticities::Exr(xy)) => xy,
            None => S::LinearRec709.chromaticities(),
        };
        anyhow::ensure!(gamma.is_none_or(|g|g.is_finite() && g > 0.), "image gamma must be positive");
        // The description resolved: Rec.709 primaries with no gamma are sRGB, with gamma one linear Rec.709.
        // Those are named spaces, converted (or left as they are) like any other.
        let identity = primaries.iter().flatten().zip(S::LinearRec709.chromaticities().iter().flatten()).all(|(a,b)|(a-b).abs()<1e-5);
        if identity && gamma.is_none() {return convert(decoded,S::Srgb,destination);}
        if identity && gamma == Some(1.) {return convert(decoded,S::LinearRec709,destination);}
        let matrix = match chromaticities_to_rec709(primaries) {
            Err(_) if canvas && format == image::ImageFormat::Png => {
                return convert(decoded, S::Srgb, destination);
            }
            result => result?,
        };
        let encode = S::LinearRec709.conversion(destination);
        let convert = |rgb: [f32; 3]| {
            let rgb = rgb.map(|v|gamma.map_or_else(||decode_srgb(v),|g|v.signum()*v.abs().powf(1./g)));
            encode.apply((matrix * glam::Vec3::from_array(rgb)).to_array())
        };
        if pack_half {
            return convert_png16_half(&decoded, destination == S::Srgb, convert);
        }
        if paint {
            return Ok(Raster(image::DynamicImage::ImageRgba8(map_straight_rgba8(std::borrow::Cow::Owned(decoded), convert))));
        }
        let mut pixels = decoded.to_rgba32f();
        for pixel in pixels.pixels_mut() {
            let alpha = if associated && (gamma != Some(1.) || !destination.is_linear()) {pixel[3]} else {1.};
            let rgb = [pixel[0],pixel[1],pixel[2]].map(|v|if alpha>0. {v/alpha} else {0.});
            pixel.0[..3].copy_from_slice(&convert(rgb).map(|v|v*alpha));
        }
        return Ok(Raster(image::DynamicImage::ImageRgba32F(pixels)));
    }
    let fallback = if matches!(format,image::ImageFormat::OpenExr|image::ImageFormat::Hdr) {S::LinearRec709} else {S::Srgb};
    convert(decoded,fallback,destination)
}

fn convert_icc(
    decoded: &image::DynamicImage,
    icc: &[u8],
    destination: vork_scene::v2::WorkingColorSpace,
    pack_half: bool,
) -> anyhow::Result<Option<ColourPixels>> {
    use vork_scene::v2::WorkingColorSpace as S;
    use moxcms::{ColorProfile, DataColorSpace, Layout, TransformOptions};
    let profile = ColorProfile::new_from_slice(icc)?;
    if !matches!(profile.color_space,DataColorSpace::Rgb|DataColorSpace::Gray) {
        return Err(declared_colour("the image's ICC profile is not RGB or grey (CMYK, for one), which is not read"));
    }
    if profile.cicp.as_ref().is_some_and(|cicp|matches!(cicp.transfer_characteristics,moxcms::TransferCharacteristics::Smpte2084|moxcms::TransferCharacteristics::Hlg)) {
        return Err(declared_colour("the image is tagged PQ or HLG, which is not decoded yet"));
    }
    let gray = profile.color_space == DataColorSpace::Gray;
    // A profile that describes sRGB itself changes nothing: the image is an sRGB image, and keeps its samples
    // and their precision, as one with an sRGB chunk does.
    if icc_is_srgb(&profile) {return Ok(None);}
    let transform = profile.create_transform_f32(if gray {Layout::GrayAlpha} else {Layout::Rgba}, &ColorProfile::new_srgb(), Layout::Rgba, TransformOptions {allow_extended_range_rgb_xyz:true,prefer_fixed_point:false,..Default::default()})?;
    let to_destination = S::Srgb.conversion(destination);
    if pack_half {
        let mut pixels = Vec::with_capacity(decoded.width() as usize * decoded.height() as usize * 8);
        // ICC transforms run in small batches so only the half texture is image-sized.
        const BATCH: usize = 256;
        let channels = if gray { 2 } else { 4 };
        let mut input = [0.; 4 * BATCH];
        let mut output = [0.; 4 * BATCH];
        let mut source = png16_rgba(decoded);
        loop {
            let mut count = 0;
            for row in input.chunks_exact_mut(channels).take(BATCH) {
                let Some([r, g, b, a]) = source.next() else { break };
                if gray { row.copy_from_slice(&[r, a]); }
                else { row.copy_from_slice(&[r, g, b, a]); }
                count += 1;
            }
            if count == 0 { break; }
            transform.transform(&input[..count * channels], &mut output[..count * 4])?;
            for (pixel, original) in output[..count * 4].chunks_exact(4).zip(input.chunks_exact(channels)) {
                let [r, g, b] = to_destination.apply([pixel[0], pixel[1], pixel[2]]);
                push_material_half(&mut pixels, [r, g, b, original[channels - 1]], destination == S::Srgb)?;
            }
        }
        return Ok(Some(ColourPixels::MaterialHalf { width: decoded.width(), height: decoded.height(), pixels }));
    }
    let input = decoded.to_rgba32f();
    let mut output = input.clone();
    if gray {
        let channels:Vec<f32> = input.pixels().flat_map(|p|[p[0],p[3]]).collect();
        transform.transform(&channels,output.as_mut())?;
    } else {transform.transform(input.as_raw(), output.as_mut())?;}
    // The transform's result is sRGB code values.
    for (original,pixel) in input.pixels().zip(output.pixels_mut()) {
        pixel[3] = original[3];
        if !to_destination.is_identity() {
            let rgb = to_destination.apply([pixel[0],pixel[1],pixel[2]]);
            pixel.0[..3].copy_from_slice(&rgb);
        }
    }
    Ok(Some(ColourPixels::Raster(image::DynamicImage::ImageRgba32F(output))))
}

/// ICC -> sRGB in place on straight-alpha RGBA8 (alpha passes through).
fn apply_icc_to_srgb(rgba: &mut [u8], icc: &[u8], source: image::ColorType) -> anyhow::Result<()> {
    use anyhow::Context as _;
    use moxcms::{ColorProfile, DataColorSpace, Layout, TransformOptions};
    anyhow::ensure!(rgba.len() % 4 == 0, "ICC input must contain whole RGBA pixels");
    let src = ColorProfile::new_from_slice(icc).context("ICC parse")?;
    let gray = src.color_space == DataColorSpace::Gray;
    anyhow::ensure!(!gray || !source.has_color(), "gray ICC profile requires grayscale pixels");
    let dst = ColorProfile::new_srgb();
    let transform = src
        .create_transform_8bit(
            if gray { Layout::GrayAlpha } else { Layout::Rgba },
            &dst,
            Layout::Rgba,
            TransformOptions::default(),
        )
        .context("ICC transform build")?;
    let mut input = [0; 16 * 1024];
    for output in rgba.chunks_mut(input.len()) {
        let input = if gray {
            let input = &mut input[..output.len() / 2];
            for (gray_alpha, rgba) in input.chunks_exact_mut(2).zip(output.chunks_exact(4)) {
                gray_alpha.copy_from_slice(&[rgba[0], rgba[3]]);
            }
            input
        } else {
            let input = &mut input[..output.len()];
            input.copy_from_slice(output);
            input
        };
        transform.transform(input, output).context("ICC transform apply")?;
    }
    Ok(())
}

fn png16_rgba(image: &image::DynamicImage) -> Box<dyn Iterator<Item = [f32; 4]> + '_> {
    use image::DynamicImage::*;
    let rgba = |codes: [u16; 4]| codes.map(|code| f32::from(code) / 65535.);
    match image {
        ImageLuma16(image) => Box::new(image.pixels().map(move |p| rgba([p[0], p[0], p[0], u16::MAX]))),
        ImageLumaA16(image) => Box::new(image.pixels().map(move |p| rgba([p[0], p[0], p[0], p[1]]))),
        ImageRgb16(image) => Box::new(image.pixels().map(move |p| rgba([p[0], p[1], p[2], u16::MAX]))),
        ImageRgba16(image) => Box::new(image.pixels().map(move |p| rgba(p.0))),
        _ => unreachable!("PNG16 colour conversion requires integer 16-bit pixels"),
    }
}

fn push_material_half(pixels: &mut Vec<u8>, [r, g, b, a]: [f32; 4], srgb: bool) -> anyhow::Result<()> {
    anyhow::ensure!([r, g, b, a].into_iter().all(f32::is_finite), "image texels must be finite");
    let [r, g, b] = if srgb { [r, g, b].map(decode_srgb) } else { [r, g, b] };
    let max = crate::constants::HALF_FLOAT_MAX;
    for v in [r, g, b, a] {
        pixels.extend_from_slice(&half::f16::from_f32(v.clamp(-max, max)).to_bits().to_ne_bytes());
    }
    Ok(())
}

fn convert_png16_half(
    image: &image::DynamicImage,
    srgb: bool,
    convert: impl Fn([f32; 3]) -> [f32; 3],
) -> anyhow::Result<ColourPixels> {
    let (width, height) = (image.width(), image.height());
    let pixels = pack_material_half(width, height, png16_rgba(image), srgb, convert)?;
    Ok(ColourPixels::MaterialHalf { width, height, pixels })
}

pub(crate) fn pack_material_half(
    width: u32,
    height: u32,
    source: impl Iterator<Item = [f32; 4]>,
    srgb: bool,
    convert: impl Fn([f32; 3]) -> [f32; 3],
) -> anyhow::Result<Vec<u8>> {
    let mut pixels = Vec::with_capacity(width as usize * height as usize * 8);
    for [r, g, b, a] in source {
        let [r, g, b] = convert([r, g, b]);
        push_material_half(&mut pixels, [r, g, b, a], srgb)?;
    }
    Ok(pixels)
}

/// Convert straight SDR source samples into the paint upload without an
/// intermediate float image. Preserve 16-bit input precision until quantization.
pub(super) fn map_straight_rgba8(decoded: std::borrow::Cow<'_, image::DynamicImage>, convert: impl Fn([f32; 3]) -> [f32; 3]) -> image::RgbaImage {
    use image::{DynamicImage as D, Pixel, Rgba};

    let quantize = |v: f32| (v.min(1.).max(0.) * 255.).round() as u8;
    let convert_pixel = |[r, g, b, a]: [f32; 4], max: f32| {
        let [r, g, b] = convert([r / max, g / max, b / max]).map(quantize);
        Rgba([r, g, b, quantize(a / max)])
    };
    macro_rules! convert_pixels {
        ($pixels:expr) => {{
            let pixels = $pixels;
            image::RgbaImage::from_fn(pixels.width(), pixels.height(), |x, y| {
                convert_pixel(pixels.get_pixel(x, y).to_rgba().0.map(f32::from), 65535.)
            })
        }};
    }
    match decoded.as_ref() {
        D::ImageLuma16(pixels) => convert_pixels!(pixels),
        D::ImageLumaA16(pixels) => convert_pixels!(pixels),
        D::ImageRgb16(pixels) => convert_pixels!(pixels),
        D::ImageRgba16(pixels) => convert_pixels!(pixels),
        _ => {
            let mut pixels = match decoded {
                std::borrow::Cow::Owned(image) => image.into_rgba8(),
                std::borrow::Cow::Borrowed(image) => image.to_rgba8(),
            };
            for pixel in pixels.pixels_mut() {
                *pixel = convert_pixel(pixel.0.map(f32::from), 255.);
            }
            pixels
        }
    }
}

/// Convert an image's colour between two spaces. `associated`: its colour is multiplied by alpha (EXR); a
/// change of primaries alone commutes with that, a transfer curve does not, so the colour is unassociated
/// around it. The same space leaves the image as it is, in its own precision.
fn convert_associated_image(decoded:image::DynamicImage,source:vork_scene::v2::WorkingColorSpace,destination:vork_scene::v2::WorkingColorSpace,associated:bool)->image::DynamicImage {
    let conversion=source.conversion(destination);
    if conversion.is_identity() {return decoded;}
    let around_alpha=associated && !(source.is_linear() && destination.is_linear());
    let mut pixels=decoded.to_rgba32f();
    for pixel in pixels.pixels_mut() {
        let alpha=if around_alpha {pixel[3]} else {1.};
        let rgb=[pixel[0],pixel[1],pixel[2]].map(|v|if alpha>0. {v/alpha} else {0.});
        pixel.0[..3].copy_from_slice(&conversion.apply(rgb).map(|v|v*alpha));
    }
    image::DynamicImage::ImageRgba32F(pixels)
}

/// Convert an image of straight colour between two spaces.
pub(crate) fn convert_image(decoded: image::DynamicImage, source: vork_scene::v2::WorkingColorSpace, destination: vork_scene::v2::WorkingColorSpace) -> image::DynamicImage {
    convert_associated_image(decoded,source,destination,false)
}

/// CIE xy primaries to linear Rec.709, with Bradford white adaptation.
fn chromaticities_to_rec709(xy: [[f32;2];4]) -> anyhow::Result<glam::Mat3> {
    use glam::{Mat3,Vec3};
    fn basis(xy: [[f32;2];4]) -> anyhow::Result<(Mat3,Vec3)> {
        anyhow::ensure!(xy.iter().flatten().all(|v|v.is_finite()) && xy.iter().all(|v|v[1] != 0.), "invalid image chromaticities");
        let xyz = xy.map(|[x,y]|Vec3::new(x/y,1.,(1.-x-y)/y));
        let unscaled = Mat3::from_cols(xyz[0],xyz[1],xyz[2]);
        anyhow::ensure!(unscaled.determinant().abs()>1e-10,"singular image chromaticities");
        let scale = unscaled.inverse()*xyz[3];
        Ok((unscaled*Mat3::from_diagonal(scale),xyz[3]))
    }
    let (source,white) = basis(xy)?;
    let (destination,d65) = basis(vork_scene::v2::WorkingColorSpace::LinearRec709.chromaticities())?;
    let bradford = Mat3::from_cols_array(&[0.8951,-0.7502,0.0389,0.2664,1.7135,-0.0685,-0.1614,0.0367,1.0296]);
    let cone = bradford*white;
    anyhow::ensure!(cone.abs().min_element()>1e-10,"invalid image white point");
    let adaptation = bradford.inverse()*Mat3::from_diagonal((bradford*d65)/cone)*bradford;
    let matrix = destination.inverse()*adaptation*source;
    anyhow::ensure!(matrix.is_finite(),"invalid image colour conversion");
    Ok(matrix)
}

/// The raster image decoder for scene and glTF images. Each image uploads as one
/// texture, so a side beyond the device's `max_side` is refused from the header,
/// before any pixel is decoded. Upstream decoders panic on some malformed files;
/// that is returned as an error.
pub(crate) fn decode_format(
    format: image::ImageFormat,
    bytes: &[u8],
    max_side: u32,
) -> anyhow::Result<image::DynamicImage> {
    crate::failure::contain("the image decoder", || {
        Ok(match bounded(format, bytes, max_side)? {
            Bounded::Image(decoder) => image::DynamicImage::from_decoder(decoder)?,
            Bounded::ExrGrey(grey) => grey.decode(bytes)?,
        })
    })
}

pub(crate) fn png16_header(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR") && bytes.get(24) == Some(&16)
}

/// PNG's decoder already writes native-endian channels into a byte slice.
/// Read 16-bit material PNGs directly into the layout used by the decoded
/// cache and installer, avoiding DynamicImage's alignment-changing copy.
pub(crate) fn decode_png16_bytes(
    bytes: &[u8],
    max_side: u32,
) -> anyhow::Result<Option<(u32, u32, image::ColorType, Vec<u8>)>> {
    use image::ImageDecoder;
    // The PNG IHDR bit-depth byte. Other PNGs and malformed short headers
    // continue through the standard decoder.
    if !png16_header(bytes) {
        return Ok(None);
    }
    crate::failure::contain("the image decoder", || {
        let decoder = bounded_decoder(image::ImageFormat::Png, bytes, max_side, false)?;
        let (width, height) = decoder.dimensions();
        let color = decoder.color_type();
        let length = usize::try_from(decoder.total_bytes())?;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(length)?;
        pixels.resize(length, 0);
        decoder.read_image(pixels.as_mut_slice())?;
        Ok(Some((width, height, color, pixels)))
    })
}

/// Size and channels from the header alone (glTF images whose pixels are cached),
/// with the same format and bounds as `decode_format`.
pub(crate) fn header(
    format: image::ImageFormat,
    bytes: &[u8],
    max_side: u32,
) -> anyhow::Result<(u32, u32, image::ColorType)> {
    use image::ImageDecoder;
    crate::failure::contain("the image decoder", || {
        Ok(match bounded(format, bytes, max_side)? {
            Bounded::Image(decoder) => {
                let (width, height) = decoder.dimensions();
                (width, height, decoder.color_type())
            }
            Bounded::ExrGrey(grey) => (grey.size.0 as u32, grey.size.1 as u32, grey.color()),
        })
    })
}

/// UsdUVTexture auto uses the file's transfer hint, then its channel layout
/// and bit depth. Only the transfer curve applies to scalar connections.
pub(crate) fn usd_auto_srgb(format: image::ImageFormat, bytes: &[u8]) -> anyhow::Result<bool> {
    use image::ImageDecoder;
    let icc_srgb = |bytes: &[u8]| {
        let profile = moxcms::ColorProfile::new_from_slice(bytes).ok()?;
        Some(profile.cicp.as_ref().map_or_else(
            || icc_has_srgb_transfer(&profile),
            |cicp| cicp.transfer_characteristics == moxcms::TransferCharacteristics::Srgb,
        ))
    };
    if format == image::ImageFormat::Png {
        let reader = png_decoder(bytes).read_info()?;
        let info = reader.info();
        check_png_iccp(bytes, info.icc_profile.is_some())?;
        if let Some(cicp) = info.coding_independent_code_points
            && cicp.matrix_coefficients == 0 && cicp.is_video_full_range_image
            && cicp.transfer_function != 2
        {
            return Ok(cicp.transfer_function == 13);
        }
        if info.srgb.is_some() {
            return Ok(true);
        }
        if let Some(srgb) = info.icc_profile.as_deref().and_then(icc_srgb) {
            return Ok(srgb);
        }
        if let Some(gamma) = info.gama_chunk.map(|g| g.into_value()) {
            // Use the same recognized PNG gamma ranges as OpenUSD's HioStb reader.
            if (gamma - 0.45455).abs() < 0.1 {
                return Ok(true);
            }
            if (gamma - 1.).abs() < 0.1 {
                return Ok(false);
            }
        }
        // PLTE entries are RGB8 regardless of the bit depth of their indices.
        return Ok(info.color_type == png::ColorType::Indexed
            || (info.bit_depth == png::BitDepth::Eight
                && matches!(info.color_type, png::ColorType::Rgb | png::ColorType::Rgba)));
    }
    // Float channels hold linear values: OpenUSD's auto reads an OpenEXR raw.
    if format == image::ImageFormat::OpenExr {
        return Ok(false);
    }
    let mut decoder = vork_std::hdr::open_decoder(format, bytes, metadata_limits())?;
    Ok(decoder.icc_profile()?.as_deref().and_then(icc_srgb).unwrap_or_else(|| {
        matches!(decoder.color_type(), image::ColorType::Rgb8 | image::ColorType::Rgba8)
    }))
}

#[cfg(test)]
#[test]
fn usd_auto_srgb_uses_png_metadata_before_storage_layout() -> anyhow::Result<()> {
    let infer = |color, depth, gamma: Option<f32>| -> anyhow::Result<bool> {
        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, 1, 1);
        encoder.set_color(color);
        encoder.set_depth(depth);
        if let Some(gamma) = gamma {
            encoder.set_source_gamma(png::ScaledFloat::new(gamma));
        }
        if color == png::ColorType::Indexed {
            encoder.set_palette(vec![128, 64, 32]);
        }
        let bytes_per_channel = if depth == png::BitDepth::Sixteen { 2 } else { 1 };
        encoder.write_header()?.write_image_data(&vec![0; color.samples() * bytes_per_channel])?;
        usd_auto_srgb(image::ImageFormat::Png, &bytes)
    };
    use png::{BitDepth::{Eight, Sixteen}, ColorType::{GrayscaleAlpha, Rgb, Rgba}};
    for depth in [png::BitDepth::One, png::BitDepth::Two, png::BitDepth::Four, Eight] {
        assert!(infer(png::ColorType::Indexed, depth, None)?);
        assert!(!infer(png::ColorType::Indexed, depth, Some(1.))?);
    }
    assert!(infer(Rgb, Eight, None)?);
    assert!(infer(Rgba, Eight, None)?);
    assert!(!infer(Rgba, Eight, Some(1.))?);
    assert!(!infer(Rgba, Sixteen, None)?);
    assert!(!infer(GrayscaleAlpha, Eight, None)?);
    assert!(infer(GrayscaleAlpha, Eight, Some(0.45455))?);
    Ok(())
}

/// A side of an image, or of an EXR part's data window, within `max_side`.
/// A decoder can accept a header with a zero side (Radiance HDR does); every
/// consumer expects at least one texel.
fn side(max_side: u32, what: &str, width: usize, height: usize) -> anyhow::Result<()> {
    anyhow::ensure!(width > 0 && height > 0, "the {what} is {width}x{height}; an image needs at least one texel");
    anyhow::ensure!(
        width.max(height) <= max_side as usize,
        crate::gpu_memory::device_limit(format_args!("the {what} is {width}x{height}"), format_args!("{width}x{height} texels"), format_args!("{max_side} texels per texture side"), "reduce the source image resolution")
    );
    Ok(())
}

/// Allocation budget for reading headers and ancillary metadata chunks
/// (matches `png`'s 64 MiB default). Large enough for valid ICC profiles,
/// metadata blocks and a single scanline at maximum texture dimensions, while
/// rejecting oversized compressed metadata chunks before pixel decoding.
const METADATA_ALLOC_LIMIT: u64 = 64 * 1024 * 1024;

fn metadata_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(METADATA_ALLOC_LIMIT);
    limits
}

fn png_decoder(bytes: &[u8]) -> png::Decoder<std::io::Cursor<&[u8]>> {
    png::Decoder::new_with_limits(
        std::io::Cursor::new(bytes),
        png::Limits { bytes: METADATA_ALLOC_LIMIT as usize },
    )
}

/// Whether a PNG stream contains an `iCCP` chunk before the first `IDAT`.
/// `png 0.18` bounds `iCCP` decompression with `Limits::bytes`, but swallows
/// `LimitsExceeded` inside `parse_iccp` and leaves `info.icc_profile` as `None`.
fn png_has_iccp_before_idat(bytes: &[u8]) -> bool {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return false;
    }
    let mut offset = 8usize;
    while let Some(header) = bytes.get(offset..offset + 8) {
        let len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let kind = &header[4..8];
        if kind == b"IDAT" || kind == b"IEND" {
            return false;
        }
        if kind == b"iCCP" {
            return true;
        }
        let Some(next) = offset.checked_add(12).and_then(|o| o.checked_add(len)) else {
            return false;
        };
        offset = next;
    }
    false
}

fn check_png_iccp(bytes: &[u8], has_profile: bool) -> anyhow::Result<()> {
    anyhow::ensure!(
        has_profile || !png_has_iccp_before_idat(bytes),
        "the PNG iCCP profile exceeds the {} MiB metadata limit or is corrupt",
        METADATA_ALLOC_LIMIT / (1024 * 1024),
    );
    Ok(())
}

/// Open a decoder under the header/metadata allocation limit, validate its
/// dimensions against `max_side`, and then raise the pixel-decode budget to
/// match the validated image (or `image::Limits::default()` when `default_cap`
/// is set, as for unbounded-side canvas paints).
fn bounded_decoder<'a>(
    format: image::ImageFormat,
    bytes: &'a [u8],
    max_side: u32,
    default_cap: bool,
) -> anyhow::Result<Box<dyn image::ImageDecoder + 'a>> {
    let mut decoder = vork_std::hdr::open_decoder(format, bytes, metadata_limits())?;
    let (width, height) = decoder.dimensions();
    side(max_side, "image", width as usize, height as usize)?;
    if format == image::ImageFormat::Png && png_has_iccp_before_idat(bytes) {
        check_png_iccp(bytes, decoder.icc_profile()?.is_some())?;
    }
    // Device-sized float and 16-bit images can exceed image's default 512 MiB
    // decode budget. Dimensions are validated above; pixel-decode limits are
    // sized to the validated image without lifting header-time chunk limits.
    let limits = if default_cap {
        image::Limits::default()
    } else {
        let original_bpp = u64::from(decoder.original_color_type().bits_per_pixel().div_ceil(8));
        let original_bytes = u64::from(width)
            .saturating_mul(u64::from(height))
            .saturating_mul(original_bpp);
        let pixel_bytes = decoder.total_bytes().max(original_bytes);
        let intermediate = METADATA_ALLOC_LIMIT.max(bytes.len() as u64);
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(pixel_bytes.saturating_add(intermediate));
        limits
    };
    decoder.set_limits(limits)?;
    Ok(decoder)
}

/// A bounded image: the image decoder after header and side admission, or an
/// OpenEXR part the image crate does not read.
enum Bounded<'a> {
    Image(Box<dyn image::ImageDecoder + 'a>),
    ExrGrey(ExrGrey),
}

/// A decoder for an image whose sides, and for EXR each part's data window, fit
/// `max_side`.
fn bounded(
    format: image::ImageFormat,
    bytes: &[u8],
    max_side: u32,
) -> anyhow::Result<Bounded<'_>> {
    if format == image::ImageFormat::OpenExr {
        // The EXR decoder allocates each part's data window, which a header may
        // place far outside the image it displays.
        let metadata = exr::meta::MetaData::read_from_buffered(bytes, false)?;
        for header in &metadata.headers {
            side(max_side, "data window", header.layer_size.width(), header.layer_size.height())?;
        }
        if let Some(grey) = ExrGrey::find(&metadata)? {
            side(max_side, "image", grey.size.0, grey.size.1)?;
            return Ok(Bounded::ExrGrey(grey));
        }
    }
    Ok(Bounded::Image(bounded_decoder(format, bytes, max_side, false)?))
}

/// An OpenEXR part read as grey. The image decoder reads the first non-deep part
/// with R, G and B (A optional). Without one, the non-deep part holding a single
/// channel besides an optional A is read: Y luminance, or a map stored on its own
/// channel (roughness, metalness, displacement). Its value fills R, G and B, so a
/// scalar input reads it from any channel. Like the image decoder, the pixels
/// cover the display window, with the data window placed inside it. A material
/// names a file, never a part, so two such parts are refused as ambiguous.
struct ExrGrey {
    part: usize,
    channel: exr::meta::attribute::Text,
    alpha: bool,
    size: (usize, usize),
    offset: exr::math::Vec2<i32>,
}
impl ExrGrey {
    fn has_rgb(header: &exr::meta::header::Header) -> bool {
        ["R", "G", "B"].iter().all(|&channel| {
            header.channels.find_index_of_channel(&exr::meta::attribute::Text::from(channel)).is_some()
        })
    }

    /// None when the image decoder reads the file. Any other layout is refused,
    /// naming each part and its channels.
    fn find(metadata: &exr::meta::MetaData) -> anyhow::Result<Option<Self>> {
        use exr::meta::attribute::Text;
        let headers = &metadata.headers;
        if headers.iter().any(|header| !header.deep && Self::has_rgb(header)) {
            return Ok(None);
        }
        let alpha = Text::from("A");
        let mut found = headers.iter().enumerate().filter(|(_, header)| !header.deep).filter_map(|(part, header)| {
            let list = &header.channels.list;
            let colour = list.iter().filter(|channel| channel.name != alpha).collect::<Vec<_>>();
            let [channel] = colour[..] else { return None };
            list.iter().all(|channel| channel.sampling == exr::math::Vec2(1, 1)).then(|| {
                let display = header.shared_attributes.display_window;
                Self {
                    part,
                    channel: channel.name.clone(),
                    alpha: list.len() == 2,
                    size: (display.size.width(), display.size.height()),
                    offset: header.own_attributes.layer_position - display.position,
                }
            })
        });
        let first = found.next();
        let ambiguous = found.next().is_some();
        if !ambiguous && first.is_some() {
            return Ok(first);
        }
        let parts = headers.iter().enumerate().map(|(part, header)| {
            let name = header.own_attributes.layer_name.as_ref().map_or_else(String::new, |name| format!(" (layer {name})"));
            let channels = header.channels.list.iter().map(|channel| {
                let subsampled = if channel.sampling == exr::math::Vec2(1, 1) { "" } else { " subsampled" };
                format!("{}{subsampled}", channel.name)
            }).collect::<Vec<_>>().join(", ");
            let deep = if header.deep { " deep" } else { "" };
            format!("part {part}{name} has{deep} channels {channels}")
        }).collect::<Vec<_>>().join("; ");
        if ambiguous {
            anyhow::bail!("the OpenEXR has more than one single-channel part and a material names no part: {parts}; keep one single-channel part, or write the map on R, G and B")
        }
        anyhow::bail!("the OpenEXR has no part vork reads as an image: {parts}; vork reads R, G and B (A optional), or one channel such as Y (A optional)")
    }

    fn color(&self) -> image::ColorType {
        if self.alpha { image::ColorType::Rgba32F } else { image::ColorType::Rgb32F }
    }

    fn decode(&self, bytes: &[u8]) -> anyhow::Result<image::DynamicImage> {
        use exr::prelude::traits::{ReadLayers, ReadSpecificChannel};
        let (width, height) = self.size;
        let (offset, channels) = (self.offset, if self.alpha { 4 } else { 3 });
        let read = exr::prelude::read()
            .no_deep_data()
            .largest_resolution_level()
            .specific_channels()
            .required(self.channel.clone())
            .optional("A", 1_f32)
            .collect_pixels(
                move |_, _| vec![0_f32; width * height * channels],
                move |pixels: &mut Vec<f32>, position: exr::math::Vec2<usize>, (value, alpha): (f32, f32)| {
                    let at = position.to_i32() + offset;
                    if at.x() >= 0 && at.y() >= 0 && (at.x() as usize) < width && (at.y() as usize) < height {
                        let index = (at.y() as usize * width + at.x() as usize) * channels;
                        pixels[index..index + channels].copy_from_slice(&[value, value, value, alpha][..channels]);
                    }
                },
            );
        let image = ExrPart { part: self.part, read }.all_attributes().from_buffered(std::io::Cursor::new(bytes))?;
        let pixels = image.layer_data.pixels;
        let (width, height) = (width as u32, height as u32);
        Ok(if self.alpha {
            image::Rgba32FImage::from_raw(width, height, pixels).map(image::DynamicImage::ImageRgba32F)
        } else {
            image::Rgb32FImage::from_raw(width, height, pixels).map(image::DynamicImage::ImageRgb32F)
        }
        .expect("the EXR pixel buffer matches its display window"))
    }
}

/// Reads the OpenEXR part at one index, so the pixels come from the header
/// `ExrGrey::find` described. The reader's own layer choices take the first
/// part that has the requested channels, which may be another part.
struct ExrPart<C> {
    part: usize,
    read: C,
}
struct ExrPartReader<R> {
    part: usize,
    reader: R,
}
impl<'s, C: exr::image::read::layers::ReadChannels<'s>> exr::image::read::image::ReadLayers<'s> for ExrPart<C> {
    type Layers = <C::Reader as exr::image::read::layers::ChannelsReader>::Channels;
    type Reader = ExrPartReader<C::Reader>;
    fn create_layers_reader(&'s self, headers: &[exr::meta::header::Header]) -> exr::error::Result<Self::Reader> {
        let header = headers.get(self.part).ok_or_else(|| exr::error::Error::Invalid("the selected part is missing".into()))?;
        Ok(ExrPartReader { part: self.part, reader: self.read.create_channels_reader(header)? })
    }
}
impl<R: exr::image::read::layers::ChannelsReader> exr::image::read::image::LayersReader for ExrPartReader<R> {
    type Layers = R::Channels;
    fn filter_block(&self, _: &exr::meta::MetaData, tile: exr::block::chunk::TileCoordinates, block: exr::block::BlockIndex) -> bool {
        block.layer == self.part && self.reader.filter_block(tile)
    }
    fn read_block(&mut self, headers: &[exr::meta::header::Header], block: exr::block::UncompressedBlock) -> exr::error::UnitResult {
        self.reader.read_block(&headers[self.part], block)
    }
    fn into_layers(self) -> Self::Layers {
        self.reader.into_channels()
    }
}

/// The encoding a world's image is uploaded in: sRGB code values where the upload is sRGB-encoded (the
/// texture's format or its installation decodes them), else linear Rec.709 light.
pub(crate) fn upload(srgb: bool) -> vork_scene::v2::WorkingColorSpace {
    if srgb { vork_scene::v2::WorkingColorSpace::Srgb } else { vork_scene::v2::WorkingColorSpace::LinearRec709 }
}

/// IEC 61966-2-1 decoding, shared by raw and compressed image installation.
pub(crate) fn decode_srgb(value: f32) -> f32 {
    vork_scene::v2::srgb_to_linear(value)
}

#[cfg(test)]
mod tests {
    fn tagged_png(primaries: u8, transfer: u8) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes,1,1);
            encoder.set_color(png::ColorType::Rgba);
            let mut writer = encoder.write_header().unwrap();
            writer.write_chunk(png::chunk::ChunkType(*b"cICP"),&[primaries,transfer,0,1]).unwrap();
            writer.write_image_data(&[255,0,0,128]).unwrap();
        }
        bytes
    }

    #[test]
    fn images_without_texels_are_refused_by_every_decoder_entry() {
        let path = std::path::Path::new("sky.hdr");
        let bytes = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 0 +X 4\n";
        for space in [None, Some(vork_scene::v2::ColorSpace::NonColor)] {
            for error in [
                super::decode_light(path, bytes, 16, space, super::upload(false)).unwrap_err(),
                super::decode_color(path, bytes, 16, space, super::upload(false)).unwrap_err(),
            ] {
                assert!(error.to_string().contains("the image is 4x0; an image needs at least one texel"), "{error:#}");
            }
        }
        let one = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x80\x80\x80\x81";
        assert_eq!(super::decode_light(path, one, 16, None, super::upload(false)).unwrap().width(), 1);
    }

    #[test]
    fn tagged_p3_preserves_extended_colour_and_explicit_override_wins() {
        use vork_scene::v2::ColorSpace;
        let bytes = tagged_png(12,13);
        let path = std::path::Path::new("picture.png");
        let image = super::decode_color(path,&bytes,16,None,super::upload(true)).unwrap().to_rgba32f();
        let pixel = image.get_pixel(0,0).0;
        assert!(pixel[0]>1. && pixel[1]<0. && pixel[2]<0., "{pixel:?}");
        assert_eq!(pixel[3],128./255.);
        for space in [ColorSpace::Srgb,ColorSpace::NonColor,ColorSpace::LinearRec709] {
            let destination = super::upload(space == ColorSpace::Srgb);
            let image = super::decode_color(path, &bytes, 16, Some(space), destination).unwrap();
            let embedded = super::decode_color_format(image::ImageFormat::Png, &bytes, 16, Some(space), destination).unwrap();
            assert_eq!(embedded.as_rgba8(), image.as_rgba8());
            assert_eq!(image.as_rgba8().unwrap().get_pixel(0,0).0,[255,0,0,128]);
        }
        let bytes = tagged_png(9,16);
        assert!(super::decode_color(path,&bytes,16,None,super::upload(true)).unwrap_err().to_string().contains("is tagged PQ or HLG"));
        assert!(super::decode_color(path,&bytes,16,Some(ColorSpace::NonColor),super::upload(false)).is_ok());
    }

    #[test]
    fn canvas_still_keeps_stored_pixels_for_malformed_icc_and_pq() {
        let path = std::path::Path::new("picture.png");
        let mut info = png::Info::with_size(1, 1);
        info.color_type = png::ColorType::Rgba;
        info.icc_profile = Some(std::borrow::Cow::Borrowed(b"not an ICC profile"));
        let mut malformed = Vec::new();
        {
            let mut writer = png::Encoder::with_info(&mut malformed, info)
                .unwrap().write_header().unwrap();
            writer.write_image_data(&[64, 100, 150, 128]).unwrap();
        }
        for (bytes, expected) in [
            (malformed, [64, 100, 150, 128]),
            (tagged_png(9, 16), [255, 0, 0, 128]),
        ] {
            let pixels = super::decode_canvas_paint(path, &bytes, u32::MAX, None).unwrap().into_rgba8();
            assert_eq!(pixels.get_pixel(0, 0).0, expected);
        }
    }

    #[test]
    fn canvas_still_keeps_stored_pixels_for_unusable_chromaticities() {
        let path = std::path::Path::new("picture.png");
        let pixel = [64, 100, 150, 128];
        let d65 = (31_270, 32_900);
        let red = (64_000, 33_000);
        let green = (30_000, 60_000);
        let blue = (15_000, 6_000);
        let scaled = |(x, y)| (png::ScaledFloat::from_scaled(x), png::ScaledFloat::from_scaled(y));
        for (white, red, green, native_refuses, keeps_samples) in [
            (d65, red, red, true, true), // Singular primary basis.
            (d65, (64_000, 0), green, true, true),
            (d65, (64_000, 70_000), green, false, true),
            (red, red, green, false, true),
            ((47_000, 46_500), red, green, false, true),
            ((39_500, 19_500), red, green, false, true),
            ((22_500, 33_000), red, green, false, true),
            ((67_400, 30_300), red, green, false, true), // Beyond the red–green edge.
            ((47_000, 46_499), red, green, false, false), // One PNG unit off the edge.
        ] {
            let mut bytes = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut bytes, 1, 1);
                encoder.set_color(png::ColorType::Rgba);
                encoder.set_source_chromaticities(png::SourceChromaticities {
                    white: scaled(white),
                    red: scaled(red),
                    green: scaled(green),
                    blue: scaled(blue),
                });
                encoder.set_source_gamma(png::ScaledFloat::new(1.));
                let mut writer = encoder.write_header().unwrap();
                writer.write_image_data(&pixel).unwrap();
            }
            let paint = super::decode_canvas_paint(path, &bytes, u32::MAX, None).unwrap().into_rgba8();
            assert_eq!(paint.get_pixel(0, 0).0 == pixel, keeps_samples, "{white:?}");
            assert_eq!(super::decode_color(path, &bytes, 16, None, super::upload(false)).is_err(), native_refuses);
        }
    }

    #[test]
    fn icc_rgb_gray_and_cicp_precedence_preserve_alpha() {
        fn png(profile:moxcms::ColorProfile,gray:bool,cicp:bool)->Vec<u8> {
            let mut info=png::Info::with_size(1,1);
            info.color_type=if gray {png::ColorType::GrayscaleAlpha} else {png::ColorType::Rgba};
            info.icc_profile=Some(std::borrow::Cow::Owned(profile.encode().unwrap()));
            let mut bytes=Vec::new();
            {
                let mut writer=png::Encoder::with_info(&mut bytes,info).unwrap().write_header().unwrap();
                if cicp {writer.write_chunk(png::chunk::ChunkType(*b"cICP"),&[1,13,0,1]).unwrap();}
                writer.write_image_data(if gray {&[128,64]} else {&[255,0,0,128]}).unwrap();
            }
            bytes
        }
        let path=std::path::Path::new("profile.png");
        let bytes=png(moxcms::ColorProfile::new_display_p3(),false,false);
        let pixel=super::decode_color(path,&bytes,16,None,super::upload(false)).unwrap().to_rgba32f().get_pixel(0,0).0;
        for (actual,expected) in pixel.into_iter().zip([1.22494018,-0.04205693,-0.01963755,128./255.]) {
            assert!((actual-expected).abs()<0.003,"{pixel:?}");
        }
        // What a profile holds decides whether it is sRGB: the sRGB curve as parameters or as samples, and
        // sRGB's colourants. Another curve, other colourants or one off sample is another profile.
        let srgb=moxcms::ColorProfile::new_srgb();
        assert!(super::icc_is_srgb(&srgb) && !super::icc_is_srgb(&moxcms::ColorProfile::new_display_p3()));
        let sampled=|edit:fn(&mut Vec<u16>)| {
            let mut samples:Vec<u16>=(0..1024).map(|i|(super::decode_srgb(i as f32/1023.)*65535.).round() as u16).collect();
            edit(&mut samples);
            let mut profile=moxcms::ColorProfile::new_srgb();
            let curve=Some(moxcms::ToneReprCurve::Lut(samples));
            (profile.red_trc,profile.green_trc,profile.blue_trc)=(curve.clone(),curve.clone(),curve);
            profile
        };
        assert!(super::icc_is_srgb(&sampled(|_|{})));
        assert!(!super::icc_is_srgb(&sampled(|samples|samples[128]+=64)), "one sample off the sRGB curve is another curve");
        // A profile's own cICP tag overrides its curves: sRGB curves under a linear tag are not sRGB.
        let mut linear=moxcms::ColorProfile::new_srgb();
        linear.cicp.as_mut().unwrap().transfer_characteristics=moxcms::TransferCharacteristics::Linear;
        assert!(!super::icc_is_srgb(&linear));
        let mut gamma=moxcms::ColorProfile::new_srgb();
        gamma.red_trc=Some(moxcms::ToneReprCurve::Parametric(vec![2.2]));
        assert!(!super::icc_is_srgb(&gamma));
        // A profile that describes sRGB leaves the image as it is, in its own 8 bits; linear uploads decode it.
        let bytes=png(moxcms::ColorProfile::new_srgb(),false,false);
        assert_eq!(super::decode_color(path,&bytes,16,None,super::upload(true)).unwrap().as_rgba8().unwrap().get_pixel(0,0).0,[255,0,0,128]);
        let pixel=super::decode_color(path,&bytes,16,None,super::upload(false)).unwrap().to_rgba32f().get_pixel(0,0).0;
        assert_eq!(pixel,[1.,0.,0.,128./255.]);
        let bytes=png(moxcms::ColorProfile::new_display_p3(),false,true);
        let decoded=super::decode_color(path,&bytes,16,None,super::upload(true)).unwrap();
        assert_eq!(decoded.as_rgba8().unwrap().get_pixel(0,0).0,[255,0,0,128]);
        let bytes=png(moxcms::ColorProfile::new_gray_with_gamma(1.),true,false);
        let paint=super::decode_canvas_paint(path,&bytes,u32::MAX,None).unwrap().into_rgba8();
        assert!(paint.get_pixel(0,0).0[..3].iter().all(|&code| code.abs_diff(188) <= 1));
        assert_eq!(paint.get_pixel(0,0).0[3],64);
        let bytes=png(moxcms::ColorProfile::new_gray_with_gamma(2.2),true,false);
        let pixel=super::decode_color(path,&bytes,16,None,super::upload(false)).unwrap().to_rgba32f().get_pixel(0,0).0;
        for value in &pixel[..3] {assert!((*value-(128f32/255.).powf(2.2)).abs()<0.001,"{pixel:?}");}
        assert_eq!(pixel[3],64./255.);
    }

    #[test]
    fn light_is_limited_to_the_gamut_and_a_files_own_negatives_stay() {
        use exr::prelude::*;
        let write=|pixel:(f32,f32,f32,f32),space:Option<&str>| {
            let mut image=Image::from_channels((1,1),SpecificChannels::rgba(move |_:Vec2<usize>|pixel));
            if let Some(space)=space {image.layer_data.attributes.other.insert(Text::from("vork:color_space"),AttributeValue::Text(Text::from(space)));}
            let mut bytes=std::io::Cursor::new(Vec::new());
            image.write().to_buffered(&mut bytes).unwrap();
            bytes.into_inner()
        };
        let path=std::path::Path::new("sky.exr");
        let pixel=|bytes:&[u8],light:bool,explicit:Option<vork_scene::v2::ColorSpace>| {
            let decoded=if light {super::decode_light(path,bytes,16,explicit,super::upload(false))} else {super::decode_color(path,bytes,16,explicit,super::upload(false))};
            decoded.unwrap().to_rgba32f().get_pixel(0,0).0
        };
        // Saturated ACEScg green is outside linear Rec.709: a material keeps the signed coordinates, light is limited.
        let wide=write((0.,1.,0.,1.),Some("ACEScg"));
        let signed=pixel(&wide,false,None);
        assert!(signed[0]<0. && signed[2]<0. && signed[1]>1.,"{signed:?}");
        assert_eq!(pixel(&wide,true,None),[0.,signed[1],0.,1.]);
        // The file's own negative samples refuse as light, judged as stored, whatever a conversion would make
        // of them. A material reads them.
        for own in [write((-0.01,0.5,0.5,1.),None),write((-0.01,0.5,0.5,1.),Some("ACEScg"))] {
            let error=super::decode_light(path,&own,16,None,super::upload(false)).unwrap_err();
            assert!(error.to_string().contains("environment radiance must be finite and nonnegative"),"{error:#}");
            assert!(pixel(&own,false,None)[1]>0.);
        }
        // Data is not colour.
        assert_eq!(pixel(&wide,true,Some(vork_scene::v2::ColorSpace::NonColor)),[0.,1.,0.,1.]);
        // A sample that is not finite refuses as light too, and the gamut limit never turns one into black.
        let error=super::decode_light(path,&write((f32::NAN,1.,0.,1.),Some("ACEScg")),16,None,super::upload(false)).unwrap_err();
        assert!(error.to_string().contains("environment radiance must be finite and nonnegative"),"{error:#}");
        let limited=super::limit_to_gamut(image::DynamicImage::ImageRgba32F(image::ImageBuffer::from_raw(2,1,vec![f32::NAN,-1.,2.,1., -0.5,0.5,f32::INFINITY,1.]).unwrap())).to_rgba32f();
        assert!(limited.get_pixel(0,0)[0].is_nan() && limited.get_pixel(0,0)[1]==0. && limited.get_pixel(1,0)[0]==0. && limited.get_pixel(1,0)[2]==f32::INFINITY);
    }

    #[test]
    fn exr_colour_stays_associated_and_a_named_encoded_space_converts_around_alpha() {
        use exr::prelude::*;
        let encoded=1.055*4f32.powf(1./2.4)-0.055;
        let write=|red:f32,space:Option<&str>| {
            let mut image=Image::from_channels((1,1),SpecificChannels::rgba(move |_:Vec2<usize>|(red,0f32,0f32,0.5f32)));
            if let Some(space)=space {image.layer_data.attributes.other.insert(Text::from("vork:color_space"),AttributeValue::Text(Text::from(space)));}
            let mut bytes=std::io::Cursor::new(Vec::new());
            image.write().to_buffered(&mut bytes).unwrap();
            bytes.into_inner()
        };
        let path=std::path::Path::new("associated.exr");
        // Untagged EXR is linear Rec.709: its associated samples upload as they are.
        let plain=super::decode_color(path,&write(2.,None),16,None,super::upload(false)).unwrap().to_rgba32f();
        assert_eq!(plain.get_pixel(0,0).0,[2.,0.,0.,0.5]);
        // An EXR that names an encoded space stores encoded colour times alpha: straight 4 in linear light.
        let tagged=super::decode_color(path,&write(encoded*0.5,Some("sRGB")),16,None,super::upload(false)).unwrap().to_rgba32f();
        assert!((tagged.get_pixel(0,0)[0]-2.).abs()<1e-5,"{:?}",tagged.get_pixel(0,0));
        assert_eq!(tagged.get_pixel(0,0)[3],0.5);
    }

    #[test]
    fn chromaticity_conversion_matches_pinned_working_spaces() {
        use vork_scene::v2::WorkingColorSpace as S;
        let rgb = [2.,-0.25,0.5];
        for space in [S::LinearRec709,S::LinearRec2020,S::ACEScg] {
            let matrix = super::chromaticities_to_rec709(space.chromaticities()).unwrap();
            let actual = (matrix*glam::Vec3::from_array(rgb)).to_array();
            let expected = space.convert_rgb(S::LinearRec709,rgb);
            for (a,e) in actual.into_iter().zip(expected) {assert!((a-e).abs()<2e-5,"{space:?}: {actual:?} vs {expected:?}");}
        }
    }

    fn half_exr(display: (usize, usize), data: (usize, usize)) -> Vec<u8> {
        use exr::prelude::*;
        // A cropped half-float pixel keeps the fixture tiny even when its
        // display window requires a large decoded float32 image.
        let mut image = Image::from_channels(data, SpecificChannels::rgb(|_: Vec2<usize>| {
            (f16::from_f32(0.125), f16::from_f32(0.5), f16::from_f32(2.))
        }));
        image.attributes.display_window = IntegerBounds::from_dimensions(display);
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut bytes).unwrap();
        bytes.into_inner()
    }

    #[test]
    fn device_sized_half_exr_can_exceed_default_decoder_budget() {
        // RGB32F at this size is just over image's default 512 MiB budget.
        let bytes = half_exr((16384, 2731), (1, 1));
        let image = super::decode(std::path::Path::new("sky.exr"), &bytes, 16384).unwrap();
        let pixels = image.as_rgb32f().unwrap();
        assert_eq!(pixels.dimensions(), (16384, 2731));
        assert_eq!(pixels.get_pixel(0, 0).0, [0.125, 0.5, 2.]);
        assert_eq!(pixels.get_pixel(16383, 2730).0, [0.; 3]);
    }

    #[test]
    fn exr_windows_still_obey_device_texture_limit() {
        let bytes = half_exr((16384, 8192), (1, 1));
        let error = super::decode(std::path::Path::new("sky.exr"), &bytes, 8192).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("the image is 16384x8192"), "{message}");
        assert!(message.contains("8192 texels per texture side"), "{message}");
        assert!(message.contains("reduce the source image resolution"), "{message}");
        assert!(message.contains("vork help limits"), "{message}");

        // A data window outside a device-sized display must also be refused.
        let bytes = half_exr((1, 1), (2, 1));
        let error = super::decode(std::path::Path::new("sky.exr"), &bytes, 1).unwrap_err();
        assert!(format!("{error:#}").contains("the data window is 2x1"));
    }

    /// QA fuzz reproducers in crates/vork-fuzz/seeds/image (first byte: the fuzz
    /// harness's format selector). Each aborted, panicked, took gigabytes or ran for
    /// tens of seconds; each is now refused with its cause or returns its panic.
    #[test]
    #[cfg(vork_private_tests)]
    fn malformed_images_are_refused_before_decoding_or_contained() {
        let seeds = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vork-fuzz/seeds/image");
        let mut cases = vec![
            ("exr-dwa-ac-count-abort", "exr", "the image is 7x65537"),
            ("exr-dwa-capacity-overflow", "exr", "the image is 7x65537"),
            ("exr-dwaa-truncated-slow", "exr", "the data window is 83886082x66"),
            ("exr-data-window-5gb", "exr", "the data window is 352321538x2"),
            ("exr-dwa-ac-count-small-window", "exr", "DWA section sizes exceed the chunk"),
            // zune-jpeg 0.5.15 asserts in its AVX2 upsampler on this one.
            ("jpeg-avx2-upsampler-assert", "jpg", "the image is 4x16388"),
        ];
        // zune-jpeg 0.5.15 unwraps None in its AVX2 IDCT, the path it takes on
        // x86-64 hosts with AVX2 (every CI and VM host).
        if cfg!(target_arch = "x86_64") {
            cases.push(("jpeg-idct-unwrap", "jpg", "the image decoder failed on malformed input (upstream panic at zune-jpeg-0.5.15/src/idct/avx2.rs:"));
        }
        for (seed, extension, cause) in cases {
            let bytes = std::fs::read(seeds.join(seed)).unwrap();
            let path = std::path::PathBuf::from(format!("image.{extension}"));
            let error = crate::fuzz::image(&path, &bytes[1..]).expect_err(seed);
            assert!(format!("{error:#}").contains(cause), "{seed}: {error:#}");
        }
    }

    fn exr_fixture(name: &str) -> (std::path::PathBuf, Vec<u8>) {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exr-textures").join(name);
        let bytes = std::fs::read(&path).unwrap();
        (path, bytes)
    }

    /// Poly Haven roughness and metalness maps: one `Y` channel, DWAA, written by
    /// OpenEXR itself. Texture and scene images read it as grey linear data.
    #[test]
    fn one_channel_dwaa_exr_reads_as_grey_linear_data() -> anyhow::Result<()> {
        use image::{ColorType, ImageFormat::OpenExr};
        let (path, bytes) = exr_fixture("rough-y-dwaa.exr");
        assert_eq!(super::header(OpenExr, &bytes, 64)?, (64, 40, ColorType::Rgb32F));
        let error = super::header(OpenExr, &bytes, 32).unwrap_err();
        assert!(error.is::<crate::gpu_memory::DeviceLimit>(), "{error:#}");
        assert!(error.to_string().starts_with("the data window is 64x40 "), "{error:#}");
        let texture = super::decode_format(OpenExr, &bytes, 64)?.into_rgb32f();
        for (x, y, pixel) in texture.enumerate_pixels() {
            let expected = (x + 2 * y) as f32 / 160.;
            assert!(pixel[0] == pixel[1] && pixel[1] == pixel[2], "{x},{y}: {pixel:?}");
            assert!((pixel[0] - expected).abs() < 0.01, "{x},{y}: {} vs {expected}", pixel[0]);
        }
        // OpenUSD's auto colour space reads float images raw.
        assert!(!super::usd_auto_srgb(OpenExr, &bytes)?);
        // Scene images: no declaration reads an EXR as linear Rec.709, so grey stays grey.
        let scene = super::decode_color(&path, &bytes, 64, None, super::upload(false))?.into_rgb32f();
        for (scene, texture) in scene.pixels().zip(texture.pixels()) {
            assert!(scene.0.iter().zip(texture.0).all(|(a, b)| (a - b).abs() < 1e-6), "{scene:?} {texture:?}");
        }
        Ok(())
    }

    #[test]
    fn dwab_rgb_exr_reads_through_the_image_decoder() -> anyhow::Result<()> {
        use image::ImageFormat::OpenExr;
        let (_, bytes) = exr_fixture("color-rgb-dwab.exr");
        assert_eq!(super::header(OpenExr, &bytes, 64)?, (64, 40, image::ColorType::Rgb32F));
        let texture = super::decode_format(OpenExr, &bytes, 64)?.into_rgb32f();
        for (x, y, pixel) in texture.enumerate_pixels() {
            let expected = [x as f32 / 64., y as f32 / 40., 0.25];
            assert!(pixel.0.iter().zip(expected).all(|(a, b)| (a - b).abs() < 0.01), "{x},{y}: {pixel:?}");
        }
        Ok(())
    }

    #[test]
    fn exr_grey_keeps_alpha_and_unread_layouts_name_their_channels() -> anyhow::Result<()> {
        use exr::prelude::*;
        use image::ImageFormat::OpenExr;
        let write = |channels: Vec<(&str, Vec<f32>)>| -> anyhow::Result<Vec<u8>> {
            let channels = channels.into_iter()
                .map(|(name, values)| AnyChannel::new(name, FlatSamples::F32(values)))
                .collect::<Vec<_>>();
            let mut bytes = std::io::Cursor::new(Vec::new());
            Image::from_channels((2, 1), AnyChannels::sort(SmallVec::from_vec(channels)))
                .write()
                .to_buffered(&mut bytes)?;
            Ok(bytes.into_inner())
        };
        let grey = write(vec![("Y", vec![0.25, 0.75]), ("A", vec![1., 0.5])])?;
        assert_eq!(super::header(OpenExr, &grey, 16)?, (2, 1, image::ColorType::Rgba32F));
        let grey = super::decode_format(OpenExr, &grey, 16)?.into_rgba32f();
        assert_eq!(grey.get_pixel(0, 0).0, [0.25, 0.25, 0.25, 1.]);
        assert_eq!(grey.get_pixel(1, 0).0, [0.75, 0.75, 0.75, 0.5]);
        // A map on any single channel name reads the same way.
        let height = write(vec![("height", vec![-2., 3.])])?;
        assert_eq!(super::decode_format(OpenExr, &height, 16)?.into_rgb32f().get_pixel(0, 0).0, [-2.; 3]);
        let motion = write(vec![("U", vec![0.; 2]), ("V", vec![0.; 2])])?;
        let error = super::decode_format(OpenExr, &motion, 16).unwrap_err();
        assert!(format!("{error:#}").contains("part 0 has channels U, V"), "{error:#}");
        Ok(())
    }

    /// Audit 298: the grey reader takes its pixels from the part it described.
    #[test]
    fn multipart_exr_grey_reads_the_selected_part_and_refuses_two() -> anyhow::Result<()> {
        use exr::prelude::*;
        use image::ImageFormat::OpenExr;
        let layer = |name: &str, channels: Vec<(&str, f32)>| {
            let channels = channels.into_iter()
                .map(|(channel, value)| AnyChannel::new(channel, FlatSamples::F32(vec![value; 2])))
                .collect::<Vec<_>>();
            Layer::new((2, 1), LayerAttributes::named(name), Encoding::FAST_LOSSLESS, AnyChannels::sort(SmallVec::from_vec(channels)))
        };
        let write = |layers: Vec<Layer<AnyChannels<FlatSamples>>>| -> anyhow::Result<Vec<u8>> {
            let mut bytes = std::io::Cursor::new(Vec::new());
            Image::from_layers(ImageAttributes::new(IntegerBounds::from_dimensions((2, 1))), layers)
                .write()
                .to_buffered(&mut bytes)?;
            Ok(bytes.into_inner())
        };
        // The first part also has Y, beside Z, so a reader choosing by channel
        // name alone takes its 0.25 instead of the selected part's 0.75.
        let bytes = write(vec![layer("depth", vec![("Y", 0.25), ("Z", 4.)]), layer("rough", vec![("Y", 0.75)])])?;
        let grey = super::decode_format(OpenExr, &bytes, 16)?.into_rgb32f();
        assert_eq!(grey.get_pixel(1, 0).0, [0.75; 3]);
        let bytes = write(vec![layer("rough", vec![("Y", 0.25)]), layer("height", vec![("Y", 0.75)])])?;
        let error = format!("{:#}", super::decode_format(OpenExr, &bytes, 16).unwrap_err());
        assert!(
            error.contains("more than one single-channel part")
                && error.contains("part 0 (layer rough) has channels Y")
                && error.contains("part 1 (layer height) has channels Y"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn oversized_png_iccp_chunk_is_refused_by_every_decoder_entry() -> anyhow::Result<()> {
        use image::GenericImageView;
        use vork_scene::v2::{ColorSpace, WorkingColorSpace};
        let iccp_payload = {
            let mut info = png::Info::with_size(1, 1);
            info.color_type = png::ColorType::Rgb;
            info.icc_profile = Some(std::borrow::Cow::Owned(vec![0u8; 65 * 1024 * 1024]));
            let mut encoded = Vec::new();
            {
                let mut writer = png::Encoder::with_info(&mut encoded, info)?.write_header()?;
                writer.write_image_data(&[128, 128, 128])?;
            }
            // Extract the compressed iCCP chunk payload to reuse in both 8-bit and 16-bit PNGs.
            let mut offset = 8;
            let mut found = None;
            while offset + 12 <= encoded.len() {
                let len = u32::from_be_bytes(encoded[offset..offset + 4].try_into()?) as usize;
                let kind = &encoded[offset + 4..offset + 8];
                let data = &encoded[offset + 8..offset + 8 + len];
                if kind == b"iCCP" {
                    found = Some(data.to_vec());
                    break;
                }
                offset += 12 + len;
            }
            found.expect("encoder must emit an iCCP chunk")
        };
        let make_png = |depth: png::BitDepth| -> anyhow::Result<Vec<u8>> {
            let mut bytes = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut bytes, 1, 1);
                encoder.set_color(png::ColorType::Rgb);
                encoder.set_depth(depth);
                let mut writer = encoder.write_header()?;
                writer.write_chunk(png::chunk::iCCP, &iccp_payload)?;
                let pixel = if depth == png::BitDepth::Sixteen { &[0, 128, 0, 128, 0, 128][..] } else { &[128, 128, 128][..] };
                writer.write_image_data(pixel)?;
            }
            Ok(bytes)
        };
        let png8 = make_png(png::BitDepth::Eight)?;
        let png16 = make_png(png::BitDepth::Sixteen)?;
        let path = std::path::Path::new("oversized-iccp.png");
        let assert_limit_refused = |label: &str, error: anyhow::Error| {
            let message = format!("{error:#}");
            assert!(
                message.contains("exceeds the 64 MiB metadata limit")
                    || message.contains("Memory limit exceeded")
                    || message.contains("limits are exceeded"),
                "{label}: unexpected error: {message}"
            );
        };

        for (tag, bytes) in [("png8", &png8), ("png16", &png16)] {
            for space in [None, Some(ColorSpace::Srgb), Some(ColorSpace::NonColor)] {
                assert_limit_refused(&format!("{tag} decode_color({space:?})"), super::decode_color(path, bytes, 16384, space, WorkingColorSpace::Srgb).unwrap_err());
                assert_limit_refused(&format!("{tag} decode_color_format({space:?})"), super::decode_color_format(image::ImageFormat::Png, bytes, 16384, space, WorkingColorSpace::Srgb).unwrap_err());
                assert_limit_refused(&format!("{tag} decode_material({space:?})"), super::decode_material(path, bytes, 16384, space, WorkingColorSpace::LinearRec709).err().unwrap());
                assert_limit_refused(&format!("{tag} decode_light({space:?})"), super::decode_light(path, bytes, 16384, space, WorkingColorSpace::LinearRec709).unwrap_err());
                assert_limit_refused(&format!("{tag} decode_canvas_paint({space:?})"), super::decode_canvas_paint(path, bytes, u32::MAX, space).unwrap_err());
                assert_limit_refused(&format!("{tag} decode_canvas_graph({space:?})"), super::decode_canvas_graph(path, bytes, 16384, space, WorkingColorSpace::LinearRec709).unwrap_err());
            }
            assert_limit_refused(&format!("{tag} decode"), super::decode(path, bytes, 16384).unwrap_err());
            assert_limit_refused(&format!("{tag} decode_format"), super::decode_format(image::ImageFormat::Png, bytes, 16384).unwrap_err());
            assert_limit_refused(&format!("{tag} header"), super::header(image::ImageFormat::Png, bytes, 16384).unwrap_err());
            assert_limit_refused(&format!("{tag} usd_auto_srgb"), super::usd_auto_srgb(image::ImageFormat::Png, bytes).unwrap_err());
        }
        assert_limit_refused("png16 decode_png16_bytes", super::decode_png16_bytes(&png16, 16384).unwrap_err());

        // A valid 16-bit PNG whose decoded pixels exceed METADATA_ALLOC_LIMIT (64 MiB) still decodes.
        let (width, height) = (4096u32, 2050u32); // 4096 * 2050 * 8 = 67,174,400 bytes (> 64 MiB)
        let mut large_png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut large_png, width, height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Sixteen);
            encoder.set_compression(png::Compression::Fast);
            let mut writer = encoder.write_header()?;
            let mut stream = writer.stream_writer()?;
            let row = vec![0u8; width as usize * 8];
            for _ in 0..height {
                std::io::Write::write_all(&mut stream, &row)?;
            }
            stream.finish()?;
        }
        let (w, h, color, pixels) = super::decode_png16_bytes(&large_png, 4096)?.expect("16-bit PNG");
        assert_eq!((w, h, color, pixels.len()), (width, height, image::ColorType::Rgba16, width as usize * height as usize * 8));
        assert_eq!(super::header(image::ImageFormat::Png, &large_png, 4096)?, (width, height, image::ColorType::Rgba16));
        assert_eq!(super::decode_format(image::ImageFormat::Png, &large_png, 4096)?.dimensions(), (width, height));
        assert_eq!(super::decode_color(path, &large_png, 4096, Some(ColorSpace::Srgb), WorkingColorSpace::Srgb)?.dimensions(), (width, height));
        Ok(())
    }
}

#[test]
fn png16_material_colour_packs_the_same_half_words_as_float_conversion() -> anyhow::Result<()> {
    use vork_scene::v2::{ColorSpace, WorkingColorSpace};
    let (width, height) = (263, 1);
    let path = std::path::Path::new("colours.png");
    let check = |bytes: &[u8], source, destination| -> anyhow::Result<()> {
        let expected = decode_color(path, bytes, width, source, destination)?;
        let expected = crate::materials::half_texels(
            &crate::materials::decoded_data(expected)?, destination == WorkingColorSpace::Srgb,
        )?;
        let ColourPixels::MaterialHalf { width: w, height: h, pixels } =
            decode_material(path, bytes, width, source, destination)?
        else {
            anyhow::bail!("transformed PNG16 did not produce a packed half texture");
        };
        assert_eq!((w, h), (width, height));
        assert_eq!(pixels, bytemuck::cast_slice::<u16, u8>(&expected));
        Ok(())
    };
    let rgba: Vec<u8> = (0..width as u16).flat_map(|i| {
        [65535 - i * 237, 23851 + i * 90, 13728 - i * 21, 43765 + i * 70]
            .into_iter().flat_map(u16::to_be_bytes)
    }).collect();
    let gray_alpha: Vec<u8> = (0..width as u16).flat_map(|i| {
        [65535 - i * 237, 43765 + i * 70].into_iter().flat_map(u16::to_be_bytes)
    }).collect();
    let png = |gray: bool, profile: Option<moxcms::ColorProfile>, gamma| -> anyhow::Result<Vec<u8>> {
        let mut info = png::Info::with_size(width, height);
        info.color_type = if gray { png::ColorType::GrayscaleAlpha } else { png::ColorType::Rgba };
        info.bit_depth = png::BitDepth::Sixteen;
        if let Some(profile) = profile {
            info.icc_profile = Some(std::borrow::Cow::Owned(profile.encode()?));
        }
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::with_info(&mut bytes, info)?;
            if let Some(gamma) = gamma { encoder.set_source_gamma(png::ScaledFloat::new(gamma)); }
            let mut writer = encoder.write_header()?;
            writer.write_image_data(if gray { &gray_alpha } else { &rgba })?;
        }
        Ok(bytes)
    };

    let untagged = png(false, None, None)?;
    for (source, destination) in [
        (ColorSpace::DisplayP3, WorkingColorSpace::Srgb),
        (ColorSpace::ACEScg, WorkingColorSpace::LinearRec709),
        (ColorSpace::Srgb, WorkingColorSpace::LinearRec709),
    ] {
        check(&untagged, Some(source), destination)?;
    }
    let gamma = png(false, None, Some(0.73))?;
    let rgb_icc = png(false, Some(moxcms::ColorProfile::new_display_p3()), None)?;
    let gray_icc = png(true, Some(moxcms::ColorProfile::new_gray_with_gamma(2.2)), None)?;
    for tagged in [&gamma, &rgb_icc, &gray_icc] {
        for destination in [WorkingColorSpace::LinearRec709, WorkingColorSpace::Srgb] {
            check(tagged, None, destination)?;
        }
    }
    Ok(())
}

#[test]
fn gray_icc_converts_multiple_chunks_and_preserves_alpha() {
    let profile = moxcms::ColorProfile::new_gray_with_gamma(1.).encode().unwrap();
    let mut rgba: Vec<u8> = (0..8193)
        .flat_map(|i| {
            let level = i as u8;
            [level, level, level, (i / 256) as u8]
        })
        .collect();
    apply_icc_to_srgb(&mut rgba, &profile, image::ColorType::La8).unwrap();
    for (i, pixel) in rgba.chunks_exact(4).enumerate() {
        let linear = f64::from(i as u8) / 255.;
        let srgb = vork_scene::v2::linear_to_srgb_f64(linear);
        let expected = (srgb * 255.).round() as u8;
        assert!(pixel[..3].iter().all(|&code| code.abs_diff(expected) <= 1), "{i}: {pixel:?}, expected {expected}");
        assert_eq!(pixel[3], (i / 256) as u8);
    }
    let mut rgb = [64, 100, 150, 128];
    assert!(apply_icc_to_srgb(&mut rgb, &profile, image::ColorType::Rgba8).is_err());
    assert_eq!(rgb, [64, 100, 150, 128]);
}

#[test]
fn rgbe_radiance_hdr_decodes_identically_across_image_paths() -> anyhow::Result<()> {
    use vork_scene::v2::WorkingColorSpace;

    let pixels = [
        image::Rgb([0.25f32, 0.5, 4.0]),
        image::Rgb([1.0, 2.0, 0.125]),
        image::Rgb([0.0, 8.0, 0.5]),
        image::Rgb([3.5, 0.25, 1.5]),
    ];
    let mut radiance = Vec::new();
    image::codecs::hdr::HdrEncoder::new(&mut radiance).encode(&pixels, 2, 2)?;
    let rest = radiance
        .strip_prefix(b"#?RADIANCE\n")
        .ok_or_else(|| anyhow::anyhow!("expected #?RADIANCE header"))?;
    let mut rgbe = Vec::with_capacity(b"#?RGBE\n".len() + rest.len());
    rgbe.extend_from_slice(b"#?RGBE\n");
    rgbe.extend_from_slice(rest);

    let path = std::path::Path::new("sky.hdr");
    assert_eq!(header(image::ImageFormat::Hdr, &rgbe, 16)?, (2, 2, image::ColorType::Rgb32F));
    assert!(!usd_auto_srgb(image::ImageFormat::Hdr, &rgbe)?);

    let expected = decode(path, &radiance, 16)?.into_rgb32f();
    assert_eq!(decode(path, &rgbe, 16)?.into_rgb32f(), expected);
    assert_eq!(decode_light(path, &rgbe, 16, None, WorkingColorSpace::LinearRec709)?.into_rgb32f(), expected);
    assert_eq!(decode_material(path, &rgbe, 16, None, WorkingColorSpace::LinearRec709)?.raster().into_rgb32f(), expected);
    assert_eq!(
        decode_canvas_paint(path, &rgbe, 16, None)?.into_rgba8(),
        decode_canvas_paint(path, &radiance, 16, None)?.into_rgba8(),
    );
    Ok(())
}
