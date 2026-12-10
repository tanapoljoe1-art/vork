//! Shared option contracts and defaults for native `std` helpers
//! (`text`, `extrude`, `sweep`, `environment`, `sky`).
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::PathBuf;

pub const TEXT_ALIGN_X: &[&str] = &["left", "center", "right"];
pub const TEXT_ALIGN_Y: &[&str] = &["top_baseline", "top", "center", "bottom_baseline", "bottom"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TextAlignX {
    Left,
    Center,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TextAlignY {
    TopBaseline,
    Top,
    Center,
    BottomBaseline,
    Bottom,
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TextOptions {
    #[serde(default = "default_text_name")]
    pub name: String,
    pub body: String,
    /// TrueType/OpenType font file; the font's licence remains the author's responsibility.
    pub font: String,
    #[serde(default = "default_text_size")]
    pub size: f32,
    /// Half the extrusion thickness, as in Blender Text.
    #[serde(default = "default_text_extrude")]
    pub extrude: f32,
    #[serde(default = "default_text_bevel_depth")]
    pub bevel_depth: f32,
    #[serde(default = "default_text_bevel_resolution")]
    pub bevel_resolution: u32,
    #[serde(default = "default_text_align_x")]
    #[schemars(with = "TextAlignX")]
    pub align_x: String,
    #[serde(default = "default_text_align_y")]
    #[schemars(with = "TextAlignY")]
    pub align_y: String,
}

impl Default for TextOptions {
    fn default() -> Self {
        Self {
            name: "text".into(),
            body: String::new(),
            font: String::new(),
            size: 1.,
            extrude: 0.,
            bevel_depth: 0.,
            bevel_resolution: 4,
            align_x: "left".into(),
            align_y: "top_baseline".into(),
        }
    }
}

impl TextOptions {
    pub const FIELDS: &[&str] = &[
        "body",
        "font",
        "size",
        "extrude",
        "bevel_depth",
        "bevel_resolution",
        "align_x",
        "align_y",
    ];
    pub const DOC: &str = "Font file → ordinary geometry, in XY with +Z front. Uses the installed vork std loader\n(override its executable with VORK_BIN). No text object enters the scene.";
    pub const HELP: &str = "font:TrueType/OpenType file such as bundled Aileron Bold (Aileron-Bold.otf) in the vork install's examples/2d/assets/; extrude:half-depth; bevel_depth:metres";
}

fn default_text_name() -> String {
    TextOptions::default().name
}
fn default_text_size() -> f32 {
    TextOptions::default().size
}
fn default_text_extrude() -> f32 {
    TextOptions::default().extrude
}
fn default_text_bevel_depth() -> f32 {
    TextOptions::default().bevel_depth
}
fn default_text_bevel_resolution() -> u32 {
    TextOptions::default().bevel_resolution
}
fn default_text_align_x() -> String {
    TextOptions::default().align_x
}
fn default_text_align_y() -> String {
    TextOptions::default().align_y
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExtrudeOptions {
    #[serde(default = "default_extrude_name")]
    pub name: String,
    /// Closed [x, y] polygon in metres; either winding; a repeated first point is ignored.
    #[serde(default)]
    pub outline: Option<Vec<[f32; 2]>>,
    /// SVG path data in metres, in XY; exclusive with outline and holes.
    #[serde(default)]
    pub d: Option<String>,
    /// Polygons cut through the outline; inside it, not crossing or nesting.
    #[serde(default)]
    pub holes: Vec<Vec<[f32; 2]>>,
    /// Full thickness along Z in metres, centred on z = 0.
    #[serde(default = "default_extrude_depth")]
    pub depth: f32,
    /// Rounded inward rim radius in metres.
    #[serde(default)]
    pub bevel_depth: f32,
    /// Quarter-circle subdivisions, 1..32.
    #[serde(default = "default_extrude_bevel_resolution")]
    pub bevel_resolution: u32,
}

impl ExtrudeOptions {
    pub const FIELDS: &[&str] = &[
        "outline",
        "d",
        "holes",
        "depth",
        "bevel_depth",
        "bevel_resolution",
    ];
    pub const DOC: &str = "Polygon with holes → closed prism, in XY with +Z front, centred in Z. Uses the installed\nvork std loader (override its executable with VORK_BIN). Wall corners turning more than 30°\nare sharp. Cap UVs span the outline's bounds (u along +X, mirrored on the back; v down from\nthe top); wall u runs by length along each contour from its first point, v front to back.";
    pub const HELP: &str = "d:SVG path in XY metres XOR outline/holes; first subpath outer, rest holes; curves flatten at 1e-4 of extent; XY outline/holes: either winding; depth:full Z thickness, centred; +Z front; bevel_depth:inward rim radius; bevel_resolution:1..32; wall corners >30° sharp; cap uv spans outline bounds (v down); wall u along contour, v front→back";
}

fn default_extrude_name() -> String {
    "extrude".into()
}
fn default_extrude_depth() -> f32 {
    1.
}
fn default_extrude_bevel_resolution() -> u32 {
    4
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(untagged)]
#[allow(dead_code)]
pub enum SweepScale {
    Uniform(f64),
    PerPoint(Vec<f64>),
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SweepOptions {
    #[serde(default = "default_sweep_name")]
    pub name: String,
    /// Profile polyline in metres; repeat the first point to close the section.
    pub profile: Vec<[f32; 2]>,
    /// Path polyline in metres; repeat the first point to close the path.
    pub path: Vec<[f32; 3]>,
    /// Positive multiplier, uniform or one value per path point.
    #[serde(default = "default_sweep_scale")]
    #[schemars(with = "SweepScale")]
    pub scale: serde_json::Value,
    /// Total rotation in radians, distributed by path arc length; whole turns for closed paths.
    #[serde(default)]
    pub twist: f64,
    /// Fill ends of a closed section along an open path.
    #[serde(default = "default_sweep_caps")]
    pub caps: bool,
}

impl SweepOptions {
    pub const FIELDS: &[&str] = &["profile", "path", "scale", "twist", "caps"];
    pub const DOC: &str = "Sweep a profile along a polyline with rotation-minimising frames. Initial profile y\nfollows the most perpendicular world axis, preferring +Y, then +Z; x = tangent cross y.\nClosed paths require equal endpoint scales and whole turns of twist.";
    pub const HELP: &str = "profile:[x,y][] in the plane normal to the path, x to the right, y up at the path start; path:polyline in metres; consecutive duplicates ignored; profile last=first closes the section (caps allowed), otherwise an open strip; path last=first closes the loop (no caps); frames are rotation-minimising along the path; scale: one value or one per path point, applied to the profile; twist: total rotation of the profile from path start to end in radians, linear in arc length; corners >30° sharp; u along profile, v along path";
}

fn default_sweep_name() -> String {
    "sweep".into()
}
fn default_sweep_scale() -> serde_json::Value {
    serde_json::json!(1)
}
fn default_sweep_caps() -> bool {
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
pub enum EnvironmentColorSpace {
    #[serde(rename = "sRGB")]
    Srgb,
    #[serde(rename = "Linear Rec.709")]
    LinearRec709,
    #[serde(rename = "Non-Color")]
    NonColor,
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentImageOptions {
    pub file: String,
    pub output: String,
    /// Existing scene directory for relative image references. Defaults to the working directory.
    #[serde(default)]
    #[schemars(with = "Option<String>")]
    pub scene_dir: Option<PathBuf>,
    #[serde(default = "default_environment_name")]
    pub name: String,
    #[serde(default)]
    #[schemars(with = "Option<EnvironmentColorSpace>")]
    pub color_space: Option<String>,
    #[serde(default)]
    #[schemars(with = "Option<f64>", extend("x-sdk-default" = EnvironmentImageOptions::DEFAULT_FPS))]
    pub fps: Option<vork_time::Time>,
    #[serde(default = "default_environment_threshold")]
    pub threshold: f32,
}

impl EnvironmentImageOptions {
    pub const DEFAULT_FPS: u32 = 24;
    pub const FIELDS: &[&str] = &[
        "file",
        "output",
        "name",
        "threshold",
        "color_space",
        "fps",
        "scene_dir",
    ];
    pub const DOC: &str = "Preprocess HDR lighting into an ordinary image program and declared sun.";
    pub const PYTHON_DOC: &str = "Preprocess HDR lighting. Image references are relative to scene_dir or the working directory.";
}

fn default_environment_name() -> String {
    "environment".into()
}
fn default_environment_threshold() -> f32 {
    10.
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SkyOptions {
    pub name: String,
    pub sun_elevation: f32,
    pub sun_rotation: f32,
    pub altitude: f32,
    pub air_density: f32,
    pub aerosol_density: f32,
    pub ozone_density: f32,
    pub sun_size: f32,
    pub sun_intensity: f32,
}

impl Default for SkyOptions {
    fn default() -> Self {
        Self {
            name: "sky".into(),
            sun_elevation: 0.261799,
            sun_rotation: 0.,
            altitude: 100.,
            air_density: 1.,
            aerosol_density: 1.,
            ozone_density: 1.,
            sun_size: 0.00951204,
            sun_intensity: 1.,
        }
    }
}

impl SkyOptions {
    pub const FIELDS: &[&str] = &[
        "name",
        "sun_elevation",
        "sun_rotation",
        "altitude",
        "air_density",
        "aerosol_density",
        "ozone_density",
        "sun_size",
        "sun_intensity",
    ];
    pub const DOC: &str = "Nishita atmosphere and an ordinary solar emitter.";
}
