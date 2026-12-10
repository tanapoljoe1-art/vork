//! Shared geometry builder option contracts (`geo/ocean`, `geo/fracture`, `geo/scatter`).
//!
//! `geo/terrain` lives in `terrain.rs`; `geo/boolean` and `geo/bevel` live in `modelling.rs`.
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::Deserialize;
use serde_json::Value;

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OceanOptions {
    pub name: String,
    pub size: f32,
    pub resolution: u32,
    pub wind_speed: f32,
    #[serde(default)]
    pub wind_direction: f32,
    #[serde(default = "default_choppiness")]
    pub choppiness: f32,
    #[serde(default = "default_depth")]
    pub depth: f32,
    #[serde(default)]
    pub seed: u32,
    #[serde(default)]
    pub time_offset: f32,
}

impl OceanOptions {
    pub const FIELDS: &[&str] = &[
        "size",
        "resolution",
        "wind_speed",
        "wind_direction",
        "choppiness",
        "depth",
        "seed",
        "time_offset",
    ];
}

fn default_choppiness() -> f32 {
    1.0
}
fn default_depth() -> f32 {
    200.0
}

/// 3D non-planar interior fracture topography settings.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FractureNoise {
    /// Peak interior surface displacement amplitude in metres.
    pub amplitude: f64,
    /// Primary spatial wavelength of the fracture relief in metres.
    #[serde(default = "default_fracture_wavelength")]
    pub wavelength: f64,
    /// Target triangle edge length in metres on displaced interior cut faces.
    #[serde(default)]
    pub detail: Option<f64>,
    /// Number of fractal noise octaves (1 to 6).
    #[serde(default = "default_fracture_octaves")]
    pub octaves: u32,
}

fn default_fracture_wavelength() -> f64 {
    0.05
}

fn default_fracture_octaves() -> u32 {
    4
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FractureOptions {
    pub name: String,
    pub input: String,
    pub sites: Vec<[f64; 3]>,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub materials: Option<Vec<String>>,
    pub interior_material: Option<String>,
    /// Optional 3D interior fracture surface relief. Omit for flat planar Voronoi cuts.
    #[serde(default)]
    pub noise: Option<FractureNoise>,
}

impl FractureOptions {
    pub const FIELDS: &[&str] = &[
        "input",
        "sites",
        "seed",
        "materials",
        "interior_material",
        "noise",
    ];
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScatterOptions {
    pub name: String,
    pub geometry: String,
    pub instance: ScatterPrototypeInput,
    pub density: f64,
    #[serde(default)]
    pub distance_min: f64,
    #[serde(default)]
    pub seed: u64,
    #[schemars(with = "Option<ScatterMask>")]
    pub density_mask: Option<Value>,
    pub rotation: Option<ScatterRotation>,
    pub scale: Option<ScatterScale>,
    #[schemars(with = "Option<ScatterMask>")]
    pub scale_mask: Option<Value>,
}

impl ScatterOptions {
    /// Combined parameter order for SDK wrappers covering both surface and volume modes.
    pub const SDK_FIELDS: &[&str] = &[
        "geometry",
        "instance",
        "density",
        "volume_count",
        "distance_min",
        "seed",
        "density_mask",
        "rotation",
        "scale",
        "scale_mask",
    ];
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScatterVolumeOptions {
    pub name: String,
    pub geometry: String,
    pub volume_count: usize,
    #[serde(default)]
    pub seed: u64,
}

/// Mask reference: a named scene buffer or an inline `Buffer` object.
#[derive(JsonSchema)]
#[serde(untagged)]
#[allow(dead_code)]
pub enum ScatterMask {
    Name(String),
    Buffer(crate::v2::Buffer),
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ScatterPrototypeInput {
    Single(String),
    Weighted(Vec<WeightedPrototype>),
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeightedPrototype {
    pub instance: String,
    #[serde(default = "default_weight")]
    pub weight: f64,
}

fn default_weight() -> f64 {
    1.0
}

#[derive(Clone, Copy, Debug, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ScatterAlignment {
    #[default]
    Up,
    Normal,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(untagged)]
pub enum ScatterYaw {
    Range([f64; 2]),
    Full(bool),
}

impl JsonSchema for ScatterYaw {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "ScatterYaw".into()
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let range = generator.subschema_for::<[f64; 2]>();
        json_schema!({
            "anyOf": [
                range,
                { "const": true }
            ]
        })
    }
}

#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScatterRotation {
    pub yaw: Option<ScatterYaw>,
    #[serde(default)]
    pub align: ScatterAlignment,
    #[serde(default = "default_up")]
    pub up: [f64; 3],
    #[serde(default)]
    pub tilt: f64,
}

fn default_up() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ScatterScale {
    Fixed(f64),
    Range([f64; 2]),
}
