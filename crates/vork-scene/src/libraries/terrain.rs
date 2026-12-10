//! Serializable arguments shared by scene authoring and the native builder.
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TerrainOptions {
    /// Name prefix for the generated <name>_mesh geometry and mesh node. Use a nonblank name without `.` or `/`.
    pub name: String,
    /// Rectangular grid of heights in metres, at least 2 × 2, with rows along Z and columns along X.
    pub height: Vec<Vec<f64>>,
    /// Positive distance between adjacent samples along either axis, in metres.
    pub spacing: f64,
    /// X/Z position of the first height sample, in metres.
    #[serde(default)]
    pub origin: [f64; 2],
    /// Seeded simplex noise added to the sampled heights. Omit for no added noise.
    pub noise: Option<Noise>,
    /// Hydraulic and thermal erosion settings. Omit to skip erosion.
    pub erode: Option<Erode>,
    /// Use true for default cliff refinement, false to disable it, or an object to tune it. Omit to disable.
    pub cliffs: Option<Cliffs>,
    /// Repeating rock beds with their erodibility and datum. Omit for homogeneous rock.
    pub strata: Option<Strata>,
    /// Heights in metres at which the smooth height mask is zero and one. Omit to skip the mask.
    pub height_mask: Option<[f64; 2]>,
    /// Inclinations in radians at which the smooth slope mask is zero and one. Omit to skip the mask.
    pub slope_mask: Option<[f64; 2]>,
}
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "TerrainNoise")]
pub struct Noise {
    /// Amplitude of the simplex noise in metres.
    pub amplitude: f64,
    /// Positive spatial wavelength of the noise in metres.
    pub wavelength: f64,
    /// Nonnegative integer seed for the noise pattern.
    #[serde(default)]
    pub seed: u64,
}
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "TerrainErode")]
pub struct Erode {
    /// Number of erosion steps, up to 4096. Zero skips erosion.
    pub steps: usize,
    /// Nonnegative rain depth per step in metres. Zero runs thermal erosion only.
    pub rain: f64,
    /// Thermal angle of repose in radians, greater than zero and less than π/2.
    #[serde(default = "repose")]
    pub repose: f64,
}
fn repose() -> f64 {
    34f64.to_radians()
}
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "TerrainBed")]
pub struct Bed {
    /// Positive bed thickness in metres.
    pub thickness: f64,
    /// Positive relative erodibility. Values below 1 describe harder rock.
    pub erodibility: f64,
}
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "TerrainStrata")]
pub struct Strata {
    /// One or more beds in order from the datum upward. The sequence repeats.
    pub beds: Vec<Bed>,
    /// Height of the reference bed boundary in metres, before dip and warp.
    #[serde(default)]
    pub datum: f64,
    /// X/Z gradients of bed height in metres of rise per metre of horizontal distance.
    #[serde(default)]
    pub dip: [f64; 2],
    /// Simplex noise applied to the bed datum. Omit for no warp.
    pub warp: Option<Noise>,
}

#[derive(JsonSchema)]
#[schemars(untagged)]
#[schemars(rename = "TerrainCliffs")]
pub enum Cliffs {
    Enabled(bool),
    Settings(CliffSettings),
}

// Dispatch before reading the map so decimal tokens reach the typed float
// fields directly, including with the scene parser's arbitrary precision.
impl<'de> Deserialize<'de> for Cliffs {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Cliffs;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a boolean or cliff settings object")
            }
            fn visit_bool<E: serde::de::Error>(self, enabled: bool) -> Result<Cliffs, E> {
                Ok(Cliffs::Enabled(enabled))
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(self, map: M) -> Result<Cliffs, M::Error> {
                CliffSettings::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(Cliffs::Settings)
            }
        }
        de.deserialize_any(Visitor)
    }
}

#[derive(Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CliffSettings {
    /// Two intersecting joint families. Omit to generate orientations and spacing by bed.
    pub joints: Option<[JointFamily; 2]>,
    /// Fraction of the fitted cliff block retreat to apply, from 0 to 1.
    #[schemars(extend("x-help-default" = CliffSettings::DEFAULT_RETREAT))]
    pub retreat: Option<f64>,
    /// Nonnegative integer seed for the cliff block pattern.
    #[serde(default)]
    pub seed: u32,
}

impl CliffSettings {
    pub const DEFAULT_RETREAT: f64 = 1.;
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JointFamily {
    /// Joint trace angle in radians measured from +X toward +Z.
    pub strike: f64,
    /// Positive distance between parallel joint traces, measured perpendicular to them in metres.
    pub spacing: f64,
}

/// Field reference for the builder, driven by the same schema as scene authoring.
pub(crate) fn option_help() -> std::collections::BTreeMap<String, String> {
    use serde_json::Value;
    use std::collections::BTreeMap;

    fn visit(root: &Value, node: &Value, path: &str, lines: &mut BTreeMap<String, String>) {
        if let Some(reference) = node["$ref"].as_str() {
            let definition = root.pointer(reference.strip_prefix('#').unwrap()).unwrap();
            visit(root, definition, path, lines);
        }
        for (name, field) in node["properties"].as_object().into_iter().flatten() {
            let path = format!("{path}.{name}");
            let description = field["description"]
                .as_str()
                .filter(|text| !text.trim().is_empty())
                .unwrap_or_else(|| panic!("missing help for {path}"));
            let default = if let Some(value) = field.get("x-help-default").or(field.get("default")) {
                format!("default {value}")
            } else if node["required"].as_array().is_some_and(|keys| keys.iter().any(|key| key == name)) {
                "required".into()
            } else {
                "default omitted".into()
            };
            lines.insert(path.clone(), format!("{path}: {description} ({default})"));
            visit(root, field, &path, lines);
        }
        for keyword in ["anyOf", "oneOf", "allOf"] {
            for branch in node[keyword].as_array().into_iter().flatten() {
                visit(root, branch, path, lines);
            }
        }
        if node.get("items").is_some() || node.get("prefixItems").is_some() {
            let path = format!("{path}[]");
            if let Some(items) = node.get("items") {
                visit(root, items, &path, lines);
            }
            for item in node["prefixItems"].as_array().into_iter().flatten() {
                visit(root, item, &path, lines);
            }
        }
    }

    let schema = schemars::schema_for!(TerrainOptions).to_value();
    let mut lines = BTreeMap::new();
    visit(&schema, &schema, "geo/terrain", &mut lines);
    lines
}

#[cfg(test)]
#[test]
fn published_help_matches_terrain_options() {
    let published: Vec<_> = include_str!("../v2/reference.txt")
        .lines()
        .filter(|line| line.starts_with("geo/terrain."))
        .collect();
    let generated: Vec<_> = option_help().into_values().collect();
    assert_eq!(published, generated, "run scripts/generate-docs");
}
