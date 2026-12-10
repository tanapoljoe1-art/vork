//! JSON Schema bundle for `sim`, `geo`, and native `std` builders.
//!
//! Emitted during `scripts/generate-docs` into `packages/ts/builders.schema.json`
//! so TypeScript contracts, Python contracts/wrappers, defaults, and `HELP.txt`
//! derive from one Rust source of truth.
use super::{geo, modelling, sim, std_helpers, terrain};
use schemars::{JsonSchema, generate::SchemaSettings};
use serde_json::{Value, json};

pub fn schema_for<T: JsonSchema>() -> Value {
    let mut value = SchemaSettings::draft2020_12()
        .for_deserialize()
        .into_generator()
        .into_root_schema_for::<T>()
        .to_value();
    value.sort_all_objects();
    value
}

/// Top-level JSON object property keys of a schema, sorted.
pub fn object_keys(schema: &Value) -> Vec<String> {
    schema["properties"]
        .as_object()
        .map(|props| props.keys().cloned().collect())
        .unwrap_or_default()
}

/// Cached property keys of a Rust contract struct, derived from its `JsonSchema`.
pub fn schema_keys<T: JsonSchema + 'static>() -> &'static [String] {
    static CACHE: std::sync::Mutex<
        Option<std::collections::HashMap<std::any::TypeId, &'static [String]>>,
    > = std::sync::Mutex::new(None);
    let mut guard = CACHE.lock().unwrap();
    let map = guard.get_or_insert_with(Default::default);
    *map.entry(std::any::TypeId::of::<T>()).or_insert_with(|| {
        let schema = schema_for::<T>();
        Box::leak(object_keys(&schema).into_boxed_slice())
    })
}

/// Combined JSON Schema document for all Rust-owned library builders.
pub fn builder_schemas() -> Value {
    let terrain_fields = &[
        "height",
        "spacing",
        "origin",
        "noise",
        "erode",
        "strata",
        "cliffs",
        "height_mask",
        "slope_mask",
    ];
    let boolean_fields = &["operation", "inputs"];
    let bevel_fields = &["input", "width", "segments", "angle"];

    let mut document = json!({
        "sim": {
            "grid_names": sim::GRID_NAMES,
            "order": ["particles", "smoke", "rigid", "soft"],
            "help_order": ["smoke", "rigid", "particles", "soft"],
            "builders": {
                "smoke": {
                    "options_type": "SmokeOptions",
                    "result_type": "BuildResult",
                    "fields": sim::SmokeOptions::FIELDS,
                    "schema": schema_for::<sim::SmokeOptions>(),
                },
                "rigid": {
                    "options_type": "RigidOptions",
                    "result_type": "RigidResult",
                    "fields": sim::RigidOptions::FIELDS,
                    "schema": schema_for::<sim::RigidOptions>(),
                },
                "particles": {
                    "options_type": "ParticleOptions",
                    "result_type": "BuildResult",
                    "fields": sim::ParticleOptions::FIELDS,
                    "schema": schema_for::<sim::ParticleOptions>(),
                },
                "soft": {
                    "options_type": "SoftOptions",
                    "result_type": "BuildResult",
                    "fields": sim::SoftOptions::FIELDS,
                    "schema": schema_for::<sim::SoftOptions>(),
                },
            },
            "rigid_result": schema_for::<sim::RigidResult>(),
        },
        "geo": {
            "order": ["ocean", "terrain", "boolean", "bevel", "fracture", "scatter"],
            "builders": {
                "ocean": {
                    "fields": geo::OceanOptions::FIELDS,
                    "reads_scene": false,
                    "schema": schema_for::<geo::OceanOptions>(),
                },
                "terrain": {
                    "fields": terrain_fields,
                    "reads_scene": false,
                    "schema": schema_for::<terrain::TerrainOptions>(),
                },
                "boolean": {
                    "fields": boolean_fields,
                    "reads_scene": true,
                    "schema": schema_for::<modelling::Boolean>(),
                },
                "bevel": {
                    "fields": bevel_fields,
                    "reads_scene": true,
                    "schema": schema_for::<modelling::Bevel>(),
                },
                "fracture": {
                    "fields": geo::FractureOptions::FIELDS,
                    "reads_scene": true,
                    "schema": schema_for::<geo::FractureOptions>(),
                },
                "scatter": {
                    "fields": geo::ScatterOptions::SDK_FIELDS,
                    "reads_scene": true,
                    "schema": schema_for::<geo::ScatterOptions>(),
                    "volume_schema": schema_for::<geo::ScatterVolumeOptions>(),
                },
            },
        },
        "std": {
            "helpers": {
                "text": {
                    "fields": std_helpers::TextOptions::FIELDS,
                    "doc": std_helpers::TextOptions::DOC,
                    "help": std_helpers::TextOptions::HELP,
                    "schema": schema_for::<std_helpers::TextOptions>(),
                },
                "extrude": {
                    "fields": std_helpers::ExtrudeOptions::FIELDS,
                    "doc": std_helpers::ExtrudeOptions::DOC,
                    "help": std_helpers::ExtrudeOptions::HELP,
                    "schema": schema_for::<std_helpers::ExtrudeOptions>(),
                },
                "sweep": {
                    "fields": std_helpers::SweepOptions::FIELDS,
                    "doc": std_helpers::SweepOptions::DOC,
                    "help": std_helpers::SweepOptions::HELP,
                    "schema": schema_for::<std_helpers::SweepOptions>(),
                },
                "environment": {
                    "fields": std_helpers::EnvironmentImageOptions::FIELDS,
                    "doc": std_helpers::EnvironmentImageOptions::DOC,
                    "python_doc": std_helpers::EnvironmentImageOptions::PYTHON_DOC,
                    "schema": schema_for::<std_helpers::EnvironmentImageOptions>(),
                },
                "sky": {
                    "fields": std_helpers::SkyOptions::FIELDS,
                    "doc": std_helpers::SkyOptions::DOC,
                    "schema": schema_for::<std_helpers::SkyOptions>(),
                },
            },
        },
    });
    document.sort_all_objects();
    document
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn keys(schema: &Value) -> BTreeSet<String> {
        schema["properties"]
            .as_object()
            .expect("object schema properties")
            .keys()
            .cloned()
            .collect()
    }

    fn list(value: &Value) -> BTreeSet<String> {
        value
            .as_array()
            .expect("field list")
            .iter()
            .map(|v| v.as_str().expect("string field").to_owned())
            .collect()
    }

    #[test]
    fn builder_field_orders_match_rust_struct_schemas_exactly() {
        let doc = builder_schemas();
        for (name, entry) in doc["sim"]["builders"].as_object().unwrap() {
            let ordered = entry["fields"].as_array().unwrap();
            let unique = list(&entry["fields"]);
            assert_eq!(ordered.len(), unique.len(), "sim/{name}: duplicate field");
            assert_eq!(unique, keys(&entry["schema"]), "sim/{name}: field order drifted from struct");
        }
        for (name, entry) in doc["geo"]["builders"].as_object().unwrap() {
            let ordered = entry["fields"].as_array().unwrap();
            let unique = list(&entry["fields"]);
            assert_eq!(ordered.len(), unique.len(), "geo/{name}: duplicate field");
            let mut expected = keys(&entry["schema"]);
            if let Some(volume) = entry.get("volume_schema") {
                expected.extend(keys(volume));
            }
            expected.remove("name");
            assert_eq!(unique, expected, "geo/{name}: field order drifted from struct");
        }
        for (name, entry) in doc["std"]["helpers"].as_object().unwrap() {
            let ordered = entry["fields"].as_array().unwrap();
            let unique = list(&entry["fields"]);
            assert_eq!(ordered.len(), unique.len(), "std/{name}: duplicate field");
            let mut expected = keys(&entry["schema"]);
            if matches!(name.as_str(), "text" | "extrude" | "sweep") {
                expected.remove("name");
            }
            assert_eq!(unique, expected, "std/{name}: field order drifted from struct");
        }
    }

    #[test]
    fn builder_schemas_list_keys_in_sorted_order() {
        fn check(value: &Value, path: &str) {
            match value {
                Value::Object(map) => {
                    let keys: Vec<_> = map.keys().collect();
                    assert!(keys.windows(2).all(|pair| pair[0] <= pair[1]), "{path}: {keys:?}");
                    for (key, value) in map {
                        check(value, &format!("{path}/{key}"));
                    }
                }
                Value::Array(items) => {
                    for (index, item) in items.iter().enumerate() {
                        check(item, &format!("{path}/{index}"));
                    }
                }
                _ => {}
            }
        }
        check(&builder_schemas(), "builders");
    }
}
