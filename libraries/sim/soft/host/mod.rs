//! Rest geometry and material assembly for deformable particles.
mod binding;
mod build;
mod collider;
pub mod cook;
pub mod material;
pub mod rest;
mod sampling;
mod self_bvh;
mod source;
pub(super) use build::expand;

fn check_option_keys(options: &serde_json::Map<String, serde_json::Value>) -> anyhow::Result<()> {
    super::check_schema_keys(
        options,
        "options",
        "soft option",
        vork_scene::libraries::builders::schema_keys::<vork_scene::libraries::sim::SoftOptions>(),
    )
}

fn validate_records(records: &[&vork_scene::v2::SolverRecord]) -> anyhow::Result<()> {
    if records.len() <= 1 {
        return Ok(());
    }
    let bodies: Vec<String> = records
        .iter()
        .map(|record| {
            let body = record.options.get("body").and_then(serde_json::Value::as_str).unwrap_or("<unnamed body>");
            let name = record.options.get("name").and_then(serde_json::Value::as_str).unwrap_or("<unnamed>");
            format!("{body} ({name})")
        })
        .collect();
    anyhow::bail!(
        "soft-to-soft contact is unsupported for nodes {}; simulate one soft body per scene",
        bodies.join(", ")
    )
}

/// Warm the fixed surface-cloth programs (self-contact, collider contact, and animated pins).
fn setup_scenes() -> anyhow::Result<Vec<String>> {
    use serde_json::json;
    let quad = json!({
        "version": 2,
        "buffers": {
            "c_pos": { "type": "vec3", "data": [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]] },
            "c_nrm": { "type": "vec3", "data": [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]] },
            "c_dp":  { "type": "vec3", "data": [[0.0, 0.1, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]] },
            "c_idx": { "type": "u32", "data": [0, 1, 2, 0, 2, 3] },
            "f_pos": { "type": "vec3", "data": [[-1.0, 0.0, -1.0], [-1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, -1.0]] },
            "f_nrm": { "type": "vec3", "data": [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]] },
            "f_idx": { "type": "u32", "data": [0, 1, 2, 0, 2, 3] }
        },
        "geometry": {
            "cloth_geo": { "attributes": { "POSITION": "c_pos", "NORMAL": "c_nrm" }, "indices": "c_idx" },
            "pinned_geo": {
                "attributes": { "POSITION": "c_pos", "NORMAL": "c_nrm" },
                "indices": "c_idx",
                "morphs": { "lift": { "POSITION": "c_dp" } }
            },
            "floor_geo": { "attributes": { "POSITION": "f_pos", "NORMAL": "f_nrm" }, "indices": "f_idx" }
        },
        "nodes": [
            { "type": "mesh", "name": "cloth", "geometry": "cloth_geo" },
            { "type": "mesh", "name": "pinned", "geometry": "pinned_geo", "morph_weights": { "lift": 0.0 } },
            { "type": "mesh", "name": "floor", "geometry": "floor_geo" }
        ]
    });
    let with_collider = super::build(
        "soft",
        quad.clone(),
        &json!({ "body": "cloth", "collider": "floor", "pins": [0], "iterations": 4 }),
        "setup_collider",
    )?;
    let self_pinned = super::build(
        "soft",
        quad,
        &json!({ "body": "pinned", "pins": [0], "iterations": 4 }),
        "setup_pinned",
    )?;
    Ok(vec![
        serde_json::to_string(&with_collider["scene"])?,
        serde_json::to_string(&self_pinned["scene"])?,
    ])
}

pub(super) const LIBRARY: super::SimLibrary = super::SimLibrary {
    name: "soft",
    library: "sim/soft",
    help: include_str!("../HELP.txt"),
    help_has_all_marker: true,
    allow_unrecorded_kernels: false,
    replace_needs_document: true,
    look_override: None,
    setup_recipes: &[super::SetupRecipe {
        name: "soft-surface",
        common: false,
        warm_pipelines: true,
        scenes: setup_scenes,
    }],
    check_option_keys,
    validate_records,
    fixed_nodes: |_| Vec::new(),
    post_build_validate: None,
    published_pose_groups: |_| std::collections::BTreeMap::new(),
    expand,
};
