//! Unstable, internal: all Rust APIs in this crate are free to change.
//!
//! Native Rust implementations of the `std/*`, `geo/*` and `sim/*` JSON builders.
#![cfg_attr(not(test), deny(clippy::print_stderr))]
pub mod scatter;
#[path = "../../../libraries/geo/ocean/host.rs"]
pub mod ocean;
pub mod terrain;
pub mod modelling;
pub mod shapes;
mod expand;
pub use expand::{Erosion, Expansion, Packed, PackedColumns, PackedGeometry, expand_geometry_with, expand_scene, expand_scene_with, load_scene, pack_terrain};
pub mod environment;
pub mod hdr;
pub mod sim;
mod extrude;
pub mod operation_graph;
pub mod moda;
mod sky;
mod skin_curves;
pub use skin_curves::{SKIN_CURVES_PROGRAM, SURFACE_CURVES_PROGRAM};
mod sweep;
mod text;
#[cfg(test)]
pub(crate) use vork_limits::test_heap;
#[cfg(test)]
#[global_allocator]
static COUNTING: vork_limits::test_heap::Counting = vork_limits::test_heap::Counting;
pub use text::input_help as text_input_help;

use anyhow::Result;
#[cfg(test)]
use serde_json::Value;

pub const HELP: &str = include_str!("help.txt");

/// Per-shape vertex budget across std geometry builders, including cap and seam duplicates.
pub(crate) const MAX_SHAPE_VERTICES: usize = 262_144;

fn check_shape_vertices(existing: usize, groups: usize, vertices_per_group: usize) -> Result<()> {
    anyhow::ensure!(
        existing.saturating_add(groups.saturating_mul(vertices_per_group)) <= MAX_SHAPE_VERTICES,
        "std geometry exceeds the limit of {MAX_SHAPE_VERTICES} vertices per shape; simplify the shape or split it into smaller parts"
    );
    Ok(())
}

/// Scale every corner by one factor so each shared edge fits, preserving unequal radii.
/// Normalizes first so sums of finite radii cannot overflow.
pub(crate) fn clamp_radii(radii: &[f64], edges: &[(f64, &[usize])]) -> Result<Vec<f64>> {
    for &r in radii {
        anyhow::ensure!(r.is_finite() && r >= 0., "radius must be finite and >= 0");
    }
    let maximum = radii.iter().copied().fold(0f64, f64::max);
    if maximum == 0. {
        return Ok(radii.to_vec());
    }
    let mut fitted = maximum;
    for (length, corners) in edges {
        let sum: f64 = corners.iter().map(|&i| radii[i] / maximum).sum();
        if sum > 0. {
            fitted = fitted.min(length / sum);
        }
    }
    if fitted == maximum {
        Ok(radii.to_vec())
    } else {
        Ok(radii.iter().map(|r| (r / maximum) * fitted).collect())
    }
}

pub fn evaluate(function: &str, argument: &str) -> Result<String> {
    evaluate_uncached(function, argument, &|_, _| Ok(()))
}

fn evaluate_uncached(function: &str, argument: &str,
    observed: &dyn Fn(&std::path::Path, &[u8]) -> Result<()>,
) -> Result<String> {
    evaluate_observed(function, argument, observed, || None, |_| {})
}

/// The embedded geometry builders and terrain have closed inputs. The caller
/// owns the key (including these sources and the complete call), storage and
/// eviction. File-dependent builders such as text bypass the cache.
pub fn evaluate_with_cache(
    function: &str,
    argument: &str,
    read: impl FnOnce() -> Option<String>,
    write: impl FnOnce(&str),
) -> Result<String> {
    evaluate_observed(function, argument, &|_, _| Ok(()), read, write)
}

/// Report the bytes used by native builders, including recursive expansion.
/// Pure builders can still use their ordinary host cache.
pub fn evaluate_observed(
    function: &str,
    argument: &str,
    observed: &dyn Fn(&std::path::Path, &[u8]) -> Result<()>,
    read: impl FnOnce() -> Option<String>,
    write: impl FnOnce(&str),
) -> Result<String> {
    match function {
        "expand" => {
            let mut scene = serde_json::from_str(argument)?;
            expand_scene_with(&mut scene, &vork_inputs::current_dir()?, &|_, _, name, args|
                evaluate_uncached(name, args, observed))?;
            return Ok(serde_json::to_string(&scene)?);
        }
        "sky" => return sky::evaluate(argument),
        "skin-curves" => return skin_curves::evaluate(argument),
        "text" => return text::evaluate(argument, observed),
        "extrude" => return extrude::evaluate(argument),
        "sweep" => return sweep::evaluate(argument),
        _ => {}
    }
    if let Some(result) = read() {
        return Ok(result);
    }
    let result = match function {
        "geo/terrain" => terrain::evaluate(argument),
        _ => shapes::evaluate(function, argument),
    }?;
    write(&result);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_cache_reuses_the_bake_and_rebuilds_changed_heights() {
        let cache = std::cell::RefCell::new(std::collections::BTreeMap::new());
        let hits = std::cell::Cell::new(0);
        let load_height = |argument: &str| {
            let result = evaluate_with_cache(
                "geo/terrain",
                argument,
                || {
                    let result = cache.borrow().get(argument).cloned();
                    if result.is_some() {
                        hits.set(hits.get() + 1);
                    }
                    result
                },
                |result| {
                    cache
                        .borrow_mut()
                        .insert(argument.to_owned(), result.to_owned());
                },
            )
            .unwrap();
            let fragment: Value = serde_json::from_str(&result).unwrap();
            fragment["buffers"]["hill_mesh_POSITION"]["data"][0][1]
                .as_f64()
                .unwrap()
        };
        let original = r#"{"name":"hill","height":[[1,2],[3,4]],"spacing":1}"#;
        let changed = r#"{"name":"hill","height":[[5,2],[3,4]],"spacing":1}"#;
        let initial_height = load_height(original);
        assert!((load_height(original) - initial_height).abs() < 1e-9);
        assert_eq!(hits.get(), 1, "the second load should hit the cache");
        assert!((load_height(changed) - initial_height - 4.0).abs() < 1e-9);
        assert_eq!(hits.get(), 1, "changed terrain options should miss the cache");
        assert_eq!(cache.borrow().len(), 2);
    }

    #[test]
    fn closed_geometry_reuses_exact_results_without_hiding_changed_or_invalid_calls() {
        let cache = std::cell::RefCell::new(std::collections::BTreeMap::new());
        let writes = std::cell::Cell::new(0);
        let cached = |function: &str, argument: &str| {
            let key = (function.to_owned(), argument.to_owned());
            evaluate_with_cache(function, argument,
                || cache.borrow().get(&key).cloned(),
                |result| {
                    writes.set(writes.get() + 1);
                    cache.borrow_mut().insert(key.clone(), result.to_owned());
                })
        };
        let calls = [
            ("sphere", r#"{"radius":0.85,"segments":16,"rings":8}"#),
            ("sphere", r#"{"radius":0.9,"segments":16,"rings":8}"#),
            ("box", r#"{"size":[0.9,0.9,0.9]}"#),
            ("grid", r#"{"size":[200,200]}"#),
        ];
        for (function, argument) in calls {
            let expected = evaluate(function, argument).unwrap();
            assert_eq!(cached(function, argument).unwrap(), expected);
            assert_eq!(cached(function, argument).unwrap(), expected);
        }
        assert_eq!(writes.get(), calls.len());
        assert!(cached("sphere", r#"{"radius":-1}"#).is_err());
        let error = cached("shpere", "{}").unwrap_err().to_string();
        assert!(error.contains("unknown standard-library function shpere"), "{error}");
        assert_eq!(writes.get(), calls.len(), "failed calls are never published");
    }

    #[test]
    fn file_dependent_builders_do_not_consult_closed_geometry_cache() {
        let argument = serde_json::json!({"body":"A", "font": std::env::temp_dir()
            .join(format!("vork-std-cache-missing-font-{}.ttf", std::process::id()))}).to_string();
        let error = evaluate_with_cache("text", &argument,
            || panic!("a font read cannot be replaced by a closed-input cache hit"),
            |_| panic!("a file-dependent result cannot be published here")).unwrap_err();
        assert!(error.chain().any(|cause| cause.is::<std::io::Error>()));
    }

    #[test]
    fn geometry_names_default_to_builder() {
        for (builder, options) in [
            ("box", serde_json::json!({})),
            ("sphere", serde_json::json!({})),
            ("grid", serde_json::json!({})),
            ("cylinder", serde_json::json!({})),
            ("cone", serde_json::json!({})),
            ("torus", serde_json::json!({})),
            ("capsule", serde_json::json!({})),
            ("revolve", serde_json::json!({"profile":[[0,0],[1,0],[1,1],[0,1]]})),
            ("rounded_box", serde_json::json!({})),
            (
                "extrude",
                serde_json::json!({"outline":[[0,0],[1,0],[0,1]]}),
            ),
            (
                "text",
                serde_json::json!({"body":"x","font":concat!(env!("CARGO_MANIFEST_DIR"),"/tests/fonts/LiberationSans-Regular.ttf")}),
            ),
        ] {
            let implicit: Value =
                serde_json::from_str(&evaluate(builder, &options.to_string()).unwrap()).unwrap();
            let mut explicit = options.clone();
            explicit["name"] = builder.into();
            let expected: Value =
                serde_json::from_str(&evaluate(builder, &explicit.to_string()).unwrap()).unwrap();
            assert_eq!(implicit, expected, "{builder}");
            assert_eq!(
                implicit["geometry"][builder]["attributes"]["POSITION"],
                format!("{builder}_position")
            );
            assert_eq!(implicit["buffers"].as_object().unwrap().len(), 4);
            explicit["name"] = "custom".into();
            let named: Value =
                serde_json::from_str(&evaluate(builder, &explicit.to_string()).unwrap()).unwrap();
            assert_eq!(
                named["geometry"]["custom"]["attributes"]["POSITION"],
                "custom_position"
            );
            for name in [
                serde_json::json!(""),
                serde_json::json!("bad/name"),
                Value::Null,
            ] {
                explicit["name"] = name;
                assert!(
                    evaluate(builder, &explicit.to_string()).is_err(),
                    "{builder}"
                );
            }
        }
    }

    #[test]
    fn oversized_radii_fit_the_full_extent() {
        for (requested, canonical) in [
            (
                r#"{"size":[0.18,0.18,0.012],"radius":0.02}"#,
                r#"{"size":[0.18,0.18,0.012],"radius":0.006}"#,
            ),
            (
                r#"{"size":[1,0,2],"radius":1}"#,
                r#"{"size":[1,0,2],"radius":0}"#,
            ),
        ] {
            assert_eq!(
                evaluate("rounded_box", requested).unwrap(),
                evaluate("rounded_box", canonical).unwrap()
            );
        }
    }

    #[test]
    fn geometry_and_errors() {
        let fragment: Value = serde_json::from_str(
            &evaluate("rounded_box", r#"{"name":"cube","radius":0}"#).unwrap(),
        )
        .unwrap();
        assert_eq!(
            fragment["buffers"]["cube_position"]["data"]
                .as_array()
                .unwrap()
                .len(),
            24
        );
        for argument in [
            r#"{"radius":-1}"#,
            r#"{"segment":8}"#,
            r#"{"size":[1,2]}"#,
            "not JSON",
        ] {
            assert!(evaluate("rounded_box", argument).is_err(), "{argument}");
        }
        for argument in [r#"{"font":"font.ttf"}"#, r#"{"body":"x"}"#] {
            assert!(
                evaluate("text", argument)
                    .unwrap_err()
                    .to_string()
                    .contains("missing field")
            );
        }
    }
}
