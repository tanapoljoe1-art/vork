//! Shape-space mass properties. The solver advances the centre of mass and
//! publishes the render origin by subtracting the rotated local centre.
mod build;

pub(super) use build::{check_option_keys, expand};
mod hull;
mod mesh;
pub(super) use mesh::{ColliderWords, collider_scene};
mod solids;

fn check_keys(
    object: &serde_json::Map<String, serde_json::Value>,
    path: &str,
    allowed: &[&str],
) -> Result<()> {
    super::check_keys(object, path, "rigid option", allowed)
}

/// Nodes a rigid solver bakes as fixed triangle meshes.
pub(super) fn fixed_nodes(options: &serde_json::Map<String, serde_json::Value>) -> Vec<String> {
    options.get("collider").and_then(serde_json::Value::as_array).into_iter().flatten()
        .filter(|collider| collider["shape"]["type"] == "triangle_mesh")
        .filter_map(|collider| collider["node"].as_str().map(str::to_owned))
        .collect()
}

use anyhow::{Result, ensure};
use glam::{DMat3, DVec3};

struct MassProperties {
    centre: DVec3,
    inertia: DMat3,
}

fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

impl MassProperties {
    fn from_covariance(mass: f64, centre: DVec3, covariance: DMat3) -> Result<Self> {
        ensure!(
            mass.is_finite() && mass > 0.0,
            "give a positive finite mass in kg"
        );
        let trace = covariance.x_axis.x + covariance.y_axis.y + covariance.z_axis.z;
        let inertia = mass * (DMat3::from_diagonal(DVec3::splat(trace)) - covariance);
        ensure!(
            centre.is_finite() && inertia.is_finite() && inertia.determinant() > 0.0,
            "shape has singular or non-finite mass properties"
        );
        Ok(Self { centre, inertia })
    }

    fn solid_box(mass: f64, size: DVec3) -> Result<Self> {
        ensure!(
            size.is_finite() && size.min_element() > 0.0,
            "give positive finite box dimensions"
        );
        Self::from_covariance(mass, DVec3::ZERO, DMat3::from_diagonal(size * size / 12.0))
    }

    fn sphere(mass: f64, radius: f64) -> Result<Self> {
        ensure!(
            radius.is_finite() && radius > 0.0,
            "give a positive finite sphere radius"
        );
        Self::from_covariance(mass, DVec3::ZERO, DMat3::IDENTITY * (radius * radius / 5.0))
    }

    /// Integrate the tetrahedra between an interior point and the triangles
    /// of a closed convex hull. Coordinates are relative to that point to
    /// keep a distant render pivot out of the second-moment subtraction.
    fn hull(mass: f64, vertices: &[DVec3], triangles: &[[usize; 3]]) -> Result<Self> {
        ensure!(
            vertices.len() >= 4,
            "supply a three-dimensional convex hull"
        );
        let origin = vertices.iter().sum::<DVec3>() / vertices.len() as f64;
        let mut volume6 = 0.0;
        let mut first = DVec3::ZERO;
        let mut second = DMat3::ZERO;
        for &[i, j, k] in triangles {
            ensure!(
                i < vertices.len() && j < vertices.len() && k < vertices.len(),
                "invalid hull triangle"
            );
            let [a, b, c] = [i, j, k].map(|index| vertices[index] - origin);
            let weight = a.dot(b.cross(c)).abs();
            let sum = a + b + c;
            volume6 += weight;
            first += weight * sum / 4.0;
            second += (outer(sum, sum) + outer(a, a) + outer(b, b) + outer(c, c)) * (weight / 20.0);
        }
        ensure!(
            volume6.is_finite() && volume6 > 0.0,
            "convex hull has no finite volume"
        );
        let centre = first / volume6;
        Self::from_covariance(
            mass,
            origin + centre,
            second / volume6 - outer(centre, centre),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_cloud_box_matches_analytic_inertia() {
        let mut points = vec![DVec3::ZERO];
        for x in [-1., 1.] {
            for y in [-1.5, 1.5] {
                for z in [-2., 2.] {
                    points.push(DVec3::new(x, y, z));
                }
            }
        }
        points.push(points[1]);
        let faces = hull::triangulate(&points).unwrap();
        assert_eq!(faces.len(), 12);
        let props = MassProperties::hull(12., &points, &faces).unwrap();
        assert!(props.centre.length() < 1e-12);
        assert!(
            props
                .inertia
                .abs_diff_eq(DMat3::from_diagonal(DVec3::new(25., 20., 13.)), 1e-12)
        );
        assert!(
            hull::triangulate(&[DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::X + DVec3::Y]).is_err()
        );
    }

    #[test]
    fn offset_tetrahedron_keeps_pivot_and_full_tensor() {
        let pivot = DVec3::new(1e6, -1e6, 2e6);
        let points = [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z].map(|v| v + pivot);
        let props =
            MassProperties::hull(80., &points, &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
                .unwrap();
        assert_eq!(props.centre, pivot + DVec3::splat(0.25));
        let expected = DMat3::from_cols_array(&[6., 1., 1., 1., 6., 1., 1., 1., 6.]);
        assert!(props.inertia.abs_diff_eq(expected, 1e-12));
    }

    #[test]
    fn analytic_solids_use_full_box_extents_and_sphere_radius() {
        let box_props = MassProperties::solid_box(12., DVec3::new(2., 3., 4.)).unwrap();
        assert!(
            box_props
                .inertia
                .abs_diff_eq(DMat3::from_diagonal(DVec3::new(25., 20., 13.)), 1e-12)
        );
        let ball = MassProperties::sphere(5., 2.).unwrap();
        assert!(ball.inertia.abs_diff_eq(DMat3::IDENTITY * 8., 1e-12));
    }
}

#[cfg(test)]
mod setup_tests {
    #[test]
    fn setup_scene_resolves_every_rigid_entry() {
        let bytes = vork_scene::libraries::RIGID_RECIPE.as_bytes();
        let scene = vork_scene::v2::Scene::from_json_for_export(bytes, bytes, None).unwrap();
        for entry in std::fs::read_dir(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../libraries/sim/rigid/programs"
        ))
        .unwrap()
        {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("slang") {
                continue;
            }
            let name = path.file_stem().unwrap().to_str().unwrap();
            assert_eq!(
                scene.programs[name].source.as_deref(),
                vork_scene::libraries::compute_program(&format!("sim/rigid_{name}"))
            );
        }
    }

    /// Sort, refit and query derive one heap from the body count.
    #[test]
    fn broad_phase_passes_share_one_heap_derivation() {
        let program = |name| vork_scene::libraries::compute_program(name).unwrap();
        let derivation = |source: &'static str| {
            let start = source.find("// The heap is derived").unwrap();
            let end = start + source[start..].find("\n}\n").unwrap();
            &source[start..end]
        };
        let sort = derivation(program("sim/rigid_sort_bounds"));
        for name in ["sim/rigid_build_bounds", "sim/rigid_query_pairs"] {
            assert_eq!(derivation(program(name)), sort, "{name}");
            assert!(!program(name).contains("leaf_start"), "{name}");
        }
        let recipe: serde_json::Value =
            serde_json::from_str(vork_scene::libraries::RIGID_RECIPE).unwrap();
        for pass in ["sort_bounds", "build_bounds", "query_pairs"] {
            let inputs = &recipe["materials"][pass]["inputs"];
            assert!(inputs.get("leaf_start").is_none() && inputs.get("body_count").is_some(), "{pass}");
        }
    }

    /// The builder sizes workgroup passes by the blocks the kernels hold.
    #[test]
    fn workgroup_blocks_match_their_kernels() {
        use super::build::{AXIS_LANES, REFIT_SPAN, SORT_BLOCK};
        let program = |name| vork_scene::libraries::compute_program(name).unwrap();
        assert!(program("sim/rigid_sort_bounds").contains(&format!("static const uint BLOCK = {SORT_BLOCK};")));
        assert!(program("sim/rigid_build_bounds").contains(&format!("static const uint SPAN = {REFIT_SPAN};")));
        assert!(AXIS_LANES.is_power_of_two() && AXIS_LANES <= 64);
    }

    /// The builder bakes the fixed-mesh hierarchy and triangle rows once;
    /// admission compares them with a rebuild from the solver record. No
    /// bundled pass may write them, or a tick could leave that checked copy.
    #[test]
    fn bundled_rigid_passes_never_write_derived_columns() {
        for entry in std::fs::read_dir(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../libraries/sim/rigid/programs"
        ))
        .unwrap()
        {
            let path = entry.unwrap().path();
            let source = std::fs::read_to_string(&path).unwrap();
            for column in [
                "mesh_base", "mesh_start", "mesh_end", "mesh_lower", "mesh_upper", "mesh_escape",
                "mesh_leaf", "corner_ring", "local_vertex", "vertex_start", "vertex_count",
            ] {
                for access in ["_store", "_atomic"] {
                    assert!(!source.contains(&format!("{column}{access}")), "{} writes {column}", path.display());
                }
            }
        }
    }

    #[test]
    fn rigid_pose_recipe_binds_its_condition_word() {
        let recipe: serde_json::Value =
            serde_json::from_str(vork_scene::libraries::RIGID_RECIPE).unwrap();
        assert_eq!(recipe["materials"]["advance_pose"]["inputs"]["remaining_word"]["buffer"], "remaining_word");
        assert!(vork_scene::libraries::compute_program("sim/rigid_advance_pose_until").is_none());
    }
}

#[cfg(test)]
mod builder_tests {
    use serde_json::{Value, json};

    #[test]
    fn resident_islands_keep_convergence_through_2048_active_bodies() -> anyhow::Result<()> {
        for (count, dense) in [(65, false), (1025, false), (2048, false), (2049, true)] {
            let scene = json!({"version":2,"geometry":{"piece":{"std":"box"}}});
            let body = json!({"geometry":"piece","shape":{"type":"box","size":[1,1,1]}});
            let options = json!({"body":vec![body; count]});
            let result = crate::sim::build("rigid", scene, &options, "load")?;
            let scene = &result["scene"];
            let solve = &scene["materials"]["load_solve_contacts"]["inputs"];
            assert_eq!(solve["max_rows"].as_u64().unwrap_or(0) > 0, dense, "{count}");
            assert!(solve["iteration_limit"].as_u64() > solve["iterations"].as_u64());
            let steps = scene["simulation"]["steps"].as_array().unwrap();
            for program in ["sim/rigid_dense_solve_world", "sim/rigid_dense_colour"] {
                assert_eq!(steps.iter().any(|step| {
                    scene["programs"][step.as_str().unwrap()]["program"] == program
                }), dense, "{count} bodies, {program}");
            }
        }
        Ok(())
    }

    #[test]
    fn rigid_expands_std_geometry_for_triangle_colliders() -> anyhow::Result<()> {
        let piece = json!({"std":"box","size":[1,2,3]});
        let floor = json!({"std":"box","size":[6,1,6]});
        let scene = json!({"version":2,"geometry":{"piece":piece},
            "nodes":[{"type":"mesh","name":"floor","geometry":floor}]});
        let mut options = json!({"body":[{"geometry":"piece","shape":{"type":"box","size":[1,2,3]}}],
            "collider":[{"node":"floor","shape":{"type":"triangle_mesh"}}]});
        let result = crate::sim::build("rigid", scene.clone(), &options, "load")?;
        assert_eq!(result["scene"]["geometry"]["piece"], piece);
        assert_eq!(result["scene"]["nodes"][0]["geometry"], floor);
        assert_eq!(result["scene"]["programs"]["load_sample_0"]["dispatch"], 12);

        let expanded = &result["scene"];
        assert_eq!(expanded["programs"]["load_solve_contacts"]["program"], "sim/rigid_solve_contacts_world");
        let steps = expanded["simulation"]["steps"].as_array().unwrap();
        assert!(!steps.contains(&json!("load_sample_0")));
        assert!(!steps.contains(&json!("load_motion_fixed")));
        assert_eq!(expanded["programs"]["load_motion_fixed"]["dispatch"], 12);
        assert!(expanded["simulation"]["init"].as_array().unwrap().contains(&json!("load_pose_fixed")));
        assert!(!steps.contains(&json!("load_pose_fixed")));
        assert_eq!(expanded["programs"]["load_pose_fixed"]["dispatch"], 12);
        for pass in ["free_velocity", "swept_bounds", "order_pairs", "advance_pose", "pose_shape"] {
            assert_eq!(expanded["programs"][format!("load_{pass}")]["dispatch"], 1, "{pass}");
        }

        options["body"][0]["geometry"] = piece;
        let error = crate::sim::build("rigid", scene, &options, "load").unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("options.body[0].geometry"), "{message}");
        assert!(message.contains("string key in scene.geometry"), "{message}");
        Ok(())
    }

    #[test]
    fn primitive_colliders_share_one_endpoint_dispatch_in_body_order() -> anyhow::Result<()> {
        let names: Vec<_> = (0..12).rev().map(|i| format!("pin{i}")).collect();
        let nodes: Vec<_> = names.iter().map(|name| json!({"type":"mesh","name":name,"geometry":"box"})).collect();
        let colliders: Vec<_> = names.iter().map(|name| json!({"node":name,"shape":{"type":"box","size":[1,1,1]}})).collect();
        let scene = json!({"version":2,"geometry":{"box":{"std":"box"}},"nodes":nodes});
        let options = json!({"body":[{"geometry":"box","shape":{"type":"sphere","radius":0.25}}],"collider":colliders});
        let result = crate::sim::build("rigid", scene, &options, "pins")?;
        let scene = &result["scene"];
        for list in ["init","steps"] {
            let samples: Vec<_> = scene["simulation"][list].as_array().unwrap().iter()
                .filter(|name| name.as_str().unwrap().starts_with("pins_sample_")).collect();
            assert_eq!(samples, [&json!("pins_sample_0")]);
        }
        assert_eq!(scene["programs"]["pins_solve_contacts"]["program"], "sim/rigid_solve_contacts");
        assert_eq!(scene["programs"]["pins_sample_0"]["dispatch"], 12);
        let inputs = scene["materials"]["pins_sample_0"]["inputs"].as_object().unwrap();
        let sampled: Vec<_> = inputs.iter().filter_map(|(_, v)| v.get("geometry")?.as_str()).collect();
        assert_eq!(sampled, names);
        Ok(())
    }

    #[test]
    fn contact_tolerance_uses_the_range_of_the_final_velocity() -> anyhow::Result<()> {
        let scene = json!({"version":2,"geometry":{"box":{"std":"box"}}});
        let mut options = json!({"body":[{"geometry":"box","shape":{"type":"sphere","radius":0.25}}],
            "dt":1,"gravity":[3e38,3e38,0]});
        let result = crate::sim::build("rigid", scene.clone(), &options, "rig")?;
        let tolerance = result["scene"]["materials"]["rig_solve_contacts"]["inputs"]["tolerance"].as_f64().unwrap();
        assert!((tolerance / (3e36 * 2.0_f64.sqrt()) - 1.0).abs() < 1e-6);
        options["dt"] = json!(100);
        let error = crate::sim::build("rigid", scene, &options, "rig").unwrap_err();
        assert!(format!("{error:#}").contains("reduce gravity or dt"), "{error:#}");
        Ok(())
    }

    #[test]
    fn fixed_box_does_not_evaluate_unrelated_terrain() -> anyhow::Result<()> {
        // Invalid spacing makes an accidental terrain evaluation fail before
        // allocating the mesh. The full bake is exercised by the CLI timing.
        let terrain = json!({"geo":"terrain","spacing":0,"height":vec![vec![0; 4096]; 4096]});
        let scene = json!({"version":2,"geometry":{
            "box":{"std":"box"}, "terrain":terrain
        }, "nodes":[{"type":"mesh","name":"floor","geometry":"box"}]});
        let options = json!({"body":[{"geometry":"box","shape":{"type":"sphere","radius":0.25}}],
            "collider":[{"node":"floor","shape":{"type":"triangle_mesh"}}]});
        let result = crate::sim::build("rigid", scene, &options, "rig")?;
        assert_eq!(result["scene"]["programs"]["rig_sample_0"]["dispatch"], 12);
        assert_eq!(result["scene"]["geometry"]["terrain"]["height"].as_array().unwrap().len(), 4096);
        Ok(())
    }

    /// Audit 226 item 6: a small collider view of a large file reads the
    /// view only. The file is sparse: 2 GiB of holes, then the floor.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_small_collider_view_reads_only_its_bytes() -> anyhow::Result<()> {
        use std::io::{Seek, Write};
        fn peak_kib() -> Option<u64> {
            let status = std::fs::read_to_string("/proc/self/status").ok()?;
            status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?.trim().trim_end_matches("kB").trim().parse().ok()
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("large.bin");
        let offset: u64 = 2 << 30;
        let mut file = std::fs::File::create(&path)?;
        file.seek(std::io::SeekFrom::Start(offset))?;
        for v in [-1f32, 0., -1., -1., 0., 1., 1., 0., 1., 1., 0., -1.] { file.write_all(&v.to_le_bytes())?; }
        for i in [0u32, 1, 2, 0, 2, 3] { file.write_all(&i.to_le_bytes())?; }
        drop(file);
        let file = path.to_str().unwrap();
        let scene = json!({"version":2,"buffers":{
                "position":{"type":"vec3","file":file,"offset":offset,"count":4},
                "index":{"type":"u32","file":file,"offset":offset + 48,"count":6}},
            "geometry":{"box":{"std":"box"},"floor":{"attributes":{"POSITION":"position"},"indices":"index"}},
            "nodes":[{"type":"mesh","name":"floor","geometry":"floor"}]});
        let options = json!({"body":[{"geometry":"box","shape":{"type":"sphere","radius":0.25}}],
            "collider":[{"node":"floor","shape":{"type":"triangle_mesh"}}]});
        let before = peak_kib();
        let result = crate::sim::build("rigid", scene, &options, "rig")?;
        assert_eq!(result["scene"]["programs"]["rig_sample_0"]["dispatch"], 2);
        if let (Some(before), Some(after)) = (before, peak_kib()) {
            assert!(after < before + (256 << 10), "peak memory grew from {before} KiB to {after} KiB");
        }
        Ok(())
    }

    /// Audit 240 item 1: the builder reads the scene through the regular
    /// lowerer, so a writer that binds the collider's buffer is found
    /// however either is spelled. Identical inline definitions lower to one
    /// buffer, as admission sees them.
    #[test]
    fn a_writer_aliasing_a_collider_buffer_is_refused_in_every_spelling() {
        let positions = json!({"type":"vec3","data":[[-1,0,-1],[-1,0,1],[1,0,1],[1,0,-1]]});
        let indices = json!({"type":"u32","data":[0,1,2,0,2,3]});
        let writer = json!({"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { points_store(0, points_load(1)); }",
            "schedule":"simulation","dispatch":1});
        let floor = json!({"attributes":{"POSITION":positions},"indices":indices});
        let named = json!({"attributes":{"POSITION":"floor_position"},"indices":"floor_index"});
        let buffers = json!({"floor_position":positions,"floor_index":indices});
        let node = |geometry: &Value| json!([{"name":"parent","children":[{"type":"mesh","name":"floor","geometry":geometry}]}]);
        // (geometry table, node geometry, buffers, the buffer the writer binds, an inline program)
        let spellings = [
            ("inline rows in named geometry", json!({"floor":floor}), json!("floor"), json!({}), positions.clone(), false),
            ("inline geometry on the node", json!({}), floor.clone(), json!({}), positions.clone(), false),
            ("inline index rows", json!({"floor":floor}), json!("floor"), json!({}), indices.clone(), false),
            ("an inline writer program", json!({"floor":named}), json!("floor"), buffers.clone(), json!("floor_position"), true),
            ("an inline writer over inline rows", json!({"floor":floor}), json!("floor"), json!({}), positions.clone(), true),
            ("named buffers", json!({"floor":named}), json!("floor"), buffers.clone(), json!("floor_position"), false),
        ];
        let options = json!({"body":[{"geometry":"box","shape":{"type":"sphere","radius":0.25}}],
            "collider":[{"node":"floor","shape":{"type":"triangle_mesh"}}]});
        for (spelling, mut geometry, on_node, buffers, bound, inline_program) in spellings {
            geometry["box"] = json!({"std":"box"});
            let (programs, program) = if inline_program { (json!({}), writer.clone()) } else { (json!({"push":writer}), json!("push")) };
            let mut scene = json!({"version":2,"geometry":geometry,"buffers":buffers,"programs":programs,
                "materials":{"push":{"program":program,"inputs":{"points":{"buffer":bound}}}},"nodes":node(&on_node)});
            let error = crate::sim::build("rigid", scene.clone(), &options, "rig").err()
                .unwrap_or_else(|| panic!("{spelling}: the builder admitted a written collider"));
            let message = format!("{error:#}");
            assert!(message.contains("triangle_mesh collider floor must be fixed")
                && message.contains("use constant position and index buffers"), "{spelling}: {message}");
            scene["materials"].as_object_mut().unwrap().remove("push");
            crate::sim::build("rigid", scene, &options, "rig").unwrap_or_else(|error| panic!("{spelling}: {error:#}"));
        }
    }

    /// Audit 240 item 2: during an identified export, a file read for the
    /// first time serves every collider view of it from one stream: a floor's
    /// positions and indices in different byte ranges, and a second collider
    /// packed in the same file.
    #[test]
    fn collider_views_of_a_fresh_export_input_share_one_stream() -> anyhow::Result<()> {
        use std::io::Write;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("packed.bin");
        let mut file = std::fs::File::create(&path)?;
        file.write_all(&[0; 8])?;
        for y in [0f32, -2.] {
            for v in [-1f32, y, -1., -1., y, 1., 1., y, 1., 1., y, -1.] { file.write_all(&v.to_le_bytes())?; }
        }
        file.write_all(&[0; 4])?;
        for i in [0u32, 1, 2, 0, 2, 3] { file.write_all(&i.to_le_bytes())?; }
        drop(file);
        let file = path.to_str().unwrap();
        let scene = json!({"version":2,"buffers":{
                "floor_position":{"type":"vec3","file":file,"offset":8,"count":4},
                "basement_position":{"type":"vec3","file":file,"offset":56,"count":4},
                "index":{"type":"u32","file":file,"offset":108,"count":6}},
            "geometry":{"box":{"std":"box"},
                "floor":{"attributes":{"POSITION":"floor_position"},"indices":"index"},
                "basement":{"attributes":{"POSITION":"basement_position"},"indices":"index"}},
            "nodes":[{"type":"mesh","name":"floor","geometry":"floor"},{"type":"mesh","name":"basement","geometry":"basement"}]});
        let options = json!({"body":[{"geometry":"box","shape":{"type":"sphere","radius":0.25}}],
            "collider":[{"node":"floor","shape":{"type":"triangle_mesh"}},{"node":"basement","shape":{"type":"triangle_mesh"}}]});
        let live = crate::sim::build("rigid", scene.clone(), &options, "rig")?;
        let export = vork_inputs::ExportBytes::default();
        let receipt = vork_inputs::Receipt::for_export(export);
        let _scope = receipt.enter();
        let exported = crate::sim::build("rigid", scene, &options, "rig")?;
        assert_eq!(exported["scene"]["buffers"]["rig_mesh_leaf"]["data"].as_array().unwrap()
            .iter().filter(|leaf| leaf.as_u64() != Some(u32::MAX.into())).count(), 4, "two triangles per collider");
        assert_eq!(exported, live);
        Ok(())
    }

    #[test]
    fn named_terrain_collider_regenerates_from_loaded_triangles() -> anyhow::Result<()> {
        let scene = json!({"version":2, "geometry":{
            "piece":{"std":"box"},
            "terrain":{"geo":"terrain","spacing":1,"height":[[0,0],[0.25,0.5]]}
        }, "nodes":[{"name":"parent","scale":[2,1,3],
            "children":[{"type":"mesh","name":"floor","geometry":"terrain"}]}]});
        let options = json!({"body":[{"geometry":"piece","shape":{"type":"sphere","radius":0.25}}],
            "collider":[{"node":"floor","shape":{"type":"triangle_mesh"}}]});
        let result = crate::sim::build("rigid", scene, &options, "rig")?;
        let mut authored = result["scene"].clone();
        crate::expand_scene(&mut authored, std::path::Path::new("."))?;
        let scene = vork_scene::v2::Scene::parse_value_with_source(authored, b"", None, || {
            anyhow::bail!("test scene")
        })?;
        let record = &scene.simulation.as_ref().unwrap().solvers[0];
        let words = super::ColliderWords::read(&scene, &std::collections::HashSet::from(["floor"]));
        let part = crate::sim::regenerate(record, &scene, &|name| words.get(name), std::path::Path::new("."))?;

        assert_eq!(result["scene"]["programs"]["rig_sample_0"]["dispatch"], 2);
        assert_eq!(part.tables["programs"]["rig_sample_0"]["dispatch"], 2);
        let expected = result["scene"]["buffers"]["rig_mesh_upper"]["data"][0]
            .as_array().unwrap();
        let bounds = part.buffers["rig_mesh_upper"].rows.as_ref().unwrap().row_json(0);
        for (component, expected) in bounds.as_array().unwrap().iter().zip(expected) {
            assert!((component.as_f64().unwrap() - expected.as_f64().unwrap()).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn bodies_publish_their_render_geometry_and_share_one_clock_with_force() {
        let scene = json!({"version":2,"nodes":[],"geometry":{"mesh":{"attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}},
            "programs":{"wind":{"source":"import sim; public struct Inputs {}; public float3 force(Point p, Inputs i){return -p.velocity;}"}}});
        let options = json!({"body":[{"geometry":"mesh","shape":{"type":"box","size":[1,2,3]}},{"geometry":"mesh","shape":{"type":"sphere","radius":0.5}}],
            "force":{"program":"wind"}});
        let result = crate::sim::build("rigid", scene, &options, "load").unwrap();
        let bytes = serde_json::to_vec(&result["scene"]).unwrap();
        vork_scene::v2::Scene::from_json_for_export(&bytes, &bytes, None).unwrap();
        assert_eq!(result["result"]["added"]["pieces"][0]["id"], json!([0, 1]));
        let node = result["result"]["added"]["pieces"][0]["node"].as_str().unwrap();
        let pieces = result["scene"]["nodes"].as_array().unwrap().iter().find(|n| n["name"] == node).unwrap();
        assert_eq!(pieces["instances"]["ids"], "load_group_0_instance_id");
        let scene = &result["scene"];
        assert!(scene["programs"].get("load_convex_axes").is_none());
        assert!(scene["programs"].get("load_sphere_contact").is_some());
        let steps = scene["simulation"]["steps"].as_array().unwrap();
        let repeat = &scene["simulation"]["repeats"][0];
        assert_eq!(repeat["iterations"], 5 * 257);
        assert!(repeat.get("until").is_some(), "a cap past 32 needs the stop word");
        let start = repeat["start"].as_u64().unwrap() as usize;
        let end = repeat["end"].as_u64().unwrap() as usize;
        assert_eq!(steps[start - 1], "load_sort_bounds");
        assert_eq!(steps[start], "load_pose_shape");
        assert!(steps[start..end].iter().all(|step| step != "load_sort_bounds"));
        assert_eq!(steps[end - 1], "load_advance_pose");
        // A tick that spends its sweep budget finishes in the loop's last
        // advance; nothing moves after the loop.
        assert_eq!(steps[end], "load_finish_tick");
        assert!(scene["programs"].get("load_finish_pose").is_none());
        assert_eq!(steps.iter().filter(|op| *op == "load_advance_pose").count(), 1);
        let buffers = &result["scene"]["buffers"];
        assert_eq!(buffers["load_ccd_status"]["dims"][0], vork_scene::libraries::rigid_receipt::STATUS_WORDS);
        use vork_scene::libraries::rigid_receipt as layout;
        assert_eq!(buffers["load_ccd_status"]["data"][layout::EXHAUSTED], u32::MAX);
        assert_eq!(buffers["load_ccd_status"]["data"][layout::EXHAUSTED + 3], 0);
        assert_eq!(buffers["load_ccd_status"]["data"][layout::EXHAUSTED_ROOT], u32::MAX);
        assert_eq!(buffers["load_ccd_status"]["data"][layout::UNCERTIFIED_SECONDS], 0);
        let clock = &scene["materials"]["load_choose_advance"]["inputs"];
        assert_eq!(clock["sweep_cap"], super::build::SWEEP_CAP);
        // The sweep that spends the budget gives every candidate pair a row.
        assert_eq!(scene["materials"]["load_prepare_contacts"]["inputs"]["sweep_cap"], super::build::SWEEP_CAP);
        for name in ["local_left", "local_step", "local_uncertified", "local_sweeps"] {
            assert_eq!(clock[name]["buffer"], format!("load_{name}"));
            assert_eq!(buffers[format!("load_{name}")]["dims"], buffers["load_position"]["dims"]);
        }
        let support = steps.iter().position(|step| step == "load_support_load").unwrap();
        assert_eq!(steps[support - 1], "load_color_pairs");
        assert_eq!(steps[support + 1], "load_solve_contacts");
        assert_eq!(scene["programs"]["load_support_load"]["dispatch"], 2 * 64);
        let angular_bounds = &result["scene"]["buffers"]["load_bound_radius"]["data"];
        assert!(angular_bounds[0].as_f64().unwrap() > 0.);
        assert_eq!(angular_bounds[1], 0.);

    }
}

#[cfg(test)]
mod storage_tests {
    use serde_json::json;

    #[test]
    fn clipping_scratch_is_reused_by_each_dispatch_lane() {
        let scene = json!({"version":2,"nodes":[],"geometry":{"box":{"attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}}});
        let bodies: Vec<_> = (0..64).map(|i| json!({"geometry":"box",
            "shape":{"type":"box","size":[1,1,1]},"translation":[3*i,0,0]})).collect();
        let built = crate::sim::build("rigid", scene, &json!({"body":bodies}), "pile").unwrap();
        let scene = &built["scene"];
        let lanes = scene["programs"]["pile_face_contact"]["dispatch"].as_u64().unwrap();
        for column in ["pile_clip_point", "pile_clip_edge"] {
            assert_eq!(scene["buffers"][column]["dims"][0], 16 * lanes);
        }
        // Convex axes runs whole workgroups of pair slots: several lanes per
        // incoming slot when slots are few, one per outgoing slot.
        // 64 boxes take 128 slots: 256 lanes would fill the GPU, capped at 16.
        for (name, axis_lanes) in [("pile_convex_axes", 16), ("pile_outgoing_convex_axes", 1)] {
            let dispatch = scene["programs"][name]["dispatch"].as_u64().unwrap();
            let inputs = &scene["materials"][name]["inputs"];
            assert_eq!(dispatch % 64, 0, "{name}");
            assert_eq!(inputs["axis_lanes"], axis_lanes, "{name}");
            assert_eq!(inputs["pair_lanes"].as_u64().unwrap() * axis_lanes, dispatch, "{name}");
            assert!(inputs["pair_lanes"].as_u64().unwrap() >= lanes, "{name}");
        }
    }

    /// A heap wider than one sort block takes a pass per wide stride and a
    /// local pass per run; the refit splits into subtrees and a top pass.
    /// The outgoing chain refits the same order and never sorts again.
    #[test]
    fn wide_heaps_sort_and_refit_in_workgroup_passes() {
        let scene = json!({"version":2,"nodes":[],"geometry":{"box":{"attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}}}});
        let bodies: Vec<_> = (0..3000).map(|i| json!({"geometry":"box",
            "shape":{"type":"box","size":[1,1,1]},"translation":[3*(i%50),0,3*(i/50)]})).collect();
        let built = crate::sim::build("rigid", scene, &json!({"body":bodies}), "pile").unwrap();
        let scene = &built["scene"];
        let repeat = &scene["simulation"]["repeats"][0];
        let start = repeat["start"].as_u64().unwrap() as usize;
        let end = repeat["end"].as_u64().unwrap() as usize;
        let sweep: Vec<_> = scene["simulation"]["steps"].as_array().unwrap()[start..end].iter()
            .map(|step| step.as_str().unwrap()).collect();
        let broad: Vec<_> = sweep.iter().copied()
            .filter(|step| step.starts_with("pile_sort_bounds") || step.starts_with("pile_build_bounds")).collect();
        // 3,000 bodies take a 4,096-leaf heap: four blocks, then runs of 2,048 and 4,096.
        let expected = [
            ("pile_sort_bounds", 256, 0, 0),
            ("pile_sort_bounds_2048_1024", 2048, 2048, 1024),
            ("pile_sort_bounds_2048", 256, 2048, 0),
            ("pile_sort_bounds_4096_2048", 2048, 4096, 2048),
            ("pile_sort_bounds_4096_1024", 2048, 4096, 1024),
            ("pile_sort_bounds_4096", 256, 4096, 0),
        ];
        for (name, dispatch, run, stride) in expected {
            assert_eq!(scene["programs"][name]["program"], "sim/rigid_sort_bounds", "{name}");
            assert_eq!(scene["programs"][name]["dispatch"], dispatch, "{name}");
            let inputs = &scene["materials"][name]["inputs"];
            assert_eq!((inputs["run"].as_u64(), inputs["stride"].as_u64()), (Some(run), Some(stride)), "{name}");
        }
        assert_eq!(scene["programs"]["pile_build_bounds"]["dispatch"], 64 * 16);
        assert_eq!(scene["programs"]["pile_build_bounds_top"]["dispatch"], 64);
        let steps = scene["simulation"]["steps"].as_array().unwrap();
        let sorts: Vec<_> = steps[..start].iter().filter_map(|step| step.as_str())
            .filter(|name| name.starts_with("pile_sort_bounds")).collect();
        assert_eq!(sorts, expected.map(|(name, ..)| name));
        assert_eq!(broad, ["pile_build_bounds", "pile_build_bounds_top",
                           "pile_build_bounds", "pile_build_bounds_top"]);
        // 6,000 pair slots nearly fill the GPU: four lanes test each pair's axes.
        assert_eq!(scene["materials"]["pile_convex_axes"]["inputs"]["axis_lanes"], 4);
        assert_eq!(scene["programs"]["pile_convex_axes"]["dispatch"], 4 * 6000);
    }
}
