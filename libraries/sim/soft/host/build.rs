use super::{
    collider,
    rest::{Body, Elements, colours},
    self_bvh, source,
};
use crate::sim::Assembly;
use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

struct Recipe<'a, 'b> {
    assembly: &'a mut Assembly<'b>,
    init: Vec<String>,
    steps: Vec<String>,
    state: Vec<String>,
}
impl Recipe<'_, '_> {
    fn buffer(&mut self, key: &str, kind: &str, rows: Value, state: bool) -> Result<()> {
        self.assembly
            .add_json_buffer(key, &json!({"type":kind,"data":rows}))?;
        if state {
            self.state.push(key.into());
        }
        Ok(())
    }
    fn pass(
        &mut self,
        key: &str,
        source: &str,
        count: usize,
        bindings: &[&str],
        extra: Value,
    ) -> Result<()> {
        let mut inputs = BTreeMap::new();
        for &binding in bindings {
            inputs.insert(
                binding.to_owned(),
                json!({"buffer":self.assembly.resource(binding)}),
            );
        }
        for (key, v) in extra.as_object().context("invalid soft pass inputs")? {
            inputs.insert(key.clone(), v.clone());
        }
        let mut program = json!({"schedule":"simulation","dispatch":count,"program":format!("sim/soft_{source}")});
        if source == "finish_attempt" {
            program["stop_output"] = json!("step_done");
        }
        self.assembly.add("programs", key, program)?;
        self.assembly.add(
            "materials",
            key,
            json!({"program":self.assembly.resource(key),"inputs":inputs}),
        )?;
        Ok(())
    }
    fn add_surface_incidents(&mut self, n: usize, faces: &[[usize; 3]]) -> Result<()> {
        if self
            .assembly
            .part
            .buffers
            .contains_key(&self.assembly.resource("triangles"))
        {
            return Ok(());
        }
        let mut incidents = vec![Vec::new(); n];
        for (f, &ids) in faces.iter().enumerate() {
            for &i in &ids {
                incidents[i].push(f);
            }
        }
        let mut starts = vec![0];
        let mut items = Vec::new();
        for row in incidents {
            items.extend(row);
            starts.push(items.len());
        }
        self.buffer("incident_offsets", "u32", json!(starts), false)?;
        self.buffer("incidents", "u32", json!(items), false)?;
        self.buffer(
            "triangles",
            "u32",
            json!(faces.iter().flatten().collect::<Vec<_>>()),
            false,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn surface_contacts(
        &mut self,
        rest: &[glam::DVec3],
        faces: &[[usize; 3]],
        body_thickness: f64,
        self_contact: [f64; 2],
        self_margin: f64,
        friction: [f64; 2],
        self_collision: bool,
        body_components: Option<u32>,
        sweep: &mut Vec<String>,
    ) -> Result<bool> {
        use std::collections::BTreeSet;
        let has_body = body_components.is_some();
        if !self_collision && !has_body {
            return Ok(false);
        }
        let n = rest.len();
        self.add_surface_incidents(n, faces)?;
        let mut neighbours = vec![BTreeSet::new(); n];
        for &ids in faces {
            for j in 0..3 {
                let i = ids[j];
                neighbours[i].insert(ids[(j + 1) % 3]);
                neighbours[i].insert(ids[(j + 2) % 3]);
            }
        }
        let mut starts = vec![0];
        let mut items = Vec::new();
        for row in neighbours {
            items.extend(row);
            starts.push(items.len());
        }
        self.buffer("neighbour_offsets", "u32", json!(starts), false)?;
        self.buffer("neighbours", "u32", json!(items), false)?;
        self.buffer("snapshot", "vec3", json!(rest), true)?;
        if self_collision {
            let bvh = self_bvh::prepare(rest, faces, self_contact[0]);
            let nodes = 2 * bvh.leaves;
            self.buffer("self_order", "u32", json!(bvh.order), false)?;
            self.buffer("rest_position", "vec3", json!(rest), false)?;
            self.buffer("self_rest_lo", "vec3", json!(bvh.rest_lo), false)?;
            self.buffer("self_rest_hi", "vec3", json!(bvh.rest_hi), false)?;
            self.buffer("self_feature_mask", "u32", json!(bvh.feature_mask), false)?;
            self.buffer("self_rest_detour", "f32", json!(bvh.rest_detour), false)?;
            self.buffer("self_vertex_lca", "u32", json!(bvh.vertex_lca), false)?;
            for name in ["self_lo", "self_hi"] {
                self.buffer(name, "vec3", json!(vec![[0.0_f32; 3]; nodes]), true)?;
            }
            for name in ["self_cone", "self_bounds"] {
                self.buffer(name, "vec4", json!(vec![[0.0_f32; 4]; nodes]), true)?;
            }
        }
        self.buffer("contact_count", "u32", json!(vec![0; n]), true)?;
        if has_body {
            self.buffer("contact_coupled", "u32", json!(vec![0; n]), true)?;
        }
        self.buffer("contact_start", "u32", json!(vec![0; n]), true)?;
        self.buffer("contact_status", "u32", json!([0]), true)?;
        let mut columns = Vec::new();
        let mut grow_defs = vec![
            ("contact_key", "uvec4"),
            ("contact_ids", "uvec4"),
            ("contact_weights", "vec4"),
            ("contact_plane", "vec4"),
            ("contact_kind", "u32"),
            ("contact_lambda", "f32"),
            ("contact_tangent_lambda", "vec3"),
        ];
        if has_body {
            grow_defs.push(("contact_motion", "vec3"));
        }
        for (name, kind) in grow_defs {
            self.assembly
                .add_json_buffer(name, &json!({"type":kind,"dims":[1,1,1]}))?;
            self.state.push(name.into());
            columns.push(self.assembly.resource(name));
        }
        self.pass("snapshot", "snapshot", n, &["p", "snapshot"], json!({}))?;
        self.assembly.add(
            "programs",
            "reserve_contacts",
            json!({"schedule":"simulation","dispatch":64,"program":"sim/sparse_reserve_rows"}),
        )?;
        self.assembly.add(
            "materials",
            "reserve_contacts",
            json!({
                "program":self.assembly.resource("reserve_contacts"),"inputs":{
                    "counts":{"buffer":self.assembly.resource("contact_count")},
                    "offsets":{"buffer":self.assembly.resource("contact_start")},
                    "required":{"buffer":self.assembly.resource("contact_status")}
                }
            }),
        )?;
        let thickness = body_thickness;
        if self_collision {
            self.pass(
                "self_refit",
                "self_refit",
                64,
                &[
                    "triangles",
                    "self_lo",
                    "self_hi",
                    "self_cone",
                    "self_bounds",
                    "self_order",
                    "rest_position",
                    "snapshot",
                    "old",
                ],
                json!({}),
            )?;
        }
        let body_bufs = [
            "collider_triangles",
            "collider_current",
            "collider_previous",
            "body_a",
            "body_b",
            "body_c",
            "body_old_a",
            "body_old_b",
            "body_old_c",
            "body_lo",
            "body_hi",
        ];
        let contact_fill_bufs = [
            "contact_start",
            "contact_key",
            "contact_ids",
            "contact_weights",
            "contact_plane",
            "contact_kind",
            "contact_lambda",
            "contact_tangent_lambda",
        ];
        if let Some(component_count) = body_components {
            let mut body_bindings = vec![
                "snapshot", "old", "p", "mass", "triangles", "incident_offsets", "incidents",
                "neighbour_offsets", "neighbours", "contact_count",
            ];
            body_bindings.extend(body_bufs);
            if self_collision {
                // Reuse the surface_count and surface_generate programs for the
                // post-sweep body-only pass (`bodyOnly: 1`) so cloth with both a
                // collider and self-collision compiles one pair of contact
                // generation pipelines instead of two.
                let surface_params = json!({
                    "detection": self_contact[0],
                    "separation": self_contact[1],
                    "thickness": thickness,
                    "selfMargin": self_margin,
                    "staticFriction": friction[0],
                    "dynamicFriction": friction[1],
                    "componentCount": component_count,
                    "bodyOnly": 0u32,
                });
                let body_only_params = json!({
                    "detection": self_contact[0],
                    "separation": self_contact[1],
                    "thickness": thickness,
                    "selfMargin": self_margin,
                    "staticFriction": friction[0],
                    "dynamicFriction": friction[1],
                    "componentCount": component_count,
                    "bodyOnly": 1u32,
                });
                let mut surf_bindings = body_bindings;
                surf_bindings.extend([
                    "rest_position",
                    "self_lo",
                    "self_hi",
                    "self_bounds",
                    "self_rest_lo",
                    "self_rest_hi",
                    "self_feature_mask",
                    "self_rest_detour",
                    "self_vertex_lca",
                    "self_order",
                ]);
                self.pass("surface_count", "surface_count", n, &surf_bindings, surface_params.clone())?;
                self.pass("body_count", "surface_count", n, &surf_bindings, body_only_params.clone())?;
                surf_bindings.push("contact_coupled");
                surf_bindings.extend(contact_fill_bufs);
                surf_bindings.push("contact_motion");
                self.pass("surface_generate", "surface_generate", n, &surf_bindings, surface_params)?;
                self.pass("body_generate", "surface_generate", n, &surf_bindings, body_only_params)?;
                self.steps.extend([
                    "snapshot".into(),
                    "self_refit".into(),
                    "surface_count".into(),
                    "reserve_contacts".into(),
                    "surface_generate".into(),
                ]);
            } else {
                let body_params = json!({
                    "thickness": thickness,
                    "selfMargin": self_margin,
                    "staticFriction": friction[0],
                    "dynamicFriction": friction[1],
                    "componentCount": component_count,
                });
                self.pass("body_count", "body_count", n, &body_bindings, body_params.clone())?;
                let mut body_fill_bindings = body_bindings;
                body_fill_bindings.push("contact_coupled");
                body_fill_bindings.extend(contact_fill_bufs);
                body_fill_bindings.push("contact_motion");
                self.pass("body_generate", "body_generate", n, &body_fill_bindings, body_params)?;
                self.steps.extend([
                    "snapshot".into(),
                    "body_count".into(),
                    "reserve_contacts".into(),
                    "body_generate".into(),
                ]);
            }
            let end = self.steps.len();
            self.assembly.part.repeats.push(json!({
                "start": end - 1,
                "end": end,
                "iterations": 1,
                "grow": {"count": self.assembly.resource("contact_status"), "buffers": columns}
            }));
            self.pass(
                "surface_solve",
                "surface_solve",
                n,
                &[
                    "p",
                    "old",
                    "mass",
                    "snapshot",
                    "collider_triangles",
                    "body_a",
                    "body_b",
                    "body_c",
                    "body_old_a",
                    "body_old_b",
                    "body_old_c",
                    "body_lo",
                    "body_hi",
                    "contact_count",
                    "contact_coupled",
                    "contact_start",
                    "contact_key",
                    "contact_ids",
                    "contact_weights",
                    "contact_plane",
                    "contact_kind",
                    "contact_lambda",
                    "contact_tangent_lambda",
                    "contact_motion",
                ],
                json!({
                    "thickness": thickness,
                    "staticFriction": friction[0],
                    "dynamicFriction": friction[1],
                }),
            )?;
            self.pass(
                "apply_contacts",
                "apply_contacts",
                n,
                &["p", "snapshot", "contact_count"],
                json!({}),
            )?;
            sweep.extend(["surface_solve".into(), "apply_contacts".into()]);
        } else {
            let mut bindings = vec![
                "snapshot", "old", "p", "mass", "rest_position", "triangles",
                "incident_offsets", "incidents", "neighbour_offsets", "neighbours",
                "self_lo", "self_hi", "self_bounds", "self_rest_lo", "self_rest_hi",
                "self_feature_mask", "self_rest_detour", "self_vertex_lca", "self_order",
                "contact_count",
            ];
            let distances = json!({"detection": self_contact[0], "separation": self_contact[1]});
            self.pass("self_count", "self_count", n, &bindings, distances.clone())?;
            bindings.extend(contact_fill_bufs);
            self.pass("self_generate", "self_generate", n, &bindings, distances)?;
            self.pass(
                "self_solve",
                "self_solve",
                n,
                &[
                    "mass",
                    "p",
                    "old",
                    "snapshot",
                    "contact_ids",
                    "contact_weights",
                    "contact_plane",
                    "contact_count",
                    "contact_start",
                    "contact_lambda",
                    "contact_tangent_lambda",
                ],
                json!({"staticFriction": friction[0], "dynamicFriction": friction[1]}),
            )?;
            self.steps.extend([
                "snapshot".into(),
                "self_refit".into(),
                "self_count".into(),
                "reserve_contacts".into(),
                "self_generate".into(),
            ]);
            let end = self.steps.len();
            self.assembly.part.repeats.push(json!({
                "start": end - 1,
                "end": end,
                "iterations": 1,
                "grow": {"count": self.assembly.resource("contact_status"), "buffers": columns}
            }));
            sweep.extend(["snapshot".into(), "self_solve".into()]);
        }
        Ok(has_body)
    }

    fn project<const N: usize>(
        &mut self,
        kind: &str,
        parameters: Value,
        ids: &[[usize; N]],
        n: usize,
        bindings: &[&str],
    ) -> Result<Vec<String>> {
        let groups = colours(ids, n);
        let order = groups.iter().flatten().copied().collect::<Vec<_>>();
        let column = format!("{kind}_order");
        self.buffer(&column, "u32", json!(order), false)?;
        let mut bindings = bindings.to_vec();
        bindings.push(&column);
        bindings.push("old");
        let mut first = 0;
        let mut names = Vec::new();
        let mut reverse_end = order.len();
        for (c, (group, reverse)) in groups.iter().zip(groups.iter().rev()).enumerate() {
            let key = format!("{kind}_{c}");
            let mut values = parameters.clone();
            values["first"] = json!(first);
            // One dispatch slot serves either colour as the sweep order alternates.
            let count = if kind == "elastic" {
                reverse_end -= reverse.len();
                values["count"] = json!(group.len());
                values["reverseFirst"] = json!(reverse_end);
                values["reverseCount"] = json!(reverse.len());
                group.len().max(reverse.len())
            } else {
                group.len()
            };
            self.pass(&key, kind, count, &bindings, values)?;
            names.push(key);
            first += group.len();
        }
        Ok(names)
    }
}

pub(in crate::sim) fn expand(assembly: &mut Assembly, options: &Map<String, Value>) -> Result<()> {
    let body_name = options
        .get("body")
        .and_then(Value::as_str)
        .context("supply a USD deformable body or native triangle mesh node")?;
    let resolved = source::resolve(&assembly.source, body_name, options)?;
    let (body, gravity, usd_meta, native_meta) = match resolved {
        source::ResolvedBody::Usd {
            asset,
            path,
            body,
            visuals,
            gravity,
        } => {
            assembly.part.simulated_asset = Some((asset, path.clone()));
            (body, gravity, Some((path, visuals)), None)
        }
        source::ResolvedBody::Native {
            node,
            body,
            world_to_mesh,
            has_animated_pins,
            uvs,
            normals,
            gravity,
        } => {
            assembly.part.simulated_asset = Some((node.clone(), String::new()));
            (
                body,
                gravity,
                None,
                Some((node, world_to_mesh, has_animated_pins, uvs, normals)),
            )
        }
    };
    let mut r = Recipe {
        assembly,
        init: vec![],
        steps: vec![],
        state: vec![],
    };
    let n = body.rest.len();
    let Body {
        mut rest,
        mut initial,
        mass,
        pins,
        faces,
        sample_edges: _,
        embedding,
        elements,
        contact,
        body_thickness,
        self_contact,
        self_margin,
        self_collision,
        damping,
        elasticity_damping,
        bend_damping,
        iterations,
    } = body;
    // Subtract the origin before uploading to float particle storage.
    let origin = initial[0];
    for point in rest.iter_mut().chain(&mut initial) {
        *point -= origin;
    }
    let pin_set: std::collections::BTreeSet<usize> = pins.into_iter().collect();
    r.buffer("p", "vec3", json!(initial), true)?;
    r.buffer("split_shift", "vec3", json!(vec![[0.; 3]; n]), true)?;
    r.buffer("old", "vec3", json!(initial), true)?;
    r.buffer("velocity", "vec3", json!(vec![[0.; 3]; n]), true)?;
    r.buffer(
        "mass",
        "f32",
        json!(
            mass.iter()
                .enumerate()
                .map(|(i, m)| if pin_set.contains(&i) { 0.0 } else { 1.0 / m })
                .collect::<Vec<_>>()
        ),
        false,
    )?;
    r.buffer("inversion", "u32", json!([0]), true)?;

    // One equals the nominal tick on cloth. Volumes may split the interval
    // after an inversion, without changing the scene clock or other bodies.
    r.assembly.add_json_buffer(
        "step_fraction",
        &json!({"type":"f32","dims":[1,1,1],"data":[1.0]}),
    )?;
    r.state.push("step_fraction".into());
    r.buffer("iteration", "u32", json!([0]), true)?;
    let tet_count=match &elements { Elements::Volume { ids,.. }=>ids.len(), _=>0 };
    let volume=tet_count>0;
    if volume {
        r.buffer("moving", "u32", json!([0]), true)?;
        r.buffer("last_iteration", "u32", json!([iterations - 1]), false)?;
        r.buffer("attempts", "u32", json!([0]), true)?;
        r.buffer("tick_p", "vec3", json!(initial), true)?;
        r.buffer("tick_v", "vec3", json!(vec![[0.; 3]; n]), true)?;
        r.buffer("attempt_error", "u32", json!([0]), true)?;
        r.buffer("step_clock", "uvec4", json!([[0, 0, 0, 0]]), true)?;
        // A dense decision word places this solver in the global namespace
        // read by the repeat executor. All particle accesses are named.
        r.assembly.add_json_buffer(
            "step_done",
            &json!({"type":"u32","dims":[1,1,1],"data":[0]}),
        )?;
        r.state.push("step_done".into());
        r.pass(
            "save_tick",
            "save_tick",
            n,
            &["p", "velocity", "tick_p", "tick_v"],
            json!({}),
        )?;
        r.pass(
            "start_tick",
            "start_tick",
            1,
            &[
                "step_clock",
                "step_done",
                "step_fraction",
                "attempt_error",
                "iteration", "moving", "attempts",
            ],
            json!({}),
        )?;
        r.steps.extend(["save_tick".into(), "start_tick".into()]);
    }
    let collider = options
        .get("collider")
        .map(|v| v.as_str().context("collider must name a mesh"))
        .transpose()?;
    if let (Some(name), Some((native_node, ..))) = (collider, &native_meta) {
        anyhow::ensure!(
            name != native_node,
            "choose an independent collider; a cloth cannot reference itself"
        );
    }
    let mut body_components = None;
    if let Some(name) = collider {
        if volume {
            // The collider may be animated. Refit once per tick before elastic
            // iteration or inversion retries. Bounds and triangles share body-local vertices.
            let vertices = r.assembly.source.collider_scene(std::iter::once(Ok(name)), |scene, words| {
                let mut found = None;
                scene.visit_space_nodes(|node, _| {
                    if node.name == name && found.is_none() {
                        found = Some(node);
                    }
                });
                let node = found.with_context(|| format!("collider {name}: expected native mesh with POSITION"))?;
                // Refuse here what installation would refuse at publication.
                scene.admit_geometry_reference(node)?;
                let vork_scene::v2::NodeKind::Mesh { geometry, .. } = &node.kind else {
                    unreachable!("admitted geometry references are meshes");
                };
                let positions = scene.geometry.get(geometry).and_then(|g| g.attributes.get("POSITION"))
                    .with_context(|| format!("collider {name}: expected native mesh with POSITION"))?;
                Ok(words(positions)?.len() / 3)
            })?.context("collider lookup requires a scene")?;
            r.buffer("collider_position", "vec3", json!(vec![[0.; 3]; vertices]), true)?;
            for key in ["collider_lo", "collider_hi"] {
                r.buffer(key, "vec3", json!(vec![[0.; 3]; 128]), true)?;
            }
            r.pass(
                "refit_collider",
                "refit_collider",
                64,
                &["collider_position", "collider_lo", "collider_hi"],
                json!({"origin":origin.as_vec3(),"originResidual":(origin-origin.as_vec3().as_dvec3()).as_vec3(),"collider":{"geometry":name}}),
            )?;
            r.init.push("refit_collider".into());
            r.steps.push("refit_collider".into());
        } else {
            let prepared = r.assembly.source.collider_scene(std::iter::once(Ok(name)), |scene, words| {
                let mut found = None;
                scene.visit_space_nodes(|node, _| {
                    if node.name == name && found.is_none() {
                        found = Some(node);
                    }
                });
                let node = found.with_context(|| format!("collider {name}: expected native mesh with POSITION"))?;
                scene.admit_geometry_reference(node)?;
                let (pos_words, idx_words) = crate::sim::collider_mesh::mesh_words(scene, words, name)?;
                let points: Vec<glam::DVec3> = pos_words
                    .chunks_exact(3)
                    .map(|c| {
                        glam::DVec3::new(
                            f64::from(f32::from_bits(c[0])),
                            f64::from(f32::from_bits(c[1])),
                            f64::from(f32::from_bits(c[2])),
                        )
                    })
                    .collect();
                let faces: Vec<[u32; 3]> = idx_words
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                collider::prepare(&points, &faces)
            })?.context("collider lookup requires a scene")?;
            r.buffer("collider_triangles", "uvec4", json!(prepared.triangles), false)?;
            for key in ["collider_current", "collider_previous"] {
                r.buffer(key, "vec3", json!(vec![[0.; 3]; prepared.vertex_count]), true)?;
            }
            for key in ["body_a", "body_b", "body_c", "body_old_a", "body_old_b", "body_old_c"] {
                r.buffer(key, "vec3", json!(vec![[0.; 3]; prepared.leaves]), true)?;
            }
            for key in ["body_lo", "body_hi"] {
                r.buffer(key, "vec3", json!(vec![[0.; 3]; 2 * prepared.leaves]), true)?;
            }
            r.pass(
                "body_refit",
                "body_refit",
                64,
                &[
                    "collider_triangles",
                    "collider_current",
                    "collider_previous",
                    "body_a",
                    "body_b",
                    "body_c",
                    "body_old_a",
                    "body_old_b",
                    "body_old_c",
                    "body_lo",
                    "body_hi",
                ],
                json!({
                    "origin": origin.as_vec3(),
                    "originResidual": (origin - origin.as_vec3().as_dvec3()).as_vec3(),
                    "collider": {"geometry": name}
                }),
            )?;
            r.init.push("body_refit".into());
            r.steps.push("body_refit".into());
            body_components = Some(prepared.component_count);
        }
    }
    let attempt_start = r.steps.len();
    if let Some((ref native_node, _, true, _, _)) = native_meta {
        r.pass(
            "predict_pinned",
            "predict_pinned",
            n,
            &["p", "old", "split_shift", "velocity", "mass", "step_fraction", "iteration"],
            json!({
                "source": {"geometry": native_node},
                "origin": origin.as_vec3(),
                "originResidual": (origin - origin.as_vec3().as_dvec3()).as_vec3(),
                "damping": damping,
                "gravity": gravity,
            }),
        )?;
        r.init.push("predict_pinned".into());
        r.steps.push("predict_pinned".into());
    } else {
        r.pass(
            "predict",
            "predict",
            n,
            &["p", "old", "split_shift", "velocity", "mass", "step_fraction", "iteration"],
            json!({"damping": damping, "gravity": gravity}),
        )?;
        r.steps.push("predict".into());
    }
    if let Some(name) = collider && volume {
        for key in ["collider_plane","collider_end_plane"] {
            r.buffer(key, "vec4", json!(vec![[0.;4];embedding.len()]), true)?;
        }
        r.buffer("collider_motion", "vec3", json!(vec![[0.;3];embedding.len()]), true)?;
        r.pass("contact","contact",embedding.len(),
            &["p","old","boundary_ids","boundary_weights","collider_plane","collider_end_plane",
              "collider_motion","step_fraction","step_clock","collider_position","collider_lo","collider_hi"],
            json!({"collider":{"geometry":name},"contactOffset":contact[0],"restOffset":contact[1]}))?;
    }
    let mut sweep = Vec::new();
    match elements {
        Elements::Surface {
            ids,
            gradients,
            compliance,
            hinges,
        } => {
            let len = ids.len();
            r.buffer("membrane", "uvec3", json!(ids), false)?;
            r.buffer("membrane_gradient", "vec4", json!(gradients), false)?;
            r.buffer("membrane_compliance", "vec3", json!(compliance), false)?;
            r.buffer("membrane_lambda", "vec3", json!(vec![[0.; 3]; len]), true)?;
            r.pass(
                "reset_membrane",
                "reset_membrane",
                len,
                &["membrane_lambda"],
                json!({}),
            )?;
            r.steps.push("reset_membrane".into());
            sweep.extend(r.project(
                "strain",
                json!({"rate":elasticity_damping}),
                &ids,
                n,
                &[
                    "p",
                    "mass",
                    "membrane",
                    "membrane_gradient",
                    "membrane_compliance",
                    "membrane_lambda",
                ],
            )?);
            if !hinges.is_empty() {
                let ids: Vec<_> = hinges.iter().map(|h| h.0).collect();
                r.buffer(
                    "hinges",
                    "u32",
                    json!(ids.iter().flatten().collect::<Vec<_>>()),
                    false,
                )?;
                r.buffer(
                    "bend_rest",
                    "f32",
                    json!(hinges.iter().map(|h| h.1).collect::<Vec<_>>()),
                    false,
                )?;
                r.buffer(
                    "bend_compliance",
                    "f32",
                    json!(hinges.iter().map(|h| h.2).collect::<Vec<_>>()),
                    false,
                )?;
                r.buffer("bend_lambda", "f32", json!(vec![0.; ids.len()]), true)?;
                r.pass(
                    "reset_bend",
                    "reset_bend",
                    ids.len(),
                    &["bend_lambda"],
                    json!({}),
                )?;
                r.steps.push("reset_bend".into());
                sweep.extend(r.project(
                    "bend",
                    json!({"rate":bend_damping}),
                    &ids,
                    n,
                    &[
                        "p",
                        "mass",
                        "hinges",
                        "bend_rest",
                        "bend_compliance",
                        "bend_lambda",
                    ],
                )?);
            }
        }
        Elements::Volume {
            ids,
            gradients,
            compliance,
        } => {
            r.buffer("tet", "uvec4", json!(ids), false)?;
            for (i, key) in ["tet_grad1", "tet_grad2", "tet_grad3"].iter().enumerate() {
                r.buffer(
                    key,
                    "vec3",
                    json!(
                        gradients
                            .iter()
                            .map(|g| g.col(i).to_array())
                            .collect::<Vec<_>>()
                    ),
                    false,
                )?;
            }
            r.buffer("tet_compliance", "vec2", json!(compliance), false)?;
            r.buffer("tet_lambda", "vec2", json!(vec![[0.; 2]; ids.len()]), true)?;
            r.pass(
                "reset_tet",
                "reset_tet",
                ids.len(),
                &["tet_lambda", "step_fraction", "iteration"],
                json!({}),
            )?;
            r.steps.push("reset_tet".into());
            r.pass(
                "check_tets",
                "check_tets",
                ids.len(),
                &["p", "tet", "attempt_error", "step_fraction"],
                json!({}),
            )?;
            sweep.extend(r.project("elastic", json!({"dampingTime":elasticity_damping}), &ids, n,
                &["p","mass","tet","tet_grad1","tet_grad2","tet_grad3","split_shift",
                  "tet_compliance","tet_lambda","attempt_error","step_fraction","iteration","moving"])?);
            if collider.is_some() {
                let mut samples = BTreeMap::<_, Vec<usize>>::new();
                for (row, (id, _)) in embedding.iter().enumerate() {
                    samples.entry(*id).or_default().push(row);
                }
                let mut patches = Vec::new();
                let mut offsets = vec![0];
                let mut rows = Vec::with_capacity(embedding.len());
                let mut incident = BTreeMap::<usize, Vec<usize>>::new();
                for id in &ids {
                    let Some(element_rows) = samples.get(id) else { continue };
                    for (k, &node) in id.iter().enumerate() {
                        incident.entry(node).or_default().push(4 * patches.len() + k);
                    }
                    patches.push(id);
                    rows.extend_from_slice(element_rows);
                    offsets.push(rows.len());
                }
                let mut nodes = Vec::new();
                let mut corner_offsets = vec![0];
                let mut corners = Vec::new();
                for (node, entries) in incident {
                    nodes.push(node);
                    corners.extend(entries);
                    corner_offsets.push(corners.len());
                }
                r.buffer("contact_tet","uvec4",json!(patches),false)?;
                r.buffer("contact_rows","u32",json!(rows),false)?;
                r.buffer("contact_offsets","u32",json!(offsets),false)?;
                r.buffer("contact_node","u32",json!(nodes),false)?;
                r.buffer("contact_corners","u32",json!(corners),false)?;
                r.buffer("corner_offsets","u32",json!(corner_offsets),false)?;
                r.buffer("active_contact_rows","u32",json!(vec![0;rows.len()]),true)?;
                r.buffer("active_contact_count","u32",json!(vec![0;patches.len()]),true)?;
                r.buffer("patch_shift","vec4",json!(vec![[0.;4];corners.len()]),true)?;
                r.buffer("patch_split","vec3",json!(vec![[0.;3];corners.len()]),true)?;
                r.pass("active_contacts","active_contacts",patches.len(),
                    &["step_fraction","contact_offsets","contact_rows","collider_plane",
                      "active_contact_rows","active_contact_count"],json!({}))?;
                r.pass("contact_patch","contact_patch",patches.len(),
                    &["step_fraction","active_contact_rows","active_contact_count","contact_offsets",
                      "contact_tet","boundary_weights","collider_plane","collider_end_plane",
                      "collider_motion","mass","p","old","split_shift","patch_shift","patch_split"],
                    json!({"staticFriction":contact[2],"dynamicFriction":contact[3]}))?;
                r.pass("assemble_contact","assemble_contact",nodes.len(),
                    &["step_fraction","contact_node","corner_offsets","contact_corners","active_contact_count",
                      "patch_shift","patch_split","p","split_shift","moving"],json!({}))?;
            }
        }
    }
    let has_surface_body_contacts = if !volume {
        r.surface_contacts(
            &rest,
            &faces,
            body_thickness,
            self_contact,
            self_margin,
            [contact[2], contact[3]],
            self_collision,
            body_components,
            &mut sweep,
        )?
    } else {
        false
    };
    if volume {
        r.steps.extend(sweep);
        if collider.is_some() {
            r.steps.extend(["contact", "active_contacts", "contact_patch", "assemble_contact"].map(String::from));
        }
        r.steps.push("check_tets".into());
        r.pass(
            "finish_particles",
            "finish_particles",
            n,
            &[
                "p",
                "old",
                "split_shift",
                "velocity",
                "attempt_error",
                "step_fraction",
                "iteration", "moving", "last_iteration",
            ],
            json!({}),
        )?;
        r.pass(
            "finish_attempt",
            "finish_attempt",
            1,
            &[
                "step_clock",
                "step_done",
                "step_fraction",
                "attempt_error",
                "iteration", "moving", "attempts", "last_iteration",
            ],
            json!({}),
        )?;
        r.steps
            .extend(["finish_particles".into(), "finish_attempt".into()]);
        // One executor pass is one projection sweep. Only finish_attempt spends
        // an adaptive trial, on acceptance or rejection of the whole substep.
        r.assembly.part.repeats.push(json!({
            "start":attempt_start, "end":r.steps.len(), "iterations":255 * iterations as u64,
            "until":{"buffer":r.assembly.resource("step_done"),"equals":1}
        }));
        r.pass(
            "finish_tick",
            "finish_tick",
            n,
            &[
                "p",
                "velocity",
                "tick_p",
                "tick_v",
                "step_clock",
                "inversion",
            ],
            json!({}),
        )?;
        r.steps.push("finish_tick".into());
    } else {
        let mut remaining = iterations;
        while remaining > 0 {
            let count = remaining.min(32);
            let start = r.steps.len();
            r.steps.extend_from_slice(&sweep);
            if count > 1 {
                r.assembly
                    .part
                    .repeats
                    .push(json!({"start":start,"end":r.steps.len(),"iterations":count}));
            }
            remaining -= count;
        }
        if has_surface_body_contacts {
            // Structural sweeps can carry vertices into the collider after the
            // initial refresh. Refresh and project collider rows once more
            // before velocity update and publication.
            r.steps.extend([
                "snapshot".into(),
                "body_count".into(),
                "reserve_contacts".into(),
                "body_generate".into(),
            ]);
            let start = r.steps.len();
            r.steps.extend(["surface_solve".into(), "apply_contacts".into()]);
            let post_iters = iterations.min(32);
            if post_iters > 1 {
                r.assembly.part.repeats.push(json!({
                    "start": start,
                    "end": r.steps.len(),
                    "iterations": post_iters
                }));
            }
        }
        r.pass(
            "update_velocity",
            "update_velocity",
            n,
            &["velocity", "p", "old", "split_shift"],
            json!({}),
        )?;
        r.steps.push("update_velocity".into());
    }
    if let Some((path, visuals)) = usd_meta {
        r.buffer(
            "boundary_ids",
            "uvec4",
            json!(embedding.iter().map(|e| e.0).collect::<Vec<_>>()),
            false,
        )?;
        r.buffer(
            "boundary_weights",
            "vec4",
            json!(embedding.iter().map(|e| e.1).collect::<Vec<_>>()),
            false,
        )?;
        let boundary = embedding
            .iter()
            .map(|(ids, w)| {
                ids.iter()
                    .zip(w)
                    .map(|(&i, &w)| rest[i] * w)
                    .sum::<glam::DVec3>()
            })
            .collect::<Vec<_>>();
        r.buffer("boundary", "vec3", json!(boundary), true)?;
        r.buffer(
            "indices",
            "u32",
            json!(faces.iter().flatten().collect::<Vec<_>>()),
            false,
        )?;

        r.pass(
            "publish",
            "publish",
            embedding.len(),
            &["p", "boundary_ids", "boundary_weights", "boundary"],
            json!({}),
        )?;
        r.init.push("publish".into());
        r.steps.push("publish".into());
        let failure = format!("{path}: the soft-volume solver could not complete the tick and restored its previous state; check the body's motion and collider contact just before the failed tick; see vork help sim soft");
        r.assembly.add("geometry","boundary_mesh",json!({"attributes":{"POSITION":r.assembly.resource("boundary")},"indices":r.assembly.resource("indices"),"status":{"buffer":r.assembly.resource("inversion"),"message":&failure}}))?;
        r.assembly.add(
            "nodes",
            "surface",
            json!({"type":"mesh","geometry":r.assembly.resource("boundary_mesh"),"translation":origin,"visible":visuals.is_empty()}),
        )?;
        for (i, visual) in visuals.into_iter().enumerate() {
            let ids = format!("visual_{i}_ids");
            let weights = format!("visual_{i}_weights");
            let offset = format!("visual_{i}_offset");
            let position = format!("visual_{i}_position");
            let index = format!("visual_{i}_indices");
            let geometry = format!("visual_{i}_mesh");
            r.buffer(&ids, "uvec3", json!(visual.boundary_rows), false)?;
            r.buffer(&weights, "vec3", json!(visual.weights), false)?;
            r.buffer(&offset, "vec3", json!(visual.offsets), false)?;
            r.buffer(&position, "vec3", json!(visual.points), true)?;
            r.buffer(
                &index,
                "u32",
                json!(visual.faces.iter().flatten().collect::<Vec<_>>()),
                false,
            )?;
            let key = format!("visual_{i}");
            let x = (visual.world_to_mesh * glam::DMat4::from_translation(origin)).transpose();
            r.pass(&key,"visual",visual.points.len(),&["boundary"],json!({
                "ids":{"buffer":r.assembly.resource(&ids)},"weights":{"buffer":r.assembly.resource(&weights)},
                "offset":{"buffer":r.assembly.resource(&offset)},"position":{"buffer":r.assembly.resource(&position)},
                "row0":x.x_axis,"row1":x.y_axis,"row2":x.z_axis
            }))?;
            r.init.push(key.clone());
            r.steps.push(key);
            r.assembly.add("geometry",&geometry,json!({"attributes":{"POSITION":r.assembly.resource(&position)},"indices":r.assembly.resource(&index),"status":{"buffer":r.assembly.resource("inversion"),"message":&failure}}))?;
            r.assembly
                .part
                .simulated_visuals
                .insert(visual.path, super::super::SimulatedVisual { geometry: r.assembly.resource(&geometry), edges: visual.edges });
        }
    } else if let Some((_, world_to_mesh, _, uvs, authored_normals)) = native_meta {
        r.add_surface_incidents(n, &faces)?;
        let local_points: Vec<[f64; 3]> = rest
            .iter()
            .map(|&p| world_to_mesh.transform_point3(p + origin).to_array())
            .collect();
        let initial_normals: Vec<[f32; 3]> = if let Some(normals) = authored_normals {
            normals
        } else {
            let mut acc = vec![glam::DVec3::ZERO; n];
            for &[a, b, c] in &faces {
                let pa = glam::DVec3::from_array(local_points[a]);
                let pb = glam::DVec3::from_array(local_points[b]);
                let pc = glam::DVec3::from_array(local_points[c]);
                let fn_vec = (pb - pa).cross(pc - pa);
                acc[a] += fn_vec;
                acc[b] += fn_vec;
                acc[c] += fn_vec;
            }
            acc.into_iter()
                .map(|v| {
                    let len = v.length();
                    if len > 1e-12 {
                        (v / len).as_vec3().to_array()
                    } else {
                        [0.0, 1.0, 0.0]
                    }
                })
                .collect()
        };
        let has_uv = uvs.is_some();
        let uv_rows = uvs.unwrap_or_else(|| vec![[0.0, 0.0]]);
        r.buffer("visual_position", "vec3", json!(local_points), true)?;
        r.buffer("visual_normal", "vec3", json!(initial_normals), true)?;
        r.buffer("visual_tangent", "vec4", json!(vec![[1.0_f32, 0.0, 0.0, 1.0]; n]), true)?;
        r.buffer("uv", "vec2", json!(uv_rows), false)?;
        r.buffer(
            "indices",
            "u32",
            json!(faces.iter().flatten().collect::<Vec<_>>()),
            false,
        )?;
        let x = (world_to_mesh * glam::DMat4::from_translation(origin)).transpose();
        r.pass(
            "publish_surface",
            "publish_surface",
            n,
            &[
                "p",
                "triangles",
                "incident_offsets",
                "incidents",
                "uv",
                "visual_position",
                "visual_normal",
                "visual_tangent",
            ],
            json!({
                "row0": x.x_axis,
                "row1": x.y_axis,
                "row2": x.z_axis,
                "hasUv": u32::from(has_uv),
            }),
        )?;
        r.init.push("publish_surface".into());
        r.steps.push("publish_surface".into());
        r.assembly.add(
            "geometry",
            "mesh",
            json!({
                "attributes": {
                    "POSITION": r.assembly.resource("visual_position"),
                    "NORMAL": r.assembly.resource("visual_normal"),
                    "TANGENT": r.assembly.resource("visual_tangent"),
                },
                "indices": r.assembly.resource("indices"),
            }),
        )?;
        r.assembly.part.simulated_visuals.insert(
            String::new(),
            super::super::SimulatedVisual {
                geometry: r.assembly.resource("mesh"),
                edges: Default::default(),
            },
        );
    }
    r.assembly.append_schedule(
        options,
        &json!({"init":r.init,"steps":r.steps,"state":r.state}),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{Part, Source};
    use std::collections::BTreeMap;

    #[test]
    fn surface_contacts_wire_coulomb_friction_buffers_and_inputs() -> Result<()> {
        let doc = json!({"version": 2, "nodes": []});
        let mut assembly = Assembly {
            source: Source::Document(&doc, None, std::path::Path::new(".")),
            part: Part {
                simulated_asset: None,
                collider_column_budget: None,
                simulated_visuals: BTreeMap::new(),
                name: "cloth".into(),
                buffers: BTreeMap::new(),
                tables: BTreeMap::new(),
                nodes: Vec::new(),
                state: Vec::new(),
                init: Vec::new(),
                steps: Vec::new(),
                repeats: Vec::new(),
                dt: Value::Null,
                seed: Value::Null,
                added: json!({}),
            },
        };
        let mut recipe = Recipe {
            assembly: &mut assembly,
            init: Vec::new(),
            steps: Vec::new(),
            state: Vec::new(),
        };
        let rest = [
            glam::DVec3::new(0.0, 0.0, 0.0),
            glam::DVec3::new(1.0, 0.0, 0.0),
            glam::DVec3::new(0.0, 0.0, 1.0),
        ];
        let mut sweep = Vec::new();
        assert!(!recipe.surface_contacts(&rest, &[[0, 1, 2]], 0.002, [0.008, 0.004], 0.012, [0.55, 0.35], true, None, &mut sweep)?);
        assert!(recipe.state.iter().any(|s| s == "contact_tangent_lambda"));

        let tangent = &assembly.part.buffers["cloth_contact_tangent_lambda"];
        assert_eq!(tangent.element_type, vork_scene::v2::BufferType::Vec3);
        assert_eq!(tangent.dims, Some([1, 1, 1]));

        let grow_buffers = assembly.part.repeats[0]["grow"]["buffers"]
            .as_array()
            .unwrap();
        assert!(
            grow_buffers
                .iter()
                .any(|b| b.as_str() == Some("cloth_contact_tangent_lambda"))
        );

        let materials = &assembly.part.tables["materials"];
        assert_eq!(
            materials["cloth_self_generate"]["inputs"]["contact_tangent_lambda"]["buffer"],
            "cloth_contact_tangent_lambda"
        );
        let solve_inputs = &materials["cloth_self_solve"]["inputs"];
        assert_eq!(solve_inputs["old"]["buffer"], "cloth_old");
        assert_eq!(
            solve_inputs["contact_tangent_lambda"]["buffer"],
            "cloth_contact_tangent_lambda"
        );
        assert_eq!(solve_inputs["staticFriction"], json!(0.55));
        assert_eq!(solve_inputs["dynamicFriction"], json!(0.35));
        Ok(())
    }

    #[test]
    fn surface_contacts_with_collider_wire_unified_body_and_self_programs() -> Result<()> {
        let doc = json!({"version": 2, "nodes": []});
        let mut assembly = Assembly {
            source: Source::Document(&doc, None, std::path::Path::new(".")),
            part: Part {
                simulated_asset: None,
                collider_column_budget: None,
                simulated_visuals: BTreeMap::new(),
                name: "cloth".into(),
                buffers: BTreeMap::new(),
                tables: BTreeMap::new(),
                nodes: Vec::new(),
                state: Vec::new(),
                init: Vec::new(),
                steps: Vec::new(),
                repeats: Vec::new(),
                dt: Value::Null,
                seed: Value::Null,
                added: json!({}),
            },
        };
        let mut recipe = Recipe {
            assembly: &mut assembly,
            init: Vec::new(),
            steps: Vec::new(),
            state: Vec::new(),
        };
        let rest = [
            glam::DVec3::new(0.0, 0.0, 0.0),
            glam::DVec3::new(1.0, 0.0, 0.0),
            glam::DVec3::new(0.0, 0.0, 1.0),
        ];
        let mut sweep = Vec::new();
        assert!(recipe.surface_contacts(
            &rest,
            &[[0, 1, 2]],
            0.0025,
            [0.008, 0.005],
            0.012,
            [0.6, 0.5],
            true,
            Some(3),
            &mut sweep,
        )?);
        assert_eq!(sweep, vec!["surface_solve", "apply_contacts"]);
        assert!(recipe.state.iter().any(|s| s == "contact_coupled"));
        assert!(recipe.state.iter().any(|s| s == "contact_motion"));
        let programs = &assembly.part.tables["programs"];
        for (key, expected) in [
            ("cloth_body_count", "sim/soft_surface_count"),
            ("cloth_body_generate", "sim/soft_surface_generate"),
            ("cloth_surface_count", "sim/soft_surface_count"),
            ("cloth_surface_generate", "sim/soft_surface_generate"),
            ("cloth_surface_solve", "sim/soft_surface_solve"),
            ("cloth_apply_contacts", "sim/soft_apply_contacts"),
        ] {
            assert_eq!(programs[key]["program"], expected);
        }
        let solve_inputs = &assembly.part.tables["materials"]["cloth_surface_solve"]["inputs"];
        assert_eq!(solve_inputs["contact_coupled"]["buffer"], "cloth_contact_coupled");
        assert_eq!(solve_inputs["thickness"], json!(0.0025));
        assert_eq!(solve_inputs["staticFriction"], json!(0.6));
        assert_eq!(solve_inputs["dynamicFriction"], json!(0.5));
        let body_inputs = &assembly.part.tables["materials"]["cloth_body_generate"]["inputs"];
        assert_eq!(body_inputs["contact_coupled"]["buffer"], "cloth_contact_coupled");
        assert_eq!(body_inputs["componentCount"], json!(3));
        assert_eq!(body_inputs["bodyOnly"], json!(1));
        let surf_inputs = &assembly.part.tables["materials"]["cloth_surface_generate"]["inputs"];
        assert_eq!(surf_inputs["contact_coupled"]["buffer"], "cloth_contact_coupled");
        assert_eq!(surf_inputs["bodyOnly"], json!(0));
        assert!(
            assembly.part.tables["materials"]["cloth_surface_count"]["inputs"]
                .get("contact_coupled")
                .is_none()
        );
        assert!(
            assembly.part.tables["materials"]["cloth_body_count"]["inputs"]
                .get("contact_coupled")
                .is_none()
        );
        Ok(())
    }

    fn native_quad_scene() -> Value {
        json!({
            "version": 2,
            "buffers": {
                "cloth_pos": { "type": "vec3", "data": [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]] },
                "cloth_uv": { "type": "vec2", "data": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] },
                "cloth_idx": { "type": "u32", "data": [0, 1, 2, 0, 2, 3] },
                "floor_pos": { "type": "vec3", "data": [[-2.0, 0.0, -2.0], [-2.0, 0.0, 2.0], [2.0, 0.0, 2.0], [2.0, 0.0, -2.0]] },
                "floor_nrm": { "type": "vec3", "data": [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]] },
                "floor_idx": { "type": "u32", "data": [0, 1, 2, 0, 2, 3] }
            },
            "geometry": {
                "cloth_geo": {
                    "attributes": { "POSITION": "cloth_pos", "TEXCOORD_0": "cloth_uv" },
                    "indices": "cloth_idx"
                },
                "floor_geo": {
                    "attributes": { "POSITION": "floor_pos", "NORMAL": "floor_nrm" },
                    "indices": "floor_idx"
                }
            },
            "nodes": [
                { "type": "mesh", "name": "cloth", "geometry": "cloth_geo" },
                { "type": "mesh", "name": "floor", "geometry": "floor_geo" }
            ]
        })
    }

    #[test]
    fn native_cloth_builds_fixed_programs_pins_collider_and_rebuilds() -> Result<()> {
        let req = json!({
            "scene": native_quad_scene(),
            "options": {
                "name": "sheet",
                "body": "cloth",
                "collider": "floor",
                "pins": [0, 1],
                "dt": "1/240",
                "iterations": 32,
                "density": 0.25,
                "stretch_modulus": 25000.0,
                "bending_rigidity": 0.005,
                "damping": 1.2,
                "collision_margin": 0.004,
                "friction": 0.5,
                "self_collision": true,
                "gravity": [0.0, -9.81, 0.0]
            }
        });
        let reply = crate::sim::evaluate("soft", &req.to_string())?;
        let built = &reply["scene"];

        // Zero inline compute programs: every program references a fixed bundled unit.
        for (name, program) in built["programs"].as_object().unwrap() {
            assert!(
                program.get("source").is_none(),
                "program {name} must not emit inline Slang source"
            );
            let unit = program["program"].as_str().unwrap();
            assert!(
                unit.starts_with("sim/soft_") || unit == "sim/sparse_reserve_rows",
                "unexpected program unit {unit} on {name}"
            );
        }

        // Author's cloth node and geometry stay intact; no duplicate node is added.
        assert_eq!(built["nodes"].as_array().unwrap().len(), 2);
        assert_eq!(built["nodes"][0]["geometry"], "cloth_geo");

        // Pinned vertices have zero mass; free vertices have positive mass.
        let mass = built["buffers"]["sheet_mass"]["data"].as_array().unwrap();
        assert_eq!(mass[0].as_f64().unwrap(), 0.0);
        assert_eq!(mass[1].as_f64().unwrap(), 0.0);
        assert!(mass[2].as_f64().unwrap() > 0.0);
        assert!(mass[3].as_f64().unwrap() > 0.0);

        // Published mesh geometry has POSITION, NORMAL, TANGENT and u32 indices.
        let mesh = &built["geometry"]["sheet_mesh"];
        assert_eq!(mesh["attributes"]["POSITION"], "sheet_visual_position");
        assert_eq!(mesh["attributes"]["NORMAL"], "sheet_visual_normal");
        assert_eq!(mesh["attributes"]["TANGENT"], "sheet_visual_tangent");
        assert_eq!(mesh["indices"], "sheet_indices");
        assert_eq!(built["buffers"]["sheet_indices"]["type"], "u32");

        // Rebuilding with updated options replaces the solver cleanly.
        let req2 = json!({
            "scene": built,
            "options": {
                "name": "sheet",
                "body": "cloth",
                "pins": [0],
                "iterations": 48,
                "self_collision": false
            }
        });
        let reply2 = crate::sim::evaluate("soft", &req2.to_string())?;
        let built2 = &reply2["scene"];
        let mass2 = built2["buffers"]["sheet_mass"]["data"].as_array().unwrap();
        assert_eq!(mass2[0].as_f64().unwrap(), 0.0);
        assert!(mass2[1].as_f64().unwrap() > 0.0);
        assert!(built2["programs"].as_object().unwrap().get("sheet_body_refit").is_none());
        Ok(())
    }

    #[test]
    fn native_cloth_accepts_std_grid_and_animated_pins() -> Result<()> {
        let std_scene = json!({
            "version": 2,
            "geometry": { "cloth_geo": { "std": "grid", "size": [1.0, 1.0], "segments": [2, 2] } },
            "nodes": [{ "type": "mesh", "name": "cloth", "geometry": "cloth_geo" }]
        });
        let reply = crate::sim::evaluate(
            "soft",
            &json!({ "scene": std_scene, "options": { "name": "gridcloth", "body": "cloth", "pins": [0, 2] } }).to_string(),
        )?;
        assert_eq!(reply["scene"]["programs"]["gridcloth_predict"]["program"], "sim/soft_predict");
        assert_eq!(reply["scene"]["buffers"]["gridcloth_mass"]["data"].as_array().unwrap().len(), 9);

        // Morph-animated cloth mesh with pins binds sim/soft_predict_pinned reading the authored mesh.
        let morph_scene = json!({
            "version": 2,
            "buffers": {
                "pos": { "type": "vec3", "data": [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]] },
                "nrm": { "type": "vec3", "data": [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]] },
                "dp": { "type": "vec3", "data": [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]] },
                "idx": { "type": "u32", "data": [0, 1, 2] }
            },
            "geometry": {
                "cloth_geo": {
                    "attributes": { "POSITION": "pos", "NORMAL": "nrm" },
                    "indices": "idx",
                    "morphs": { "lift": { "POSITION": "dp" } }
                }
            },
            "nodes": [{ "type": "mesh", "name": "cloth", "geometry": "cloth_geo", "morph_weights": { "lift": 0.0 } }]
        });
        let morph_reply = crate::sim::evaluate(
            "soft",
            &json!({ "scene": morph_scene, "options": { "name": "pincloth", "body": "cloth", "pins": [0] } }).to_string(),
        )?;
        assert_eq!(morph_reply["scene"]["programs"]["pincloth_predict_pinned"]["program"], "sim/soft_predict_pinned");
        assert_eq!(morph_reply["scene"]["materials"]["pincloth_predict_pinned"]["inputs"]["source"]["geometry"], "cloth");
        Ok(())
    }

    #[test]
    fn native_cloth_refuses_invalid_meshes_and_options() {
        let base = native_quad_scene();
        // Self-collider
        let err = crate::sim::evaluate(
            "soft",
            &json!({ "scene": base, "options": { "name": "s", "body": "cloth", "collider": "cloth" } }).to_string(),
        ).unwrap_err();
        assert!(format!("{err:#}").contains("independent"), "{err:#}");

        // Out-of-range pin
        let err = crate::sim::evaluate(
            "soft",
            &json!({ "scene": base, "options": { "name": "s", "body": "cloth", "pins": [99] } }).to_string(),
        ).unwrap_err();
        assert!(format!("{err:#}").contains("out of range"), "{err:#}");

        // Non-positive stretch_modulus
        let err = crate::sim::evaluate(
            "soft",
            &json!({ "scene": base, "options": { "name": "s", "body": "cloth", "stretch_modulus": 0.0 } }).to_string(),
        ).unwrap_err();
        assert!(format!("{err:#}").contains("stretch_modulus"), "{err:#}");

        // Unused vertex
        let unused = json!({
            "version": 2,
            "buffers": {
                "pos": { "type": "vec3", "data": [[0.0,0.0,0.0],[1.0,0.0,0.0],[0.0,0.0,1.0],[5.0,5.0,5.0]] },
                "idx": { "type": "u32", "data": [0, 1, 2] }
            },
            "geometry": { "g": { "attributes": { "POSITION": "pos" }, "indices": "idx" } },
            "nodes": [{ "type": "mesh", "name": "cloth", "geometry": "g" }]
        });
        let err = crate::sim::evaluate(
            "soft",
            &json!({ "scene": unused, "options": { "name": "s", "body": "cloth" } }).to_string(),
        ).unwrap_err();
        assert!(format!("{err:#}").contains("unused"), "{err:#}");
    }
}
