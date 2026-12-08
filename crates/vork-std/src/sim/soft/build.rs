use super::{
    rest::{Body, Elements, colours},
    source,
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
        if state || key != "indices" {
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
    fn surface_contacts(
        &mut self,
        rest: &[glam::DVec3],
        faces: &[[usize; 3]],
        contact: [f64; 4],
        sweep: &mut Vec<String>,
    ) -> Result<()> {
        use std::collections::BTreeSet;
        let n = rest.len();
        let mut incidents = vec![Vec::new(); n];
        let mut neighbours = vec![BTreeSet::new(); n];
        for (f, &ids) in faces.iter().enumerate() {
            for j in 0..3 {
                let i = ids[j];
                incidents[i].push(f);
                neighbours[i].insert(ids[(j + 1) % 3]);
                neighbours[i].insert(ids[(j + 2) % 3]);
            }
        }
        for (offsets, values, lists) in [
            ("incident_offsets", "incidents", incidents),
            (
                "neighbour_offsets",
                "neighbours",
                neighbours
                    .into_iter()
                    .map(|s| s.into_iter().collect())
                    .collect(),
            ),
        ] {
            let mut starts = vec![0];
            let mut items = Vec::new();
            for row in lists {
                items.extend(row);
                starts.push(items.len());
            }
            self.buffer(offsets, "u32", json!(starts), false)?;
            self.buffer(values, "u32", json!(items), false)?;
        }
        let centres: Vec<_> = faces
            .iter()
            .map(|ids| (rest[ids[0]] + rest[ids[1]] + rest[ids[2]]) / 3.0)
            .collect();
        fn order(ids: &mut [usize], centres: &[glam::DVec3]) {
            if ids.len() < 2 {
                return;
            }
            let mut lo = glam::DVec3::INFINITY;
            let mut hi = glam::DVec3::NEG_INFINITY;
            for &i in ids.iter() {
                lo = lo.min(centres[i]);
                hi = hi.max(centres[i]);
            }
            let axis = (hi - lo).max_position();
            let middle = ids.len().next_power_of_two() / 2;
            ids.select_nth_unstable_by(middle, |&a, &b| {
                centres[a][axis]
                    .total_cmp(&centres[b][axis])
                    .then(a.cmp(&b))
            });
            let (left, right) = ids.split_at_mut(middle);
            order(left, centres);
            order(right, centres);
        }
        let mut sorted: Vec<_> = (0..faces.len()).collect();
        order(&mut sorted, &centres);
        self.buffer("self_order", "u32", json!(sorted), false)?;
        self.buffer(
            "triangles",
            "u32",
            json!(faces.iter().flatten().collect::<Vec<_>>()),
            false,
        )?;
        self.buffer("rest_position", "vec3", json!(rest), false)?;
        self.buffer("snapshot", "vec3", json!(rest), true)?;
        for name in ["self_lo", "self_hi"] {
            self.buffer(
                name,
                "vec3",
                json!(vec![[0.; 3]; 2 * faces.len().next_power_of_two()]),
                true,
            )?;
        }
        self.buffer("contact_count", "u32", json!(vec![0; n]), true)?;
        self.buffer("contact_start", "u32", json!(vec![0; n]), true)?;
        self.buffer("contact_status", "u32", json!([0]), true)?;
        let mut columns = Vec::new();
        for (name, kind) in [
            ("contact_key", "uvec4"),
            ("contact_ids", "uvec4"),
            ("contact_weights", "vec4"),
            ("contact_plane", "vec4"),
            ("contact_kind", "u32"),
            ("contact_lambda", "f32"),
        ] {
            self.assembly
                .add_json_buffer(name, &json!({"type":kind,"dims":[1,1,1]}))?;
            self.state.push(name.into());
            columns.push(self.assembly.resource(name));
        }
        self.pass("snapshot", "snapshot", n, &["p", "snapshot"], json!({}))?;
        self.pass(
            "self_refit",
            "self_refit",
            64,
            &[
                "triangles",
                "self_lo",
                "self_hi",
                "self_order",
                "incidents",
                "incident_offsets",
                "rest_position",
                "snapshot",
                "old",
            ],
            json!({}),
        )?;
        let mut bindings = vec!["snapshot", "old", "p", "mass", "rest_position", "triangles",
            "incident_offsets", "incidents", "neighbour_offsets", "neighbours", "self_lo",
            "self_hi", "self_order", "contact_count"];
        let distances = json!({"detection":2.*contact[0],"separation":2.*contact[1]});
        self.pass("self_count", "self_count", n, &bindings, distances.clone())?;
        self.assembly.add("programs", "reserve_contacts",
            json!({"schedule":"simulation","dispatch":64,"program":"sim/sparse_reserve_rows"}))?;
        self.assembly.add("materials", "reserve_contacts", json!({
            "program":self.assembly.resource("reserve_contacts"),"inputs":{
                "counts":{"buffer":self.assembly.resource("contact_count")},
                "offsets":{"buffer":self.assembly.resource("contact_start")},
                "required":{"buffer":self.assembly.resource("contact_status")}
            }
        }))?;
        bindings.extend(["contact_start", "contact_key", "contact_ids", "contact_weights",
            "contact_plane", "contact_kind", "contact_lambda"]);
        self.pass("self_generate", "self_generate", n, &bindings, distances)?;
        self.pass(
            "self_solve",
            "self_solve",
            n,
            &[
                "mass",
                "p",
                "snapshot",
                "contact_ids",
                "contact_weights",
                "contact_plane",
                "contact_count",
                "contact_start",
                "contact_lambda",
            ],
            json!({}),
        )?;
        self.steps.extend([
            "snapshot".into(),
            "self_refit".into(),
            "self_count".into(),
            "reserve_contacts".into(),
            "self_generate".into(),
        ]);
        let end = self.steps.len();
        self.assembly.part.repeats.push(json!({"start":end-1,"end":end,"iterations":1,"grow":{"count":self.assembly.resource("contact_status"),"buffers":columns}}));
        sweep.extend(["snapshot".into(), "self_solve".into()]);
        Ok(())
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
    let body = options
        .get("body")
        .and_then(Value::as_str)
        .context("supply a USD asset node or body path")?;
    let (asset, path, body, visuals) = source::resolve(&assembly.source, body)?;
    assembly.part.soft_body = Some((asset, path.clone()));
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
        faces,
        sample_edges: _,
        embedding,
        elements,
        contact,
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
    r.buffer("p", "vec3", json!(initial), true)?;
    r.buffer("split_shift", "vec3", json!(vec![[0.; 3]; n]), true)?;
    r.buffer("old", "vec3", json!(initial), true)?;
    r.buffer("velocity", "vec3", json!(vec![[0.; 3]; n]), true)?;
    r.buffer(
        "mass",
        "f32",
        json!(mass.iter().map(|m| 1. / m).collect::<Vec<_>>()),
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
    if let Some(name) = collider {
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
        if !volume {
            r.buffer("step_clock", "uvec4", json!([[1, 1, 0, 1]]), false)?;
        }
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
    }
    let attempt_start = r.steps.len();
    r.pass(
        "predict",
        "predict",
        n,
        &["p", "old", "split_shift", "velocity", "step_fraction", "iteration"],
        json!({"damping":damping}),
    )?;
    r.steps.push("predict".into());
    if let Some(name) = collider {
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
    let mut surface_features = Vec::new();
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
            if let Some(name) = collider {
                surface_features = r.project("surface_features",
                    json!({"collider":{"geometry":name},"restOffset":contact[1],
                           "staticFriction":contact[2],"dynamicFriction":contact[3]}),
                    &ids,n,&["membrane","p","split_shift","collider_position","collider_lo","collider_hi"])?;
            }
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
    if self_collision && !volume {
        r.surface_contacts(&rest, &faces, contact, &mut sweep)?;
    }
    if collider.is_some() && !volume {
        r.pass("apply_surface_contact", "apply_surface_contact", embedding.len(),
            &["p","old","split_shift","collider_plane",
              "collider_end_plane","collider_motion","step_fraction"],
            json!({"staticFriction":contact[2],"dynamicFriction":contact[3]}))?;
        sweep.extend(surface_features);
        sweep.extend(["contact".into(), "apply_surface_contact".into()]);
    }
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
        r.pass(
            "update_velocity",
            "update_velocity",
            n,
            &["velocity", "p", "old", "split_shift"],
            json!({}),
        )?;
        r.steps.push("update_velocity".into());
    }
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
            .soft_visuals
            .insert(visual.path, super::super::SoftVisual { geometry: r.assembly.resource(&geometry), edges: visual.edges });
    }
    r.assembly.append_schedule(
        options,
        &json!({"init":r.init,"steps":r.steps,"state":r.state}),
    )?;
    Ok(())
}
