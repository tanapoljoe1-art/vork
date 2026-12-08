//! Simulation state written by GPU programs, read back at a scene time. Only a
//! question about such a buffer opens a device; every other answer stays on the CPU.
use super::Question;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::{BTreeMap, BTreeSet}, path::Path};
use vork_limits::{ASK_COUNT_VALUES as COUNT_VALUES, MAX_ASK_BUFFER_VALUES};
use vork_scene::v2;

/// A buffer question needs the GPU when a program writes that buffer.
pub(super) fn needed(scene: &v2::Scene, question: &Question) -> bool {
    question.kind == "buffer" && scene.writes_buffer(&question.name)
}

/// Refuse before any device work: only simulation state can be read, and the
/// whole batch must fit the answer budget.
pub(super) fn admit(scene: &v2::Scene, questions: &[Question]) -> Result<()> {
    let mut values = 0u64;
    let mut scratch = None;
    for question in questions.iter().filter(|q| needed(scene, q)) {
        let name = &question.name;
        ensure!(
            scene.is_simulation_state(name),
            "not built yet: this answer needs the GPU program writing buffer {name:?} each frame; \
             ask reads buffers listed in simulation.state"
        );
        ensure!(
            !scene.is_volume_take_destination(name),
            "ask: buffer {name:?} comes from a volume take and is stored as a sparse grid; ask a non-volume state buffer"
        );
        // The columns checkpoints keep are the ones a tick leaves; install
        // leaves out the same attempt scratch.
        if scratch.is_none() { scratch = Some(scene.rigid_attempt_scratch()?); }
        ensure!(
            !scratch.as_ref().unwrap().contains(name),
            "ask: buffer {name:?} is rigid solver scratch, reset on every tick attempt, so it holds no value \
             between ticks; ask the bodies' state buffers (see vork help rigid), or bind it in a material to keep it"
        );
        if question.read.is_some() {
            values = values.saturating_add(COUNT_VALUES * question.times.len() as u64);
            continue;
        }
        let buffer = &scene.buffers[name];
        let count = question.range.map_or(buffer.len().unwrap_or(0), |[_, count]| count) as u64;
        values = values.saturating_add(
            count.saturating_mul(buffer.element_type.width() as u64).saturating_mul(question.times.len() as u64));
    }
    ensure!(values <= MAX_ASK_BUFFER_VALUES, "{}", over_budget(values));
    Ok(())
}

fn over_budget(values: u64) -> String {
    format!(
        "ask: these GPU buffer reads return {values} values, over the {MAX_ASK_BUFFER_VALUES}-value limit; \
         narrow each with range [first,count] or ask at fewer times; a library solver's help gives its buffers' element order"
    )
}

/// Answers for every GPU buffer question, keyed by (question, time) index.
/// Times are visited in order, so each tick replays at most once, from the
/// nearest checkpoint; each read copies only the requested elements.
pub(super) fn answers(
    scene: &v2::Scene,
    base: &Path,
    opened: &crate::footage::Opened,
    questions: &[Question],
    renderer: Option<&crate::Renderer>,
) -> Result<BTreeMap<(usize, usize), Value>> {
    let mut reads = Vec::new();
    let mut simulation_state_reads = BTreeSet::new();
    for (index, question) in questions.iter().enumerate() {
        if question.times.is_empty() || !needed(scene, question) {
            continue;
        }
        simulation_state_reads.insert(question.name.clone());
        for (at, time) in question.times.iter().enumerate() {
            reads.push((vork_time::Request::from(time).exact()?, index, at));
        }
    }
    let mut answers = BTreeMap::new();
    if reads.is_empty() {
        return Ok(answers);
    }
    reads.sort_by(|a, b| a.0.compare(&b.0));
    let owned;
    let renderer = match renderer {
        Some(renderer) => renderer,
        None => {
            // Device creation keeps its own category; a scene problem is not the cause.
            owned = crate::Renderer::new().map_err(crate::failure::setup)?;
            &owned
        }
    };
    let options = crate::InstallOptions {
        simulation_outputs_only: true,
        simulation_state_reads: Some(simulation_state_reads),
        opened: opened.clone(),
        ..Default::default()
    };
    // The install decides what a simulation reads (named colliders, ray
    // targets of trace(), recorded solver expansions), as for take
    // publication; ask reads state only (install::simulation_outputs). Simulation state does not depend on the profile; path
    // transport admits every drawn kind a whole-scene install can keep.
    let mut scene = scene.clone();
    scene.apply_settings(vork_scene::Profile::load("std/path")?.resolve(&Default::default())?)?;
    let installed = renderer.install_with_options(scene, base, options)?;
    let compute = installed.compute.as_ref().context("ask: the scene installed no simulation")?;
    // Admission charged authored lengths; a growing column is charged its
    // committed length here, against what the whole batch has left, before
    // its result is allocated.
    let mut remaining = MAX_ASK_BUFFER_VALUES;
    for (_, index, at) in reads {
        let question = &questions[index];
        let request = vork_time::Request::from(&question.times[at]);
        let mut cursor = compute.cursor.lock().expect("compute cursor poisoned");
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        let checkpoint = compute.advance_submitting(&mut encoder, &mut cursor, &request, false)?;
        let state = compute.state_buffer(&cursor, &question.name)
            .with_context(|| format!("ask: buffer {:?} has no installed simulation state", question.name))?;
        let read = if question.read.is_some() {
            remaining = remaining.checked_sub(COUNT_VALUES)
                .with_context(|| over_budget(MAX_ASK_BUFFER_VALUES - remaining + COUNT_VALUES))?;
            None
        } else {
            let [first, count] = question.range.map_or([0, state.count], |r| r.map(|v| v as u64));
            ensure!(
                first.checked_add(count).is_some_and(|end| end <= state.count),
                "ask: range exceeds buffer {:?} ({} elements); choose a slice within its count",
                question.name, state.count
            );
            let values = count * state.element.width() as u64;
            ensure!(values <= remaining, "{}", over_budget(MAX_ASK_BUFFER_VALUES - remaining + values));
            remaining -= values;
            if state.recorded {
                compute.present_takes(&mut encoder, &mut cursor, &request)?;
            }
            let staging = renderer.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ask buffer read"),
                size: (values * 4).max(4),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            compute.copy_state(&cursor, &mut encoder, &state, [first, count], &staging, 0);
            Some((staging, values))
        };
        let submission = renderer.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        for buffer in read.iter().map(|(staging, _)| staging)
            .chain(checkpoint.iter().flat_map(|c| c.buffers.iter())) {
            let send = send.clone();
            buffer.map_async(wgpu::MapMode::Read, .., move |result| { let _ = send.send(result); });
        }
        drop(send);
        (|| -> Result<()> {
            renderer.wait(Some(submission))?;
            for mapped in receive {
                mapped?;
            }
            renderer.errors.check()
        })().map_err(crate::failure::device)?;
        if let Some(checkpoint) = checkpoint {
            checkpoint.publish();
        }
        let value = match read {
            None => json!({"count": state.count, "capacity": state.count}),
            Some((staging, values)) => {
                let words: Vec<u32> = staging.get_mapped_range(..)[..values as usize * 4].chunks_exact(4)
                    .map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
                json!(state.element.rows(&words))
            }
        };
        answers.insert((index, at), value);
    }
    Ok(answers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_take_state_is_refused_during_admission() -> Result<()> {
        let scene = crate::test_scene(json!({
            "version": 2, "nodes": [{"type":"camera"},{"type":"mesh","geometry":"smoke"}],
            "geometry": {"smoke":{"topology":"volume","attributes":{"density":"field"},
                "take":"smoke.vtake","generation":"recorded","output":"smoke"}},
            "buffers": {"field":{"type":"f32","dims":[2,2,2]}, "ticks":{"type":"u32","data":[0]}},
            "materials": {"tick":{"program":"tick","inputs":{"n":{"buffer":"ticks"}}}},
            "programs": {"tick":{"dispatch":1,"schedule":"simulation","source":
                "struct Inputs {}; void compute(ComputeContext c, Inputs i) { n_store(0, n_load(0) + 1); }"}},
            "simulation": {"t0":0,"dt":1,"seed":1,"state":["field","ticks"],"init":["tick"],"steps":["tick"]}
        }), Path::new("."))?;
        for question in [json!({"buffer":"field"}), json!({"buffer":"field","read":"count"})] {
            let batch = super::super::questions(&json!([{"buffer":"ticks"}, question]))?;
            let error = admit(&scene, &batch).unwrap_err();
            assert!(error.to_string().contains("volume take"), "{error}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn state_reads_keep_geometry_written_at_install() -> Result<()> {
        let r = crate::test_renderer()?;
        let directory = tempfile::tempdir()?;
        let base = directory.path();
        let mut document: Value = serde_json::from_str(include_str!("../../tests/fixtures/mixed-programs/geometry-scene.json"))?;
        document["buffers"]["count"] = json!({"type": "u32", "data": [0]});
        document["materials"]["bump"] = json!({"program": "bump", "inputs": {"count": {"buffer": "count"}}});
        document["programs"]["bump"] = json!({"dispatch": 1, "schedule": "simulation", "source":
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) { count_store(0, count_load(0) + 1); }"});
        document["simulation"] = json!({"t0": 0, "dt": 0.5, "seed": 1, "state": ["count"],
            "init": ["bump"], "steps": ["bump"]});
        let scene = std::sync::Arc::new(crate::test_scene(document, base)?);
        let reader = super::super::Reader::new(scene, base, Default::default(), None);
        assert_eq!(reader.ask(&json!([{"buffer": "count", "at": [0.5, 1]}]), Some(&r))?, json!([[[2], [3]]]));
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn simulated_buffers_read_back_at_each_time_without_drawing() -> Result<()> {
        let r = crate::test_renderer()?;
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("scene.json");
        // A drawn mesh, its material and a frame program install with the
        // scene; reads advance the simulation without drawing.
        let mut value = json!({"version": 2, "render": {"camera": "eye", "root": "box"},
            "nodes": [{"type": "camera", "name": "eye"}, {"type": "mesh", "name": "box", "geometry": {"std": "box"}, "materials": ["look"]}],
            "materials": {"look": {"inputs": {"base_color": [1, 0, 0]}},
                "fill": {"program": "fill", "inputs": {"count": {"buffer": "count"}, "grid": {"buffer": "grid"}}},
                "bump": {"program": "bump", "inputs": {"count": {"buffer": "count"}}},
                "paint": {"program": "paint", "inputs": {"painted": {"buffer": "painted"}}}},
            "buffers": {"count": {"type": "u32", "dims": [1, 1, 1]}, "grid": {"type": "vec2", "dims": [4, 3, 2]},
                "painted": {"type": "u32", "dims": [1, 1, 1]}},
            "simulation": {"t0": 0, "dt": 0.125, "seed": 1, "state": ["count", "grid"], "init": ["fill"], "steps": ["fill", "bump"]},
            "programs": {
                "fill": {"dispatch": 24, "schedule": "simulation", "source":
                    "struct Inputs {}; void compute(ComputeContext c, Inputs i) { grid_store(c.id.x, float2(float(c.id.x), float(count_load(0)))); }"},
                "bump": {"dispatch": 1, "schedule": "simulation", "source":
                    "struct Inputs {}; void compute(ComputeContext c, Inputs i) { count_store(0, count_load(0) + 1); }"},
                "paint": {"dispatch": 1, "schedule": "frame", "source":
                    "struct Inputs {}; void compute(ComputeContext c, Inputs i) { painted_store(0, 7); }"}}});
        std::fs::write(&path, serde_json::to_vec(&value)?)?;
        let scene = std::sync::Arc::new(super::super::evaluation::load(&path)?);
        let reader = super::super::Reader::new(scene, directory.path(), Default::default(), None);
        let answers = reader.ask(&json!([
            {"buffer": "count", "at": [0.5, 0.25]},
            {"field": "version"},
            {"buffer": "grid", "range": [5, 2], "at": 1},
            {"buffer": "grid", "read": "count"}
        ]), Some(&r))?;
        // After n ticks the counter is n and each cell holds the count before the last bump.
        assert_eq!(answers, json!([[[4], [2]], 2, [[5.0, 7.0], [6.0, 7.0]], {"count": 24, "capacity": 24}]));
        let refused = |question: Value| reader.ask(&json!([question]), Some(&r)).unwrap_err().to_string();
        assert!(refused(json!({"buffer": "grid", "range": [20, 5]})).contains("range exceeds buffer \"grid\" (24 elements)"));
        assert!(refused(json!({"buffer": "painted"})).contains("ask reads buffers listed in simulation.state"));
        // The simulation reads no drawn asset, so a buffer read neither
        // installs nor opens one, even when its file is missing.
        value["nodes"].as_array_mut().unwrap().push(json!({"type": "asset", "name": "prop", "file": "missing.glb"}));
        let read = |document: &Value| -> Result<()> {
            std::fs::write(&path, serde_json::to_vec(document)?)?;
            let scene = std::sync::Arc::new(super::super::evaluation::load(&path)?);
            let reader = super::super::Reader::new(scene, directory.path(), Default::default(), None);
            assert_eq!(reader.ask(&json!([{"buffer": "count", "at": [0.5]}, {"buffer": "grid", "range": [5, 1], "at": 1}]), Some(&r))?,
                json!([[[4]], [[5.0, 7.0]]]));
            Ok(())
        };
        read(&value)?;

        let mut traced = value.clone();
        traced["programs"]["paint"]["source"] = json!(
            "struct Inputs {}; void compute(ComputeContext c, Inputs i) {
                painted_store(0, trace(float3(0.), float3(0., -1., 0.), 0., 1.).hit ? 1u : 0u);
            }");
        read(&traced)?;

        value["geometry"]["tri"] = json!({"attributes": {
            "POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]},
            "NORMAL": {"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1]]}
        }});
        value["nodes"][1]["geometry"] = json!("tri");
        value["materials"]["paint"]["inputs"]["shape"] = json!({"geometry": "box"});
        value["programs"]["paint"]["source"] = json!(
            "struct Inputs { Geometry shape; }; void compute(ComputeContext c, Inputs i) {
                painted_store(0, geometry_vertex_count(i.shape));
            }");
        read(&value)?;
        Ok(())
    }

    /// A simulation storing the distance trace() reports to the object with
    /// pass index 1. The target has no geometry binding: only the compiled
    /// query names it, so ask must install the drawn scene it traces.
    fn traced_scene(target: Value, geometry: Value, buffers: Value) -> Value {
        let mut scene = json!({"version": 2,
            "nodes": [{"type": "camera", "name": "eye", "translation": [0, 0, 5]}, target],
            "materials": {"m": {},
                "probe": {"program": "probe", "inputs": {"hit": {"buffer": "hit"}}}},
            "geometry": {"target": geometry},
            "buffers": {"hit": {"type": "f32", "dims": [1, 1, 1]}},
            "simulation": {"t0": 0, "dt": 0.25, "seed": 1, "state": ["hit"], "init": ["probe"], "steps": ["probe"]},
            "programs": {"probe": {"dispatch": 1, "schedule": "simulation", "source":
                "struct Inputs {}; void compute(ComputeContext c, Inputs i) { \
                 let h = trace(float3(0., 0., 2.), float3(0., 0., -1.), 0., 3., 255u, 1u); \
                 hit_store(0, h.hit ? h.distance : -1.); }"}}});
        for (name, buffer) in buffers.as_object().unwrap() {
            scene["buffers"][name] = buffer.clone();
        }
        scene
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn traced_targets_install_for_a_buffer_read() -> Result<()> {
        let r = crate::test_renderer()?;
        let node = json!({"type": "mesh", "name": "target", "geometry": "target", "materials": ["m"], "pass_index": 1});
        // A triangle at z = 0.5 and a linear curve of radius 0.2 at z = 0.
        let kinds = [
            ("triangle", traced_scene(node.clone(),
                json!({"attributes": {"POSITION": "p", "NORMAL": "n"}}),
                json!({"p": {"type": "vec3", "data": [[-1, -1, 0.5], [1, -1, 0.5], [0, 1, 0.5]]},
                       "n": {"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1]]}})), 1.5),
            ("curve", traced_scene(node,
                json!({"topology": "curves", "basis": "linear", "attributes": {"POSITION": "p"},
                       "widths": "w", "curve_vertex_counts": "k"}),
                json!({"p": {"type": "vec3", "data": [[0, -1, 0], [0, 1, 0], [1, 2, 0]]},
                       "w": {"type": "f32", "data": [0.4, 0.4, 0.4]},
                       "k": {"type": "u32", "data": [3]}})), 1.8),
        ];
        for (kind, scene, distance) in kinds {
            let directory = tempfile::tempdir()?;
            let path = directory.path().join("scene.json");
            std::fs::write(&path, serde_json::to_vec(&scene)?)?;
            let scene = std::sync::Arc::new(super::super::evaluation::load(&path)?);
            let reader = super::super::Reader::new(scene, directory.path(), Default::default(), None);
            let answers = reader.ask(&json!([{"buffer": "hit", "at": 0.5}]), Some(&r))?;
            let read = answers[0][0].as_f64().with_context(|| format!("{kind}: {answers}"))?;
            assert!((read - distance).abs() < 1e-3, "{kind}: ask read hit distance {read}, expected {distance}");
        }
        Ok(())
    }

    /// A stock rigid scene: one sphere dropping onto a box floor.
    fn rigid_drop() -> Result<Value> {
        let request = json!({
            "scene": {"version": 2, "render": {"duration": 1},
                "geometry": {"piece": {"attributes": {
                    "POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]},
                    "NORMAL": {"type": "vec3", "data": [[0, 0, 1], [0, 0, 1], [0, 0, 1]]}}}},
                "nodes": [{"type": "camera", "name": "camera"},
                    {"type": "mesh", "name": "floor", "geometry": "piece", "translation": [0, -0.25, 0]}]},
            "options": {"name": "rig", "dt": "1/60", "body": [{"geometry": "piece", "mass": 1, "friction": 0.5,
                "translation": [0, 0.5, 0], "shape": {"type": "sphere", "radius": 0.1}}],
                "collider": [{"node": "floor", "friction": 0.5, "shape": {"type": "box", "size": [4, 0.5, 4]}}]}
        });
        Ok(vork_std::sim::evaluate("rigid", &request.to_string())?["scene"].clone())
    }

    /// Every state buffer of a stock rigid scene either answers after the
    /// replay or refuses before it as attempt scratch: what admission accepts
    /// is what the checkpoints keep.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn every_admitted_rigid_column_reads_after_a_replay() -> Result<()> {
        let r = crate::test_renderer()?;
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("scene.json");
        std::fs::write(&path, serde_json::to_vec(&rigid_drop()?)?)?;
        let scene = std::sync::Arc::new(super::super::evaluation::load(&path)?);
        let scratch = scene.rigid_attempt_scratch()?;
        assert!(scratch.iter().any(|name| name.ends_with("safe_interval")), "{scratch:?}");
        let state: Vec<String> = scene.simulation.as_ref().unwrap().state.iter()
            .filter(|name| scene.writes_buffer(name)).cloned().collect();
        let reader = super::super::Reader::new(scene.clone(), directory.path(), Default::default(), None);
        let readable: Vec<_> = state.iter().filter(|name| !scratch.contains(*name))
            .map(|name| json!({"buffer": name, "read": "count", "at": 0.5})).collect();
        assert!(readable.len() > 4);
        let answers = reader.ask(&Value::Array(readable), Some(&r))?;
        assert!(answers.as_array().unwrap().iter().all(|answer| answer["count"].is_u64()), "{answers}");
        for name in state.iter().filter(|name| scratch.contains(*name)) {
            let refused = reader.ask(&json!([{"buffer": name, "read": "count", "at": 0.5}]), Some(&r)).unwrap_err().to_string();
            assert!(refused.contains("rigid solver scratch"), "{name}: {refused}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn a_grown_column_is_charged_against_the_whole_batch() -> Result<()> {
        let r = crate::test_renderer()?;
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("scene.json");
        // Seeded with one element, grown to 100000 on the first tick.
        let scene = json!({"version": 2, "nodes": [{"type": "camera"}],
            "buffers": {"required": {"type": "u32", "dims": [1, 1, 1]}, "column": {"type": "f32", "dims": [1, 1, 1]}},
            "simulation": {"t0": 0, "dt": 1, "seed": 0, "state": ["required", "column"], "init": ["start"], "steps": ["step"],
                "repeats": [{"start": 0, "end": 1, "iterations": 1, "grow": {"count": "required", "buffers": ["column"]}}]},
            "materials": {"start": {"program": "start", "inputs": {"required": {"buffer": "required"}}},
                "step": {"program": "step", "inputs": {"required": {"buffer": "required"}, "column": {"buffer": "column"}}}},
            "programs": {"start": {"dispatch": 1, "schedule": "simulation", "source":
                "struct Inputs {}; void compute(ComputeContext c, Inputs i) { required_store(0, 1u); }"},
                "step": {"dispatch": 1, "schedule": "simulation", "source":
                "struct Inputs {}; void compute(ComputeContext c, Inputs i) { required_store(0, 100000u); if (column_count >= 100000u) column_store(99999, 7.); }"}}});
        std::fs::write(&path, serde_json::to_vec(&scene)?)?;
        let scene = std::sync::Arc::new(super::super::evaluation::load(&path)?);
        let reader = super::super::Reader::new(scene, directory.path(), Default::default(), None);
        // Admission sees one element per read; the committed column is the real size.
        let answers = reader.ask(&json!([{"buffer": "column", "range": [99999, 1], "at": 2}, {"buffer": "column", "read": "count", "at": 2}]), Some(&r))?;
        assert_eq!(answers[0], json!([7.0]));
        let count = answers[1]["count"].as_u64().unwrap();
        assert!(count >= 100000, "{answers}");
        assert!(count * 2 <= MAX_ASK_BUFFER_VALUES && count * 3 > MAX_ASK_BUFFER_VALUES, "fixture assumes two reads fit and three do not");
        assert_eq!(reader.ask(&json!([{"buffer": "column", "at": [2, 3]}]), Some(&r))?.as_array().unwrap()[0].as_array().unwrap().len(), 2);
        let refused = reader.ask(&json!([{"buffer": "column", "at": [2, 3, 4]}]), Some(&r)).unwrap_err().to_string();
        assert!(refused.contains("over the 262144-value limit") && refused.contains("range [first,count]"), "{refused}");
        Ok(())
    }
}
