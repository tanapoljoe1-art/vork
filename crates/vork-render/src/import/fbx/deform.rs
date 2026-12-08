//! Convert control-point deformation into the same streams used by glTF playback.
use super::*;

pub(super) fn skin<'a>(
    mesh: &'a ufbx::Mesh,
    bake: DMat4,
    file: &Path,
    path: &str,
) -> Option<&'a ufbx::SkinDeformer> {
    let first = mesh.skin_deformers.first()?;
    if mesh.skin_deformers.len() == 1
        && (1..=65536).contains(&first.clusters.len())
        && first
            .clusters
            .iter()
            .all(|c| c.bone_node.as_ref().is_some_and(|n| !n.is_root))
        && bake.determinant() != 0.
        && first.max_weights_per_vertex > 0
        && mesh.vertex_indices.iter().all(|i| {
            first
                .vertices
                .get(*i as usize)
                .is_some_and(|v| v.num_weights > 0)
        })
    {
        match first.skinning_method {
            ufbx::SkinningMethod::DualQuaternion | ufbx::SkinningMethod::BlendedDqLinear => loss(
                file,
                path,
                "skin",
                "dual-quaternion skinning shown as linear blend; twists may pinch. Export a linear skin to preview the result.",
            ),
            ufbx::SkinningMethod::Linear | ufbx::SkinningMethod::Rigid => {}
        }
        return Some(first);
    }
    loss(
        file,
        path,
        "skin",
        "Showing the unskinned mesh. Export a linear skin with bound vertices and valid joints.",
    );
    None
}

fn keys(mesh: &ufbx::Mesh) -> impl Iterator<Item = &ufbx::BlendKeyframe> {
    mesh.blend_deformers
        .iter()
        .flat_map(|d| d.channels.iter())
        .flat_map(|c| c.keyframes.iter())
}

pub(super) fn weights(mesh: &ufbx::Mesh) -> Vec<f32> {
    keys(mesh).map(|k| k.effective_weight as f32).collect()
}

pub(super) fn attributes(
    g: &mut Geometry,
    prim: &mut Value,
    mesh: &ufbx::Mesh,
    points: &[u32],
    skin: Option<&ufbx::SkinDeformer>,
    normal_lengths: &[f64],
    bake: DMat4,
) {
    if let Some(skin) = skin {
        let refined = mesh.subdivision_result.as_ref();
        let max_weights = refined.map_or(skin.max_weights_per_vertex, |sub| {
            sub.skin_cluster_ranges
                .iter()
                .map(|r| r.num_weights as usize)
                .max()
                .unwrap_or(0)
        });
        for set in 0..max_weights.div_ceil(4) {
            let mut joints = Vec::with_capacity(points.len());
            let mut weights = Vec::with_capacity(points.len());
            for &p in points {
                let mut w = [0.; 4];
                let mut j = [0u16; 4];
                for (i, (weight, joint)) in w.iter_mut().zip(&mut j).enumerate() {
                    let index = set * 4 + i;
                    if let Some(sub) = refined {
                        let range = &sub.skin_cluster_ranges[p as usize];
                        if index < range.num_weights as usize {
                            let inf = &sub.skin_cluster_weights[range.weight_begin as usize + index];
                            *joint = inf.index as u16;
                            *weight = inf.weight as f32;
                        }
                    } else {
                        let v = skin.vertices[p as usize];
                        if index < v.num_weights as usize {
                            let inf = skin.weights[v.weight_begin as usize + index];
                            *joint = inf.cluster_index as u16;
                            *weight = inf.weight as f32;
                        }
                    }
                }
                joints.push(j);
                weights.push(w);
            }
            prim["attributes"][format!("JOINTS_{set}")] = json!(g.joints(&joints));
            prim["attributes"][format!("WEIGHTS_{set}")] =
                json!(g.attribute(&weights, "VEC4", false));
        }
    }
    let targets: Vec<_> = keys(mesh)
        .map(|key| {
            let mut positions = Vec::with_capacity(points.len());
            let mut normals = Vec::new();
            let normal_matrix = bake.inverse().transpose();
            let has_normals = !key.shape.normal_offsets.is_empty() && normal_matrix.is_finite();
            for (corner, &point) in points.iter().enumerate() {
                let mut position = DVec3::ZERO;
                let mut normal = DVec3::ZERO;
                let mut accumulate = |source, influence| {
                    let i = ufbx::get_blend_shape_offset_index(&key.shape, source) as usize;
                    let weight: f64 =
                        influence * key.shape.offset_weights.get(i).copied().unwrap_or(1.);
                    if let Some(v) = key.shape.position_offsets.get(i) {
                        position += DVec3::new(v.x, v.y, v.z) * weight;
                    }
                    if let Some(v) = key.shape.normal_offsets.get(i) {
                        normal += DVec3::new(v.x, v.y, v.z) * weight;
                    }
                };
                if let Some(sub) = &mesh.subdivision_result {
                    let range = &sub.source_vertex_ranges[point as usize];
                    let begin = range.weight_begin as usize;
                    for w in &sub.source_vertex_weights.as_ref()
                        [begin..begin + range.num_weights as usize]
                    {
                        accumulate(w.index as usize, w.weight);
                    }
                } else {
                    accumulate(point as usize, 1.);
                }
                positions.push(bake.transform_vector3(position).as_vec3().to_array());
                if has_normals {
                    let length = normal_lengths.get(corner).copied().unwrap_or(1.);
                    let delta = normal_matrix.transform_vector3(normal);
                    normals.push(
                        (if length > 0. {
                            delta / length
                        } else {
                            DVec3::ZERO
                        })
                        .as_vec3()
                        .to_array(),
                    );
                }
            }
            let mut target = json!({"POSITION":g.attribute(&positions,"VEC3",true)});
            if has_normals {
                target["NORMAL"] = json!(g.attribute(&normals, "VEC3", false));
            }
            target
        })
        .collect();
    if !targets.is_empty() {
        prim["targets"] = json!(targets);
    }
}

pub(super) fn bind(
    g: &mut Geometry,
    nodes: &mut [Value],
    scene: &ufbx::Scene,
    ids: &HashMap<u32, usize>,
    bindings: Vec<(usize, u32, DMat4)>,
) {
    for (node, id, bake) in bindings {
        let skin = &scene.skin_deformers[id as usize];
        let joints: Vec<_> = skin
            .clusters
            .iter()
            .map(|c| ids[&c.bone_node.as_ref().unwrap().element.typed_id])
            .collect();
        let matrices: Vec<_> = skin
            .clusters
            .iter()
            .map(|c| {
                (matrix(c.geometry_to_bone) * bake.inverse())
                    .as_mat4()
                    .to_cols_array()
            })
            .collect();
        let accessor = g.attribute(&matrices, "MAT4", false);
        nodes[node]["skin"] = json!(g.skins.len());
        g.skins
            .push(json!({"joints":joints,"inverseBindMatrices":accessor}));
    }
}

// Retain changes and the end of each plateau so LINEAR interpolation holds
// constant right up to the next transition. Constant channels cost one sample.
#[derive(Default)]
struct Channel<T> {
    values: Vec<T>,
    frames: Vec<usize>,
}

impl<T: Clone + PartialEq + AsRef<[f32]>> Channel<T> {
    fn push(&mut self, frame: usize, value: T, budget: &mut usize) -> bool {
        if self.values.last() == Some(&value) {
            return true;
        }
        let plateau = self.frames.last().is_some_and(|&last| last + 1 < frame);
        let bytes = (std::mem::size_of::<T>()
            + std::mem::size_of::<usize>()
            + std::mem::size_of_val(value.as_ref()))
            * (1 + usize::from(plateau));
        let Some(left) = budget.checked_sub(bytes) else {
            return false;
        };
        *budget = left;
        if plateau {
            self.frames.push(frame - 1);
            self.values.push(self.values.last().unwrap().clone());
        }
        self.frames.push(frame);
        self.values.push(value);
        true
    }

    fn emit(
        &self,
        g: &mut Geometry,
        input: &[[f32; 1]],
        rest: &Value,
        field: &str,
        node: usize,
        samplers: &mut Vec<Value>,
        channels: &mut Vec<Value>,
    ) {
        if !changed(&self.values, rest) {
            return;
        }
        let mut times = Vec::with_capacity(self.frames.len() + 1);
        let mut values = Vec::new();
        for (&frame, value) in self.frames.iter().zip(&self.values) {
            times.push(input[frame]);
            values.extend_from_slice(value.as_ref());
        }
        if self.frames.last().copied() != Some(input.len() - 1) {
            times.push(*input.last().unwrap());
            values.extend_from_slice(self.values.last().unwrap().as_ref());
        }
        let times = g.attribute(&times, "SCALAR", true);
        let output = match field {
            "translation" | "scale" => g.attribute(values.as_chunks::<3>().0, "VEC3", false),
            "rotation" => g.attribute(values.as_chunks::<4>().0, "VEC4", false),
            _ => g.attribute(values.as_chunks::<1>().0, "SCALAR", false),
        };
        channels.push(json!({"target":{"node":node,"path":field},"sampler":samplers.len()}));
        samplers.push(json!({"input":times,"output":output,"interpolation":"LINEAR"}));
    }
}

#[derive(Default)]
struct Samples {
    translation: Channel<[f32; 3]>,
    rotation: Channel<[f32; 4]>,
    scale: Channel<[f32; 3]>,
    weights: Channel<Vec<f32>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_translations_use_constant_space() {
        let mut samples = Samples::default();
        let mut budget = 1024;
        for frame in 0..18_000 {
            assert!(samples.translation.push(frame, [0.; 3], &mut budget));
        }
        assert!(samples.translation.values.len() <= 1);
    }
}

pub(super) fn animations(
    g: &mut Geometry,
    nodes: &[Value],
    scene: &ufbx::Scene,
    ids: &HashMap<u32, usize>,
    morph_sources: &[(usize, usize)],
    file: &Path,
) -> Result<Vec<Value>> {
    let mut animations = Vec::new();
    for c in &scene.constraints {
        if c.active {
            let path = c
                .node
                .as_ref()
                .and_then(|n| ids.get(&n.element.typed_id))
                .and_then(|&i| nodes[i]["name"].as_str())
                .unwrap_or("/");
            loss(
                file,
                path,
                "constraint",
                "Using the keyed transforms. Bake the constraint in the source tool to preserve its solved motion.",
            );
        }
    }
    'stacks: for stack in &scene.anim_stacks {
        let duration = (stack.time_end - stack.time_begin) as f32;
        let empty = || json!({"name":stack.element.name.as_ref(),"channels":[],"samplers":[],"extras":{"fbx_duration":duration}});
        if stack.layers.iter().all(|layer| layer.anim_props.is_empty()) {
            animations.push(empty());
            continue;
        }
        let rate = scene.settings.frames_per_second.max(30.);
        let length = ((stack.time_end - stack.time_begin) * rate).ceil();
        if !length.is_finite() || length > 1_000_000. {
            loss(
                file,
                &stack.element.name,
                "animation",
                "Omitting an oversized animation stack. Split it into shorter takes.",
            );
            animations.push(empty());
            continue;
        }
        let bake_limit = subdivide_budget_bytes(crate::subdivision::host_budget());
        if bake_limit == 0 {
            loss(
                file,
                &stack.element.name,
                "animation",
                "Omitting an oversized animation stack. Split it into shorter takes.",
            );
            animations.push(empty());
            continue;
        }
        let baked = match ufbx::bake_anim(
            scene,
            &stack.anim,
            ufbx::BakeOpts {
                temp_allocator: allocator_opts(bake_limit),
                result_allocator: allocator_opts(bake_limit),
                ..Default::default()
            },
        ) {
            Ok(baked) => baked,
            Err(e) if e.type_ == ufbx::ErrorType::MemoryLimit => {
                loss(
                    file,
                    &stack.element.name,
                    "animation",
                    "Omitting an oversized animation stack. Split it into shorter takes.",
                );
                animations.push(empty());
                continue;
            }
            Err(e) => {
                return Err(anyhow::anyhow!(
                    "bake FBX stack {}: {e:?}",
                    stack.element.name
                ));
            }
        };
        let mut times = vec![stack.time_begin, stack.time_end];
        for n in &baked.nodes {
            times.extend(n.translation_keys.iter().map(|k| k.time));
            times.extend(n.rotation_keys.iter().map(|k| k.time));
            times.extend(n.scale_keys.iter().map(|k| k.time));
        }
        for element in &baked.elements {
            for prop in &element.props {
                times.extend(prop.keys.iter().map(|k| k.time));
            }
        }
        times.extend((0..length as usize).map(|i| stack.time_begin + i as f64 / rate));
        times.retain(|&t| t >= stack.time_begin && t <= stack.time_end);
        times.sort_by(f64::total_cmp);
        times.dedup_by(|a, b| (*a - stack.time_begin) as f32 == (*b - stack.time_begin) as f32);
        let mut samples: Vec<_> = nodes.iter().map(|_| Samples::default()).collect();
        let mut budget = 256usize << 20;
        let mut animated = vec![false; scene.nodes.len()];
        for n in &baked.nodes {
            animated[n.typed_id as usize] = true;
        }
        // Descendants can acquire local motion from inherited scale or shear.
        for n in &scene.nodes {
            if n.parent
                .as_ref()
                .is_some_and(|p| animated[p.element.typed_id as usize])
            {
                animated[n.element.typed_id as usize] = true;
            }
        }
        let mut worlds = vec![DMat4::IDENTITY; nodes.len()];
        for n in &scene.nodes {
            if let Some(&id) = ids.get(&n.element.typed_id) {
                let parent = n
                    .parent
                    .as_ref()
                    .and_then(|p| ids.get(&p.element.typed_id))
                    .map_or(DMat4::IDENTITY, |&p| worlds[p]);
                let ((s, r, t), sheared) = local(n, parent);
                worlds[id] = parent * sheared.unwrap_or_else(|| DMat4::from_scale_rotation_translation(s, r, t));
            }
        }
        let eval_limit = half_host_budget(crate::subdivision::host_budget());
        ensure!(
            eval_limit > 0,
            "evaluate FBX stack {}: host memory budget exhausted",
            stack.element.name
        );
        for (frame, &time) in times.iter().enumerate() {
            let pose = ufbx::evaluate_scene(
                scene,
                &stack.anim,
                time,
                ufbx::EvaluateOpts {
                    temp_allocator: allocator_opts(eval_limit),
                    result_allocator: allocator_opts(eval_limit),
                    ..Default::default()
                },
            )
            .map_err(|e| {
                anyhow::anyhow!("evaluate FBX stack {} at {time}: {e:?}", stack.element.name)
            })?;
            for n in &pose.nodes {
                if !animated[n.element.typed_id as usize] {
                    continue;
                }
                let Some(&id) = ids.get(&n.element.typed_id) else {
                    continue;
                };
                let parent = n
                    .parent
                    .as_ref()
                    .and_then(|p| ids.get(&p.element.typed_id))
                    .map_or(DMat4::IDENTITY, |&p| worlds[p]);
                let exact = matrix(n.node_to_world);
                let (s, r, t) = local_trs(n, parent);
                worlds[id] = parent * DMat4::from_scale_rotation_translation(s, r, t);
                let mut r = r.as_quat();
                let sample = &mut samples[id];
                if sample
                    .rotation
                    .values
                    .last()
                    .is_some_and(|q| glam::Quat::from_array(*q).dot(r) < 0.)
                {
                    r = -r;
                }

                if !worlds[id].abs_diff_eq(exact, 1e-5) {
                    loss(
                        file,
                        nodes[id]["name"].as_str().unwrap(),
                        "transform",
                        "Approximating animated shear with local TRS. Bake deformation in the source tool.",
                    );
                }
                if !(sample
                    .translation
                    .push(frame, t.as_vec3().to_array(), &mut budget)
                    && sample.rotation.push(frame, r.to_array(), &mut budget)
                    && sample
                        .scale
                        .push(frame, s.as_vec3().to_array(), &mut budget))
                {
                    loss(
                        file,
                        &stack.element.name,
                        "animation",
                        "Omitting an oversized animation stack. Split it into shorter takes.",
                    );
                    animations.push(empty());
                    continue 'stacks;
                }
            }
            for &(node, mesh) in morph_sources {
                if !samples[node]
                    .weights
                    .push(frame, weights(&pose.meshes[mesh]), &mut budget)
                {
                    loss(
                        file,
                        &stack.element.name,
                        "animation",
                        "Omitting an oversized animation stack. Split it into shorter takes.",
                    );
                    animations.push(empty());
                    continue 'stacks;
                }
            }
        }
        let input: Vec<_> = times
            .iter()
            .map(|&t| [(t - stack.time_begin) as f32])
            .collect();
        let mut channels = Vec::new();
        let mut samplers = Vec::new();
        for (id, s) in samples.iter().enumerate() {
            s.translation.emit(
                g,
                &input,
                &nodes[id]["translation"],
                "translation",
                id,
                &mut samplers,
                &mut channels,
            );
            s.rotation.emit(
                g,
                &input,
                &nodes[id]["rotation"],
                "rotation",
                id,
                &mut samplers,
                &mut channels,
            );
            s.scale.emit(
                g,
                &input,
                &nodes[id]["scale"],
                "scale",
                id,
                &mut samplers,
                &mut channels,
            );
            s.weights.emit(
                g,
                &input,
                &nodes[id]["weights"],
                "weights",
                id,
                &mut samplers,
                &mut channels,
            );
        }
        animations.push(json!({"name":stack.element.name.as_ref(),"channels":channels,"samplers":samplers,"extras":{"fbx_duration":duration}}));
    }
    Ok(animations)
}

fn changed<T: AsRef<[f32]> + PartialEq>(values: &[T], rest: &Value) -> bool {
    values.first().is_some_and(|first| {
        values.windows(2).any(|pair| pair[0] != pair[1])
            || rest.as_array().is_some_and(|v| {
                v.iter()
                    .zip(first.as_ref())
                    .any(|(a, &b)| a.as_f64().unwrap() as f32 != b)
            })
    })
}
