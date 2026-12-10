//! Keep the source skin, rest geometry and materials, replacing clip channels
//! with the sampled character performance on the requested grid.
use super::*;
use crate::ask::evaluation::CpuScene;
use std::collections::HashSet;

pub(super) fn bake(
    export: &Export,
    mut w: Writer,
    scene: Scene,
    base: &Path,
    root: usize,
    timing: &ExportTime,
) -> Result<Value> {
    let fps = scene.render.fps;
    let (start, end) = timing.frames.unwrap_or((0, 0));
    let animated = timing.frames.is_some();
    // Use the input capture shared with shot export so the hash covers the
    // bytes the evaluator actually read, including sidecars and clip files.
    let inputs = vork_inputs::ExportBytes::default();
    let receipt = vork_inputs::Receipt::for_export(inputs.clone());
    let scope = receipt.enter();
    let cpu = CpuScene::new(Arc::new(scene), base, Default::default(), None)?;
    w.hash_scene_buffers(&cpu.buffers);
    let owner = &cpu.nodes[root];
    let NodeKind::Asset {
        file,
        materials,
        nodes: overrides,
    } = &owner.node.kind
    else {
        unreachable!()
    };
    ensure!(
        materials.is_empty() && overrides.is_empty(),
        "export character with material or node overrides requires baking the overridden appearance"
    );
    ensure!(
        !cpu.nodes
            .iter()
            .any(|n| n.parent == Some(root) && n.embedded.is_none()),
        "export character has authored child nodes; select a character without additional children"
    );
    let asset = cpu
        .assets
        .iter()
        .position(|a| a.owner == root)
        .context("missing imported skeleton")?;
    let src = &cpu.imports[asset];
    let mut doc = source_document(&src.document)?;
    let mut offsets = Vec::new();
    for buffer in &src.buffers {
        offsets.push(w.bin.append(buffer.0.len(), |file| Ok(file.write_all(&buffer.0)?))?);
    }
    w.accessors = doc["accessors"].as_array().cloned().unwrap_or_default();
    w.views = doc["bufferViews"].as_array().cloned().unwrap_or_default();
    for view in &mut w.views {
        let buffer = view["buffer"].as_u64().context("missing buffer index")? as usize;
        view["byteOffset"] =
            json!(offsets[buffer] + view["byteOffset"].as_u64().unwrap_or(0) as usize);
        view["buffer"] = json!(0);
    }
    let source_path = base.join(file);
    let usage = import::ImageUse::ExportDependencies;
    let images = import::ImageIndices::for_document(&src.document, usage);
    for image in src.document.images().filter(|image| images.slot(image.index()).is_some()) {
        if let gltf::image::Source::Uri { uri, mime_type } = image.source() {
            let parent = source_path.parent().unwrap_or(Path::new("."));
            let sidecar;
            let embedded;
            let bytes = if let Some(path) = import::external(uri, parent)? {
                sidecar = inputs.read_regular(&path)
                    .with_context(|| format!("reading glTF image {}", path.display()))?;
                sidecar.as_ref()
            } else {
                embedded = crate::materials::encoded_image(&image, &src.buffers, Some(parent))?.0;
                embedded.as_ref()
            };
            let mime = vork_std::hdr::guess_format(bytes).ok().map(|format| format.to_mime_type())
                .or(mime_type).context("unrecognized glTF image format")?;
            let output = &mut doc["images"][image.index()];
            output.as_object_mut().unwrap().remove("uri");
            output["mimeType"] = json!(mime);
            output["bufferView"] = json!(w.view(bytes, None)?);
        }
    }
    if src.document.extensions_used().any(|name| usage.ignores_alternate(name)) {
        remap_export_images(&mut doc, &images)?;
    }
    drop(scope);
    let absolute_base = std::path::absolute(if base.as_os_str().is_empty() { Path::new(".") } else { base })?;
    let mut dependencies: Vec<_> = inputs.asset_digests().into_iter().map(|(path, digest)| {
        (path.strip_prefix(&absolute_base).unwrap_or(&path).to_owned(), digest)
    }).collect();
    dependencies.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    for (path, digest) in dependencies {
        let name = path.as_os_str().as_encoded_bytes();
        w.input_hash.update(&(name.len() as u64).to_le_bytes());
        w.input_hash.update(name);
        w.input_hash.update(digest.as_bytes());
    }
    drop(inputs);
    drop(receipt);

    let nodes = doc["nodes"].as_array_mut().context("character has no nodes")?;
    let wrapper = nodes.len();
    let mut selected = vec![(wrapper, root, true)];
    let mut roots = Vec::new();
    for index in selected_subtree(&cpu.nodes, Some(root)) {
        let node = &cpu.nodes[index];
        if let Some((id, local, _, _)) = node.embedded
            && id == asset
        {
            if node.parent == Some(root) {
                roots.push(local);
            }
            let source = src.document.nodes().nth(local).context("missing imported node")?;
            // Transform-only joints may remain in the skin. Inherited masks
            // still reach any mesh, camera or light beneath them.
            let has_payload = source.mesh().is_some() || source.camera().is_some() || source.light().is_some();
            selected.push((local, index, has_payload));
        }
    }
    nodes.push(json!({"name":owner.node.name,"children":roots}));
    // Where each joint's morph weights are written. glTF animates no node that
    // has a matrix, so a baked clip moves the morphed mesh and its associated
    // fields onto an identity child it targets.
    let mut morphs: Vec<usize> = (0..wrapper).collect();
    if animated {
        let mut names: HashSet<_> = nodes
            .iter()
            .filter_map(|n| n["name"].as_str().map(str::to_owned))
            .collect();
        for &(joint, _, _) in selected.iter().skip(1) {
            let node = src.document.nodes().nth(joint).context("missing imported node")?;
            let morphed = node.mesh()
                .is_some_and(|m| m.primitives().any(|p| p.morph_targets().len() > 0));
            if !morphed || cpu.assets[asset].exact_local(joint).is_none() {
                continue;
            }
            let carrier = nodes.len();
            let mut name = format!("{} mesh {joint}", node.name().unwrap_or(""));
            while !names.insert(name.clone()) {
                name.push('_');
            }
            let source = nodes[joint].as_object_mut().unwrap();
            let mut child = serde_json::Map::new();
            child.insert("name".into(), json!(name));
            for field in ["mesh", "skin", "weights"] {
                if let Some(value) = source.remove(field) {
                    child.insert(field.into(), value);
                }
            }
            if let Some(extensions) = source.get_mut("extensions").and_then(Value::as_object_mut)
                && let Some(instancing) = extensions.remove("EXT_mesh_gpu_instancing")
            {
                child.insert("extensions".into(), json!({"EXT_mesh_gpu_instancing":instancing}));
                if extensions.is_empty() {
                    source.remove("extensions");
                }
            }
            let children = source.entry("children").or_insert_with(|| json!([]));
            children.as_array_mut().unwrap().push(json!(carrier));
            nodes.push(Value::Object(child));
            morphs[joint] = carrier;
        }
    }
    let count = u64::from(end - start) + 1;
    ensure!(
        count * selected.len() as u64 <= MAX_EXPORT_NODE_SAMPLES,
        "shorten the export range"
    );
    let mut tracks = BTreeMap::<(usize, &str), Vec<Vec<f32>>>::new();
    for frame in start..=end {
        let request = if animated {
            vork_time::Request::Frame(frame, fps)
        } else {
            timing.first.clone()
        };
        let pose = cpu.sample(&request)?;
        let skeleton = cpu.assets[asset].scene_pose(
            &pose.samples,
            &cpu.animation,
            &pose.worlds,
            &pose.nodes[root].node,
        );
        for &(joint, index, has_payload) in &selected {
            if has_payload {
                qualify_node(&mut w, &pose.nodes, index, index == root && owner.node.audio.is_some());
            }
            let (s, r, t) = if joint == wrapper {
                let world = pose.worlds[root];
                let trs = world.to_scale_rotation_translation();
                ensure!(
                    Mat4::from_scale_rotation_translation(trs.0, trs.1, trs.2)
                        .abs_diff_eq(world, 0.00001),
                    "character placement cannot be represented as glTF TRS"
                );
                trs
            } else {
                if cpu.assets[asset].exact_local(joint).is_some() {
                    // Its source matrix (shear or a collapsed axis) is its
                    // local at every sample; channels would drop the shear.
                    // Its morph weights still play.
                    if !skeleton.weights[joint].is_empty() {
                        let carrier = morphs[joint];
                        if frame == start {
                            nodes[carrier]["weights"] = json!(skeleton.weights[joint]);
                        }
                        if animated {
                            tracks.entry((carrier, "weights")).or_default().push(skeleton.weights[joint].clone());
                        }
                    }
                    continue;
                }
                let local = &pose.nodes[index].node.transform;
                (
                    Vec3::from_array(local.scale),
                    glam::Quat::from_array(local.rotation.unwrap_or([0., 0., 0., 1.])),
                    Vec3::from_array(local.translation),
                )
            };
            let node = &mut nodes[joint];
            node.as_object_mut().unwrap().remove("matrix");
            let mut write = |path: &'static str, values: Vec<f32>| {
                if frame == start {
                    node[path] = json!(values);
                }
                if animated {
                    tracks.entry((joint, path)).or_default().push(values);
                }
            };
            write("translation", t.to_array().to_vec());
            write("rotation", r.to_array().to_vec());
            write("scale", s.to_array().to_vec());
            if joint < wrapper && !skeleton.weights[joint].is_empty() {
                write("weights", skeleton.weights[joint].clone());
            }
        }
    }
    doc["scenes"] = json!([{"nodes":[wrapper]}]);
    doc["scene"] = json!(0);
    doc.as_object_mut().unwrap().remove("animations");
    if animated {
        let times = (start..=end)
            .map(|f| vec![((f - start) as f64 / fps.as_f64()) as f32])
            .collect::<Vec<_>>();
        let mut accessor = |data: &[Vec<f32>], kind: &str, bounds: bool| -> Result<usize> {
            let i = w.floats(data, kind, bounds)?;
            let v = w.accessors[i]["bufferView"].as_u64().unwrap() as usize;
            w.views[v].as_object_mut().unwrap().remove("target");
            Ok(i)
        };
        let input = accessor(&times, "SCALAR", true)?;
        let mut channels = Vec::new();
        let mut samplers = Vec::new();
        for ((joint, path), keys) in tracks {
            let kind = match path {
                "weights" => "SCALAR",
                "rotation" => "VEC4",
                _ => "VEC3",
            };
            let output = accessor(&keys, kind, false)?;
            channels.push(json!({"sampler":samplers.len(),"target":{"node":joint,"path":path}}));
            samplers.push(json!({"input":input,"output":output,"interpolation":"LINEAR"}));
        }
        doc["animations"] = json!([{"name":"Performance","channels":channels,"samplers":samplers}]);
    }
    if animated {
        // Every frame is sampled and written as LINEAR keys; STEP and cubic
        // source motion between frames is not reconstructed.
        resampling_issue(&mut w);
        w.dispositions.push(json!({"source":"animation","disposition":"approximated","interpolation_equivalent":false,"frame_start":start,"frame_end":end,"sample_rate":fps,"clip_time_origin":0,"meaning":"solved character performance sampled at inclusive source frames; between-frame curves are not reconstructed"}));
    }
    doc["accessors"] = json!(w.accessors);
    doc["bufferViews"] = json!(w.views);
    let report = export.report(&mut w, &cpu.scene, timing, &doc, false)?;
    publish_export(
        &export.out,
        &export.out.with_extension("export.json"),
        export.out.extension().unwrap().to_str().unwrap(),
        doc,
        w.bin,
        report,
        false,
    )
}

fn remap_export_images(doc: &mut Value, images: &import::ImageIndices) -> Result<()> {
    let usage = import::ImageUse::ExportDependencies;
    if let Some(entries) = doc.get_mut("images").and_then(Value::as_array_mut) {
        let mut index = 0;
        entries.retain(|_| {
            let keep = images.slot(index).is_some();
            index += 1;
            keep
        });
    }
    let remap = |source: &mut Value| -> Result<()> {
        let index = source
            .as_u64()
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| images.slot(i))
            .context("invalid retained glTF texture image source")?;
        *source = json!(index);
        Ok(())
    };
    if let Some(thumbnail) = doc.pointer_mut("/extensions/VRMC_vrm/meta/thumbnailImage") {
        remap(thumbnail)?;
    }
    for texture in doc
        .get_mut("textures")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        if let Some(source) = texture.get_mut("source") {
            remap(source)?;
        }
        if let Some(extensions) = texture.get_mut("extensions").and_then(Value::as_object_mut) {
            extensions.retain(|name, _| !usage.ignores_alternate(name));
            if let Some(avif) = extensions.get_mut("EXT_texture_avif") {
                remap(&mut avif["source"])?;
            }
            if extensions.is_empty() {
                texture.as_object_mut().unwrap().remove("extensions");
            }
        }
    }
    for key in ["extensionsUsed", "extensionsRequired"] {
        if let Some(names) = doc.get_mut(key).and_then(Value::as_array_mut) {
            names.retain(|name| {
                !name
                    .as_str()
                    .is_some_and(|name| usage.ignores_alternate(name))
            });
            if names.is_empty() {
                doc.as_object_mut().unwrap().remove(key);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "character_tests.rs"]
mod tests;
