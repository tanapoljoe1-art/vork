//! Import rigid source hierarchies into the static writer's glTF index space.
use super::*;

pub(super) struct Prototype {
    nodes: Vec<(Value, Option<usize>)>,
}

fn rebase(index: &mut Value, base: usize) -> Result<()> {
    if !index.is_null() {
        *index = json!(base + index.as_u64().context("expected glTF resource index")? as usize);
    }
    Ok(())
}

impl Prototype {
    pub(super) fn load(w: &mut Writer, path: &Path) -> Result<Self> {
        let source = import::open_for_install(path, None, false)?;
        let doc = source.document;
        for ext in doc.extensions_used() {
            ensure!(
                matches!(
                    ext,
                    "KHR_texture_transform"
                        | "KHR_materials_sheen"
                        | "KHR_materials_unlit"
                        | "KHR_materials_emissive_strength"
                        | "KHR_materials_ior"
                        | "KHR_materials_transmission"
                        | "KHR_materials_volume"
                        | "KHR_materials_clearcoat"
                        | "KHR_materials_specular"
                ),
                "static snapshot does not support source extension {ext}"
            );
            w.optional_extensions.insert(ext.into());
        }
        w.required_extensions.extend(doc.extensions_required().map(str::to_owned));
        let data = import::buffers(&doc, path.parent(), source.blob)?;
        let json = source_document(&doc)?;
        serde_json::value_to_writer(&mut w.input_hash, &json)?;
        let views = w.views.len();
        let mut offsets = Vec::new();
        for buffer in &data {
            w.input_hash.update(&buffer.0);
            offsets.push(
                w.bin
                    .append(buffer.len(), |file| Ok(file.write_all(buffer)?))?,
            );
        }
        for view in doc.views() {
            let mut entry = json["bufferViews"][view.index()].clone();
            entry["buffer"] = 0.into();
            entry["byteOffset"] = (offsets[view.buffer().index()] + view.offset()).into();
            w.views.push(entry);
        }
        let accessors = w.accessors.len();
        for accessor in doc.accessors() {
            let mut entry = json["accessors"][accessor.index()].clone();
            for pointer in ACCESSOR_VIEWS {
                if let Some(index) = entry.pointer_mut(pointer) {
                    rebase(index, views)?;
                }
            }
            w.accessors.push(entry);
        }
        let images = w.images.len();
        for image in doc.images() {
            let mut entry = json["images"][image.index()].clone();
            if let Some(index) = entry.get_mut("bufferView") {
                rebase(index, views)?;
            } else {
                let (bytes, _) = crate::materials::encoded_image(&image, &data, path.parent())?;
                let mime = vork_std::hdr::guess_format(&bytes)?.to_mime_type();
                w.input_hash.update(&bytes);
                entry.as_object_mut().unwrap().remove("uri");
                entry["mimeType"] = mime.into();
                entry["bufferView"] = w.view(&bytes, None)?.into();
            }
            w.images.push(entry);
        }
        let samplers = w.samplers.len();
        w.samplers
            .extend(json["samplers"].as_array().into_iter().flatten().cloned());
        let textures = w.textures.len();
        for texture in doc.textures() {
            let mut entry = json["textures"][texture.index()].clone();
            rebase(&mut entry["source"], images)?;
            if let Some(index) = entry.get_mut("sampler") {
                rebase(index, samplers)?;
            }
            w.textures.push(entry);
        }
        let materials = w.materials.len();
        for material in doc.materials() {
            let mut entry = json["materials"][material.index().unwrap()].clone();
            fn textures_in(object: &mut Value, base: usize) -> Result<()> {
                if let Some(fields) = object.as_object_mut() {
                    for (name, value) in fields {
                        if name.ends_with("Texture") {
                            rebase(&mut value["index"], base)?;
                        } else if name != "extras" {
                            textures_in(value, base)?;
                        }
                    }
                }
                Ok(())
            }
            textures_in(&mut entry, textures)?;
            w.materials.push(entry);
        }
        let selected = import::SelectedNodes::new(&doc)?;
        let mut mesh_ids = BTreeMap::new();
        let mut nodes = Vec::new();
        let mut parents = Vec::new();
        for (node, depth) in selected.nodes(&doc) {
            ensure!(
                node.skin().is_none() && node.camera().is_none() && node.weights().is_none(),
                "static imported snapshot requires rigid mesh or transform nodes"
            );
            let mut entry = json["nodes"][node.index()].clone();
            entry.as_object_mut().unwrap().remove("children");
            if let Some(mesh) = node.mesh() {
                let index = match mesh_ids.entry(mesh.index()) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(slot) => {
                        let mut entry = json["meshes"][mesh.index()].clone();
                        let mut position_accessors = BTreeSet::new();
                        for primitive in mesh.primitives() {
                            ensure!(
                                import::is_triangle_primitive(&primitive)
                                    && primitive.morph_targets().len() == 0,
                                "static imported snapshot requires rigid triangle surfaces"
                            );
                            let positions = primitive
                                .get(&gltf::Semantic::Positions)
                                .context("missing POSITION")?;
                            if position_accessors.insert(positions.index()) {
                                w.vertex_count += positions.count() as u64;
                            }
                            w.triangle_count += import::triangle_count(
                                primitive.mode(),
                                primitive.indices().map_or(positions.count(), |a| a.count()),
                            )? as u64;
                            let p = &mut entry["primitives"][primitive.index()];
                            for index in p["attributes"]
                                .as_object_mut()
                                .context("missing attributes")?
                                .values_mut()
                            {
                                rebase(index, accessors)?;
                            }
                            if let Some(index) = p.get_mut("indices") {
                                rebase(index, accessors)?;
                            }
                            if let Some(index) = p.get_mut("material") {
                                rebase(index, materials)?;
                            }
                        }
                        let id = w.meshes.len();
                        w.meshes.push(entry);
                        *slot.insert(id)
                    }
                };
                entry["mesh"] = index.into();
            }
            parents.truncate(depth);
            let parent = parents.last().copied();
            parents.push(nodes.len());
            nodes.push((entry, parent));
        }
        Ok(Self { nodes })
    }

    pub(super) fn place(&self, output: &mut Vec<Value>, owner: &mut Value) -> Result<()> {
        let start = output.len();
        ensure!(
            start.saturating_add(self.nodes.len()) < MAX_EXPORT_NODE_SAMPLES as usize,
            "too many imported glTF nodes; select a smaller subtree"
        );
        for (node, parent) in &self.nodes {
            let id = output.len();
            let p = match parent {
                Some(parent) => &mut output[start + parent],
                None => &mut *owner,
            };
            if p.get("children").is_none() {
                p["children"] = json!([]);
            }
            p["children"].as_array_mut().unwrap().push(id.into());
            output.push(node.clone());
        }
        Ok(())
    }
}
