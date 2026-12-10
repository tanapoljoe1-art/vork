use crate::{EvalNode, animation, buffers, import, lights, programs, targets, values};
use anyhow::{Context, Result, ensure};
use glam::Mat4;
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::Arc,
};
use vork_scene::{Node, NodeKind, Scene, v2};

/// The renderer's CPU inputs, with no material installation or device resources.
pub(crate) struct CpuScene {
    pub opened: crate::footage::Opened,
    pub scene: Arc<Scene>,
    pub base: PathBuf,
    pub buffers: buffers::SceneBuffers,
    pub nodes: Vec<EvalNode>,
    pub assets: Vec<animation::Asset>,
    pub imports: Vec<Imported>,
    pub animation: animation::Plan,
    pub(super) targets: targets::Plan,
    material_keys: Vec<(String, String)>,
    pending_materials: BTreeMap<String, Vec<usize>>,
    pub(super) displacement_stages: RefCell<BTreeMap<programs::SurfaceSourceKey, bool>>,
    pub cameras: RefCell<BTreeMap<String, Arc<vork_slang::CameraProgram>>>,
    input_defaults: RefCell<BTreeMap<String, BTreeMap<String, Option<Value>>>>,
}

#[cfg(test)]
thread_local! {
    /// CPU inputs this thread decoded.
    pub(crate) static CPU_SCENES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static CPU_POSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) struct Imported {
    pub document: gltf::Document,
    pub material_slots: import::bindings::MaterialSlots,
    pub buffers: Vec<gltf::buffer::Data>,
}

pub(crate) struct Pose {
    pub nodes: Vec<EvalNode>,
    pub worlds: Vec<Mat4>,
    pub samples: animation::Samples,
    pub materials: v2::Table<v2::Material>,
    pub render: v2::Render,
}

fn flatten(input: &[Node], resources: &[Node], parent: Option<usize>, out: &mut Vec<EvalNode>,
    assets: &mut Vec<(usize, String)>) {
    for (source, resource) in input.iter().zip(resources) {
        let index = out.len();
        let world = parent.map_or(Mat4::IDENTITY, |p| out[p].world) * source.transform.matrix();
        let mut node = source.without_children();
        if let NodeKind::Light {
            shape,
            energy,
            color,
            image,
            material,
            ..
        } = &mut node.kind
        {
            energy.get_or_insert(shape.default_energy());
            color.get_or_insert(shape.default_color(image.is_some() || material.is_some()));
        }
        out.push(EvalNode {
            node,
            parent,
            world,
            dynamic: true,
            camera: None,
            embedded: None,
        });
        if let NodeKind::Asset { file, .. } = &resource.kind {
            assets.push((index, file.clone()));
        }
        flatten(&source.children, &resource.children, Some(index), out, assets);
    }
}

pub(super) fn load(path: &Path) -> Result<Scene> {
    let scene = crate::load_scene_document(path)?;
    scene.validate_content(false).map_err(|error| scene.authored_error(error))?;
    Ok(scene)
}

impl CpuScene {
    pub fn new(mut scene: Arc<Scene>, base: &Path, opened: crate::footage::Opened, resources: Option<&Scene>) -> Result<Self> {
        ensure!(
            !scene.is_canvas(),
            anyhow::anyhow!("ask: answers about a 2D canvas are not built yet")
                .context(crate::failure::FailureKind::Requires3dScene)
        );
        #[cfg(test)]
        CPU_SCENES.with(|count| count.set(count.get() + 1));
        // Keep authored fields in query answers. Only I/O uses the bound paths.
        let buffers = buffers::SceneBuffers::decode(resources.unwrap_or(&scene), base)?;
        let mut nodes = Vec::new();
        let mut files = Vec::new();
        let mut animation = {
            // Bind only the enclosing world's nodes and tracks, as render does.
            let world = scene.has_composition_parts().then(|| scene.without_compositions()).transpose()?;
            let bound_world = resources.filter(|_| world.is_some())
                .map(Scene::without_compositions).transpose()?;
            let source = world.as_deref().unwrap_or(&scene);
            let bound = bound_world.as_deref().or(resources).unwrap_or(source);
            flatten(&source.nodes, &bound.nodes, None, &mut nodes, &mut files);
            animation::seed_morph_weights(source, &mut nodes);
            animation::Plan::compile_in(bound, base, Some(&buffers.data), &opened)?
        };
        let mut assets = Vec::new();
        let mut imports = Vec::new();
        let mut cache = animation::SourceCache::new(opened.files.clone());
        for (root, file) in files {
            let NodeKind::Asset { nodes: overrides, .. } = &nodes[root].node.kind else { unreachable!() };
            let path = base.join(&file);
            if crate::splats::is_file(&path) {
                ensure!(overrides.is_empty(), "Gaussian splat assets have no imported nodes; transform the asset node instead");
                crate::splats::inspect(&path)?;
                continue;
            }
            let clips: Vec<_> = animation.clips_for_asset(&nodes[root].node.name).collect();
            let gltf = if import::usd::is_file(&path) {
                import::open_for_install(&path, Some(&opened.files), clips.iter().any(|(_, clip)| clip.file.is_none()))?
            } else {
                import::open(&path)?
            };
            let selected = import::SelectedNodes::new(&gltf.document)?;
            if buffers::subtree_placement(&nodes, root).is_some() {
                buffers::validate_subtree_asset(&nodes, root, &gltf.document, &selected)?;
            }
            let material_slots = import::bindings::MaterialSlots::new(&nodes[root].node.kind, Some(&gltf.document))?;
            let mut resolved = overrides.clone();
            import::identity::bind_node_overrides(&gltf.document, import::fbx::is_file(&path), &mut resolved)?;
            let overrides = &resolved;
            let payload = import::buffers(&gltf.document, path.parent(), gltf.blob)?;
            let asset =
                animation::Asset::cached(&gltf.document, &payload, &clips, base, &file, &mut cache)?;
            let asset = asset.register_native(
                &mut animation,
                &gltf.document,
                &nodes[root].node.name,
                assets.len(),
                overrides,
            )?.bind_rig(&gltf.document,root,&nodes[root].node)?;
            let prefix = import::identity::scene_prefix(&nodes[root].node.name, root);
            let names = import::identity::scene_names(&gltf.document, import::fbx::is_file(&path), &prefix)?;
            // Share the renderer's imported camera and light conversion, including its names and optics.
            let mut embedded = Vec::new();
            lights::import_selected(
                &gltf.document,
                &selected,
                root,
                assets.len(),
                nodes[root].world,
                &names, &Default::default(),
                overrides,
                &mut embedded,
                &mut Arc::make_mut(&mut scene).materials,
            )?;
            let mut special: HashMap<_, _> = embedded
                .into_iter()
                .map(|n| (n.embedded.unwrap().1, n))
                .collect();
            let asset_index = assets.len();
            // Evaluated indices of the current node's ancestors, one per depth.
            let mut ancestors: Vec<usize> = Vec::new();
            for (node, depth) in selected.nodes(&gltf.document) {
                ancestors.truncate(depth);
                let parent = ancestors.last().copied().unwrap_or(root);
                let index = nodes.len();
                let name = &names[node.index()];
                // The same canonical locals binding and playback read.
                let local = animation::fk::gltf_local(&node).local;
                let mut evaluated = if let Some(n) = special.remove(&node.index()) {
                    n
                } else {
                    EvalNode {
                        node: serde_json::from_value(json!({"name":name}))?,
                        parent: Some(parent),
                        world: Mat4::IDENTITY,
                        dynamic: true,
                        camera: None,
                        embedded: Some((asset_index, node.index(), root, None)),
                    }
                };
                evaluated.node.transform = local;
                evaluated.parent = Some(parent);
                evaluated.dynamic = true;
                nodes.push(evaluated);
                ancestors.push(index);
            }
            assets.push(asset);
            imports.push(Imported {
                document: gltf.document,
                material_slots,
                buffers: payload,
            });
        }
        animation.finish_asset_bindings()?;
        let material_keys = animation.material_inputs();
        let mut pending_materials = BTreeMap::<String, Vec<usize>>::new();
        let mut std_camera_layout = None;
        for (slot, (name, input)) in material_keys.iter().enumerate() {
            let material = &scene.materials[name];
            if material.implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {
                bind_openpbr_material_input(&mut animation, slot, name, input, material)?;
            } else if is_builtin_std_camera(&scene, material) {
                let layout = std_camera_layout.get_or_insert_with(std_camera_input_layout);
                bind_layout_material_input(&mut animation, slot, name, input, material, layout)?;
            } else {
                // Defer Slang input reflection for custom animated materials until a query reads them.
                animation.bind_material(&(name.clone(), input.clone()), vec![])?;
                pending_materials.entry(name.clone()).or_default().push(slot);
            }
        }
        animation.mark_nodes(&mut nodes, 0)?;
        buffers::validate_subtree_placement_tracks(&nodes, &animation)?;
        let targets = targets::Plan::compile(&mut nodes)?;
        for asset in &mut assets {asset.bind_rig_inputs(&targets);}
        Ok(Self {
            opened,
            scene,
            base: base.to_owned(),
            buffers,
            nodes,
            assets,
            imports,
            animation,
            targets,
            material_keys,
            pending_materials,
            displacement_stages: Default::default(),
            cameras: Default::default(),
            input_defaults: Default::default(),
        })
    }

    /// Bind animated custom-program inputs for the materials a query batch will
    /// read (`None` binds every remaining animated material). Built-in OpenPBR
    /// and `std/camera` inputs are bound at construction without spawning Slang.
    pub fn bind_materials(&mut self, names: Option<&std::collections::BTreeSet<String>>) -> Result<()> {
        if self.pending_materials.is_empty() {
            return Ok(());
        }
        let targets: Vec<String> = match names {
            None => self.pending_materials.keys().cloned().collect(),
            Some(requested) => requested
                .iter()
                .filter(|name| self.pending_materials.contains_key(name.as_str()))
                .cloned()
                .collect(),
        };
        let mut layouts = BTreeMap::new();
        for name in targets {
            let material = &self.scene.materials[&name];
            let source = programs::SurfaceSource::material(material);
            if let std::collections::btree_map::Entry::Vacant(entry) =
                layouts.entry(source.clone())
            {
                let compiler = source.compiler(&self.scene, &vork_slang::Compiler::discover())?;
                let (source, origin) = source.source(&self.scene, &self.base)?;
                let layout = compiler.reflect_inputs(&programs::abi(), &source, &origin)?;
                entry.insert(layout);
            }
            let layout = &layouts[&source];
            while let Some(&slot) = self.pending_materials.get(&name).and_then(|s| s.first()) {
                let (key_name, input) = &self.material_keys[slot];
                bind_layout_material_input(
                    &mut self.animation,
                    slot,
                    key_name,
                    input,
                    material,
                    layout,
                )?;
                self.pending_materials.get_mut(&name).unwrap().remove(0);
            }
            self.pending_materials.remove(&name);
        }
        Ok(())
    }

    pub fn input_defaults(&self, name: &str, material: &vork_scene::v2::Material) -> Result<BTreeMap<String, Option<Value>>> {
        let mut cache = self.input_defaults.borrow_mut();
        if !cache.contains_key(name) {
            let values = if is_builtin_std_camera(&self.scene, material) {
                std_camera_input_defaults()
            } else {
                let binding = programs::SurfaceSource::material(material);
                let compiler = binding.compiler(&self.scene, &vork_slang::Compiler::discover())?;
                let (source, origin) = binding.source(&self.scene, &self.base)?;
                compiler.input_defaults(
                    &programs::abi(),
                    &source,
                    &origin,
                )?
            };
            cache.insert(name.to_owned(), values);
        }
        Ok(cache[name].clone())
    }

    pub fn sample(&self, request: &vork_time::Request) -> Result<Pose> {
        self.sample_with_rig_misses(request, None)
    }

    pub fn sample_with_rig_misses(
        &self,
        request: &vork_time::Request,
        misses: Option<&mut animation::ik::Misses>,
    ) -> Result<Pose> {
        #[cfg(test)]
        CPU_POSES.with(|count| count.set(count.get() + 1));
        let mut samples = self.animation.samples();
        let mut values = values::sample_storage(&self.nodes);
        let mut worlds = self.nodes.iter().map(|n| n.world).collect::<Vec<_>>();
        values::sample_pose_inputs_with_rig_misses(
            &self.nodes,
            &self.assets,
            &self.animation,
            &self.targets,
            request,
            &mut samples,
            &mut values,
            &mut worlds,
            misses,
        )?;
        self.animation
            .apply_render(&mut samples, &self.scene.render);
        let mut render = samples
            .render
            .clone()
            .unwrap_or_else(|| self.scene.render.clone());
        render.camera = self.animation.start_camera(&render, request.clone());
        let mut nodes: Vec<_> = values
            .into_iter()
            .zip(&self.nodes)
            .map(|(n, original)| n.unwrap_or_else(|| original.clone()))
            .collect();
        for (asset, source) in self.assets.iter().enumerate() {
            let transforms = source.scene_locals(&samples, &self.animation,&worlds,&nodes[source.owner].node);
            for node in &mut nodes {
                if let Some((owner, local, _, _)) = node.embedded {
                    if owner == asset {
                        node.node.transform = transforms[local].clone();
                    }
                }
            }
        }
        let mut materials = self.scene.materials.clone();
        for (binding, sample) in self.animation.material_values(&samples, 0.) {
            let (name, input) = &self.material_keys[binding.parameter];
            let value = match sample {
                animation::Sample::Numeric(v) => {
                    let v = v
                        .iter()
                        .map(|&v| match binding.storage {
                            Some(vork_slang::Type::Int) => v as i32 as f32,
                            Some(vork_slang::Type::Uint) => v as u32 as f32,
                            _ => v,
                        })
                        .collect::<Vec<_>>();
                    if v.len() == 1 {
                        v2::Input::Number(v[0])
                    } else {
                        v2::Input::Vector(v)
                    }
                }
                animation::Sample::Bool(v) => v2::Input::Bool(*v),
                animation::Sample::Style(_) => unreachable!("CSS/SVG channels do not bind material inputs"),
                animation::Sample::String(v) => serde_json::from_value(json!(v.as_ref()))?,
            };
            let inputs = &mut materials.get_mut(name).unwrap().inputs;
            if let Some(v2::Input::Attribute(binding)) = inputs.get_mut(input) {
                binding.factor = match value {
                    v2::Input::Number(value) => Some(v2::Factor::Number(value)),
                    v2::Input::Vector(value) => Some(v2::Factor::Vector(value)),
                    _ => anyhow::bail!("ask: an attribute factor must be numeric"),
                };
            } else {
                inputs.insert(input.clone(), value);
            }
        }
        ensure!(
            worlds.iter().all(|m| m.is_finite()),
            "ask: sampled transform is not finite; correct the node's animation"
        );
        Ok(Pose {
            nodes,
            worlds,
            samples,
            materials,
            render,
        })
    }

    pub(super) fn node_indices<'a>(&'a self, name: &'a str) -> impl Iterator<Item = usize> + 'a {
        self.nodes
            .iter()
            .enumerate()
            .filter(move |(_, n)| n.node.name == name)
            .map(|(i, _)| i)
    }

    pub fn node(&self, name: &str) -> Result<usize> {
        let mut matches = self.node_indices(name);
        let first = matches.next();
        ensure!(
            first.is_some() && matches.next().is_none(),
            "ask: node {name:?} must name exactly one node"
        );
        Ok(first.unwrap())
    }

    pub fn sample_offset(&self, request: &vork_time::Request, offset: f32) -> Result<Pose> {
        let mut samples = self.animation.samples();
        let time = request.numeric()?;
        self.animation.sample_nodes_request(
            request,
            time,
            offset,
            &mut samples,
            &(0..self.nodes.len()).collect::<Vec<_>>(),
            &(0..self.assets.len()).collect::<Vec<_>>(),
        )?;
        let mut values = values::sample_storage(&self.nodes);
        let mut worlds = self.nodes.iter().map(|n| n.world).collect::<Vec<_>>();
        values::apply_pose_samples(
            &self.nodes,
            &self.assets,
            &self.animation,
            &self.targets,
            time + offset,
            &samples,
            &mut values,
            &mut worlds,
        )?;
        let nodes = values
            .into_iter()
            .zip(&self.nodes)
            .map(|(n, original)| n.unwrap_or_else(|| original.clone()))
            .collect();
        Ok(Pose {
            nodes,
            worlds,
            samples,
            materials: self.scene.materials.clone(),
            render: self.scene.render.clone(),
        })
    }

    pub fn under(&self, mut node: usize, root: usize) -> bool {
        loop {
            if node == root {
                return true;
            }
            match self.nodes[node].parent {
                Some(parent) => node = parent,
                None => return false,
            }
        }
    }
}

fn is_builtin_std_camera(scene: &Scene, material: &v2::Material) -> bool {
    material.program == "std/camera" && !scene.programs.contains_key("std/camera")
}

fn bind_openpbr_material_input(
    animation: &mut animation::Plan,
    slot: usize,
    name: &str,
    input: &str,
    material: &v2::Material,
) -> Result<()> {
    let p = v2::OpenPbrParam::find(input).context("unknown OpenPBR input")?;
    let default = match material.inputs.get(input) {
        Some(v2::Input::Number(v)) => animation::Sample::numeric(vec![*v]),
        Some(v2::Input::Vector(v)) => animation::Sample::numeric(v.clone()),
        Some(v2::Input::Attribute(binding)) => animation::Sample::numeric(match &binding.factor {
            Some(v2::Factor::Number(v)) => vec![*v],
            Some(v2::Factor::Vector(v)) => v.clone(),
            None => vec![
                1.;
                if matches!(p.kind, v2::OpenPbrKind::Color3 | v2::OpenPbrKind::Vector3) {
                    3
                } else {
                    1
                }
            ],
        }),
        None => animation::Sample::numeric(if p.kind == v2::OpenPbrKind::Vector3 {
            vec![0.; 3]
        } else {
            p.default.to_vec()
        }),
        _ => anyhow::bail!("ask: animated material binding {name}.{input} is not built yet"),
    };
    animation.bind_material(
        &(name.to_owned(), input.to_owned()),
        vec![animation::MaterialBinding {
            slot,
            parameter: slot,
            storage: None,
            enum_tokens: None,
            default,
            offset: 0.,
        }],
    )
}

fn bind_layout_material_input(
    animation: &mut animation::Plan,
    slot: usize,
    name: &str,
    input: &str,
    material: &v2::Material,
    layout: &vork_slang::InputLayout,
) -> Result<()> {
    let field = layout
        .fields
        .iter()
        .find(|f| f.name == *input)
        .context("unknown material input")?;
    let supplied = programs::input_values(material)?;
    let words = layout.pack(&supplied, |_, _| Ok(0))?;
    let storage = Some(field.ty);
    let enum_tokens = field.enumeration.as_ref().map(|e| {
        e.cases
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect::<Vec<_>>()
    });
    let default = if let Some(tokens) = &enum_tokens {
        animation::Sample::String(tokens[words[field.offset] as usize].clone().into())
    } else if field.ty == vork_slang::Type::Bool {
        animation::Sample::Bool(words[field.offset] != 0)
    } else {
        animation::Sample::Numeric(
            words[field.offset..field.offset + field.ty.words()]
                .iter()
                .map(|&w| match field.ty {
                    vork_slang::Type::Int => w as i32 as f32,
                    vork_slang::Type::Uint => w as f32,
                    _ => f32::from_bits(w),
                })
                .collect(),
        )
    };
    animation.bind_material(
        &(name.to_owned(), input.to_owned()),
        vec![animation::MaterialBinding {
            slot,
            parameter: slot,
            storage,
            enum_tokens,
            default,
            offset: 0.,
        }],
    )
}

/// Static input layout matching `libraries/std/camera.slang` (`Inputs`) so
/// animated `std/camera` inputs bind in `CpuScene` without spawning `slangc`.
fn std_camera_input_layout() -> vork_slang::InputLayout {
    use vork_slang::{InputEnum, InputField, InputLayout, Type};
    let mut fields = Vec::new();
    let mut offset = 1; // 1 supplied-input mask word for 15 fields
    let mut push = |name: &str, ty: Type, enumeration: Option<InputEnum>| {
        fields.push(InputField {
            enumeration,
            range: None,
            name: name.into(),
            ty,
            offset,
        });
        offset += ty.words();
    };
    push(
        "projection",
        Type::Int,
        Some(InputEnum {
            ty: "CameraProjection".into(),
            cases: vec!["Persp".into(), "Ortho".into()],
        }),
    );
    push(
        "fit",
        Type::Int,
        Some(InputEnum {
            ty: "SensorFit".into(),
            cases: vec!["Auto".into(), "Horizontal".into(), "Vertical".into()],
        }),
    );
    push("lens", Type::Float, None);
    push("sensor_width", Type::Float, None);
    push("sensor_height", Type::Float, None);
    push("ortho_scale", Type::Float, None);
    push("shift", Type::Vector(2), None);
    push("clip_start", Type::Float, None);
    push("clip_end", Type::Float, None);
    push("use_dof", Type::Bool, None);
    push("focus_distance", Type::Float, None);
    push("aperture_fstop", Type::Float, None);
    push("aperture_blades", Type::Uint, None);
    push("aperture_rotation", Type::Float, None);
    push("aperture_ratio", Type::Float, None);
    InputLayout {
        fields,
        words: offset,
    }
}

/// Static defaults matching `libraries/std/camera.slang` (`Inputs`) so `ask {view: camera}`
/// does not spawn `slangc` on the first interactive orbit of every scene.
fn std_camera_input_defaults() -> BTreeMap<String, Option<Value>> {
    use serde_json::json;
    BTreeMap::from([
        ("aperture_blades".into(), Some(json!(0u32))),
        ("aperture_fstop".into(), Some(json!(f64::from(2.8f32)))),
        ("aperture_ratio".into(), Some(json!(1.0f64))),
        ("aperture_rotation".into(), Some(json!(0.0f64))),
        ("clip_end".into(), Some(json!(1000.0f64))),
        ("clip_start".into(), Some(json!(f64::from(0.1f32)))),
        ("fit".into(), Some(json!("auto"))),
        ("focus_distance".into(), Some(json!(10.0f32))),
        ("lens".into(), Some(json!(50.0f32))),
        ("ortho_scale".into(), Some(json!(6.0f32))),
        ("projection".into(), Some(json!("persp"))),
        ("sensor_height".into(), Some(json!(24.0f32))),
        ("sensor_width".into(), Some(json!(36.0f32))),
        ("shift".into(), Some(json!([0.0f32, 0.0f32]))),
        ("use_dof".into(), Some(json!(false))),
    ])
}

#[cfg(test)]
#[test]
#[ignore = "requires pinned Slang"]
fn std_camera_defaults_match_slang() -> Result<()> {
    let source = vork_slang::module_source("std/camera").context("bundled std/camera")?;
    let compiler = vork_slang::Compiler::discover();
    let reflected = compiler.input_defaults(
        &programs::abi(),
        source,
        Path::new("std/camera.slang"),
    )?;
    assert_eq!(std_camera_input_defaults(), reflected);
    let reflected_layout = compiler.reflect_inputs(
        &programs::abi(),
        source,
        Path::new("std/camera.slang"),
    )?;
    let static_layout = std_camera_input_layout();
    assert_eq!(static_layout.words, reflected_layout.words);
    assert_eq!(static_layout.fields.len(), reflected_layout.fields.len());
    for (actual, expected) in static_layout.fields.iter().zip(&reflected_layout.fields) {
        assert_eq!(actual.name, expected.name);
        assert_eq!(actual.ty, expected.ty);
        assert_eq!(actual.offset, expected.offset);
        assert_eq!(
            actual.enumeration.as_ref().map(|e| (&e.ty, &e.cases)),
            expected.enumeration.as_ref().map(|e| (&e.ty, &e.cases)),
        );
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn camera_view_skips_slang_for_animated_std_camera_and_unrelated_custom_materials() -> Result<()> {
    let scene = Scene::from_json(&serde_json::to_vec(&json!({
        "version": 2,
        "render": {"resolution": [160, 90], "duration": 2},
        "programs": {
            "broken_custom": {"source": "this is not valid slang;"}
        },
        "materials": {
            "cam_mat": {"program": "std/camera", "inputs": {"lens": 35.0, "focus_distance": 2.0, "use_dof": false, "fit": "auto", "aperture_blades": 0}},
            "surface_mat": {"program": "broken_custom", "inputs": {"amount": 0.25}}
        },
        "nodes": [
            {"type": "camera", "name": "cam", "translation": [0, 1, 5], "target": [0, 0, 0], "material": "cam_mat"}
        ],
        "animation": [
            {"tracks": [
                {"path": ["materials", "cam_mat", "inputs", "lens"], "keys": [[0, 35.0], [1, 85.0]]},
                {"path": ["materials", "cam_mat", "inputs", "focus_distance"], "keys": [[0, 2.0], [1, 10.0]]},
                {"path": ["materials", "cam_mat", "inputs", "use_dof"], "keys": [[0, false], [1, true]]},
                {"path": ["materials", "cam_mat", "inputs", "fit"], "keys": [[0, "auto"], [1, "vertical"]]},
                {"path": ["materials", "cam_mat", "inputs", "aperture_blades"], "keys": [[0, 0], [1, 6]]},
                {"path": ["materials", "surface_mat", "inputs", "amount"], "keys": [[0, 0.25], [1, 1.0]]}
            ]}
        ]
    }))?)?;
    let reader = super::Reader::new(Arc::new(scene), Path::new("."), Default::default(), None);
    let answers = reader.ask(&json!([{"view": "camera", "at": [0, 0.5, 1]}]), None)?;
    let views = answers[0].as_array().context("expected list of camera views")?;
    assert_eq!(views.len(), 3);
    assert!((views[0]["lens"].as_f64().unwrap() - 35.0).abs() < 1e-4);
    assert!((views[1]["lens"].as_f64().unwrap() - 60.0).abs() < 1e-4);
    assert!((views[2]["lens"].as_f64().unwrap() - 85.0).abs() < 1e-4);
    assert!((views[1]["focus_distance"].as_f64().unwrap() - 6.0).abs() < 1e-4);
    assert_eq!(views[0]["use_dof"], json!(false));
    assert_eq!(views[2]["use_dof"], json!(true));
    assert_eq!(views[0]["fit"], json!("auto"));
    assert_eq!(views[2]["fit"], json!("vertical"));
    assert_eq!(views[2]["aperture_blades"], json!(6.0));
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires pinned Slang"]
fn lazy_custom_material_binding_answers_later_field_reads_on_same_reader() -> Result<()> {
    let scene = Scene::from_json(&serde_json::to_vec(&json!({
        "version": 2,
        "render": {"resolution": [160, 90], "duration": 1},
        "programs": {
            "paint": {"source": "struct Inputs { float amount = 0.1; }; Closure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = float3(i.amount); return c; }"}
        },
        "materials": {
            "surface_mat": {"program": "paint", "inputs": {"amount": 0.2}}
        },
        "nodes": [
            {"type": "camera", "name": "cam", "translation": [0, 1, 5], "target": [0, 0, 0]}
        ],
        "animation": [
            {"tracks": [
                {"path": ["materials", "surface_mat", "inputs", "amount"], "keys": [[0, 0.2], [1, 0.8]]}
            ]}
        ]
    }))?)?;
    let reader = super::Reader::new(Arc::new(scene), Path::new("."), Default::default(), None);
    let view = reader.ask(&json!([{"view": "camera", "at": 0.5}]), None)?;
    assert_eq!(view[0]["lens"], json!(50.0));
    let amount = reader.ask(&json!([{"field": "materials.surface_mat.inputs.amount", "at": [0, 0.5, 1]}]), None)?;
    let values = amount[0].as_array().context("expected animated samples")?;
    assert!((values[0].as_f64().unwrap() - 0.2).abs() < 1e-4);
    assert!((values[1].as_f64().unwrap() - 0.5).abs() < 1e-4);
    assert!((values[2].as_f64().unwrap() - 0.8).abs() < 1e-4);
    Ok(())
}

#[cfg(test)]
#[path = "evaluation_rig_tests.rs"]
mod rig_tests;
