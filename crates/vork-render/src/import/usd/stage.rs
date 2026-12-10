use super::*;
use crate::import::geometry::Geometry;
use glam::{DMat4, DVec3};
use mesh::{MeshInput, Meshes};
use std::{collections::HashSet, rc::Rc};
use visibility::Visibility;

struct Prim {
    kind: String,
    local: DMat4,
    reset: bool,
    visibility: Rc<Visibility>,
    draw_purpose: bool,
    parent: Option<usize>,
    children: Vec<usize>,
}

pub(super) struct Lowering<'a> {
    pub(super) input: MeshInput<'a>,
    simulated_visuals: Option<&'a crate::import::SimulatedVisuals>,
    prims: Vec<Prim>,
    pub(super) geometry: Geometry,
    meshes: Meshes,
    pub(super) motion: motion::Motion,
    pub(super) nodes: Vec<Value>,
    roots: Vec<usize>,
    materials: HashMap<String, usize>,
    shading: shading::Shading,
    poses: HashMap<usize, Pose>,
    gates: HashMap<(usize, Option<usize>), Gate>,
    inherited: HashMap<(usize, Option<usize>), Rc<Visibility>>,
    expanded_nodes: usize,
    expanded_path_bytes: usize,
    /// Joint nodes by Skeleton occurrence path.
    pub(super) skeletons: HashMap<String, skel::Skeleton>,
    pub(super) skins: Vec<skel::Skin>,
}

// Bound both output rows and names. Long prototype chains can exhaust memory
// through repeated path prefixes even when each instancer has one placement.
const MAX_EXPANDED_DEPTH: usize = 128;
const MAX_EXPANDED_NODES: usize = 100_000;
const MAX_EXPANDED_PATH_BYTES: usize = 32 * 1024 * 1024;
const MAX_PLACEMENT_SAMPLES: usize = 1_000_000;

struct Scatter {
    prototypes: Vec<Option<usize>>,
    placements: Vec<vork_usd::Placement>,
    keys: Option<scatter::Keys>,
    poses: HashMap<usize, (Pose, Option<motion::Track>)>,
}

#[derive(Clone)]
struct Pose {
    node: Value,
    tracks: Vec<motion::Track>,
}

impl Pose {
    fn new(matrix: DMat4) -> Self {
        let mut node = json!({"matrix":matrix.to_cols_array()});
        motion::singular_pose(matrix, &mut node);
        Self {
            node,
            tracks: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct Gate {
    drawable: bool,
    visible: bool,
    track: Option<motion::Track>,
}

enum Visit {
    Scatter {
        prim: usize,
        path: Rc<str>,
        node: Option<usize>,
    },
    EndScatter(usize),
    Placement {
        prim: usize,
        ordinal: usize,
        parent: Option<usize>,
        path: Rc<str>,
    },
    Prototype {
        prim: usize,
        path: Rc<str>,
        parent: usize,
        root: usize,
        source_root: usize,
    },
}

enum InstanceNode {
    Placement {
        prim: usize,
        ordinal: usize,
        parent: Option<usize>,
        path: Rc<str>,
    },
    Prototype {
        prim: usize,
        path: Rc<str>,
        parent: usize,
        source_root: usize,
    },
}

fn expansion_limit(file: &Path, path: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "{} {path}: point instancer expansion limit exceeded ({MAX_EXPANDED_NODES} placements and prototype nodes, {MAX_EXPANDED_DEPTH} path segments or {MAX_EXPANDED_PATH_BYTES} path bytes). Reduce nested placement counts or split the asset.",
        file.display()
    )
}

impl Lowering<'_> {
    pub(super) fn push(&mut self, node: Value, parent: Option<usize>) -> usize {
        let index = self.nodes.len();
        self.nodes.push(node);
        if let Some(parent) = parent {
            let children = &mut self.nodes[parent]["children"];
            if children.is_null() {
                *children = json!([]);
            }
            children.as_array_mut().unwrap().push(json!(index));
        } else {
            self.roots.push(index);
        }
        index
    }

    fn prim(
        &mut self,
        prim: usize,
        path: &str,
        parent: Option<usize>,
        draw: bool,
        scope: Option<usize>,
    ) -> Result<usize> {
        let Gate {
            drawable,
            visible,
            track,
        } = if draw {
            self.prim_gate(prim, scope)
        } else {
            Gate {
                drawable: false,
                visible: false,
                track: None,
            }
        };
        let Pose {
            mut node,
            mut tracks,
        } = self.prim_pose(prim, path, scope.is_some());
        node["name"] = json!(path);
        node["extras"] = json!({"usd_path":path});
        let source = &self.prims[prim];
        let skeleton = source.kind == "Skeleton";
        let mut skinned = None;
        if drawable && source.draw_purpose && (source.kind == "Mesh" || gprim::supported(&source.kind)) {
            let subsets = source
                .children
                .iter()
                .copied()
                .filter(|&id| {
                    let stage = &self.input.scene.stage;
                    self.prims[id].kind == "GeomSubset"
                        && stage.token(id, c"elementType").as_deref() == Some("face")
                        && stage.token(id, c"familyName").as_deref() == Some("materialBind")
                })
                .collect::<Vec<_>>();
            let skinning = if source.kind == "Mesh" {
                self.skinning(prim, path)
            } else {
                // OpenUSD deforms an intrinsic shape rigidly by its joints.
                if !matches!(self.input.scene.stage.skinning(prim), Ok(None)) {
                    loss(
                        self.input.file,
                        path,
                        "skel:skeleton",
                        "Showing the rest pose: skinning an intrinsic shape is not imported. Convert it to a Mesh to skin it.",
                    );
                }
                None
            };
            if let Some(bound) = self
                .meshes
                .bind(
                    &self.input,
                    prim,
                    &source.kind,
                    &mut self.geometry,
                    &self.materials,
                    &mut self.shading,
                    &subsets,
                    skinning.as_ref(),
                    self.simulated_visuals.is_some_and(|visuals| visuals.contains_key(path)),
                )
                .with_context(|| format!("{} {path}", self.input.file.display()))?
            {
                node["mesh"] = json!(bound.mesh);
                tracks.extend(bound.weights);
                skinned = skinning.map(|skinning| (skinning, bound));
            }
        }
        let parent = if let Some(track) = track {
            Some(self.visibility_gate(path, parent, visible, track))
        } else {
            parent
        };
        let index = self.push(node, parent);
        if let Some((skinning, bound)) = skinned {
            tracks.extend(self.skin_occurrence(index, prim, path, scope, &skinning, &bound)?);
        }
        for track in tracks {
            self.motion.attach(index, track);
        }
        if skeleton {
            self.skeleton(prim, path, index)?;
        }
        Ok(index)
    }

    fn prim_pose(&mut self, prim: usize, path: &str, prototype: bool) -> Pose {
        if let Some(pose) = self.poses.get(&prim) {
            return pose.clone();
        }
        let local = self.prims[prim].local;
        let mut pose = Pose::new(local);
        if self.input.animate {
            match motion::transform(
                &self.input.scene.stage,
                prim,
                self.input.time,
                self.input.rate,
                self.input.conversion,
                local,
                &mut self.geometry,
                &mut pose.node,
            ) {
                Ok(Some(tracks)) => pose.tracks = tracks,
                _ => loss(
                    self.input.file,
                    path,
                    "xformOpOrder",
                    "Showing the stage-start transform. The evaluated transform could not be represented by an asset clip.",
                ),
            }
            if prototype {
                self.poses.insert(prim, pose.clone());
            }
        }
        pose
    }

    fn prim_gate(&mut self, prim: usize, scope: Option<usize>) -> Gate {
        let source = &self.prims[prim];
        let key = (prim, scope.filter(|_| source.reset));
        if let Some(&gate) = self.gates.get(&key) {
            return gate;
        }
        let inherited = source.reset.then(|| self.inherited_visibility(prim, scope));
        let visibility = inherited.as_deref().unwrap_or(self.prims[prim].visibility.as_ref());
        let gate = Gate {
            drawable: visibility.drawable(),
            visible: visibility.start,
            track: visibility.track(&mut self.geometry),
        };
        if scope.is_some() || gate.track.is_some() {
            self.gates.insert(key, gate);
        }
        gate
    }

    fn visibility_gate(
        &mut self,
        path: &str,
        parent: Option<usize>,
        visible: bool,
        track: motion::Track,
    ) -> usize {
        let scale = [f32::from(visible); 3];
        // Dense scene names include the gate. USD source overrides still target
        // the authored node, which owns the usd_path metadata.
        let gate = self.push(
            json!({"name":format!("{path}/#visibility"),"scale":scale}),
            parent,
        );
        self.motion.attach(gate, track);
        gate
    }

    fn drawable(&mut self, prim: usize, scope: Option<usize>) -> bool {
        let source = &self.prims[prim];
        if source.reset {
            self.inherited_visibility(prim, scope).drawable()
        } else {
            source.visibility.drawable()
        }
    }

    fn inherited_visibility(&mut self, mut prim: usize, scope: Option<usize>) -> Rc<Visibility> {
        let mut pending = Vec::new();
        let mut inherited = loop {
            if let Some(visibility) = self.inherited.get(&(prim, scope)) {
                break Rc::clone(visibility);
            }
            let source = &self.prims[prim];
            let parent = source.parent.filter(|_| Some(prim) != scope);
            let Some(parent) = parent else {
                let visibility = Rc::clone(&source.visibility);
                self.inherited.insert((prim, scope), Rc::clone(&visibility));
                break visibility;
            };
            pending.push(prim);
            prim = parent;
        };
        for prim in pending.into_iter().rev() {
            let local = &self.prims[prim].visibility;
            inherited = match (local.constant(), inherited.constant()) {
                (Some(false), _) | (_, Some(true)) => Rc::clone(local),
                (Some(true), _) | (_, Some(false)) => inherited,
                _ => Rc::new(local.inherited(&inherited)),
            };
            self.inherited.insert((prim, scope), Rc::clone(&inherited));
        }
        inherited
    }

    fn scatter_data(
        &self,
        prim: usize,
        path: &str,
        sample_budget: &mut usize,
    ) -> Result<Option<Scatter>> {
        let scene = self.input.scene;
        let stage = &scene.stage;
        let prototypes = (0..)
            .map_while(|i| stage.target(prim, c"prototypes", i))
            .map(|path| scene.ids.get(&path).copied())
            .collect::<Vec<_>>();
        let count = stage.placement_count(prim).unwrap_or(0);
        if count > MAX_EXPANDED_NODES {
            return Err(expansion_limit(self.input.file, path));
        }
        ensure!(
            count <= *sample_budget,
            "{} {path}: point instancer placement sampling limit exceeded",
            self.input.file.display()
        );
        *sample_budget -= count;
        let placements = match stage.placements(prim) {
            Ok(placements) => placements,
            Err(_) => {
                loss(
                    self.input.file,
                    path,
                    "prototypes",
                    "Skipping the invalid point instancer. Check its prototype indices and placement arrays.",
                );
                return Ok(None);
            }
        };
        let keys = if self.input.animate {
            if !placements.is_empty()
                && [c"velocities", c"angularVelocities", c"accelerations"]
                    .into_iter()
                    .any(|field| stage.authored(prim, field))
            {
                loss(
                    self.input.file,
                    path,
                    "velocities",
                    "Instancer motion is evaluated at authored keys and interpolated between them. Bake additional keys for velocity-driven motion.",
                );
            }
            match scatter::keys(
                stage,
                prim,
                self.input.time,
                self.input.rate,
                &placements,
                *sample_budget,
            ) {
                Ok(keys) => {
                    if let Some(keys) = &keys {
                        *sample_budget -= keys.placements.len() * count;
                    }
                    keys
                }
                Err(error) => {
                    loss(
                        self.input.file,
                        path,
                        "positions",
                        &format!(
                            "Showing stage-start placements ({error:#}). Bake this instancer to stable instances."
                        ),
                    );
                    None
                }
            }
        } else {
            None
        };
        Ok(Some(Scatter {
            prototypes,
            placements,
            keys,
            poses: HashMap::new(),
        }))
    }

    fn scatter(&mut self, prim: usize, path: &str, parent: usize) -> Result<()> {
        // Plan the expansion before allocating geometry, accessor data or
        // JSON nodes. Repeated occurrences share placement samples and mesh
        // storage, and the work stack never uses the Rust call stack.
        let mut stack = vec![Visit::Scatter {
            prim,
            path: path.into(),
            node: None,
        }];
        let mut active = HashSet::new();
        let mut data = HashMap::<usize, Option<Scatter>>::new();
        let mut plan = Vec::new();
        let mut path_bytes = self.expanded_path_bytes;
        let mut sample_budget = MAX_PLACEMENT_SAMPLES;
        // Each Skeleton occurrence adds its joints as nodes beneath it.
        let mut joint_nodes = 0;
        let mut joint_names = HashMap::<usize, (usize, usize)>::new();
        while let Some(visit) = stack.pop() {
            let row = match visit {
                Visit::Scatter { prim, path, node } => {
                    if !active.insert(prim) {
                        loss(
                            self.input.file,
                            &path,
                            "prototypes",
                            "Skipping the recursive point instancer prototype.",
                        );
                        continue;
                    }
                    if let std::collections::hash_map::Entry::Vacant(entry) = data.entry(prim) {
                        entry.insert(self.scatter_data(prim, &path, &mut sample_budget)?);
                    }
                    stack.push(Visit::EndScatter(prim));
                    if let Some(scatter) = &data[&prim] {
                        let mut ids = HashSet::new();
                        let mut pending = Vec::new();
                        for (ordinal, placement) in scatter.placements.iter().enumerate() {
                            if placement.visible == 0
                                && scatter.keys.as_ref().is_none_or(|keys| {
                                    keys.placements.iter().all(|key| key[ordinal].visible == 0)
                                })
                            {
                                continue;
                            }
                            if scatter.prototype(ordinal).is_none() {
                                loss(
                                    self.input.file,
                                    &path,
                                    "prototypes",
                                    "Skipping a placement whose prototype is missing.",
                                );
                                continue;
                            }
                            let id = placement.id;
                            let name: Rc<str> = if ids.insert(id) {
                                format!("{path}/#{id}").into()
                            } else {
                                format!("{path}/#{id}:{ordinal}").into()
                            };
                            account_path(self.input.file, &path, &mut path_bytes, name.len())?;
                            pending.push(Visit::Placement {
                                prim,
                                ordinal,
                                parent: node,
                                path: name,
                            });
                        }
                        if self.expanded_nodes + plan.len() + joint_nodes + stack.len() + pending.len()
                            > MAX_EXPANDED_NODES
                        {
                            return Err(expansion_limit(self.input.file, &path));
                        }
                        stack.extend(pending.into_iter().rev());
                    }
                    continue;
                }
                Visit::EndScatter(prim) => {
                    active.remove(&prim);
                    continue;
                }
                Visit::Placement {
                    prim,
                    ordinal,
                    parent,
                    path,
                } => {
                    let prototype = data[&prim].as_ref().unwrap().prototype(ordinal).unwrap();
                    let name = self.input.scene.paths[prototype]
                        .rsplit('/')
                        .next()
                        .unwrap();
                    account_path(
                        self.input.file,
                        &path,
                        &mut path_bytes,
                        path.len() + name.len() + 1,
                    )?;
                    stack.push(Visit::Prototype {
                        prim: prototype,
                        path: format!("{path}/{name}").into(),
                        parent: plan.len(),
                        root: plan.len(),
                        source_root: prototype,
                    });
                    InstanceNode::Placement {
                        prim,
                        ordinal,
                        parent,
                        path,
                    }
                }
                Visit::Prototype {
                    prim,
                    path,
                    parent,
                    root,
                    source_root,
                } => {
                    if !self.drawable(prim, Some(source_root))
                        || matches!(self.prims[prim].kind.as_str(), "GeomSubset" | "Material" | "Shader")
                    {
                        continue;
                    }
                    let source = &self.prims[prim];
                    if source.kind == "Skeleton" {
                        let (joints, names) =
                            *joint_names.entry(prim).or_insert_with(|| self.joint_names(prim));
                        let bytes = joints.saturating_mul(path.len()).saturating_add(names);
                        account_path(self.input.file, &path, &mut path_bytes, bytes)?;
                        joint_nodes += joints;
                    }
                    let parent = if source.reset { root } else { parent };
                    let node = plan.len();
                    if source.kind == "PointInstancer" {
                        if source.draw_purpose {
                            stack.push(Visit::Scatter {
                                prim,
                                path: path.clone(),
                                node: Some(node),
                            });
                        }
                    } else {
                        for &child in source.children.iter().rev() {
                            let name = self.input.scene.paths[child].rsplit('/').next().unwrap();
                            account_path(
                                self.input.file,
                                &path,
                                &mut path_bytes,
                                path.len() + name.len() + 1,
                            )?;
                            stack.push(Visit::Prototype {
                                prim: child,
                                path: format!("{path}/{name}").into(),
                                parent: node,
                                root,
                                source_root,
                            });
                        }
                    }
                    InstanceNode::Prototype {
                        prim,
                        path,
                        parent,
                        source_root,
                    }
                }
            };
            let name = match &row {
                InstanceNode::Placement { path, .. } | InstanceNode::Prototype { path, .. } => path,
            };
            if self.expanded_nodes + plan.len() + joint_nodes + stack.len() >= MAX_EXPANDED_NODES
                || name.bytes().filter(|&b| b == b'/').count() > MAX_EXPANDED_DEPTH
            {
                return Err(expansion_limit(self.input.file, name));
            }
            plan.push(row);
        }
        self.expanded_nodes += plan.len() + joint_nodes;
        self.expanded_path_bytes = path_bytes;
        let mut nodes = Vec::with_capacity(plan.len());
        for row in plan {
            let node = match row {
                InstanceNode::Placement {
                    prim,
                    ordinal,
                    parent: placement_parent,
                    path,
                } => self.placement(
                    data.get_mut(&prim).unwrap().as_mut().unwrap(),
                    ordinal,
                    &path,
                    placement_parent.map_or(parent, |i| nodes[i]),
                )?,
                InstanceNode::Prototype {
                    prim,
                    path,
                    parent,
                    source_root,
                } => self.prim(prim, &path, Some(nodes[parent]), true, Some(source_root))?,
            };
            nodes.push(node);
        }
        Ok(())
    }

    fn placement(
        &mut self,
        scatter: &mut Scatter,
        ordinal: usize,
        path: &str,
        parent: usize,
    ) -> Result<usize> {
        let (pose, gate) = if let Some(prepared) = scatter.poses.get(&ordinal) {
            prepared.clone()
        } else {
            let prepared = self.placement_pose(scatter, ordinal, path)?;
            if scatter.keys.is_some() {
                scatter.poses.insert(ordinal, prepared.clone());
            }
            prepared
        };
        let Pose { mut node, tracks } = pose;
        node["name"] = json!(path);
        node["extras"] = json!({"usd_path":path});
        let instance = self.push(node, Some(parent));
        for track in tracks {
            self.motion.attach(instance, track);
        }
        Ok(if let Some(track) = gate {
            let path = format!("{path}/#visibility");
            let scale = [f32::from(scatter.placements[ordinal].visible != 0); 3];
            let gate = self.push(
                json!({"name":path,"scale":scale,"extras":{"usd_path":path}}),
                Some(instance),
            );
            self.motion.attach(gate, track);
            gate
        } else {
            instance
        })
    }

    fn placement_pose(
        &mut self,
        scatter: &Scatter,
        ordinal: usize,
        path: &str,
    ) -> Result<(Pose, Option<motion::Track>)> {
        let basis = self.input.conversion;
        let inverse = basis.inverse();
        let matrix = |placement: &vork_usd::Placement| {
            basis * DMat4::from_cols_array(&placement.matrix) * inverse
        };
        let placement = &scatter.placements[ordinal];
        let visible = placement.visible != 0;
        let transform = matrix(placement);
        let mut pose = Pose::new(transform);
        let mut gate = None;
        if let Some(keys) = &scatter.keys {
            let matrices = keys
                .placements
                .iter()
                .map(|sample| matrix(&sample[ordinal]))
                .collect();
            match motion::transform_keys(
                transform,
                matrices,
                &keys.times,
                &mut self.geometry,
                &mut pose.node,
            )? {
                Some(sampled) => pose.tracks = sampled,
                None => loss(
                    self.input.file,
                    path,
                    "positions",
                    "Showing the stage-start instance transform. Bake this animated affine transform.",
                ),
            }
            let visibility = keys
                .placements
                .iter()
                .map(|key| [f32::from(key[ordinal].visible != 0); 3])
                .collect::<Vec<_>>();
            if visibility.iter().any(|key| (key[0] != 0.) != visible) {
                gate = Some(
                    motion::Track::new(
                        &mut self.geometry,
                        &keys.times,
                        &visibility,
                        "VEC3",
                        "scale",
                    )
                    .held(),
                );
            }
        }
        Ok((pose, gate))
    }
}

impl Scatter {
    fn prototype(&self, ordinal: usize) -> Option<usize> {
        let index = usize::try_from(self.placements[ordinal].prototype).ok()?;
        self.prototypes.get(index).copied().flatten()
    }
}

fn account_path(file: &Path, path: &str, total: &mut usize, bytes: usize) -> Result<()> {
    *total = total
        .checked_add(bytes)
        .filter(|&n| n <= MAX_EXPANDED_PATH_BYTES)
        .with_context(|| expansion_limit(file, path))?;
    Ok(())
}

pub(super) fn lower(
    scene: &Scene,
    file: &Path,
    animate: bool,
    simulated_visuals: Option<&crate::import::SimulatedVisuals>,
) -> Result<gltf::Gltf> {
    let stage = &scene.stage;
    let intent = scene.physics(|path, field, msg| super::loss(file, path, field, msg))?;
    let units = stage.units()?;
    let mut basis = DMat4::from_scale(DVec3::splat(units.meters));
    if units.z_up != 0 {
        basis = DMat4::from_rotation_x(-std::f64::consts::FRAC_PI_2) * basis;
    }
    let inverse = basis.inverse();
    let time = stage.start_time();
    ensure!(time.is_finite(), "invalid USD stage start time");
    stage.set_time(time);
    let mut prims = Vec::new();
    let mut shading = super::shading::Shading::default();
    let mut materials = HashMap::new();
    for (i, path) in scene.paths.iter().enumerate() {
        let kind = stage.prim_type(i).unwrap_or_default();
        if kind == "Material" {
            materials.insert(path.clone(), shading.material(scene, i, file)?);
        }
        let parent = path
            .rsplit_once('/')
            .and_then(|(p, _)| scene.ids.get(p))
            .copied();
        let (local, reset) = stage.local(i)?;
        let purpose = stage.purpose(i);
        prims.push(Prim {
            kind,
            parent,
            local: basis * local * inverse,
            reset,
            visibility: Rc::new(if purpose.is_some() {
                Visibility::read(stage, i, time, units.rate, animate).unwrap_or_else(|error| {
                    loss(file, path, "visibility", &format!(
                        "Showing stage-start visibility ({error:#}). Bake the clip at representable times."
                    ));
                    Visibility::at_start(stage, i)
                })
            } else {
                Visibility::inherited_default()
            }),
            draw_purpose: !matches!(purpose.as_deref(), Some("guide" | "proxy")),
            children: Vec::new(),
        });
    }
    for i in 0..prims.len() {
        if let Some(parent) = prims[i].parent {
            prims[parent].children.push(i);
        }
    }
    let mut lower = Lowering {
        input: MeshInput {
            scene,
            file,
            conversion: basis,
            time,
            rate: units.rate,
            animate,
        },
        simulated_visuals,
        prims,
        materials,
        shading,
        poses: HashMap::new(),
        gates: HashMap::new(),
        inherited: HashMap::new(),
        geometry: Geometry::default(),
        meshes: Meshes::default(),
        motion: motion::Motion::default(),
        nodes: Vec::new(),
        roots: Vec::new(),
        expanded_nodes: 0,
        expanded_path_bytes: 0,
        skeletons: HashMap::new(),
        skins: Vec::new(),
    };
    let mut locations = Vec::<Option<usize>>::new();
    let mut hidden = Vec::new();
    for (i, path) in scene.paths.iter().take(stage.primary_count()).enumerate() {
        let parent = lower.prims[i].parent;
        let invisible = parent.is_some_and(|p| hidden[p]) || !lower.drawable(i, None);
        let source = &lower.prims[i];
        hidden.push(invisible);
        // OpenUSD's imaging and bounds traversals prune the ordinary
        // children of an instancer. External targets keep their own visibility.
        if parent.is_some_and(|p| lower.prims[p].kind == "PointInstancer" || locations[p].is_none())
        {
            locations.push(None);
            continue;
        }
        let parent = parent.filter(|_| !source.reset).and_then(|p| locations[p]);
        let is_scatter = source.kind == "PointInstancer" && source.draw_purpose;
        let node = lower.prim(i, path, parent, !invisible, None)?;
        locations.push(Some(node));
        if is_scatter && !invisible {
            lower.scatter(i, path, node)?;
        }
    }
    lower.finish_skins();
    lower.shading.embed_packaged_images(&mut lower.geometry);
    let geometry = lower.geometry;
    let shading = lower.shading;
    let mut doc = json!({
        "asset":{"version":"2.0","generator":"vork OpenUSD"},"scene":0,
        "scenes":[{"nodes":lower.roots}],"nodes":lower.nodes,
        "materials":shading.materials,"images":shading.images,"textures":shading.textures,"samplers":shading.samplers,
        "meshes":geometry.meshes,"skins":geometry.skins,"animations":lower.motion.clips(),
        "accessors":geometry.accessors,"bufferViews":geometry.views,"extras":{"usd_physics":intent}
    });
    if !geometry.bytes.is_empty() {
        doc["buffers"] = json!([{"byteLength":geometry.bytes.len()}]);
    }
    if doc["materials"].as_array().is_some_and(|m| {
        m.iter()
            .any(|m| !m["extensions"]["KHR_materials_ior"].is_null())
    }) {
        doc["extensionsUsed"] = json!(["KHR_materials_ior"]);
    }
    // The lowered document meets the same rules as a glTF file.
    crate::import::check_document(gltf::Gltf {
        document: gltf::Document::from_json(serde_json::from_value(doc)?)?,
        blob: Some(geometry.bytes),
    })
    .context("lower OpenUSD stage for asset installation")
}
