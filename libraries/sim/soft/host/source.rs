use super::rest::{Body, prepare, prepare_native};
use crate::sim::Source;
use anyhow::{Context, Result, bail, ensure};
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use vork_scene::v2::{Node, NodeKind, Scene, Topology, Transform};

pub(super) enum ResolvedBody {
    Usd {
        asset: String,
        path: String,
        body: Body,
        visuals: Vec<super::binding::Visual>,
        gravity: [f32; 3],
    },
    Native {
        node: String,
        body: Body,
        world_to_mesh: DMat4,
        has_animated_pins: bool,
        uvs: Option<Vec<[f32; 2]>>,
        normals: Option<Vec<[f32; 3]>>,
        gravity: [f32; 3],
    },
}

const CLOTH_ONLY_OPTIONS: &[&str] = &[
    "pins",
    "iterations",
    "density",
    "stretch_modulus",
    "bending_rigidity",
    "damping",
    "collision_margin",
    "friction",
    "self_collision",
];

fn transform_matrix(transform: &Transform) -> DMat4 {
    DMat4::from_scale_rotation_translation(
        glam::Vec3::from_array(transform.scale).as_dvec3(),
        DQuat::from_array(transform.rotation.unwrap_or([0., 0., 0., 1.]).map(f64::from)),
        glam::Vec3::from_array(transform.translation).as_dvec3(),
    )
}

fn assets(
    nodes: &[Value],
    parent: DMat4,
    assets: &mut Vec<(String, PathBuf, DMat4)>,
) -> Result<()> {
    for node in nodes {
        let mut trs = serde_json::Map::new();
        for key in ["translation", "rotation", "scale"] {
            if let Some(value) = node.get(key) {
                trs.insert(key.to_owned(), value.clone());
            }
        }
        let transform: Transform = serde_json::from_value(Value::Object(trs))?;
        let world = parent * transform_matrix(&transform);
        if node["type"] == "asset"
            && let Some(file) = node["file"]
                .as_str()
                .filter(|f| vork_usd::is_file(Path::new(f)))
        {
            assets.push((
                node["name"].as_str().unwrap_or_default().to_owned(),
                PathBuf::from(file),
                world,
            ));
        }
        if let Some(children) = node["children"].as_array() {
            self::assets(children, world, assets)?;
        }
    }
    Ok(())
}

fn parse_gravity(options: &Map<String, Value>) -> Result<[f32; 3]> {
    let Some(value) = options.get("gravity") else {
        return Ok([0.0, -9.81, 0.0]);
    };
    let arr = value.as_array().context("gravity must be a 3-element vector [x, y, z]")?;
    ensure!(arr.len() == 3, "gravity must be a 3-element vector [x, y, z]");
    let mut g = [0.0_f32; 3];
    for (out, item) in g.iter_mut().zip(arr) {
        let v = item.as_f64().context("gravity components must be finite numbers")?;
        ensure!(v.is_finite(), "gravity components must be finite numbers");
        *out = v as f32;
        ensure!(out.is_finite(), "gravity components must be finite float32 values");
    }
    Ok(g)
}

fn parse_opt_f64(options: &Map<String, Value>, key: &str, default: f64) -> Result<f64> {
    match options.get(key) {
        None => Ok(default),
        Some(v) => v.as_f64().with_context(|| format!("{key} must be a number")),
    }
}

fn parse_pins(options: &Map<String, Value>) -> Result<Vec<usize>> {
    let Some(value) = options.get("pins") else {
        return Ok(Vec::new());
    };
    let arr = value.as_array().context("pins must be a list of vertex indices")?;
    let mut pins = BTreeSet::new();
    for item in arr {
        let idx = item
            .as_u64()
            .with_context(|| format!("pin index {item} must be a nonnegative integer"))?;
        pins.insert(usize::try_from(idx).context("pin index out of range")?);
    }
    Ok(pins.into_iter().collect())
}

fn find_mesh_nodes<'a>(
    nodes: &'a [Node],
    name: &str,
    parent_world: DMat4,
    ancestors: &mut Vec<&'a str>,
    found: &mut Vec<(&'a Node, DMat4, Vec<String>)>,
) {
    for node in nodes {
        let world = parent_world * transform_matrix(&node.transform);
        ancestors.push(node.name.as_str());
        if node.name == name {
            found.push((
                node,
                world,
                ancestors.iter().map(|&s| s.to_owned()).collect(),
            ));
        }
        find_mesh_nodes(&node.children, name, world, ancestors, found);
        ancestors.pop();
    }
}

fn has_animated_trs(scene: &Scene, chain: &[String]) -> bool {
    for layer in &scene.animation {
        for track in layer.tracks.iter().flatten() {
            if track.path.len() >= 3
                && track.path[0] == "nodes"
                && chain.iter().any(|n| n == &track.path[1])
                && matches!(track.path[2].as_str(), "translation" | "rotation" | "scale")
            {
                return true;
            }
        }
    }
    false
}

pub(super) fn resolve(
    scene: &Source,
    body: &str,
    options: &Map<String, Value>,
) -> Result<ResolvedBody> {
    let gravity = parse_gravity(options)?;
    let (nodes, base) = match scene {
        Source::Document(scene, _, base) => (scene["nodes"].clone(), *base),
        Source::Typed(scene, _, base) => (serde_json::to_value(&scene.nodes)?, *base),
        Source::Names(_) => bail!("body lookup requires scene nodes"),
    };
    let mut candidates = Vec::new();
    assets(
        nodes.as_array().context("expected scene nodes")?,
        DMat4::IDENTITY,
        &mut candidates,
    )?;
    let mut usd_bodies = Vec::new();
    for (name, file, world) in candidates {
        if !body.starts_with('/') && name != body {
            continue;
        }
        let path = base.join(file);
        let usd = vork_usd::Scene::read(&path, &vork_inputs::bytes(&path)?, |p| {
            Ok(vork_inputs::bytes(p)?.to_vec())
        })?;
        let stage = usd.physics(|_, _, _| {})?;
        for (p, prim) in &stage.prims {
            if prim
                .schemas
                .iter()
                .any(|s| s == "OmniPhysicsDeformableBodyAPI")
                && (!body.starts_with('/') || p == body)
            {
                ensure!(
                    prim.unsupported.is_empty(),
                    "{p}: unsupported body fields {:?}",
                    prim.unsupported
                );
                let prepared = prepare(&stage, p, world).with_context(|| format!("{name} {p}"))?;
                let visuals = super::binding::visuals(&stage, p, world, &prepared)?;
                usd_bodies.push((name.clone(), p.clone(), prepared, visuals));
            }
        }
    }
    if usd_bodies.len() > 1 {
        bail!(
            "body {body:?} resolves to {} deformable bodies; name a unique USD asset node or composed body path",
            usd_bodies.len()
        );
    }
    if let Some((asset, path, prepared, visuals)) = usd_bodies.pop() {
        for &field in CLOTH_ONLY_OPTIONS {
            if options.contains_key(field) {
                bail!(
                    "{field}: USD soft bodies read material, contact, and iteration settings from the USD stage; remove {field} or target a native triangle mesh node"
                );
            }
        }
        return Ok(ResolvedBody::Usd {
            asset,
            path,
            body: prepared,
            visuals,
            gravity,
        });
    }
    if body.starts_with('/') {
        bail!(
            "body {body:?} resolves to 0 deformable bodies; name a unique USD asset node, composed USD body path, or native triangle mesh node"
        );
    }
    let resolved = scene
        .mesh_scene(
            std::iter::once(Ok(body)),
            &["POSITION", "NORMAL", "TEXCOORD_0"],
            |typed, words| {
            let mut found = Vec::new();
            let mut ancestors = Vec::new();
            find_mesh_nodes(&typed.nodes, body, DMat4::IDENTITY, &mut ancestors, &mut found);
            ensure!(
                found.len() == 1,
                "body {body:?} resolves to {} nodes; name one unique USD deformable body or native triangle mesh node",
                found.len()
            );
            let (node, world, chain) = found.pop().unwrap();
            let NodeKind::Mesh {
                geometry,
                instances,
                skin,
                ..
            } = &node.kind
            else {
                bail!("body {body:?}: use a USD deformable body or a native triangle mesh node");
            };
            ensure!(
                instances.is_none(),
                "body {body:?}: instanced meshes cannot be simulated as cloth; use a single mesh node"
            );
            ensure!(
                node.target.is_none(),
                "body {body:?}: cloth node cannot aim at a target"
            );
            ensure!(
                !has_animated_trs(typed, &chain),
                "body {body:?}: animate cloth pins through skin/morphs, not the cloth root transform"
            );
            let shape = typed
                .geometry
                .get(geometry)
                .with_context(|| format!("body {body:?}: geometry {geometry:?} does not exist"))?;
            ensure!(
                matches!(shape.topology, Topology::Triangles)
                    && shape.face_vertex_counts.is_none()
                    && shape.subdivision.is_none(),
                "body {body:?}: cloth needs fixed triangles; triangulate and apply subdivision before building"
            );
            ensure!(
                !typed.computed_geometry(shape),
                "body {body:?}: cloth body geometry is already compute-written"
            );
            let pos_name = shape
                .attributes
                .get("POSITION")
                .with_context(|| format!("body {body:?}: mesh requires POSITION attribute"))?;
            let pos_words = words(pos_name)?;
            ensure!(
                pos_words.len() % 3 == 0 && !pos_words.is_empty(),
                "body {body:?}: POSITION needs xyz triples"
            );
            let vertex_count = pos_words.len() / 3;
            let world_to_mesh = world.inverse();
            ensure!(
                world_to_mesh.is_finite(),
                "body {body:?}: singular mesh transform"
            );
            let rest: Vec<DVec3> = pos_words
                .chunks_exact(3)
                .map(|c| {
                    world.transform_point3(DVec3::new(
                        f64::from(f32::from_bits(c[0])),
                        f64::from(f32::from_bits(c[1])),
                        f64::from(f32::from_bits(c[2])),
                    ))
                })
                .collect();
            let idx_words = match &shape.indices {
                Some(name) => words(name)?,
                None => std::sync::Arc::new((0..u32::try_from(vertex_count)?).collect()),
            };
            ensure!(
                !idx_words.is_empty() && idx_words.len() % 3 == 0,
                "body {body:?}: triangles needs a multiple of three indices"
            );
            let ids: Vec<[usize; 3]> = idx_words
                .chunks_exact(3)
                .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
                .collect();
            let uvs = if let Some(uv_name) = shape.attributes.get("TEXCOORD_0") {
                let uv_words = words(uv_name)?;
                ensure!(
                    uv_words.len() == vertex_count * 2,
                    "body {body:?}: TEXCOORD_0 needs one uv pair per vertex"
                );
                let pairs: Vec<[f32; 2]> = uv_words
                    .chunks_exact(2)
                    .map(|c| [f32::from_bits(c[0]), f32::from_bits(c[1])])
                    .collect();
                ensure!(
                    pairs.iter().all(|uv| uv[0].is_finite() && uv[1].is_finite()),
                    "body {body:?}: TEXCOORD_0 needs finite uv pairs"
                );
                Some(pairs)
            } else {
                None
            };
            let normals = if let Some(norm_name) = shape.attributes.get("NORMAL") {
                let norm_words = words(norm_name)?;
                ensure!(
                    norm_words.len() == vertex_count * 3,
                    "body {body:?}: NORMAL needs one xyz triple per vertex"
                );
                let vecs: Vec<[f32; 3]> = norm_words
                    .chunks_exact(3)
                    .map(|c| [f32::from_bits(c[0]), f32::from_bits(c[1]), f32::from_bits(c[2])])
                    .collect();
                ensure!(
                    vecs.iter().all(|v| v.iter().all(|x| x.is_finite())),
                    "body {body:?}: NORMAL needs finite xyz triples"
                );
                Some(vecs)
            } else {
                None
            };
            let pins = parse_pins(options)?;
            let iterations = match options.get("iterations") {
                None => 64usize,
                Some(v) => {
                    let n = v.as_u64().context("iterations must be a positive integer")?;
                    ensure!(n >= 1 && n <= u32::MAX as u64, "iterations must be a positive integer");
                    n as usize
                }
            };
            let density = parse_opt_f64(options, "density", 0.2)?;
            let stretch_modulus = parse_opt_f64(options, "stretch_modulus", 50000.0)?;
            let bending_rigidity = parse_opt_f64(options, "bending_rigidity", 0.002)?;
            let damping = parse_opt_f64(options, "damping", 0.8)?;
            let collision_margin = parse_opt_f64(options, "collision_margin", 0.004)?;
            let friction = parse_opt_f64(options, "friction", 0.6)?;
            let self_collision = match options.get("self_collision") {
                None => true,
                Some(v) => v.as_bool().context("self_collision must be a boolean")?,
            };
            let has_animated_pins = !pins.is_empty() && (skin.is_some() || !shape.morphs.is_empty());
            if has_animated_pins {
                typed.admit_geometry_reference(node).with_context(|| {
                    format!("body {body:?}: animated pins via morphs/skin require a valid geometry reference (including NORMAL)")
                })?;
            }
            let prepared = prepare_native(
                rest,
                ids,
                pins,
                density,
                stretch_modulus,
                bending_rigidity,
                damping,
                collision_margin,
                friction,
                self_collision,
                iterations,
            )?;
            Ok(ResolvedBody::Native {
                node: body.to_owned(),
                body: prepared,
                world_to_mesh,
                has_animated_pins,
                uvs,
                normals,
                gravity,
            })
        })?
        .context("body lookup requires a scene")?;
    Ok(resolved)
}
