//! Resolve native fixed world positions and the rest hierarchy of each collider.
use super::{BufferWords, collider_mesh};
use anyhow::{Context, Result};
use glam::Mat4;
use std::collections::BTreeSet;
use vork_scene::v2::{
    Active, MaterialImplementation, Node, NodeKind, NodeProperty, Scene, TrackTarget,
};

pub(super) struct Boundary {
    pub index: usize,
    pub fixed_positions: Option<Vec<[f32; 3]>>,
    pub vertices: u32,
    pub triangles: Vec<[u32; 3]>,
    pub order: Vec<u32>,
    pub nodes: Vec<[u32; 3]>,
}

fn visit(
    nodes: &[Node],
    world: Mat4,
    varying: &BTreeSet<&str>,
    fixed: &mut std::collections::BTreeMap<String, Mat4>,
) {
    for node in nodes {
        if varying.contains(node.name.as_str())
            || node.target.is_some()
            || !node.animation.is_empty()
            || !matches!(node.active, Active::On(true))
        {
            continue;
        }
        let world = world * node.transform.matrix();
        fixed.insert(node.name.clone(), world);
        visit(&node.children, world, varying, fixed);
    }
}

pub(super) fn fixed_transforms(
    scene: &Scene,
    names: &[String],
) -> Result<std::collections::BTreeMap<usize, Mat4>> {
    let mut candidates = std::collections::BTreeMap::new();
    let tracks = scene.resolved_tracks()?;
    let mut varying = BTreeSet::new();
    for (_, target) in &tracks {
        if let TrackTarget::Node {
            node,
            property:
                NodeProperty::Translation
                | NodeProperty::Scale
                | NodeProperty::Rotation
                | NodeProperty::Target
                | NodeProperty::Active
                | NodeProperty::MorphWeight(_)
                | NodeProperty::RigWeight(_),
        } = target
        {
            varying.insert(node.as_str());
        }
    }
    fn rig_joints<'a>(nodes: &'a [Node], varying: &mut BTreeSet<&'a str>) {
        for node in nodes {
            for rig in &node.rig {
                varying.extend(rig.ik.iter().map(String::as_str));
            }
            rig_joints(&node.children, varying);
        }
    }
    rig_joints(&scene.nodes, &mut varying);
    let mut fixed = Default::default();
    visit(&scene.nodes, Mat4::IDENTITY, &varying, &mut fixed);

    for (index, name) in names.iter().enumerate() {
        let Some(world) = fixed.get(name) else {
            continue;
        };
        let node = collider_mesh::node(&scene.nodes, name).context("missing collider")?;
        let NodeKind::Mesh {
            geometry,
            skin: None,
            morph_weights,
            materials,
            ..
        } = &node.kind
        else {
            continue;
        };
        let shape = scene
            .geometry
            .get(geometry)
            .with_context(|| format!("collider {name} uses unknown geometry {geometry:?}"))?;
        if !morph_weights.is_empty()
            || !shape.morphs.is_empty()
            || scene.computed_geometry(shape)
            || materials.iter().any(|m| {
                scene
                    .materials
                    .get(m)
                    .is_none_or(|m| matches!(m.implementation(), MaterialImplementation::Source(_)))
            })
            || shape
                .indices
                .as_ref()
                .is_some_and(|id| scene.writes_buffer(id))
        {
            continue;
        }
        scene.admit_geometry_reference(node)?;
        candidates.insert(index, *world);
    }
    Ok(candidates)
}

pub(super) fn build(
    scene: &Scene,
    words: BufferWords,
    names: &[String],
    candidates: &std::collections::BTreeMap<usize, Mat4>,
) -> Result<Vec<Boundary>> {
    let mut boundaries = Vec::new();
    for (index, name) in names.iter().enumerate() {
        let (words, triangles) = collider_mesh::triangles(scene, words, name)?;
        let point = |v: u32| std::array::from_fn(|a| f32::from_bits(words[3*v as usize+a]));
        let (order, nodes) = collider_mesh::hierarchy(&triangles, point)?;
        let vertices = u32::try_from(words.len()/3)?;
        let fixed_positions = candidates.get(&index).map(|world| (0..vertices)
            .map(|v| world.transform_point3(point(v).into()).to_array()).collect());
        boundaries.push(Boundary { index, vertices, fixed_positions, triangles, order, nodes });
    }
    Ok(boundaries)
}
