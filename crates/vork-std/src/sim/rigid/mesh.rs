//! Immutable local-space triangle hierarchy for a fixed collider. Preorder
//! nodes carry an escape index so a GPU traversal needs no bounded stack.
//!
//! The hierarchy is acceleration data derived from the solver's triangle
//! rows. It is part of the expanded solver, which scene admission rebuilds
//! from the solver record and compares exactly, so no authored node is trusted.
use super::solids::column;
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Mat3, Mat4, Quat, Vec3};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use vork_scene::v2::{
    Active, Buffer, BufferType, FileSpans, Node as SceneNode, NodeKind, NodeProperty, Scene, Topology, TrackTarget,
};

/// One preorder node, local to its mesh: `escape` is the first node after
/// this subtree and `triangle` is the mesh-local triangle of a leaf.
pub(super) struct Node {
    pub lower: Vec3,
    pub upper: Vec3,
    pub escape: u32,
    pub triangle: Option<u32>,
}

struct Leaf {
    lower: DVec3,
    upper: DVec3,
    centre: DVec3,
    triangle: u32,
}

/// Build the hierarchy of single-precision triangles, as the solver's rows
/// store them. Bounds are exact: the minimum of single-precision values is
/// one of them, and the split uses a total order, so the result depends only
/// on the triangles and their order.
pub(super) fn hierarchy(triangles: &[[Vec3; 3]]) -> Result<Vec<Node>> {
    ensure!(
        !triangles.is_empty() && triangles.len() <= (u32::MAX as usize).div_ceil(2),
        "fixed mesh needs a representable nonempty triangle hierarchy"
    );
    let mut leaves = Vec::with_capacity(triangles.len());
    for (index, triangle) in triangles.iter().enumerate() {
        ensure!(
            triangle.iter().all(|v| v.is_finite()),
            "invalid fixed mesh triangle {index}"
        );
        let [a, b, c] = triangle.map(|v| v.as_dvec3());
        ensure!(
            (b - a).cross(c - a).length_squared() > 0.,
            "degenerate fixed mesh triangle {index}"
        );
        leaves.push(Leaf {
            lower: a.min(b).min(c),
            upper: a.max(b).max(c),
            centre: (a + b + c) / 3.,
            triangle: index as u32,
        });
    }
    let mut nodes = Vec::with_capacity(2 * leaves.len() - 1);
    append(&mut leaves, &mut nodes);
    Ok(nodes)
}

fn append(leaves: &mut [Leaf], nodes: &mut Vec<Node>) {
    let index = nodes.len();
    let mut lower = leaves[0].lower;
    let mut upper = leaves[0].upper;
    for leaf in &leaves[1..] {
        lower = lower.min(leaf.lower);
        upper = upper.max(leaf.upper);
    }
    nodes.push(Node {
        lower: lower.as_vec3(),
        upper: upper.as_vec3(),
        escape: 0,
        triangle: None,
    });
    if leaves.len() == 1 {
        nodes[index].triangle = Some(leaves[0].triangle);
    } else {
        let axis = (upper - lower).max_position();
        let middle = leaves.len() / 2;
        leaves.select_nth_unstable_by(middle, |a, b| {
            a.centre[axis]
                .total_cmp(&b.centre[axis])
                .then(a.triangle.cmp(&b.triangle))
        });
        let (left, right) = leaves.split_at_mut(middle);
        append(left, nodes);
        append(right, nodes);
    }
    nodes[index].escape = nodes.len() as u32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_links_skip_disjoint_subtrees_and_keep_authored_ids() {
        let triangles: Vec<_> = [10., 80., 1., -20., 4.]
            .map(|x| {
                let p = Vec3::X * x;
                [p, p + Vec3::Y, p + Vec3::Z]
            })
            .into();
        let nodes = hierarchy(&triangles).unwrap();
        let mut hits = Vec::new();
        let mut i = 0;
        while let Some(node) = nodes.get(i) {
            if node.upper.x < 0. || node.lower.x > 5. {
                assert!(node.escape as usize > i);
                i = node.escape as usize;
            } else {
                hits.extend(node.triangle);
                i += 1;
            }
        }
        hits.sort();
        assert_eq!(hits, [2, 4]);
    }
}

/// Use regular scene expansion and lowering so collider resources resolve as
/// they would at admission. Expand only drawn generator geometry, and omit
/// the schedule the builder is still assembling and the solver programs it
/// will replace. None of these supply collider data.
pub(crate) fn collider_scene(document: &Value, nodes: &HashSet<&str>,
    replaced: Option<&Map<String, Value>>) -> Result<Scene> {
    let document = document.as_object().context("supply a scene object")?;
    let mut scene = crate::expand::expand_drawn(document, &vork_inputs::current_dir()?, nodes)?;
    if let (Some(owned), Some(programs)) = (replaced, scene.get_mut("programs").and_then(Value::as_object_mut)) {
        programs.retain(|name, _| !owned.contains_key(name));
    }
    scene.as_object_mut().context("supply a scene object")?.remove("simulation");
    let source = serde_json::value_to_vec(&scene)?;
    Scene::parse_value_with_source(scene, &source, None, || vork_scene::v2::diagnostics::read_document(&source))
}

/// The path from a root to the named node.
fn find<'a>(nodes: &'a [SceneNode], name: &str, path: &mut Vec<&'a SceneNode>) -> bool {
    for node in nodes {
        path.push(node);
        if node.name == name || find(&node.children, name, path) {
            return true;
        }
        path.pop();
    }
    false
}

pub(super) struct ColliderScene<'a> {
    scene: &'a Scene,
    targets: Vec<TrackTarget>,
}

impl<'a> ColliderScene<'a> {
    pub(super) fn new(scene: &'a Scene) -> Result<Self> {
        let targets = scene
            .resolved_tracks()?
            .into_iter()
            .map(|(_, target)| target)
            .collect();
        Ok(Self { scene, targets })
    }
}

fn unit_axis(axis: Vec3) -> Vec3 {
    let scale = axis.abs().max_element();
    if axis.is_finite() && scale > 0. {
        (axis / scale).normalize()
    } else {
        Vec3::ZERO
    }
}

/// The corners at one position form a ring: each corner names the next
/// corner at its position as `(triangle << 2) | corner`, and the last names
/// the first, so a search from any corner visits every triangle that shares
/// the vertex, and through it every triangle that shares an edge. Match
/// positions because render meshes can split their vertices at UV seams.
/// A corner that no other triangle touches names itself.
fn corner_rings(triangles: &[[Vec3; 3]], base: usize) -> Result<Vec<[usize; 3]>> {
    ensure!(
        base + triangles.len() <= 1 << 30,
        "reduce the fixed triangle count below 2^30 for sphere contacts"
    );
    let key = |p: Vec3| p.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() });
    let mut rings: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    for (triangle, points) in triangles.iter().enumerate() {
        for (corner, &point) in points.iter().enumerate() {
            rings.entry(key(point)).or_default().push(3 * triangle + corner);
        }
    }
    let mut next = vec![[0; 3]; triangles.len()];
    for corners in rings.into_values() {
        for (i, &corner) in corners.iter().enumerate() {
            let following = corners[(i + 1) % corners.len()];
            next[corner / 3][corner % 3] = (base + following / 3) << 2 | following % 3;
        }
    }
    Ok(next)
}

/// A fixed triangle has two oriented faces. Its solver row is an immutable
/// support, and its stable ID is the mesh base plus the authored triangle ID.
pub(super) fn bake(
    colliders: &ColliderScene,
    words: crate::sim::BufferWords,
    collider: &serde_json::Value,
    base: usize,
    columns: &mut super::solids::Columns,
    sphere_contacts: bool,
) -> Result<usize> {
    let name = collider["node"]
        .as_str()
        .context("bind triangle_mesh to a fixed mesh node")?;
    let authored = colliders.scene;
    let mut path = Vec::new();
    ensure!(
        find(&authored.nodes, name, &mut path),
        "unknown fixed mesh node {name}"
    );
    let fixed = || {
        format!(
            "triangle_mesh collider {name} must be fixed; bind a static triangle proxy or use a convex collider for rigid motion"
        )
    };
    for target in &colliders.targets {
        if let TrackTarget::Node { node, property } = target {
            let moves = matches!(
                property,
                NodeProperty::Rotation
                    | NodeProperty::Translation
                    | NodeProperty::Scale
                    | NodeProperty::Target
                    | NodeProperty::Active
            ) || node == name && matches!(property, NodeProperty::MorphWeight(_));
            ensure!(
                !moves || !path.iter().any(|n| &n.name == node),
                "{}",
                fixed()
            );
        }
    }
    ensure!(
        path.iter()
            .all(|n| n.target.is_none() && matches!(n.active, Active::On(true))),
        "{}; remove targeting and active windows from the collider and its ancestors",
        fixed()
    );
    let NodeKind::Mesh {
        geometry,
        instances,
        skin,
        morph_weights,
        ..
    } = &path.last().unwrap().kind
    else {
        anyhow::bail!("triangle_mesh collider {name}: bind a native mesh node");
    };
    let shape = authored
        .geometry
        .get(geometry)
        .context("bind triangle_mesh to named geometry")?;
    ensure!(
        instances.is_none()
            && skin.is_none()
            && morph_weights.values().all(|&weight| weight == 0.)
            && shape.take.is_none()
            && shape.subdivision.is_none()
            && shape.face_vertex_counts.is_none()
            && matches!(shape.topology, Topology::Triangles),
        "{}; give one undeformed triangle mesh",
        fixed()
    );
    let world = path.iter().fold(Mat4::IDENTITY, |world, node| {
        world * node.transform.matrix()
    });
    let linear = Mat3::from_mat4(world);
    let x = unit_axis(linear.x_axis);
    let y = unit_axis(linear.y_axis);
    let third = unit_axis(linear.z_axis);
    let cross = x.cross(y);
    // Match sample_collider: bound roundoff by the sum of the six determinant
    // term magnitudes. A small volume without cancellation remains valid.
    use glam::Vec3Swizzles;
    let (ax, ay, az) = (x.abs(), y.abs(), third.abs());
    let cofactor_bound = ax.yzx() * ay.zxy() + ax.zxy() * ay.yzx();
    ensure!(
        cross.dot(third).abs() > (8. * f32::EPSILON) * cofactor_bound.dot(az),
        "triangle_mesh collider {name}: give a finite, nonsingular world transform"
    );
    let z = unit_axis(cross);
    let rotation = Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z)).normalize();
    // The sampler uses the same proper rotation. Bake the residual linear map
    // into the vertices and BVH, including inherited shear or a reflection.
    let residual = (Mat3::from_quat(rotation.conjugate()) * linear).as_dmat3();
    let positions = shape
        .attributes
        .get("POSITION")
        .context("give fixed mesh POSITION")?;
    // The rows the GPU reads, through the caller: what installation uploads.
    let words = |name: &str, kind: BufferType| -> Result<std::sync::Arc<Vec<u32>>> {
        ensure!(
            !authored.writes_buffer(name),
            "{}; use constant position and index buffers",
            fixed()
        );
        let buffer = authored.buffers.get(name).with_context(|| format!("unknown buffer {name}"))?;
        ensure!(buffer.element_type == kind && buffer.grid.is_none(),
            "give fixed triangle collision geometry {} {kind:?} rows", if kind == BufferType::Vec3 { "position" } else { "index" });
        let words = words(name).with_context(|| format!("buffer {name}"))?;
        ensure!(words.len() % kind.width() == 0, "buffer {name}: give whole {kind:?} rows");
        Ok(words)
    };
    let position_words = words(positions, BufferType::Vec3)?;
    // The solver stores single-precision rows. Round once here so the
    // hierarchy below and admission's rebuild read the same triangles.
    let points: Vec<Vec3> = position_words
        .chunks_exact(3)
        .map(|p| (residual * Vec3::from_array(std::array::from_fn(|i| f32::from_bits(p[i]))).as_dvec3()).as_vec3())
        .collect();
    let indices: Vec<usize> = match &shape.indices {
        Some(index) => words(index, BufferType::U32)?.iter().map(|&i| i as usize).collect(),
        None => (0..points.len()).collect(),
    };
    ensure!(
        indices.len() % 3 == 0,
        "fixed mesh needs triangle indices in triples"
    );
    let mut tris = Vec::with_capacity(indices.len() / 3);
    for (index, t) in indices.chunks_exact(3).enumerate() {
        ensure!(
            t.iter().all(|&i| i < points.len()),
            "invalid fixed mesh triangle {index}"
        );
        tris.push([points[t[0]], points[t[1]], points[t[2]]]);
    }
    let nodes = hierarchy(&tris)
        .with_context(|| format!("triangle_mesh collider {name:?} (geometry {geometry:?})"))?;
    if sphere_contacts {
        for corners in corner_rings(&tris, base)? {
            for next in corners {
                columns.whole(column!("corner_ring"), next);
            }
        }
    }
    let start = columns.len(column!("mesh_escape"));
    columns.whole(column!("mesh_start"), start);
    columns.whole(column!("mesh_base"), base);
    columns.whole(column!("mesh_end"), start + nodes.len());
    for n in nodes {
        // Double precision carries each single-precision bound exactly.
        columns.vector(column!("mesh_lower"), n.lower.as_dvec3());
        columns.vector(column!("mesh_upper"), n.upper.as_dvec3());
        columns.whole(column!("mesh_escape"), start + n.escape as usize);
        columns.whole(
            column!("mesh_leaf"),
            n.triangle.map_or(u32::MAX as usize, |t| base + t as usize),
        );
    }
    let placement = super::solids::Placement::read(collider)?;
    for tri in &tris {
        columns.triangle(tri.map(|v| v.as_dvec3()), &placement)?;
    }
    Ok(tris.len())
}

/// The position and index words of the collider nodes' geometry, for
/// `vork sim`, through the one buffer decoder. A file is read once for all
/// of the views the colliders take from it: one recorded host input of those
/// views, or during an identified export one stream of the export's bytes.
/// Admission passes the words installation uploads instead.
pub(crate) struct ColliderWords(BTreeMap<String, std::result::Result<Arc<Vec<u32>>, String>>);

impl ColliderWords {
    pub(crate) fn read(scene: &Scene, nodes: &HashSet<&str>) -> Self {
        let mut views: BTreeMap<&str, &Buffer> = BTreeMap::new();
        for name in nodes {
            let mut path = Vec::new();
            if !find(&scene.nodes, name, &mut path) { continue }
            let Some(NodeKind::Mesh { geometry, .. }) = path.last().map(|node| &node.kind) else { continue };
            let Some(shape) = scene.geometry.get(geometry) else { continue };
            for buffer in shape.attributes.get("POSITION").into_iter().chain(&shape.indices) {
                views.extend(scene.buffers.get_key_value(buffer).map(|(name, view)| (name.as_str(), view)));
            }
        }
        let mut files: BTreeMap<&str, Vec<(&str, &Buffer)>> = BTreeMap::new();
        let mut words = BTreeMap::new();
        for (name, view) in views {
            match &view.file {
                Some(file) if view.data.is_none() && view.grid.is_none() => files.entry(file).or_default().push((name, view)),
                _ => { words.insert(name.to_owned(), view.words(|_| anyhow::bail!("a view without a file")).map(Arc::new)
                    .map_err(|error| format!("{error:#}"))); }
            }
        }
        for (file, views) in files {
            let path = std::path::Path::new(file);
            let spans = FileSpans::observed(path, views.iter().map(|(_, view)| *view));
            for (name, view) in views {
                let decoded = spans.as_ref().map_err(|error| format!("{error:#}"))
                    .and_then(|spans| spans.words(view).map(Arc::new).map_err(|error| format!("{error:#}")));
                words.insert(name.to_owned(), decoded.map_err(|error| format!("read buffer file {file}: {error}")));
            }
        }
        Self(words)
    }

    pub(crate) fn get(&self, name: &str) -> Result<Arc<Vec<u32>>> {
        match self.0.get(name).with_context(|| format!("buffer {name} is not a collider position or index view"))? {
            Ok(words) => Ok(words.clone()),
            Err(error) => anyhow::bail!("{error}"),
        }
    }
}

#[cfg(test)]
mod collider_tests {
    use serde_json::json;
    use std::sync::Arc;
    fn parse(scene: &serde_json::Value) -> vork_scene::v2::Scene {
        let bytes = serde_json::to_vec(scene).unwrap();
        vork_scene::v2::Scene::parse_json_with_source(&bytes, &bytes, None).unwrap()
    }
    fn bake(scene: &vork_scene::v2::Scene, collider: &serde_json::Value, base: usize,
        columns: &mut super::super::solids::Columns) -> anyhow::Result<usize> {
        let nodes = std::collections::HashSet::from([collider["node"].as_str().unwrap()]);
        let words = super::ColliderWords::read(scene, &nodes);
        super::bake(&super::ColliderScene::new(scene)?, &|name| words.get(name), collider, base, columns, true)
    }
    #[test]
    fn fixed_mesh_uses_disjoint_triangle_ids_and_tracks_fixed_ancestors() {
        let mut scene = json!({"version":2,"geometry":{"floor":{"attributes":{"POSITION":{"type":"vec3","data":[[-1,0,-1],[-1,0,1],[1,0,1],[1,0,-1]]}},
                        "indices":{"type":"u32","data":[0,1,2,0,2,3]}}},
                    "nodes":[{"name":"parent","children":[{"type":"mesh","name":"floor","geometry":"floor"}]}]});
        let collider = json!({"node":"floor","shape":{"type":"triangle_mesh"}});
        let mut columns = super::super::solids::Columns::default();
        assert_eq!(bake(&parse(&scene), &collider, 3, &mut columns).unwrap(), 2);
        let mut leaves = columns.wholes(super::column!("mesh_leaf")).to_vec();
        leaves.retain(|v| *v != u32::MAX as u64);
        leaves.sort();
        assert_eq!(leaves, vec![3, 4]);
        assert_eq!(columns.wholes(super::column!("face_count")), [2; 2]);
        scene["animation"] = json!([{"tracks":[{"path":["nodes","parent","rotation"],"keys":[[0,[0,0,0,1]],[1,[0,1,0,0]]]}]}]);
        assert!(bake(&parse(&scene), &collider, 3, &mut columns).is_err());
    }

    /// Every corner's ring visits every triangle at its position, however
    /// many there are and whatever their angles: a closed 600-triangle fan
    /// with a fold, split vertices included. A lone corner names itself.
    #[test]
    fn corner_rings_visit_every_triangle_at_a_position() {
        let sides = 600;
        let rim = |k: usize| {
            let angle = std::f32::consts::TAU * k as f32 / sides as f32;
            glam::Vec3::new(angle.cos(), 0., -angle.sin())
        };
        let mut triangles: Vec<[glam::Vec3; 3]> =
            (0..sides).map(|k| [glam::Vec3::ZERO, rim(k), rim(k + 1)]).collect();
        triangles[sides - 1][2].y = 0.5;
        triangles[0][1].y = 0.5;
        // A detached triangle far away: its corners touch nothing.
        triangles.push([glam::Vec3::splat(5.), glam::Vec3::new(6., 5., 5.), glam::Vec3::new(5., 6., 5.)]);
        let base = 7;
        let rings = super::corner_rings(&triangles, base).unwrap();
        let ring = |triangle: usize, corner: usize| {
            let start = (base + triangle) << 2 | corner;
            let mut members = vec![start];
            let mut link = rings[triangle][corner];
            while link != start {
                assert!(members.len() <= 3 * triangles.len(), "the ring at {triangle}:{corner} never closes");
                members.push(link);
                link = rings[(link >> 2) - base][link & 3];
            }
            members.sort();
            members
        };
        // The centre joins every triangle, the folded ones included.
        let all: Vec<usize> = (0..sides).map(|k| (base + k) << 2).collect();
        for k in [0, 1, 299, sides - 1] {
            assert_eq!(ring(k, 0), all);
        }
        // A rim vertex joins the two triangles beside it, across the fold too.
        assert_eq!(ring(5, 2), [(base + 5) << 2 | 2, (base + 6) << 2 | 1]);
        assert_eq!(ring(0, 2), [base << 2 | 2, (base + 1) << 2 | 1]);
        assert_eq!(ring(sides, 1), [(base + sides) << 2 | 1]);
    }

    /// A file-backed collider bakes the words the caller supplies (at
    /// admission, the words installation uploads), the same rows as inline.
    #[test]
    fn file_backed_collider_bakes_the_supplied_words() {
        let positions: [[f32; 3]; 4] = [[-1., 0., -1.], [-1., 0., 1.], [1., 0., 1.], [1., 0., -1.]];
        let collider = json!({"node":"floor","shape":{"type":"triangle_mesh"}});
        let node = json!([{"type":"mesh","name":"floor","geometry":"floor"}]);
        let mut inline = super::super::solids::Columns::default();
        bake(&parse(&json!({"version":2,"geometry":{"floor":{"attributes":{"POSITION":{"type":"vec3","data":positions}},
            "indices":{"type":"u32","data":[0,1,2,0,2,3]}}},"nodes":node})), &collider, 0, &mut inline).unwrap();
        let filed = parse(&json!({"version":2,"buffers":{
                "position":{"type":"vec3","file":"absent.glb","offset":8,"count":4},
                "index":{"type":"u32","file":"absent.glb","offset":56,"count":6}},
            "geometry":{"floor":{"attributes":{"POSITION":"position"},"indices":"index"}},"nodes":node}));
        let words = |name: &str| -> anyhow::Result<Arc<Vec<u32>>> {
            Ok(Arc::new(match name {
                "position" => positions.iter().flatten().map(|v| v.to_bits()).collect(),
                "index" => vec![0, 1, 2, 0, 2, 3],
                _ => anyhow::bail!("unexpected buffer {name}"),
            }))
        };
        let mut captured = super::super::solids::Columns::default();
        super::bake(&super::ColliderScene::new(&filed).unwrap(), &words, &collider, 0, &mut captured, true).unwrap();
        assert!(inline.rows == captured.rows);
    }
}
