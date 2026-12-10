//! Area-weighted point sampling in the geometry's authored coordinates.
use anyhow::{Context, Result, ensure};
use glam::{DQuat, DVec3};
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::path::Path;
use vork_scene::libraries::geo::{
    ScatterAlignment as Alignment, ScatterOptions as Options,
    ScatterPrototypeInput as PrototypeInput, ScatterRotation as Rotation, ScatterScale as Scale,
    ScatterYaw as Yaw,
};
use vork_scene::v2::{Buffer, BufferType, RowNumber};

enum Prototype<'a> {
    Mesh(&'a str),
    Asset(&'a Value),
}

impl<'a> Prototype<'a> {
    fn resolve(scene: &'a Value, name: &'a str) -> Result<Self> {
        // Keep existing geometry names authoritative.
        if scene["geometry"].get(name).is_some() {
            return Ok(Self::Mesh(name));
        }
        let mut ancestors = Vec::new();
        let asset = find_asset(&scene["nodes"], name, &mut ancestors)
            .with_context(|| format!("instance {name:?} must name geometry or an asset node"))?;
        let mut node_names = HashSet::new();
        ensure_static(asset, &mut node_names).with_context(|| format!("instance {name:?}"))?;
        let target = animated_target(&scene["animation"], &node_names, |path| match path {
            [area, target, ..] if area == "nodes" => Some(target),
            _ => None,
        })
        .or_else(|| {
            ancestors.iter().find_map(|node| {
                animated_target(&node["animation"], &node_names, |path| {
                    path.chunks_exact(2)
                        .take_while(|pair| pair[0] == "children")
                        .last()
                        .map(|pair| &pair[1])
                })
            })
        });
        if let Some(target) = target {
            anyhow::bail!(
                "instance {name:?}: animated prototypes are not supported yet (animation targets node {target:?})"
            );
        }
        Ok(Self::Asset(asset))
    }
}

fn find_asset<'a>(
    nodes: &'a Value,
    name: &str,
    ancestors: &mut Vec<&'a Value>,
) -> Option<&'a Value> {
    nodes.as_array()?.iter().find_map(|node| {
        if node["type"] == "asset" && node["name"] == name {
            Some(node)
        } else {
            let asset = find_asset(&node["children"], name, ancestors)?;
            ancestors.push(node);
            Some(asset)
        }
    })
}

fn animated_target<'a>(
    layers: &Value,
    node_names: &HashSet<&'a str>,
    track_target: impl Fn(&[Value]) -> Option<&Value>,
) -> Option<&'a str> {
    for layer in layers.as_array()? {
        if let Some(name) = layer["clip"]["target"].as_str()
            && let Some(&target) = node_names.get(name)
        {
            return Some(target);
        }
        for track in layer["tracks"].as_array().into_iter().flatten() {
            let target = match track["path"].as_array().and_then(|path| track_target(path)) {
                Some(Value::String(name)) => node_names.get(name.as_str()),
                Some(Value::Number(index)) if index.is_u64() => {
                    node_names.get(index.to_string().as_str())
                }
                _ => None,
            };
            if let Some(&target) = target {
                return Some(target);
            }
        }
    }
    None
}

fn ensure_static<'a>(node: &'a Value, node_names: &mut HashSet<&'a str>) -> Result<()> {
    ensure!(node.is_object(), "scatter asset subtrees hold node objects; found {node}");
    if let Some(name) = node["name"].as_str() {
        node_names.insert(name);
    }
    ensure!(
        node["type"].is_null() || matches!(node["type"].as_str(), Some("node" | "mesh" | "asset")),
        "scatter asset subtrees support transform, mesh and asset nodes"
    );
    for field in ["animation", "rig", "target", "time", "skin", "composition"] {
        let value = &node[field];
        ensure!(
            value.is_null() || value.as_array().is_some_and(Vec::is_empty),
            "scatter asset subtrees must be static (found {field}). Animated prototypes are not supported yet"
        );
    }
    ensure!(
        !node["active"].is_array() && node["instances"]["take"].is_null(),
        "scatter asset subtrees must be static. Animated prototypes are not supported yet"
    );
    if let Some(children) = node["children"].as_array() {
        for child in children {
            ensure_static(child, node_names)?;
        }
    }
    Ok(())
}

fn rename_subtree(node: &mut Value, name: &str) {
    node["name"] = json!(name);
    if let Some(children) = node.get_mut("children").and_then(Value::as_array_mut) {
        for (i, child) in children.iter_mut().enumerate() {
            rename_subtree(child, &format!("{name}_{i}"));
        }
    }
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

struct Candidate {
    position: DVec3,
    face: usize,
    u: f64,
    v: f64,
}

impl Candidate {
    fn interpolate<T>(&self, [a, b, c]: [T; 3]) -> T
    where
        T: std::ops::Mul<f64, Output = T> + std::ops::Add<Output = T>,
    {
        a * (1. - self.u - self.v) + b * self.u + c * self.v
    }
}

fn yaw_range(rotation: &Rotation) -> Result<[f64; 2]> {
    match rotation.yaw {
        None => Ok([0., 0.]),
        Some(Yaw::Full(true)) => Ok([0., std::f64::consts::TAU]),
        Some(Yaw::Range(range)) if range[0] <= range[1] => Ok(range),
        _ => anyhow::bail!("rotation.yaw must be true or an ordered range in radians"),
    }
}

fn rotation_up(rotation: &Rotation) -> Result<DVec3> {
    DVec3::from_array(rotation.up)
        .try_normalize()
        .context("rotation.up must be a finite nonzero vector")
}

fn between(from: DVec3, to: DVec3) -> DQuat {
    let axis = from.cross(to);
    let dot = from.dot(to);
    if let Some(unit) = axis.try_normalize() {
        DQuat::from_axis_angle(unit, axis.length().atan2(dot))
    } else if dot < 0. {
        DQuat::from_axis_angle(from.any_orthonormal_vector(), std::f64::consts::PI)
    } else {
        DQuat::IDENTITY
    }
}

// SplitMix64 with an open interval for exponential arrival times.
struct Random(u64);
impl Random {
    fn draw(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        ((mix(self.0) >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    }
}

/// The cursor and current head of one triangle's Poisson arrival stream.
struct FaceStream {
    face: usize,
    face_key: u64,
    rng: Random,
    ordinal: u64,
    arrival: f64,
    limit: f64,
    rate: f64,
    priority: f64,
    u: f64,
    v: f64,
}

impl FaceStream {
    fn new(face: usize, seed: u64, rate: f64, limit: f64) -> Self {
        let face_key = mix(seed ^ mix(face as u64));
        Self {
            face,
            face_key,
            rng: Random(face_key ^ 0x9e3779b97f4a7c15),
            ordinal: 0,
            arrival: 0.,
            limit,
            rate,
            priority: 0.,
            u: 0.,
            v: 0.,
        }
    }

    fn advance(&mut self, weights: [f64; 3], upper: f64) -> bool {
        loop {
            self.arrival -= self.rng.draw().ln();
            if self.arrival > self.limit {
                return false;
            }
            let (mut u, mut v) = (self.rng.draw(), self.rng.draw());
            if u + v > 1. {
                u = 1. - u;
                v = 1. - v;
            }
            self.ordinal += 1;
            if self.rng.draw() * upper < (1. - u - v) * weights[0] + u * weights[1] + v * weights[2]
            {
                self.priority = self.arrival / self.rate;
                self.u = u;
                self.v = v;
                return true;
            }
        }
    }

    fn point(&self, [a, b, c]: [DVec3; 3]) -> Candidate {
        Candidate {
            position: a + self.u * (b - a) + self.v * (c - a),
            face: self.face,
            u: self.u,
            v: self.v,
        }
    }

    fn key(&self) -> u64 {
        mix(self.face_key ^ mix(self.ordinal - 1))
    }
}

impl Ord for FaceStream {
    fn cmp(&self, other: &Self) -> Ordering {
        // Earliest arrival first. At equal times, the old stable sort kept
        // triangle order, then arrival order within each triangle.
        other
            .priority
            .total_cmp(&self.priority)
            .then_with(|| other.face.cmp(&self.face))
    }
}

impl PartialOrd for FaceStream {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for FaceStream {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for FaceStream {}

struct SpacingGrid {
    buckets: HashMap<[u64; 3], Vec<DVec3>>,
    width: f64,
    distance_min: f64,
    tiny_distance: bool,
}

impl SpacingGrid {
    fn new(distance_min: f64) -> Self {
        // Round up to a binary power so scaling into grid coordinates does
        // not round at cell boundaries. Mesh positions come from f32, so
        // 2^1023 already covers any supported surface at the upper extreme.
        const FRACTION_MASK: u64 = (1 << 52) - 1;
        const MAX_POWER_BITS: u64 = 2046 << 52;
        let bits = distance_min.to_bits();
        let width_bits = if distance_min < f64::MIN_POSITIVE {
            bits.next_power_of_two()
        } else {
            (((bits - 1) | FRACTION_MASK) + 1).min(MAX_POWER_BITS)
        };
        Self {
            buckets: HashMap::new(),
            width: f64::from_bits(width_bits),
            distance_min,
            tiny_distance: distance_min * distance_min < f64::MIN_POSITIVE,
        }
    }

    fn axis_cells(&self, position: f64) -> ([u64; 3], usize) {
        let scaled = position / self.width;
        // Beyond 2^53 cells, adjacent representable coordinates are at least
        // one cell width apart. Only the exact coordinate can be a neighbor
        // on this axis. Hash its bits, including when scaled overflowed.
        const EXACT_CELL: f64 = (1_u64 << 53) as f64;
        if scaled.abs() >= EXACT_CELL {
            return ([position.to_bits(), 0, 0], 1);
        }

        // A negative position can underflow to -0 during scaling.
        let cell = if scaled == 0. && position < 0. {
            -1.
        } else {
            scaled.floor()
        };
        let keys = [0., -1., 1.].map(|offset| ((cell + offset) * self.width).to_bits());
        (keys, 3)
    }

    fn insert_if(&mut self, position: DVec3, place: impl FnOnce() -> bool) -> bool {
        let [(xs, nx), (ys, ny), (zs, nz)] = position.to_array().map(|axis| self.axis_cells(axis));
        for &z in &zs[..nz] {
            for &y in &ys[..ny] {
                for &x in &xs[..nx] {
                    if self.buckets.get(&[x, y, z]).is_some_and(|group| {
                        group.iter().any(|q| {
                            let delta = position - *q;
                            let distance = if self.tiny_distance {
                                // Squaring a tiny displacement can underflow.
                                delta.x.hypot(delta.y).hypot(delta.z)
                            } else {
                                delta.length()
                            };
                            distance < self.distance_min
                        })
                    }) {
                        return false;
                    }
                }
            }
        }
        if !place() {
            return false;
        }
        self.buckets
            .entry([xs[0], ys[0], zs[0]])
            .or_default()
            .push(position);
        true
    }
}

fn resolve_buffer<'a>(scene: &'a Value, reference: &'a Value) -> Result<&'a Value> {
    match reference.as_str() {
        Some(key) => scene["buffers"]
            .get(key)
            .with_context(|| format!("missing geometry buffer {key:?}")),
        None => Ok(reference),
    }
}

fn column_buffer(scene: &Value, reference: &Value, kind: &str) -> Result<Buffer> {
    let value = resolve_buffer(scene, reference)?;
    ensure!(
        value["type"] == kind,
        "expected a {kind} buffer name or inline buffer object"
    );
    let buffer: Buffer = serde_json::from_value(value.clone())?;
    buffer.validate_source(reference.as_str().unwrap_or(kind))?;
    Ok(buffer)
}

fn column_words(buffer: &Buffer, base: &Path) -> Result<Vec<u32>> {
    buffer.words(|file| buffer.observed_file_words(&base.join(file)))
}

fn geometry_words(scene: &Value, base: &Path, reference: &Value, kind: &str) -> Result<Vec<u32>> {
    let buffer = column_buffer(scene, reference, kind)?;
    // An empty triangle mesh has empty inline attribute and index columns.
    if buffer.data.as_ref().is_some_and(Vec::is_empty) {
        return Ok(Vec::new());
    }
    column_words(&buffer, base)
}

fn read_vec3(scene: &Value, base: &Path, reference: &Value) -> Result<Vec<DVec3>> {
    Ok(geometry_words(scene, base, reference, "vec3")?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|row| DVec3::from_array(row.map(|word| f64::from(f32::from_bits(word)))))
        .collect())
}

fn read_mask(
    scene: &Value,
    base: &Path,
    reference: Option<&Value>,
    label: &str,
    vertex_count: usize,
) -> Result<Option<Vec<f64>>> {
    let Some(reference) = reference else {
        return Ok(None);
    };
    let buffer = column_buffer(scene, reference, "f32").with_context(|| label.to_owned())?;
    // Reject known size mismatches before allocating or reading the mask.
    let weight_error = || format!("{label} needs one weight in [0, 1] per vertex");
    ensure!(
        buffer.len().is_none_or(|len| len == vertex_count),
        weight_error()
    );
    let words = column_words(&buffer, base).with_context(|| label.to_owned())?;
    let weights: Vec<f64> = words
        .into_iter()
        .map(|word| f64::from(f32::from_bits(word)))
        .collect();
    ensure!(
        weights.len() == vertex_count && weights.iter().all(|v| (0. ..=1.).contains(v)),
        weight_error()
    );
    Ok(Some(weights))
}

#[derive(Default)]
struct Placements {
    translations: Vec<DVec3>,
    rotations: Vec<DQuat>,
    scales: Vec<DVec3>,
}

/// The authored fragment keeps numeric instance columns typed until output.
#[derive(Default)]
pub struct Fragment {
    pub nodes: Vec<Value>,
    pub buffers: BTreeMap<String, Column>,
}

impl Fragment {
    pub fn into_inline(self) -> Result<Value> {
        if self.nodes.is_empty() {
            return Ok(json!({}));
        }
        let nodes = Value::Array(self.nodes);
        let buffers = serde_json::to_value(self.buffers)?;
        Ok(Value::Object(Map::from_iter([
            ("buffers".into(), buffers),
            ("nodes".into(), nodes),
        ])))
    }
}

#[derive(Serialize)]
#[serde(tag = "type", content = "data", rename_all = "lowercase")]
pub enum Column {
    Vec3(Vec<DVec3>),
    Vec4(Vec<DQuat>),
    U32(Vec<u32>),
}

impl Column {
    pub fn layout(&self) -> BufferType {
        match self {
            Self::Vec3(_) => BufferType::Vec3,
            Self::Vec4(_) => BufferType::Vec4,
            Self::U32(_) => BufferType::U32,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Vec3(rows) => rows.len(),
            Self::Vec4(rows) => rows.len(),
            Self::U32(rows) => rows.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn pack(&self) -> Result<(u32, Vec<u8>)> {
        let layout = self.layout();
        let count = u32::try_from(self.len()).context("element count must fit u32")?;
        let mut packed = Vec::with_capacity(self.len() * layout.width() * 4);
        let mut push = |number| -> Result<()> {
            packed.extend_from_slice(&layout.word(number)?.to_le_bytes());
            Ok(())
        };
        match self {
            Self::Vec3(rows) => {
                for component in rows.iter().flat_map(|row| row.to_array()) {
                    push(RowNumber::Float(component))?;
                }
            }
            Self::Vec4(rows) => {
                for component in rows.iter().flat_map(|row| row.to_array()) {
                    push(RowNumber::Float(component))?;
                }
            }
            Self::U32(rows) => {
                for &index in rows {
                    packed.extend_from_slice(&index.to_le_bytes());
                }
            }
        }
        Ok((count, packed))
    }
}

pub fn evaluate(scene: &Value, options: Value, base: &Path) -> Result<Fragment> {
    let o: Options = serde_json::from_value(options)?;
    ensure!(
        !o.name.trim().is_empty() && !o.name.contains(['.', '/']),
        "supply a name without . or /"
    );
    ensure!(
        o.density >= 0. && o.distance_min >= 0.,
        "density and distance_min must be nonnegative"
    );
    let meshes = &scene["geometry"];
    let mesh = meshes
        .get(&o.geometry)
        .context("geometry must name the sampled mesh")?;
    let mut expanded;
    let mesh = if mesh.get("geo").is_some() || mesh.get("std").is_some() {
        expanded = json!({"geometry":{"surface":mesh}});
        crate::expand_scene(&mut expanded, base)?;
        &expanded["geometry"]["surface"]
    } else {
        mesh
    };
    let weighted = matches!(o.instance, PrototypeInput::Weighted(_));
    let mut cumulative = Vec::new();
    let prototypes = match &o.instance {
        PrototypeInput::Single(name) => vec![Prototype::resolve(scene, name)?],
        PrototypeInput::Weighted(entries) => {
            let mut total = 0.;
            let prototypes = entries
                .iter()
                .map(|entry| {
                    ensure!(entry.weight >= 0., "prototype weights must be nonnegative");
                    total += entry.weight;
                    cumulative.push(total);
                    Prototype::resolve(scene, &entry.instance)
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                total.is_finite() && total > 0.,
                "prototype weights need a positive finite total"
            );
            prototypes
        }
    };
    let rotation = o
        .rotation
        .as_ref()
        .map(|r| Ok::<_, anyhow::Error>((r, rotation_up(r)?, yaw_range(r)?)))
        .transpose()?;
    if let Some((r, _, _)) = rotation {
        ensure!(r.tilt >= 0., "rotation.tilt must be nonnegative");
    }
    let scale = o.scale.as_ref().map(|scale| match *scale {
        Scale::Fixed(value) => [value, value],
        Scale::Range(range) => range,
    });
    if let Some([min, max]) = scale {
        ensure!(
            0. <= min && min <= max && max <= f64::from(f32::MAX),
            "scale must be a nonnegative number or an ordered nonnegative f32 range"
        );
    }
    ensure!(
        mesh.get("topology")
            .and_then(Value::as_str)
            .unwrap_or("triangles")
            == "triangles",
        "scatter requires triangulated geometry"
    );
    let positions = read_vec3(scene, base, &mesh["attributes"]["POSITION"])?;
    let normals = match (&rotation, mesh["attributes"].get("NORMAL")) {
        (Some((r, _, _)), Some(reference)) if matches!(r.align, Alignment::Normal) => {
            let normals = read_vec3(scene, base, reference).context("NORMAL")?;
            ensure!(
                normals.len() == positions.len(),
                "NORMAL needs one finite vector per vertex"
            );
            Some(normals)
        }
        _ => None,
    };
    let indices: Vec<usize> = match mesh.get("indices").filter(|v| !v.is_null()) {
        Some(indices) => geometry_words(scene, base, indices, "u32")?
            .into_iter()
            .map(|index| index as usize)
            .collect(),
        None => (0..positions.len()).collect(),
    };
    if let Some(counts) = mesh.get("face_vertex_counts").filter(|v| !v.is_null()) {
        let counts = counts
            .as_array()
            .context("face_vertex_counts must be an array")?;
        for (face, count) in counts.iter().enumerate() {
            ensure!(
                count.as_u64() == Some(3),
                "scatter requires triangulated geometry: geometry {:?} face {face} has {count} corners, expected 3",
                o.geometry
            );
        }
        let corners = counts.len() * 3;
        ensure!(
            counts.is_empty() || corners == indices.len(),
            "geometry {:?}: face_vertex_counts cover {corners} of {} corners",
            o.geometry,
            indices.len()
        );
    }
    ensure!(
        indices.len() % 3 == 0 && indices.iter().all(|i| *i < positions.len()),
        "supply valid triangle indices"
    );
    let density_mask = read_mask(
        scene,
        base,
        o.density_mask.as_ref(),
        "density_mask",
        positions.len(),
    )?;
    let scale_mask = read_mask(
        scene,
        base,
        o.scale_mask.as_ref(),
        "scale_mask",
        positions.len(),
    )?;
    let triangle = |face: usize| {
        let corners = &indices[face * 3..][..3];
        let vertices = [0, 1, 2].map(|i| positions[corners[i]]);
        let weights = [0, 1, 2].map(|i| density_mask.as_ref().map_or(1., |m| m[corners[i]]));
        (vertices, weights, weights.into_iter().fold(0., f64::max))
    };
    // A Poisson stream draws against the face maximum before mask or spacing rejection.
    // Admit the whole request before advancing even the first stream.
    const MAX_EXPECTED_CANDIDATES: usize = 1_000_000;
    let workload = |[a, b, c]: [DVec3; 3], upper: f64| {
        let area = 0.5 * (b - a).cross(c - a).length();
        (area * upper, area * o.density * upper)
    };
    let mut expected = 0.;
    for face in 0..indices.len() / 3 {
        let (vertices, _, upper) = triangle(face);
        expected += workload(vertices, upper).1;
        ensure!(
            expected <= MAX_EXPECTED_CANDIDATES as f64,
            "scatter exceeds the limit of {MAX_EXPECTED_CANDIDATES} expected candidates; reduce density or check the surface units"
        );
    }
    let mut placements: Vec<_> = prototypes.iter().map(|_| Placements::default()).collect();
    let has_scale = scale.is_some() || scale_mask.is_some();
    let mut place = |stream: &FaceStream, point: Candidate| {
        if !weighted && rotation.is_none() && !has_scale {
            placements[0].translations.push(point.position);
            return true;
        }
        // The key is fixed before either density or spacing can discard a point.
        // Draw every channel in a fixed order so enabling one leaves the others alone.
        let mut attributes = Random(stream.key() ^ 0xd1b54a32d192ed03);
        let [variant_draw, yaw_draw, tilt_draw, azimuth_draw, scale_draw] =
            std::array::from_fn(|_| attributes.draw());
        let variant = cumulative.last().map_or(0, |total| {
            let choice = (variant_draw * total).min(total.next_down());
            cumulative
                .partition_point(|weight| *weight <= choice)
                .min(cumulative.len() - 1)
        });
        let corners = &indices[point.face * 3..][..3];
        let size = has_scale.then(|| {
            let [min, max] = scale.unwrap_or([1., 1.]);
            let weight = scale_mask
                .as_ref()
                .map_or(1., |m| point.interpolate([0, 1, 2].map(|i| m[corners[i]])));
            (min * (1. - scale_draw) + max * scale_draw) * weight
        });
        if size == Some(0.) && matches!(prototypes[variant], Prototype::Asset(_)) {
            return false;
        }
        let batch = &mut placements[variant];
        batch.translations.push(point.position);
        if let Some((r, up, [min, max])) = rotation {
            let align = match r.align {
                Alignment::Up => up,
                Alignment::Normal => {
                    let [a, b, c] = [0, 1, 2].map(|i| positions[corners[i]]);
                    normals
                        .as_ref()
                        .and_then(|n| {
                            point
                                .interpolate([0, 1, 2].map(|i| n[corners[i]]))
                                .try_normalize()
                        })
                        .or_else(|| (b - a).cross(c - a).try_normalize())
                        .unwrap_or(up)
                }
            };
            let yaw = min * (1. - yaw_draw) + max * yaw_draw;
            let azimuth = azimuth_draw * std::f64::consts::TAU;
            let tilt_axis = DVec3::new(azimuth.cos(), 0., azimuth.sin());
            let tilt = DQuat::from_axis_angle(tilt_axis, r.tilt * tilt_draw);
            let orient = between(up, align) * between(DVec3::Y, up);
            batch
                .rotations
                .push((orient * DQuat::from_rotation_y(yaw) * tilt).normalize());
        }
        if let Some(size) = size {
            batch.scales.push(DVec3::splat(size));
        }
        true
    };
    let mut streams = Vec::new();
    for face in 0..indices.len() / 3 {
        let ([a, b, c], weights, upper) = triangle(face);
        let (rate, limit) = workload([a, b, c], upper);
        let mut stream = FaceStream::new(face, o.seed, rate, limit);
        if o.distance_min > 0. {
            if stream.advance(weights, upper) {
                streams.push(stream);
            }
        } else {
            while stream.advance(weights, upper) {
                place(&stream, stream.point([a, b, c]));
            }
        }
    }

    if o.distance_min > 0. {
        // Merge the face streams in density-independent arrival order. Each
        // active face contributes one head, even when it has millions of
        // candidates. Only accepted points go into the grid and output.
        let mut streams = BinaryHeap::from(streams);
        let mut grid = SpacingGrid::new(o.distance_min);
        while let Some(mut stream) = streams.peek_mut() {
            let (vertices, weights, upper) = triangle(stream.face);
            let point = stream.point(vertices);
            grid.insert_if(point.position, || place(&stream, point));
            if !stream.advance(weights, upper) {
                std::collections::binary_heap::PeekMut::pop(stream);
            }
        }
    }
    let mut fragment = Fragment::default();
    for (i, (prototype, batch)) in prototypes.into_iter().zip(placements).enumerate() {
        let count = batch.translations.len();
        if count == 0 {
            continue;
        }
        let mut name = format!("{}_instances", o.name);
        if weighted {
            name.push_str(&format!("_{i}"));
        }
        let mut attributes = Map::new();
        let mut add_column = |semantic: &str, column: Column| {
            if !column.is_empty() {
                let key = format!("{name}_{semantic}");
                attributes.insert(semantic.into(), Value::String(key.clone()));
                fragment.buffers.insert(key, column);
            }
        };
        add_column("TRANSLATION", Column::Vec3(batch.translations));
        add_column("ROTATION", Column::Vec4(batch.rotations));
        add_column("SCALE", Column::Vec3(batch.scales));
        let node = match prototype {
            Prototype::Mesh(geometry) => {
                if weighted {
                    let variant = u32::try_from(i).context("prototype index must fit u32")?;
                    add_column("variant", Column::U32(vec![variant; count]));
                }
                json!({
                    "name":name,"type":"mesh","geometry":geometry,"instances":{"attributes":attributes}
                })
            }
            Prototype::Asset(asset) => {
                let mut asset = asset.clone();
                rename_subtree(&mut asset, &format!("{name}_asset"));
                json!({"name":name,"instances":{"attributes":attributes},"children":[asset]})
            }
        };
        fragment.nodes.push(node);
    }
    Ok(fragment)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> Value {
        json!({
            "scene": {
                "geometry": {
                    "surface": {
                        "attributes": {"POSITION": "positions"},
                        "indices": "indices"
                    },
                    "prototype": {"std": "box"}
                },
                "buffers": {
                    "positions": {"type": "vec3", "data": [[0,0,0],[1,0,0],[0,0,1],[1,0,1]]},
                    "indices": {"type": "u32", "data": [0,1,2,1,3,2]}
                }
            },
            "name": "plants",
            "geometry": "surface",
            "instance": "prototype",
            "density": 32,
            "seed": 7
        })
    }

    fn scatter(options: &Value) -> Result<String> {
        let mut options = options.clone();
        let scene = options.as_object_mut().unwrap().remove("scene").unwrap();
        let fragment = evaluate(&scene, options, Path::new("."))?;
        Ok(serde_json::to_string(&fragment.into_inline()?)?)
    }

    fn result(options: &Value) -> Value {
        serde_json::from_str(&scatter(options).unwrap()).unwrap()
    }

    fn column<T: serde::de::DeserializeOwned>(
        result: &Value,
        node: &str,
        semantic: &str,
    ) -> Vec<T> {
        serde_json::from_value(result["buffers"][format!("{node}_{semantic}")]["data"].clone())
            .unwrap()
    }

    const NODE: &str = "plants_instances";
    const TOLERANCE: f64 = 1e-9;

    #[test]
    fn candidate_budget_covers_all_faces_before_spacing() {
        let mut options = options();
        // Two half-unit triangles fit separately and exceed the budget together.
        options["density"] = json!(1_500_000);
        for spacing in [0., 10.] {
            options["distance_min"] = json!(spacing);
            assert!(
                scatter(&options)
                    .unwrap_err()
                    .to_string()
                    .contains("expected candidates")
            );
        }
        options["density_mask"] = json!({"type":"f32","data":[0,0,0,0]});
        assert!(scatter(&options).is_ok());
    }

    #[test]
    fn placement_positions_are_independent_of_optional_controls() {
        let mut options = options();
        for spacing in [0., 0.08] {
            options["distance_min"] = json!(spacing);
            let expected = column::<DVec3>(&result(&options), NODE, "TRANSLATION");
            for (field, value) in [
                ("scale", json!(1)),
                ("rotation", json!({"yaw":true,"tilt":0.4})),
                ("scale_mask", json!({"type":"f32","data":[0,1,0,1]})),
                ("instance", json!([{"instance":"prototype"}])),
            ] {
                let mut controlled = options.clone();
                controlled[field] = value;
                let node = if field == "instance" {
                    "plants_instances_0"
                } else {
                    NODE
                };
                let actual = column::<DVec3>(&result(&controlled), node, "TRANSLATION");
                assert!(!actual.is_empty());
                assert_eq!(actual.len(), expected.len(), "{field}, spacing {spacing}");
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert!(
                        actual.distance(*expected) < TOLERANCE,
                        "{field}, spacing {spacing}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn rotation_uses_xyzw_yaw_custom_up_and_bounded_tilt() {
        let mut options = options();
        let quarter_turn = std::f64::consts::FRAC_PI_2;
        options["rotation"] = json!({"yaw": [quarter_turn, quarter_turn]});
        for q in column::<DQuat>(&result(&options), NODE, "ROTATION") {
            assert!((q.length() - 1.).abs() < TOLERANCE);
            assert!((q * DVec3::X).distance(-DVec3::Z) < TOLERANCE);
            assert!((q * DVec3::Y).distance(DVec3::Y) < TOLERANCE);
        }

        options["rotation"] = json!({"align":"up","up":[0,0,2],"yaw":true,"tilt":0.25});
        let rotations = column::<DQuat>(&result(&options), NODE, "ROTATION");
        let angles: Vec<_> = rotations
            .iter()
            .map(|q| (*q * DVec3::Y).angle_between(DVec3::Z))
            .collect();
        assert!(angles.iter().all(|angle| *angle <= 0.25 + TOLERANCE));
        assert!(angles.iter().any(|angle| *angle > 0.16));
        assert!(
            rotations
                .iter()
                .any(|q| (*q * DVec3::X).distance(rotations[0] * DVec3::X) > 1.)
        );
    }

    #[test]
    fn normal_alignment_interpolates_curved_surface_and_handles_parallel_up() {
        let mut options = options();
        options["scene"]["buffers"]["positions"]["data"] =
            json!([[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 1, 1]]);
        options["scene"]["geometry"]["surface"]["attributes"]["NORMAL"] = json!("normals");
        options["scene"]["buffers"]["normals"] =
            json!({"type":"vec3","data":[[0,1,0],[0,1,0],[0,1,0],[-1,1,-1]]});
        options["rotation"] = json!({"align":"normal"});
        let fragment = result(&options);
        let positions = column::<DVec3>(&fragment, NODE, "TRANSLATION");
        let rotations = column::<DQuat>(&fragment, NODE, "ROTATION");
        assert!(positions.iter().any(|p| p.y > 0.1));
        assert!(positions.iter().any(|p| p.y == 0.));
        for (p, q) in positions.iter().zip(rotations) {
            let normal = DVec3::new(-p.y, 1., -p.y).normalize();
            assert!((q * DVec3::Y).distance(normal) < TOLERANCE);
            if p.y == 0. {
                assert!((q * DVec3::X).distance(DVec3::X) < TOLERANCE);
            }
        }

        // With no vertex normals, the first triangle winds opposite up.
        options["scene"]["geometry"]["surface"]["attributes"]
            .as_object_mut()
            .unwrap()
            .remove("NORMAL");
        for (p, q) in positions
            .iter()
            .zip(column::<DQuat>(&result(&options), NODE, "ROTATION"))
        {
            let normal = if p.y == 0. {
                -DVec3::Y
            } else {
                DVec3::new(1., -1., 1.).normalize()
            };
            assert!((q * DVec3::Y).distance(normal) < TOLERANCE);
        }
    }

    #[test]
    fn scale_is_uniform_and_mask_interpolates() {
        let mut options = options();
        options["scale"] = json!(2);
        for scale in column::<DVec3>(&result(&options), NODE, "SCALE") {
            assert!(scale.distance(DVec3::splat(2.)) < TOLERANCE);
        }

        let mask = json!({"type":"f32","data":[0,1,0,1]});
        options["scene"]["buffers"]["weights"] = mask.clone();
        options["scale_mask"] = json!("weights");
        let masked = result(&options);
        let points = column::<DVec3>(&masked, NODE, "TRANSLATION");
        for (point, scale) in points.iter().zip(column::<DVec3>(&masked, NODE, "SCALE")) {
            assert!(scale.distance(DVec3::splat(2. * point.x)) < TOLERANCE);
        }

        options["scale_mask"] = mask;
        options["scale"] = json!([2, 4]);
        let scales = column::<DVec3>(&result(&options), NODE, "SCALE");
        assert_eq!(points.len(), scales.len());
        assert!(points.iter().zip(scales).all(|(p, s)| {
            s.distance(DVec3::splat(s.x)) < TOLERANCE && (2. * p.x..=4. * p.x).contains(&s.x)
        }));
    }

    #[test]
    fn n_leaf_surface_accepts_named_masks_with_yaw_and_scale_jitter() {
        let options = json!({
            "scene": {
                "geometry": {
                    "surf": {
                        "attributes": {"POSITION": {"type":"vec3", "data":[
                            [5.4372, 0.2096, 7.0646], [5.4372, 0.2104, 7.3146],
                            [5.6872, 0.2184, 7.0646], [5.6872, 0.2186, 7.3146]
                        ]}},
                        "indices": {"type":"u32", "data":[0,1,2,1,3,2]}
                    },
                    "tree": {"std":"box"}
                },
                "buffers": {"forest_weight":{"type":"f32", "data":[0.7447,0.7895,1,1]}}
            },
            "name": "plants",
            "geometry": "surf",
            "instance": "tree",
            "density": 320,
            "seed": 5,
            "density_mask": "forest_weight",
            "rotation": {"yaw":true, "align":"up"},
            "scale": [0.7,1.2],
            "scale_mask": "forest_weight"
        });
        let fragment = result(&options);
        let rotations = column::<DQuat>(&fragment, NODE, "ROTATION");
        let scales = column::<DVec3>(&fragment, NODE, "SCALE");
        assert!(rotations.len() > 10);
        assert_eq!(rotations.len(), scales.len());
        assert!(
            rotations
                .iter()
                .all(|q| (*q * DVec3::Y).distance(DVec3::Y) < TOLERANCE)
        );
        assert!(
            rotations
                .iter()
                .any(|q| (*q * DVec3::X).distance(rotations[0] * DVec3::X) > 1.)
        );
        assert!(
            scales
                .iter()
                .all(|s| (0.7 * 0.7447 - 1e-6..=1.2).contains(&s.x))
        );
        assert!(scales.iter().any(|s| s.x < 0.7));
        assert!(scales.iter().any(|s| s.x > 1.0));
    }

    #[test]
    fn weighted_prototypes_write_original_variant_index() {
        let mut options = options();
        options["scene"]["geometry"]["other"] = json!({"std":"sphere"});
        options["instance"] = json!([
            {"instance":"prototype","weight":3},
            {"instance":"other"},
            {"instance":"other","weight":0},
        ]);
        options["density"] = json!(2000);
        let fragment = result(&options);
        let variants = |i| column::<u32>(&fragment, &format!("{NODE}_{i}"), "variant");
        assert_eq!(fragment["nodes"].as_array().unwrap().len(), 2);
        assert_eq!(fragment["nodes"][0]["geometry"], "prototype");
        assert_eq!(fragment["nodes"][1]["geometry"], "other");
        let (first, second) = (variants(0), variants(1));
        assert!(first.iter().all(|v| *v == 0));
        assert!(second.iter().all(|v| *v == 1));
        let share = first.len() as f64 / (first.len() + second.len()) as f64;
        assert!((0.70..0.80).contains(&share), "{share}");
    }

    #[test]
    fn tiny_spacing_keeps_distinct_buckets_at_nonzero_coordinates() {
        let mut grid = SpacingGrid::new(1e-20);
        for i in 0..1024 {
            let point = DVec3::new(1. + f64::from(i) / 1024., 1., 1.);
            assert!(grid.insert_if(point, || true));
            assert!(!grid.insert_if(point, || true));
        }
        assert_eq!(grid.buckets.len(), 1024);
    }

    #[test]
    fn spacing_matches_pairwise_search_near_cell_boundaries() {
        let unit = 2_f64.powi(-70);
        for distance in [unit, 0.75 * unit, 2_f64.powi(-600), f64::from_bits(2)] {
            let mut grid = SpacingGrid::new(distance);
            let near = grid.width * (1_u64 << 53) as f64;
            let mut accepted = Vec::<DVec3>::new();
            for x in [
                1.,
                -1.,
                near,
                -near,
                near.next_down(),
                (-near).next_up(),
                0.,
            ] {
                for y in [-distance, -distance / 2., -0., 0., distance / 2., distance] {
                    let point = DVec3::new(x, y, 0.);
                    let expected = accepted.iter().all(|other| {
                        let delta = point - *other;
                        delta.x.hypot(delta.y) >= distance
                    });
                    assert_eq!(grid.insert_if(point, || true), expected, "{point:?} at {distance}");
                    if expected {
                        accepted.push(point);
                    }
                }
            }
        }
    }

    #[test]
    fn zero_scale_assets_leave_spacing_available() {
        let mut options = options();
        options["scene"]["nodes"] = json!([{"name":"tree","type":"asset","file":"tree.gltf"}]);
        options["instance"] = json!("tree");
        // Coincident triangles have independent mask values and share one spacing radius.
        options["scene"]["buffers"]["positions"]["data"] = json!([
            [0, 0, 0],
            [1, 0, 0],
            [0, 0, 1],
            [0, 0, 0],
            [1, 0, 0],
            [0, 0, 1]
        ]);
        options["scene"]["buffers"]["indices"]["data"] = json!([0, 1, 2, 3, 4, 5]);
        options["distance_min"] = json!(2);
        for weights in [[0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0]] {
            options["scale_mask"] = json!({"type":"f32","data":weights});
            let fragment = result(&options);
            assert_eq!(
                fragment["buffers"][format!("{NODE}_TRANSLATION")]["data"]
                    .as_array()
                    .map_or(0, Vec::len),
                1
            );
            let scales = column::<DVec3>(&fragment, NODE, "SCALE");
            assert!(matches!(scales.as_slice(), [size] if size.abs_diff_eq(DVec3::ONE, TOLERANCE)));
        }
    }

    #[test]
    fn dense_scatter_only_allocates_for_the_surviving_placements() {
        let mut options = options();
        options["scene"]["buffers"]["positions"]["data"] = json!([[0, 0, 0], [2, 0, 0], [0, 1, 0]]);
        options["scene"]["buffers"]["indices"]["data"] = json!([0, 1, 2]);
        options["distance_min"] = json!(3);
        options["density"] = json!(100_000);
        // All candidates fall within one spacing radius. The old sampler
        // holds about 6 MiB of candidates even though just one can survive.
        let (fragment, peak) = crate::test_heap::peak(|| scatter(&options));
        eprintln!("dense scatter peak: {peak} bytes");
        assert!(peak < 128 * 1024, "dense scatter held {peak} bytes");

        let fragment: Value = serde_json::from_str(&fragment.unwrap()).unwrap();
        let dense = column::<DVec3>(&fragment, NODE, "TRANSLATION");
        assert_eq!(dense.len(), 1);
        options["density"] = json!(100);
        let sparse = column::<DVec3>(&result(&options), NODE, "TRANSLATION");
        assert_eq!(sparse.len(), 1);
        assert!(dense[0].distance(sparse[0]) < TOLERANCE);
    }

    #[test]
    fn density_preserves_rotation_scale_and_variant_across_faces() {
        let mut options = options();
        options["scene"]["geometry"]["other"] = json!({"std":"sphere"});
        options["instance"] = json!([{"instance":"prototype","weight":3},{"instance":"other"}]);
        options["rotation"] = json!({"yaw":true,"align":"normal","tilt":0.4});
        options["scale"] = json!([0.4, 2.]);
        options["density_mask"] = json!({"type":"f32","data":[0.3,0.8,0.6,1]});
        options["scale_mask"] = json!({"type":"f32","data":[1,0.6,0.8,0.2]});
        options["distance_min"] = json!(0.025);
        let rows = |options: &Value| {
            let fragment = result(options);
            (0..2)
                .flat_map(|i| {
                    let node = format!("{NODE}_{i}");
                    let p = column::<DVec3>(&fragment, &node, "TRANSLATION");
                    let q = column::<DQuat>(&fragment, &node, "ROTATION");
                    let s = column::<DVec3>(&fragment, &node, "SCALE");
                    let v = column::<u32>(&fragment, &node, "variant");
                    assert_eq!([q.len(), s.len(), v.len()], [p.len(); 3]);
                    p.into_iter()
                        .zip(q)
                        .zip(s)
                        .zip(v)
                        .map(|(((p, q), s), v)| (p, q, s, v))
                })
                .collect::<Vec<_>>()
        };
        options["density"] = json!(140);
        let sparse = rows(&options);
        options["density"] = json!(420);
        let dense = rows(&options);
        assert!(sparse.iter().filter(|(p, ..)| p.x + p.z > 1.).count() > 10);
        assert!(sparse.iter().filter(|(p, ..)| p.x + p.z < 1.).count() > 10);
        assert!(dense.len() > sparse.len());
        for (p, q, s, v) in sparse {
            let (_, more_q, more_s, more_v) = dense
                .iter()
                .find(|(position, ..)| p.distance(*position) < TOLERANCE)
                .expect("every sparse point must survive increasing density");
            assert!(q.abs_diff_eq(*more_q, TOLERANCE));
            assert!(s.distance(*more_s) < TOLERANCE);
            assert_eq!(v, *more_v);
        }
    }

    #[test]
    fn asset_instances_keep_one_subtree_and_its_local_transforms() {
        let mut options = options();
        options["scene"]["nodes"] = json!([{"name":"sources","active":false,"children":[
            {"name":"asset","type":"asset","file":"tree.gltf","translation":[1,0,0],"scale":[2,1,1],
             "children":[{"name":"branch","type":"mesh","geometry":"prototype","translation":[0,1,0]}]}
        ]}]);
        options["instance"] = json!("asset");
        let quarter_turn = std::f64::consts::FRAC_PI_2;
        options["rotation"] = json!({"yaw":[quarter_turn,quarter_turn]});
        options["scale"] = json!(3);
        let fragment = result(&options);
        let group = &fragment["nodes"][0];
        let children = group["children"].as_array().unwrap();
        assert_eq!(children.len(), 1);
        let copy = &children[0];
        assert_eq!(copy["file"], "tree.gltf");
        assert_eq!(copy["name"], format!("{NODE}_asset"));
        assert_eq!(copy["children"][0]["name"], format!("{NODE}_asset_0"));
        let row = |semantic: &str| {
            let name = group["instances"]["attributes"][semantic].as_str().unwrap();
            fragment["buffers"][name]["data"][0].clone()
        };
        let read = |value: &Value| serde_json::from_value::<DVec3>(value.clone()).unwrap();
        let rotation: DQuat = serde_json::from_value(row("ROTATION")).unwrap();
        let offset = rotation
            * (read(&row("SCALE"))
                * (read(&copy["translation"])
                    + read(&copy["scale"]) * read(&copy["children"][0]["translation"])));
        assert!(offset.distance(DVec3::new(0., 3., -3.)) < TOLERANCE);

        options["scene"]["nodes"][0]["children"][0]["animation"] = json!([{}]);
        assert!(format!("{:#}", scatter(&options).unwrap_err()).contains("must be static"));
    }

    #[test]
    fn asset_prototypes_refuse_children_that_are_not_nodes() {
        let mut options = options();
        for child in [json!(0), json!("branch"), json!([]), json!(null)] {
            options["scene"]["nodes"] = json!([{"name":"asset","type":"asset","file":"tree.gltf","children":[child]}]);
            options["instance"] = json!("asset");
            let error = format!("{:#}", scatter(&options).unwrap_err());
            assert!(error.contains("scatter asset subtrees hold node objects"), "{error}");
        }
    }

    #[test]
    fn asset_prototypes_reject_scene_tracks_and_clips_that_target_the_subtree() {
        let mut options = options();
        options["scene"]["nodes"] = json!([
            {"name":"asset","type":"asset","file":"tree.gltf","children":[
                {"name":"branch","type":"mesh","geometry":"prototype"}
            ]},
            {"name":"other","type":"asset","file":"birch.gltf"}
        ]);
        options["instance"] = json!("asset");
        options["scene"]["animation"] = json!([{"clip":{"target":"other","index":0}}]);
        assert!(scatter(&options).is_ok());
        options["density"] = json!(0);
        for (target, layer) in [
            (
                "branch",
                json!({"tracks":[{"path":["nodes","branch","translation"],
                    "keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}),
            ),
            (
                "asset",
                json!({"tracks":[{"path":["nodes","asset","nodes","trunk","translation"],
                    "keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}),
            ),
            ("asset", json!({"clip":{"target":"asset","index":0}})),
        ] {
            options["scene"]["animation"] = json!([{"clip":{"target":"other","index":0}}, layer]);
            let error = format!("{:#}", scatter(&options).unwrap_err());
            assert!(error.contains("\"asset\""), "{error}");
            assert!(error.contains(&format!("\"{target}\"")), "{error}");
            assert!(
                error.contains("animated prototypes are not supported yet"),
                "{error}"
            );
        }
    }

    #[test]
    fn asset_prototypes_reject_ancestor_tracks_that_target_the_subtree() {
        let mut options = options();
        options["scene"]["nodes"] = json!([{
            "name":"source",
            "children":[{"name":"asset","type":"asset","file":"tree.gltf","children":[
                {"name":"branch","type":"mesh","geometry":"prototype"}
            ]}],
            "animation":[{"tracks":[{"path":["children","asset","children","branch","translation"],
                "keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}]
        }]);
        options["instance"] = json!("asset");
        options["density"] = json!(0);
        let error = format!("{:#}", scatter(&options).unwrap_err());
        assert!(error.contains("\"asset\""), "{error}");
        assert!(error.contains("\"branch\""), "{error}");
        assert!(
            error.contains("animated prototypes are not supported yet"),
            "{error}"
        );
    }

    #[test]
    fn explicit_triangle_counts_scatter_the_same_points() {
        let mut options = options();
        let points = |options: &Value| {
            let result: Value = serde_json::from_str(&scatter(options).unwrap()).unwrap();
            serde_json::from_value::<Vec<DVec3>>(
                result["buffers"]["plants_instances_TRANSLATION"]["data"].clone(),
            )
            .unwrap()
        };
        let implicit = points(&options);
        options["scene"]["geometry"]["surface"]["face_vertex_counts"] = json!([3, 3]);
        let explicit = points(&options);
        assert!(!implicit.is_empty());
        assert_eq!(explicit.len(), implicit.len());
        for (actual, expected) in explicit.iter().zip(implicit) {
            assert!(actual.distance(expected) < 1e-9);
        }
    }

    #[test]
    fn density_and_scale_masks_use_named_and_inline_buffer_views() {
        let mut options = options();
        assert_ne!(scatter(&options).unwrap(), "{}");

        let file = tempfile::NamedTempFile::new().unwrap();
        let bytes: Vec<_> = [1.0f32, 0., 0., 0., 0., 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        std::fs::write(file.path(), bytes).unwrap();
        let view = json!({"type": "f32", "file": file.path(), "offset": 4, "count": 4});
        options["scene"]["buffers"]["weights"] = view.clone();
        options["density_mask"] = json!("weights");
        assert_eq!(scatter(&options).unwrap(), "{}");

        options["density_mask"] = view.clone();
        assert_eq!(scatter(&options).unwrap(), "{}");

        options["density_mask"] = json!({"type": "f32", "data": [0, 0, 0]});
        let error = scatter(&options).unwrap_err().to_string();
        assert!(error.contains("one weight in [0, 1] per vertex"), "{error}");

        options["density_mask"] = json!([0, 0, 0, 0]);
        let error = scatter(&options).unwrap_err();
        assert!(format!("{error:#}").contains("f32 buffer name or inline buffer object"));

        options.as_object_mut().unwrap().remove("density_mask");
        for mask in [json!("weights"), view] {
            options["scale_mask"] = mask;
            let fragment = result(&options);
            let scales = column::<DVec3>(&fragment, NODE, "SCALE");
            assert!(!scales.is_empty());
            assert!(scales.iter().all(|scale| scale.length() < TOLERANCE));
        }
        options["scale_mask"] = json!({"type": "f32", "data": [0, 0, 0]});
        let error = scatter(&options).unwrap_err().to_string();
        assert!(
            error.contains("scale_mask needs one weight in [0, 1] per vertex"),
            "{error}"
        );

        options["scale_mask"] = json!([0, 0, 0, 0]);
        let error = scatter(&options).unwrap_err();
        assert!(format!("{error:#}").contains("f32 buffer name or inline buffer object"));
    }

    #[test]
    fn density_and_scale_masks_decode_zero_initialized_dense_buffers() {
        assert_zero_masks(json!({"type":"f32","dims":[4,1,1]}));
    }

    #[test]
    fn scatter_on_empty_triangle_mesh_has_no_placements() {
        let mut options = options();
        for name in ["positions", "indices"] {
            options["scene"]["buffers"][name]["data"] = json!([]);
        }
        assert_eq!(result(&options), json!({}));
    }

    #[test]
    fn scatter_reads_only_the_dense_index_view() {
        let mut options = options();
        let expected = result(&options);
        let file = tempfile::NamedTempFile::new().unwrap();
        let bytes: Vec<_> = [99u32, 0, 1, 2, 1, 3, 2, 99]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        std::fs::write(file.path(), bytes).unwrap();
        options["scene"]["buffers"]["indices"] =
            json!({"type":"u32","file":file.path(),"offset":4,"dims":[6,1,1]});
        assert_eq!(result(&options), expected);
    }

    #[test]
    fn scatter_rejects_file_view_fields_on_inline_positions() {
        for field in ["offset", "count"] {
            let mut options = options();
            options["scene"]["buffers"]["positions"][field] = json!(4);
            assert!(scatter(&options).is_err(), "accepted inline {field}");
        }
    }

    #[test]
    fn density_and_scale_masks_read_only_the_dense_file_view() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let bytes: Vec<_> = [1.0f32, 0., 0., 0., 0., 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        std::fs::write(file.path(), bytes).unwrap();
        assert_zero_masks(json!({"type":"f32","dims":[4,1,1],"file":file.path(),"offset":4}));
    }

    fn assert_zero_masks(mask: Value) {
        let mut options = options();
        options["scene"]["buffers"]["weights"] = mask.clone();
        options["density_mask"] = json!("weights");
        let fragment = result(&options);
        assert!(fragment.get("nodes").is_none());

        options.as_object_mut().unwrap().remove("density_mask");
        options["scale_mask"] = mask;
        let scales = column::<DVec3>(&result(&options), NODE, "SCALE");
        assert!(!scales.is_empty());
        assert!(scales.iter().all(|scale| scale.length() < TOLERANCE));
    }

    #[test]
    fn scatter_rejects_nontriangular_faces_and_incomplete_counts() {
        let mut options = options();
        options["scene"]["geometry"]["surface"]["face_vertex_counts"] = json!([3, 4]);
        let error = scatter(&options).unwrap_err().to_string();
        assert!(error.contains("face 1 has 4 corners"), "{error}");

        options["scene"]["geometry"]["surface"]["face_vertex_counts"] = json!([3]);
        let error = scatter(&options).unwrap_err().to_string();
        assert!(error.contains("cover 3 of 6 corners"), "{error}");
    }

    #[test]
    fn volume_points_are_repeatable_and_inside_closed_mesh() -> Result<()> {
        let mesh = crate::modelling::wall_tests::shape("box", json!({"size":[0.6,0.28,0.24]}));
        let first = super::volume_points(&mesh, 6, 7)?;
        let second = super::volume_points(&mesh, 6, 7)?;
        let other = super::volume_points(&mesh, 6, 8)?;
        assert_eq!(first, second);
        assert_ne!(first, other);
        assert_eq!(first.len(), 6);
        for p in &first {
            assert!(p.x.abs() < 0.3 && p.y.abs() < 0.14 && p.z.abs() < 0.12, "{p:?}");
        }
        Ok(())
    }

    #[test]
    fn volume_points_reject_zero_count_and_open_mesh() {
        let closed = crate::modelling::wall_tests::shape("box", json!({"size":[1,1,1]}));
        assert!(super::volume_points(&closed, 0, 0).is_err());
        let mut open = closed;
        open.faces.pop();
        assert!(super::volume_points(&open, 2, 0).is_err());
    }
}

/// Sample `count` points uniformly inside a closed triangle mesh with `seed`.
pub fn volume_points(mesh: &crate::modelling::Mesh, count: usize, mut seed: u64) -> Result<Vec<DVec3>> {
    const MAX_VOLUME_POINTS: usize = 1_000_000;
    ensure!(count > 0, "volume scatter needs a positive count");
    ensure!(
        count <= MAX_VOLUME_POINTS,
        "volume scatter exceeds the limit of {MAX_VOLUME_POINTS} points"
    );
    mesh.validate_in(&vork_limits::host::Budget::new(usize::MAX))?;
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = -lo;
    for p in &mesh.positions {
        let p = DVec3::from_array(p.map(f64::from));
        lo = lo.min(p);
        hi = hi.max(p);
    }
    ensure!(
        lo.is_finite() && hi.is_finite() && (hi - lo).min_element() > 0.,
        "volume scatter needs a closed mesh with positive extent"
    );
    // SplitMix64; use the high 53 bits for a uniform binary64 fraction.
    let mut uniform = || {
        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count.saturating_mul(1024) {
        let p = lo + (hi - lo) * DVec3::new(uniform(), uniform(), uniform());
        let angle: f64 = mesh
            .faces
            .iter()
            .map(|f| {
                let [a, b, c] = f
                    .map(|index| DVec3::from_array(mesh.positions[index as usize].map(f64::from)))
                    .map(|q| q - p);
                let denom = a.length() * b.length() * c.length()
                    + a.dot(b) * c.length()
                    + b.dot(c) * a.length()
                    + c.dot(a) * b.length();
                2. * a.dot(b.cross(c)).atan2(denom)
            })
            .sum();
        if angle.abs() > std::f64::consts::TAU {
            samples.push(p);
            if samples.len() == count {
                return Ok(samples);
            }
        }
    }
    anyhow::bail!("could not sample {count} interior points in this mesh's bounds")
}
