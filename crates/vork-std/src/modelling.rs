//! Local-space mesh data at the boundary between the host resolver and geo.
mod bevel;
mod channels;
pub use channels::{Channels, MissingChannels, Named};
#[cfg(test)]
mod boolean_tests;
#[cfg(test)]
mod bevel_count_tests;
#[cfg(test)]
mod bevel_design_tests;
mod connectivity;
pub mod fracture;
mod priority;
#[cfg(test)]
pub(crate) mod wall_tests;
use anyhow::{Context, Result, ensure};
pub use bevel::run as bevel;

#[cfg(test)]
fn test_bevel(
    mesh: &Mesh, operand: &GeometryOperand, width: f64, segments: u32, angle: f64,
    budget: &vork_limits::host::Budget,
) -> Result<Mesh> {
    bevel(mesh, operand, width, segments, angle, budget).map(|(mesh, _charge)| mesh)
}

use glam::{DMat3, DMat4, DQuat, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use vork_manifold::{Operation, Solid};
use vork_scene::libraries::modelling::{BooleanOperation, GeometryOperand};

#[derive(Clone, Serialize, Deserialize)]
pub struct Channel {
    pub width: usize,
    pub values: Vec<[f32; 4]>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub vertex_ids: Vec<u64>,
    pub faces: Vec<[u32; 3]>,
    pub slots: Vec<u32>,
    pub slot_count: u32,
    pub channels: Channels,
    pub missing: MissingChannels,
}

/// An operand's rotation and scale, and its translation.
fn placement(operand: &GeometryOperand) -> Result<(DMat4, DVec3)> {
    let GeometryOperand::Placed { transform, .. } = operand else {
        return Ok((DMat4::IDENTITY, DVec3::ZERO));
    };
    let q = DQuat::from_array(transform.resolved_rotation().map(f64::from));
    let scale = DVec3::from_array(transform.scale.map(f64::from));
    ensure!(
        q.is_finite() && (q.length_squared() - 1.).abs() <= 1e-4,
        "supply a unit rotation quaternion"
    );
    ensure!(
        scale.is_finite() && scale.to_array().iter().all(|&x| x != 0.),
        "singular operand transform; give every scale component a nonzero finite value"
    );
    Ok((
        DMat4::from_scale_rotation_translation(scale, q.normalize(), DVec3::ZERO),
        DVec3::from_array(transform.translation.map(f64::from)),
    ))
}

impl Mesh {
    /// Adopt live storage returned by a builder that does not carry its own
    /// reservation. Capacity includes the unused tail of each allocation.
    pub fn admit_resident<'a>(&self, room: &'a vork_limits::host::Budget) -> Result<vork_limits::host::Reservation<'a>> {
        use vork_limits::host::{Error, Phase};
        fn account<T>(phase: &mut Phase, values: &Vec<T>) -> Result<(), Error> {
            phase.array::<T>(values.capacity())?;
            Ok(())
        }
        let mut phase = Phase::default();
        account(&mut phase, &self.positions)?;
        account(&mut phase, &self.vertex_ids)?;
        account(&mut phase, &self.faces)?;
        account(&mut phase, &self.slots)?;
        account(&mut phase, &self.channels.0)?;
        account(&mut phase, &self.missing.0)?;
        for (name, channel) in &self.channels {
            phase.array::<u8>(name.capacity())?;
            account(&mut phase, &channel.values)?;
        }
        for (name, slots) in &self.missing {
            phase.array::<u8>(name.capacity())?;
            account(&mut phase, slots)?;
        }
        Ok(phase.reserve(room, "resident modelling mesh")?)
    }

    fn transform(&mut self, operand: &GeometryOperand) -> Result<()> {
        let (linear, translation) = placement(operand)?;
        self.apply_matrix(DMat4::from_translation(translation) * linear)
    }

    /// Apply an operand's rotation and scale, and return its translation:
    /// a builder that works in the operand's own frame adds it last, so its
    /// decisions do not depend on where the operand is placed.
    pub(crate) fn place(&mut self, operand: &GeometryOperand) -> Result<DVec3> {
        let (linear, translation) = placement(operand)?;
        if linear != DMat4::IDENTITY {
            self.apply_matrix(linear)?;
        }
        Ok(translation)
    }

    pub fn apply_matrix(&mut self, mat: DMat4) -> Result<()> {
        let linear = DMat3::from_mat4(mat);
        let determinant = linear.determinant();
        ensure!(
            mat.is_finite() && determinant.is_finite() && determinant != 0.,
            "singular operand transform; give every scale component a nonzero finite value"
        );
        for p in &mut self.positions {
            *p = mat
                .transform_point3(DVec3::from_array(p.map(f64::from)))
                .as_vec3()
                .to_array();
        }
        if determinant < 0. {
            for f in &mut self.faces {
                f.swap(1, 2);
            }
        }
        let normal_matrix = linear.inverse().transpose();
        if let Some(channel) = self.channels.get_mut("NORMAL") {
            for v in &mut channel.values {
                let n = normal_matrix * DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
                let n = n
                    .try_normalize()
                    .context("replace zero or nonfinite operand normals")?;
                *v = [n.x as f32, n.y as f32, n.z as f32, 0.];
            }
        }
        if let Some(channel) = self.channels.get_mut("TANGENT") {
            for v in &mut channel.values {
                let t = linear * DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
                *v = [
                    t.x as f32,
                    t.y as f32,
                    t.z as f32,
                    v[3] * determinant.signum() as f32,
                ];
            }
        }
        Ok(())
    }

    /// The checks `solid` makes, without building a kernel solid: for an
    /// output that is only written, not combined.
    pub(crate) fn validate_in(&self, room: &vork_limits::host::Budget) -> Result<()> {
        let (points, faces) = connectivity::topology_in(self, room)?;
        Self::with_streams(room, &points, &faces, |p, f| vork_manifold::validate(p, f, room))
    }

    #[cfg(test)]
    pub(crate) fn solid(&self) -> Result<Solid> {
        self.solid_in(&vork_limits::host::Budget::new(usize::MAX)).map(|(solid, _)| solid)
    }

    fn solid_in<'a>(&self, room: &'a vork_limits::host::Budget) -> Result<(Solid, vork_limits::host::Reservation<'a>)> {
        let (points, faces) = connectivity::topology_in(self, room)?;
        Self::import_topology(room, &points, &faces)
    }

    fn import_topology<'a>(room: &'a vork_limits::host::Budget, points: &[DVec3], faces: &[[usize; 3]]) -> Result<(Solid, vork_limits::host::Reservation<'a>)> {
        Self::with_streams(room, points, faces, |p, f| Solid::import_in(p, f, room))
    }

    fn validation_streams(phase: &mut vork_limits::host::Phase, points: usize, faces: usize) -> Result<(vork_limits::host::Entry<[f64; 3]>, vork_limits::host::Entry<[u64; 3]>)> {
        Ok((phase.array(points)?, phase.array(faces)?))
    }

    fn with_streams<T>(room: &vork_limits::host::Budget, points: &[DVec3], faces: &[[usize; 3]], consume: impl FnOnce(&[[f64; 3]], &[[u64; 3]]) -> Result<T>) -> Result<T> {
        let mut phase = vork_limits::host::Phase::default();
        let (positions, triangles) = Self::validation_streams(&mut phase, points.len(), faces.len())?;
        let mut reservation = phase.reserve(room, "mesh validation streams")?;
        let positions = reservation.fill(positions, |i| points[i].to_array())?;
        let triangles = reservation.fill(triangles, |i| faces[i].map(|v| v as u64))?;
        consume(&positions, &triangles)
    }

    // Resolve authored tangent frames against final normals. Generated corners
    // and sources without tangents use the final UV chart.
    fn finish(&mut self) -> Result<()> {
        let channel = |name: &str| self.channels.0.iter().position(|(key, _)| key == name);
        let uv = channel("TEXCOORD_0");
        let Some(tangent_channel) = channel("TANGENT") else { return Ok(()) };
        let normal_channel = channel("NORMAL").context("missing output normal stream")?;
        // Both emitters write three unique vertices per triangle. Each corner's
        // source frame can be read and replaced in the output array itself.
        for f in &self.faces {
            let [a, b, c] = f.map(|i| DVec3::from_array(self.positions[i as usize].map(f64::from)));
            let [u, v, w] = f.map(|i| {
                let x = uv.map_or([0.; 4], |uv| self.channels.0[uv].1.values[i as usize]);
                glam::DVec2::new(x[0] as f64, x[1] as f64)
            });
            let (ab, ac) = (b - a, c - a);
            let (du, dv) = (v - u, w - u);
            let determinant = du.perp_dot(dv);
            let tangent = (ab * dv.y - ac * du.y) * determinant.signum();
            let bitangent = (ac * du.x - ab * dv.x) * determinant.signum();
            let geometric = ab
                .cross(ac)
                .try_normalize()
                .context("packed modelling output contains a degenerate face")?;
            for &i in f {
                let n = &mut self.channels.0[normal_channel].1.values[i as usize];
                let normal = DVec3::new(n[0] as f64, n[1] as f64, n[2] as f64)
                    .try_normalize()
                    .unwrap_or(geometric);
                *n = [normal.x as f32, normal.y as f32, normal.z as f32, 0.];
                let frame = self.channels.0[tangent_channel].1.values[i as usize];
                let authored = DVec3::new(frame[0] as f64, frame[1] as f64, frame[2] as f64);
                let authored = (authored - normal * authored.dot(normal)).try_normalize();
                let t = authored
                    .or_else(|| (tangent - normal * tangent.dot(normal)).try_normalize())
                    .unwrap_or_else(|| normal.any_orthonormal_vector());
                let sign = if authored.is_some() && frame[3] != 0. {
                    frame[3].signum()
                } else if normal.cross(t).dot(bitangent) < 0. {
                    -1.
                } else {
                    1.
                };
                self.channels.0[tangent_channel].1.values[i as usize] = [t.x as f32, t.y as f32, t.z as f32, sign];
            }
        }
        Ok(())
    }

    pub fn material_ranges(&self) -> Vec<Value> {
        let mut ranges = Vec::new();
        let mut start = 0;
        while start < self.slots.len() {
            let slot = self.slots[start];
            let count = self.slots[start..]
                .iter()
                .take_while(|&&x| x == slot)
                .count();
            ranges.push(json!({"start":start*3,"count":count*3,"material_index":slot}));
            start += count;
        }
        // Preserve the trailing slot through ordinary buffer geometry even if no
        // face currently uses it. Interior gaps follow from the slot indices.
        if self.slot_count > 1 && !self.slots.contains(&(self.slot_count - 1)) {
            ranges.push(
                json!({"start":self.faces.len()*3,"count":0,"material_index":self.slot_count-1}),
            );
        }
        ranges
    }

    pub fn geometry(&self) -> Value {
        let mut attrs = json!({"POSITION":{"type":"vec3","data":self.positions}});
        for (name, ch) in self.channels.iter() {
            let kind = match ch.width {
                1 => "f32",
                2 => "vec2",
                3 => "vec3",
                4 => "vec4",
                _ => unreachable!(),
            };
            let data: Vec<_> = ch
                .values
                .iter()
                .map(|v| {
                    if ch.width == 1 {
                        json!(v[0])
                    } else {
                        json!(&v[..ch.width])
                    }
                })
                .collect();
            attrs[name.as_str()] = json!({"type":kind,"data":data});
        }
        let indices = self.faces.iter().flatten().collect::<Vec<_>>();
        json!({"attributes":attrs,"indices":{"type":"u32","data":indices},"material_ranges":self.material_ranges()})
    }
}

pub fn boolean(operation: BooleanOperation, inputs: Vec<(&GeometryOperand, Mesh)>) -> Result<Mesh> {
    boolean_in(operation, inputs, &vork_limits::host::Budget::new(usize::MAX))
}

pub fn boolean_in(
    operation: BooleanOperation,
    inputs: Vec<(&GeometryOperand, Mesh)>,
    room: &vork_limits::host::Budget,
) -> Result<Mesh> {
    ensure!(inputs.len() >= 2, "boolean needs at least two operands");
    let mut sources = BTreeMap::new();
    let mut solid_charges = Vec::new();
    let mut solids = Vec::new();
    let mut channels = BTreeMap::new();
    let mut slot_count = 0u32;
    let mut admitted = std::collections::BTreeSet::new();
    let mut names = BTreeMap::new();
    let mut extent = 0f32;
    for (index, (operand, mut mesh)) in inputs.into_iter().enumerate() {
        mesh.transform(operand)
            .with_context(|| operand.name().to_owned())?;
        extent = mesh.positions.iter().flatten().fold(extent, |m, x| m.max(x.abs()));
        ensure!(
            mesh.faces.len() == mesh.slots.len(),
            "invalid material slot domain"
        );
        for (name, ch) in mesh.channels.iter() {
            ensure!(
                ch.values.len() == mesh.positions.len() && (1..=4).contains(&ch.width),
                "invalid {name} channel domain"
            );
            let out = channels.entry(name.clone()).or_insert_with(|| Channel {
                width: ch.width,
                values: Vec::new(),
            });
            ensure!(
                out.width == ch.width,
                "{name} has incompatible operand widths"
            );
        }
        if mesh.channels.contains_key("TEXCOORD_0") {
            channels.entry("TANGENT".into()).or_insert(Channel {
                width: 4,
                values: Vec::new(),
            });
        }
        let (solid, charge) = mesh
            .solid_in(room)
            .with_context(|| format!("operand {}", operand.name()))?;
        let offset = slot_count;
        slot_count = slot_count
            .checked_add(mesh.slot_count)
            .context("too many material slots")?;
        // A repeated region has no further effect inside a union, intersection,
        // or the cutter set of a difference. Keep its public material slots.
        // Compare transformed geometry only after validating each operand.
        let cutter = matches!(operation, BooleanOperation::Difference) && index > 0;
        let mut digest = blake3::Hasher::new();
        for p in &mesh.positions {
            for x in p {
                digest.update(&x.to_bits().to_le_bytes());
            }
        }
        digest.update(&(mesh.positions.len() as u64).to_le_bytes());
        for f in &mesh.faces {
            for v in f {
                digest.update(&v.to_le_bytes());
            }
        }
        if !admitted.insert((cutter, *digest.finalize().as_bytes())) {
            continue;
        }
        if !mesh.faces.is_empty() {
            let id = solid
                .source_id()
                .context("kernel did not preserve the original mesh identity")?;
            sources.insert(id, (offset, mesh));
            names.insert(id, format!("inputs[{index}] ({})", operand.name()));
        }
        solid_charges.push(charge);
        solids.push(solid);
    }
    let op = match operation {
        BooleanOperation::Union => Operation::Union,
        BooleanOperation::Difference => Operation::Difference,
        BooleanOperation::Intersection => Operation::Intersection,
    };
    let exact = match solids.as_slice() {
        [only] => only.exact_in(room),
        _ => Solid::combine(&solids, op)
            .map_err(anyhow::Error::msg)?
            .exact_in(room),
    }?;
    drop(solids);
    drop(solid_charges);
    let refusal = |invalid: vork_manifold::Invalid| {
        let mut at: Vec<_> = invalid
            .sources
            .iter()
            .filter_map(|source| names.get(&source.original))
            .collect();
        at.sort();
        at.dedup();
        if at.is_empty() {
            return anyhow::Error::new(invalid);
        }
        let at = at.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" and ");
        if invalid.defect == vork_manifold::Defect::Contact {
            return anyhow::anyhow!(
                "{at} touch without overlapping: {}. The result's boundary would meet itself there along an edge or at a point, which a solid's cannot. Overlap them by a visible amount or move them apart",
                invalid.what
            );
        }
        anyhow::anyhow!(
            "{invalid}. The result has a feature finer than f32 precision (about {:.1e} m this far from the origin) where {at} meet: their surfaces come closer than that without coinciding. Move one so they either coincide exactly or stand clearly apart, or change its segment count so its vertices do not fall on the other's edges",
            extent as f64 * f32::EPSILON as f64,
        )
    };
    let packed = vork_manifold::pack_in(exact, room).map_err(refusal)?;
    // Coincident patches go to the earliest operand. The chart cuts that
    // takes are made on the packed boundary and stored at f32 in turn.
    let boundary = match priority::resolve(&sources, operation, packed)? {
        (split, true) => vork_manifold::pack_in(split, room).map_err(refusal)?,
        (packed, false) => packed,
    };
    let mut out = Mesh {
        positions: vec![],
        vertex_ids: vec![],
        faces: vec![],
        slots: vec![],
        slot_count,
        channels: channels.into(),
        missing: Default::default(),
    };
    for (triangle, &rel) in boundary.triangles.iter().zip(&boundary.sources) {
        let tri = triangle.map(|v| DVec3::from_array(boundary.points[v as usize]));
        let source_index = rel.triangle as usize;
        let (offset, mesh) = &sources[&rel.original];
        let face = mesh.faces[source_index];
        let backside = rel.backside;
        let [a, b, c] = face.map(|i| DVec3::from_array(mesh.positions[i as usize].map(f64::from)));
        let n = (b - a).cross(c - a);
        let first = u32::try_from(out.positions.len())?;
        ensure!(
            first <= u32::MAX - 2,
            "boolean result exceeds the index limit"
        );
        let source_slot = mesh.slots[source_index];
        for name in out.channels.keys() {
            if !(mesh.channels.contains_key(name)
                || name == "TANGENT" && mesh.channels.contains_key("TEXCOORD_0"))
                || mesh
                    .missing
                    .get(name)
                    .is_some_and(|slots| slots.contains(&source_slot))
            {
                out.missing.mark(name, offset + source_slot);
            }
        }
        for p in tri {
            let w = [
                (b - p).cross(c - p).dot(n) / n.length_squared(),
                (c - p).cross(a - p).dot(n) / n.length_squared(),
                (a - p).cross(b - p).dot(n) / n.length_squared(),
            ];
            out.positions.push(p.as_vec3().to_array());
            for (name, ch) in out.channels.0.iter_mut() {
                let mut v = if let Some(input) = mesh.channels.get(name) {
                    std::array::from_fn(|k| {
                        (0..3)
                            .map(|j| input.values[face[j] as usize][k] as f64 * w[j])
                            .sum::<f64>() as f32
                    })
                } else if name == "NORMAL" {
                    [n.x as f32, n.y as f32, n.z as f32, 0.]
                } else {
                    if name.starts_with("COLOR_") {
                        [1.; 4]
                    } else {
                        [0.; 4]
                    }
                };
                if name == "NORMAL" {
                    let sign = if backside { -1. } else { 1. };
                    let normal = glam::Vec3::new(v[0], v[1], v[2])
                        .try_normalize()
                        .context("source shading normal vanishes on the cut")?
                        * sign;
                    v = [normal.x, normal.y, normal.z, 0.];
                }
                if name == "TANGENT" && backside {
                    v[3] = -v[3];
                }
                ch.values.push(v);
            }
        }
        out.faces.push([first, first + 1, first + 2]);
        out.slots.push(offset + mesh.slots[source_index]);
    }
    if out.channels.contains_key("TANGENT") && !out.channels.contains_key("NORMAL") {
        out.channels.insert("NORMAL".into(), Channel { width: 3, values: vec![[0.; 4]; out.positions.len()] });
    }
    out.finish()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_heap as heap;

    fn box_mesh(size: [f32; 3]) -> Mesh {
        let mut positions = vec![];
        for i in 0..8 {
            positions.push(std::array::from_fn(|k| {
                if i & (1 << k) == 0 {
                    -size[k] / 2.
                } else {
                    size[k] / 2.
                }
            }));
        }
        let mut faces = vec![];
        for axis in 0..3 {
            let u = 1 << ((axis + 1) % 3);
            let v = 1 << ((axis + 2) % 3);
            for top in [false, true] {
                let o = if top { 1 << axis } else { 0 };
                let (a, b) = if top { (u, v) } else { (v, u) };
                faces.extend([[o, o + a, o + a + b], [o, o + a + b, o + b]]);
            }
        }
        Mesh {
            positions,
            vertex_ids: vec![],
            slots: vec![0; faces.len()],
            faces,
            slot_count: 1,
            channels: Channels::default(),
            missing: Default::default(),
        }
    }
    #[test]
    fn plate_bevel_rounds_the_blank_and_refuses_consumed_faces() {
        let name = GeometryOperand::Name("blank".into());
        let blank = box_mesh([0.08, 0.05, 0.008]);
        let part = test_bevel(&blank, &name, 0.002, 8, std::f64::consts::FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX)).unwrap();
        assert!(part.solid().unwrap().volume() < 0.08 * 0.05 * 0.008);
        let error = test_bevel(&blank, &name, 0.01, 8, std::f64::consts::FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX))
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("width"), "{error:#}");
    }
    /// A reallocation is charged its growth: growing 1 MiB to 2 MiB holds
    /// 2 MiB, not the 3 MiB of charging the new block before releasing the
    /// old one (audit 307).
    #[test]
    fn the_counting_allocator_charges_a_reallocation_its_growth() {
        let (_, peak) = heap::peak(|| {
            let mut bytes: Vec<u8> = Vec::with_capacity(1 << 20);
            bytes.reserve_exact(2 << 20);
            std::hint::black_box(&bytes);
        });
        assert_eq!(peak, 2 << 20);
    }
    /// A bevel whose strips and corners would pass the mesh index limit
    /// refuses from counts alone, holding a few kilobytes, not the profiles
    /// and strips it would have built first.
    #[test]
    fn bevel_past_the_index_limit_refuses_before_allocating() {
        let name = GeometryOperand::Name("box".into());
        // 40,000 segments: the strips fit (2.9 million vertices) but the
        // eight spherical corners need about 115 billion; then 60 million
        // segments, whose strips alone need 4.3 billion.
        for segments in [40_000, 60_000_000] {
            let (result, peak) = heap::peak(|| {
                // Call the index preflight below the public input cap. The
                // public boundary refuses these segment counts on any mesh.
                bevel::within(
                    &box_mesh([1.; 3]),
                    &name,
                    0.1,
                    segments,
                    std::f64::consts::FRAC_PI_6,
                    bevel::Room {
                        index: bevel::INDEX_LIMIT,
                        host: &vork_limits::host::Budget::new(usize::MAX),
                    },
                    bevel::Stop::Build,
                ).map(drop)
            });
            assert!(
                peak < 256 << 10,
                "{segments} segments: refusal held {peak} bytes"
            );
            let error = format!("{:#}", result.err().expect("the bevel was built"));
            assert!(
                error.contains(&format!("bevel of 12 edges at {segments} segments needs "))
                    && error.contains("past the mesh index limit of 4294967295; use at most "),
                "{error}"
            );
            // The suggested count is the largest whose output fits.
            let most: u32 = error
                .rsplit("use at most ")
                .next()
                .and_then(|rest| rest.split(' ').next())
                .unwrap()
                .parse()
                .unwrap();
            assert!(most > 1000 && most < segments, "{error}");
        }
    }
    #[test]
    fn coincident_surviving_triangles_prefer_first_slot() {
        let first = GeometryOperand::Name("first".into());
        let second = GeometryOperand::Name("second".into());
        for op in [BooleanOperation::Union, BooleanOperation::Intersection] {
            let m = box_mesh([1.; 3]);
            let result = boolean(op, vec![(&first, m.clone()), (&second, m)]).unwrap();
            assert!(result.slots.iter().all(|&s| s == 0));
            assert_eq!(result.slot_count, 2);
        }
    }
    #[test]
    fn partly_coincident_faces_preserve_the_earlier_chart_area() {
        let first = GeometryOperand::Name("first".into());
        let second: GeometryOperand =
            serde_json::from_value(json!({"geometry":"second","translation":[0.5,0,0]})).unwrap();
        let m = box_mesh([1.; 3]);
        let result = boolean(
            BooleanOperation::Union,
            vec![(&first, m.clone()), (&second, m)],
        )
        .unwrap();
        let mut area = [0.; 2];
        for (&f, &slot) in result.faces.iter().zip(&result.slots) {
            let [a, b, c] =
                f.map(|v| DVec3::from_array(result.positions[v as usize].map(f64::from)));
            if [a, b, c].iter().all(|p| p.z == 0.5) {
                area[slot as usize] += (b - a).cross(c - a).length() * 0.5;
            }
        }
        assert!(
            (area[0] - 1.).abs() < 1e-7 && (area[1] - 0.5).abs() < 1e-7,
            "{area:?}"
        );
        assert!((result.solid().unwrap().volume() - 1.5).abs() < 1e-7);
    }
    #[test]
    fn bevel_after_cutting_aperture() {
        let wall = GeometryOperand::Name("wall".into());
        let cutter = GeometryOperand::Name("cutter".into());
        let cut = boolean(
            BooleanOperation::Difference,
            vec![
                (&wall, box_mesh([12., 0.3, 6.])),
                (&cutter, box_mesh([1., 1., 1.5])),
            ],
        )
        .unwrap();
        assert_eq!(cut.slot_count, 2);
        assert!(cut.slots.contains(&1));
        let _ = test_bevel(&cut, &wall, 0.008, 3, std::f64::consts::FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX)).unwrap();
    }
}
