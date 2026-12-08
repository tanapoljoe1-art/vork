//! Composed USD samples lowered to the existing asset clip representation.
use super::*;
use crate::import::geometry::Geometry;
use glam::{DMat4, DVec3};
use std::ffi::CString;

#[derive(Default)]
pub(super) struct Motion {
    channels: Vec<Value>,
    samplers: Vec<Value>,
}

#[derive(Clone, Copy)]
pub(super) struct Track {
    input: usize,
    output: usize,
    property: &'static str,
    interpolation: &'static str,
}

impl Track {
    pub fn new<const N: usize>(
        geometry: &mut Geometry,
        times: &[[f32; 1]],
        values: &[[f32; N]],
        kind: &str,
        property: &'static str,
    ) -> Self {
        Self {
            input: geometry.attribute(times, "SCALAR", true),
            output: geometry.attribute(values, kind, false),
            property,
            interpolation: "LINEAR",
        }
    }

    pub fn held(mut self) -> Self {
        self.interpolation = "STEP";
        self
    }
}

impl Motion {
    pub fn attach(&mut self, node: usize, track: Track) {
        let sampler = self.samplers.len();
        self.samplers.push(
            json!({"input":track.input,"output":track.output,"interpolation":track.interpolation}),
        );
        self.channels
            .push(json!({"sampler":sampler,"target":{"node":node,"path":track.property}}));
    }

    pub fn clips(self) -> Vec<Value> {
        if self.channels.is_empty() {
            return Vec::new();
        }
        vec![json!({"name":"USD","channels":self.channels,"samplers":self.samplers})]
    }
}

pub(super) fn samples(mut times: Vec<f64>) -> Vec<f64> {
    // Asset clips start at scene zero. Sample its boundary when a USD track
    // crosses zero, so negative authored samples still influence the pose.
    if times.first().is_some_and(|t| *t < 0.) {
        times.retain(|t| *t > 0.);
        times.insert(0, 0.);
    }
    times
}

pub(super) fn seconds(times: &[f64], rate: f64) -> Result<Vec<[f32; 1]>> {
    let times = times
        .iter()
        .map(|t| [(t / rate) as f32])
        .collect::<Vec<_>>();
    ensure!(
        times.iter().all(|[t]| t.is_finite())
            && times.windows(2).all(|pair| pair[0][0] < pair[1][0]),
        "USD sample times exceed asset clip precision"
    );
    Ok(times)
}

pub(super) fn transform(
    stage: &Stage,
    prim: usize,
    base_time: f64,
    rate: f64,
    basis: DMat4,
    local: DMat4,
    geometry: &mut Geometry,
    node: &mut Value,
) -> Result<Option<Vec<Track>>> {
    let times = samples(stage.time_samples(prim, None)?);
    if times.is_empty() || (times.len() == 1 && base_time >= 0.) {
        return Ok(Some(Vec::new()));
    }
    let inverse = basis.inverse();
    let evaluate = |time| {
        stage.set_time(time);
        stage
            .local(prim)
            .map(|(matrix, _)| basis * matrix * inverse)
    };
    let rotations = (0..)
        .map_while(|index| stage.token_item(prim, c"xformOpOrder", index))
        // Ops before the last reset are not part of the local transform.
        .collect::<Vec<_>>();
    let rotations = rotations
        .rsplit(|op| op == "!resetXformStack!")
        .next()
        .unwrap_or_default()
        .iter()
        .filter_map(|op| {
            let op = op.strip_prefix("!invert!").unwrap_or(op);
            let kind = op.strip_prefix("xformOp:")?.split(':').next()?;
            let euler = matches!(
                kind,
                "rotateXYZ" | "rotateXZY" | "rotateYXZ" | "rotateYZX" | "rotateZXY" | "rotateZYX"
            );
            (euler || matches!(kind, "rotateX" | "rotateY" | "rotateZ"))
                .then(|| (CString::new(op).unwrap(), euler))
        })
        .collect::<Vec<_>>();
    let angles = || -> Result<Vec<DVec3>> {
        rotations
            .iter()
            .map(|(field, euler)| {
                Ok(if *euler {
                    stage
                        .numeric_components(prim, field)?
                        .and_then(|v| <[f64; 3]>::try_from(v).ok())
                        .map_or(DVec3::ZERO, DVec3::from_array)
                } else {
                    DVec3::new(stage.number(prim, field).unwrap_or(0.), 0., 0.)
                })
            })
            .collect()
    };
    let evaluated = (|| {
        let mut keys = Vec::new();
        let mut left = (times[0], evaluate(times[0])?);
        keys.push(left);
        let mut left_angles = angles()?;
        for &time in &times[1..] {
            let right = (time, evaluate(time)?);
            let right_angles = angles()?;
            // A product of rotations can move by at most the sum of the
            // component angle changes. Seed shorter arcs before checking
            // matrix interpolation, which by itself cannot see whole turns.
            let sweep: f64 = left_angles
                .iter()
                .zip(&right_angles)
                .map(|(a, b)| (*b - *a).abs().element_sum())
                .sum();
            let segments = (sweep / 90.).ceil().max(1.);
            if !segments.is_finite() || segments > 256. {
                return Ok(None);
            }
            let segments = segments as u32;
            let first_time = left.0;
            for i in 1..=segments {
                let next = if i == segments {
                    right
                } else {
                    let t = first_time + (time - first_time) * f64::from(i) / f64::from(segments);
                    (t, evaluate(t)?)
                };
                if !refine(left, next, &evaluate, &mut keys, 0)? {
                    return Ok(None);
                }
                left = next;
            }
            left_angles = right_angles;
        }
        Ok::<_, anyhow::Error>(Some(keys))
    })();
    stage.set_time(base_time);
    let Some(keys) = evaluated? else {
        return Ok(None);
    };
    let (times, matrices): (Vec<_>, Vec<_>) = keys.into_iter().unzip();
    transform_keys(local, matrices, &seconds(&times, rate)?, geometry, node)
}

type Key = (f64, DMat4);

fn refine(
    left: Key,
    right: Key,
    evaluate: &impl Fn(f64) -> Result<DMat4>,
    keys: &mut Vec<Key>,
    depth: usize,
) -> Result<bool> {
    let Some((sa, ra, ta)) = trs(left.1) else {
        return Ok(false);
    };
    let Some((sb, rb, tb)) = trs(right.1) else {
        return Ok(false);
    };
    // Composing USD ops can curve motion between authored keys (for example,
    // rotating around a pivot). Verify the clip interpolation against USD.
    for f in [0.5, 0.25, 0.75] {
        let time = left.0 + (right.0 - left.0) * f;
        let exact = evaluate(time)?;
        let f = f as f32;
        let scale = glam::Vec3::from(sa).lerp(glam::Vec3::from(sb), f);
        let translation = glam::Vec3::from(ta).lerp(glam::Vec3::from(tb), f);
        let rotation = glam::Quat::from_array(ra).slerp(glam::Quat::from_array(rb), f);
        let predicted = DMat4::from_scale_rotation_translation(
            scale.as_dvec3(),
            rotation.as_dquat(),
            translation.as_dvec3(),
        );
        let position_tolerance = 1e-4 * f64::from(scale.abs().max_element().max(1.));
        if !reconstructs_basis(exact, predicted, 1e-4)
            || !exact.w_axis.abs_diff_eq(predicted.w_axis, position_tolerance)
        {
            return Ok(depth < 8
                && time > left.0
                && time < right.0
                && refine(left, (time, exact), evaluate, keys, depth + 1)?
                && refine((time, exact), right, evaluate, keys, depth + 1)?);
        }
    }
    keys.push(right);
    Ok(true)
}

pub(super) fn transform_keys(
    local: DMat4,
    matrices: Vec<DMat4>,
    times: &[[f32; 1]],
    geometry: &mut Geometry,
    node: &mut Value,
) -> Result<Option<Vec<Track>>> {
    let Some((scale, rotation, translation)) = trs(local) else {
        return Ok(None);
    };
    let Some(keys) = matrices.into_iter().map(trs).collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    let scales = keys.iter().map(|v| v.0).collect::<Vec<_>>();
    let mut rotations = keys
        .iter()
        .map(|v| glam::Quat::from_array(v.1))
        .collect::<Vec<_>>();
    for i in 1..rotations.len() {
        if rotations[i - 1].dot(rotations[i]) < 0. {
            rotations[i] = -rotations[i];
        }
    }
    let rotations = rotations
        .into_iter()
        .map(|q| q.to_array())
        .collect::<Vec<_>>();
    let translations = keys.iter().map(|v| v.2).collect::<Vec<_>>();
    let mut tracks = Vec::new();
    if translations.iter().any(|value| *value != translation) {
        tracks.push(Track::new(
            geometry,
            times,
            &translations,
            "VEC3",
            "translation",
        ));
    }
    if rotations.iter().any(|value| *value != rotation) {
        tracks.push(Track::new(geometry, &times, &rotations, "VEC4", "rotation"));
    }
    if scales.iter().any(|value| *value != scale) {
        tracks.push(Track::new(geometry, &times, &scales, "VEC3", "scale"));
    }
    if !tracks.is_empty() {
        node.as_object_mut().unwrap().remove("matrix");
        node["translation"] = json!(translation);
        node["rotation"] = json!(rotation);
        node["scale"] = json!(scale);
    }
    Ok(Some(tracks))
}

type Trs = ([f32; 3], [f32; 4], [f32; 3]);

pub(super) fn singular_pose(matrix: DMat4, node: &mut Value) {
    if matrix.determinant() == 0.
        && let Some((scale, rotation, translation)) = trs(matrix)
    {
        node.as_object_mut().unwrap().remove("matrix");
        node["translation"] = json!(translation);
        node["rotation"] = json!(rotation);
        node["scale"] = json!(scale);
    }
}

/// How far a single-precision rotation-scale block may lie from orthogonal
/// before it counts as shear, per unit of basis column length. USD authors
/// rotations as float (UsdSkel `quatf[] rotations`, `xformOp:orient`), and
/// OpenUSD builds the matrix in float: `GfMatrix3f(GfQuatf)` rounds each entry
/// to within about 4 ulps, and a normalised quatf is unit only to about 2 ulps,
/// so every float-authored rotation sits a few ulps off orthogonal. The TRS
/// emitted here is single precision too and cannot carry less.
const SINGLE_PRECISION_ROTATION: f64 = 8. * f32::EPSILON as f64;

fn reconstructs_basis(source: DMat4, rebuilt: DMat4, tolerance: f64) -> bool {
    source.row(3) == glam::DVec4::W && (0..3).all(|i| {
        let column = source.col(i).truncate();
        column.abs_diff_eq(rebuilt.col(i).truncate(), tolerance * column.length())
    })
}

fn trs(matrix: DMat4) -> Option<Trs> {
    if !matrix.is_finite() {
        return None;
    }
    let (scale, rotation, translation) = if matrix.determinant() != 0. {
        matrix.to_scale_rotation_translation()
    } else {
        let columns = [
            matrix.x_axis.truncate(),
            matrix.y_axis.truncate(),
            matrix.z_axis.truncate(),
        ];
        let scale = DVec3::from_array(columns.map(DVec3::length));
        let mut axes = columns.map(DVec3::normalize_or_zero);
        let nonzero = (0..3).filter(|&i| scale[i] != 0.).collect::<Vec<_>>();
        let rotation = match nonzero.as_slice() {
            [] => glam::DQuat::IDENTITY,
            &[i] => glam::DQuat::from_rotation_arc([DVec3::X, DVec3::Y, DVec3::Z][i], axes[i]),
            &[a, b] => {
                let missing = 3 - a - b;
                axes[missing] = axes[(missing + 1) % 3]
                    .cross(axes[(missing + 2) % 3])
                    .normalize_or_zero();
                glam::DQuat::from_mat3(&glam::DMat3::from_cols(axes[0], axes[1], axes[2]))
            }
            _ => return None,
        };
        (scale, rotation, matrix.w_axis.truncate())
    };
    let rebuilt = DMat4::from_scale_rotation_translation(scale, rotation, translation);
    if !reconstructs_basis(matrix, rebuilt, SINGLE_PRECISION_ROTATION) {
        return None;
    }
    let scale = scale.as_vec3();
    let rotation = rotation.as_quat().normalize();
    let translation = translation.as_vec3();
    (scale.is_finite() && rotation.is_finite() && translation.is_finite()).then_some((
        scale.to_array(),
        rotation.to_array(),
        translation.to_array(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anisotropic_scale_does_not_hide_shear() {
        let mut matrix = DMat4::from_scale(DVec3::new(1e7, 1., 1.));
        assert!(trs(matrix).is_some());
        let endpoints = matrix;
        matrix.z_axis.y = 0.25;
        assert!(trs(matrix).is_none());
        assert!(!refine((0., endpoints), (1., endpoints), &|_| Ok(matrix), &mut Vec::new(), 0).unwrap());
    }

    /// Float-authored rotations decompose; a sheared block still refuses.
    #[test]
    fn single_precision_rotations_are_not_shear() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 * 2. - 1.
        };
        for _ in 0..10_000 {
            let q = glam::Quat::from_xyzw(next(), next(), next(), next()).normalize();
            let scale = glam::Vec3::new(next(), next(), next()).abs() + 0.5;
            let translation = glam::Vec3::new(next(), next(), next()) * 100.;
            let float = glam::Mat4::from_scale_rotation_translation(scale, q, translation);
            assert!(trs(float.as_dmat4()).is_some(), "{q} {scale}");
        }
        let mut sheared = DMat4::from_quat(glam::DQuat::from_rotation_y(0.3));
        sheared.y_axis.x += 1e-4;
        assert!(trs(sheared).is_none());
    }
}
