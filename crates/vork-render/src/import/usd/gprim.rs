use super::*;
use std::ffi::CStr;
use vork_std::shapes::{SHAPE_LONGITUDES, SPHERE_RINGS, azimuth, capsule_profile, frustum_side_normal};

pub(super) fn supported(kind: &str) -> bool {
    matches!(
        kind,
        "Cube" | "Sphere" | "Cylinder" | "Cone" | "Capsule" | "Plane"
    )
}

/// Local polygonal geometry with a normal for each face corner. The mesh
/// importer applies stage units, winding, triangulation and material slots.
#[derive(Default)]
pub(super) struct Shape {
    pub points: Vec<f32>,
    pub counts: Vec<i32>,
    pub indices: Vec<i32>,
    pub normals: Vec<[f32; 3]>,
}

impl Shape {
    fn point(&mut self, p: [f64; 3]) -> i32 {
        let index = (self.points.len() / 3) as i32;
        self.points.extend(p.map(|v| v as f32));
        index
    }

    fn face(&mut self, indices: impl IntoIterator<Item = i32>, normal: impl Fn(i32) -> [f64; 3]) {
        let start = self.indices.len();
        for i in indices {
            self.indices.push(i);
            self.normals.push(normal(i).map(|v| v as f32));
        }
        self.counts.push((self.indices.len() - start) as i32);
    }

    fn box_faces(&mut self, width: f64, length: f64, half_height: Option<f64>) {
        for z in half_height.map_or(vec![0.], |h| vec![-h, h]) {
            for (x, y) in [
                (-width, -length),
                (width, -length),
                (width, length),
                (-width, length),
            ] {
                self.point([x, y, z]);
            }
        }
        if half_height.is_some() {
            self.face([3, 2, 1, 0], |_| [0., 0., -1.]);
            self.face([0, 1, 5, 4], |_| [0., -1., 0.]);
            self.face([1, 2, 6, 5], |_| [1., 0., 0.]);
            self.face([2, 3, 7, 6], |_| [0., 1., 0.]);
            self.face([3, 0, 4, 7], |_| [-1., 0., 0.]);
            self.face([4, 5, 6, 7], |_| [0., 0., 1.]);
        } else {
            self.face([0, 1, 2, 3], |_| [0., 0., 1.]);
        }
    }

    /// Revolve bottom-to-top cross sections (radius, z, radial normal, z normal).
    fn revolve(&mut self, profile: &[[f64; 4]], caps: bool) {
        let mut normals = Vec::new();
        let mut rings = Vec::new();
        for &[r, z, nr, nz] in profile {
            let mut ring = Vec::new();
            for j in 0..if r == 0. { 1 } else { SHAPE_LONGITUDES } {
                let [cos, sin] = azimuth(j, SHAPE_LONGITUDES);
                ring.push(self.point([r * cos, r * sin, z]));
                normals.push([nr * cos, nr * sin, nz]);
            }
            rings.push(ring);
        }
        for pair in rings.windows(2) {
            let (bottom, top) = (&pair[0], &pair[1]);
            for j in 0..SHAPE_LONGITUDES {
                let k = (j + 1) % SHAPE_LONGITUDES;
                let a = bottom[j % bottom.len()];
                let b = bottom[k % bottom.len()];
                let c = top[k % top.len()];
                let d = top[j % top.len()];
                let normal = |i| normals[i as usize];
                if a == b {
                    self.face([a, c, d], normal);
                } else if c == d {
                    if caps {
                        // A cone apex has a separate side normal for each wedge.
                        let mut n =
                            glam::DVec3::from_array(normal(a)) + glam::DVec3::from_array(normal(b));
                        n = n.normalize();
                        self.face([a, b, c], |i| if i == c { n.to_array() } else { normal(i) });
                    } else {
                        self.face([a, b, c], normal);
                    }
                } else {
                    self.face([a, b, c, d], normal);
                }
            }
        }
        if caps {
            self.face(rings[0].iter().rev().copied(), |_| [0., 0., -1.]);
            let top = rings.last().unwrap();
            if top.len() > 1 {
                self.face(top.iter().copied(), |_| [0., 0., 1.]);
            }
        }
    }
}

pub(super) fn read(input: &mesh::MeshInput<'_>, prim: usize, kind: &str) -> Result<Option<Shape>> {
    let stage = &input.scene.stage;
    let path = &input.scene.paths[prim];
    let dimension = |field: &CStr, default| -> Result<f64> {
        if stage.time_samples(prim, Some(field))?.len() > 1 {
            visible_loss(
                input.file,
                path,
                field,
                "Showing the stage-start dimension. Bake animated dimensions to a Mesh.",
            );
        }
        Ok(stage.number(prim, field).unwrap_or(default))
    };
    let axis = if matches!(kind, "Cube" | "Sphere") {
        None
    } else {
        stage.token(prim, c"axis")
    };
    let orient: fn([f32; 3]) -> [f32; 3] = match axis.as_deref().unwrap_or("Z") {
        "X" => |[x, y, z]| [z, y, -x],
        "Y" => |[x, y, z]| [x, z, -y],
        "Z" => |p| p,
        axis => {
            visible_loss(
                input.file,
                path,
                c"axis",
                &format!("Skipping {kind} with invalid axis {axis:?}. Use X, Y or Z."),
            );
            return Ok(None);
        }
    };
    let mut shape = Shape::default();
    let positive = |v: f64| v.is_finite() && v > 0.;
    match kind {
        "Cube" => {
            let h = dimension(c"size", 2.)? / 2.;
            if positive(h) {
                shape.box_faces(h, h, Some(h));
            }
        }
        "Plane" => {
            let w = dimension(c"width", 2.)? / 2.;
            let l = dimension(c"length", 2.)? / 2.;
            if positive(w) && positive(l) {
                shape.box_faces(w, l, None);
            }
        }
        _ => {
            let capsule = kind == "Capsule";
            let r = dimension(c"radius", if capsule { 0.5 } else { 1. })?;
            let h = if kind == "Sphere" {
                0.
            } else {
                dimension(c"height", if capsule { 1. } else { 2. })? / 2.
            };
            if positive(r) && (positive(h) || h == 0. && matches!(kind, "Sphere" | "Capsule")) {
                match kind {
                    "Cylinder" => {
                        let [nr, nz] = frustum_side_normal(r, r, 2. * h);
                        shape.revolve(&[[r, -h, nr, nz], [r, h, nr, nz]], true);
                    }
                    "Cone" => {
                        let [nr, nz] = frustum_side_normal(r, 0., 2. * h);
                        shape.revolve(&[[r, -h, nr, nz], [0., h, 0., 0.]], true);
                    }
                    _ => {
                        let mut profile = capsule_profile(r, h, SPHERE_RINGS / 2);
                        profile.reverse();
                        shape.revolve(&profile, false);
                    }
                }
            }
        }
    }
    if shape.points.is_empty() {
        visible_loss(
            input.file,
            path,
            c"dimensions",
            "Skipping a shape with invalid or collapsed dimensions. Author finite, positive dimensions.",
        );
        return Ok(None);
    }
    for p in shape.points.as_chunks_mut::<3>().0 {
        *p = orient(*p);
    }
    let sign = if stage.token(prim, c"orientation").as_deref() == Some("leftHanded") {
        -1.
    } else {
        1.
    };
    for n in &mut shape.normals {
        *n = orient(*n).map(|v| v * sign);
    }
    Ok(Some(shape))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn assert_outward_and_bounds(shape: &Shape, expected_half: [f32; 3]) {
        let positions: Vec<Vec3> = shape
            .points
            .chunks_exact(3)
            .map(|c| Vec3::new(c[0], c[1], c[2]))
            .collect();
        let min = positions.iter().copied().reduce(Vec3::min).unwrap();
        let max = positions.iter().copied().reduce(Vec3::max).unwrap();
        let half = Vec3::from(expected_half);
        assert!(min.abs_diff_eq(-half, 1e-6) && max.abs_diff_eq(half, 1e-6), "{min}..{max} != ±{half}");
        let mut offset = 0usize;
        for &count in &shape.counts {
            let n = count as usize;
            let face = &shape.indices[offset..offset + n];
            let face_normals = &shape.normals[offset..offset + n];
            let a = positions[face[0] as usize];
            let b = positions[face[1] as usize];
            let c = positions[face[2] as usize];
            let cross = (b - a).cross(c - a);
            for &normal in face_normals {
                let normal = Vec3::from(normal);
                assert!((normal.length() - 1.).abs() < 1e-5, "non-unit normal {normal}");
                assert!(cross.dot(normal) > 0., "winding disagrees with normal {normal}");
            }
            offset += n;
        }
        assert_eq!(offset, shape.indices.len());
    }

    #[test]
    fn shared_std_profiles_produce_valid_usd_gprims() {
        let mut cylinder = Shape::default();
        let [nr, nz] = frustum_side_normal(1.5, 1.5, 4.);
        cylinder.revolve(&[[1.5, -2., nr, nz], [1.5, 2., nr, nz]], true);
        assert_outward_and_bounds(&cylinder, [1.5, 1.5, 2.]);
        assert_eq!(cylinder.counts.iter().filter(|&&c| c == 4).count(), SHAPE_LONGITUDES);
        assert_eq!(cylinder.counts.iter().filter(|&&c| c == SHAPE_LONGITUDES as i32).count(), 2);

        let mut cone = Shape::default();
        let [nr, nz] = frustum_side_normal(1.25, 0., 3.);
        cone.revolve(&[[1.25, -1.5, nr, nz], [0., 1.5, 0., 0.]], true);
        assert_outward_and_bounds(&cone, [1.25, 1.25, 1.5]);
        assert_eq!(cone.counts.iter().filter(|&&c| c == 3).count(), SHAPE_LONGITUDES);
        assert_eq!(cone.counts.iter().filter(|&&c| c == SHAPE_LONGITUDES as i32).count(), 1);

        let mut sphere = Shape::default();
        let mut profile = capsule_profile(1.25, 0., SPHERE_RINGS / 2);
        profile.reverse();
        sphere.revolve(&profile, false);
        assert_outward_and_bounds(&sphere, [1.25, 1.25, 1.25]);

        let mut capsule = Shape::default();
        let mut profile = capsule_profile(0.5, 1.5, SPHERE_RINGS / 2);
        profile.reverse();
        capsule.revolve(&profile, false);
        assert_outward_and_bounds(&capsule, [0.5, 0.5, 2.]);
    }
}
