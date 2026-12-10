//! Procedural 3D primitive builders for `std/*` geometry and shared primitive math.
use anyhow::{Context, Result, bail, ensure};
use serde::ser::{Serialize, SerializeMap, Serializer};
use serde_json::{Map, Value};
use std::f64::consts::{PI, TAU};

/// Default azimuth tessellation for spheres, cylinders, cones, capsules and revolved profiles.
pub const SHAPE_LONGITUDES: usize = 32;
/// Default hemisphere latitude subdivisions for capsules.
pub const SHAPE_LATITUDES: usize = 24;
/// Default pole-to-pole latitude rings for spheres.
pub const SPHERE_RINGS: usize = 16;
/// Default bevel subdivisions per rounded-box face.
pub const ROUNDED_BOX_SEGMENTS: usize = 8;
/// Blender 5.2.1 Shade Auto Smooth / Smooth by Angle default: profile or outline corners
/// turning by more than this angle split normals; gentler corners share a smooth normal.
pub const SMOOTH_ANGLE_DEGREES: f64 = 30.;

const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

/// Periodic azimuth `(cos, sin)` around the shape axis; the closing seam evaluates at angle 0.
pub fn azimuth(index: usize, count: usize) -> [f64; 2] {
    let angle = if index == count { 0. } else { index as f64 } * TAU / count as f64;
    let (s, c) = angle.sin_cos();
    [c, s]
}

/// Outward unit `(radial, axial)` side normal for a frustum tapering from `bottom` to `top` over `height`.
pub fn frustum_side_normal(bottom: f64, top: f64, height: f64) -> [f64; 2] {
    let dr = bottom - top;
    let length = height.hypot(dr);
    [height / length, dr / length]
}

/// Sphere meridian rings `[radius, axial, radial_normal, axial_normal]` from +axis pole to -axis pole.
pub fn sphere_profile(radius: f64, rings: usize) -> Vec<[f64; 4]> {
    (0..=rings)
        .map(|y| {
            let [nr, ny] = if y == 0 {
                [0., 1.]
            } else if y == rings {
                [0., -1.]
            } else {
                let a = y as f64 * PI / rings as f64;
                let (s, c) = a.sin_cos();
                [s, c]
            };
            [nr * radius, ny * radius, nr, ny]
        })
        .collect()
}

/// Capsule meridian rings `[radius, axial, radial_normal, axial_normal]` from +axis pole to -axis pole.
/// Inserts a second equator ring only when `half_straight > 0`.
pub fn capsule_profile(radius: f64, half_straight: f64, hemisphere_rings: usize) -> Vec<[f64; 4]> {
    let base = sphere_profile(radius, 2 * hemisphere_rings);
    if half_straight == 0. {
        return base;
    }
    let rows = 2 * hemisphere_rings + 1;
    (0..=rows)
        .map(|y| {
            let row = if y <= hemisphere_rings { y } else { y - 1 };
            let [r, axial, nr, ny] = base[row];
            let shift = if y <= hemisphere_rings {
                half_straight
            } else {
                -half_straight
            };
            [r, axial + shift, nr, ny]
        })
        .collect()
}

fn clean_zero(v: f64) -> f64 {
    if v == 0. { 0. } else { v }
}

fn unit3(v: [f64; 3]) -> Result<[f64; 3]> {
    let length = v[0].hypot(v[1]).hypot(v[2]);
    ensure!(
        length.is_finite() && length > 0.,
        "expected a finite nonzero vec3"
    );
    Ok([v[0] / length, v[1] / length, v[2] / length])
}

fn check_vertex_count(count: usize) -> Result<()> {
    ensure!(
        count <= crate::MAX_SHAPE_VERTICES,
        "std geometry exceeds the limit of {} vertices per shape; reduce subdivisions",
        crate::MAX_SHAPE_VERTICES
    );
    Ok(())
}

fn check_name(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty() && !name.contains('/'),
        "shape name must be nonempty without /"
    );
    Ok(())
}

fn check_options(map: &Map<String, Value>, allowed: &[&str]) -> Result<()> {
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            bail!(
                "{}",
                vork_scene::v2::diagnostics::unknown("option", key, allowed.iter().copied())
            );
        }
    }
    Ok(())
}

fn option_name<'a>(map: &'a Map<String, Value>, default: &'a str) -> Result<&'a str> {
    match map.get("name") {
        None => Ok(default),
        Some(Value::String(name)) => {
            check_name(name)?;
            Ok(name.as_str())
        }
        Some(_) => bail!("shape name must be nonempty without /"),
    }
}

fn positive_value(value: &Value, field: &str) -> Result<f64> {
    match value.as_f64() {
        Some(v) if v.is_finite() && v > 0. => Ok(v),
        _ => bail!("{field} must be finite and positive"),
    }
}

fn positive_option(map: &Map<String, Value>, field: &str, default: f64) -> Result<f64> {
    match map.get(field) {
        None => Ok(default),
        Some(v) => positive_value(v, field),
    }
}

fn nonnegative_value(value: &Value, field: &str) -> Result<f64> {
    match value.as_f64() {
        Some(v) if v.is_finite() && v >= 0. => Ok(v),
        _ => bail!("{field} must be finite and >= 0"),
    }
}

fn nonnegative_option(map: &Map<String, Value>, field: &str, default: f64) -> Result<f64> {
    match map.get(field) {
        None => Ok(default),
        Some(v) => nonnegative_value(v, field),
    }
}

fn segments_value(value: &Value, minimum: usize) -> Result<usize> {
    let integer = value
        .as_u64()
        .or_else(|| {
            let f = value.as_f64()?;
            (f.is_finite() && f >= 0. && f.fract() == 0. && f <= MAX_SAFE_INTEGER)
                .then_some(f as u64)
        })
        .and_then(|v| usize::try_from(v).ok());
    match integer {
        Some(v) if v >= minimum => Ok(v),
        _ => bail!("segments must be an integer >= {minimum}"),
    }
}

fn segments_option(
    map: &Map<String, Value>,
    field: &str,
    default: usize,
    minimum: usize,
) -> Result<usize> {
    match map.get(field) {
        None => Ok(default),
        Some(v) => segments_value(v, minimum),
    }
}

fn vec3_nonnegative_option(
    map: &Map<String, Value>,
    field: &str,
    default: [f64; 3],
) -> Result<[f64; 3]> {
    match map.get(field) {
        None => Ok(default),
        Some(Value::Array(items)) if items.len() == 3 => Ok([
            nonnegative_value(&items[0], field)?,
            nonnegative_value(&items[1], field)?,
            nonnegative_value(&items[2], field)?,
        ]),
        Some(_) => bail!("{field} must be a vec3"),
    }
}

#[derive(Default)]
struct Mesh {
    positions: Vec<[f64; 3]>,
    normals: Vec<[f64; 3]>,
    uvs: Vec<[f64; 2]>,
    indices: Vec<u32>,
}

impl Mesh {
    fn vertex(&mut self, p: [f64; 3], n: [f64; 3], uv: [f64; 2]) -> u32 {
        let id = self.positions.len() as u32;
        self.positions.push(p.map(clean_zero));
        self.normals.push(n.map(clean_zero));
        self.uvs.push(uv.map(clean_zero));
        id
    }

    fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend([a, b, c]);
    }

    fn finish(self, name: &str) -> Result<String> {
        check_name(name)?;
        ensure!(
            self.positions
                .iter()
                .flatten()
                .chain(self.normals.iter().flatten())
                .chain(self.uvs.iter().flatten())
                .all(|v| v.is_finite()),
            "non-finite standard-library geometry result"
        );
        #[derive(serde::Serialize)]
        struct Buffer<'a, T: Serialize> {
            #[serde(rename = "type")]
            kind: &'static str,
            data: &'a [T],
        }
        struct Buffers<'a> {
            p: (&'a str, Buffer<'a, [f64; 3]>),
            n: (&'a str, Buffer<'a, [f64; 3]>),
            uv: (&'a str, Buffer<'a, [f64; 2]>),
            i: (&'a str, Buffer<'a, u32>),
        }
        impl Serialize for Buffers<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
                let mut map = serializer.serialize_map(Some(4))?;
                map.serialize_entry(self.p.0, &self.p.1)?;
                map.serialize_entry(self.n.0, &self.n.1)?;
                map.serialize_entry(self.uv.0, &self.uv.1)?;
                map.serialize_entry(self.i.0, &self.i.1)?;
                map.end()
            }
        }
        #[derive(serde::Serialize)]
        struct Attributes<'a> {
            #[serde(rename = "POSITION")]
            position: &'a str,
            #[serde(rename = "NORMAL")]
            normal: &'a str,
            #[serde(rename = "TEXCOORD_0")]
            texcoord_0: &'a str,
        }
        #[derive(serde::Serialize)]
        struct GeometryEntry<'a> {
            attributes: Attributes<'a>,
            indices: &'a str,
        }
        struct SingleMap<'a, T: Serialize>(&'a str, &'a T);
        impl<T: Serialize> Serialize for SingleMap<'_, T> {
            fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry(self.0, self.1)?;
                map.end()
            }
        }
        #[derive(serde::Serialize)]
        struct Fragment<'a> {
            buffers: Buffers<'a>,
            geometry: SingleMap<'a, GeometryEntry<'a>>,
        }
        let p = format!("{name}_position");
        let n = format!("{name}_normal");
        let uv = format!("{name}_TEXCOORD_0");
        let i = format!("{name}_indices");
        let entry = GeometryEntry {
            attributes: Attributes {
                position: &p,
                normal: &n,
                texcoord_0: &uv,
            },
            indices: &i,
        };
        let fragment = Fragment {
            buffers: Buffers {
                p: (&p, Buffer { kind: "vec3", data: &self.positions }),
                n: (&n, Buffer { kind: "vec3", data: &self.normals }),
                uv: (&uv, Buffer { kind: "vec2", data: &self.uvs }),
                i: (&i, Buffer { kind: "u32", data: &self.indices }),
            },
            geometry: SingleMap(name, &entry),
        };
        Ok(serde_json::to_string(&fragment)?)
    }
}

fn build_box(size: [f64; 3]) -> Mesh {
    const FACES: [([f64; 3], [f64; 3], [f64; 3]); 6] = [
        ([1., 0., 0.], [0., 0., -1.], [0., 1., 0.]),
        ([-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]),
        ([0., 1., 0.], [1., 0., 0.], [0., 0., -1.]),
        ([0., -1., 0.], [1., 0., 0.], [0., 0., 1.]),
        ([0., 0., 1.], [1., 0., 0.], [0., 1., 0.]),
        ([0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]),
    ];
    let mut mesh = Mesh::default();
    for (n, u, v) in FACES {
        let mut ids = [0u32; 4];
        let mut idx = 0;
        for y in [-1., 1.] {
            for x in [-1., 1.] {
                let p = std::array::from_fn(|k| (n[k] + u[k] * x + v[k] * y) * size[k] / 2.);
                ids[idx] = mesh.vertex(p, n, [(x + 1.) / 2., (1. - y) / 2.]);
                idx += 1;
            }
        }
        mesh.tri(ids[0], ids[1], ids[3]);
        mesh.tri(ids[0], ids[3], ids[2]);
    }
    mesh
}

fn eval_box(map: &Map<String, Value>) -> Result<String> {
    check_options(map, &["name", "size"])?;
    let name = option_name(map, "box")?;
    let size = vec3_nonnegative_option(map, "size", [2., 2., 2.])?;
    build_box(size).finish(name)
}

fn build_sphere_or_capsule(profile: &[[f64; 4]], longitude: usize) -> Mesh {
    let rows = profile.len() - 1;
    let mut mesh = Mesh::default();
    for (y, &[r, axial, nr, ny]) in profile.iter().enumerate() {
        for x in 0..=longitude {
            let [c, s] = azimuth(x, longitude);
            mesh.vertex(
                [r * c, axial, r * s],
                [nr * c, ny, nr * s],
                [1. - x as f64 / longitude as f64, y as f64 / rows as f64],
            );
        }
    }
    for y in 0..rows {
        for x in 0..longitude {
            let a = (y * (longitude + 1) + x) as u32;
            let b = a + (longitude + 1) as u32;
            if y < rows - 1 {
                mesh.tri(a, b + 1, b);
            }
            if y > 0 {
                mesh.tri(a, a + 1, b + 1);
            }
        }
    }
    mesh
}

fn eval_sphere(map: &Map<String, Value>) -> Result<String> {
    check_options(map, &["name", "radius", "segments", "rings"])?;
    let name = option_name(map, "sphere")?;
    let radius = positive_option(map, "radius", 1.)?;
    let longitude = segments_option(map, "segments", SHAPE_LONGITUDES, 3)?;
    let rings = segments_option(map, "rings", SPHERE_RINGS, 2)?;
    check_vertex_count(longitude.saturating_add(1).saturating_mul(rings.saturating_add(1)))?;
    let profile = sphere_profile(radius, rings);
    build_sphere_or_capsule(&profile, longitude).finish(name)
}

fn eval_frustum(name: &str, bottom: f64, top: f64, height: f64, count: usize) -> Result<String> {
    let caps = if top > 0. { 2usize } else { 1usize };
    let vertices = 2usize
        .saturating_mul(count.saturating_add(1))
        .saturating_add(caps.saturating_mul(count.saturating_add(2)));
    check_vertex_count(vertices)?;
    let mut mesh = Mesh::default();
    let [nr, ny] = frustum_side_normal(bottom, top, height);
    for x in 0..=count {
        let [c, s] = azimuth(x, count);
        let n = [nr * c, ny, nr * s];
        let u = 1. - x as f64 / count as f64;
        mesh.vertex([bottom * c, -height / 2., bottom * s], n, [u, 1.]);
        mesh.vertex(
            if top == 0. {
                [0., height / 2., 0.]
            } else {
                [top * c, height / 2., top * s]
            },
            n,
            [u, 0.],
        );
    }
    for x in 0..count {
        let a = (2 * x) as u32;
        if top > 0. {
            mesh.tri(a, a + 1, a + 3);
        }
        mesh.tri(a, a + 3, a + 2);
    }
    for (r, y, sign) in [(bottom, -height / 2., -1.), (top, height / 2., 1.)] {
        if r == 0. {
            continue;
        }
        let centre = mesh.vertex([0., y, 0.], [0., sign, 0.], [0.5, 0.5]);
        let first = mesh.positions.len() as u32;
        for x in 0..=count {
            let [c, s] = azimuth(x, count);
            mesh.vertex([r * c, y, r * s], [0., sign, 0.], [c / 2. + 0.5, s / 2. + 0.5]);
        }
        for x in 0..count as u32 {
            if sign > 0. {
                mesh.tri(centre, first + x + 1, first + x);
            } else {
                mesh.tri(centre, first + x, first + x + 1);
            }
        }
    }
    mesh.finish(name)
}

fn eval_cylinder(map: &Map<String, Value>) -> Result<String> {
    check_options(map, &["name", "radius", "height", "segments"])?;
    let name = option_name(map, "cylinder")?;
    let radius = positive_option(map, "radius", 1.)?;
    let height = positive_option(map, "height", 2.)?;
    let count = segments_option(map, "segments", SHAPE_LONGITUDES, 3)?;
    eval_frustum(name, radius, radius, height, count)
}

fn eval_cone(map: &Map<String, Value>) -> Result<String> {
    check_options(map, &["name", "radius", "height", "segments"])?;
    let name = option_name(map, "cone")?;
    let radius = positive_option(map, "radius", 1.)?;
    let height = positive_option(map, "height", 2.)?;
    let count = segments_option(map, "segments", SHAPE_LONGITUDES, 3)?;
    eval_frustum(name, radius, 0., height, count)
}

fn eval_torus(map: &Map<String, Value>) -> Result<String> {
    check_options(map, &["name", "radius", "tube", "segments", "rings"])?;
    let name = option_name(map, "torus")?;
    let radius = positive_option(map, "radius", 1.)?;
    let tube = positive_option(map, "tube", 0.25)?;
    let count = segments_option(map, "segments", 48, 3)?;
    let rings = segments_option(map, "rings", 12, 3)?;
    check_vertex_count(count.saturating_add(1).saturating_mul(rings.saturating_add(1)))?;
    let tube = crate::clamp_radii(&[tube], &[(radius, &[0])])?[0];
    let mut mesh = Mesh::default();
    for x in 0..=count {
        for y in 0..=rings {
            let [c, s] = azimuth(x, count);
            let [v, w] = azimuth(y, rings);
            mesh.vertex(
                [(radius + tube * v) * c, tube * w, (radius + tube * v) * s],
                [v * c, w, v * s],
                [1. - x as f64 / count as f64, y as f64 / rings as f64],
            );
        }
    }
    for x in 0..count {
        for y in 0..rings {
            let a = (x * (rings + 1) + y) as u32;
            let b = a + (rings + 1) as u32;
            mesh.tri(a, a + 1, b + 1);
            mesh.tri(a, b + 1, b);
        }
    }
    mesh.finish(name)
}

fn eval_capsule(map: &Map<String, Value>) -> Result<String> {
    check_options(map, &["name", "radius", "height", "segments", "rings"])?;
    let name = option_name(map, "capsule")?;
    let radius = positive_option(map, "radius", 0.5)?;
    let height = positive_option(map, "height", 2.)?;
    let count = segments_option(map, "segments", SHAPE_LONGITUDES, 3)?;
    let rings = segments_option(map, "rings", SHAPE_LATITUDES, 2)?;
    let radius = crate::clamp_radii(&[radius], &[(height, &[0, 0])])?[0];
    let equators = usize::from(height > 2. * radius);
    let rows = 2usize.saturating_mul(rings).saturating_add(equators);
    check_vertex_count(count.saturating_add(1).saturating_mul(rows.saturating_add(1)))?;
    let half_straight = if height > 2. * radius {
        height / 2. - radius
    } else {
        0.
    };
    let profile = capsule_profile(radius, half_straight, rings);
    build_sphere_or_capsule(&profile, count).finish(name)
}

fn eval_rounded_box(map: &Map<String, Value>) -> Result<String> {
    check_options(map, &["name", "size", "radius", "segments"])?;
    let name = option_name(map, "rounded_box")?;
    let size = vec3_nonnegative_option(map, "size", [1., 1., 1.])?;
    let radius = nonnegative_option(map, "radius", 0.1)?;
    let count = segments_option(map, "segments", ROUNDED_BOX_SEGMENTS, 2)?;
    let edges = [(size[0], &[0usize, 0][..]), (size[1], &[0, 0]), (size[2], &[0, 0])];
    let radius = crate::clamp_radii(&[radius], &edges)?[0];
    if radius == 0. {
        return build_box(size).finish(name);
    }
    // Split each parameter axis at the tangent boundaries. A face contains one
    // planar rectangle, cylindrical edge strips and spherical corner patches;
    // no triangle spans two regions. Adjacent cube charts share analytic positions
    // and normals, with duplicate vertices only for their face UV seams.
    let half = count.div_ceil(2);
    let inner = size.map(|s| s / 2. - radius);
    let [nx, ny, nz] = inner.map(|h| {
        2usize
            .saturating_mul(half)
            .saturating_add(1)
            .saturating_add(usize::from(h > 0.))
    });
    let vertices = 2usize.saturating_mul(
        nx.saturating_mul(ny)
            .saturating_add(ny.saturating_mul(nz))
            .saturating_add(nz.saturating_mul(nx)),
    );
    check_vertex_count(vertices)?;
    // Measure chart coordinates from the nearest edge. Reconstructing the full
    // extent as (size/2-radius)+radius can round past it and put UVs outside [0,1].
    let uv = |q: f64, n: f64, extent: f64| {
        if q < 0. || n < 0. {
            radius / extent * (1. + n)
        } else {
            1. - radius / extent * (1. - n)
        }
    };
    let coordinates: [Vec<(f64, f64)>; 3] = inner.map(|h| {
        let mut values = Vec::with_capacity(2 * half + 1 + usize::from(h > 0.));
        for i in 0..=half {
            values.push((-h, -1. + i as f64 / half as f64));
        }
        if h > 0. {
            values.push((h, 0.));
        }
        for i in 1..=half {
            values.push((h, i as f64 / half as f64));
        }
        values
    });
    let mut mesh = Mesh::default();
    for axis in 0..3 {
        for sign in [-1., 1.] {
            let u = (axis + 1) % 3;
            let v = (axis + 2) % 3;
            let first = mesh.positions.len() as u32;
            let us = &coordinates[u];
            let vs = &coordinates[v];
            for &(qv, nv) in vs {
                for &(qu, nu) in us {
                    let mut q = [0.; 3];
                    let mut direction = [0.; 3];
                    q[axis] = sign * inner[axis];
                    q[u] = qu;
                    q[v] = qv;
                    direction[axis] = sign;
                    direction[u] = nu;
                    direction[v] = nv;
                    let n = unit3(direction)?;
                    let p = std::array::from_fn(|k| q[k] + radius * n[k]);
                    mesh.vertex(p, n, [uv(qu, nu, size[u]), 1. - uv(qv, nv, size[v])]);
                }
            }
            for y in 0..vs.len() - 1 {
                for x in 0..us.len() - 1 {
                    let a = first + (y * us.len() + x) as u32;
                    let b = a + us.len() as u32;
                    if sign > 0. {
                        mesh.tri(a, a + 1, b + 1);
                        mesh.tri(a, b + 1, b);
                    } else {
                        mesh.tri(a, b + 1, a + 1);
                        mesh.tri(a, b, b + 1);
                    }
                }
            }
        }
    }
    mesh.finish(name)
}

fn eval_grid(map: &Map<String, Value>) -> Result<String> {
    check_options(map, &["name", "size", "segments"])?;
    let name = option_name(map, "grid")?;
    let size = match map.get("size") {
        None => [2., 2.],
        Some(Value::Array(items)) if items.len() == 2 => [
            positive_value(&items[0], "size")?,
            positive_value(&items[1], "size")?,
        ],
        Some(_) => bail!("size must be [x, z]"),
    };
    let [nx, nz] = match map.get("segments") {
        None => [1, 1],
        Some(Value::Array(items)) if items.len() == 2 => [
            segments_value(&items[0], 1)?,
            segments_value(&items[1], 1)?,
        ],
        Some(_) => bail!("segments must be [x, z] integers >= 1"),
    };
    check_vertex_count(nx.saturating_add(1).saturating_mul(nz.saturating_add(1)))?;
    let mut mesh = Mesh::default();
    for z in 0..=nz {
        for x in 0..=nx {
            mesh.vertex(
                [
                    (x as f64 / nx as f64 - 0.5) * size[0],
                    0.,
                    (z as f64 / nz as f64 - 0.5) * size[1],
                ],
                [0., 1., 0.],
                [x as f64 / nx as f64, z as f64 / nz as f64],
            );
        }
    }
    for z in 0..nz {
        for x in 0..nx {
            let a = (z * (nx + 1) + x) as u32;
            let c = a + (nx + 1) as u32;
            mesh.tri(a, c, a + 1);
            mesh.tri(a + 1, c, c + 1);
        }
    }
    mesh.finish(name)
}

fn sharp_corner(incoming: [f64; 2], outgoing: [f64; 2]) -> bool {
    let smooth_cosine = SMOOTH_ANGLE_DEGREES.to_radians().cos();
    incoming[0] * outgoing[0] + incoming[1] * outgoing[1] < smooth_cosine
}

/// A profile corner's normals: one shared normal when it turns by at most the smooth angle, else
/// the incoming and outgoing edge normals.
fn corner(incoming: [f64; 2], outgoing: [f64; 2]) -> ([f64; 2], [f64; 2], bool) {
    if sharp_corner(incoming, outgoing) {
        return (incoming, outgoing, false);
    }
    let r = incoming[0] + outgoing[0];
    let y = incoming[1] + outgoing[1];
    let length = r.hypot(y);
    let shared = [r / length, y / length];
    (shared, shared, true)
}

fn eval_revolve(map: &Map<String, Value>) -> Result<String> {
    check_options(map, &["name", "profile", "segments"])?;
    let profile_value = map.get("profile").context("missing option: profile")?;
    let name = option_name(map, "revolve")?;
    let count = segments_option(map, "segments", SHAPE_LONGITUDES, 3)?;
    let raw = match profile_value.as_array() {
        Some(items) if items.len() >= 2 => items,
        _ => bail!("profile must be at least two [radius, height] points"),
    };
    let mut parsed = Vec::with_capacity(raw.len());
    for item in raw {
        let Some(pair) = item.as_array() else {
            bail!("profile points must be finite [radius, height]");
        };
        if pair.len() != 2 {
            bail!("profile points must be finite [radius, height]");
        }
        let (Some(r), Some(y)) = (pair[0].as_f64(), pair[1].as_f64()) else {
            bail!("profile points must be finite [radius, height]");
        };
        ensure!(
            r.is_finite() && y.is_finite(),
            "profile points must be finite [radius, height]"
        );
        ensure!(r >= 0., "profile radius must be >= 0");
        parsed.push([r, y]);
    }
    let mut profile = Vec::with_capacity(parsed.len());
    for p in parsed {
        if profile.last() != Some(&p) {
            profile.push(p);
        }
    }
    ensure!(profile.len() >= 2, "profile needs at least two distinct points");
    let is_loop = profile.len() > 2 && profile[0] == *profile.last().unwrap();
    let points = if is_loop {
        &profile[..profile.len() - 1]
    } else {
        &profile[..]
    };
    let n = points.len();
    ensure!(
        !is_loop || n >= 3,
        "a closed profile needs three distinct points"
    );
    check_vertex_count(count.saturating_add(1).saturating_mul(n.saturating_add(usize::from(is_loop))))?;
    for (i, &[r, _]) in points.iter().enumerate() {
        ensure!(
            !(r == 0. && !is_loop && i > 0 && i < n - 1),
            "only the first and last points of an open profile may lie on the axis"
        );
    }
    ensure!(
        points.iter().any(|&[r, _]| r != 0.),
        "profile must leave the axis"
    );
    // Signed area of the profile closed through the axis: positive = counter-clockwise in (radius, height).
    let mut ring = Vec::with_capacity(if is_loop { n } else { n + 2 });
    if is_loop {
        ring.extend_from_slice(points);
    } else {
        ring.push([0., points[0][1]]);
        ring.extend_from_slice(points);
        ring.push([0., points[n - 1][1]]);
    }
    let mut area = 0.;
    for i in 0..ring.len() {
        let [x0, y0] = ring[i];
        let [x1, y1] = ring[(i + 1) % ring.len()];
        area += x0 * y1 - x1 * y0;
    }
    ensure!(
        !is_loop || area != 0.,
        "a closed profile must enclose an area"
    );
    // Counter-clockwise profiles enclose their region on the left, so outward is right of travel.
    let sign = if area < 0. { -1. } else { 1. };
    let mut path = points.to_vec();
    if is_loop {
        path.push(points[0]);
    }
    let edges = path.len() - 1;
    let mut normal = Vec::with_capacity(edges);
    let mut length = Vec::with_capacity(edges + 1);
    length.push(0.);
    for e in 0..edges {
        let [r0, y0] = path[e];
        let [r1, y1] = path[e + 1];
        let l = (r1 - r0).hypot(y1 - y0);
        normal.push([sign * (y1 - y0) / l, -sign * (r1 - r0) / l]);
        length.push(length[e] + l);
    }
    // Interior sharp corners emit separate rows for the two edge normals.
    let mut rows = path.len();
    for i in 1..edges {
        if sharp_corner(normal[i - 1], normal[i]) {
            rows += 1;
        }
    }
    check_vertex_count(count.saturating_add(1).saturating_mul(rows))?;
    let mut mesh = Mesh::default();
    let emit_row = |mesh: &mut Mesh, [r, y]: [f64; 2], [nr, ny]: [f64; 2], v: f64| -> u32 {
        let first = mesh.positions.len() as u32;
        for x in 0..=count {
            let [c, s] = azimuth(x, count);
            let p = if r == 0. {
                [0., y, 0.]
            } else {
                [r * c, y, r * s]
            };
            mesh.vertex(p, [nr * c, ny, nr * s], [1. - x as f64 / count as f64, v]);
        }
        first
    };
    // An end on the axis meets its mirror image across the axis; an open rim keeps its edge normal.
    let end = |edge: [f64; 2], [r, _]: [f64; 2]| -> [f64; 2] {
        if r == 0. { [-edge[0], edge[1]] } else { edge }
    };
    let mut starts = Vec::with_capacity(edges);
    let mut ends = Vec::with_capacity(edges);
    for i in 0..=edges {
        let p = path[i];
        let v = length[i] / length[edges];
        let incoming = if i > 0 {
            normal[i - 1]
        } else if is_loop {
            normal[edges - 1]
        } else {
            end(normal[0], p)
        };
        let outgoing = if i < edges {
            normal[i]
        } else if is_loop {
            normal[0]
        } else {
            end(normal[edges - 1], p)
        };
        let (a, b, shared) = corner(incoming, outgoing);
        if i > 0 {
            ends.push(emit_row(&mut mesh, p, a, v));
        }
        if i < edges {
            let start = if shared && i > 0 {
                ends[i - 1]
            } else {
                emit_row(&mut mesh, p, b, v)
            };
            starts.push(start);
        }
    }
    for e in 0..edges {
        let start_pole = path[e][0] == 0.;
        let end_pole = path[e + 1][0] == 0.;
        for x in 0..count as u32 {
            let a = starts[e] + x;
            let b = ends[e] + x;
            // Clockwise profiles (sign -1) face left of travel: the UV sphere's winding.
            if !end_pole {
                if sign < 0. {
                    mesh.tri(a, b + 1, b);
                } else {
                    mesh.tri(a, b, b + 1);
                }
            }
            if !start_pole {
                if sign < 0. {
                    mesh.tri(a, a + 1, b + 1);
                } else {
                    mesh.tri(a, b + 1, a + 1);
                }
            }
        }
    }
    mesh.finish(name)
}

pub(crate) fn evaluate(function: &str, argument: &str) -> Result<String> {
    let builder: fn(&Map<String, Value>) -> Result<String> = match function {
        "box" => eval_box,
        "sphere" => eval_sphere,
        "cylinder" => eval_cylinder,
        "cone" => eval_cone,
        "torus" => eval_torus,
        "capsule" => eval_capsule,
        "rounded_box" => eval_rounded_box,
        "grid" => eval_grid,
        "revolve" => eval_revolve,
        _ => bail!("unknown standard-library function {function}; see vork help std"),
    };
    let parsed: Value = serde_json::from_str(argument)?;
    let map = parsed
        .as_object()
        .context("options must be an object")?;
    builder(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn unknown_function_and_spelling_diagnostics() {
        let err = evaluate("shpere", "{}").unwrap_err().to_string();
        assert!(err.contains("unknown standard-library function shpere"), "{err}");

        let err = evaluate("rounded_box", r#"{"raduis":2}"#).unwrap_err().to_string();
        assert!(
            err.contains(r#"unknown option "raduis"; did you mean "radius"? Valid names:"#),
            "{err}"
        );

        let err = evaluate("rounded_box", r#"{"zzzzzzzz":2}"#).unwrap_err().to_string();
        assert!(!err.contains("did you mean"), "{err}");
        for name in ["radius", "size", "segments", "Valid names:"] {
            assert!(err.contains(name), "{err}");
        }
    }

    #[test]
    fn clamp_radii_preserves_proportions_and_handles_collapsed_extents() {
        assert_eq!(
            crate::clamp_radii(&[2., 6., 4., 2.], &[(4., &[0, 1]), (5., &[1, 2])]).unwrap(),
            vec![1., 3., 2., 1.]
        );
        assert_eq!(
            crate::clamp_radii(&[f64::MAX, f64::MAX], &[(2., &[0, 1])]).unwrap(),
            vec![1., 1.]
        );
        assert_eq!(
            crate::clamp_radii(&[2., 6.], &[(0., &[0, 1])]).unwrap(),
            vec![0., 0.]
        );
        for bad in [-1., f64::NAN, f64::INFINITY] {
            assert!(crate::clamp_radii(&[bad], &[(1., &[0])]).is_err());
        }
    }

    #[test]
    fn vertex_budget_rejects_oversized_tessellations() {
        for (builder, args) in [
            ("sphere", json!({"segments": 1048576})),
            ("sphere", json!({"rings": 1048576})),
            ("cylinder", json!({"segments": 100000})),
            ("cone", json!({"segments": 100000})),
            ("torus", json!({"segments": 512, "rings": 512})),
            ("capsule", json!({"segments": 511, "rings": 256})),
            ("rounded_box", json!({"segments": 1024})),
            ("grid", json!({"segments": [512, 512]})),
            ("revolve", json!({"segments": 80000, "profile": [[1, 0], [1, 1], [2, 1]]})),
        ] {
            let err = evaluate(builder, &args.to_string()).unwrap_err().to_string();
            assert!(err.contains("limit of 262144 vertices per shape"), "{builder}: {err}");
        }
        assert_eq!(
            evaluate("rounded_box", r#"{"name":"shape","radius":0,"segments":1048576}"#).unwrap(),
            evaluate("box", r#"{"name":"shape","size":[1,1,1]}"#).unwrap(),
        );
    }
}
