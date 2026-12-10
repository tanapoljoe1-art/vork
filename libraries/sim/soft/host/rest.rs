//! Prepare continuum rest elements from the reader's composed point identities.
use std::io::Write as _;
use super::{cook, material};
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DMat4, DVec3};
use std::collections::BTreeMap;
use vork_usd::{PhysicsIntent, PrimIntent};

pub struct Body {
    pub rest: Vec<DVec3>,
    pub initial: Vec<DVec3>,
    pub mass: Vec<f64>,
    pub pins: Vec<usize>,
    pub faces: Vec<[usize; 3]>,
    pub sample_edges: super::super::VisualEdges,
    pub embedding: Vec<([usize; 4], [f64; 4])>,
    pub elements: Elements,
    pub contact: [f64; 4],
    pub body_thickness: f64,
    pub self_contact: [f64; 2],
    pub self_margin: f64,
    pub self_collision: bool,
    pub damping: f64,
    pub elasticity_damping: f64,
    pub bend_damping: f64,
    pub iterations: usize,
}

pub enum Elements {
    Surface {
        ids: Vec<[usize; 3]>,
        gradients: Vec<[f64; 4]>,
        compliance: Vec<[f64; 3]>,
        hinges: Vec<([usize; 4], f64, f64)>,
    },
    Volume {
        ids: Vec<[usize; 4]>,
        gradients: Vec<DMat3>,
        compliance: Vec<[f64; 2]>,
    },
}

pub(super) fn points(p: &PrimIntent, field: &str, world: DMat4) -> Result<Vec<DVec3>> {
    let v = p
        .fields
        .get(field)
        .and_then(|f| f.value.as_array())
        .with_context(|| format!("missing {field}"))?;
    ensure!(
        v.len() % 3 == 0 && !v.is_empty(),
        "{field}: give xyz triples"
    );
    v.chunks_exact(3)
        .map(|r| {
            let point = world.transform_point3(DVec3::new(
                r[0].as_f64().context("bad x")?,
                r[1].as_f64().context("bad y")?,
                r[2].as_f64().context("bad z")?,
            ));
            ensure!(point.is_finite(), "non-finite {field}");
            Ok(point)
        })
        .collect()
}

pub(super) fn triangles(p: &PrimIntent, field: &str, n: usize) -> Result<Vec<[usize; 3]>> {
    let v = p
        .fields
        .get(field)
        .and_then(|f| f.value.as_array())
        .with_context(|| format!("missing {field}"))?;
    ensure!(
        !v.is_empty() && v.len() % 3 == 0,
        "expected triangle indices for {field}"
    );
    v.chunks_exact(3)
        .map(|row| {
            let mut ids = [0; 3];
            for (out, value) in ids.iter_mut().zip(row) {
                *out = usize::try_from(value.as_u64().context("non-integer point index")?)?;
                ensure!(*out < n, "{field}: point index out of range");
            }
            Ok(ids)
        })
        .collect()
}

pub(super) fn stage_basis(stage: &PhysicsIntent) -> DMat4 {
    let mut basis = DMat4::from_scale(DVec3::splat(stage.meters_per_unit));
    if stage.up_axis == "Z" {
        basis = DMat4::from_cols(
            glam::DVec4::X,
            -glam::DVec4::Z,
            glam::DVec4::Y,
            glam::DVec4::W,
        ) * basis;
    }
    basis
}

pub fn prepare(stage: &PhysicsIntent, path: &str, placement: DMat4) -> Result<Body> {
    let root = stage.prims.get(path).context("missing soft body prim")?;
    let members = stage
        .prims
        .iter()
        .filter(|(_, p)| p.body.as_deref() == Some(path));
    let basis = stage_basis(stage);
    let value = |p: &PrimIntent, k: &str| p.fields.get(k).and_then(|f| f.value.as_f64());
    let damping = value(root, "physxDeformableBody:linearDamping").unwrap_or(0.0);
    ensure!(
        damping.is_finite() && damping >= 0.0,
        "invalid linear damping"
    );
    let iterations = value(root, "physxDeformableBody:solverPositionIterationCount")
        .context("missing position iteration hint")?;
    ensure!(
        iterations.fract() == 0.0 && iterations >= 1.0 && iterations <= u32::MAX as f64,
        "invalid position iterations"
    );
    let iterations = iterations as usize;
    let self_collision = root
        .fields
        .get("physxDeformableBody:selfCollision")
        .and_then(|field| field.value.as_bool())
        .unwrap_or(false);
    let collision = members
        .clone()
        .filter(|(_, p)| p.fields.contains_key("physxCollision:contactOffset"))
        .collect::<Vec<_>>();
    ensure!(collision.len() == 1, "expected a single collision surface");
    let detection = value(collision[0].1, "physxCollision:contactOffset")
        .context("missing contact offset")?
        * stage.meters_per_unit;
    let separation = value(collision[0].1, "physxCollision:restOffset")
        .context("missing rest offset")?
        * stage.meters_per_unit;
    ensure!(
        detection >= separation && detection > 0.0,
        "invalid detection and rest offsets"
    );
    if let Some((_, p)) = members.clone().find(|(_, p)| {
        p.schemas
            .iter()
            .any(|s| s == "OmniPhysicsSurfaceDeformableSimAPI")
    }) {
        let mat = material::read(stage, path, true)?;
        let shell = mat
            .surface
            .as_ref()
            .context("missing surface elastic constants")?;
        let transform = placement * basis * DMat4::from_cols_array(&p.world);
        let rest = points(p, "omniphysics:restShapePoints", transform)?;
        let initial = points(p, "points", transform)?;
        ensure!(
            initial.len() == rest.len(),
            "rest and initial particle counts differ"
        );
        let ids = triangles(p, "omniphysics:restTriVtxIndices", rest.len())?;
        let mut gradients = Vec::new();
        let mut compliance = Vec::new();
        let mut areas = Vec::new();
        let mut adjacency = BTreeMap::<(usize, usize), Vec<(usize, usize, usize, f64)>>::new();
        for &[a, b, c] in &ids {
            let u = rest[b] - rest[a];
            let v = rest[c] - rest[a];
            let l = u.length();
            let twice_area = u.cross(v).length();
            ensure!(
                twice_area > 0.0 && twice_area.is_finite(),
                "degenerate rest triangle"
            );
            let area = twice_area * 0.5;
            gradients.push([1.0 / l, -u.dot(v) / (l * twice_area), 0.0, l / twice_area]);
            compliance.push([
                2.0 / (area * shell.membrane * (1.0 + mat.poisson)),
                2.0 / (area * shell.membrane * (1.0 - mat.poisson)),
                1.0 / (area * shell.shear),
            ]);
            areas.push(area);
            for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)] {
                adjacency
                    .entry((x.min(y), x.max(y)))
                    .or_default()
                    .push((x, y, z, area));
            }
        }
        let mut hinges = Vec::new();
        for faces in adjacency.values() {
            ensure!(faces.len() <= 2, "nonmanifold membrane edge");
            if let &[(a, b, c, area0), (y, x, d, area1)] = faces.as_slice() {
                ensure!((a, b) == (x, y), "inconsistently oriented membrane");
                let e = rest[b] - rest[a];
                let n0 = e.cross(rest[c] - rest[a]);
                let n1 = (rest[d] - rest[a]).cross(e);
                let angle = n0.cross(n1).dot(e.normalize()).atan2(n0.dot(n1));
                hinges.push((
                    [a, b, c, d],
                    angle,
                    2.0 * (area0 + area1) / (3.0 * e.length_squared() * shell.bend),
                ));
            }
        }
        let embedding = (0..rest.len())
            .map(|i| ([i; 4], [1.0, 0.0, 0.0, 0.0]))
            .collect();
        let mass = mat.masses(rest.len(), &ids, &areas)?;
        return Ok(Body {
            rest,
            initial,
            mass,
            pins: Vec::new(),
            faces: ids.clone(),
            sample_edges: Default::default(),
            embedding,
            contact: [
                detection,
                separation,
                mat.static_friction,
                mat.dynamic_friction,
            ],
            body_thickness: separation.max(1e-6 * detection),
            self_contact: [2.0 * detection, 2.0 * separation],
            self_margin: 3.0 * detection.max(separation),
            self_collision,
            damping,
            elasticity_damping: mat.elasticity_damping,
            bend_damping: mat.bend_damping,
            iterations,
            elements: Elements::Surface {
                ids,
                gradients,
                compliance,
                hinges,
            },
        });
    }
    if self_collision {
        let _ = writeln!(std::io::stderr(), "warning: {path}: volume boundary self-collision is unsupported; continuing with external contacts and inversion checks");
    }
    let mat = material::read(stage, path, false)?;
    let targets = root
        .fields
        .get("physxDeformableBody:cookingSourceMesh")
        .and_then(|f| f.value.as_array())
        .context("missing cooking source")?;
    ensure!(targets.len() == 1, "expected one cooking boundary");
    let p = stage
        .prims
        .get(targets[0].as_str().context("invalid cooking path")?)
        .context("missing cooking mesh")?;
    ensure!(
        p.fields
            .get("faceVertexCounts")
            .and_then(|f| f.value.as_array())
            .is_some_and(|f| f.iter().all(|x| x.as_u64() == Some(3))),
        "triangulate the cooking boundary"
    );
    let boundary = points(
        p,
        "points",
        placement * basis * DMat4::from_cols_array(&p.world),
    )?;
    let faces = triangles(p, "faceVertexIndices", boundary.len())?;
    let resolution = root
        .fields
        .get("physxDeformableBody:resolution")
        .and_then(|f| f.value.as_f64())
        .context("missing cooking resolution")?;
    ensure!(
        resolution > 0.0 && resolution.fract() == 0.0 && resolution <= u32::MAX as f64,
        "invalid cooking resolution"
    );
    // A triangle of diameter L is covered by vertex disks of radius L/sqrt(3).
    let (v, sample_faces, sample_edges) =
        cook::cook_contact(boundary, &faces, resolution as usize, 3.0_f64.sqrt() * detection)?;
    let mut measures = Vec::new();
    let mut gradients = Vec::new();
    let mut compliance = Vec::new();
    for ids in &v.elements {
        let [a, b, c, d] = ids.map(|i| v.particles[i]);
        let dm = DMat3::from_cols(b - a, c - a, d - a);
        let vol = dm.determinant() / 6.0;
        ensure!(vol.is_finite() && vol > 0.0, "nonpositive rest tet volume");
        gradients.push(dm.inverse().transpose());
        measures.push(vol);
        compliance.push([1.0 / (mat.bulk * vol), 1.0 / (mat.shear * vol)]);
    }
    let mass = mat.masses(v.particles.len(), &v.elements, &measures)?;
    let embedding = v
        .embedding
        .into_iter()
        .map(|(i, w)| (v.elements[i], w))
        .collect();
    Ok(Body {
        initial: v.particles.clone(),
        rest: v.particles,
        mass,
        pins: Vec::new(),
        faces: sample_faces,
        sample_edges,
        embedding,
        contact: [
            detection,
            separation,
            mat.static_friction,
            mat.dynamic_friction,
        ],
        body_thickness: separation.max(1e-6 * detection),
        self_contact: [2.0 * detection, 2.0 * separation],
        self_margin: 3.0 * detection.max(separation),
        self_collision,
        damping,
        elasticity_damping: mat.elasticity_damping,
        bend_damping: mat.bend_damping,
        iterations,
        elements: Elements::Volume {
            ids: v.elements,
            gradients,
            compliance,
        },
    })
}

/// Prepare a native triangle cloth mesh with cloth-unit SI parameters:
/// areal density (kg/m²), stretch modulus (N/m), bending rigidity (N·m),
/// damping (1/s), collision margin (m), Coulomb friction, and pinned vertices.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_native(
    rest: Vec<DVec3>,
    ids: Vec<[usize; 3]>,
    pins: Vec<usize>,
    density: f64,
    stretch_modulus: f64,
    bending_rigidity: f64,
    damping: f64,
    collision_margin: f64,
    friction: f64,
    self_collision: bool,
    iterations: usize,
) -> Result<Body> {
    use std::collections::BTreeSet;
    let n = rest.len();
    ensure!(n >= 3, "cloth needs at least three vertices");
    ensure!(
        rest.iter().all(|p| p.is_finite()),
        "cloth POSITION must be finite xyz triples"
    );
    ensure!(!ids.is_empty(), "cloth needs at least one triangle");
    ensure!(
        density.is_finite() && density > 0.0 && stretch_modulus.is_finite() && stretch_modulus > 0.0,
        "density and stretch_modulus must be positive and finite"
    );
    ensure!(
        bending_rigidity.is_finite()
            && bending_rigidity >= 0.0
            && damping.is_finite()
            && damping >= 0.0
            && friction.is_finite()
            && friction >= 0.0,
        "bending_rigidity, damping and friction must be nonnegative and finite"
    );
    ensure!(
        collision_margin.is_finite() && collision_margin > 0.0,
        "collision_margin must be positive and finite"
    );
    ensure!(iterations >= 1, "iterations must be at least 1");
    for &pin in &pins {
        ensure!(pin < n, "pin index {pin} out of range for {n} vertices");
    }
    let mut mass = vec![0.0_f64; n];
    let mut gradients = Vec::with_capacity(ids.len());
    let mut compliance = Vec::with_capacity(ids.len());
    let mut adjacency = BTreeMap::<(usize, usize), Vec<(usize, usize, usize, f64)>>::new();
    let mut seen_faces = BTreeSet::new();
    for &[a, b, c] in &ids {
        ensure!(a < n && b < n && c < n, "triangle index out of range");
        let mut sorted = [a, b, c];
        sorted.sort_unstable();
        ensure!(seen_faces.insert(sorted), "remove duplicate cloth triangles");
        let u = rest[b] - rest[a];
        let v = rest[c] - rest[a];
        let l = u.length();
        let twice_area = u.cross(v).length();
        let area = twice_area * 0.5;
        ensure!(
            area.is_finite() && area >= 1e-12 && l > 0.0,
            "remove degenerate cloth triangles"
        );
        for &vertex in &[a, b, c] {
            mass[vertex] += area * density / 3.0;
        }
        gradients.push([1.0 / l, -u.dot(v) / (l * twice_area), 0.0, l / twice_area]);
        // Isotropic plane-stress membrane with stretch_modulus S = E*t, nu = 0, G*t = S/2.
        let mem = 2.0 / (area * stretch_modulus);
        compliance.push([mem, mem, mem]);
        for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)] {
            adjacency
                .entry((x.min(y), x.max(y)))
                .or_default()
                .push((x, y, z, area));
        }
    }
    ensure!(
        mass.iter().all(|&m| m > 0.0),
        "remove unused cloth vertices"
    );
    let mut hinges = Vec::new();
    for faces in adjacency.values() {
        ensure!(
            faces.len() <= 2,
            "cloth needs manifold edges; split nonmanifold vertices"
        );
        if let &[(a, b, c, area0), (y, x, d, area1)] = faces.as_slice() {
            ensure!(
                (a, b) == (x, y),
                "orient cloth triangles consistently before building"
            );
            if bending_rigidity > 0.0 {
                let e = rest[b] - rest[a];
                let n0 = e.cross(rest[c] - rest[a]);
                let n1 = (rest[d] - rest[a]).cross(e);
                let angle = n0.cross(n1).dot(e.normalize()).atan2(n0.dot(n1));
                hinges.push((
                    [a, b, c, d],
                    angle,
                    2.0 * (area0 + area1) / (3.0 * e.length_squared() * bending_rigidity),
                ));
            }
        }
    }
    let embedding = (0..n).map(|i| ([i; 4], [1.0, 0.0, 0.0, 0.0])).collect();
    let initial = rest.clone();
    Ok(Body {
        rest,
        initial,
        mass,
        pins,
        faces: ids.clone(),
        sample_edges: Default::default(),
        embedding,
        contact: [collision_margin, collision_margin, friction, friction],
        body_thickness: collision_margin,
        self_contact: [6.0 * collision_margin, 6.0 * collision_margin],
        self_margin: 3.0 * collision_margin,
        self_collision,
        damping,
        elasticity_damping: 0.0,
        bend_damping: 0.0,
        iterations,
        elements: Elements::Surface {
            ids,
            gradients,
            compliance,
            hinges,
        },
    })
}

/// First-fit colouring in element order, keeping each colour in source order.
pub fn colours<const N: usize>(ids: &[[usize; N]], n: usize) -> Vec<Vec<usize>> {
    // Every colour below first_free[p] is occupied. Only store colours
    // above that prefix, at most one entry per constraint incidence.
    let mut first_free = vec![0; n];
    let mut occupied = std::collections::HashSet::new();
    let mut groups = Vec::<Vec<usize>>::new();
    for (i, row) in ids.iter().enumerate() {
        let start = row.iter().map(|&p| first_free[p]).max().unwrap_or(0);
        let colour = (start..)
            .find(|&k| row.iter().all(|&p| !occupied.contains(&(p, k))))
            .unwrap();
        if colour == groups.len() {
            groups.push(Vec::new());
        }
        groups[colour].push(i);
        for &p in row {
            if colour == first_free[p] {
                first_free[p] += 1;
                while occupied.remove(&(p, first_free[p])) {
                    first_free[p] += 1;
                }
            } else if colour > first_free[p] {
                occupied.insert((p, colour));
            }
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn soft_memory_fan() {
        let n = 2_000;
        let ids: Vec<_> = (0..n).map(|i| [0, i + 1, (i + 1) % n + 1]).collect();
        let (groups, bytes) = crate::test_heap::peak(|| colours(&ids, n + 1));
        eprintln!("2,000-triangle fan peak: {bytes} bytes");
        assert!(bytes < 512 * 1024);
        assert!(groups.iter().enumerate().all(|(i, g)| g == &[i]));
        assert_eq!(groups.len(), n);
    }

    #[test]
    fn colours_cover_every_element_without_shared_writers() {
        let ids = [[0, 1, 2, 3], [3, 4, 5, 6], [7, 8, 9, 10], [0, 4, 7, 11]];
        let groups = colours(&ids, 12);
        assert_eq!(groups, vec![vec![0, 2], vec![1], vec![3]]);
        for group in groups {
            let mut seen = std::collections::BTreeSet::new();
            for k in group {
                assert!(ids[k].iter().all(|&v| seen.insert(v)));
            }
        }
    }
}
