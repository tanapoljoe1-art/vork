//! Construct each convex Voronoi region in source space, then intersect it with the source.
#[path = "fracture_relief.rs"]
mod relief;
use super::*;
use relief::{CellWork, ExtTri, NoiseParams};
use std::collections::BTreeSet;

struct Face {
    ring: Vec<usize>,
    neighbour: Option<usize>,
}

struct Polyhedron {
    verts: Vec<DVec3>,
    faces: Vec<Face>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Inside,
    On,
    Outside,
}

impl Polyhedron {
    fn from_box(lo: DVec3, hi: DVec3) -> Self {
        let verts = (0..8)
            .map(|i| {
                DVec3::new(
                    if i & 1 == 0 { lo.x } else { hi.x },
                    if i & 2 == 0 { lo.y } else { hi.y },
                    if i & 4 == 0 { lo.z } else { hi.z },
                )
            })
            .collect();
        let faces = [
            [0, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ]
        .map(|ids| Face {
            ring: ids.to_vec(),
            neighbour: None,
        })
        .into();
        Self { verts, faces }
    }

    fn cut(&mut self, midpoint: DVec3, normal: DVec3, neighbour: usize, eps: f64) {
        if self.faces.is_empty() {
            return;
        }
        let d: Vec<f64> = self
            .verts
            .iter()
            .map(|&p| (p - midpoint).dot(normal))
            .collect();
        let side: Vec<Side> = d
            .iter()
            .map(|&v| {
                if v < -eps {
                    Side::Inside
                } else if v > eps {
                    Side::Outside
                } else {
                    Side::On
                }
            })
            .collect();
        let mut any_in = false;
        let mut any_out = false;
        for f in &self.faces {
            for &v in &f.ring {
                match side[v] {
                    Side::Inside => any_in = true,
                    Side::Outside => any_out = true,
                    Side::On => {}
                }
            }
        }
        if !any_out {
            return;
        }
        if !any_in {
            self.faces.clear();
            return;
        }

        let mut edge_hit: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut clipped = Vec::with_capacity(self.faces.len() + 1);
        for face in std::mem::take(&mut self.faces) {
            if !face.ring.iter().any(|&v| side[v] == Side::Inside) {
                continue;
            }
            let mut ring = Vec::with_capacity(face.ring.len() + 1);
            for i in 0..face.ring.len() {
                let a = face.ring[i];
                let b = face.ring[(i + 1) % face.ring.len()];
                if side[a] != Side::Outside {
                    ring.push(a);
                }
                if (side[a] == Side::Inside && side[b] == Side::Outside)
                    || (side[a] == Side::Outside && side[b] == Side::Inside)
                {
                    let edge = (a.min(b), a.max(b));
                    let hit = *edge_hit.entry(edge).or_insert_with(|| {
                        let (p, q) = edge;
                        let t = d[p] / (d[p] - d[q]);
                        let pos = self.verts[p] + (self.verts[q] - self.verts[p]) * t;
                        let idx = self.verts.len();
                        self.verts.push(pos);
                        idx
                    });
                    ring.push(hit);
                }
            }
            ring.dedup();
            if ring.len() > 1 && ring.first() == ring.last() {
                ring.pop();
            }
            if ring.len() >= 3 {
                clipped.push(Face {
                    ring,
                    neighbour: face.neighbour,
                });
            }
        }

        // Unpaired directed edges of kept faces bound the cut plane hole;
        // their reverses form the cap face in exact manifold order.
        let mut directed = BTreeSet::new();
        for face in &clipped {
            for i in 0..face.ring.len() {
                let u = face.ring[i];
                let v = face.ring[(i + 1) % face.ring.len()];
                directed.insert((u, v));
            }
        }
        let mut cap_next = BTreeMap::new();
        for &(u, v) in &directed {
            if !directed.contains(&(v, u)) {
                cap_next.insert(v, u);
            }
        }
        if cap_next.len() >= 3 {
            let start = *cap_next.keys().next().unwrap();
            let mut ring = Vec::with_capacity(cap_next.len());
            let mut curr = start;
            for _ in 0..cap_next.len() {
                ring.push(curr);
                let Some(&next) = cap_next.get(&curr) else {
                    break;
                };
                curr = next;
                if curr == start {
                    break;
                }
            }
            if curr == start && ring.len() >= 3 {
                clipped.push(Face {
                    ring,
                    neighbour: Some(neighbour),
                });
            }
        }
        self.faces = clipped;
    }

    fn triangulate(&self) -> (Vec<[f64; 3]>, Vec<[u64; 3]>, Vec<Option<usize>>) {
        let mut used = BTreeMap::<usize, u64>::new();
        let mut points = Vec::new();
        let mut tris = Vec::new();
        let mut neighbours = Vec::new();
        for face in &self.faces {
            let ring: Vec<u64> = face
                .ring
                .iter()
                .map(|&v| {
                    *used.entry(v).or_insert_with(|| {
                        let id = points.len() as u64;
                        points.push(self.verts[v].to_array());
                        id
                    })
                })
                .collect();
            let area_ok = |a: u64, b: u64, c: u64| {
                let p = DVec3::from_array(points[a as usize]);
                let q = DVec3::from_array(points[b as usize]);
                let r = DVec3::from_array(points[c as usize]);
                (q - p).cross(r - p) != DVec3::ZERO
            };
            let fan_ok = (1..ring.len() - 1).all(|i| area_ok(ring[0], ring[i], ring[i + 1]));
            if fan_ok {
                for i in 1..ring.len() - 1 {
                    tris.push([ring[0], ring[i], ring[i + 1]]);
                    neighbours.push(face.neighbour);
                }
            } else {
                let centre = face
                    .ring
                    .iter()
                    .map(|&v| self.verts[v])
                    .sum::<DVec3>()
                    / face.ring.len() as f64;
                let c = points.len() as u64;
                points.push(centre.to_array());
                for i in 0..ring.len() {
                    tris.push([c, ring[i], ring[(i + 1) % ring.len()]]);
                    neighbours.push(face.neighbour);
                }
            }
        }
        (points, tris, neighbours)
    }
}

fn key(p: DVec3) -> [u64; 3] {
    relief::key(p)
}

struct CenteredCell {
    positions: Vec<DVec3>,
    faces: Vec<[u32; 3]>,
    slots: Vec<u32>,
    channels: Channels,
    /// Marks vertices belonging to the exterior surface or seam boundaries (used for compact unwarped collision hulls).
    hull_boundary: Vec<bool>,
}

fn intersect_cells(
    source: &Mesh,
    sites: &[DVec3],
    noise: Option<&vork_scene::libraries::geo::FractureNoise>,
    seed: u64,
) -> Result<(DVec3, Vec<CenteredCell>, Vec<Vec<(DVec3, DVec3)>>)> {
    ensure!(sites.len() >= 2, "fracture needs at least two sites");
    let mut distinct = BTreeSet::new();
    for &site in sites {
        ensure!(
            site.is_finite() && distinct.insert(key(site)),
            "give finite, distinct fracture sites"
        );
    }
    ensure!(
        source.faces.len() == source.slots.len(),
        "invalid material slot domain"
    );
    for (name, ch) in source.channels.iter() {
        ensure!(
            ch.values.len() == source.positions.len() && (1..=4).contains(&ch.width),
            "invalid {name} channel domain"
        );
    }
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = -lo;
    for p in &source.positions {
        let p = DVec3::from_array(p.map(f64::from));
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let span = (hi - lo).max_element();
    ensure!(
        span.is_finite() && span > 0.,
        "fracture needs a closed mesh with positive extent"
    );
    let origin = (lo + hi) * 0.5;
    let room = vork_limits::host::Budget::new(usize::MAX);
    let (raw_points, raw_faces) = connectivity::topology_in(source, &room)?;
    let centered_points: Vec<DVec3> = raw_points.iter().map(|&p| p - origin).collect();
    let (source_solid, _source_charge) = Mesh::import_topology(&room, &centered_points, &raw_faces)
        .context("operand source")?;
    let source_id = source_solid
        .source_id()
        .context("kernel did not preserve the original mesh identity")?;
    let centered_sites: Vec<DVec3> = sites.iter().map(|&s| s - origin).collect();
    let box_lo = lo - origin - DVec3::splat(span);
    let box_hi = hi - origin + DVec3::splat(span);
    let src_lo = lo - origin;
    let src_hi = hi - origin;
    let eps = span * 1e-10;
    let noise_params = NoiseParams::from_option(noise, seed, span)?;

    let mut channel_specs = BTreeMap::<String, usize>::new();
    for (name, ch) in source.channels.iter() {
        channel_specs.insert(name.clone(), ch.width);
    }
    channel_specs.entry("NORMAL".into()).or_insert(3);
    channel_specs.entry("TEXCOORD_0".into()).or_insert(2);
    channel_specs.entry("TANGENT".into()).or_insert(4);
    let channel_order: Vec<(String, usize)> = channel_specs
        .iter()
        .map(|(k, &w)| (k.clone(), w))
        .collect();
    let normal_ch_idx = channel_order.iter().position(|(k, _)| k == "NORMAL");

    let empty_channels = || -> Channels {
        channel_specs
            .iter()
            .map(|(k, &width)| {
                (
                    k.clone(),
                    Channel {
                        width,
                        values: Vec::new(),
                    },
                )
            })
            .collect()
    };

    let mut cell_planes = Vec::with_capacity(sites.len());

    // Fast planar path when noise is absent or amplitude == 0.
    let Some(ref np) = noise_params else {
        let mut out_cells = Vec::with_capacity(sites.len());
        for (i, &site) in centered_sites.iter().enumerate() {
            let mut poly = Polyhedron::from_box(box_lo, box_hi);
            let mut neighbours: Vec<_> = (0..centered_sites.len()).filter(|&j| j != i).collect();
            neighbours.sort_by(|&x, &y| {
                site.distance_squared(centered_sites[x])
                    .total_cmp(&site.distance_squared(centered_sites[y]))
            });
            for j in neighbours {
                let delta = centered_sites[j] - site;
                if poly.faces.iter().all(|f| {
                    f.ring.iter().all(|&v| {
                        4. * (1. + 1e-9) * poly.verts[v].distance_squared(site)
                            < delta.length_squared()
                    })
                }) {
                    break;
                }
                poly.cut(site + delta * 0.5, delta.normalize(), j, eps);
            }
            cell_planes.push(Vec::new());
            if poly.faces.is_empty() {
                out_cells.push(CenteredCell {
                    positions: Vec::new(),
                    faces: Vec::new(),
                    slots: Vec::new(),
                    channels: empty_channels(),
                    hull_boundary: Vec::new(),
                });
                continue;
            }
            let (cell_points, cell_tris, cell_neighbours) = poly.triangulate();
            let (cell_solid, _cell_charge) = Solid::import_in(&cell_points, &cell_tris, &room)
                .with_context(|| format!("fracture site {i}: operand Voronoi cell"))?;
            let cell_id = cell_solid
                .source_id()
                .context("kernel did not preserve the Voronoi cell identity")?;
            let exact = Solid::combine_refs(&[&source_solid, &cell_solid], Operation::Intersection)
                .map_err(anyhow::Error::msg)
                .with_context(|| format!("fracture site {i}"))?
                .exact_in(&room)
                .with_context(|| format!("fracture site {i}"))?;
            if exact.triangles.is_empty() {
                out_cells.push(CenteredCell {
                    positions: Vec::new(),
                    faces: Vec::new(),
                    slots: Vec::new(),
                    channels: empty_channels(),
                    hull_boundary: Vec::new(),
                });
                continue;
            }
            let boundary = vork_manifold::pack_in(exact, &room)
                .with_context(|| format!("fracture site {i}"))?;

            let mut positions = Vec::with_capacity(boundary.triangles.len() * 3);
            let mut faces = Vec::with_capacity(boundary.triangles.len());
            let mut slots = Vec::with_capacity(boundary.triangles.len());
            let mut channels = empty_channels();
            let mut temp_mesh_positions = Vec::with_capacity(boundary.triangles.len() * 3);

            for (triangle, &rel) in boundary.triangles.iter().zip(&boundary.sources) {
                let tri = triangle.map(|v| DVec3::from_array(boundary.points[v as usize]));
                let first = u32::try_from(positions.len())?;
                ensure!(
                    first <= u32::MAX - 2,
                    "fracture result exceeds the index limit"
                );
                if rel.original == source_id {
                    let source_index = rel.triangle as usize;
                    let face = source.faces[source_index];
                    let [a, b, c] = face.map(|idx| {
                        DVec3::from_array(source.positions[idx as usize].map(f64::from)) - origin
                    });
                    let n = (b - a).cross(c - a);
                    let n_len2 = n.length_squared();
                    for p in tri {
                        let w = [
                            (b - p).cross(c - p).dot(n) / n_len2,
                            (c - p).cross(a - p).dot(n) / n_len2,
                            (a - p).cross(b - p).dot(n) / n_len2,
                        ];
                        positions.push(p);
                        temp_mesh_positions.push(p.as_vec3().to_array());
                        for (name, ch) in channels.0.iter_mut() {
                            let mut v = if let Some(input) = source.channels.get(name) {
                                std::array::from_fn(|k| {
                                    (0..3)
                                        .map(|j| input.values[face[j] as usize][k] as f64 * w[j])
                                        .sum::<f64>() as f32
                                })
                            } else if name == "NORMAL" {
                                [n.x as f32, n.y as f32, n.z as f32, 0.]
                            } else if name.starts_with("COLOR_") {
                                [1.; 4]
                            } else {
                                [0.; 4]
                            };
                            if name == "NORMAL" {
                                let sign = if rel.backside { -1. } else { 1. };
                                let normal = glam::Vec3::new(v[0], v[1], v[2])
                                    .try_normalize()
                                    .context("source shading normal vanishes on the cut")?
                                    * sign;
                                v = [normal.x, normal.y, normal.z, 0.];
                            }
                            if name == "TANGENT" && rel.backside {
                                v[3] = -v[3];
                            }
                            ch.values.push(v);
                        }
                    }
                    slots.push(source.slots[source_index]);
                } else {
                    ensure!(
                        rel.original == cell_id,
                        "fracture site {i}: unexpected source face identity"
                    );
                    let neighbour = cell_neighbours[rel.triangle as usize];
                    let mut n = match neighbour {
                        Some(other) => (centered_sites[other] - site).normalize(),
                        None => (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize(),
                    };
                    if rel.backside {
                        n = -n;
                    }
                    // Choose the same UV basis on opposite sides of a shared seam.
                    let axis = if neighbour.is_some_and(|other| other < i) {
                        -n
                    } else {
                        n
                    };
                    let u = axis.any_orthonormal_vector();
                    let v_axis = axis.cross(u);
                    for p in tri {
                        let world = p + origin;
                        positions.push(p);
                        temp_mesh_positions.push(p.as_vec3().to_array());
                        for (name, ch) in channels.0.iter_mut() {
                            let val = if name == "NORMAL" {
                                [n.x as f32, n.y as f32, n.z as f32, 0.]
                            } else if name == "TEXCOORD_0" {
                                [world.dot(u) as f32, world.dot(v_axis) as f32, 0., 0.]
                            } else if name.starts_with("COLOR_") {
                                [1.; 4]
                            } else {
                                [0.; 4]
                            };
                            ch.values.push(val);
                        }
                    }
                    slots.push(
                        source.slot_count + u32::try_from(neighbour.unwrap_or(sites.len()))?,
                    );
                }
                faces.push([first, first + 1, first + 2]);
            }

            let mut finish_mesh = Mesh {
                positions: temp_mesh_positions,
                vertex_ids: Vec::new(),
                faces,
                slots,
                slot_count: source.slot_count + u32::try_from(sites.len() + 1)?,
                channels,
                missing: Default::default(),
            };
            finish_mesh.finish()?;
            let hull_boundary = vec![true; positions.len()];
            out_cells.push(CenteredCell {
                positions,
                faces: finish_mesh.faces,
                slots: finish_mesh.slots,
                channels: finish_mesh.channels,
                hull_boundary,
            });
        }
        return Ok((origin, out_cells, cell_planes));
    };

    // Pure post-boolean shared per-seam fracture topography (D-028 Option A):
    // Stage 1: Exact planar convex Voronoi boolean (fast and unconditionally manifold for any
    // site layout, thin shells, or cocircular radial patterns).
    let mut work_cells: Vec<CellWork> = Vec::with_capacity(sites.len());
    for (i, &site) in centered_sites.iter().enumerate() {
        let mut poly = Polyhedron::from_box(box_lo, box_hi);
        let mut neighbours: Vec<_> = (0..centered_sites.len()).filter(|&j| j != i).collect();
        neighbours.sort_by(|&x, &y| {
            site.distance_squared(centered_sites[x])
                .total_cmp(&site.distance_squared(centered_sites[y]))
        });
        let mut planes = Vec::new();
        for j in neighbours {
            let delta = centered_sites[j] - site;
            if poly.faces.iter().all(|f| {
                f.ring.iter().all(|&v| {
                    4. * (1. + 1e-9) * poly.verts[v].distance_squared(site)
                        < delta.length_squared()
                })
            }) {
                break;
            }
            let mid = site + delta * 0.5;
            let n = delta.normalize();
            poly.cut(mid, n, j, eps);
            planes.push((mid, n));
        }
        // Include source AABB half-spaces so projected convex collision hulls never
        // protrude outside the original object envelope (e.g. below a resting floor).
        planes.extend([
            (DVec3::new(src_lo.x, 0., 0.), -DVec3::X),
            (DVec3::new(src_hi.x, 0., 0.), DVec3::X),
            (DVec3::new(0., src_lo.y, 0.), -DVec3::Y),
            (DVec3::new(0., src_hi.y, 0.), DVec3::Y),
            (DVec3::new(0., 0., src_lo.z), -DVec3::Z),
            (DVec3::new(0., 0., src_hi.z), DVec3::Z),
        ]);
        cell_planes.push(planes);
        if poly.faces.is_empty() {
            work_cells.push(CellWork {
                ext_tris: Vec::new(),
                seam_tris: BTreeMap::new(),
            });
            continue;
        }
        let (cell_points, cell_tris, cell_neighbours) = poly.triangulate();
        let (cell_solid, _cell_charge) = Solid::import_in(&cell_points, &cell_tris, &room)
            .with_context(|| format!("fracture site {i}: operand Voronoi cell"))?;
        let cell_id = cell_solid
            .source_id()
            .context("kernel did not preserve the Voronoi cell identity")?;
        let exact = Solid::combine_refs(&[&source_solid, &cell_solid], Operation::Intersection)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("fracture site {i}"))?
            .exact_in(&room)
            .with_context(|| format!("fracture site {i}"))?;
        if exact.triangles.is_empty() {
            work_cells.push(CellWork {
                ext_tris: Vec::new(),
                seam_tris: BTreeMap::new(),
            });
            continue;
        }
        let boundary = vork_manifold::pack_in(exact, &room)
            .with_context(|| format!("fracture site {i}"))?;

        let mut ext_tris = Vec::new();
        let mut seam_tris: BTreeMap<usize, Vec<[DVec3; 3]>> = BTreeMap::new();
        for (triangle, &rel) in boundary.triangles.iter().zip(&boundary.sources) {
            let tri = triangle.map(|v| DVec3::from_array(boundary.points[v as usize]));
            if rel.original == source_id {
                let source_index = rel.triangle as usize;
                let face = source.faces[source_index];
                let [a, b, c] = face.map(|idx| {
                    DVec3::from_array(source.positions[idx as usize].map(f64::from)) - origin
                });
                let n = (b - a).cross(c - a);
                let n_len2 = n.length_squared();
                let mut attrs = vec![[[0.0f32; 4]; 3]; channel_order.len()];
                for (corner, &p) in tri.iter().enumerate() {
                    let w = [
                        (b - p).cross(c - p).dot(n) / n_len2,
                        (c - p).cross(a - p).dot(n) / n_len2,
                        (a - p).cross(b - p).dot(n) / n_len2,
                    ];
                    for (ci, (name, _)) in channel_order.iter().enumerate() {
                        let mut v = if let Some(input) = source.channels.get(name) {
                            std::array::from_fn(|k| {
                                (0..3)
                                    .map(|j| input.values[face[j] as usize][k] as f64 * w[j])
                                    .sum::<f64>() as f32
                            })
                        } else if name == "NORMAL" {
                            [n.x as f32, n.y as f32, n.z as f32, 0.]
                        } else if name.starts_with("COLOR_") {
                            [1.; 4]
                        } else {
                            [0.; 4]
                        };
                        if name == "NORMAL" {
                            let sign = if rel.backside { -1. } else { 1. };
                            let normal = glam::Vec3::new(v[0], v[1], v[2])
                                .try_normalize()
                                .context("source shading normal vanishes on the cut")?
                                * sign;
                            v = [normal.x, normal.y, normal.z, 0.];
                        }
                        if name == "TANGENT" && rel.backside {
                            v[3] = -v[3];
                        }
                        attrs[ci][corner] = v;
                    }
                }
                ext_tris.push(ExtTri {
                    pos: tri,
                    slot: source.slots[source_index],
                    attrs,
                });
            } else {
                ensure!(
                    rel.original == cell_id,
                    "fracture site {i}: unexpected source face identity"
                );
                let nb = cell_neighbours[rel.triangle as usize].unwrap_or(sites.len());
                seam_tris.entry(nb).or_default().push(tri);
            }
        }
        work_cells.push(CellWork {
            ext_tris,
            seam_tris,
        });
    }

    // Stage 2: Shared-seam boundary reconciliation, conforming subdivision, high-frequency relief,
    // crease-aware normals, and seam-aligned triplanar UVs.
    let emitted_interior = relief::apply_post_boolean_relief(
        &mut work_cells,
        &centered_sites,
        origin,
        span,
        normal_ch_idx,
        np,
    );

    let mut out_cells = Vec::with_capacity(sites.len());
    for (work, interior) in work_cells.into_iter().zip(emitted_interior) {
        let total_tris = work.ext_tris.len() + interior.len();
        if total_tris == 0 {
            out_cells.push(CenteredCell {
                positions: Vec::new(),
                faces: Vec::new(),
                slots: Vec::new(),
                channels: empty_channels(),
                hull_boundary: Vec::new(),
            });
            continue;
        }
        let mut positions = Vec::with_capacity(total_tris * 3);
        let mut hull_boundary = Vec::with_capacity(total_tris * 3);
        let mut faces = Vec::with_capacity(total_tris);
        let mut slots = Vec::with_capacity(total_tris);
        let mut channels = empty_channels();
        let mut temp_mesh_positions = Vec::with_capacity(total_tris * 3);

        for ext in work.ext_tris {
            let first = u32::try_from(positions.len())?;
            ensure!(
                first <= u32::MAX - 2,
                "fracture result exceeds the index limit"
            );
            for corner in 0..3 {
                let p = ext.pos[corner];
                positions.push(p);
                hull_boundary.push(true);
                temp_mesh_positions.push(p.as_vec3().to_array());
                for (ci, (_, ch)) in channels.0.iter_mut().enumerate() {
                    ch.values.push(ext.attrs[ci][corner]);
                }
            }
            slots.push(ext.slot);
            faces.push([first, first + 1, first + 2]);
        }

        for itri in interior {
            let first = u32::try_from(positions.len())?;
            ensure!(
                first <= u32::MAX - 2,
                "fracture result exceeds the index limit"
            );
            for corner in 0..3 {
                let p = itri.pos[corner];
                let n = itri.normals[corner];
                let uv = itri.uvs[corner];
                positions.push(p);
                hull_boundary.push(itri.boundary_mask[corner]);
                temp_mesh_positions.push(p.as_vec3().to_array());
                for (name, ch) in channels.0.iter_mut() {
                    let val = if name == "NORMAL" {
                        [n.x as f32, n.y as f32, n.z as f32, 0.]
                    } else if name == "TEXCOORD_0" {
                        [uv[0], uv[1], 0., 0.]
                    } else if name.starts_with("COLOR_") {
                        [1.; 4]
                    } else {
                        [0.; 4]
                    };
                    ch.values.push(val);
                }
            }
            slots.push(source.slot_count + u32::try_from(itri.neighbour)?);
            faces.push([first, first + 1, first + 2]);
        }

        let mut finish_mesh = Mesh {
            positions: temp_mesh_positions,
            vertex_ids: Vec::new(),
            faces,
            slots,
            slot_count: source.slot_count + u32::try_from(sites.len() + 1)?,
            channels,
            missing: Default::default(),
        };
        finish_mesh.finish()?;
        out_cells.push(CenteredCell {
            positions,
            faces: finish_mesh.faces,
            slots: finish_mesh.slots,
            channels: finish_mesh.channels,
            hull_boundary,
        });
    }
    Ok((origin, out_cells, cell_planes))
}

/// Cut cells, retaining each neighbour's identity in the temporary cut-face slots.
pub fn cells(source: &Mesh, sites: &[DVec3]) -> Result<Vec<Mesh>> {
    let (origin, centered, _) = intersect_cells(source, sites, None, 0)?;
    let slot_count = source.slot_count + u32::try_from(sites.len() + 1)?;
    Ok(centered
        .into_iter()
        .map(|cell| Mesh {
            positions: cell
                .positions
                .into_iter()
                .map(|p| (p + origin).as_vec3().to_array())
                .collect(),
            vertex_ids: Vec::new(),
            faces: cell.faces,
            slots: cell.slots,
            slot_count,
            channels: cell.channels,
            missing: Default::default(),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_seam_has_source_space_centroid_and_area() -> Result<()> {
        let source = super::super::wall_tests::shape("box", json!({"size":[2,2,2]}));
        let options = serde_json::from_value(
            json!({"name":"wall","input":"box","sites":[[-0.5,0,0],[0.5,0,0]]}),
        )?;
        let result = build(&source, options)?;
        assert_eq!(result["pieces"].as_array().unwrap().len(), 2);
        let seam = &result["adjacency"][0];
        assert!((seam["area"].as_f64().unwrap() - 4.).abs() < 1e-5);
        for x in seam["centroid"].as_array().unwrap() {
            assert!(x.as_f64().unwrap().abs() < 1e-6);
        }
        assert_eq!(seam["normal"], json!([1., 0., 0.]));
        Ok(())
    }
    #[test]
    fn disconnected_cut_regions_only_link_the_pieces_sharing_area() -> Result<()> {
        let cube = super::super::wall_tests::shape("box", json!({"size":[2,2,2]}));
        let source = boolean(
            BooleanOperation::Union,
            vec![
                (&GeometryOperand::Name("one".into()), cube.clone()),
                (
                    &super::super::wall_tests::placed("two", [0., 4., 0.], None),
                    cube,
                ),
            ],
        )?;
        let options = serde_json::from_value(
            json!({"name":"blocks","input":"pair","sites":[[-0.5,0,0],[0.5,0,0]]}),
        )?;
        let result = build(&source, options)?;
        assert_eq!(result["pieces"].as_array().unwrap().len(), 4);
        let seams = result["adjacency"].as_array().unwrap();
        assert_eq!(seams.len(), 2);
        for seam in seams {
            assert!((seam["area"].as_f64().unwrap() - 4.).abs() < 1e-5);
        }
        Ok(())
    }
    #[test]
    fn seeded_cells_conserve_source_volume() -> Result<()> {
        let source = super::super::wall_tests::shape("box", json!({"size":[0.6,0.28,0.24]}));
        let sites: Vec<[f64; 3]> = crate::scatter::volume_points(&source, 6, 7)?
            .into_iter()
            .map(|p| p.to_array())
            .collect();
        let options =
            serde_json::from_value(json!({"name":"brick","input":"box","sites":sites}))?;
        let result = build(&source, options)?;
        let pieces = result["pieces"].as_array().unwrap();
        assert_eq!(pieces.len(), 6);
        let sum: f64 = pieces.iter().map(|p| p["volume"].as_f64().unwrap()).sum();
        assert!((sum - source.solid()?.volume()).abs() < 1e-7);
        Ok(())
    }
    #[test]
    fn rejects_removed_pieces_option() {
        let err = serde_json::from_value::<Options>(
            json!({"name":"brick","input":"box","pieces":6,"seed":7}),
        )
        .err()
        .expect("pieces option should be rejected");
        assert!(err.to_string().contains("unknown field `pieces`"), "{err}");
    }
    #[test]
    fn bisector_of_two_sites_cuts_box_into_equal_volumes() -> Result<()> {
        let source = super::super::wall_tests::shape("box", json!({"size":[2,2,2]}));
        let pieces = cells(&source, &[-DVec3::X, DVec3::X])?;
        for (site, piece) in pieces.iter().enumerate() {
            assert!((piece.solid()?.volume() - 4.).abs() < 1e-5);
            assert!(piece.slots.contains(&(source.slot_count + 1 - site as u32)));
        }
        Ok(())
    }
    #[test]
    fn concentric_radial_sites_far_from_origin_preserve_attributes_slots_and_seams() -> Result<()> {
        let mut source = super::super::wall_tests::shape("box", json!({"size":[0.48,0.009,0.36]}));
        let offset = DVec3::new(3.0, 2.0, -5.0);
        for p in &mut source.positions {
            p[0] += offset.x as f32;
            p[1] += offset.y as f32;
            p[2] += offset.z as f32;
        }
        let n_verts = source.positions.len();
        source.channels.insert(
            "COLOR_0".into(),
            Channel {
                width: 4,
                values: vec![[0.25, 0.5, 0.75, 1.0]; n_verts],
            },
        );
        source.channels.insert(
            "TEXCOORD_0".into(),
            Channel {
                width: 2,
                values: vec![[0.25, 0.75, 0.0, 0.0]; n_verts],
            },
        );
        let half = source.faces.len() / 2;
        source.slots = (0..source.faces.len())
            .map(|i| u32::from(i >= half))
            .collect();
        source.slot_count = 2;

        // Concentric polar sites around the corner contact: cocircular points whose
        // radial bisectors all meet along the vertical line through `contact`.
        let contact = DVec3::new(3.0 - 0.24, 2.0 - 0.0045, -5.0 - 0.18);
        let sectors = 6usize;
        let radii = [0.03, 0.10, 0.22];
        let mut sites = Vec::new();
        for &r in &radii {
            for k in 0..sectors {
                let theta = ((k as f64) + 0.5) * (std::f64::consts::FRAC_PI_2 / sectors as f64);
                sites.push([
                    contact.x + r * theta.cos(),
                    contact.y,
                    contact.z + r * theta.sin(),
                ]);
            }
        }
        let options: Options = serde_json::from_value(json!({
            "name": "pane",
            "input": "source",
            "sites": sites,
            "materials": ["front", "back"],
            "interior_material": "edge"
        }))?;
        let first = build(&source, options.clone())?;
        let second = build(&source, options)?;
        assert_eq!(first, second, "fracture output must be deterministic");

        let pieces = first["pieces"].as_array().unwrap();
        assert_eq!(pieces.len(), sectors * radii.len());
        let volume_sum: f64 = pieces.iter().map(|p| p["volume"].as_f64().unwrap()).sum();
        assert!((volume_sum - source.solid()?.volume()).abs() < 1e-9);

        let mut seen_slots = BTreeSet::new();
        let mut radial_orientations = BTreeSet::new();
        let mut cut_tris = 0usize;
        let mut radial_tris = 0usize;
        for node in first["nodes"].as_array().unwrap() {
            assert_eq!(node["materials"], json!(["front", "back", "edge"]));
            let gname = node["geometry"].as_str().unwrap();
            let centre: [f64; 3] = serde_json::from_value(node["translation"].clone())?;
            let centre = DVec3::from_array(centre);
            let geom = &first["geometry"][gname];
            let pos: Vec<[f64; 3]> = serde_json::from_value(geom["attributes"]["POSITION"]["data"].clone())?;
            let nrm: Vec<[f64; 3]> = serde_json::from_value(geom["attributes"]["NORMAL"]["data"].clone())?;
            let col: Vec<[f64; 4]> = serde_json::from_value(geom["attributes"]["COLOR_0"]["data"].clone())?;
            let uv: Vec<[f64; 2]> = serde_json::from_value(geom["attributes"]["TEXCOORD_0"]["data"].clone())?;
            let ranges = geom["material_ranges"].as_array().unwrap();
            // Faces are grouped by slot, so each slot appears at most once.
            let mut slot_runs = BTreeSet::new();
            for range in ranges {
                let slot = range["material_index"].as_u64().unwrap();
                assert!(slot_runs.insert(slot), "slot {slot} split across multiple ranges");
                seen_slots.insert(slot);
                let start = range["start"].as_u64().unwrap() as usize;
                let count = range["count"].as_u64().unwrap() as usize;
                if slot < 2 {
                    for idx in start..start + count {
                        for k in 0..4 {
                            assert!((col[idx][k] - [0.25, 0.5, 0.75, 1.0][k]).abs() < 1e-5);
                        }
                        for k in 0..2 {
                            assert!((uv[idx][k] - [0.25, 0.75][k]).abs() < 1e-5);
                        }
                    }
                } else {
                    for idx in (start..start + count).step_by(3) {
                        cut_tris += 1;
                        let n = DVec3::from_array(nrm[idx]);
                        assert!((n.length() - 1.0).abs() < 1e-5);
                        let p = DVec3::from_array(pos[idx]) + centre;
                        if (n.dot(p - contact)).abs() < 1e-6 {
                            radial_tris += 1;
                            let key = [
                                (n.x.abs() * 1000.0).round() as i64,
                                (n.y.abs() * 1000.0).round() as i64,
                                (n.z.abs() * 1000.0).round() as i64,
                            ];
                            radial_orientations.insert(key);
                        }
                    }
                }
            }
        }
        assert_eq!(seen_slots, BTreeSet::from([0, 1, 2]));
        assert!(radial_orientations.len() >= 4, "got {radial_orientations:?}");
        assert!(cut_tris > radial_tris, "expected cross cracks too");

        // Verify adjacency graph is connected across all pieces.
        let adj = first["adjacency"].as_array().unwrap();
        let mut reachable = BTreeSet::from([pieces[0]["name"].as_str().unwrap().to_owned()]);
        loop {
            let before = reachable.len();
            for seam in adj {
                let a = seam["a"].as_str().unwrap();
                let b = seam["b"].as_str().unwrap();
                if reachable.contains(a) || reachable.contains(b) {
                    reachable.insert(a.to_owned());
                    reachable.insert(b.to_owned());
                }
            }
            if reachable.len() == before {
                break;
            }
        }
        assert_eq!(reachable.len(), pieces.len());
        Ok(())
    }
    #[test]
    fn unindexed_triangle_soup_fractures_cleanly() -> Result<()> {
        let base = super::super::wall_tests::shape("box", json!({"size":[0.48,0.009,0.36]}));
        let mut soup_pos = Vec::new();
        let mut soup_faces = Vec::new();
        for f in &base.faces {
            let start = soup_pos.len() as u32;
            for &v in f {
                soup_pos.push(base.positions[v as usize]);
            }
            soup_faces.push([start, start + 1, start + 2]);
        }
        let soup = Mesh {
            positions: soup_pos,
            vertex_ids: Vec::new(),
            slots: vec![0; soup_faces.len()],
            faces: soup_faces,
            slot_count: 1,
            channels: Default::default(),
            missing: Default::default(),
        };
        let options: Options = serde_json::from_value(json!({
            "name": "welded",
            "input": "soup",
            "sites": [[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]]
        }))?;
        let result = build(&soup, options)?;
        assert_eq!(result["pieces"].as_array().unwrap().len(), 2);
        assert_eq!(result["adjacency"].as_array().unwrap().len(), 1);
        let sum: f64 = result["pieces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["volume"].as_f64().unwrap())
            .sum();
        assert!((sum - 0.48 * 0.009 * 0.36).abs() < 1e-8);
        Ok(())
    }

    fn validate_piece_geometry(geom: &Value, name: &str) -> Result<()> {
        let pos: Vec<[f32; 3]> =
            serde_json::from_value(geom["attributes"]["POSITION"]["data"].clone())?;
        let idx: Vec<u32> = serde_json::from_value(geom["indices"]["data"].clone())?;
        let faces: Vec<[u32; 3]> = idx.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let mesh = Mesh {
            positions: pos,
            vertex_ids: Vec::new(),
            faces,
            slots: vec![0; idx.len() / 3],
            slot_count: 1,
            channels: Default::default(),
            missing: Default::default(),
        };
        let room = vork_limits::host::Budget::new(usize::MAX);
        mesh.validate_in(&room)
            .with_context(|| format!("piece {name} failed watertight manifold validation"))?;
        Ok(())
    }

    fn hollow_cylinder_mesh(
        r_out: f64,
        r_in: f64,
        height: f64,
        seg_u: usize,
        seg_y: usize,
    ) -> Mesh {
        // Closed thick-walled hollow vase/cylinder: outer wall, inner wall, bottom ring, top rim.
        let mut positions = Vec::new();
        let mut faces = Vec::new();
        let mut idx_outer = vec![vec![0u32; seg_u]; seg_y + 1];
        let mut idx_inner = vec![vec![0u32; seg_u]; seg_y + 1];
        for iy in 0..=seg_y {
            let t = iy as f64 / seg_y as f64;
            let y = t * height;
            let bulge = 1.0 + 0.18 * (t * std::f64::consts::PI).sin();
            let ro = r_out * bulge;
            let ri = ro - (r_out - r_in);
            for iu in 0..seg_u {
                let ang = (iu as f64) * std::f64::consts::TAU / (seg_u as f64);
                let (c, s) = (ang.cos(), ang.sin());
                idx_outer[iy][iu] = positions.len() as u32;
                positions.push([(ro * c) as f32, y as f32, (ro * s) as f32]);
                idx_inner[iy][iu] = positions.len() as u32;
                positions.push([(ri * c) as f32, y as f32, (ri * s) as f32]);
            }
        }
        for iy in 0..seg_y {
            for iu in 0..seg_u {
                let nu = (iu + 1) % seg_u;
                // Outer wall (outward normal)
                let (a, b, c, d) = (
                    idx_outer[iy][iu],
                    idx_outer[iy][nu],
                    idx_outer[iy + 1][nu],
                    idx_outer[iy + 1][iu],
                );
                faces.push([a, c, b]);
                faces.push([a, d, c]);
                // Inner wall (inward normal toward axis)
                let (a, b, c, d) = (
                    idx_inner[iy][iu],
                    idx_inner[iy][nu],
                    idx_inner[iy + 1][nu],
                    idx_inner[iy + 1][iu],
                );
                faces.push([a, b, c]);
                faces.push([a, c, d]);
            }
        }
        // Bottom cap ring (y = 0, normal -Y) and top rim ring (y = height, normal +Y)
        for iu in 0..seg_u {
            let nu = (iu + 1) % seg_u;
            let (o0, o1, i0, i1) = (
                idx_outer[0][iu],
                idx_outer[0][nu],
                idx_inner[0][iu],
                idx_inner[0][nu],
            );
            faces.push([o0, o1, i1]);
            faces.push([o0, i1, i0]);
            let (o0, o1, i0, i1) = (
                idx_outer[seg_y][iu],
                idx_outer[seg_y][nu],
                idx_inner[seg_y][iu],
                idx_inner[seg_y][nu],
            );
            faces.push([o0, i1, o1]);
            faces.push([o0, i0, i1]);
        }
        let n_faces = faces.len();
        Mesh {
            positions,
            vertex_ids: Vec::new(),
            faces,
            slots: vec![0; n_faces],
            slot_count: 1,
            channels: Default::default(),
            missing: Default::default(),
        }
    }

    #[test]
    fn nonplanar_concrete_block_is_watertight_conserves_volume_and_bounds_uv_stretch() -> Result<()> {
        let source = super::super::wall_tests::shape("box", json!({"size":[0.24, 0.24, 0.24]}));
        let sites: Vec<[f64; 3]> = crate::scatter::volume_points(&source, 10, 19)?
            .into_iter()
            .map(|p| p.to_array())
            .collect();
        let options: Options = serde_json::from_value(json!({
            "name": "concrete",
            "input": "box",
            "sites": sites,
            "seed": 42,
            "materials": ["ext"],
            "interior_material": "cut",
            "noise": {"amplitude": 0.011, "wavelength": 0.045, "detail": 0.008, "octaves": 4}
        }))?;
        let first = build(&source, options.clone())?;
        let second = build(&source, options)?;
        assert_eq!(first, second, "non-planar fracture must be deterministic");

        let pieces = first["pieces"].as_array().unwrap();
        assert!(pieces.len() >= 10);
        let sum: f64 = pieces.iter().map(|p| p["volume"].as_f64().unwrap()).sum();
        assert!(
            (sum - source.solid()?.volume()).abs() < 1e-6,
            "volume sum {sum} vs source {}",
            source.solid()?.volume()
        );
        assert!(!first["adjacency"].as_array().unwrap().is_empty());

        let mut distinct_cut_normals = BTreeSet::new();
        let mut max_uv_stretch = 0.0_f64;
        for piece in pieces {
            let pname = piece["name"].as_str().unwrap();
            let geom = &first["geometry"][pname];
            validate_piece_geometry(geom, pname)?;

            let pos: Vec<[f64; 3]> =
                serde_json::from_value(geom["attributes"]["POSITION"]["data"].clone())?;
            let nrm: Vec<[f64; 3]> =
                serde_json::from_value(geom["attributes"]["NORMAL"]["data"].clone())?;
            let uv: Vec<[f64; 2]> =
                serde_json::from_value(geom["attributes"]["TEXCOORD_0"]["data"].clone())?;
            let tan: Vec<[f64; 4]> =
                serde_json::from_value(geom["attributes"]["TANGENT"]["data"].clone())?;
            for t in &tan {
                let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
                assert!((len - 1.0).abs() < 1e-3 && t[3].abs() == 1.0);
            }
            for range in geom["material_ranges"].as_array().unwrap() {
                if range["material_index"].as_u64().unwrap() != 1 {
                    continue;
                }
                let start = range["start"].as_u64().unwrap() as usize;
                let count = range["count"].as_u64().unwrap() as usize;
                for idx in (start..start + count).step_by(3) {
                    let n = DVec3::from_array(nrm[idx]);
                    assert!((n.length() - 1.0).abs() < 1e-3);
                    distinct_cut_normals.insert([
                        (n.x * 20.0).round() as i32,
                        (n.y * 20.0).round() as i32,
                        (n.z * 20.0).round() as i32,
                    ]);
                    // Check triplanar UV area preservation (ratio of 3D area to UV area <= sqrt(3) + tol).
                    let p0 = DVec3::from_array(pos[idx]);
                    let p1 = DVec3::from_array(pos[idx + 1]);
                    let p2 = DVec3::from_array(pos[idx + 2]);
                    let area3 = (p1 - p0).cross(p2 - p0).length() * 0.5;
                    let du1 = [uv[idx + 1][0] - uv[idx][0], uv[idx + 1][1] - uv[idx][1]];
                    let du2 = [uv[idx + 2][0] - uv[idx][0], uv[idx + 2][1] - uv[idx][1]];
                    let area2 = (du1[0] * du2[1] - du1[1] * du2[0]).abs() * 0.5;
                    if area3 > 1e-9 && area2 > 1e-12 {
                        max_uv_stretch = max_uv_stretch.max(area3 / area2);
                    }
                }
            }
        }
        assert!(
            distinct_cut_normals.len() > 40,
            "expected rich 3D normal variation, got {}",
            distinct_cut_normals.len()
        );
        assert!(
            max_uv_stretch < 1.85,
            "expected triplanar UV stretch <= sqrt(3), got {max_uv_stretch}"
        );
        Ok(())
    }

    #[test]
    fn nonplanar_thin_glass_pane_keeps_flat_exteriors_and_curved_interiors() -> Result<()> {
        let source = super::super::wall_tests::shape("box", json!({"size":[0.32, 0.006, 0.24]}));
        let sectors = 6usize;
        let radii = [0.025, 0.08, 0.15];
        let mut sites = Vec::new();
        for &r in &radii {
            for k in 0..sectors {
                let theta = ((k as f64) + 0.5) * (std::f64::consts::TAU / sectors as f64);
                sites.push([r * theta.cos(), 0.0, r * theta.sin()]);
            }
        }
        let options: Options = serde_json::from_value(json!({
            "name": "glass",
            "input": "pane",
            "sites": sites,
            "seed": 7,
            "materials": ["glass"],
            "interior_material": "glass_cut",
            "noise": {"amplitude": 0.0022, "wavelength": 0.028, "detail": 0.002, "octaves": 2}
        }))?;
        let result = build(&source, options)?;
        let pieces = result["pieces"].as_array().unwrap();
        assert_eq!(pieces.len(), sectors * radii.len());
        let sum: f64 = pieces.iter().map(|p| p["volume"].as_f64().unwrap()).sum();
        assert!((sum - source.solid()?.volume()).abs() < 1e-7);

        let mut cut_normals = BTreeSet::new();
        for piece in pieces {
            let pname = piece["name"].as_str().unwrap();
            let centre: [f64; 3] = serde_json::from_value(piece["center"].clone())?;
            let geom = &result["geometry"][pname];
            validate_piece_geometry(geom, pname)?;

            let pos: Vec<[f64; 3]> =
                serde_json::from_value(geom["attributes"]["POSITION"]["data"].clone())?;
            let nrm: Vec<[f64; 3]> =
                serde_json::from_value(geom["attributes"]["NORMAL"]["data"].clone())?;
            for range in geom["material_ranges"].as_array().unwrap() {
                let slot = range["material_index"].as_u64().unwrap();
                let start = range["start"].as_u64().unwrap() as usize;
                let count = range["count"].as_u64().unwrap() as usize;
                if slot == 0 {
                    // Exterior front/back glass faces stay optically flat at y = ±0.003.
                    for idx in start..start + count {
                        let wy = pos[idx][1] + centre[1];
                        let n = DVec3::from_array(nrm[idx]);
                        if n.y.abs() > 0.99 {
                            assert!(
                                (wy.abs() - 0.003).abs() < 1e-5,
                                "exterior glass face distorted: wy={wy}"
                            );
                        }
                    }
                } else {
                    for idx in (start..start + count).step_by(3) {
                        let n = DVec3::from_array(nrm[idx]);
                        cut_normals.insert([
                            (n.x * 20.0).round() as i32,
                            (n.y * 20.0).round() as i32,
                            (n.z * 20.0).round() as i32,
                        ]);
                    }
                }
            }
        }
        assert!(
            cut_normals.len() > 25,
            "expected curved conchoidal glass normals, got {}",
            cut_normals.len()
        );
        Ok(())
    }

    #[test]
    fn nonplanar_hollow_ceramic_vase_stays_watertight_without_grazing_slits() -> Result<()> {
        let vase = hollow_cylinder_mesh(0.068, 0.0615, 0.22, 32, 12);
        let source_vol = vase.solid()?.volume();
        let mut sites = Vec::new();
        for ring in 0..4 {
            let y = 0.025 + (ring as f64) * 0.055;
            for k in 0..5 {
                let ang = (k as f64 + 0.35 * (ring as f64)) * std::f64::consts::TAU / 5.0;
                let r = 0.065;
                sites.push([r * ang.cos(), y, r * ang.sin()]);
            }
        }
        let options: Options = serde_json::from_value(json!({
            "name": "vase",
            "input": "vase",
            "sites": sites,
            "seed": 11,
            "materials": ["glaze"],
            "interior_material": "bisque",
            "noise": {"amplitude": 0.0032, "wavelength": 0.032, "detail": 0.0025, "octaves": 4}
        }))?;
        let result = build(&vase, options)?;
        let pieces = result["pieces"].as_array().unwrap();
        assert!(pieces.len() >= 18);
        let sum: f64 = pieces.iter().map(|p| p["volume"].as_f64().unwrap()).sum();
        assert!(
            (sum - source_vol).abs() < 1e-6,
            "vase volume conservation failed: {sum} vs {source_vol}"
        );
        for piece in pieces {
            let pname = piece["name"].as_str().unwrap();
            let centre: [f64; 3] = serde_json::from_value(piece["center"].clone())?;
            let geom = &result["geometry"][pname];
            validate_piece_geometry(geom, pname)?;
            // Verify curved exterior glaze vertices stay strictly on the original vase envelope.
            let pos: Vec<[f64; 3]> =
                serde_json::from_value(geom["attributes"]["POSITION"]["data"].clone())?;
            for range in geom["material_ranges"].as_array().unwrap() {
                if range["material_index"].as_u64().unwrap() != 0 {
                    continue;
                }
                let start = range["start"].as_u64().unwrap() as usize;
                let count = range["count"].as_u64().unwrap() as usize;
                for p in &pos[start..start + count] {
                    let wx = p[0] + centre[0];
                    let wy = p[1] + centre[1];
                    let wz = p[2] + centre[2];
                    let r = wx.hypot(wz);
                    let t = (wy / 0.22).clamp(0.0, 1.0);
                    let r_out = 0.068 * (1.0 + 0.18 * (t * std::f64::consts::PI).sin());
                    let r_in = r_out - (0.068 - 0.0615);
                    assert!(
                        r >= r_in - 0.0015 && r <= r_out + 0.0015,
                        "curved vase exterior vertex drifted off wall: r={r}, expected [{r_in}, {r_out}]"
                    );
                }
            }
        }
        assert!(!result["adjacency"].as_array().unwrap().is_empty());
        Ok(())
    }

    #[test]
    fn nonplanar_unwarped_collision_hulls_stay_inside_voronoi_halfspaces() -> Result<()> {
        let source = super::super::wall_tests::shape("box", json!({"size":[0.2, 0.2, 0.2]}));
        let sites = vec![[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]];
        let options: Options = serde_json::from_value(json!({
            "name": "pair",
            "input": "box",
            "sites": sites,
            "seed": 5,
            "noise": {"amplitude": 0.015, "wavelength": 0.05, "detail": 0.01, "octaves": 3}
        }))?;
        let result = build(&source, options)?;
        let pieces = result["pieces"].as_array().unwrap();
        assert_eq!(pieces.len(), 2);
        // Left piece (site x=-0.05) hull vertices must stay x <= 0; right piece (site x=+0.05) x >= 0.
        for (i, piece) in pieces.iter().enumerate() {
            let centre: [f64; 3] = serde_json::from_value(piece["center"].clone())?;
            let verts: Vec<[f64; 3]> = serde_json::from_value(piece["vertices"].clone())?;
            assert!(verts.len() >= 4);
            for v in verts {
                let wx = v[0] + centre[0];
                if i == 0 {
                    assert!(wx <= 1e-6, "left hull crossed bisector plane: x={wx}");
                } else {
                    assert!(wx >= -1e-6, "right hull crossed bisector plane: x={wx}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn noise_validation_and_zero_amplitude_equivalence() -> Result<()> {
        let source = super::super::wall_tests::shape("box", json!({"size":[0.2, 0.2, 0.2]}));
        let sites = vec![[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]];
        let planar: Options = serde_json::from_value(json!({
            "name": "p", "input": "box", "sites": sites
        }))?;
        let zero_amp: Options = serde_json::from_value(json!({
            "name": "p", "input": "box", "sites": sites, "noise": {"amplitude": 0.0}
        }))?;
        assert_eq!(build(&source, planar)?, build(&source, zero_amp)?);

        for bad in [
            json!({"amplitude": -0.01}),
            json!({"amplitude": 0.01, "wavelength": 0.0}),
            json!({"amplitude": 0.01, "octaves": 0}),
            json!({"amplitude": 0.01, "octaves": 7}),
            json!({"amplitude": 0.01, "detail": 0.0}),
        ] {
            let opt: Options = serde_json::from_value(json!({
                "name": "p", "input": "box", "sites": [[-0.05,0,0],[0.05,0,0]], "noise": bad
            }))?;
            assert!(build(&source, opt).is_err(), "expected error for {bad}");
        }
        let unknown = serde_json::from_value::<Options>(json!({
            "name": "p", "input": "box", "sites": [[-0.05,0,0],[0.05,0,0]],
            "noise": {"amplitude": 0.01, "bogus": 1}
        }));
        assert!(unknown.is_err());
        Ok(())
    }
}

type Triangle = [DVec3; 3];

fn points(cell: &CenteredCell, face: [u32; 3]) -> Triangle {
    face.map(|i| cell.positions[i as usize])
}

fn components(cell: &CenteredCell) -> Vec<Vec<usize>> {
    let mut edges = BTreeMap::<_, usize>::new();
    let mut adjacent = vec![Vec::new(); cell.faces.len()];
    for (i, face) in cell.faces.iter().enumerate() {
        let verts = points(cell, *face).map(key);
        for k in 0..3 {
            let (a, b) = (verts[k], verts[(k + 1) % 3]);
            if let Some(j) = edges.remove(&(b, a)) {
                adjacent[i].push(j);
                adjacent[j].push(i);
            } else {
                edges.insert((a, b), i);
            }
        }
    }
    let mut groups = Vec::new();
    let mut seen = vec![false; cell.faces.len()];
    for i in 0..seen.len() {
        if seen[i] {
            continue;
        }
        seen[i] = true;
        let mut stack = vec![i];
        let mut faces = Vec::new();
        while let Some(j) = stack.pop() {
            faces.push(j);
            for &k in &adjacent[j] {
                if !seen[k] {
                    seen[k] = true;
                    stack.push(k);
                }
            }
        }
        faces.sort_unstable();
        groups.push(faces);
    }
    groups
}

fn face_overlap(a: Triangle, b: Triangle, normal: DVec3) -> (f64, DVec3) {
    let mut ring = a.to_vec();
    let winding = (b[1] - b[0]).cross(b[2] - b[0]).dot(normal).signum();
    for i in 0..3 {
        let edge = b[(i + 1) % 3] - b[i];
        let side = |p: DVec3| winding * edge.cross(p - b[i]).dot(normal);
        let mut inside = Vec::new();
        for j in 0..ring.len() {
            let (p, q) = (ring[j], ring[(j + 1) % ring.len()]);
            let (d, e) = (side(p), side(q));
            if d >= 0. {
                inside.push(p);
            }
            if (d > 0. && e < 0.) || (d < 0. && e > 0.) {
                inside.push(p + (q - p) * (d / (d - e)));
            }
        }
        ring = inside;
    }
    let mut area = 0.;
    let mut moment = DVec3::ZERO;
    for i in 2..ring.len() {
        let [p, q, r] = [ring[0], ring[i - 1], ring[i]];
        let weight = (q - p).cross(r - p).dot(normal).abs() * 0.5;
        area += weight;
        moment += (p + q + r) * (weight / 3.);
    }
    (area, moment)
}

pub use vork_scene::libraries::geo::FractureOptions as Options;

pub fn build(source: &Mesh, options: Options) -> Result<Value> {
    let sites: Vec<_> = options.sites.into_iter().map(DVec3::from_array).collect();
    let mut materials = options.materials.unwrap_or_default();
    ensure!(
        materials.is_empty() || materials.len() == source.slot_count as usize,
        "supply one material name per exterior material slot"
    );
    if let Some(interior) = options.interior_material {
        ensure!(
            !materials.is_empty(),
            "supply exterior materials with interior_material"
        );
        materials.push(interior);
    } else if let Some(first) = materials.first().cloned() {
        materials.push(first);
    }
    let mut geometry = serde_json::Map::new();
    let mut nodes = Vec::new();
    let mut pieces = Vec::new();
    let mut cuts = BTreeMap::<(usize, usize), BTreeMap<usize, Vec<Triangle>>>::new();
    let (source_origin, centered_cells, cell_planes) =
        intersect_cells(source, &sites, options.noise.as_ref(), options.seed)?;
    let has_noise = options.noise.as_ref().is_some_and(|n| n.amplitude > 0.);
    for (site, cell) in centered_cells.into_iter().enumerate() {
        for mut faces in components(&cell) {
            let piece = pieces.len();
            let name = format!("{}_piece_{piece:03}", options.name);
            let ref_point = points(&cell, cell.faces[faces[0]])[0];
            let mut volume = 0.;
            let mut moment = DVec3::ZERO;
            for &f in &faces {
                let tri = points(&cell, cell.faces[f]);
                let [a, b, c] = tri.map(|p| p - ref_point);
                let v = a.dot(b.cross(c)) / 6.;
                volume += v;
                moment += (a + b + c) * (v / 4.);
                if let Some(other) = cell.slots[f].checked_sub(source.slot_count) {
                    ensure!(
                        (other as usize) < sites.len(),
                        "cell exceeded source bounds"
                    );
                    cuts.entry((site, other as usize))
                        .or_default()
                        .entry(piece)
                        .or_default()
                        .push(tri);
                }
            }
            ensure!(volume > 0., "fracture component has nonpositive volume");
            let centre_local = ref_point + moment / volume;
            let centre = source_origin + centre_local;
            faces.sort_by_key(|&f| cell.slots[f].min(source.slot_count));
            let mut mesh = Mesh {
                positions: vec![],
                vertex_ids: vec![],
                faces: vec![],
                slots: vec![],
                slot_count: source.slot_count + 1,
                channels: cell
                    .channels
                    .iter()
                    .map(|(k, v)| {
                        (
                            k.clone(),
                            Channel {
                                width: v.width,
                                values: vec![],
                            },
                        )
                    })
                    .collect(),
                missing: Default::default(),
            };
            let mut vertices = BTreeMap::new();
            let mut boundary_verts = BTreeMap::new();
            for f in faces {
                let base = u32::try_from(mesh.positions.len())?;
                for id in cell.faces[f] {
                    let idx = id as usize;
                    let p = cell.positions[idx] - centre_local;
                    mesh.positions.push(p.as_vec3().to_array());
                    vertices.insert(key(p), p.to_array());
                    if cell.hull_boundary[idx] {
                        boundary_verts.insert(key(p), p);
                    }
                    for (k, ch) in &mut mesh.channels.0 {
                        ch.values.push(cell.channels[k].values[idx]);
                    }
                }
                mesh.faces.push([base, base + 1, base + 2]);
                mesh.slots.push(cell.slots[f].min(source.slot_count));
            }
            geometry.insert(name.clone(), mesh.geometry());
            let mut node =
                json!({"type":"mesh","name":name,"geometry":name,"translation":centre.to_array()});
            if !materials.is_empty() {
                node["materials"] = json!(materials);
            }
            nodes.push(node);
            let mut hull_verts: Vec<[f64; 3]> = if has_noise {
                // Keep physics convex hulls strictly inside each piece's unwarped Voronoi
                // half-spaces so interlocking displaced render shards never start overlapped.
                let planes = &cell_planes[site];
                let source_pts: Vec<DVec3> = if boundary_verts.len() >= 4 {
                    boundary_verts.into_values().collect()
                } else {
                    vertices.values().map(|&v| DVec3::from_array(v)).collect()
                };
                let projected: Vec<DVec3> = source_pts
                    .into_iter()
                    .map(|v| {
                        let mut q = v + centre_local;
                        for _ in 0..32 {
                            let mut max_viol = 0.0_f64;
                            for &(mid, n) in planes {
                                let d = (q - mid).dot(n);
                                if d > 0. {
                                    q -= n * d;
                                    max_viol = max_viol.max(d);
                                }
                            }
                            if max_viol <= 1e-11 {
                                break;
                            }
                        }
                        q - centre_local
                    })
                    .collect();
                let mut plo = DVec3::splat(f64::INFINITY);
                let mut phi = -plo;
                for &q in &projected {
                    plo = plo.min(q);
                    phi = phi.max(q);
                }
                if (phi - plo).min_element() > 1e-5 {
                    let mut uniq = BTreeMap::new();
                    for q in projected {
                        uniq.insert(key(q), q.to_array());
                    }
                    if uniq.len() >= 4 {
                        uniq.into_values().collect()
                    } else {
                        vertices.into_values().collect()
                    }
                } else {
                    vertices.into_values().collect()
                }
            } else {
                vertices.into_values().collect()
            };
            // Ensure deterministic order (already sorted by BTreeMap key).
            let _ = &mut hull_verts;
            pieces.push(json!({"name":name,"center":centre.to_array(),"volume":volume,"vertices":hull_verts}));
        }
    }
    let mut adjacency = Vec::new();
    let tri_canon_key = |t: Triangle| -> [[u64; 3]; 3] {
        let mut ks = [key(t[0]), key(t[1]), key(t[2])];
        ks.sort_unstable();
        ks
    };
    for (&(i, j), left) in &cuts {
        if i >= j {
            continue;
        }
        let Some(right) = cuts.get(&(j, i)) else {
            continue;
        };
        let normal = (sites[j] - sites[i]).normalize();
        if has_noise {
            // Fast O(T) matching for unified shared-seam triangles; fall back to face_overlap only for unmatched leftovers.
            let mut left_map: BTreeMap<[[u64; 3]; 3], usize> = BTreeMap::new();
            let mut left_matched: BTreeMap<usize, Vec<bool>> = BTreeMap::new();
            for (&a, tris) in left {
                left_matched.insert(a, vec![false; tris.len()]);
                for t in tris {
                    left_map.insert(tri_canon_key(*t), a);
                }
            }
            let mut pair_accum: BTreeMap<(usize, usize), (f64, DVec3)> = BTreeMap::new();
            let mut unmatched_right: BTreeMap<usize, Vec<Triangle>> = BTreeMap::new();
            let mut matched_keys = BTreeSet::new();
            for (&b, opposite) in right {
                for &u in opposite {
                    let tk = tri_canon_key(u);
                    if let Some(&a) = left_map.get(&tk) {
                        matched_keys.insert(tk);
                        let w = (u[1] - u[0]).cross(u[2] - u[0]).dot(normal).abs() * 0.5;
                        let entry = pair_accum.entry((a, b)).or_insert((0.0, DVec3::ZERO));
                        entry.0 += w;
                        entry.1 += (u[0] + u[1] + u[2]) * (w / 3.0);
                    } else {
                        unmatched_right.entry(b).or_default().push(u);
                    }
                }
            }
            if !unmatched_right.is_empty() {
                for (&a, tris) in left {
                    for &t in tris {
                        if matched_keys.contains(&tri_canon_key(t)) {
                            continue;
                        }
                        for (&b, opposite) in &unmatched_right {
                            for &u in opposite {
                                let (w, m) = face_overlap(t, u, normal);
                                if w > 0.0 {
                                    let entry =
                                        pair_accum.entry((a, b)).or_insert((0.0, DVec3::ZERO));
                                    entry.0 += w;
                                    entry.1 += m;
                                }
                            }
                        }
                    }
                }
            }
            for ((a, b), (area, moment)) in pair_accum {
                if area > 0. {
                    let centroid = source_origin + moment / area;
                    adjacency.push(json!({"a":pieces[a]["name"],"b":pieces[b]["name"],"area":area,"centroid":centroid.to_array(),"normal":normal.to_array()}));
                }
            }
        } else {
            for (&a, tris) in left {
                for (&b, opposite) in right {
                    let mut area = 0.;
                    let mut moment = DVec3::ZERO;
                    for &t in tris {
                        for &u in opposite {
                            let (w, m) = face_overlap(t, u, normal);
                            area += w;
                            moment += m;
                        }
                    }
                    if area > 0. {
                        let centroid = source_origin + moment / area;
                        adjacency.push(json!({"a":pieces[a]["name"],"b":pieces[b]["name"],"area":area,"centroid":centroid.to_array(),"normal":normal.to_array()}));
                    }
                }
            }
        }
    }
    Ok(json!({"geometry":geometry,"nodes":nodes,"pieces":pieces,"adjacency":adjacency}))
}
