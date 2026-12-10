//! Conservative voxel cook of a closed indexed triangle boundary. All occupied
//! cells use the same lattice and the same six Freudenthal simplices, including
//! at a shared face. The original collision triangles keep their source IDs.
use anyhow::{Context, Result, ensure};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

#[path = "cook_grid.rs"]
mod cook_grid;

type Cell = [usize; 3];

pub struct Volume {
    pub particles: Vec<DVec3>,
    pub elements: Vec<[usize; 4]>,
    /// Source point order, element index and four shape-function weights.
    pub embedding: Vec<(usize, [f64; 4])>,
}

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

const SNAP_PADDING: f64 = 0.5 / GRID_SCALE;

fn intersects(v: [DVec3; 3], centre: DVec3, half_extent: DVec3) -> bool {
    let v = v.map(|p| p - centre);
    let edges = [v[1] - v[0], v[2] - v[1], v[0] - v[2]];
    let separates = |axis: DVec3| {
        let d = v.map(|p| axis.dot(p));
        let r = half_extent.dot(axis.abs());
        d.iter().all(|&x| x > r) || d.iter().all(|&x| x < -r)
    };
    // The caller already intersected the three axis-aligned intervals.
    !separates(edges[0].cross(edges[1]))
        && edges.iter().all(|&e| {
            [DVec3::X, DVec3::Y, DVec3::Z]
                .iter()
                .all(|&axis| !separates(e.cross(axis)))
        })
}

/// Rasterization snaps grid coordinates to 2^-20 of a cell. Rounding noise
/// from the body's world placement (about 1e-15 of a cell) then cannot move a
/// face that lies on a lattice plane off it, so occupancy and crossings are the
/// same wherever the body sits. At most 2^19 authored intervals and two
/// bisections per axis keep snapped edge functions within exact i128 range.
const GRID_SCALE: f64 = (1u64 << 20) as f64;
type RowPoint = [i64; 2];

fn snap(c: f64) -> f64 {
    (c * GRID_SCALE).round() / GRID_SCALE
}

fn to_grid(p: DVec3, lower: DVec3, width: f64) -> DVec3 {
    ((p - lower) / width).to_array().map(snap).into()
}

fn row_point(p: DVec3) -> RowPoint {
    [p.y, p.z].map(|c| (c * GRID_SCALE) as i64)
}

/// Twice the signed area of (a, b, p) in the (y, z) projection.
fn edge(a: RowPoint, b: RowPoint, p: RowPoint) -> i128 {
    let d = |i: usize, o: RowPoint| i128::from(o[i]) - i128::from(a[i]);
    d(0, b) * d(1, p) - d(1, b) * d(0, p)
}

/// Signed crossing of the +x row through `row` with one source triangle.
/// Edge tests are exact and antisymmetric, so the two faces sharing an edge
/// always agree. A row exactly on an edge or vertex is decided as if it were
/// displaced by (-e, -e^2) in (y, z): an edge (dy, dz) of a counter-clockwise
/// triangle includes it when dz > 0, or dz == 0 and dy < 0. That is one fixed
/// perturbation for every face, so a closed boundary balances on every row
/// and the result does not depend on where the body sits in the world.
fn crossing(v: [DVec3; 3], q: [RowPoint; 3], row: RowPoint) -> Option<(f64, i32)> {
    let area = edge(q[0], q[1], q[2]);
    if area == 0 {
        // No generic row meets a face seen edge-on.
        return None;
    }
    let sign: i128 = if area > 0 { 1 } else { -1 };
    let mut weights = [0.0; 3];
    for (i, (a, b)) in [(0, 1), (1, 2), (2, 0)].into_iter().enumerate() {
        let d = sign * edge(q[a], q[b], row);
        let dy = sign * (i128::from(q[b][0]) - i128::from(q[a][0]));
        let dz = sign * (i128::from(q[b][1]) - i128::from(q[a][1]));
        if d < 0 || (d == 0 && !(dz > 0 || (dz == 0 && dy < 0))) {
            return None;
        }
        // The edge opposite vertex (i + 2) % 3 weights that vertex.
        weights[(i + 2) % 3] = d as f64;
    }
    let total: f64 = weights.iter().sum();
    debug_assert!(total > 0.0);
    let x = weights.iter().zip(v).map(|(w, p)| w * p.x).sum::<f64>() / total;
    Some((x, sign as i32))
}

// Per closed boundary component, 2E = N F. Comparing its Euler
// characteristic also distinguishes a lost cavity from a disconnected lump.
fn components<T: Copy + Ord, const N: usize>(faces: impl IntoIterator<Item = [T; N]>) -> Vec<i128> {
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while i != parent[i] {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut ids = BTreeMap::new();
    let mut parent = Vec::new();
    let mut face_counts = Vec::new();
    for face in faces {
        let vertices = face.map(|v| {
            *ids.entry(v).or_insert_with(|| {
                let i = parent.len();
                parent.push(i);
                face_counts.push(0i128);
                i
            })
        });
        let first = root(&mut parent, vertices[0]);
        for &v in &vertices[1..] {
            let other = root(&mut parent, v);
            if other != first {
                parent[other] = first;
            }
        }
        face_counts[vertices[0]] += 1;
    }
    let mut twice_euler = BTreeMap::<usize, i128>::new();
    for (i, f) in face_counts.into_iter().enumerate() {
        *twice_euler.entry(root(&mut parent, i)).or_default() += 2 - (N as i128 - 2) * f;
    }
    let mut result: Vec<_> = twice_euler.into_values().map(|x| x / 2).collect();
    result.sort_unstable();
    result
}

/// Compare the cubical boundary before tetrahedralization. Splitting each quad
/// into two triangles adds one edge and one face, preserving Euler characteristic.
fn check_boundary(
    occupied: &BTreeSet<Cell>,
    source_topology: &[i128],
    resolution: usize,
) -> Result<()> {
    let mut vertices = BTreeSet::new();
    let mut edges = BTreeMap::<(Cell, Cell), usize>::new();
    let mut faces = Vec::new();
    for &cell in occupied {
        for axis in 0..3 {
            for high in [false, true] {
                let mut neighbor = cell;
                let coord = if high {
                    cell[axis].checked_add(1)
                } else {
                    cell[axis].checked_sub(1)
                };
                if let Some(coord) = coord {
                    neighbor[axis] = coord;
                    if occupied.contains(&neighbor) {
                        continue;
                    }
                }
                let mut corner = cell;
                corner[axis] += usize::from(high);
                let face = [0, 1, 3, 2].map(|bits| {
                    let mut v = corner;
                    v[(axis + 1) % 3] += bits & 1;
                    v[(axis + 2) % 3] += bits >> 1;
                    v
                });
                vertices.extend(face);
                for i in 0..4 {
                    let a = face[i];
                    let b = face[(i + 1) % 4];
                    *edges.entry((a.min(b), a.max(b))).or_default() += 1;
                }
                faces.push(face);
            }
        }
    }
    let euler = vertices.len() as i128 - edges.len() as i128 + faces.len() as i128;
    let source_euler: i128 = source_topology.iter().sum();
    let nonmanifold = edges.values().filter(|&&count| count != 2).count();
    ensure!(
        nonmanifold == 0 && euler == source_euler,
        "voxel resolution {resolution} changes the cooking boundary: source Euler characteristic {source_euler}, cooked {euler}, {nonmanifold} nonmanifold edges; refine the cooking grid to resolve narrow features"
    );
    ensure!(
        cook_grid::regular_links(occupied, &vertices),
        "voxel resolution {resolution} pinches the boundary at a lattice vertex; refine the cooking grid"
    );
    let cooked = components(faces);
    ensure!(
        cooked == source_topology,
        "voxel resolution {resolution} changes boundary components: expected {source_topology:?}, cooked {cooked:?}"
    );
    Ok(())
}

struct VoxelGrid {
    // Two bits per axis record the signs of incident triangle normals.
    surface: Vec<u8>,
    occupied: BTreeSet<Cell>,
    planes: [Vec<usize>; 3],
    width: f64,
    source_topology: Vec<i128>,
}

impl VoxelGrid {
    // Oppositely oriented sheets in the same vertex star can close a gap or
    // form a pinched contact. Bisect the incident intervals along the axes
    // where the sheets oppose. Extending these cuts through the lattice keeps
    // all tetrahedral interfaces conforming.
    fn refinement_planes(&self) -> Option<[Vec<usize>; 3]> {
        let dims: Cell = std::array::from_fn(|i| self.planes[i].len() - 1);
        let mut cuts = dims.map(|n| vec![false; n]);
        for z in 0..=dims[2] {
            for y in 0..=dims[1] {
                for x in 0..=dims[0] {
                    let vertex = [x, y, z];
                    let mut mask = 0;
                    for k in 0..8 {
                        let c: Cell = std::array::from_fn(|i| vertex[i].wrapping_sub((k >> i) & 1));
                        if (0..3).all(|i| c[i] < dims[i]) {
                            mask |= self.surface[(c[2] * dims[1] + c[1]) * dims[0] + c[0]];
                        }
                    }
                    for axis in 0..3 {
                        if (mask >> (2 * axis)) & 3 == 3 {
                            let v = vertex[axis];
                            cuts[axis][v.saturating_sub(1)..(v + 1).min(dims[axis])].fill(true);
                        }
                    }
                }
            }
        }
        if !cuts.iter().flatten().any(|&cut| cut) {
            return None;
        }
        let cells = (0..3).try_fold(1usize, |n, i| {
            n.checked_mul(dims[i] + cuts[i].iter().filter(|&&cut| cut).count())
        })?;
        if cells > HOST_COOK_BYTES / BYTES_PER_VOXEL {
            return None;
        }
        Some(std::array::from_fn(|i| {
            let mut planes = vec![0];
            for (k, w) in self.planes[i].windows(2).enumerate() {
                if cuts[i][k] {
                    planes.push(w[0] + w[1]);
                }
                planes.push(2 * w[1]);
            }
            planes
        }))
    }
}

// Allow for occupied-cell trees, lattice vertices, six tets per cell and
// their downstream gradients, compliances and colouring. Charge the full box
// because occupancy is unknown until after rasterization.
const HOST_COOK_BYTES: usize = 1 << 30;
const BYTES_PER_VOXEL: usize = 2048;

fn grid_shape(extent: DVec3, resolution: usize) -> Option<(f64, Cell)> {
    let width = extent.max_element() / resolution as f64;
    if !(width.is_finite() && width > 0.0) {
        return None;
    }
    // Each positive source extent intersects at least one cell, even if it
    // spans less than half a snap unit.
    let dims = (extent / width).to_array().map(|c| (snap(c).ceil() as usize).max(1));
    let cells = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    (cells <= HOST_COOK_BYTES / BYTES_PER_VOXEL).then_some((width, dims))
}

fn admitted_grid(extent: DVec3, resolution: usize) -> Result<(f64, Cell)> {
    if let Some(shape) = grid_shape(extent, resolution) {
        return Ok(shape);
    }
    ensure!(extent.is_finite(), "cooking bounds exceed finite coordinates");
    ensure!(
        extent.max_element() / resolution as f64 > 0.0,
        "cooking grid spacing is below coordinate precision; rescale the source mesh"
    );
    let mut low = 1;
    let mut high = resolution;
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if grid_shape(extent, mid).is_some() {
            low = mid;
        } else {
            high = mid;
        }
    }
    anyhow::bail!(
        "voxel resolution {resolution} exceeds the host cook budget of {} voxels ({} tetrahedra); maximum grid resolution {low}, use spacing at least {}",
        HOST_COOK_BYTES / BYTES_PER_VOXEL, 6 * (HOST_COOK_BYTES / BYTES_PER_VOXEL),
        extent.max_element() / low as f64
    )
}

fn voxelize(
    points: &[DVec3],
    faces: &[[usize; 3]],
    lower: DVec3,
    (width, dims): (f64, Cell),
    winding_budget: usize,
) -> Result<VoxelGrid> {
    let planes = dims.map(|n| (0..=n).collect());
    voxelize_planes(points, faces, lower, width, planes, winding_budget)
}

fn voxelize_planes(
    points: &[DVec3],
    faces: &[[usize; 3]],
    lower: DVec3,
    width: f64,
    planes: [Vec<usize>; 3],
    winding_budget: usize,
) -> Result<VoxelGrid> {
    let dims: Cell = std::array::from_fn(|i| planes[i].len() - 1);
    // The last entry balances hits beyond the final cell centre. Every face
    // contributes to fixed bins, including on the finer topology-repair grids.
    let stride = dims[0].checked_add(1).context("winding row overflow")?;
    let bins = stride.checked_mul(dims[1]).and_then(|n| n.checked_mul(dims[2]))
        .context("winding grid overflow")?;
    ensure!(bins <= winding_budget / size_of::<i64>(),
        "winding grid exceeds the cook allowance; reduce voxel resolution");
    for (f, ids) in faces.iter().enumerate() {
        ensure!(
            ids.iter().all(|&i| i < points.len()),
            "face {f} has an invalid cooking point"
        );
        let [a, b, c] = ids.map(|i| points[i]);
        ensure!(
            (b - a).cross(c - a) != DVec3::ZERO,
            "degenerate cooking face {f}"
        );
    }
    let mut deltas = vec![0i64; bins];
    let grid: Vec<_> = points.iter().map(|&p| to_grid(p, lower, width)).collect();
    let cell = |p: DVec3| {
        std::array::from_fn::<_, 3, _>(|i| {
            planes[i]
                .partition_point(|&v| v as f64 <= p[i])
                .saturating_sub(1)
                .min(dims[i] - 1)
        })
    };
    let centres: [Vec<f64>; 3] = std::array::from_fn(|i| {
        planes[i]
            .windows(2)
            .map(|w| (w[0] + w[1]) as f64 * 0.5)
            .collect()
    });
    let mut surface = vec![0u8; dims.iter().product()];
    let mut incidence = BTreeMap::<(usize, usize), (usize, i32)>::new();
    let mut occupied = BTreeSet::<Cell>::new();
    for ids in faces {
        let v = ids.map(|i| grid[i]);
        let q = v.map(row_point);
        for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            let entry = incidence.entry((a.min(b), a.max(b))).or_default();
            entry.0 += 1;
            entry.1 += if a < b { 1 } else { -1 };
        }
        // A source triangle and its snapped image differ by at most half a
        // snap unit per axis, including at interpolated contact samples.
        // Expand the cell boxes by that bound so coverage includes every
        // cell the exact embedding can select. Winding still uses snapped rows.
        let padding = DVec3::splat(SNAP_PADDING);
        let normal = (v[1] - v[0]).cross(v[2] - v[0]);
        let mut directions = 0;
        for axis in 0..3 {
            if normal[axis] != 0.0 {
                directions |= 1 << (2 * axis + usize::from(normal[axis] > 0.0));
            }
        }
        let lo = cell(v[0].min(v[1]).min(v[2]) - padding);
        let hi = cell(v[0].max(v[1]).max(v[2]) + padding);
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                let row = row_point(DVec3::new(0.0, centres[1][y], centres[2][z]));
                if let Some((hit, sign)) = crossing(v, q, row) {
                    let x = centres[0].partition_point(|&c| c < hit);
                    deltas[(z * dims[1] + y) * stride + x] += i64::from(sign);
                }
                for x in lo[0]..=hi[0] {
                    if intersects(
                        v,
                        DVec3::new(centres[0][x], centres[1][y], centres[2][z]),
                        DVec3::from_array(std::array::from_fn(|i| {
                            let k = [x, y, z][i];
                            (planes[i][k + 1] - planes[i][k]) as f64 * 0.5 + SNAP_PADDING
                        })),
                    ) {
                        surface[(z * dims[1] + y) * dims[0] + x] |= directions;
                        occupied.insert([x, y, z]);
                    }
                }
            }
        }
    }
    ensure!(
        incidence.values().all(|&v| v == (2, 0)),
        "orient the closed cooking boundary consistently; every indexed edge needs two opposing faces"
    );
    for (row, changes) in deltas.chunks_exact(stride).enumerate() {
        let y = row % dims[1];
        let z = row / dims[1];
        let mut winding = 0;
        for (x, delta) in changes[..dims[0]].iter().enumerate() {
            winding += delta;
            if winding != 0 {
                occupied.insert([x, y, z]);
            }
        }
        ensure!(
            winding + changes[dims[0]] == 0,
            "unbalanced crossings in cooking boundary at row ({y},{z})"
        );
    }
    Ok(VoxelGrid {
        occupied,
        planes,
        surface,
        width,
        source_topology: components(faces.iter().copied()),
    })
}

pub fn cook(points: &[DVec3], faces: &[[usize; 3]], resolution: usize) -> Result<Volume> {
    let plan = CookPlan::new(points, faces, resolution)?;
    plan.cook_samples(points, faces, points)
}

struct CookPlan {
    lower: DVec3,
    resolution: usize,
    shape: (f64, Cell),
}

pub(super) fn cook_contact(
    mut samples: Vec<DVec3>,
    faces: &[[usize; 3]],
    resolution: usize,
    spacing: f64,
) -> Result<(Volume, Vec<[usize; 3]>, super::super::VisualEdges)> {
    let source_count = samples.len();
    let plan = CookPlan::new(&samples, faces, resolution)?;
    let (sample_faces, edges) = super::sampling::refine(&mut samples, faces, spacing)?;
    let volume = plan.cook_samples(&samples[..source_count], faces, &samples)?;
    Ok((volume, sample_faces, edges))
}

impl CookPlan {
    fn new(points: &[DVec3], faces: &[[usize; 3]], resolution: usize) -> Result<Self> {
        ensure!(
            resolution > 0 && !faces.is_empty() && !points.is_empty(),
            "supply a closed cooking mesh and positive voxel resolution"
        );
        ensure!(
            points.iter().all(|p| p.is_finite()),
            "cooking source has non-finite points"
        );
        let lower = points.iter().copied().fold(DVec3::INFINITY, DVec3::min);
        let upper = points.iter().copied().fold(DVec3::NEG_INFINITY, DVec3::max);
        let extent = upper - lower;
        ensure!(extent.min_element() > 0.0, "cooking source has zero extent");
        let shape = admitted_grid(extent, resolution)?;
        Ok(Self {
            lower,
            resolution,
            shape,
        })
    }

    fn cook_samples(
        self,
        points: &[DVec3],
        faces: &[[usize; 3]],
        samples: &[DVec3],
    ) -> Result<Volume> {
        let Self {
            lower,
            resolution,
            shape,
        } = self;
        let mut grid = voxelize(points, faces, lower, shape, HOST_COOK_BYTES)?;
        if let Err(original) = check_boundary(&grid.occupied, &grid.source_topology, resolution) {
            let mut level = 0;
            while !cook_grid::repair(&mut grid)? {
                if level == 2 {
                    return Err(original);
                }
                let Some(planes) = grid.refinement_planes() else {
                    return Err(original);
                };
                let width = grid.width * 0.5;
                if width == 0.0 {
                    return Err(original);
                }
                drop(grid);
                grid = voxelize_planes(points, faces, lower, width, planes, HOST_COOK_BYTES)?;
                level += 1;
            }
        }
        let VoxelGrid {
            occupied,
            planes,
            width,
            ..
        } = grid;
        let mut particles = Vec::new();
        let mut elements = Vec::new();
        let mut lattice = BTreeMap::new();
        let mut first = BTreeMap::new();
        for c in occupied {
            let mut index = |corner: Cell| {
                *lattice.entry(corner).or_insert_with(|| {
                    particles.push(
                        lower
                            + width
                                * DVec3::from_array(std::array::from_fn(|i| {
                                    planes[i][corner[i]] as f64
                                })),
                    );
                    particles.len() - 1
                })
            };
            first.insert(c, elements.len());
            for (i, order) in ORDERS.iter().enumerate() {
                let mut corner = c;
                let mut tet = [index(c); 4];
                for (j, &axis) in order.iter().enumerate() {
                    corner[axis] += 1;
                    tet[j + 1] = index(corner);
                }
                if matches!(i, 1 | 2 | 5) {
                    tet.swap(1, 2);
                }
                elements.push(tet);
            }
        }
        let embedding = samples
            .iter()
            .map(|&p| {
                let p = (p - lower) / width;
                let c: Cell = std::array::from_fn(|i| {
                    planes[i]
                        .partition_point(|&v| v as f64 <= p[i])
                        .saturating_sub(1)
                        .min(planes[i].len() - 2)
                });
                let u: [f64; 3] = std::array::from_fn(|i| {
                    let lo = planes[i][c[i]];
                    ((p[i] - lo as f64) / (planes[i][c[i] + 1] - lo) as f64).clamp(0., 1.)
                });
                let mut order = [0, 1, 2];
                order.sort_by(|&a, &b| u[b].total_cmp(&u[a]));
                let i = ORDERS.iter().position(|&o| o == order).unwrap();
                let [a, b, d] = order;
                let mut weights = [1.0 - u[a], u[a] - u[b], u[b] - u[d], u[d]];
                if matches!(i, 1 | 2 | 5) {
                    weights.swap(1, 2);
                }
                Ok((
                    first
                        .get(&c)
                        .context("cooking boundary point lies outside occupied cells")?
                        + i,
                    weights,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Volume {
            particles,
            elements,
            embedding,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FACES: [[usize; 3]; 12] = [
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];
    fn cube(lo: f64, hi: f64) -> Vec<DVec3> {
        (0..8)
            .map(|bits| {
                DVec3::from_array([0, 1, 2].map(|i| if bits & (1 << i) != 0 { hi } else { lo }))
            })
            .collect()
    }
    /// Closed outward boundary of a set of unit cells, each face split into
    /// two triangles along alternating diagonals, scaled and translated.
    fn cells_mesh(cells: &[[i64; 3]], size: f64, offset: DVec3) -> (Vec<DVec3>, Vec<[usize; 3]>) {
        let set: BTreeSet<_> = cells.iter().copied().collect();
        let mut ids = BTreeMap::new();
        let mut points = Vec::new();
        let mut faces = Vec::new();
        for &cell in &set {
            for axis in 0..3 {
                for high in [false, true] {
                    let mut neighbour = cell;
                    neighbour[axis] += if high { 1 } else { -1 };
                    if set.contains(&neighbour) {
                        continue;
                    }
                    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                    let mut corner = cell;
                    corner[axis] += i64::from(high);
                    let quad = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(du, dv)| {
                        let mut c = corner;
                        c[u] += du;
                        c[v] += dv;
                        *ids.entry(c).or_insert_with(|| {
                            points.push(offset + size * DVec3::from_array(c.map(|x| x as f64)));
                            points.len() - 1
                        })
                    });
                    let [a, b, c, d] = quad;
                    let parity = (cell.iter().sum::<i64>() + axis as i64).rem_euclid(2) == 0;
                    let pair = if parity { [[a, b, c], [a, c, d]] } else { [[a, b, d], [b, c, d]] };
                    faces.extend(pair.map(|[x, y, z]| if high { [x, y, z] } else { [x, z, y] }));
                }
            }
        }
        (points, faces)
    }

    fn block(k: i64) -> Vec<[i64; 3]> {
        (0..k).flat_map(|x| (0..k).flat_map(move |y| (0..k).map(move |z| [x, y, z]))).collect()
    }

    /// b-softcloth soft-cube-cook: an axis-aligned cube was refused at most
    /// resolutions, and at some translations but not others, because rows
    /// through a face diagonal were decided inexactly by each triangle.
    #[test]
    fn axis_aligned_boundaries_cook_at_every_resolution_and_translation() -> Result<()> {
        let l_shape = vec![[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [0, 2, 0], [0, 0, 1], [1, 0, 1]];
        let shapes = [("cube", block(1), 0.2), ("block3", block(3), 0.2 / 3.0), ("block6", block(6), 0.2 / 6.0), ("L", l_shape, 0.07)];
        let offsets = [
            DVec3::new(0.0, 0.3, 0.0),
            DVec3::new(0.0, 0.75, 0.0),
            DVec3::new(0.0, 0.3123, 0.0),
            DVec3::new(0.05, 0.75, 0.0),
            DVec3::new(-2.718281828, 13.1, 0.1),
            DVec3::new(1000.25, -7.0, 3.3),
        ];
        for (name, cells, size) in &shapes {
            for resolution in [6, 8, 10, 12, 16, 24, 32] {
                let mut counts = BTreeSet::new();
                for &offset in &offsets {
                    let (points, faces) = cells_mesh(cells, *size, offset - 0.1);
                    let volume = cook(&points, &faces, resolution)
                        .with_context(|| format!("{name} at resolution {resolution}, offset {offset}"))?;
                    for &tet in &volume.elements {
                        let [a, b, c, d] = tet.map(|i| volume.particles[i]);
                        assert!((b - a).dot((c - a).cross(d - a)) > 0.0);
                    }
                    counts.insert((volume.particles.len(), volume.elements.len()));
                }
                assert_eq!(counts.len(), 1, "{name} at resolution {resolution} cooks differently by translation: {counts:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn rows_through_shared_vertices_and_diagonals_balance() {
        // Row centres sit on face diagonals, then on vertices and edges.
        for offset in [-0.5, 0.0] {
            let (points, faces) = cells_mesh(&block(4), 1.0, DVec3::splat(offset));
            let grid = voxelize(&points, &faces, DVec3::splat(-0.5), (1.0, [5; 3]), HOST_COOK_BYTES).unwrap();
            assert!(grid.occupied.len() >= 64, "offset {offset}: {}", grid.occupied.len());
        }
    }

    #[test]
    fn exact_samples_stay_embedded_on_both_sides_of_a_snap_plane() -> Result<()> {
        for axis in [0, 1] {
            for offset in [-0.25 / GRID_SCALE, 0.25 / GRID_SCALE] {
                let mut points = cube(0.0, 2.0);
                points.extend(cube(0.0, 2.0).into_iter().map(|mut p| {
                    p[axis] = if p[axis] == 0.0 { 5.0 + offset } else { 8.0 };
                    p
                }));
                let mut faces = FACES.to_vec();
                faces.extend(FACES.map(|face| face.map(|i| i + 8)));
                let mut samples = points.clone();
                samples.extend(faces.iter().map(|face| {
                    let [a, b, c] = face.map(|i| points[i]);
                    (a + b + c) / 3.0
                }));
                let volume = CookPlan::new(&points, &faces, 8)?
                    .cook_samples(&points, &faces, &samples)?;
                for (point, (element, weights)) in samples.into_iter().zip(volume.embedding) {
                    let restored: DVec3 = volume.elements[element].into_iter().zip(weights)
                        .map(|(i, w)| volume.particles[i] * w).sum();
                    assert!(restored.distance(point) < 1e-12, "{point} restored as {restored}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn source_faces_can_be_smaller_than_a_snap_unit() -> Result<()> {
        for endpoint in [1, 2] {
            let mut points = cube(0.0, 1.0);
            points.push(points[endpoint] * (0.25 / GRID_SCALE / 8.0));
            let mut faces = Vec::new();
            for face in FACES {
                if face.contains(&0) && face.contains(&endpoint) {
                    let i = (0..3).find(|&i| {
                        let [a, b] = [face[i], face[(i + 1) % 3]];
                        a.min(b) == 0 && a.max(b) == endpoint
                    }).unwrap();
                    let [a, b, c] = [face[i], face[(i + 1) % 3], face[(i + 2) % 3]];
                    faces.extend([[a, 8, c], [8, b, c]]);
                } else {
                    faces.push(face);
                }
            }
            cook(&points, &faces, 8)?;
            points[8] = points[0];
            let error = cook(&points, &faces, 8).err().expect("zero-area source face cooked");
            assert!(error.to_string().contains("degenerate cooking face"));
        }
        let thin = cube(0.0, 1.0).into_iter()
            .map(|p| DVec3::new(p.x, p.y, p.z * (0.25 / GRID_SCALE / 8.0)))
            .collect::<Vec<_>>();
        cook(&thin, &FACES, 8)?;
        Ok(())
    }

    #[test]
    fn layered_slab_winding_is_bounded_by_grid() {
        let mut points = Vec::new();
        let mut faces = Vec::new();
        for layer in 0..64 {
            let offset = points.len();
            faces.extend(FACES.map(|face| face.map(|i| offset + i)));
            points.extend(cube(0.0, 1.0).into_iter().map(|mut p| {
                p.x = (2.0 * layer as f64 + p.x) / 128.0;
                p
            }));
        }
        let shape = (0.25, [4; 3]);
        let bytes = 5 * 4 * 4 * size_of::<i64>();
        let (result, peak) = crate::test_heap::peak(|| {
            voxelize(&points, &faces, DVec3::ZERO, shape, bytes - 1)
        });
        assert!(result.err().unwrap().to_string().contains("winding grid"));
        assert!(peak < bytes as u64, "refusal allocated {peak} bytes");
        let grid = voxelize(&points, &faces, DVec3::ZERO, shape, bytes).unwrap();
        assert_eq!(grid.occupied.len(), 64);
    }

    #[test]
    fn excessive_contact_grid_refuses_before_surface_refinement() {
        let points = cube(0.0, 1.0);
        let (result, peak) = crate::test_heap::peak(|| cook_contact(points, &FACES, 1024, 0.02));
        let error = result.err().expect("oversized grid admitted").to_string();
        assert!(error.contains("maximum grid resolution 80"), "{error}");
        assert!(peak < 4096, "contact cook refusal allocated {peak} bytes");
        eprintln!("contact cook refusal peak {peak} bytes");
    }
    #[test]
    fn excessive_cube_resolution_refuses_before_rasterization() {
        let points = cube(0.0, 1.0);
        let (result, peak) = crate::test_heap::peak(|| cook(&points, &FACES, 1024));
        let error = result.err().expect("billion-cell cube admitted").to_string();
        assert!(error.contains("maximum grid resolution 80"), "{error}");
        assert!(error.contains("spacing at least 0.0125"), "{error}");
        assert!(peak < 4096, "refusal allocated {peak} bytes");
        eprintln!("cube refusal peak {peak} bytes");
        assert!(grid_shape(DVec3::ONE, 80).is_some());
        assert!(grid_shape(DVec3::ONE, 81).is_none());
        assert!(grid_shape(DVec3::new(1.0, 0.001, 0.001), 1024).is_some());
    }

    #[test]
    fn cells_touching_along_only_an_edge_are_diagnosed() {
        let cells = BTreeSet::from([[0, 0, 0], [1, 1, 0]]);
        let error = check_boundary(&cells, &[2], 4).unwrap_err();
        assert!(error.to_string().contains("1 nonmanifold edges"));
    }

    #[test]
    fn corner_contact_fails_even_if_the_total_euler_agrees() {
        let cells = BTreeSet::from([[0, 0, 0], [1, 1, 1]]);
        assert!(
            check_boundary(&cells, &[3], 4)
                .unwrap_err()
                .to_string()
                .contains("pinches")
        );
    }

    #[test]
    fn narrow_tunnel_cooks_without_a_uniform_fine_grid() -> Result<()> {
        let ring: Vec<_> = block(3).into_iter().filter(|c| c[..2] != [1, 1]).collect();
        let (mut points, faces) = cells_mesh(&ring, 1.0, DVec3::ZERO);
        for p in &mut points {
            for axis in 0..2 {
                p[axis] = [0.0, 0.482, 0.518, 1.0][p[axis] as usize];
            }
            p.z /= 3.0;
        }
        let volume = cook(&points, &faces, 48)?;
        for tet in &volume.elements {
            let corners = tet.map(|i| volume.particles[i]);
            // The central 1% square stays empty along the entire tunnel.
            assert!((0..2).any(|axis| corners.iter().all(|p| p[axis] >= 0.505)
                || corners.iter().all(|p| p[axis] <= 0.495)));
        }
        for (p, (element, weights)) in points.iter().zip(volume.embedding) {
            let restored: DVec3 = volume.elements[element]
                .into_iter()
                .zip(weights)
                .map(|(i, w)| volume.particles[i] * w)
                .sum();
            assert!(p.distance(restored) < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn unresolved_cavity_reports_authored_topology() {
        let mut points = cube(0.0, 1.0);
        points.extend(cube(0.4999, 0.5001));
        let mut faces = FACES.to_vec();
        faces.extend(FACES.map(|[a, b, c]| [8 + a, 8 + c, 8 + b]));
        let error = cook(&points, &faces, 48).err().unwrap().to_string();
        assert!(
            error.contains("voxel resolution 48 changes the cooking boundary"),
            "{error}"
        );
    }

    #[test]
    fn hollow_shell_has_positive_elements_and_preserves_its_cavity() -> Result<()> {
        let mut points = cube(0.0, 1.0);
        points.extend(cube(0.25, 0.75));
        let mut faces = FACES.to_vec();
        faces.extend(FACES.map(|[a, b, c]| [8 + a, 8 + c, 8 + b]));
        let volume = cook(&points, &faces, 16)?;
        for &tet in &volume.elements {
            let [a, b, c, d] = tet.map(|i| volume.particles[i]);
            assert!((b - a).dot((c - a).cross(d - a)) > 0.0);
            assert!(
                ((a + b + c + d) * 0.25 - DVec3::splat(0.5))
                    .abs()
                    .max_element()
                    > 0.1
            );
        }
        for (&point, (k, weights)) in points.iter().zip(volume.embedding) {
            let restored = volume.elements[k]
                .into_iter()
                .zip(weights)
                .map(|(i, w)| volume.particles[i] * w)
                .sum::<DVec3>();
            assert!(point.distance(restored) < 1e-12);
        }
        let error = cook(&points, &faces[1..], 16)
            .err()
            .expect("open boundary cooked");
        assert!(error.to_string().contains("closed cooking boundary"));
        Ok(())
    }
}
