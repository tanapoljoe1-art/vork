//! HeightField terrain, with episodic stream incision and conservative loose-soil transport.
mod host;
mod cliffs;
use anyhow::{Result, ensure};
use glam::DVec3;
use serde_json::json;
use std::{cmp::Reverse, collections::BinaryHeap};
use vork_scene::{libraries::terrain::{Erode, Noise, Strata, TerrainOptions}, v2::BufferType};

const MAX_EROSION_STEPS: usize = 4096;

fn noise(x: f64, z: f64, n: &Noise) -> f64 {
    // Skew into a triangular lattice, then sum radially faded gradients
    // in world axes. There is no axis-aligned interpolation or flat cell rim.
    const SKEW: f64 = 0.36602540378443865; // (sqrt(3) - 1) / 2
    const UNSKEW: f64 = 0.21132486540518713; // (3 - sqrt(3)) / 6
    const D: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const GRADIENTS: [(f64, f64); 8] = [
        (1., 0.),
        (D, D),
        (0., 1.),
        (-D, D),
        (-1., 0.),
        (-D, -D),
        (0., -1.),
        (D, -D),
    ];
    let (x, z) = (x / n.wavelength, z / n.wavelength);
    let skew = (x + z) * SKEW;
    let (i, j) = ((x + skew).floor(), (z + skew).floor());
    let unskew = (i + j) * UNSKEW;
    let (u, v) = (x - i + unskew, z - j + unskew);
    let (di, dj) = if u > v { (1, 0) } else { (0, 1) };
    let corner = |di: u64, dj: u64, shift: f64| {
        let du = u - di as f64 + shift;
        let dv = v - dj as f64 + shift;
        let falloff = (0.5 - du * du - dv * dv).max(0.);
        let mut h = (i as i64 as u64)
            .wrapping_add(di)
            .wrapping_mul(0x9e3779b185ebca87)
            ^ (j as i64 as u64)
                .wrapping_add(dj)
                .wrapping_mul(0xc2b2ae3d27d4eb4f)
            ^ n.seed;
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d049bb133111eb);
        let (gx, gz) = GRADIENTS[((h ^ (h >> 31)) & 7) as usize];
        falloff.powi(4) * (du * gx + dv * gz)
    };
    90. * n.amplitude * (corner(0, 0, 0.) + corner(di, dj, UNSKEW) + corner(1, 1, 2. * UNSKEW))
}
#[doc(hidden)]
pub struct Bedding {
    pub origin: Vec<f64>,
    pub height: Vec<f64>,
    pub work: Vec<f64>,
    pub hard: Vec<f64>,
}
impl Bedding {
    pub fn phase(&self, i: usize, rock: f64) -> f64 {
        (rock - self.origin[i]).rem_euclid(*self.height.last().unwrap())
    }

    fn integral(value: f64, source: &[f64], target: &[f64]) -> f64 {
        let end = source.len() - 1;
        let cycle = (value / source[end]).floor();
        let phase = value - cycle * source[end];
        let i = source
            .partition_point(|&e| e <= phase)
            .saturating_sub(1)
            .min(end - 1);
        cycle * target[end]
            + target[i]
            + (phase - source[i]) / (source[i + 1] - source[i]) * (target[i + 1] - target[i])
    }
    fn lower(&self, i: usize, y: f64, work: f64) -> f64 {
        if work <= 0. {
            return y;
        }
        let w = Self::integral(y - self.origin[i], &self.height, &self.work);
        y.min(self.origin[i] + Self::integral(w - work, &self.work, &self.height))
    }
}
#[doc(hidden)]
pub struct Grid {
    pub rows: usize,
    pub cols: usize,
    pub spacing: f64,
}
const DIR: [(isize, isize); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
];
impl Grid {
    fn links(&self, i: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (r, c) = (i / self.cols, i % self.cols);
        DIR.into_iter()
            .enumerate()
            .filter_map(move |(d, (dr, dc))| {
                let (rr, cc) = (r.checked_add_signed(dr)?, c.checked_add_signed(dc)?);
                (rr < self.rows && cc < self.cols).then_some((d, rr * self.cols + cc))
            })
    }
    fn edge(&self, i: usize) -> bool {
        i < self.cols
            || i >= self.cols * (self.rows - 1)
            || i % self.cols == 0
            || i % self.cols + 1 == self.cols
    }
    fn spill(&self, h: &[f64], metric: &CoarseMetric) -> Vec<f64> {
        // Sort IEEE doubles as unsigned keys so the smallest outlet floods first.
        let key = |v: f64| {
            let b = v.to_bits();
            if b >> 63 == 0 { b ^ (1 << 63) } else { !b }
        };
        // Fast march the spill surface. In a depression, a tiny downhill
        // gradient orders the water toward the outlet. Interpolate arrival
        // across triangular faces so an expanding front rounds a spill point.
        const RISE: f64 = 1e-5;
        const CORNERS: [(usize, usize); 8] = [
            (0, 4),
            (0, 5),
            (1, 6),
            (1, 7),
            (2, 4),
            (2, 6),
            (3, 5),
            (3, 7),
        ];
        let mut level = vec![f64::INFINITY; h.len()];
        let mut accepted = vec![false; h.len()];
        let mut heap = BinaryHeap::new();
        for i in 0..h.len() {
            if self.edge(i) {
                level[i] = h[i];
                heap.push(Reverse((key(h[i]), i)));
            }
        }
        while let Some(Reverse((_, i))) = heap.pop() {
            if accepted[i] {
                continue;
            }
            accepted[i] = true;
            for (_, j) in self.links(i) {
                if accepted[j] || level[j] == h[j] {
                    continue;
                }
                let mut next = h[j];
                if next < level[i] + std::f64::consts::SQRT_2 * RISE {
                    let mut upwind = [(f64::INFINITY, 0); 8];
                    let mut arrival = f64::INFINITY;
                    for (dir, k) in self.links(j) {
                        if accepted[k] {
                            upwind[dir] = (level[k], k);
                            let length = metric.offset(j, k).length() / self.spacing;
                            arrival = arrival.min(level[k] + RISE * length);
                        }
                    }
                    for (cardinal, diagonal) in CORNERS {
                        // Tangential drop along the opposite edge is known.
                        // A unit-gradient characteristic intersects that edge
                        // when its angle lies between zero and 45 degrees.
                        let (a, ai) = upwind[cardinal];
                        let (b, bi) = upwind[diagonal];
                        if a.is_finite() && b.is_finite() {
                            let along = metric.offset(ai, bi).length() / self.spacing;
                            let across = metric.offset(j, ai).length() / self.spacing;
                            let tangent = (a - b) / along;
                            if (0. ..=RISE * along / along.hypot(across)).contains(&tangent) {
                                arrival = arrival
                                    .min(a + across * (RISE * RISE - tangent * tangent).sqrt());
                            }
                        }
                    }
                    next = next.max(arrival);
                }
                if next < level[j] {
                    level[j] = next;
                    heap.push(Reverse((key(next), j)));
                }
            }
        }
        level
    }
}
/// Sample coordinates of the area averages, including a short final block.
struct CoarseMetric {
    x: Vec<f64>,
    z: Vec<f64>,
}
impl CoarseMetric {
    fn new(fine: &Grid, stride: usize) -> Self {
        let centers = |size: usize| {
            (0..size)
                .step_by(stride)
                .map(|start| {
                    (start as f64 + (stride.min(size - start) - 1) as f64 * 0.5) * fine.spacing
                })
                .collect()
        };
        Self {
            x: centers(fine.cols),
            z: centers(fine.rows),
        }
    }

    fn offset(&self, i: usize, j: usize) -> glam::DVec2 {
        let cols = self.x.len();
        glam::DVec2::new(
            self.x[j % cols] - self.x[i % cols],
            self.z[j / cols] - self.z[i / cols],
        )
    }
}

fn bracket(axis: &[f64], p: f64) -> (usize, usize, f64) {
    let p = p.clamp(axis[0], axis[axis.len() - 1]);
    let low = axis.partition_point(|&x| x < p).saturating_sub(1);
    let high = (low + 1).min(axis.len() - 1);
    let weight = if low == high {
        0.
    } else {
        (p - axis[low]) / (axis[high] - axis[low])
    };
    (low, high, weight)
}

// Express the facet gradient as a sum of the two actual displacement vectors.
// Inside the facet their coefficients give flux weights directly. Outside it,
// the maximum projected grade is along one of its edges.
fn facet(a: glam::DVec2, b: glam::DVec2, da: f64, db: f64) -> (f64, f64) {
    let aa = a.length_squared();
    let bb = b.length_squared();
    let ab = a.dot(b);
    let wa = da * bb - db * ab;
    let wb = db * aa - da * ab;
    if wa > 0. && wb > 0. {
        let gradient = (wa * a + wb * b) / a.perp_dot(b).powi(2);
        (gradient.length(), wb / (wa + wb))
    } else {
        let ga = da / aa.sqrt();
        let gb = db / bb.sqrt();
        if ga >= gb { (ga, 0.) } else { (gb, 1.) }
    }
}

fn fraction(part: f64, total: f64) -> f64 {
    if total > 0. {
        (part / total).clamp(0., 1.)
    } else {
        0.
    }
}
#[doc(hidden)]
pub struct Bake {
    pub rock: Vec<f64>,
    pub soil: Vec<f64>,
    pub talus: Vec<f64>,
    pub exported: f64,
    pub flow: Vec<f64>,
    pub wear: Vec<f64>,
    pub deposit: Vec<f64>,
}
impl Bake {
    #[doc(hidden)]
    pub fn fine_ground(&self) -> Vec<[f32; 4]> {
        self.soil
            .iter()
            .zip(&self.talus)
            .zip(&self.deposit)
            .map(|((&soil, &talus), &deposit)| [0., soil as f32, talus as f32, deposit as f32])
            .collect()
    }

    #[doc(hidden)]
    pub fn fine_reference<'a>(
        &'a self,
        beds: Option<&'a Bedding>,
    ) -> impl Iterator<Item = [f64; 2]> + 'a {
        self.rock.iter().enumerate().map(move |(i, &rock)| {
            [
                rock - self.rock[0],
                beds.map_or(0., |beds| beds.phase(i, rock)),
            ]
        })
    }

    #[doc(hidden)]
    pub fn finish_ground(&mut self, i: usize, ground: [f32; 4]) {
        self.wear[i] -= ground[0] as f64;
        self.rock[i] += ground[0] as f64;
        self.soil[i] = ground[1] as f64;
        self.talus[i] = ground[2] as f64;
        self.deposit[i] = ground[3] as f64;
    }

    #[doc(hidden)]
    pub fn finish_fluid(&mut self, i: usize, fluid: [f32; 4]) {
        self.soil[i] += fluid[1] as f64;
        self.deposit[i] += fluid[1] as f64;
        // Roundoff in conservative transfers can leave slightly negative soil.
        self.soil[i] = self.soil[i].max(0.);
        self.talus[i] = (self.talus[i] + fluid[2] as f64).clamp(0., self.soil[i]);
        self.flow[i] += fluid[3] as f64;
    }

    fn surface(&self) -> Vec<f64> {
        self.rock
            .iter()
            .zip(&self.soil)
            .map(|(r, s)| r + s)
            .collect()
    }
    fn incise(&mut self, fine: &Grid, storm: f64, beds: Option<&Bedding>) {
        // Restrict surface heights by area. Partial blocks at the open edge
        // carry their actual area through accumulation and sediment routing.
        let stride = 4.min((fine.rows.min(fine.cols) / 4).max(1));
        let grid = Grid {
            rows: fine.rows.div_ceil(stride),
            cols: fine.cols.div_ceil(stride),
            spacing: fine.spacing * stride as f64,
        };
        let block = |i: usize| (i / fine.cols / stride) * grid.cols + i % fine.cols / stride;
        let metric = CoarseMetric::new(fine, stride);
        let n = grid.rows * grid.cols;
        let mut height = vec![0.; n];
        let mut samples = vec![0.; n];
        for i in 0..self.rock.len() {
            let j = block(i);
            height[j] += self.rock[i] + self.soil[i];
            samples[j] += 1.;
        }
        for (h, count) in height.iter_mut().zip(&samples) {
            *h /= count;
        }
        let level = grid.spill(&height, &metric);
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| level[b].total_cmp(&level[a]).then(b.cmp(&a)));
        let mut area: Vec<_> = samples.iter().map(|s| s * fine.spacing.powi(2)).collect();
        let mut receivers = vec![[(0usize, 0.); 2]; n];
        let mut grade = vec![0.; n];
        let mut drop = vec![0.; n];
        // Fit the gradient on each triangular facet. Clip an out-of-facet
        // aspect to its steepest edge, then choose the steepest valid facet.
        const RING: [usize; 8] = [1, 7, 3, 5, 0, 4, 2, 6];
        for &i in &order {
            if grid.edge(i) {
                continue;
            }
            let mut links = [0; 8];
            for (d, j) in grid.links(i) {
                links[d] = j;
            }
            let mut best = 0.;
            for k in 0..8 {
                let a = RING[k];
                let b = RING[(k + 1) % 8];
                let j = links[a];
                let l = links[b];
                let a = metric.offset(i, j);
                let b = metric.offset(i, l);
                let (strength, t) = facet(a, b, level[i] - level[j], level[i] - level[l]);
                if strength > best {
                    best = strength;
                    receivers[i] = [(j, 1. - t), (l, t)];
                    drop[i] =
                        ((1. - t) * (height[i] - height[j]) + t * (height[i] - height[l])).max(0.);
                    grade[i] = strength;
                }
            }
            for (j, w) in receivers[i] {
                area[j] += w * area[i];
            }
        }
        // Solve incision from the outlet back toward the divide using the
        // already lowered downstream surface. A storm on a large catchment
        // can cut through a reach while its headwaters barely move.
        let mut work = vec![0.; n];
        for &i in order.iter().rev() {
            if drop[i] <= 0. || grade[i] <= 0. {
                continue;
            }
            let downstream_cut: f64 = receivers[i].iter().map(|&(j, w)| w * work[j]).sum();
            let reach = drop[i] / grade[i];
            // The cell drains a strip of width cell_area / reach. Normalize
            // discharge to the cardinal strip width before applying stream power.
            let channel_area = area[i] * reach / grid.spacing;
            let response = 0.35 * storm * channel_area.sqrt() / reach;
            work[i] = ((drop[i] + downstream_cut) * response / (1. + response)).min(14. * storm);
        }
        let mut load = vec![0.; n];
        let mut debris = vec![0.; n];
        // Bilinear incision demand avoids block edges. Debit the actual fine
        // beds, so mixed strata never inherit an averaged bed resistance.
        let brackets = |axis: &[f64], size| {
            (0..size)
                .map(|p| bracket(axis, p as f64 * fine.spacing))
                .collect::<Vec<_>>()
        };
        let x_brackets = brackets(&metric.x, fine.cols);
        let z_brackets = brackets(&metric.z, fine.rows);
        let footprint = |i: usize| {
            let (x, xx, tx) = x_brackets[i % fine.cols];
            let (z, zz, tz) = z_brackets[i / fine.cols];
            [
                (z * grid.cols + x, (1. - tz) * (1. - tx)),
                (z * grid.cols + xx, (1. - tz) * tx),
                (zz * grid.cols + x, tz * (1. - tx)),
                (zz * grid.cols + xx, tz * tx),
            ]
        };
        let mut support = vec![0.; n];
        for i in 0..self.rock.len() {
            let mut demand = 0.;
            for (j, w) in footprint(i) {
                support[j] += w;
                demand += w * work[j];
            }
            let loose = demand.min(self.soil[i]);
            let coarse = loose * fraction(self.talus[i], self.soil[i]);
            let top = self.rock[i];
            let lower = beds.map_or(top - (demand - loose), |b| b.lower(i, top, demand - loose));
            self.rock[i] = lower;
            self.soil[i] -= loose;
            self.talus[i] -= coarse;
            self.wear[i] += top - lower;
            load[block(i)] += loose + (top - lower);
            debris[block(i)] += coarse;
        }
        let mut settling = vec![(0., 0.); n];
        let mut incoming_power = vec![0_f64; n];
        for i in order {
            if grid.edge(i) {
                self.exported += load[i];
                continue;
            }
            // A reach deposits the fraction of its load that loses transport
            // capacity as the channel widens or flattens. Material just cut
            // from an accelerating reach should travel through that reach.
            let power = area[i] * grade[i];
            let lost = if incoming_power[i] > power {
                1. - power / incoming_power[i]
            } else {
                0.
            };
            // Settling is limited by accommodation below the spill surface
            // and by the local depth of the passing storm. Excess load
            // crosses a low-gradient reach instead of creating a new dam
            // much taller than the terrain in a single coarse sweep.
            let accommodation = (level[i] - height[i]).max(0.) + storm.min(0.12 * grid.spacing);
            let retained = (load[i] * lost).min(accommodation * samples[i]);
            let coarse = retained * fraction(debris[i], load[i]);
            settling[i] = (retained / support[i], coarse / support[i]);
            for (j, w) in receivers[i] {
                incoming_power[j] += w * power;
                load[j] += w * (load[i] - retained);
                debris[j] += w * (debris[i] - coarse);
            }
        }
        // Convert each coarse cell's outgoing storm volume to equivalent
        // water depth over its fine footprint, including open-edge runoff.
        let runoff: Vec<_> = area
            .iter()
            .zip(&support)
            .map(|(a, s)| storm * a / (s * fine.spacing.powi(2)))
            .collect();
        for i in 0..self.rock.len() {
            let (mut sediment, mut coarse) = (0., 0.);
            for (j, w) in footprint(i) {
                sediment += w * settling[j].0;
                coarse += w * settling[j].1;
                self.flow[i] += w * runoff[j];
            }
            self.soil[i] += sediment;
            self.deposit[i] += sediment;
            self.talus[i] += coarse;
        }
    }
    /// One whole erosion: river incision epochs when it rains, then `fine`,
    /// the fine-grid solve. It reads only the starting grids, the storm and
    /// the bed table, so a cache wraps all of it, never the fine part alone.
    pub fn erode(
        &mut self,
        g: &Grid,
        o: &Erode,
        beds: Option<&Bedding>,
        fine: impl FnOnce(&mut Bake, &Grid, &Erode, Option<&Bedding>) -> Result<()>,
    ) -> Result<()> {
        if o.steps == 0 {
            return Ok(());
        }
        if o.rain > 0. {
            // Recompute divides and receivers as the incised surface changes.
            let epochs = o.steps.div_ceil(16);
            let budget = 0.25 * o.steps as f64 * o.rain / epochs as f64;
            for _ in 0..epochs {
                #[cfg(any(test, feature = "test-support"))]
                INCISIONS.with(|count| count.set(count.get() + 1));
                self.incise(g, budget, beds);
            }
        }
        fine(self, g, o, beds)
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// River incision epochs this thread ran.
    #[doc(hidden)]
    pub static INCISIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[doc(hidden)]
pub fn erode_on_cpu(
    bake: &mut Bake,
    grid: &Grid,
    storm: &Erode,
    beds: Option<&Bedding>,
) -> Result<()> {
    bake.erode(grid, storm, beds, host::run)
}

pub fn evaluate(argument: &str) -> Result<String> {
    Terrain::parse(argument)?.bake(erode_on_cpu)
}

/// Validated arguments and the bed table needed to choose an erosion executor
/// before evaluating expensive terrain inputs or consulting the expansion cache.
#[doc(hidden)]
pub struct Terrain {
    options: TerrainOptions,
    pub grid: Grid,
    pub bedding: Option<Bedding>,
}

impl Terrain {
    pub fn parse(argument: &str) -> Result<Self> {
        Self::new(serde_json::from_str(argument)?)
    }

    pub fn new(options: TerrainOptions) -> Result<Self> {
        ensure!(
            !options.name.trim().is_empty() && !options.name.contains(['.', '/']),
            "supply a name without . or /"
        );
        let rows = options.height.len();
        let cols = options.height.first().map_or(0, Vec::len);
        ensure!(
            rows >= 2
                && cols >= 2
                && options.height.iter().all(|row| row.len() == cols)
                && options.spacing > 0.,
            "height requires a rectangular grid of at least 2 by 2 and positive spacing"
        );
        for noise in options
            .noise
            .iter()
            .chain(options.strata.iter().flat_map(|s| s.warp.iter()))
        {
            ensure!(noise.wavelength > 0., "noise wavelength must be positive");
        }
        if let Some(storm) = &options.erode {
            ensure!(
                storm.steps <= MAX_EROSION_STEPS,
                "erode.steps must be at most {MAX_EROSION_STEPS}"
            );
            ensure!(
                storm.rain >= 0. && storm.repose > 0. && storm.repose < std::f64::consts::FRAC_PI_2,
                "use nonnegative rain and repose in (0, pi/2)"
            );
        }
        for [low, high] in [options.height_mask, options.slope_mask].into_iter().flatten() {
            ensure!(low != high, "mask endpoints must differ");
        }
        if let Some(angles) = options.slope_mask {
            ensure!(
                angles.iter().all(|v| (0. ..=std::f64::consts::FRAC_PI_2).contains(v)),
                "slope_mask angles must lie in [0, pi/2]"
            );
        }
        cliffs::validate(options.cliffs.as_ref())?;
        let grid = Grid {
            rows,
            cols,
            spacing: options.spacing,
        };
        let bedding = options
            .strata
            .as_ref()
            .map(|strata| {
                ensure!(!strata.beds.is_empty(), "strata needs at least one bed");
                let mut beds = Bedding {
                    origin: Vec::new(),
                    height: vec![0.],
                    work: vec![0.],
                    hard: vec![0.],
                };
                for layer in &strata.beds {
                    ensure!(
                        layer.thickness > 0. && layer.erodibility > 0.,
                        "bed thickness and erodibility must be positive"
                    );
                    let height = beds.height.last().unwrap() + layer.thickness;
                    let work = beds.work.last().unwrap() + layer.thickness / layer.erodibility;
                    ensure!(
                        height.is_finite()
                            && height > *beds.height.last().unwrap()
                            && work.is_finite()
                            && work > *beds.work.last().unwrap(),
                        "bed thickness and erosion work must produce distinct finite boundaries"
                    );
                    beds.height.push(height);
                    beds.work.push(work);
                    beds.hard.push(
                        beds.hard.last().unwrap()
                            + if layer.erodibility < 1. {
                                layer.thickness
                            } else {
                                0.
                            },
                    );
                }
                Ok(beds)
            })
            .transpose()?;
        Ok(Self {
            options,
            grid,
            bedding,
        })
    }

    pub fn storm(&self) -> Option<&Erode> {
        self.options.erode.as_ref()
    }

    /// Build the mesh; `erosion` runs the whole erosion (`Bake::erode`).
    pub fn bake(
        self,
        erosion: impl FnOnce(&mut Bake, &Grid, &Erode, Option<&Bedding>) -> Result<()>,
    ) -> Result<String> {
        let name = format!("{}_mesh", self.options.name);
        let mut mesh = MeshWriter::new(&name);
        if cliffs::enabled(self.options.cliffs.as_ref()) {
            for (name, kind, words) in packed(self, erosion)?.columns {
                match kind {
                    BufferType::F32 => mesh.column(name, words.into_iter().map(f32::from_bits))?,
                    BufferType::Vec3 => mesh.column(name, words.chunks_exact(3)
                        .map(|v| [v[0], v[1], v[2]].map(f32::from_bits)))?,
                    BufferType::U32 => mesh.column(name, words.into_iter().map(|i| i as usize))?,
                    _ => unreachable!(),
                }
            }
        } else {
            let ground = build_grid(self, &mut mesh, erosion)?;
            ground.publish_grid(&mut mesh)?;
        }
        mesh.finish()
    }
}

pub(crate) struct PackedMesh {
    index_count: usize,
    pub(crate) columns: Vec<(&'static str, BufferType, Vec<u32>)>,
}

pub(crate) fn packed(
    mut terrain: Terrain,
    erosion: impl FnOnce(&mut Bake, &Grid, &Erode, Option<&Bedding>) -> Result<()>,
) -> Result<PackedMesh> {
    let index_count = (terrain.grid.rows - 1) * (terrain.grid.cols - 1) * 6;
    let mut mesh = PackedMesh {
        columns: Vec::new(),
        index_count,
    };
    let settings = cliffs::settings(terrain.options.cliffs.take());
    let ground = build_grid(terrain, &mut mesh, erosion)?;
    let Some(settings) = settings else {
        ground.publish_grid(&mut mesh)?;
        return Ok(mesh);
    };
    let edits = cliffs::apply(&mut mesh, &ground.grid, ground.strata.as_ref(), settings)?;
    let column = |name| &mesh.columns.iter().find(|c| c.0 == name).unwrap().2;
    let positions = column("POSITION");
    let soil = column("_SOIL");
    let mut fields = PackedMesh {
        columns: Vec::new(),
        index_count: 0,
    };
    let point = |i: usize| {
        let p = &positions[3 * i..];
        DVec3::from_array([p[0], p[1], p[2]].map(|w| f32::from_bits(w) as f64))
    };
    ground.publish_fields(
        &mut fields,
        positions.len() / 3,
        point,
        |i| {
            if i < ground.heights.len() {
                ground.soil(i)
            } else {
                f32::from_bits(soil[i]) as f64
            }
        },
        Some((&edits, column("indices"))),
    )?;
    mesh.columns.extend(fields.columns);
    Ok(mesh)
}

fn bed_datum(strata: &Strata, x: f64, z: f64) -> f64 {
    strata.datum + strata.dip[0] * x + strata.dip[1] * z
        + strata.warp.as_ref().map_or(0., |w| noise(x, z, w))
}

fn build_grid(
    Terrain {
        options: o,
        grid: g,
        bedding: mut beds,
    }: Terrain,
    mesh: &mut impl MeshColumns,
    erosion: impl FnOnce(&mut Bake, &Grid, &Erode, Option<&Bedding>) -> Result<()>,
) -> Result<Ground> {
    let Grid { rows, cols, .. } = g;
    let xy = |i: usize| {
        (
            o.origin[0] + (i % cols) as f64 * g.spacing,
            o.origin[1] + (i / cols) as f64 * g.spacing,
        )
    };
    let h: Vec<_> = o
        .height
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(i, y)| {
            let (x, z) = xy(i);
            y + o.noise.as_ref().map_or(0., |n| noise(x, z, n))
        })
        .collect();
    let n = h.len();
    if let (Some(beds), Some(strata)) = (&mut beds, &o.strata) {
        beds.origin = (0..n)
            .map(|i| {
                let (x, z) = xy(i);
                bed_datum(strata, x, z)
            })
            .collect();
    }
    let rock = |height: f64| height - INITIAL_SOIL;
    let bake = if let Some(e) = o.erode {
        if e.steps > 0 {
            let mut b = Bake {
                rock: h.iter().copied().map(rock).collect(),
                exported: 0.,
                talus: vec![0.; n],
                soil: vec![INITIAL_SOIL; n],
                flow: vec![0.; n],
                wear: vec![0.; n],
                deposit: vec![0.; n],
            };
            erosion(&mut b, &g, &e, beds.as_ref())?;
            Some(b)
        } else {
            None
        }
    } else {
        None
    };
    // With no erosion the soil and sediment columns are uniform. Keep their
    // public values without allocating a simulation grid for each one.
    let y: Vec<_> = bake.as_ref().map_or_else(
        || h.iter().map(|&height| rock(height) + INITIAL_SOIL).collect(),
        Bake::surface,
    );
    let talus = bake.as_ref().map(|b| b.talus.as_slice());
    mesh.column("_TALUS", (0..n).map(|i| talus.map_or(0., |v| v[i]) as f32))?;
    mesh.column(
        "POSITION",
        (0..n).map(|i| {
            let (x, z) = xy(i);
            [x, y[i], z]
        }),
    )?;
    for (semantic, data, initial) in [
        ("_SOIL", bake.as_ref().map(|b| b.soil.as_slice()), INITIAL_SOIL),
        ("_FLOW", bake.as_ref().map(|b| b.flow.as_slice()), 0.),
        ("_WEAR", bake.as_ref().map(|b| b.wear.as_slice()), 0.),
        ("_DEPOSITION", bake.as_ref().map(|b| b.deposit.as_slice()), 0.),
    ] {
        mesh.column(semantic, (0..n).map(|i| data.map_or(initial, |v| v[i]) as f32))?;
    }
    if let Some(beds) = beds {
        let baked_rock = |i: usize| bake.as_ref().map_or_else(|| rock(h[i]), |b| b.rock[i]);

        let hard = (0..n).map(|i| {
            (Bedding::integral(rock(h[i]) - beds.origin[i], &beds.height, &beds.hard)
                - Bedding::integral(baked_rock(i) - beds.origin[i], &beds.height, &beds.hard))
            .max(0.) as f32
        });
        mesh.column("_HARD_WEAR", hard)?;
    }
    let indices = (0..rows - 1).flat_map(|r| {
        (0..cols - 1).flat_map(move |c| {
            let i = r * cols + c;
            [i, i + cols, i + 1, i + 1, i + cols, i + cols + 1]
        })
    });
    mesh.column("indices", indices)?;
    Ok(Ground {
        grid: g,
        origin: o.origin,
        heights: y,
        soil: bake.map(|b| b.soil),
        strata: o.strata,
        masks: [o.height_mask, o.slope_mask],
    })
}

const INITIAL_SOIL: f64 = 4.;

struct Ground {
    grid: Grid,
    origin: [f64; 2],
    heights: Vec<f64>,
    soil: Option<Vec<f64>>,
    strata: Option<Strata>,
    masks: [Option<[f64; 2]>; 2],
}

impl Ground {
    fn position(&self, i: usize) -> DVec3 {
        let g = &self.grid;
        DVec3::new(
            self.origin[0] + (i % g.cols) as f64 * g.spacing,
            self.heights[i],
            self.origin[1] + (i / g.cols) as f64 * g.spacing,
        )
    }
    fn soil(&self, i: usize) -> f64 {
        self.soil.as_ref().map_or(INITIAL_SOIL, |s| s[i])
    }
    fn publish_grid(&self, mesh: &mut impl MeshColumns) -> Result<()> {
        self.publish_fields(
            mesh,
            self.heights.len(),
            |i| self.position(i),
            |i| self.soil(i),
            None,
        )
    }

    /// Evaluate all local operators on the completed surface. Grid curvature also
    /// reads triangle normals at the interface, one ring beyond the edited patch.
    fn publish_fields(
        &self,
        mesh: &mut impl MeshColumns,
        n: usize,
        point: impl Fn(usize) -> DVec3,
        soil: impl Fn(usize) -> f64,
        topology: Option<(&cliffs::Edits, &[u32])>,
    ) -> Result<()> {
        let grid = &self.grid;
        let heights = &self.heights;
        let cols = grid.cols;
        let neighbors = |i: usize| {
            let (r, c) = (i / cols, i % cols);
            let (l, h) = (c.saturating_sub(1), (c + 1).min(cols - 1));
            let (u, d) = (r.saturating_sub(1), (r + 1).min(grid.rows - 1));
            (
                r * cols + l,
                r * cols + h,
                u * cols + c,
                d * cols + c,
                (h - l) as f64 * grid.spacing,
                (d - u) as f64 * grid.spacing,
            )
        };
        let mut normals = vec![DVec3::ZERO; n];
        if let Some((_, indices)) = topology {
            for face in indices.chunks_exact(3) {
                let [a, b, c] = [face[0], face[1], face[2]].map(|i| i as usize);
                let p = point(a);
                let area = (point(b) - p).cross(point(c) - p);
                for i in [a, b, c] {
                    normals[i] += area;
                }
            }
        }
        for (i, normal) in normals.iter_mut().enumerate() {
            *normal = if let Some((edit, _)) = topology.filter(|(e, _)| e.irregular[i]) {
                normal
                    .try_normalize()
                    .unwrap_or_else(|| edit.fallback[i].as_dvec3())
            } else {
                let (l, h, u, d, dx, dz) = neighbors(i);
                DVec3::new(
                    -(heights[h] - heights[l]) / dx,
                    1.,
                    -(heights[d] - heights[u]) / dz,
                )
                .normalize()
            };
        }
        let mut divergence = Vec::new();
        if let Some((_, indices)) = topology {
            divergence.resize(n, (0., 0.));
            for face in indices.chunks_exact(3) {
                let [a, b, c] = [face[0], face[1], face[2]].map(|i| i as usize);
                let p = point(a);
                let (e, f) = (point(b) - p, point(c) - p);
                let cross = e.cross(f);
                let area = cross.length();
                if area > 0. {
                    let unit = cross / area;
                    let sum = (normals[b] - normals[a]).dot(f.cross(unit))
                        + (normals[c] - normals[a]).dot(unit.cross(e));
                    for i in [a, b, c] {
                        divergence[i].0 += sum;
                        divergence[i].1 += area;
                    }
                }
            }
        }
        mesh.column("NORMAL", normals.iter().map(|v| v.as_vec3().to_array()))?;
        mesh.column(
            "_SLOPE",
            normals.iter().map(|v| v.y.clamp(-1., 1.).acos() as f32),
        )?;
        mesh.column(
            "_CURVATURE",
            (0..n).map(|i| {
                let value = if topology.is_some_and(|(e, _)| e.irregular[i]) {
                    let (sum, area) = divergence[i];
                    if area > 0. { sum / area } else { 0. }
                } else {
                    let (l, h, u, d, dx, dz) = neighbors(i);
                    (normals[h].x - normals[l].x) / dx + (normals[d].z - normals[u].z) / dz
                };
                value as f32
            }),
        )?;
        // Preserve the grid precision of unmoved source points for pointwise fields.
        let material_point = |i| {
            if i < heights.len() && topology.is_some_and(|(edit, _)| edit.exposure[i] == 0.) {
                self.position(i)
            } else {
                point(i)
            }
        };
        if let Some(s) = &self.strata {
            mesh.column(
                "_BED",
                (0..n).map(|i| {
                    let p = material_point(i);
                    (p.y - soil(i) - bed_datum(s, p.x, p.z)) as f32
                }),
            )?;
        }
        if let Some((edit, _)) = topology {
            mesh.column("_CLIFF", edit.exposure.iter().copied())?;
        }
        for (name, range) in [
            ("_HEIGHT_MASK", self.masks[0]),
            ("_SLOPE_MASK", self.masks[1]),
        ] {
            if let Some([low, high]) = range {
                let slope = name == "_SLOPE_MASK";
                let mask = (0..n).map(|i| {
                    let value = if slope {
                        normals[i].y.clamp(-1., 1.).acos()
                    } else {
                        material_point(i).y
                    };
                    let t = ((value - low) / (high - low)).clamp(0., 1.);
                    t * t * (3. - 2. * t)
                });
                mesh.column(name, mask.map(|v| v as f32))?;
            }
        }
        Ok(())
    }
}

// Keep only the public JSON string and numerical arrays resident. A Value
// per number would dominate both runtime and memory for 4096² meshes.
struct MeshWriter<'a> {
    name: &'a str,
    bytes: Vec<u8>,
    attributes: serde_json::Value,
}
impl<'a> MeshWriter<'a> {
    fn new(name: &'a str) -> Self {
        Self {
            name,
            bytes: br#"{"buffers":{"#.to_vec(),
            attributes: json!({}),
        }
    }
    fn finish(mut self) -> Result<String> {
        use serde::Serialize;
        self.bytes.pop();
        self.bytes.extend_from_slice(br#"},"geometry":"#);
        let name = self.name;
        json!({(name):{"attributes":self.attributes,"indices":format!("{name}_indices")}})
            .serialize(&mut serde_json::Serializer::new(&mut self.bytes))?;
        self.bytes.extend_from_slice(br#","nodes":"#);
        json!([{"type":"mesh","name":name,"geometry":name}])
            .serialize(&mut serde_json::Serializer::new(&mut self.bytes))?;
        self.bytes.push(b'}');
        Ok(String::from_utf8(self.bytes)?)
    }
}

trait MeshColumns {
    fn column<T: MeshRow>(&mut self, semantic: &'static str, values: impl Iterator<Item = T>) -> Result<()>;
}

impl MeshColumns for MeshWriter<'_> {
    fn column<T: MeshRow>(
        &mut self,
        semantic: &'static str,
        values: impl Iterator<Item = T>,
    ) -> Result<()> {
        use serde::{Serialize, Serializer, ser::SerializeSeq};
        let key = format!("{}_{semantic}", self.name);
        if semantic != "indices" {
            self.attributes[semantic] = json!(key);
        }
        key.serialize(&mut serde_json::Serializer::new(&mut self.bytes))?;
        self.bytes.extend_from_slice(br#":{"data":"#);
        let mut serializer = serde_json::Serializer::new(&mut self.bytes);
        let mut seq = serializer.serialize_seq(None)?;
        for value in values {
            ensure!(value.valid(), "terrain {semantic}: invalid scalar");
            seq.serialize_element(&value)?;
        }
        seq.end()?;
        self.bytes.extend_from_slice(br#","type":"#);
        T::KIND.serialize(&mut serde_json::Serializer::new(&mut self.bytes))?;
        self.bytes.extend_from_slice(b"},");
        Ok(())
    }
}

trait MeshRow: serde::Serialize {
    const KIND: BufferType;
    fn valid(&self) -> bool;
    fn append(self, words: &mut Vec<u32>) -> Result<()>;
}

impl MeshRow for f32 {
    const KIND: BufferType = BufferType::F32;
    fn valid(&self) -> bool {
        self.is_finite()
    }
    fn append(self, words: &mut Vec<u32>) -> Result<()> {
        words.push(self.to_bits());
        Ok(())
    }
}

impl MeshRow for [f32; 3] {
    const KIND: BufferType = BufferType::Vec3;
    fn valid(&self) -> bool {
        self.iter().all(|value| value.is_finite())
    }
    fn append(self, words: &mut Vec<u32>) -> Result<()> {
        words.extend(self.map(f32::to_bits));
        Ok(())
    }
}

impl MeshRow for [f64; 3] {
    const KIND: BufferType = BufferType::Vec3;
    fn valid(&self) -> bool {
        self.iter().all(|&value| (value as f32).is_finite())
    }
    fn append(self, words: &mut Vec<u32>) -> Result<()> {
        self.map(|value| value as f32).append(words)
    }
}

impl MeshRow for usize {
    const KIND: BufferType = BufferType::U32;
    fn valid(&self) -> bool {
        u32::try_from(*self).is_ok()
    }
    fn append(self, words: &mut Vec<u32>) -> Result<()> {
        words.push(u32::try_from(self)?);
        Ok(())
    }
}

impl MeshColumns for PackedMesh {
    fn column<T: MeshRow>(&mut self, semantic: &'static str, values: impl Iterator<Item = T>) -> Result<()> {
        let count = if semantic == "indices" { self.index_count } else { values.size_hint().0 };
        let mut words = Vec::with_capacity(count * T::KIND.width());
        for value in values {
            ensure!(value.valid(), "terrain {semantic}: invalid scalar");
            value.append(&mut words)?;
        }
        self.columns.push((semantic, T::KIND, words));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_validates_erosion_steps_before_baking() {
        let terrain = |steps: usize| Terrain::parse(&json!({
            "name": "h", "spacing": 1, "height": [[0, 1], [1, 2]],
            "erode": {"steps": steps, "rain": 1}
        }).to_string());
        assert!(terrain(0).is_ok());
        assert!(terrain(MAX_EROSION_STEPS).is_ok());
        let error = terrain(MAX_EROSION_STEPS + 1).err().expect("excessive steps accepted");
        assert!(error.to_string().contains("erode.steps"));
    }

    #[test]
    fn terrain_rejects_non_finite_f32_scalars_without_cliffs() {
        for (options, expected_column) in [
            (
                json!({"name": "h", "height": [[0, 1e308], [1, 2]], "spacing": 1,
                    "erode": {"steps": 1, "rain": 1}}),
                "_TALUS",
            ),
            (
                json!({"name": "h", "height": [[0, 1], [1, 2]], "spacing": 1,
                    "noise": {"amplitude": 1e308, "wavelength": 1}}),
                "POSITION",
            ),
            (
                json!({"name": "h", "height": [[0, 1e100], [1, 2]], "spacing": 1}),
                "POSITION",
            ),
            (
                json!({"name": "h", "height": [[0, 1], [1, 2]], "spacing": 1,
                    "strata": {"beds": [{"thickness": 1, "erodibility": 1}], "datum": 1e100}}),
                "_BED",
            ),
            (
                json!({"name": "h", "height": [[0, 10], [10, 20]], "spacing": 1e-308}),
                "NORMAL",
            ),
            (
                json!({"name": "h", "height": [[0, 1, 0], [0, 1, 0]], "spacing": 1e-40}),
                "_CURVATURE",
            ),
        ] {
            let expected = format!("terrain {expected_column}: invalid scalar");
            let argument = options.to_string();
            let direct = evaluate(&argument).expect_err(&argument);
            assert_eq!(direct.to_string(), expected, "{argument}");
            let packed_error = packed(Terrain::parse(&argument).unwrap(), erode_on_cpu)
                .err()
                .expect(&argument);
            assert_eq!(packed_error.to_string(), expected, "{argument}");

            let mut definition = options.as_object().unwrap().clone();
            definition.remove("name");
            definition.insert("geo".into(), json!("terrain"));
            let mut scene = json!({"version": 2, "geometry": {"h": definition}});
            let expand_error = crate::expand_scene(&mut scene, std::path::Path::new("."))
                .expect_err(&argument);
            assert!(
                format!("{expand_error:#}").contains(&expected),
                "{argument}: {expand_error:#}"
            );
        }
    }

    #[test]
    fn terrain_definition_validates_mask_ranges_before_baking() {
        for (field, range, valid) in [
            ("height_mask", [1., 1.], false),
            ("slope_mask", [0.5, 0.5], false),
            ("slope_mask", [0., 5.], false),
            ("slope_mask", [-0.1, 1.], false),
            ("height_mask", [2., -1.], true),
            ("slope_mask", [std::f64::consts::FRAC_PI_2, 0.], true),
        ] {
            let mut options = serde_json::json!({
                "name": "ground", "spacing": 1, "height": [[0, 0], [0, 0]]
            });
            options[field] = serde_json::json!(range);
            assert_eq!(Terrain::parse(&options.to_string()).is_ok(), valid, "{options}");
        }
    }

    #[test]
    fn packed_mesh_runs_the_supplied_erosion_before_writing_columns() -> Result<()> {
        let options = serde_json::from_value(serde_json::json!({
            "name": "shape", "spacing": 1, "height": [[0, 0], [0, 0]],
            "erode": {"steps": 1, "rain": 0}
        }))?;
        let mesh = packed(Terrain::new(options)?, |bake, grid, storm, _| {
            assert_eq!((grid.rows, grid.cols, storm.steps), (2, 2, 1));
            bake.rock[0] += 1.5;
            Ok(())
        })?;
        let (_, _, positions) = mesh.columns.iter().find(|(name, _, _)| *name == "POSITION").unwrap();
        assert!((f32::from_bits(positions[1]) - 1.5).abs() <= 1e-6);
        Ok(())
    }

    #[test]
    fn partial_coarse_block_preserves_plane_grade_and_prolongation() {
        let grid = Grid {
            rows: 17,
            cols: 17,
            spacing: 1.,
        };
        let n = grid.rows * grid.cols;
        for (sign, col, reach, interpolation) in [(-1., 14, 2.5, 0.8), (1., 5, 4., 0.875)] {
            let mut bake = Bake {
                rock: (0..n)
                    .map(|i| 40. + sign * (i % grid.cols) as f64)
                    .collect(),
                soil: vec![0.; n],
                talus: vec![0.; n],
                exported: 0.,
                wear: vec![0.; n],
                flow: vec![0.; n],
                deposit: vec![0.; n],
            };
            let storm = 1.;
            bake.incise(&grid, storm, None);
            // The last interior reach drains three 4×4 blocks. The grade of
            // either plane is one, including the reach to the partial block.
            let response = 0.35 * storm * (48_f64 * reach / 4.).sqrt() / reach;
            let expected = interpolation * reach * response / (1. + response);
            let measured = bake.wear[9 * grid.cols + col];
            assert!(
                (measured - expected).abs() < 1e-8,
                "{sign}: {measured} vs {expected}"
            );
        }
    }

    #[test]
    fn noise_has_no_flat_derivative_at_axis_aligned_cell_boundary() {
        let noise_options = Noise {
            amplitude: 1.,
            wavelength: 1.,
            seed: 19,
        };
        let step = 1e-4;
        let slopes: Vec<_> = (0..32)
            .map(|i| {
                let z = (i as f64 + 0.5) / 32.;
                let center = noise(0., z, &noise_options);
                let left = (center - noise(-step, z, &noise_options)) / step;
                let right = (noise(step, z, &noise_options) - center) / step;
                assert!((left - right).abs() < 0.01);
                left.abs()
            })
            .collect();
        assert!(slopes.iter().sum::<f64>() / slopes.len() as f64 > 0.2);
    }

    #[test]
    fn incision_changes_smoothly_at_a_d8_direction_boundary() {
        let grid = Grid {
            rows: 65,
            cols: 65,
            spacing: 1.,
        };
        let incise_plane = |angle: f64| {
            let (sin, cos) = angle.sin_cos();
            let n = grid.rows * grid.cols;
            let rock = (0..n)
                .map(|i| cos * (i % grid.cols) as f64 + sin * (i / grid.cols) as f64)
                .collect();
            let mut bake = Bake {
                rock,
                exported: 0.,
                talus: vec![0.; n],
                soil: vec![0.; n],
                flow: vec![0.; n],
                wear: vec![0.; n],
                deposit: vec![0.; n],
            };
            bake.incise(&grid, 1., None);
            bake.wear
        };
        let boundary = std::f64::consts::FRAC_PI_8;
        let below = incise_plane(boundary - 0.0001);
        let above = incise_plane(boundary + 0.0001);
        let i = 22 * grid.cols + 27;
        assert!(below[i] > 0.25 && above[i] > 0.25);
        assert!(
            (below[i] - above[i]).abs() < 0.015,
            "{} and {}",
            below[i],
            above[i]
        );
    }

    #[test]
    fn filled_basin_spill_front_uses_metric_distance() {
        let g = Grid {
            rows: 81,
            cols: 81,
            spacing: 1.,
        };
        let mut h = (0..81 * 81)
            .map(|i| if g.edge(i) { 10. } else { -1. })
            .collect::<Vec<_>>();
        h[40] = 0.;
        let level = g.spill(&h, &CoarseMetric::new(&g, 1));
        // A point spill centered on the north rim. The old eight-neighbor
        // flood gave 25 hops at (15,25), versus the metric distance 29.15.
        for (x, z) in [(0usize, 29usize), (15, 25), (21, 21), (25, 15)] {
            let rise = level[z * 81 + 40 + x];
            let radius = (x as f64).hypot(z as f64);
            assert!(
                (rise / (1e-5 * radius) - 1.).abs() < 0.03,
                "{x} {z}: {rise}"
            );
        }
    }

    #[test]
    fn covered_watershed_incision_is_stable_under_rotation() {
        let grid = Grid {
            rows: 161,
            cols: 161,
            spacing: 1.,
        };
        let n = grid.rows * grid.cols;
        let coords = |i: usize| ((i % grid.cols) as f64 - 80., (i / grid.cols) as f64 - 80.);
        let mut totals = Vec::new();
        for degrees in [0f64, 11.25, 22.5, 33.75, 45., 67.5, 90.] {
            let (sin, cos) = degrees.to_radians().sin_cos();
            let rock = (0..n)
                .map(|i| {
                    let (x, z) = coords(i);
                    let (u, v) = (cos * x + sin * z, -sin * x + cos * z);
                    let ridge = 33. * (-((u / 50.).powi(2) + (v / 29.).powi(2))).exp();
                    let spur =
                        14. * (-(((u - 16.) / 18.).powi(2) + ((v + 17.) / 12.).powi(2))).exp();
                    ridge * (1. + 0.24 * ((v - 0.22 * u) / 6.).cos()) + spur - 4.
                })
                .collect();
            let mut bake = Bake {
                rock,
                soil: vec![4.; n],
                talus: vec![0.; n],
                wear: vec![0.; n],
                flow: vec![0.; n],
                deposit: vec![0.; n],
                exported: 0.,
            };
            bake.incise(&grid, 2.88, None);
            let total: f64 = (0..n)
                .filter(|&i| {
                    let (x, z) = coords(i);
                    x * x + z * z < 3600.
                })
                .map(|i| bake.wear[i])
                .sum();
            totals.push(total);
        }
        assert!(totals[0] > 0.);
        assert!(
            totals.iter().all(|v| (v / totals[0] - 1.).abs() < 0.03),
            "{totals:?}"
        );
    }

    #[test]
    fn open_storm_conserves_mass_and_talus_on_partial_coarse_cells() {
        let grid = Grid {
            rows: 35,
            cols: 51,
            spacing: 1.25,
        };
        let n = grid.rows * grid.cols;
        let rock = (0..n)
            .map(|i| {
                let x = (i % grid.cols) as f64;
                let z = (i / grid.cols) as f64;
                0.2 * z + 18. * (0.3 * x + 0.07 * z).sin()
            })
            .collect();
        let mut b = Bake {
            rock,
            soil: vec![0.1; n],
            talus: vec![0.; n],
            exported: 0.,
            wear: vec![0.; n],
            deposit: vec![0.; n],
            flow: vec![0.; n],
        };
        let volume =
            |b: &Bake| (b.surface().iter().sum::<f64>() + b.exported) * grid.spacing.powi(2);
        let initial = volume(&b);
        b.erode(
            &grid,
            &Erode {
                steps: 32,
                rain: 0.29,
                repose: 0.59,
            },
            None,
            host::run,
        )
        .unwrap();
        let residual = volume(&b) - initial;
        eprintln!(
            "initial={initial:.10} m3 exported={:.10} m3 residual={residual:.12} m3",
            b.exported * grid.spacing.powi(2)
        );
        assert!(residual.abs() < initial.abs() * 1e-5);
        assert!(b.exported > 0. && b.talus.iter().sum::<f64>() > 1.);
        for (t, s) in b.talus.iter().zip(&b.soil) {
            assert!(*t >= -1e-5 && *t <= s + 1e-5);
        }
    }

    #[test]
    fn slightly_supercritical_faces_weather_at_intermediate_angles() -> Result<()> {
        let g = Grid {
            rows: 11,
            cols: 11,
            spacing: 1.,
        };
        let n = g.rows * g.cols;
        let storm = Erode {
            steps: 1,
            rain: 0.,
            repose: 34f64.to_radians(),
        };
        let expected = 0.25 * 0.32 * (0.78 - storm.repose.tan());
        for degrees in [0f64, 11.25, 22.5, 33.75, 45., 67.5, 90.] {
            let (sin, cos) = degrees.to_radians().sin_cos();
            let rock = (0..n)
                .map(|i| 0.78 * (cos * (i % g.cols) as f64 + sin * (i / g.cols) as f64))
                .collect();
            let mut b = Bake {
                rock,
                soil: vec![0.; n],
                talus: vec![0.; n],
                wear: vec![0.; n],
                flow: vec![0.; n],
                deposit: vec![0.; n],
                exported: 0.,
            };
            b.erode(&g, &storm, None, host::run)?;
            let center = n / 2;
            assert!(
                (b.wear[center] - expected).abs() < 2e-6,
                "{degrees} degrees: {}",
                b.wear[center]
            );
            assert!((b.talus[center] - expected).abs() < 2e-6);
        }
        Ok(())
    }

    #[test]
    fn finished_columns_use_metric_derivatives_and_the_rock_datum() -> Result<()> {
        let spacing = 1.7;
        let rows: Vec<Vec<f64>> = (0..5)
            .map(|z| {
                (0..7)
                    .map(|x| {
                        let dx = (x as f64 - 3.) * spacing;
                        let dz = (z as f64 - 2.) * spacing;
                        16. - 0.02 * dx * dx - 0.03 * dz * dz
                    })
                    .collect()
            })
            .collect();
        let options = json!({"name":"hill","height":rows,"spacing":spacing,"origin":[-5.1,-3.4],
            "strata":{"beds":[{"thickness":2.0,"erodibility":0.5}],"datum":15.0,"dip":[0.2,-0.1]},
            "erode":{"rain":0.3,"steps":0}});
        let f: serde_json::Value = serde_json::from_str(&evaluate(&options.to_string())?)?;
        let field = |name: &str, i: usize| {
            f["buffers"][format!("hill_mesh_{name}")]["data"][i]
                .as_f64()
                .unwrap()
        };
        let center = 2 * 7 + 3;
        assert!(field("_SLOPE", center).abs() < 1e-6);
        assert!((field("_CURVATURE", center) - 0.1).abs() < 0.002);
        for i in 0..35 {
            let x = (i % 7) as f64 * spacing - 5.1;
            let z = (i / 7) as f64 * spacing - 3.4;
            let bed = rows[i / 7][i % 7] - 4. - (15. + 0.2 * x - 0.1 * z);
            assert!((field("_BED", i) - bed).abs() < 1e-5 && field("_TALUS", i).abs() < 1e-7);
        }
        Ok(())
    }

    #[test]
    fn wet_layered_ridge_reports_wear_and_deposition() -> Result<()> {
        let height: Vec<Vec<f64>> = (0i32..9)
            .map(|z| {
                (0..12)
                    .map(|x| {
                        8. + x as f64 * 0.83
                            + if x > 4 {
                                (8 - (z - 4).abs() * 3).max(0) as f64
                            } else {
                                0.
                            }
                    })
                    .collect()
            })
            .collect();
        let options = json!({"height":height,"spacing":1.2,"name":"ridge",
            "erode":{"rain":0.43,"steps":42},
            "strata":{"beds":[{"thickness":0.75,"erodibility":0.12},{"thickness":1.4,"erodibility":1.8}],
                "datum":0.23,"dip":[0.12,-0.1]}});
        let mesh: serde_json::Value = serde_json::from_str(&evaluate(&options.to_string())?)?;
        let read = |field: &str| -> Result<Vec<f64>> {
            let column: Vec<f64> = serde_json::from_value(
                mesh["buffers"][format!("ridge_mesh_{field}")]["data"].clone(),
            )?;
            assert_eq!(column.len(), 9 * 12);
            assert!(
                column.iter().all(|value| value.is_finite() && *value >= 0.),
                "{field}"
            );
            assert!(column.iter().sum::<f64>() > 0.01, "{field}");
            Ok(column)
        };
        read("_FLOW")?;
        read("_DEPOSITION")?;
        let wear = read("_WEAR")?;
        let hard = read("_HARD_WEAR")?;
        for (wear, hard) in wear.into_iter().zip(hard) {
            assert!(hard <= wear + 1e-6);
        }
        Ok(())
    }
}
