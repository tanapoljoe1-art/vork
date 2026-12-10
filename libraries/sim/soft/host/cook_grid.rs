//! Regularize singular voxel contacts by filling incident empty cells.
use super::{Cell, VoxelGrid, check_boundary};
use anyhow::{Context, Result};
use std::collections::BTreeSet;

struct Grid {
    dims: Cell,
    cells: Vec<u8>,
}

impl Grid {
    fn new(dims: Cell) -> Result<Self> {
        let size = dims
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .context("adaptive cook grid exceeds addressable memory")?;
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(size)
            .context("cannot allocate adaptive cook grid")?;
        cells.resize(size, 0);
        Ok(Self { dims, cells })
    }
    fn index(&self, c: Cell) -> usize {
        (c[0] * self.dims[1] + c[1]) * self.dims[2] + c[2]
    }
    fn get(&self, c: Cell) -> u8 {
        if (0..3).any(|i| c[i] >= self.dims[i]) {
            0
        } else {
            self.cells[self.index(c)]
        }
    }
    fn set(&mut self, c: Cell, value: u8) {
        let i = self.index(c);
        self.cells[i] = value;
    }
    fn positions(dims: Cell) -> impl Iterator<Item = Cell> {
        (0..dims[0])
            .flat_map(move |x| (0..dims[1]).flat_map(move |y| (0..dims[2]).map(move |z| [x, y, z])))
    }
    fn mask(&self, vertex: Cell) -> u8 {
        let mut mask = 0;
        for k in 0..8 {
            let cell = std::array::from_fn(|i| vertex[i].wrapping_sub(1 - ((k >> i) & 1)));
            mask |= self.get(cell) << k;
        }
        mask
    }
}

// A boundary vertex is regular when its material and empty octants each
// form one face-connected patch on its spherical link.
fn connected(mask: u8) -> bool {
    if mask == 0 {
        return true;
    }
    let mut seen = 1u8 << mask.trailing_zeros();
    loop {
        let mut next = seen;
        for i in 0..8 {
            if seen & (1 << i) != 0 {
                for axis in [1, 2, 4] {
                    next |= 1 << (i ^ axis);
                }
            }
        }
        next &= mask;
        if next == seen {
            return seen == mask;
        }
        seen = next;
    }
}

pub(super) fn regular_links(occupied: &BTreeSet<Cell>, vertices: &BTreeSet<Cell>) -> bool {
    let valid: [bool; 256] = std::array::from_fn(|m| connected(m as u8) && connected(!(m as u8)));
    vertices.iter().all(|v| {
        let mut mask = 0usize;
        for k in 0..8 {
            let c = std::array::from_fn(|i| v[i].wrapping_sub((k >> i) & 1));
            if occupied.contains(&c) {
                mask |= 1 << k;
            }
        }
        valid[mask]
    })
}

fn regularize(grid: &mut Grid, bad: &[bool; 256]) -> bool {
    let mut singular: BTreeSet<_> = Grid::positions(grid.dims.map(|n| n + 1))
        .filter(|&v| bad[grid.mask(v) as usize])
        .collect();
    while let Some(v) = singular.pop_first() {
        let mut best = None;
        for k in 0..8 {
            let c: Cell = std::array::from_fn(|i| v[i].wrapping_sub((k >> i) & 1));
            if (0..3).any(|i| c[i] >= grid.dims[i]) || grid.get(c) != 0 {
                continue;
            }
            let corners: [Cell; 8] =
                std::array::from_fn(|j| std::array::from_fn(|i| c[i] + ((j >> i) & 1)));
            let before = corners
                .iter()
                .filter(|&&u| bad[grid.mask(u) as usize])
                .count();
            grid.set(c, 1);
            let after = corners
                .iter()
                .filter(|&&u| bad[grid.mask(u) as usize])
                .count();
            grid.set(c, 0);
            let mut faces = 0;
            for axis in 0..3 {
                let mut q = c;
                q[axis] = q[axis].wrapping_sub(1);
                faces += grid.get(q);
                q = c;
                q[axis] += 1;
                faces += grid.get(q);
            }
            let rank = (after as i32 - before as i32, 6 - faces, c);
            if best.is_none_or(|old| rank < old) {
                best = Some(rank);
            }
        }
        let Some((delta, _, c)) = best else {
            return false;
        };
        if delta >= 0 {
            return false;
        }
        grid.set(c, 1);
        for j in 0..8 {
            let u = std::array::from_fn(|i| c[i] + ((j >> i) & 1));
            if bad[grid.mask(u) as usize] {
                singular.insert(u);
            } else {
                singular.remove(&u);
            }
        }
    }
    true
}

pub(super) fn repair(voxels: &mut VoxelGrid) -> Result<bool> {
    let mut grid = Grid::new(std::array::from_fn(|i| voxels.planes[i].len() - 1))?;
    for &c in &voxels.occupied {
        grid.set(c, 1);
    }
    let bad = std::array::from_fn(|m| !connected(m as u8) || !connected(!(m as u8)));
    if !regularize(&mut grid, &bad) {
        return Ok(false);
    }
    voxels.occupied = Grid::positions(grid.dims)
        .filter(|&c| grid.get(c) != 0)
        .collect();
    Ok(check_boundary(
        &voxels.occupied,
        &voxels.source_topology,
        voxels.planes.iter().map(Vec::len).max().unwrap() - 1,
    )
    .is_ok())
}
