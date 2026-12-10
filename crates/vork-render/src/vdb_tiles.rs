//! Encode one immutable 8³ tile generation as a single NanoVDB grid. Offsets
//! below are the float and Vec3f layouts in the bundled PNanoVDB header.
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

type Coord = [u32; 3];
struct Words(Vec<u32>);
impl Words {
    fn put(&mut self, byte: usize, v: u32) {
        self.0[byte / 4] = v;
    }
    fn wide(&mut self, byte: usize, v: u64) {
        self.put(byte, v as u32);
        self.put(byte + 4, (v >> 32) as u32);
    }
    fn coord(&mut self, at: usize, value: Coord) {
        self.0[at / 4..at / 4 + 3].copy_from_slice(&value);
    }
    fn bit(&mut self, at: usize, bit: usize) {
        self.0[at / 4 + bit / 32] |= 1 << (bit % 32);
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: Coord,
    hi: Coord,
}
impl Bounds {
    fn empty() -> Self {
        Self {
            lo: [u32::MAX; 3],
            hi: [0; 3],
        }
    }
    fn include(&mut self, b: Self) {
        for i in 0..3 {
            self.lo[i] = self.lo[i].min(b.lo[i]);
            self.hi[i] = self.hi[i].max(b.hi[i]);
        }
    }
    fn write(self, out: &mut Words, at: usize) {
        out.coord(at, self.lo);
        out.coord(at + 12, self.hi);
    }
}
fn slot(p: Coord, bits: u32) -> usize {
    let [x, y, z] = p.map(|v| v & ((1 << bits) - 1));
    ((x << (bits * 2)) | (y << bits) | z) as usize
}

pub(crate) fn directory(dims: Coord, keys: &[u32]) -> Result<Coord> {
    ensure!(dims.iter().all(|&n| n > 0 && n <= i32::MAX as u32), "invalid sparse grid dimensions");
    let coarse = dims.map(|n| n.div_ceil(8));
    let tiles = coarse
        .into_iter()
        .try_fold(1u32, u32::checked_mul)
        .context("sparse directory exceeds u32")?;
    ensure!(
        keys.windows(2).all(|k| k[0] < k[1]) && keys.last().is_none_or(|&k| k < tiles),
        "invalid sparse tile order or extent"
    );
    Ok(coarse)
}

fn tile(coarse: Coord, key: u32) -> Coord {
    [
        key % coarse[0],
        (key / coarse[0]) % coarse[1],
        key / (coarse[0] * coarse[1]),
    ]
}

fn tile_extent(dims: Coord, base: Coord) -> Coord {
    std::array::from_fn(|i| (dims[i] - base[i]).min(8))
}

fn live_rows([nx, ny, nz]: Coord) -> impl Iterator<Item = (u32, u32, std::ops::Range<usize>)> {
    (0..nz).flat_map(move |z| (0..ny).map(move |y| {
        let start = (8 * y + 64 * z) as usize;
        (y, z, start..start + nx as usize)
    }))
}

pub(crate) fn validate_channel(
    name: &str, dims: Coord, width: usize, keys: &[u32], coarse: Coord, payload: &[u32],
) -> Result<()> {
    let words_per_tile = 512 * width;
    let count = keys.len().checked_mul(words_per_tile).context("sparse payload size")?;
    let payload = payload.get(..count).context("incomplete sparse channel")?;
    for (&key, words) in keys.iter().zip(payload.chunks_exact(words_per_tile)) {
        let extent = tile_extent(dims, tile(coarse, key).map(|x| 8 * x));
        if extent == [8; 3] {
            validate_row(name, key, width, 0, words)?;
            continue;
        }
        for (_, _, slots) in live_rows(extent) {
            validate_row(name, key, width, slots.start, &words[slots.start * width..slots.end * width])?;
        }
    }
    Ok(())
}

fn validate_row(name: &str, key: u32, width: usize, start: usize, words: &[u32]) -> Result<()> {
    if let Some((element, component, _)) =
        vork_take::invalid_component(bytemuck::cast_slice(words), width, false)
    {
        anyhow::bail!(
            "attribute {name:?}: non-finite value at tile {key}, voxel {}, component {component}",
            start + element
        );
    }
    Ok(())
}

const ROOT: usize = 736;

/// Root, upper, lower and leaf node bytes, child stride and leaf payload
/// offset of the float (width 1) and Vec3f (width 3) layouts.
fn layout(width: usize) -> (usize, usize, usize, usize, usize, usize) {
    if width == 1 { (64, 270400, 33856, 2144, 8, 96) } else { (96, 532544, 66624, 6272, 16, 128) }
}

/// Coarse scalar ranges for a live field packed by encode. Include the
/// background and a one-cell halo around each interpolation footprint.
pub(crate) fn emission_ranges(words: &[u32], dims: Coord) -> Vec<u32> {
    let width = crate::volume_emission::tile_width(dims);
    let counts = dims.map(|n| n.div_ceil(width));
    let mut pairs = vec![[0.0f32; 2]; counts.into_iter().product::<u32>() as usize];
    let first = (672 + words[672 / 4] as usize) / 4;
    let (_, _, _, stride, _, offset) = layout(1);
    for leaf in words[first..].chunks_exact(stride / 4).take(words[704 / 4] as usize) {
        let values = &leaf[offset / 4..offset / 4 + 512];
        let mut low = 0.0f32;
        let mut high = 0.0f32;
        for &bits in values {
            let v = f32::from_bits(bits);
            low = low.min(v);
            high = high.max(v);
        }
        if low == high { continue; }
        let span = |axis: usize| leaf[axis].saturating_sub(1) / width
            ..=(leaf[axis] + 8).min(dims[axis] - 1) / width;
        for z in span(2) {
            for y in span(1) {
                for x in span(0) {
                    let pair = &mut pairs[(x + counts[0] * (y + counts[1] * z)) as usize];
                    pair[0] = pair[0].min(low);
                    pair[1] = pair[1].max(high);
                }
            }
        }
    }
    pairs.into_iter().flatten().map(f32::to_bits).collect()
}

/// Byte offsets of the upper, lower and leaf nodes, and the grid's size.
fn node_offsets(width: usize, uppers: usize, lowers: usize, leaves: usize) -> [usize; 4] {
    let (root_size, upper_size, lower_size, leaf_size, _, _) = layout(width);
    let upper_at = ROOT + root_size + 32 * uppers;
    let lower_at = upper_at + upper_size * uppers;
    let leaf_at = lower_at + lower_size * lowers;
    [upper_at, lower_at, leaf_at, leaf_at + leaf_size * leaves]
}

/// Encoded bytes of one channel of a `dims` grid with every 8³ tile present:
/// the most any generation of it can take. Dimensions whose tile directory
/// exceeds u32 are refused, as `directory` refuses them for any generation.
pub(crate) fn full_bytes(dims: Coord, width: usize) -> Result<u64> {
    let coarse = directory(dims, &[])?;
    let nodes = |shift: u32| coarse.iter().map(|&n| n.div_ceil(1 << shift) as usize).product::<usize>();
    Ok(node_offsets(width, nodes(9), nodes(4), nodes(0))[3] as u64)
}

pub(crate) fn encode(
    name: &str,
    dims: Coord,
    width: usize,
    keys: &[u32],
    payload: &[u32],
    origin: [f64; 3],
    spacing: [f64; 3],
) -> Result<Vec<u32>> {
    ensure!(
        matches!(width, 1 | 3) && name.len() < 256 && !name.as_bytes().contains(&0),
        "invalid sparse grid channel"
    );
    ensure!(
        origin.iter().all(|x| x.is_finite()) && spacing.iter().all(|&x| x.is_finite() && x > 0.),
        "invalid grid transform"
    );
    let coarse = directory(dims, keys)?;
    let count = keys
        .len()
        .checked_mul(512 * width)
        .context("sparse payload size")?;
    ensure!(payload.len() >= count, "incomplete sparse channel");
    let mut lower = BTreeMap::new();
    let mut upper = BTreeMap::new();
    let mut root_bounds = Bounds::empty();
    let mut occupied = Vec::with_capacity(keys.len());
    for (row, &key) in keys.iter().enumerate() {
        let p = tile(coarse, key);
        let lo = p.map(|x| 8 * x);
        let extent = tile_extent(dims, lo);
        let base = row * 512 * width;
        let nonzero = if extent == [8; 3] {
            payload[base..base + 512 * width]
                .iter()
                .any(|&word| (word & 0x7fff_ffff) != 0)
        } else {
            live_rows(extent).any(|(_, _, slots)| {
                payload[base + slots.start * width..base + slots.end * width]
                    .iter()
                    .any(|&word| (word & 0x7fff_ffff) != 0)
            })
        };
        if !nonzero {
            continue;
        }
        occupied.push((row, key));
        let bounds = Bounds {
            lo,
            hi: std::array::from_fn(|a| (lo[a] + 7).min(dims[a] - 1)),
        };
        lower
            .entry(p.map(|x| x >> 4))
            .or_insert((0, Bounds::empty()))
            .1
            .include(bounds);
        upper
            .entry(p.map(|x| x >> 9))
            .or_insert((0, Bounds::empty()))
            .1
            .include(bounds);
        root_bounds.include(bounds);
    }
    let (root_size, upper_size, lower_size, leaf_size, stride, leaf_data) = layout(width);
    let root = ROOT;
    let [uppers, lowers, leaves, size] = node_offsets(width, upper.len(), lower.len(), occupied.len());
    u32::try_from(size).context("NanoVDB grid exceeds 32-bit address space")?;
    let mut w = Words(vec![0; size / 4]);
    w.wide(0, u64::from_le_bytes(*b"NanoVDB0"));
    w.wide(8, u64::MAX); // disabled checksum
    w.put(16, 32 << 21);
    w.put(20, 2); // Bounds present. Leaf rows follow simulation keys, not tree traversal order.
    w.put(28, 1);
    w.wide(32, size as u64);
    for (i, &byte) in name.as_bytes().iter().enumerate() {
        w.0[10 + i / 4] |= u32::from(byte) << ((i % 4) * 8);
    }
    w.put(636, if width == 1 { 1 } else { 6 });
    w.put(296 + 84, 1f32.to_bits());
    w.wide(296 + 256, 1f64.to_bits());
    for axis in 0..3 {
        let h = spacing[axis];
        let centre = origin[axis] + 0.5 * h;
        w.put(296 + 16 * axis, (h as f32).to_bits());
        w.put(296 + 36 + 16 * axis, ((1. / h) as f32).to_bits());
        w.put(296 + 72 + 4 * axis, (centre as f32).to_bits());
        w.wide(296 + 88 + 32 * axis, h.to_bits());
        w.wide(296 + 160 + 32 * axis, (1. / h).to_bits());
        w.wide(296 + 232 + 8 * axis, centre.to_bits());
        w.wide(560 + 8 * axis, origin[axis].to_bits());
        w.wide(
            584 + 8 * axis,
            (origin[axis] + h * f64::from(dims[axis])).to_bits(),
        );
        w.wide(608 + 8 * axis, h.to_bits());
    }
    for (i, address) in [leaves, lowers, uppers, root].into_iter().enumerate() {
        w.wide(672 + 8 * i, (address - 672) as u64);
    }
    for (i, n) in [occupied.len(), lower.len(), upper.len()]
        .into_iter()
        .enumerate()
    {
        w.put(704 + 4 * i, n as u32);
    }
    root_bounds.write(&mut w, root);
    w.put(root + 24, upper.len() as u32);
    for (i, (&[x, y, z], (address, bounds))) in upper.iter_mut().enumerate() {
        *address = uppers + i * upper_size;
        let entry = root + root_size + i * 32;
        w.wide(
            entry,
            (u64::from(x) << 42) | (u64::from(y) << 21) | u64::from(z),
        );
        w.wide(entry + 8, (*address - root) as u64);
        bounds.write(&mut w, *address);
    }
    for (i, (&p, (address, bounds))) in lower.iter_mut().enumerate() {
        *address = lowers + i * lower_size;
        let parent = upper[&p.map(|x| x >> 5)].0;
        let child = slot(p, 5);
        w.bit(parent + 4128, child);
        w.wide(parent + 8256 + stride * child, (*address - parent) as u64);
        bounds.write(&mut w, *address);
    }
    let mut active = 0u64;
    for (leaf_index, &(row, key)) in occupied.iter().enumerate() {
        let p = tile(coarse, key);
        let base = p.map(|x| 8 * x);
        let leaf = leaves + leaf_index * leaf_size;
        let parent = lower[&p.map(|x| x >> 4)].0;
        let child = slot(p, 4);
        w.bit(parent + 544, child);
        w.wide(parent + 1088 + stride * child, (leaf - parent) as u64);
        w.coord(leaf, base);
        let extent = tile_extent(dims, base);
        w.put(
            leaf + 12,
            (extent[0] - 1) | ((extent[1] - 1) << 8) | ((extent[2] - 1) << 16) | (2 << 24),
        );
        for (y, z, slots) in live_rows(extent) {
            for (x, src) in slots.enumerate() {
                let dst = slot([x as u32, y, z], 3);
                let src = width * (512 * row + src);
                w.bit(leaf + 16, dst);
                let start = (leaf + leaf_data) / 4 + dst * width;
                w.0[start..start + width].copy_from_slice(&payload[src..src + width]);
                active += 1;
            }
        }
    }
    w.wide(728, active);
    Ok(w.0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn emission_guide_includes_sparse_leaf_halo_and_partial_edge() -> anyhow::Result<()> {
        let dims = [32, 3, 2];
        let mut values = vec![0; 512];
        values[0] = 7f32.to_bits();
        let grid = super::encode("heat", dims, 1, &[2], &values, [-1.; 3], [1.; 3])?;
        let ranges = super::emission_ranges(&grid, dims);
        let highs: Vec<_> = ranges.chunks_exact(2).map(|p| f32::from_bits(p[1])).collect();
        assert_eq!(highs, [0., 0., 0., 7., 7., 7., 7., 0.]);
        Ok(())
    }

    /// The full-occupancy size is the encoded size with every tile present,
    /// including partial boundary tiles and more than one upper node.
    #[test]
    fn full_bytes_is_the_encoded_size_with_every_tile() -> anyhow::Result<()> {
        for dims in [[20, 300, 9], [4100, 8, 13]] {
            for width in [1, 3] {
                let tiles = dims.iter().map(|n: &u32| n.div_ceil(8)).product::<u32>();
                let keys = (0..tiles).collect::<Vec<_>>();
                let payload = vec![1.0f32.to_bits(); keys.len() * 512 * width];
                let words = super::encode("full", dims, width, &keys, &payload, [-1.; 3], [0.1; 3])?;
                assert_eq!(super::full_bytes(dims, width)?, words.len() as u64 * 4, "{dims:?} width {width}");
            }
        }
        Ok(())
    }

    #[test]
    fn encode_prunes_all_zero_tiles_including_clipped_edge_padding() -> anyhow::Result<()> {
        // 10x11x9 spans 2x2x2 tiles, every axis clipped at the high edge.
        let dims = [10, 11, 9];
        let keys: Vec<u32> = (0..8).collect();
        for width in [1, 3] {
            // All-zero (including -0.0) across every tile encodes an empty NanoVDB root.
            let zero_payload = vec![(-0.0f32).to_bits(); keys.len() * 512 * width];
            let empty = super::encode("empty", dims, width, &keys, &zero_payload, [-1.; 3], [0.1; 3])?;
            let expected_empty = super::encode("empty", dims, width, &[], &[], [-1.; 3], [0.1; 3])?;
            assert_eq!(empty, expected_empty, "all-zero tiles should encode identically to empty keys");
            assert_eq!(crate::vdb::grid_range(&empty, width as u32)?, (0., 0.));

            // Non-zero garbage ONLY in out-of-bounds padding of clipped edge tile 7 (base [8,8,8], extent [2,3,1])
            // must still prune tile 7, while a single live non-zero voxel in tile 0 keeps only tile 0.
            let mut mixed = vec![0u32; keys.len() * 512 * width];
            // Tile 0 voxel (0,0,0): live non-zero.
            mixed[0] = 2.5f32.to_bits();
            // Tile 7 voxel local (7,7,7) is out of bounds (cell [15,15,15] >= [10,11,9]).
            mixed[(7 * 512 + 511) * width] = 99.0f32.to_bits();
            let pruned = super::encode("mixed", dims, width, &keys, &mixed, [-1.; 3], [0.1; 3])?;
            assert_eq!(pruned[704 / 4], 1, "expected only 1 occupied leaf");
            assert_eq!(crate::vdb::grid_range(&pruned, width as u32)?, (0., 2.5));
        }
        Ok(())
    }

    /// Logical dimensions whose tile directory exceeds u32 are refused by
    /// the same check as encoding, before any size is computed.
    #[test]
    fn full_bytes_refuses_a_directory_beyond_u32() {
        let error = super::full_bytes([i32::MAX as u32; 3], 1).unwrap_err();
        assert_eq!(error.to_string(), "sparse directory exceeds u32");
        assert!(super::full_bytes([0, 8, 8], 1).is_err());
    }
}
