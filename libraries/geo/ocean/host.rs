//! Assemble a periodic ocean tile, seamless isotropic LOD horizon, and default water shader.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use vork_scene::libraries::geo::OceanOptions as Ocean;

type HorizonRings = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>);

const MIN_TILE_SIZE: f32 = 0.01;
const MAX_TILE_SIZE: f32 = 1_000_000.0;
const MIN_HORIZON_HALF: f32 = 25_000.0;
const HORIZON_SIZE_MULTIPLIER: f32 = 100.0;

fn validate_tile_size(size: f32) -> Result<()> {
    ensure!(
        size.is_finite() && (MIN_TILE_SIZE..=MAX_TILE_SIZE).contains(&size),
        "size must be a finite value from {MIN_TILE_SIZE} through {MAX_TILE_SIZE} metres"
    );
    Ok(())
}

/// Build concentric square rings with watertight 2:1 LOD transitions so every quad stays near 1:1
/// aspect ratio from the inner tile perimeter (size/2) out to at least 25 km.
fn build_horizon_rings(size: f32, n: u32) -> Result<HorizonRings> {
    ensure!(
        (4..=512).contains(&n) && n.is_power_of_two(),
        "resolution must be a power of two from 4 through 512"
    );
    validate_tile_size(size)?;
    let half0 = 0.5 * size;
    let scaled_half_max = size * HORIZON_SIZE_MULTIPLIER;
    ensure!(
        half0.is_finite() && half0 > 0.0 && scaled_half_max.is_finite() && scaled_half_max > 0.0,
        "horizon scale overflowed finite f32 range"
    );
    let half_max = scaled_half_max.max(MIN_HORIZON_HALF);
    build_horizon_rings_between(half0, half_max, n)
}

fn build_horizon_rings_between(half0: f32, half_max: f32, n: u32) -> Result<HorizonRings> {
    ensure!(
        (4..=512).contains(&n) && n.is_power_of_two(),
        "resolution must be a power of two from 4 through 512"
    );
    ensure!(
        half0.is_finite() && half0 > 0.0 && half_max.is_finite() && half_max > 0.0,
        "horizon bounds must be positive finite metres"
    );
    let min_m = n.min(16);

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut rest_cell: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let push_ring = |half: f32,
                     m: u32,
                     positions: &mut Vec<[f32; 3]>,
                     rest_cell: &mut Vec<[f32; 3]>,
                     uvs: &mut Vec<[f32; 2]>|
     -> Result<u32> {
        let span = 2.0 * half;
        ensure!(
            half.is_finite() && half > 0.0 && span.is_finite() && span > 0.0,
            "horizon ring coordinates overflow finite f32 range"
        );
        let cell = span / m as f32;
        ensure!(
            cell.is_finite() && cell > 0.0,
            "horizon ring cell size must be positive and finite"
        );
        let per_ring = 4 * m;
        let base = u32::try_from(positions.len())
            .ok()
            .filter(|&b| b.checked_add(per_ring).is_some())
            .ok_or_else(|| anyhow::anyhow!("horizon vertex count exceeds u32 index range"))?;
        for k in 0..per_ring {
            let side_idx = k / m;
            let u = (k % m) as f32 / m as f32;
            let (x, z) = match side_idx {
                0 => (-half + span * u, -half),
                1 => (half, -half + span * u),
                2 => (half - span * u, half),
                _ => (-half, half - span * u),
            };
            ensure!(
                x.is_finite() && z.is_finite(),
                "horizon ring coordinates overflow finite f32 range"
            );
            positions.push([x, 0.0, z]);
            rest_cell.push([x, z, cell]);
            uvs.push([x, z]);
        }
        Ok(base)
    };

    let mut m = n;
    let mut half = half0;
    let mut prev_base = push_ring(half, m, &mut positions, &mut rest_cell, &mut uvs)?;

    // Emit isotropic 1:1 rings, stepping m -> m/2 via a watertight 2:1 stitch ring each band.
    // Keep medium bands (64, 32) generous so swells roll smoothly to ~800m before handing off to shader normals.
    let mut band_rings = 0u32;
    let rings_per_band = |seg: u32| -> u32 {
        match seg {
            256.. => 16,
            128..=255 => 16,
            64..=127 => 20,
            _ => 22,
        }
    };

    while half < half_max {
        if m > min_m && band_rings >= rings_per_band(m) {
            // Watertight 2:1 decimation ring: radial step matches mean of inner & outer cell widths.
            let next_m = m / 2;
            let dr = (3.0 * half) / m as f32;
            let next_half = half + dr;
            ensure!(
                dr.is_finite() && dr > 0.0 && next_half.is_finite() && next_half > half,
                "horizon ring generation failed to make finite positive progress"
            );
            half = next_half;
            let next_base = push_ring(half, next_m, &mut positions, &mut rest_cell, &mut uvs)?;
            let p_in = 4 * m;
            let p_out = 4 * next_m;
            for side in 0..4u32 {
                for j in 0..next_m {
                    let i0 = prev_base + (side * m + 2 * j) % p_in;
                    let i1 = prev_base + (side * m + 2 * j + 1) % p_in;
                    let i2 = prev_base + (side * m + 2 * j + 2) % p_in;
                    let o0 = next_base + (side * next_m + j) % p_out;
                    let o1 = next_base + (side * next_m + j + 1) % p_out;
                    // Three +Y upward-winding triangles with zero T-junctions.
                    indices.extend([i0, i1, o0, i1, o1, o0, i1, i2, o1]);
                }
            }
            m = next_m;
            prev_base = next_base;
            band_rings = 0;
        } else {
            let dr = (2.0 * half) / m as f32;
            let next_half = half + dr;
            ensure!(
                dr.is_finite() && dr > 0.0 && next_half.is_finite() && next_half > half,
                "horizon ring generation failed to make finite positive progress"
            );
            half = next_half;
            let next_base = push_ring(half, m, &mut positions, &mut rest_cell, &mut uvs)?;
            let per_ring = 4 * m;
            for k in 0..per_ring {
                let kn = (k + 1) % per_ring;
                let a = prev_base + k;
                let b = prev_base + kn;
                let c = next_base + k;
                let d = next_base + kn;
                indices.extend([a, b, c, b, d, c]);
            }
            prev_base = next_base;
            band_rings += 1;
        }
    }

    Ok((positions, rest_cell, uvs, indices))
}

pub fn evaluate(options: Value) -> Result<String> {
    let p: Ocean = serde_json::from_value(options)?;
    let n = p.resolution;
    ensure!(
        (4..=512).contains(&n) && n.is_power_of_two(),
        "resolution must be a power of two from 4 through 512"
    );
    validate_tile_size(p.size)?;
    ensure!(
        p.depth.is_finite() && p.depth > 0.,
        "depth must be positive finite metres"
    );
    ensure!(
        p.wind_speed.is_finite()
            && p.wind_speed >= 0.
            && p.choppiness.is_finite()
            && p.choppiness >= 0.,
        "wind_speed and choppiness must be finite and nonnegative"
    );
    ensure!(
        p.wind_direction.is_finite() && p.time_offset.is_finite(),
        "wind_direction and time_offset must be finite"
    );
    ensure!(
        !p.name.trim().is_empty() && !p.name.contains(['/', '.']),
        "supply a nonempty ocean name without / or ."
    );
    let key = |local: &str| format!("{}_{local}", p.name);
    let binding = |local: &str| json!({"buffer":key(local)});
    let side = n + 1;
    let mut indices = Vec::with_capacity((6 * n * n) as usize);
    let mut positions = Vec::with_capacity((side * side) as usize);
    let mut uvs = Vec::with_capacity((side * side) as usize);
    for z in 0..side {
        for x in 0..side {
            let rx = (x as f32 / n as f32 - 0.5) * p.size;
            let rz = (z as f32 / n as f32 - 0.5) * p.size;
            positions.push([rx, 0., rz]);
            uvs.push([rx, rz]);
            if x < n && z < n {
                let i = z * side + x;
                indices.extend([i, i + side, i + 1, i + 1, i + side, i + side + 1]);
            }
        }
    }
    let (h_positions, h_rest_cell, h_uvs, h_indices) = build_horizon_rings(p.size, n)?;
    let h_count = h_positions.len();
    let h_dispatch = u32::try_from(h_count)
        .map_err(|_| anyhow::anyhow!("horizon vertex count exceeds u32 dispatch range"))?;

    const CHANNELS: u32 = 11;
    const FFT: &str = include_str!("fft.slang");
    let rows = format!("{FFT}\n{}", include_str!("rows.slang"));
    let columns = format!("{FFT}\n{}", include_str!("columns.slang"));
    let program =
        |dispatch, source: &str| json!({"dispatch":dispatch,"schedule":"frame","source":source});
    let kernel = |name, inputs: Value| json!({"program":key(name),"inputs":inputs});
    Ok(serde_json::to_string(&json!({
        "geometry":{
            (key("mesh")):{
                "attributes":{"POSITION":key("position"),"NORMAL":key("normal"),"TEXCOORD_0":key("uv"),"_FOAM":key("foam")},
                "indices":key("indices")
            },
            (key("horizon_mesh")):{
                "attributes":{"POSITION":key("horizon_position"),"NORMAL":key("horizon_normal"),"TEXCOORD_0":key("horizon_uv"),"_FOAM":key("horizon_foam")},
                "indices":key("horizon_indices")
            }
        },
        "nodes":[
            {"type":"mesh","name":key("surface"),"geometry":key("mesh"),"materials":[key("water")]},
            {"type":"mesh","name":key("horizon"),"geometry":key("horizon_mesh"),"materials":[key("water")]}
        ],
        "buffers":{
            (key("indices")):{"type":"u32","data":indices},
            (key("position")):{"type":"vec3","data":positions},
            (key("normal")):{"type":"vec3","data":vec![[0.,1.,0.];(side*side) as usize]},
            (key("uv")):{"type":"vec2","data":uvs},
            (key("foam")):{"type":"f32","data":vec![0.;(side*side) as usize]},
            (key("horizon_indices")):{"type":"u32","data":h_indices},
            (key("horizon_rest")):{"type":"vec3","data":h_rest_cell},
            (key("horizon_position")):{"type":"vec3","data":h_positions},
            (key("horizon_normal")):{"type":"vec3","data":vec![[0.,1.,0.];h_count]},
            (key("horizon_uv")):{"type":"vec2","data":h_uvs},
            (key("horizon_foam")):{"type":"f32","data":vec![0.;h_count]},
            (key("partial")):{"type":"vec2","dims":[n,n,CHANNELS]},
            (key("displacement")):{"type":"f32","dims":[n,n,CHANNELS]}
        },
        "programs":{
            (key("01_rows")):program(CHANNELS*n*64,&rows),
            (key("02_columns")):program(CHANNELS*n*64,&columns),
            (key("03_surface")):program(side*side,include_str!("surface.slang")),
            (key("04_horizon")):program(h_dispatch,include_str!("horizon.slang")),
            (key("water")):{"source":include_str!("water.slang")}
        },
        "materials":{
            (key("01_rows")):kernel("01_rows",json!({"n":n,"seed":p.seed,"size":p.size,"speed":p.wind_speed,"direction":p.wind_direction,"depth":p.depth,"chop":p.choppiness,"time_offset":p.time_offset,"partial":binding("partial")})),
            (key("02_columns")):kernel("02_columns",json!({"n":n,"partial":binding("partial"),"displacement":binding("displacement")})),
            (key("03_surface")):kernel("03_surface",json!({"n":n,"size":p.size,"speed":p.wind_speed,"displacement":binding("displacement"),"position":binding("position"),"normal":binding("normal"),"uv":binding("uv"),"foam":binding("foam")})),
            (key("04_horizon")):kernel("04_horizon",json!({"n":n,"size":p.size,"speed":p.wind_speed,"displacement":binding("displacement"),"rest":binding("horizon_rest"),"position":binding("horizon_position"),"normal":binding("horizon_normal"),"uv":binding("horizon_uv"),"foam":binding("horizon_foam")})),
            (key("water")):{
                "program":key("water"),
                "inputs":{
                    "foam":{"attribute":"_FOAM"},
                    "wind_speed":p.wind_speed,
                    "wind_direction":p.wind_direction,
                    "size":p.size,
                    "depth":p.depth,
                    "time_offset":p.time_offset
                }
            }
        }
    }))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_finite_upward_horizon(
        pos: &[[f32; 3]],
        rest: &[[f32; 3]],
        uvs: &[[f32; 2]],
        idx: &[u32],
        expected_min_half: f32,
    ) {
        assert!(!pos.is_empty());
        assert_eq!(pos.len(), rest.len());
        assert_eq!(pos.len(), uvs.len());
        assert!(pos.iter().flatten().all(|v| v.is_finite()));
        assert!(rest.iter().flatten().all(|v| v.is_finite()));
        assert!(uvs.iter().flatten().all(|v| v.is_finite()));
        let far = pos.last().unwrap();
        let far_r = far[0].abs().max(far[2].abs());
        assert!(
            far_r >= expected_min_half,
            "horizon must reach >= {expected_min_half}, got {far_r}"
        );
        for tri in idx.chunks_exact(3) {
            let a = pos[tri[0] as usize];
            let b = pos[tri[1] as usize];
            let c = pos[tri[2] as usize];
            let ab = [b[0] - a[0], b[2] - a[2]];
            let ac = [c[0] - a[0], c[2] - a[2]];
            // Y component of (b - a) x (c - a) = ab.z * ac.x - ab.x * ac.z
            let ny = ab[1] * ac[0] - ab[0] * ac[1];
            assert!(ny > 0.0, "every horizon triangle must face +Y, got ny={ny}");
            let e0 = (ab[0] * ab[0] + ab[1] * ab[1]).sqrt();
            let e1 = (ac[0] * ac[0] + ac[1] * ac[1]).sqrt();
            let bc = [c[0] - b[0], c[2] - b[2]];
            let e2 = (bc[0] * bc[0] + bc[1] * bc[1]).sqrt();
            let min_edge = e0.min(e1).min(e2);
            assert!(min_edge > 0.0, "degenerate horizon triangle edge: {min_edge}");
            let aspect = e0.max(e1).max(e2) / min_edge;
            assert!(aspect < 3.5, "horizon triangle aspect ratio too stretched: {aspect}");
        }
    }

    #[test]
    fn tile_has_shared_sample_period_and_distinct_boundary_vertices() -> Result<()> {
        let options = json!({"name":"sea","size":16,"resolution":4,"wind_speed":0});
        let fragment: Value = serde_json::from_str(&evaluate(options.clone())?)?;
        let buffers = &fragment["buffers"];
        let positions = buffers["sea_position"]["data"].as_array().unwrap();
        assert_eq!(positions.len(), 25);
        assert_eq!(positions[0], json!([-8.0, 0.0, -8.0]));
        assert_eq!(positions[24], json!([8.0, 0.0, 8.0]));
        let indices = buffers["sea_indices"]["data"].as_array().unwrap();
        assert_eq!(indices.len(), 4 * 4 * 6);
        assert!(indices.iter().all(|i| i.as_u64().unwrap() < 25));
        let mut invalid = options;
        invalid["resolution"] = 6.into();
        assert!(evaluate(invalid).is_err());
        Ok(())
    }

    #[test]
    fn horizon_rings_are_upward_wound_isotropic_and_reach_25km() -> Result<()> {
        let (pos, rest, uvs, idx) = build_horizon_rings(140.0, 256)?;
        assert!(pos.len() < 45_000, "horizon vertex count should stay compact: {}", pos.len());
        assert_eq!(pos[0], [-70.0, 0.0, -70.0]);
        assert_eq!(pos[256], [70.0, 0.0, -70.0]);
        assert_finite_upward_horizon(&pos, &rest, &uvs, &idx, MIN_HORIZON_HALF);
        Ok(())
    }

    #[test]
    fn rejects_unsupported_tiny_and_huge_tile_sizes() {
        let unsupported = [
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            MIN_TILE_SIZE.next_down(),
            MAX_TILE_SIZE.next_up(),
            f32::MAX / 200.0,
            f32::MAX / 50.0,
            f32::MAX,
            0.0,
            -1.0,
        ];
        for size in unsupported {
            for resolution in [4u32, 512u32] {
                let err = evaluate(json!({
                    "name": "sea",
                    "size": size,
                    "resolution": resolution,
                    "wind_speed": 0
                }))
                .expect_err(&format!("size={size:e}, resolution={resolution} should be rejected"));
                assert!(
                    err.to_string().contains("size must be a finite value"),
                    "unexpected error for size={size:e}: {err}"
                );
                assert!(build_horizon_rings(size, resolution).is_err());
            }
        }
    }

    #[test]
    fn accepts_tile_size_limits_and_25km_scale() -> Result<()> {
        for (size, resolution, expected_half) in [
            (MIN_TILE_SIZE, 4u32, MIN_HORIZON_HALF),
            (MIN_TILE_SIZE, 256u32, MIN_HORIZON_HALF),
            (140.0, 256u32, MIN_HORIZON_HALF),
            (25_000.0, 64u32, 25_000.0 * HORIZON_SIZE_MULTIPLIER),
            (MAX_TILE_SIZE, 4u32, MAX_TILE_SIZE * HORIZON_SIZE_MULTIPLIER),
            (MAX_TILE_SIZE, 256u32, MAX_TILE_SIZE * HORIZON_SIZE_MULTIPLIER),
        ] {
            let (pos, rest, uvs, idx) = build_horizon_rings(size, resolution)?;
            assert_finite_upward_horizon(&pos, &rest, &uvs, &idx, expected_half);
        }

        for (size, resolution) in [(MIN_TILE_SIZE, 4u32), (140.0, 16u32), (MAX_TILE_SIZE, 4u32)] {
            let fragment: Value = serde_json::from_str(&evaluate(json!({
                "name": "sea",
                "size": size,
                "resolution": resolution,
                "wind_speed": 0
            }))?)?;
            let horizon_pos = fragment["buffers"]["sea_horizon_position"]["data"]
                .as_array()
                .unwrap();
            assert!(!horizon_pos.is_empty());
            assert!(
                horizon_pos
                    .iter()
                    .all(|v| v.as_array().unwrap().iter().all(|c| c.as_f64().is_some())),
                "all horizon positions must serialize as finite numbers for size={size}"
            );
        }
        Ok(())
    }

    #[test]
    fn horizon_ring_stepper_guards_against_zero_progress_and_coordinate_overflow() {
        // Half rounded to zero from smallest positive f32.
        assert!(build_horizon_rings_between(0.5 * f32::from_bits(1), MIN_HORIZON_HALF, 4).is_err());
        // Subnormal half where cell/dr underflows to zero at resolution 4 or 512.
        assert!(build_horizon_rings_between(f32::from_bits(1), MIN_HORIZON_HALF, 4).is_err());
        assert!(build_horizon_rings_between(f32::from_bits(100), MIN_HORIZON_HALF, 512).is_err());
        // Opposite extreme: finite half0 and half_max where stepping past half_max overflows 2.0 * half.
        assert!(build_horizon_rings_between(f32::MAX * 0.25, f32::MAX * 0.5, 4).is_err());
        assert!(build_horizon_rings_between(f32::MAX * 0.4, f32::MAX, 32).is_err());
    }
}
