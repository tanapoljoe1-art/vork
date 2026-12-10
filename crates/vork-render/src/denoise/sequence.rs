//! Cross-frame temporal denoising over a rendered sequence, designed as a post
//! pass over per-frame OIDN-denoised scene-linear HDR frames so per-frame
//! rendering remains completely independent and OIDN always receives its native
//! unwarped white-noise Monte Carlo distribution (avoiding correlated-noise
//! streaking artifacts under camera motion).
//!
//! For each frame `t`, neighbours `t-k..t+k` (default `k = 2`) are aligned via
//! the renderer's motion vectors (`current_px - previous_px`), validated with
//! forward-backward flow consistency, object IDs, world-space/metric depth,
//! shading normals, albedo, motion speed/discontinuity, and perceptual
//! pixel + 3x3 patch similarity tests. Rejected neighbours receive zero weight
//! so unreliable pixels automatically fall back to exact single-frame OIDN
//! without smearing moving embers, flickering firelight, bounce-light flashes,
//! disocclusions, or fast motion.

use crate::CameraRecord;
use rayon::prelude::*;
use std::collections::VecDeque;

/// Default half-window radius `k`: frame `t` uses `t-2..t+2` (5 frames).
pub(crate) const DEFAULT_WINDOW_RADIUS: usize = 2;

/// Sentinel threshold above which metric depth represents background/sky.
const BACKGROUND_DEPTH_MIN: f32 = 1e8;

/// Unpacked scene-linear OIDN-denoised beauty and geometric/material guides for one frame.
pub(crate) struct SequenceFrame {
    pub(crate) size: [u32; 2],
    /// Associated scene-linear RGBA beauty after per-frame OIDN.
    pub(crate) color: Vec<[f32; 4]>,
    /// Unassociated albedo guide.
    pub(crate) albedo: Vec<[f32; 3]>,
    /// World-space shading normal guide (unnormalized length retains coverage).
    pub(crate) normal: Vec<[f32; 3]>,
    /// Whether the denoising guide recorded a surface hit at this pixel.
    pub(crate) surface: Vec<bool>,
    /// Linear view-axis metric depth (metres; `1e10` for background).
    pub(crate) depth: Vec<f32>,
    /// Backward pixel displacement `current_px - previous_px` (+x right, +y down).
    pub(crate) motion: Vec<[f32; 2]>,
    /// Object pass index (`0` = background or analytic emitter).
    pub(crate) ids: Vec<u16>,
    /// Nominal frame camera record for 3D static-surface depth and sky reprojection.
    pub(crate) camera: CameraRecord,
    /// Sampled thin-lens aperture radius in metres (`0.0` for pinhole or unsampled).
    pub(crate) lens_aperture_radius: f32,
    /// Thin-lens focus distance in metres (`0.0` when unsampled).
    pub(crate) lens_focus_distance: f32,
    /// Anamorphic aperture ratio (`1.0` for circular).
    pub(crate) lens_aperture_ratio: f32,
    /// Sample count used to rescale `accumulation` for downstream compositors.
    pub(crate) sample_count: usize,
    /// Exposure gain used by the display program for perceptual scaling.
    pub(crate) display_exposure_gain: f32,
}

/// Per-frame diagnostics from cross-frame temporal accumulation.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AccumulateStats {
    /// Mean accepted neighbour weight sum (excluding self weight 1.0).
    pub(crate) mean_neighbor_weight: f64,
    /// Fraction of pixels where all neighbours were rejected (pure single-frame OIDN fallback).
    pub(crate) fallback_fraction: f64,
    /// Wall time spent in the temporal alignment/filtering pass (ms).
    pub(crate) temporal_ms: f64,
}

/// Precomputed per-frame statistics reused across every center frame in the window.
pub(crate) struct PreparedFrame {
    pub(crate) frame: SequenceFrame,
    /// Perceptual display-proxy colour (`~[0, 1]` sRGB-like units) for similarity gating.
    perceptual: Vec<[f32; 3]>,
    /// Guide-aware 3x3 spatial patch mean in `perceptual` space.
    patch_mean: Vec<[f32; 3]>,
    /// Local motion discontinuity magnitude (max 4-neighbour motion delta, px).
    motion_grad: Vec<f32>,
    /// Effective thin-lens Circle-of-Confusion radius in pixels (including near-field
    /// bokeh dilation), or `None` when the frame has no significant thin-lens defocus.
    defocus_coc: Option<Vec<f32>>,
    /// Smooth `[0, 1]` defocus weight (`smoothstep(0.5, 2.5, effective_coc)`),
    /// present iff `defocus_coc` is `Some`.
    defocus: Option<Vec<f32>>,
    /// Defocus-only smoothed backward motion field `[dx, dy]`, present iff `defocus_coc` is `Some`.
    bokeh_motion: Option<Vec<[f32; 2]>>,
    /// Local motion spread (std dev, px/frame) across the defocused neighbourhood,
    /// present iff `defocus_coc` is `Some`.
    bokeh_motion_spread: Option<Vec<f32>>,
}

/// Inverted forward flow mapping frame `f` pixel coordinates to `f+1`,
/// built by depth-buffered scatter of frame `f+1`'s backward motion vectors.
struct ForwardFlow {
    size: [u32; 2],
    /// `[dx, dy]` displacement `q_{f+1} - p_f`, or `[NaN, NaN]` if uncovered.
    vectors: Vec<[f32; 2]>,
}

/// Sliding temporal window of up to `2 * radius + 1` prepared frames.
pub(crate) struct SequenceWindow {
    radius: usize,
    frames: VecDeque<PreparedFrame>,
    /// `forward_flows[i]` maps `frames[i]` -> `frames[i + 1]`.
    forward_flows: VecDeque<ForwardFlow>,
}

/// Perceptual Reinhard + gamma 1/2.2 proxy mapping scene-linear HDR across any
/// exposure (dark night sky through bright emissive panels) into ~display-code
/// units `[0, 1]` where `1/255 ≈ 0.004` is one visible 8-bit code.
#[inline]
fn perceptual_channel(v: f32) -> f32 {
    if !v.is_finite() || v <= 0. {
        return 0.;
    }
    (v / (1. + v)).powf(1. / 2.2)
}

#[inline]
fn perceptual_expose(rgb: [f32; 3], gain: f32) -> [f32; 3] {
    let g = if gain.is_finite() && gain > 0. { gain } else { 1. };
    [
        perceptual_channel(rgb[0] * g),
        perceptual_channel(rgb[1] * g),
        perceptual_channel(rgb[2] * g),
    ]
}

#[inline]
fn max_abs_diff3(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs())
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: [f32; 3]) -> Option<[f32; 3]> {
    let len = norm3(a);
    (len > 0.05 && len.is_finite()).then_some([a[0] / len, a[1] / len, a[2] / len])
}

#[inline]
fn albedo_relative_diff(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let denom = norm3(a).max(norm3(b)) + 0.05;
    norm3(d) / denom
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

#[inline]
fn temporal_base_weight(dt: usize) -> f32 {
    match dt {
        0 => 1.0,
        1 => 0.88,
        2 => 0.60,
        d => (-0.5 * ((d as f32) / 2.0).powi(2)).exp(),
    }
}

/// Unproject pixel `(x, y)` with linear OpenCV camera depth `z` to world space.
fn unproject_world(cam: &CameraRecord, x: f32, y: f32, z: f32) -> Option<[f32; 3]> {
    if !z.is_finite() || z <= 0. || z >= BACKGROUND_DEPTH_MIN {
        return None;
    }
    let [xc, yc, zc] = if let Some(k) = cam.k {
        let fx = k[0][0];
        let fy = k[1][1];
        if fx.abs() < 1e-6 || fy.abs() < 1e-6 {
            return None;
        }
        [(x - k[0][2]) * z / fx, (y - k[1][2]) * z / fy, z]
    } else if let Some(ortho) = cam.orthographic {
        let [w, h] = cam.image_size.map(|v| v as f32);
        if h <= 0. {
            return None;
        }
        let scale = ortho.height / h;
        [(x - (w - 1.) * 0.5) * scale, (y - (h - 1.) * 0.5) * scale, z]
    } else {
        return None;
    };
    let dx = xc - cam.t[0];
    let dy = yc - cam.t[1];
    let dz = zc - cam.t[2];
    // R is orthonormal, so X_world = R^T * (X_cam - t).
    let r = cam.r;
    Some([
        r[0][0] * dx + r[1][0] * dy + r[2][0] * dz,
        r[0][1] * dx + r[1][1] * dy + r[2][1] * dz,
        r[0][2] * dx + r[1][2] * dy + r[2][2] * dz,
    ])
}

/// Project a world-space point into `cam`, returning `(px, py, z_cam)`.
fn project_world(cam: &CameraRecord, world: [f32; 3]) -> Option<[f32; 3]> {
    let r = cam.r;
    let xc = r[0][0] * world[0] + r[0][1] * world[1] + r[0][2] * world[2] + cam.t[0];
    let yc = r[1][0] * world[0] + r[1][1] * world[1] + r[1][2] * world[2] + cam.t[1];
    let zc = r[2][0] * world[0] + r[2][1] * world[1] + r[2][2] * world[2] + cam.t[2];
    if !zc.is_finite() || zc <= 1e-5 {
        return None;
    }
    if let Some(k) = cam.k {
        Some([k[0][0] * (xc / zc) + k[0][2], k[1][1] * (yc / zc) + k[1][2], zc])
    } else if let Some(ortho) = cam.orthographic {
        let [w, h] = cam.image_size.map(|v| v as f32);
        if ortho.height.abs() < 1e-6 {
            return None;
        }
        let inv_scale = h / ortho.height;
        Some([
            xc * inv_scale + (w - 1.) * 0.5,
            yc * inv_scale + (h - 1.) * 0.5,
            zc,
        ])
    } else {
        None
    }
}

/// Pure rotational reprojection of a distant sky/background ray from `cur` into `nbr`.
fn reproject_sky(cur: &CameraRecord, nbr: &CameraRecord, x: f32, y: f32) -> Option<[f32; 2]> {
    if cameras_match(cur, nbr) {
        return Some([x, y]);
    }
    let k0 = cur.k?;
    let k1 = nbr.k?;
    if k0[0][0].abs() < 1e-6 || k0[1][1].abs() < 1e-6 {
        return None;
    }
    let d0 = [(x - k0[0][2]) / k0[0][0], (y - k0[1][2]) / k0[1][1], 1.0];
    let r0 = cur.r;
    let w = [
        r0[0][0] * d0[0] + r0[1][0] * d0[1] + r0[2][0] * d0[2],
        r0[0][1] * d0[0] + r0[1][1] * d0[1] + r0[2][1] * d0[2],
        r0[0][2] * d0[0] + r0[1][2] * d0[1] + r0[2][2] * d0[2],
    ];
    let r1 = nbr.r;
    let d1 = [
        r1[0][0] * w[0] + r1[0][1] * w[1] + r1[0][2] * w[2],
        r1[1][0] * w[0] + r1[1][1] * w[1] + r1[1][2] * w[2],
        r1[2][0] * w[0] + r1[2][1] * w[1] + r1[2][2] * w[2],
    ];
    if !d1[2].is_finite() || d1[2] <= 1e-4 {
        return None;
    }
    let qx = k1[0][0] * (d1[0] / d1[2]) + k1[0][2];
    let qy = k1[1][1] * (d1[1] / d1[2]) + k1[1][2];
    let [iw, ih] = nbr.image_size;
    (qx.is_finite()
        && qy.is_finite()
        && qx >= 0.
        && qy >= 0.
        && qx <= (iw.saturating_sub(1)) as f32
        && qy <= (ih.saturating_sub(1)) as f32)
        .then_some([qx, qy])
}

fn cameras_match(a: &CameraRecord, b: &CameraRecord) -> bool {
    a.k == b.k && a.r == b.r && a.t == b.t && a.orthographic == b.orthographic
}

/// Evaluate perceptual photometric similarity weight on OIDN-denoised frames.
/// Returns `None` when the pixel or its 3x3 patch exceeds the change threshold
/// (rejecting moving sparks/embers, flickering firelight, and bounce-light flashes).
#[inline]
fn photometric_weight(p0: [f32; 3], p_s: [f32; 3], mu0: [f32; 3], mu_s: [f32; 3]) -> Option<f32> {
    let d_px = max_abs_diff3(p0, p_s);
    if d_px >= 0.09 {
        return None;
    }
    let d_patch = max_abs_diff3(mu0, mu_s);
    if d_patch >= 0.050 {
        return None;
    }
    let w_px = (-(d_px / 0.045).powi(2)).exp();
    let w_patch = (-(d_patch / 0.022).powi(2)).exp();
    let w = w_px * w_patch;
    (w > 1e-4).then_some(w)
}

/// Compute per-pixel effective thin-lens Circle-of-Confusion radius in pixels,
/// including near-field bokeh bleed from closer out-of-focus geometry onto
/// deeper pixels behind it. Returns `None` when the lens is a pinhole,
/// orthographic, or everywhere below `0.5 px` CoC radius.
fn compute_effective_coc(frame: &SequenceFrame) -> Option<Vec<f32>> {
    let radius = frame.lens_aperture_radius;
    let focus = frame.lens_focus_distance;
    if !radius.is_finite() || radius <= 0. || !focus.is_finite() || focus <= 0. {
        return None;
    }
    let k = frame.camera.k?;
    let ratio = if frame.lens_aperture_ratio.is_finite() && frame.lens_aperture_ratio > 0. {
        frame.lens_aperture_ratio
    } else {
        1.0
    };
    // Match `aperture_point` in `vork_sampling.slang`:
    // x is divided by max(ratio, 1), y is multiplied by min(ratio, 1).
    let rx = radius / ratio.max(1.0);
    let ry = radius * ratio.min(1.0);
    let coc_scale = (rx * k[0][0].abs()).max(ry * k[1][1].abs());
    if !coc_scale.is_finite() || coc_scale <= 0. {
        return None;
    }

    let [w, h] = frame.size;
    let width = w as usize;
    let height = h as usize;
    let count = width * height;
    if count == 0 {
        return None;
    }

    let inv_focus = 1.0 / focus;
    let far_coc = coc_scale * inv_focus;
    let mut coc = vec![0f32; count];
    let mut has_near_bokeh = false;
    let mut max_coc = 0f32;
    for i in 0..count {
        let z = frame.depth[i];
        let c = if !z.is_finite() || z <= 1e-4 || z >= BACKGROUND_DEPTH_MIN {
            far_coc
        } else {
            coc_scale * (1.0 / z - inv_focus).abs()
        };
        coc[i] = c;
        if c > max_coc {
            max_coc = c;
        }
        if z.is_finite() && z > 1e-4 && z < focus && c > 0.5 {
            has_near_bokeh = true;
        }
    }

    if max_coc <= 0.5 {
        return None;
    }

    // Dilate near-field (z < focus_distance) CoC outward so deeper pixels
    // covered by a foreground bokeh halo are also recognized as defocused.
    // Decay 0.75/px along 4 axial sweeps covers the Euclidean disk of radius R
    // smoothly in O(W*H) time regardless of blur radius.
    if has_near_bokeh {
        const NEAR_DECAY: f32 = 0.75;
        let mut near = vec![0f32; count];
        for i in 0..count {
            let z = frame.depth[i];
            if z.is_finite() && z > 1e-4 && z < focus {
                near[i] = coc[i].min(64.0);
            }
        }
        for y in 0..height {
            let row = &mut near[y * width..(y + 1) * width];
            for x in 1..width {
                let prop = row[x - 1] - NEAR_DECAY;
                if prop > row[x] {
                    row[x] = prop;
                }
            }
            for x in (0..width.saturating_sub(1)).rev() {
                let prop = row[x + 1] - NEAR_DECAY;
                if prop > row[x] {
                    row[x] = prop;
                }
            }
        }
        for y in 1..height {
            let (prev_rows, cur_rows) = near.split_at_mut(y * width);
            let prev = &prev_rows[(y - 1) * width..];
            let cur = &mut cur_rows[..width];
            for x in 0..width {
                let prop = prev[x] - NEAR_DECAY;
                if prop > cur[x] {
                    cur[x] = prop;
                }
            }
        }
        for y in (0..height.saturating_sub(1)).rev() {
            let (top_rows, next_rows) = near.split_at_mut((y + 1) * width);
            let cur = &mut top_rows[y * width..];
            let next = &next_rows[..width];
            for x in 0..width {
                let prop = next[x] - NEAR_DECAY;
                if prop > cur[x] {
                    cur[x] = prop;
                }
            }
        }
        for i in 0..count {
            if near[i] > coc[i] {
                coc[i] = near[i];
            }
        }
    }

    Some(coc)
}

/// Separable O(W*H) box blur of 4-channel `f64` moments `[w, w*mx, w*my, w*m2]`.
fn box_blur_moments(src: &[[f64; 4]], width: usize, height: usize, radius: usize) -> Vec<[f64; 4]> {
    let count = width * height;
    let mut tmp = vec![[0f64; 4]; count];

    // Horizontal pass via exact per-row prefix sums.
    tmp.par_chunks_mut(width).enumerate().for_each(|(y, dst_row)| {
        let src_row = &src[y * width..(y + 1) * width];
        let mut prefix = vec![[0f64; 4]; width + 1];
        for x in 0..width {
            for c in 0..4 {
                prefix[x + 1][c] = prefix[x][c] + src_row[x][c];
            }
        }
        for x in 0..width {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius + 1).min(width);
            let inv = 1.0 / (hi - lo) as f64;
            for c in 0..4 {
                dst_row[x][c] = (prefix[hi][c] - prefix[lo][c]) * inv;
            }
        }
    });

    // Vertical pass: parallelize over column strips for cache locality.
    let mut dst = vec![[0f64; 4]; count];
    let strip = 64usize;
    let n_strips = width.div_ceil(strip);
    let strips: Vec<(usize, usize, Vec<[f64; 4]>)> = (0..n_strips)
        .into_par_iter()
        .map(|s| {
            let x0 = s * strip;
            let x1 = (x0 + strip).min(width);
            let sw = x1 - x0;
            let mut prefix = vec![[0f64; 4]; (height + 1) * sw];
            for y in 0..height {
                let row_off = y * width + x0;
                let p_prev = y * sw;
                let p_cur = (y + 1) * sw;
                for lx in 0..sw {
                    for c in 0..4 {
                        prefix[p_cur + lx][c] = prefix[p_prev + lx][c] + tmp[row_off + lx][c];
                    }
                }
            }
            let mut out_strip = vec![[0f64; 4]; height * sw];
            for y in 0..height {
                let lo = y.saturating_sub(radius);
                let hi = (y + radius + 1).min(height);
                let inv = 1.0 / (hi - lo) as f64;
                let p_lo = lo * sw;
                let p_hi = hi * sw;
                let o_row = y * sw;
                for lx in 0..sw {
                    for c in 0..4 {
                        out_strip[o_row + lx][c] = (prefix[p_hi + lx][c] - prefix[p_lo + lx][c]) * inv;
                    }
                }
            }
            (x0, sw, out_strip)
        })
        .collect();

    for (x0, sw, out_strip) in strips {
        for y in 0..height {
            dst[y * width + x0..y * width + x0 + sw]
                .copy_from_slice(&out_strip[y * sw..(y + 1) * sw]);
        }
    }
    dst
}

/// Build a smooth defocus-only backward motion field and local motion spread
/// (std dev in px/frame) across defocused pixels without bleeding in-focus
/// occluder velocities into background bokeh.
fn compute_bokeh_motion(
    frame: &SequenceFrame,
    prev_cam: Option<&CameraRecord>,
    coc: &[f32],
    defocus: &[f32],
) -> (Vec<[f32; 2]>, Vec<f32>) {
    let [w, h] = frame.size;
    let width = w as usize;
    let height = h as usize;
    let count = width * height;

    let mut coc_sum = 0.0f64;
    let mut coc_n = 0u64;
    for i in 0..count {
        if defocus[i] > 0.25 {
            coc_sum += f64::from(coc[i]);
            coc_n += 1;
        }
    }
    let mean_coc = if coc_n > 0 { (coc_sum / coc_n as f64) as f32 } else { 4.0 };
    let radius = (mean_coc * 0.75).round().clamp(4.0, 16.0) as usize;

    let mut moments = vec![[0f64; 4]; count];
    moments
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            let row_off = y * width;
            for x in 0..width {
                let i = row_off + x;
                let d = defocus[i];
                if d <= 0. {
                    continue;
                }
                let mv = if frame.depth[i] < BACKGROUND_DEPTH_MIN && frame.surface[i] {
                    let m = frame.motion[i];
                    (m[0].is_finite() && m[1].is_finite()).then_some(m)
                } else if frame.depth[i] >= BACKGROUND_DEPTH_MIN {
                    prev_cam.and_then(|pc| {
                        reproject_sky(&frame.camera, pc, x as f32, y as f32)
                            .map(|[px, py]| [x as f32 - px, y as f32 - py])
                    })
                } else {
                    None
                };
                if let Some(m) = mv {
                    let wf = f64::from(d);
                    let mx = f64::from(m[0]);
                    let my = f64::from(m[1]);
                    row[x] = [wf, wf * mx, wf * my, wf * (mx * mx + my * my)];
                }
            }
        });

    // Two separable box-blur passes produce a C1-smooth triangular kernel with
    // no hard crease edges across defocused pinhole silhouettes.
    let pass1 = box_blur_moments(&moments, width, height, radius);
    let blurred = box_blur_moments(&pass1, width, height, radius);

    let mut bokeh_motion = vec![[f32::NAN, f32::NAN]; count];
    let mut bokeh_spread = vec![0f32; count];
    for i in 0..count {
        let [sw, smx, smy, sm2] = blurred[i];
        if sw > 1e-5 {
            let mx = smx / sw;
            let my = smy / sw;
            let var = (sm2 / sw - (mx * mx + my * my)).max(0.0);
            bokeh_motion[i] = [mx as f32, my as f32];
            bokeh_spread[i] = var.sqrt() as f32;
        } else {
            let m = frame.motion[i];
            if m[0].is_finite() && m[1].is_finite() {
                bokeh_motion[i] = m;
            }
        }
    }
    (bokeh_motion, bokeh_spread)
}

impl PreparedFrame {
    pub(crate) fn new(frame: SequenceFrame, prev_cam: Option<&CameraRecord>) -> Self {
        let [w, h] = frame.size;
        let width = w as usize;
        let height = h as usize;
        let count = width * height;
        let gain = frame.display_exposure_gain;

        let perceptual: Vec<[f32; 3]> = frame
            .color
            .par_iter()
            .map(|c| perceptual_expose([c[0], c[1], c[2]], gain))
            .collect();

        let defocus_coc = compute_effective_coc(&frame);
        let defocus = defocus_coc.as_ref().map(|coc| {
            let mut def: Vec<f32> = coc
                .par_iter()
                .map(|&c| smoothstep(0.5, 2.5, c))
                .collect();
            // Pixels within 2 px of a closer in-focus occluder (coc < 0.5 px,
            // depth jump > 5%) carry the occluder's pixel-filter anti-aliasing
            // fringe even when their pinhole depth hits the defocused background.
            // Keep them strictly gated (defocus = 0) so warping defocused
            // background pixels across time cannot pull an in-focus occluder's
            // anti-aliased edge into the bokeh as a detached ghost line.
            let mut occluder_border = vec![false; count];
            occluder_border
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(y, border_row)| {
                    let y0 = y.saturating_sub(2);
                    let y1 = (y + 2).min(height - 1);
                    for x in 0..width {
                        let i = y * width + x;
                        if def[i] <= 0. {
                            continue;
                        }
                        let zi = frame.depth[i];
                        if !zi.is_finite() || zi <= 0. {
                            continue;
                        }
                        let z_thresh = if zi >= BACKGROUND_DEPTH_MIN {
                            BACKGROUND_DEPTH_MIN
                        } else {
                            zi * 0.95
                        };
                        let x0 = x.saturating_sub(2);
                        let x1 = (x + 2).min(width - 1);
                        'nbr: for ny in y0..=y1 {
                            let row_off = ny * width;
                            for nx in x0..=x1 {
                                let ni = row_off + nx;
                                if coc[ni] < 0.5 && frame.surface[ni] {
                                    let zn = frame.depth[ni];
                                    if zn.is_finite() && zn > 0. && zn < z_thresh {
                                        border_row[x] = true;
                                        break 'nbr;
                                    }
                                }
                            }
                        }
                    }
                });
            for i in 0..count {
                if occluder_border[i] {
                    def[i] = 0.0;
                }
            }
            def
        });
        let (bokeh_motion, bokeh_motion_spread) =
            if let (Some(coc), Some(def)) = (defocus_coc.as_deref(), defocus.as_deref()) {
                let (m, s) = compute_bokeh_motion(&frame, prev_cam, coc, def);
                (Some(m), Some(s))
            } else {
                (None, None)
            };

        let mut patch_mean = vec![[0.; 3]; count];
        let mut motion_grad = vec![0f32; count];
        let defocus_slice = defocus.as_deref();

        // Precompute fast guide-aware 3x3 patch mean in perceptual space and local motion shear.
        // For defocused pixels, blend smoothly to an unguided bokeh 3x3 mean (stopping only at
        // sharp in-focus silhouettes) so pinhole ID/depth edges never imprint into patch means.
        patch_mean
            .par_chunks_mut(width)
            .zip(motion_grad.par_chunks_mut(width))
            .enumerate()
            .for_each(|(y, (mean_row, grad_row))| {
                let y_i = y as isize;
                let h_i = height as isize;
                let w_i = width as isize;
                let y0 = (y_i - 1).max(0) as usize;
                let y1 = (y_i + 1).min(h_i - 1) as usize;

                for x in 0..width {
                    let i = y * width + x;
                    let m0 = frame.motion[i];
                    if m0[0].is_finite() && m0[1].is_finite() {
                        let mut max_g = 0f32;
                        for (ox, oy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                            let nx = x as isize + ox;
                            let ny = y_i + oy;
                            if nx >= 0 && nx < w_i && ny >= 0 && ny < h_i {
                                let ni = ny as usize * width + nx as usize;
                                let mn = frame.motion[ni];
                                if mn[0].is_finite() && mn[1].is_finite() {
                                    let dx = mn[0] - m0[0];
                                    let dy = mn[1] - m0[1];
                                    max_g = max_g.max((dx * dx + dy * dy).sqrt());
                                }
                            }
                        }
                        grad_row[x] = max_g;
                    }

                    let def0 = defocus_slice.map_or(0.0, |v| v[i]);
                    let x0 = (x as isize - 1).max(0) as usize;
                    let x1 = (x as isize + 1).min(w_i - 1) as usize;

                    let bokeh_mu = if def0 > 0. {
                        let def_arr = defocus_slice.unwrap();
                        let mut bsum = [0f32; 3];
                        let mut bn = 0u32;
                        for ny in y0..=y1 {
                            let row_off = ny * width;
                            for nx in x0..=x1 {
                                let ni = row_off + nx;
                                if ni != i && def_arr[ni] < 0.25 {
                                    continue;
                                }
                                let val = perceptual[ni];
                                bsum[0] += val[0];
                                bsum[1] += val[1];
                                bsum[2] += val[2];
                                bn += 1;
                            }
                        }
                        let inv_bn = 1. / bn.max(1) as f32;
                        [bsum[0] * inv_bn, bsum[1] * inv_bn, bsum[2] * inv_bn]
                    } else {
                        [0.; 3]
                    };

                    if def0 >= 1.0 {
                        mean_row[x] = bokeh_mu;
                        continue;
                    }

                    let surf0 = frame.surface[i];
                    let id0 = frame.ids[i];
                    let d0 = frame.depth[i];
                    let d0_bg = d0 >= BACKGROUND_DEPTH_MIN;
                    let n0 = if surf0 { normalize3(frame.normal[i]) } else { None };
                    let a0 = frame.albedo[i];

                    let mut sum = [0f32; 3];
                    let mut n = 0u32;

                    for ny in y0..=y1 {
                        let row_off = ny * width;
                        for nx in x0..=x1 {
                            let ni = row_off + nx;
                            if ni != i {
                                if frame.surface[ni] != surf0 || frame.ids[ni] != id0 {
                                    continue;
                                }
                                if surf0 {
                                    let dn = frame.depth[ni];
                                    let dn_bg = dn >= BACKGROUND_DEPTH_MIN;
                                    if d0_bg != dn_bg {
                                        continue;
                                    }
                                    if !d0_bg && (dn - d0).abs() > 0.05 * d0.max(0.1) + 0.02 {
                                        continue;
                                    }
                                    match (n0, normalize3(frame.normal[ni])) {
                                        (Some(u), Some(v)) if dot3(u, v) < 0.85 => continue,
                                        (Some(_), None) | (None, Some(_)) => continue,
                                        _ => {}
                                    }
                                    if albedo_relative_diff(a0, frame.albedo[ni]) > 0.30 {
                                        continue;
                                    }
                                }
                            }
                            let val = perceptual[ni];
                            sum[0] += val[0];
                            sum[1] += val[1];
                            sum[2] += val[2];
                            n += 1;
                        }
                    }

                    let inv_n = 1. / n.max(1) as f32;
                    let guided_mu = [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n];
                    mean_row[x] = if def0 > 0. {
                        [
                            guided_mu[0] * (1. - def0) + bokeh_mu[0] * def0,
                            guided_mu[1] * (1. - def0) + bokeh_mu[1] * def0,
                            guided_mu[2] * (1. - def0) + bokeh_mu[2] * def0,
                        ]
                    } else {
                        guided_mu
                    };
                }
            });

        Self {
            frame,
            perceptual,
            patch_mean,
            motion_grad,
            defocus_coc,
            defocus,
            bokeh_motion,
            bokeh_motion_spread,
        }
    }
}

impl ForwardFlow {
    /// Build approximate forward flow `f -> f+1` by depth-buffered scattering of
    /// `next.motion` (`current_px - previous_px`), keeping the nearest surface.
    fn invert(next: &SequenceFrame) -> Self {
        let [w, h] = next.size;
        let width = w as usize;
        let height = h as usize;
        let count = width * height;
        let mut vectors = vec![[f32::NAN, f32::NAN]; count];
        let mut best_depth = vec![f32::INFINITY; count];

        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let i = row + x;
                if !next.surface[i] {
                    continue;
                }
                let m = next.motion[i];
                if !m[0].is_finite() || !m[1].is_finite() {
                    continue;
                }
                let d = next.depth[i];
                let d_key = if d.is_finite() { d } else { BACKGROUND_DEPTH_MIN };
                let ux = x as f32 - m[0];
                let uy = y as f32 - m[1];
                let x0 = ux.floor() as isize;
                let y0 = uy.floor() as isize;
                for dy in 0..=1isize {
                    let py = y0 + dy;
                    if py < 0 || py >= height as isize {
                        continue;
                    }
                    let dst_row = py as usize * width;
                    for dx in 0..=1isize {
                        let px = x0 + dx;
                        if px < 0 || px >= width as isize {
                            continue;
                        }
                        let dst = dst_row + px as usize;
                        if d_key < best_depth[dst] {
                            best_depth[dst] = d_key;
                            vectors[dst] = m;
                        }
                    }
                }
            }
        }
        Self { size: next.size, vectors }
    }

    #[inline]
    fn sample_nearest(&self, x: f32, y: f32) -> Option<[f32; 2]> {
        let [w, h] = self.size;
        let ix = x.round() as isize;
        let iy = y.round() as isize;
        if ix < 0 || iy < 0 || ix >= w as isize || iy >= h as isize {
            return None;
        }
        let v = self.vectors[iy as usize * w as usize + ix as usize];
        (v[0].is_finite() && v[1].is_finite()).then_some(v)
    }
}

/// Sample backward motion vector at continuous coordinate `(x, y)`, preferring
/// taps matching `expected_id` so object silhouettes do not bleed velocities.
#[inline]
fn sample_motion(frame: &SequenceFrame, x: f32, y: f32, expected_id: u16) -> Option<[f32; 2]> {
    let [w, h] = frame.size;
    if !x.is_finite() || !y.is_finite() || x < 0. || y < 0. || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return None;
    }
    let width = w as usize;
    let x0 = (x.floor() as usize).min(width - 1);
    let y0 = (y.floor() as usize).min(h as usize - 1);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(h as usize - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let taps = [
        (y0 * width + x0, (1. - fx) * (1. - fy)),
        (y0 * width + x1, fx * (1. - fy)),
        (y1 * width + x0, (1. - fx) * fy),
        (y1 * width + x1, fx * fy),
    ];
    let mut sum = [0f32; 2];
    let mut w_sum = 0f32;
    for (idx, tw) in taps {
        if tw <= 0. || !frame.surface[idx] {
            continue;
        }
        if expected_id != 0 && frame.ids[idx] != expected_id {
            continue;
        }
        let m = frame.motion[idx];
        if m[0].is_finite() && m[1].is_finite() {
            sum[0] += m[0] * tw;
            sum[1] += m[1] * tw;
            w_sum += tw;
        }
    }
    if w_sum > 1e-4 {
        return Some([sum[0] / w_sum, sum[1] / w_sum]);
    }
    let ix = (x.round() as usize).min(width - 1);
    let iy = (y.round() as usize).min(h as usize - 1);
    let m = frame.motion[iy * width + ix];
    (m[0].is_finite() && m[1].is_finite()).then_some(m)
}

/// Sample the defocus-smoothed backward motion field bilinearly at `(x, y)`
/// without pinhole object-ID filtering.
#[inline]
fn sample_bokeh_motion(pf: &PreparedFrame, x: f32, y: f32) -> Option<[f32; 2]> {
    let field = pf.bokeh_motion.as_deref()?;
    let defocus = pf.defocus.as_deref()?;
    let [w, h] = pf.frame.size;
    if !x.is_finite() || !y.is_finite() || x < 0. || y < 0. || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return None;
    }
    let width = w as usize;
    let x0 = (x.floor() as usize).min(width - 1);
    let y0 = (y.floor() as usize).min(h as usize - 1);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(h as usize - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let taps = [
        (y0 * width + x0, (1. - fx) * (1. - fy)),
        (y0 * width + x1, fx * (1. - fy)),
        (y1 * width + x0, (1. - fx) * fy),
        (y1 * width + x1, fx * fy),
    ];
    let mut sum = [0f32; 2];
    let mut w_sum = 0f32;
    for (idx, tw) in taps {
        if tw <= 0. || defocus[idx] <= 0. {
            continue;
        }
        let m = field[idx];
        if m[0].is_finite() && m[1].is_finite() {
            sum[0] += m[0] * tw;
            sum[1] += m[1] * tw;
            w_sum += tw;
        }
    }
    if w_sum > 1e-4 {
        return Some([sum[0] / w_sum, sum[1] / w_sum]);
    }
    let ix = (x.round() as usize).min(width - 1);
    let iy = (y.round() as usize).min(h as usize - 1);
    let m = field[iy * width + ix];
    (m[0].is_finite() && m[1].is_finite()).then_some(m)
}

/// Sample backward motion for a temporal step, blending smoothly from ID-aware
/// pinhole motion (in-focus) to defocus-smoothed motion (bokeh).
#[inline]
fn sample_step_motion(pf: &PreparedFrame, x: f32, y: f32, expected_id: u16, defocus: f32) -> Option<[f32; 2]> {
    if defocus <= 0. {
        return sample_motion(&pf.frame, x, y, expected_id);
    }
    if defocus >= 1. {
        return sample_bokeh_motion(pf, x, y).or_else(|| sample_motion(&pf.frame, x, y, expected_id));
    }
    match (
        sample_motion(&pf.frame, x, y, expected_id),
        sample_bokeh_motion(pf, x, y),
    ) {
        (Some(p), Some(b)) => Some([
            p[0] * (1. - defocus) + b[0] * defocus,
            p[1] * (1. - defocus) + b[1] * defocus,
        ]),
        (Some(p), None) => Some(p),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

impl SequenceWindow {
    pub(crate) fn new(radius: usize) -> Self {
        let cap = radius * 2 + 1;
        Self {
            radius,
            frames: VecDeque::with_capacity(cap),
            forward_flows: VecDeque::with_capacity(cap),
        }
    }

    pub(crate) fn radius(&self) -> usize {
        self.radius
    }

    pub(crate) fn len(&self) -> usize {
        self.frames.len()
    }

    pub(crate) fn frame(&self, index: usize) -> &SequenceFrame {
        &self.frames[index].frame
    }

    /// Add the next rendered frame to the back of the sliding window, computing
    /// its perceptual patch statistics and forward-flow inversion once.
    pub(crate) fn push(&mut self, frame: SequenceFrame) {
        let prev_cam = self.frames.back().map(|p| p.frame.camera);
        if !self.frames.is_empty() {
            let flow = ForwardFlow::invert(&frame);
            self.forward_flows.push_back(flow);
        }
        self.frames.push_back(PreparedFrame::new(frame, prev_cam.as_ref()));
    }

    /// Discard the oldest frame from the front of the window.
    pub(crate) fn pop_front(&mut self) -> Option<SequenceFrame> {
        let removed = self.frames.pop_front().map(|p| p.frame);
        if removed.is_some() && !self.forward_flows.is_empty() {
            self.forward_flows.pop_front();
        }
        removed
    }

    /// Temporally align, reject unreliable neighbours, and accumulate scene-linear
    /// OIDN-denoised beauty for `self.frames[center]` using all frames currently
    /// in the window within `center - radius ..= center + radius`.
    pub(crate) fn accumulate(&self, center: usize, shutter: f32) -> (Vec<[f32; 4]>, AccumulateStats) {
        let started = std::time::Instant::now();
        let cur = &self.frames[center];
        let [w, h] = cur.frame.size;
        let width = w as usize;
        let height = h as usize;
        let count = width * height;

        if self.frames.len() <= 1 || count == 0 {
            return (
                cur.frame.color.clone(),
                AccumulateStats {
                    mean_neighbor_weight: 0.,
                    fallback_fraction: 1.,
                    temporal_ms: started.elapsed().as_secs_f64() * 1000.,
                },
            );
        }

        let prev_cam = (center > 0).then(|| &self.frames[center - 1].frame.camera);
        let max_back = center.min(self.radius);
        let max_fwd = (self.frames.len() - 1 - center).min(self.radius);
        let has_shutter = shutter > 0.;
        let speed_soft_start = if has_shutter { 12.0f32 } else { 24.0f32 };
        let speed_hard_end = if has_shutter { 32.0f32 } else { 48.0f32 };

        let mut out = vec![[0f32; 4]; count];

        let row_stats: Vec<(u64, u64, f64)> = out
            .par_chunks_mut(width)
            .enumerate()
            .map(|(y, out_row)| {
                let mut total_px = 0u64;
                let mut fallback_px = 0u64;
                let mut weight_total = 0.0f64;

                for x in 0..width {
                    let i = y * width + x;
                    let c0 = cur.frame.color[i];
                    total_px += 1;

                    let p0 = cur.perceptual[i];
                    let mu0 = cur.patch_mean[i];
                    let defocus0 = cur.defocus.as_deref().map_or(0.0, |v| v[i]);
                    let coc0 = cur.defocus_coc.as_deref().map_or(0.0, |v| v[i]);
                    let spread0 = cur.bokeh_motion_spread.as_deref().map_or(0.0, |v| v[i]);

                    // Non-surface pixels (distant sky / empty volumetric background):
                    // reproject strictly by camera rotation and accept only matching
                    // non-surface background taps that pass perceptual gating so
                    // flying sparks and moving flames are never smeared.
                    if !cur.frame.surface[i] {
                        let mut sum = [c0[0], c0[1], c0[2]];
                        let mut w_sum = 1.0f32;
                        let mut accepted_weight = 0.0f32;

                        let lo = center.saturating_sub(self.radius);
                        let hi = (center + self.radius).min(self.frames.len() - 1);
                        for n_idx in lo..=hi {
                            if n_idx == center {
                                continue;
                            }
                            let dt = n_idx.abs_diff(center);
                            let nbr = &self.frames[n_idx];
                            let Some([qx, qy]) =
                                reproject_sky(&cur.frame.camera, &nbr.frame.camera, x as f32, y as f32)
                            else {
                                continue;
                            };
                            let x0 = (qx.floor() as usize).min(width - 1);
                            let y0 = (qy.floor() as usize).min(height - 1);
                            let x1 = (x0 + 1).min(width - 1);
                            let y1 = (y0 + 1).min(height - 1);
                            let fx = qx - x0 as f32;
                            let fy = qy - y0 as f32;
                            let taps = [
                                (y0 * width + x0, (1. - fx) * (1. - fy)),
                                (y0 * width + x1, fx * (1. - fy)),
                                (y1 * width + x0, (1. - fx) * fy),
                                (y1 * width + x1, fx * fy),
                            ];
                            let mut valid_tw = 0f32;
                            let mut c_s = [0f32; 3];
                            let mut p_s = [0f32; 3];
                            let mut mu_s = [0f32; 3];
                            for (ti, tw) in taps {
                                if tw <= 0. || nbr.frame.surface[ti] || (defocus0 < 0.5 && nbr.frame.ids[ti] != 0) {
                                    continue;
                                }
                                let ct = nbr.frame.color[ti];
                                if !ct[0].is_finite() || !ct[1].is_finite() || !ct[2].is_finite() {
                                    continue;
                                }
                                valid_tw += tw;
                                for c in 0..3 {
                                    c_s[c] += ct[c] * tw;
                                    p_s[c] += nbr.perceptual[ti][c] * tw;
                                    mu_s[c] += nbr.patch_mean[ti][c] * tw;
                                }
                            }
                            if valid_tw <= 1e-4 {
                                continue;
                            }
                            let inv_tw = 1. / valid_tw;
                            for c in 0..3 {
                                c_s[c] *= inv_tw;
                                p_s[c] *= inv_tw;
                                mu_s[c] *= inv_tw;
                            }
                            let Some(w_photo) = photometric_weight(p0, p_s, mu0, mu_s) else {
                                continue;
                            };
                            let w = temporal_base_weight(dt) * w_photo;
                            if w <= 1e-4 {
                                continue;
                            }
                            for c in 0..3 {
                                sum[c] += w * c_s[c];
                            }
                            w_sum += w;
                            accepted_weight += w;
                        }

                        if accepted_weight <= 1e-4 {
                            fallback_px += 1;
                            out_row[x] = c0;
                        } else {
                            weight_total += accepted_weight as f64;
                            let inv_w = 1. / w_sum;
                            out_row[x] = [sum[0] * inv_w, sum[1] * inv_w, sum[2] * inv_w, c0[3]];
                        }
                        continue;
                    }

                    let id0 = cur.frame.ids[i];
                    let d0 = cur.frame.depth[i];
                    let d0_bg = d0 >= BACKGROUND_DEPTH_MIN;
                    let n0 = normalize3(cur.frame.normal[i]);
                    let a0 = cur.frame.albedo[i];
                    let m0 = cur.frame.motion[i];
                    let grad0 = cur.motion_grad[i];

                    // Motion-blur halo around fast-moving silhouettes: fall back to
                    // single-frame OIDN on strong velocity discontinuities under shutter.
                    // Defocused pixels use smooth bokeh motion + parallax damping instead
                    // of a 1-pixel pinhole motion-gradient cutoff.
                    if has_shutter && defocus0 < 0.5 && grad0 > 4.0 {
                        out_row[x] = c0;
                        fallback_px += 1;
                        continue;
                    }

                    // Determine if this pixel belongs to static world geometry under camera
                    // motion by checking whether observed motion matches rigid camera reprojection.
                    let world0 = if defocus0 < 1.0 && id0 != 0 {
                        unproject_world(&cur.frame.camera, x as f32, y as f32, d0)
                    } else {
                        None
                    };
                    let static_world = world0.and_then(|wp| {
                        let pc = prev_cam?;
                        if !m0[0].is_finite() || !m0[1].is_finite() {
                            return None;
                        }
                        let proj_prev = project_world(pc, wp)?;
                        let cam_motion_x = x as f32 - proj_prev[0];
                        let cam_motion_y = y as f32 - proj_prev[1];
                        let err = ((cam_motion_x - m0[0]).powi(2) + (cam_motion_y - m0[1]).powi(2)).sqrt();
                        (err < 1.5).then_some(wp)
                    });

                    let mut sum = [c0[0], c0[1], c0[2]];
                    let mut w_sum = 1.0f32;
                    let mut accepted_weight = 0.0f32;

                    let mut try_neighbor = |neighbor_idx: usize, dt: usize, qx: f32, qy: f32, step_speed: f32| -> bool {
                        let nbr = &self.frames[neighbor_idx];

                        if defocus0 == 0. && id0 == 0 && d0_bg && !cameras_match(&cur.frame.camera, &nbr.frame.camera) {
                            return false;
                        }

                        if step_speed >= speed_hard_end {
                            return false;
                        }
                        let w_motion = 1. - smoothstep(speed_soft_start, speed_hard_end, step_speed);
                        if w_motion <= 1e-4 {
                            return false;
                        }

                        let expected_depth = static_world
                            .and_then(|wp| project_world(&nbr.frame.camera, wp))
                            .map(|p| p[2]);

                        let x0 = (qx.floor() as usize).min(width - 1);
                        let y0 = (qy.floor() as usize).min(height - 1);
                        let x1 = (x0 + 1).min(width - 1);
                        let y1 = (y0 + 1).min(height - 1);
                        let fx = qx - x0 as f32;
                        let fy = qy - y0 as f32;
                        let taps = [
                            (y0 * width + x0, (1. - fx) * (1. - fy)),
                            (y0 * width + x1, fx * (1. - fy)),
                            (y1 * width + x0, (1. - fx) * fy),
                            (y1 * width + x1, fx * fy),
                        ];

                        let mut valid_tw = 0f32;
                        let mut c_s = [0f32; 3];
                        let mut a_s = [0f32; 3];
                        let mut p_s = [0f32; 3];
                        let mut mu_s = [0f32; 3];
                        let mut cos_n_sum = 0f32;
                        let mut pair_defocus_sum = 0f32;
                        let mut spread_max = spread0;

                        for (ti, tw) in taps {
                            if tw <= 0. {
                                continue;
                            }
                            let ct = nbr.frame.color[ti];
                            if !ct[0].is_finite() || !ct[1].is_finite() || !ct[2].is_finite() {
                                continue;
                            }
                            let defocus_t = nbr.defocus.as_deref().map_or(0.0, |v| v[ti]);
                            // Both pixels must be defocused to relax pinhole silhouette gating;
                            // any boundary touching an in-focus surface stays strictly gated so
                            // sharp foreground silhouettes (e.g. hero candles) never bleed.
                            let pair_defocus = defocus0.min(defocus_t);
                            if pair_defocus > 0. {
                                if let Some(s_arr) = nbr.bokeh_motion_spread.as_deref() {
                                    spread_max = spread_max.max(s_arr[ti]);
                                }
                            }

                            let (tap_w, cos_n) = if pair_defocus >= 1.0 {
                                (tw, 1.0f32)
                            } else {
                                let mut geo_ok = nbr.frame.surface[ti] && nbr.frame.ids[ti] == id0;
                                if geo_ok {
                                    let ds = nbr.frame.depth[ti];
                                    let ds_bg = ds >= BACKGROUND_DEPTH_MIN;
                                    if d0_bg != ds_bg {
                                        geo_ok = false;
                                    } else if !d0_bg {
                                        if let Some(exp_d) = expected_depth {
                                            if (ds - exp_d).abs() > 0.03 * exp_d.max(0.1) + 0.02 {
                                                geo_ok = false;
                                            }
                                        } else if (ds - d0).abs() > 0.08 * d0.max(0.1) + 0.05 {
                                            geo_ok = false;
                                        }
                                    }
                                }
                                let cos_n_strict = match (n0, normalize3(nbr.frame.normal[ti])) {
                                    (Some(u), Some(v)) => {
                                        let d = dot3(u, v);
                                        if d < 0.85 {
                                            geo_ok = false;
                                        }
                                        d.clamp(0., 1.)
                                    }
                                    (None, None) => 1.0,
                                    _ => {
                                        geo_ok = false;
                                        0.0
                                    }
                                };
                                let at = nbr.frame.albedo[ti];
                                if albedo_relative_diff(a0, at) > 0.35 {
                                    geo_ok = false;
                                }
                                if !geo_ok {
                                    if pair_defocus <= 0. {
                                        continue;
                                    }
                                    (tw * pair_defocus, 1.0)
                                } else {
                                    (tw, cos_n_strict * (1. - pair_defocus) + pair_defocus)
                                }
                            };

                            let at = nbr.frame.albedo[ti];
                            valid_tw += tap_w;
                            cos_n_sum += cos_n * tap_w;
                            pair_defocus_sum += pair_defocus * tap_w;
                            for c in 0..3 {
                                c_s[c] += ct[c] * tap_w;
                                a_s[c] += at[c] * tap_w;
                                p_s[c] += nbr.perceptual[ti][c] * tap_w;
                                mu_s[c] += nbr.patch_mean[ti][c] * tap_w;
                            }
                        }

                        if valid_tw <= 1e-4 {
                            return false;
                        }
                        let inv_tw = 1. / valid_tw;
                        let cos_n = (cos_n_sum * inv_tw).clamp(0., 1.);
                        let pair_def = (pair_defocus_sum * inv_tw).clamp(0., 1.);
                        for c in 0..3 {
                            c_s[c] *= inv_tw;
                            a_s[c] *= inv_tw;
                            p_s[c] *= inv_tw;
                            mu_s[c] *= inv_tw;
                        }

                        let w_normal_strict = smoothstep(0.85, 0.98, cos_n);
                        let w_normal = w_normal_strict * (1. - pair_def) + pair_def;
                        let a_diff = albedo_relative_diff(a0, a_s);
                        let w_albedo_strict = (-(a_diff / 0.18).powi(2)).exp();
                        let w_albedo = w_albedo_strict * (1. - pair_def) + pair_def;
                        let Some(w_photo) = photometric_weight(p0, p_s, mu0, mu_s) else {
                            return false;
                        };
                        let w_parallax = if pair_def > 0. {
                            let rel_spread = spread_max * (dt as f32) / coc0.max(1.0);
                            let full = (1. - smoothstep(0.35, 1.0, rel_spread))
                                * (1. - smoothstep(2.0, 6.0, spread_max));
                            (1. - pair_def) + pair_def * full
                        } else {
                            1.0
                        };

                        let w = temporal_base_weight(dt) * w_motion * w_normal * w_albedo * w_photo * w_parallax;
                        if w <= 1e-4 {
                            return false;
                        }

                        // Albedo demodulation / remodulation preserves crisp frame-t textures
                        // across subpixel camera motion while temporally filtering lighting.
                        // Disable it in defocused bokeh where beauty integrates multiple depths
                        // and lighting conditions across the aperture disk.
                        let demod_scale = 1. - pair_def;
                        for c in 0..3 {
                            let sample = if demod_scale > 0. && c_s[c] >= 0. && a0[c] > 0.05 && a_s[c] > 0.05 {
                                let ratio = (a0[c] / a_s[c]).clamp(0.5, 2.0);
                                let blend = smoothstep(0.05, 0.12, a0[c].min(a_s[c])) * demod_scale;
                                c_s[c] * (1. - blend + blend * ratio)
                            } else {
                                c_s[c]
                            };
                            sum[c] += w * sample;
                        }
                        w_sum += w;
                        accepted_weight += w;
                        true
                    };

                    // Chain backward: t -> t-1 -> ... -> t-k.
                    {
                        let mut qx = x as f32;
                        let mut qy = y as f32;
                        for dt in 1..=max_back {
                            let from_idx = center + 1 - dt;
                            let to_idx = center - dt;
                            let Some(mv) = sample_step_motion(&self.frames[from_idx], qx, qy, id0, defocus0) else {
                                break;
                            };
                            let nx = qx - mv[0];
                            let ny = qy - mv[1];
                            if nx < 0. || ny < 0. || nx > (w - 1) as f32 || ny > (h - 1) as f32 {
                                break;
                            }
                            let step_speed = (mv[0] * mv[0] + mv[1] * mv[1]).sqrt();
                            if defocus0 < 0.5 {
                                if let Some(fwd) = self.forward_flows[to_idx].sample_nearest(nx, ny) {
                                    let err_x = (nx + fwd[0]) - qx;
                                    let err_y = (ny + fwd[1]) - qy;
                                    let fb_err = (err_x * err_x + err_y * err_y).sqrt();
                                    if fb_err > 1.5 + 0.05 * step_speed {
                                        break;
                                    }
                                }
                            }
                            if !try_neighbor(to_idx, dt, nx, ny, step_speed) {
                                break;
                            }
                            qx = nx;
                            qy = ny;
                        }
                    }

                    // Chain forward: t -> t+1 -> ... -> t+k.
                    {
                        let mut qx = x as f32;
                        let mut qy = y as f32;
                        for dt in 1..=max_fwd {
                            let from_idx = center + dt - 1;
                            let to_idx = center + dt;
                            let init = if defocus0 < 0.5 {
                                self.forward_flows[from_idx]
                                    .sample_nearest(qx, qy)
                                    .or_else(|| {
                                        (from_idx > 0)
                                            .then(|| sample_motion(&self.frames[from_idx].frame, qx, qy, id0))
                                            .flatten()
                                    })
                            } else {
                                sample_step_motion(&self.frames[to_idx], qx, qy, id0, defocus0)
                                    .or_else(|| sample_step_motion(&self.frames[from_idx], qx, qy, id0, defocus0))
                            };
                            let Some(v0) = init else {
                                break;
                            };
                            let mut nx = qx + v0[0];
                            let mut ny = qy + v0[1];
                            let mut valid_step = false;
                            let mut last_mv = v0;
                            for _ in 0..2 {
                                let Some(mv) = sample_step_motion(&self.frames[to_idx], nx, ny, id0, defocus0) else {
                                    valid_step = false;
                                    break;
                                };
                                last_mv = mv;
                                nx = qx + mv[0];
                                ny = qy + mv[1];
                                valid_step = true;
                            }
                            if !valid_step
                                || nx < 0.
                                || ny < 0.
                                || nx > (w - 1) as f32
                                || ny > (h - 1) as f32
                            {
                                break;
                            }
                            let Some(verify_mv) = sample_step_motion(&self.frames[to_idx], nx, ny, id0, defocus0) else {
                                break;
                            };
                            let step_speed = (last_mv[0] * last_mv[0] + last_mv[1] * last_mv[1]).sqrt();
                            let err_x = (nx - verify_mv[0]) - qx;
                            let err_y = (ny - verify_mv[1]) - qy;
                            let fb_err = (err_x * err_x + err_y * err_y).sqrt();
                            if fb_err > 1.5 + 0.05 * step_speed {
                                break;
                            }
                            if !try_neighbor(to_idx, dt, nx, ny, step_speed) {
                                break;
                            }
                            qx = nx;
                            qy = ny;
                        }
                    }

                    if accepted_weight <= 1e-4 {
                        fallback_px += 1;
                        out_row[x] = c0;
                    } else {
                        weight_total += accepted_weight as f64;
                        let inv_w = 1. / w_sum;
                        out_row[x] = [sum[0] * inv_w, sum[1] * inv_w, sum[2] * inv_w, c0[3]];
                    }
                }

                (total_px, fallback_px, weight_total)
            })
            .collect();

        let (mut total_px, mut total_fallback, mut total_weight) = (0u64, 0u64, 0.0f64);
        for (t, f, wt) in row_stats {
            total_px += t;
            total_fallback += f;
            total_weight += wt;
        }
        let denom = total_px.max(1) as f64;
        (
            out,
            AccumulateStats {
                mean_neighbor_weight: total_weight / denom,
                fallback_fraction: total_fallback as f64 / denom,
                temporal_ms: started.elapsed().as_secs_f64() * 1000.,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat4, Vec3};

    fn test_camera(tx: f32) -> CameraRecord {
        let view = Mat4::look_at_rh(Vec3::new(tx, 0., 5.), Vec3::new(tx, 0., 0.), Vec3::Y);
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_3, 1.0, 0.1, 100.);
        CameraRecord::new(view, proj, [32, 32], None, 100.)
    }

    fn constant_frame(w: u32, h: u32, rgb: [f32; 3], depth: f32, id: u16, motion: [f32; 2]) -> SequenceFrame {
        let count = w as usize * h as usize;
        SequenceFrame {
            size: [w, h],
            color: vec![[rgb[0], rgb[1], rgb[2], 1.]; count],
            albedo: vec![[0.5, 0.5, 0.5]; count],
            normal: vec![[0., 0., 1.]; count],
            surface: vec![true; count],
            depth: vec![depth; count],
            motion: vec![motion; count],
            ids: vec![id; count],
            camera: test_camera(0.),
            lens_aperture_radius: 0.,
            lens_focus_distance: 0.,
            lens_aperture_ratio: 1.,
            sample_count: 1,
            display_exposure_gain: 1.,
        }
    }

    fn lcg_noise(seed: u64, n: usize, amp: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
                u * amp
            })
            .collect()
    }

    #[test]
    fn static_shimmer_sequence_reduces_variance_and_preserves_mean() {
        let (w, h) = (32, 32);
        let count = w as usize * h as usize;
        let truth = 0.4f32;
        let mut win = SequenceWindow::new(2);
        let mut raw_var_sum = 0.0f64;
        for f in 0..5 {
            let mut frame = constant_frame(w, h, [truth; 3], 5., 1, [0., 0.]);
            // Realistic post-OIDN residual shimmer (~8-10 display codes peak-to-peak).
            let noise = lcg_noise(f as u64 + 17, count, 0.045);
            for i in 0..count {
                let v = (truth + noise[i]).max(0.);
                frame.color[i] = [v, v, v, 1.];
            }
            if f == 2 {
                raw_var_sum = frame.color.iter().map(|c| f64::from(c[0] - truth).powi(2)).sum::<f64>() / count as f64;
            }
            win.push(frame);
        }
        let (acc, stats) = win.accumulate(2, 0.);
        let acc_var = acc.iter().map(|c| f64::from(c[0] - truth).powi(2)).sum::<f64>() / count as f64;
        let mean = acc.iter().map(|c| f64::from(c[0])).sum::<f64>() / count as f64;
        assert!(stats.mean_neighbor_weight > 2.0, "expected strong acceptance: {stats:?}");
        assert!(stats.fallback_fraction < 0.05, "expected low fallback: {stats:?}");
        assert!(acc_var < raw_var_sum * 0.35, "variance should drop >3x: raw={raw_var_sum} acc={acc_var}");
        assert!((mean - f64::from(truth)).abs() < 0.005, "mean energy drifted: {mean}");
    }

    #[test]
    fn moving_ember_spike_is_preserved_without_ghosting() {
        let (w, h) = (32, 32);
        let bg = 0.02f32;
        let ember = 10.0f32;
        let mut win = SequenceWindow::new(2);
        for f in 0..5 {
            let mut frame = constant_frame(w, h, [bg; 3], 5., 1, [0., 0.]);
            let ex = 8 + f * 4;
            let ey = 16;
            for dy in 0..2 {
                for dx in 0..2 {
                    let i = (ey + dy) * w as usize + (ex + dx);
                    frame.color[i] = [ember, ember * 0.5, 0.2, 1.];
                }
            }
            win.push(frame);
        }
        let (acc, _stats) = win.accumulate(2, 0.);
        let ember_px = acc[16 * w as usize + 16];
        assert!(ember_px[0] > ember * 0.99, "ember was smeared/dimmed: {ember_px:?}");
        let ghost_prev = acc[16 * w as usize + 12];
        let ghost_next = acc[16 * w as usize + 20];
        assert!(ghost_prev[0] < bg * 1.1, "backward ember ghost: {ghost_prev:?}");
        assert!(ghost_next[0] < bg * 1.1, "forward ember ghost: {ghost_next:?}");
    }

    #[test]
    fn changing_firelight_and_bounce_flash_are_preserved_not_averaged() {
        let (w, h) = (32, 32);
        // Test subtle green bounce flash (e.g. +20 display codes on green channel) on static wall.
        let greens = [0.12f32, 0.12, 0.28, 0.12, 0.12];
        let mut win = SequenceWindow::new(2);
        for &g in &greens {
            win.push(constant_frame(w, h, [0.12, g, 0.12], 5., 1, [0., 0.]));
        }
        let (acc, stats) = win.accumulate(2, 0.);
        let mid = acc[16 * w as usize + 16];
        assert!(mid[1] > 0.275, "bounce flash was smeared: {mid:?}");
        assert!(stats.fallback_fraction > 0.95, "expected rejection of bounce flash: {stats:?}");
    }

    #[test]
    fn depth_normal_and_object_id_mismatches_reject_and_fall_back() {
        let (w, h) = (32, 32);
        let mut win = SequenceWindow::new(2);
        for f in 0..5 {
            let mut frame = constant_frame(w, h, [0.5; 3], 5., 1, [0., 0.]);
            if f != 2 {
                frame.ids[10 * 32 + 10] = 2;
                frame.color[10 * 32 + 10] = [0.55, 0.55, 0.55, 1.];
                frame.depth[10 * 32 + 14] = 12.;
                frame.color[10 * 32 + 14] = [0.55, 0.55, 0.55, 1.];
                frame.normal[10 * 32 + 18] = [0., 1., 0.];
                frame.color[10 * 32 + 18] = [0.55, 0.55, 0.55, 1.];
            }
            win.push(frame);
        }
        let (acc, _stats) = win.accumulate(2, 0.);
        for x in [10usize, 14, 18] {
            let px = acc[10 * 32 + x];
            assert!((px[0] - 0.5).abs() < 1e-4, "mismatch at x={x} leaked: {px:?}");
        }
    }

    #[test]
    fn moving_texture_tracks_motion_vectors_and_reduces_noise() {
        let (w, h) = (32, 32);
        let count = w as usize * h as usize;
        let mut win = SequenceWindow::new(2);
        let light = 0.8f32;
        for f in 0..5 {
            let mut frame = constant_frame(w, h, [0.; 3], 5., 1, [2., 0.]);
            let noise = lcg_noise(100 + f as u64, count, 0.06);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let world_x = x as isize - (f as isize * 2);
                    let albedo = if (world_x.div_euclid(4) + (y as isize).div_euclid(4)) & 1 == 0 {
                        0.7
                    } else {
                        0.25
                    };
                    let i = y * w as usize + x;
                    frame.albedo[i] = [albedo; 3];
                    let v = (albedo * (light + noise[i])).max(0.);
                    frame.color[i] = [v, v, v, 1.];
                }
            }
            win.push(frame);
        }
        let (acc, stats) = win.accumulate(2, 0.);
        let mut err_acc = 0.0f64;
        let mut err_raw = 0.0f64;
        let mut n = 0usize;
        for y in 4..28 {
            for x in 8..24 {
                let i = y * w as usize + x;
                let expected = win.frame(2).albedo[i][0] * light;
                err_acc += f64::from(acc[i][0] - expected).powi(2);
                err_raw += f64::from(win.frame(2).color[i][0] - expected).powi(2);
                n += 1;
            }
        }
        err_acc /= n as f64;
        err_raw /= n as f64;
        assert!(stats.mean_neighbor_weight > 1.8, "moving texture rejected too much: {stats:?}");
        assert!(err_acc < err_raw * 0.4, "moving texture error did not drop: raw={err_raw} acc={err_acc}");
    }

    #[test]
    fn fast_motion_with_shutter_falls_back_to_single_frame() {
        let (w, h) = (64, 32);
        let mut win = SequenceWindow::new(2);
        for f in 0..5 {
            let c = if f == 2 { 0.42 } else { 0.40 };
            win.push(constant_frame(w, h, [c; 3], 5., 1, [40., 0.]));
        }
        let (acc, stats) = win.accumulate(2, 0.5);
        assert_eq!(stats.fallback_fraction, 1.0);
        assert!((acc[16 * 64 + 32][0] - 0.42).abs() < 1e-6);
    }

    #[test]
    fn disocclusion_behind_moving_foreground_is_rejected() {
        let (w, h) = (32, 32);
        let mut win = SequenceWindow::new(2);
        for f in 0..5 {
            let mut frame = constant_frame(w, h, [0.3; 3], 10., 1, [0., 0.]);
            let fg_x0 = 4 + f * 4;
            let fg_x1 = (fg_x0 + 8).min(w as usize);
            for y in 8..24 {
                for x in fg_x0..fg_x1 {
                    let i = y * w as usize + x;
                    frame.ids[i] = 2;
                    frame.depth[i] = 3.;
                    frame.color[i] = [0.9, 0.1, 0.1, 1.];
                    frame.albedo[i] = [0.9, 0.1, 0.1];
                    frame.motion[i] = [4., 0.];
                }
            }
            win.push(frame);
        }
        let (acc, _stats) = win.accumulate(2, 0.);
        for x in 8..12 {
            let px = acc[16 * w as usize + x];
            assert!((px[0] - 0.3).abs() < 1e-3 && (px[1] - 0.3).abs() < 1e-3, "disocclusion ghost at x={x}: {px:?}");
        }
    }

    #[test]
    fn camera_cut_does_not_bleed_across_shots() {
        let (w, h) = (32, 32);
        let mut win = SequenceWindow::new(2);
        for f in 0..5 {
            let frame = if f < 2 {
                let mut fr = constant_frame(w, h, [0.1, 0.2, 0.9], 4., 1, [0., 0.]);
                fr.camera = test_camera(0.);
                fr.albedo.fill([0.1, 0.2, 0.9]);
                fr
            } else {
                let mut fr = constant_frame(w, h, [0.5, 0.3, 0.1], 8., 2, [0., 0.]);
                fr.camera = test_camera(20.);
                fr.albedo.fill([0.5, 0.3, 0.1]);
                fr
            };
            win.push(frame);
        }
        let (acc, _stats) = win.accumulate(2, 0.);
        let px = acc[16 * w as usize + 16];
        assert!((px[0] - 0.5).abs() < 1e-3 && (px[2] - 0.1).abs() < 1e-3, "shot A bled into shot B: {px:?}");
    }

    #[test]
    fn sky_volume_background_reduces_shimmer_and_preserves_sparks() {
        let (w, h) = (32, 32);
        let count = w as usize * h as usize;
        let bg = 0.004f32; // Dark campfire-like sky/smoke background
        let mut win = SequenceWindow::new(2);
        let mut raw_var = 0.0f64;
        for f in 0..5 {
            let mut frame = constant_frame(w, h, [bg; 3], 1e10, 0, [0., 0.]);
            frame.surface.fill(false);
            frame.albedo.fill([0.; 3]);
            frame.normal.fill([0.; 3]);
            let noise = lcg_noise(77 + f as u64, count, 0.0015);
            for i in 0..count {
                let v = (bg + noise[i]).max(0.);
                frame.color[i] = [v, v, v, 1.];
            }
            // Add a moving spark across the dark sky.
            let sx = 8 + f * 4;
            frame.color[16 * w as usize + sx] = [2.0, 0.8, 0.1, 1.];
            if f == 2 {
                raw_var = (0..count)
                    .filter(|&i| i != 16 * w as usize + sx)
                    .map(|i| f64::from(frame.color[i][0] - bg).powi(2))
                    .sum::<f64>()
                    / (count - 1) as f64;
            }
            win.push(frame);
        }
        let (acc, _stats) = win.accumulate(2, 0.);
        let spark_idx = 16 * w as usize + 16;
        assert!(acc[spark_idx][0] > 1.99, "sky spark was dimmed: {:?}", acc[spark_idx]);
        let ghost_idx = 16 * w as usize + 12;
        assert!(acc[ghost_idx][0] < 0.01, "sky spark ghosted: {:?}", acc[ghost_idx]);
        let acc_var = (0..count)
            .filter(|&i| i != spark_idx && i != 16 * w as usize + 8 && i != 16 * w as usize + 12 && i != 16 * w as usize + 20 && i != 16 * w as usize + 24)
            .map(|i| f64::from(acc[i][0] - bg).powi(2))
            .sum::<f64>()
            / (count - 5) as f64;
        assert!(acc_var < raw_var * 0.4, "sky shimmer did not drop: raw={raw_var} acc={acc_var}");
    }

    fn dof_test_camera(w: u32, h: u32, tx: f32) -> CameraRecord {
        let view = Mat4::look_at_rh(Vec3::new(tx, 0., 2.0), Vec3::new(tx * 0.2, 0., 0.), Vec3::Y);
        let proj = Mat4::perspective_rh(0.5, w as f32 / h as f32, 0.1, 100.);
        CameraRecord::new(view, proj, [w, h], None, 100.)
    }

    #[test]
    fn defocused_background_parallax_boundary_has_no_sharp_pinhole_silhouette() {
        // Reproduce the cathedral Shot 2 mechanism: a focused foreground lens
        // (focus=2.0m, aperture radius=0.02m -> large CoC on background at 6m and 12m)
        // with two defocused background layers moving at different parallax speeds
        // (pier at +4 px/f on left, wall at +5 px/f on right), while the optical
        // beauty and albedo are smoothly blurred across the bokeh disk.
        let (w, h) = (96u32, 32u32);
        let count = w as usize * h as usize;
        let mut win = SequenceWindow::new(2);
        let mut center_truth = vec![0f32; count];
        let mut raw_var_sum = 0.0f64;

        for f in 0..5usize {
            let mut frame = constant_frame(w, h, [0.; 3], 12., 2, [5.0, 0.]);
            frame.camera = dof_test_camera(w, h, (f as f32 - 2.0) * 0.05);
            // At h=32 (fy≈62.6 px), aperture_radius=0.4 m yields CoC ≈ 8.3 px at z=6 m
            // and ≈ 10.4 px at z=12 m (matching 1080p f/2.8 shallow-DOF background blur).
            frame.lens_aperture_radius = 0.4;
            frame.lens_focus_distance = 2.0;
            frame.lens_aperture_ratio = 1.0;

            let edge_x = 40.0 + (f as f32) * 4.0;
            let noise = lcg_noise(200 + f as u64, count, 0.025);
            let alb_noise = lcg_noise(400 + f as u64, count, 0.04);

            for y in 0..h as usize {
                for x in 0..w as usize {
                    let i = y * w as usize + x;
                    // Pinhole guides switch sharply at `edge_x`.
                    if (x as f32) < edge_x {
                        frame.ids[i] = 1;
                        frame.depth[i] = 6.0;
                        frame.motion[i] = [4.0, 0.0];
                    } else {
                        frame.ids[i] = 2;
                        frame.depth[i] = 12.0;
                        frame.motion[i] = [5.0, 0.0];
                    }
                    // Optical bokeh beauty + thin-lens albedo transition smoothly over ~16 px.
                    let t = smoothstep(edge_x - 8.0, edge_x + 8.0, x as f32);
                    let truth = 0.15 + 0.45 * t;
                    let alb = (0.20 + 0.50 * t + alb_noise[i]).clamp(0.05, 0.95);
                    frame.albedo[i] = [alb, alb, alb];
                    let v = (truth + noise[i]).max(0.0);
                    frame.color[i] = [v, v, v, 1.0];
                    if f == 2 {
                        center_truth[i] = truth;
                        raw_var_sum += f64::from(v - truth).powi(2);
                    }
                }
            }
            win.push(frame);
        }

        let (acc, stats) = win.accumulate(2, 0.);
        assert!(
            win.frames[2].defocus.as_deref().unwrap()[16 * w as usize + 48] >= 0.99,
            "fixture did not reach full bokeh defocus"
        );
        assert!(stats.mean_neighbor_weight > 1.5, "defocused bokeh lost temporal reuse: {stats:?}");

        // Check no sharp step or bright/dark rim was imprinted at the frame-2 pinhole edge (x=48).
        let mut max_grad_err = 0f32;
        let mut acc_var_sum = 0.0f64;
        let mut interior_n = 0usize;
        for y in 4..(h as usize - 4) {
            for x in 16..(w as usize - 16) {
                let i = y * w as usize + x;
                acc_var_sum += f64::from(acc[i][0] - center_truth[i]).powi(2);
                interior_n += 1;
                if x >= 42 && x <= 54 {
                    let grad_out = acc[i + 1][0] - acc[i][0];
                    let grad_truth = center_truth[i + 1] - center_truth[i];
                    max_grad_err = max_grad_err.max((grad_out - grad_truth).abs());
                }
            }
        }
        let raw_var = raw_var_sum / count as f64;
        let acc_var = acc_var_sum / interior_n as f64;
        assert!(
            max_grad_err < 0.035,
            "pinhole silhouette step imprinted into defocused bokeh: max_grad_err={max_grad_err}"
        );
        assert!(
            acc_var < raw_var * 0.55,
            "defocused bokeh noise did not drop: raw={raw_var} acc={acc_var}"
        );
    }

    #[test]
    fn in_focus_foreground_silhouette_stays_sharp_over_defocused_background() {
        let (w, h) = (64u32, 32u32);
        let mut win = SequenceWindow::new(2);
        for f in 0..5usize {
            let mut frame = constant_frame(w, h, [0.15, 0.15, 0.15], 10.0, 1, [4.0, 0.0]);
            frame.camera = dof_test_camera(w, h, (f as f32 - 2.0) * 0.03);
            frame.lens_aperture_radius = 0.4;
            frame.lens_focus_distance = 2.0;
            frame.lens_aperture_ratio = 1.0;

            // Static in-focus hero candle at focus distance (z = 2.0m, CoC = 0) in center,
            // with 1-px anti-aliased fringe on background depth at x=27 and x=36.
            for y in 6..26 {
                for x in 28..36 {
                    let i = y * w as usize + x;
                    frame.ids[i] = 9;
                    frame.depth[i] = 2.0;
                    frame.motion[i] = [0.0, 0.0];
                    frame.albedo[i] = [0.9, 0.85, 0.7];
                    frame.color[i] = [0.9, 0.85, 0.7, 1.0];
                }
                for x in [27usize, 36] {
                    let i = y * w as usize + x;
                    frame.color[i] = [0.55, 0.52, 0.45, 1.0];
                    frame.albedo[i] = [0.55, 0.52, 0.45];
                }
            }
            win.push(frame);
        }

        let (acc, _stats) = win.accumulate(2, 0.);
        let def = win.frames[2].defocus.as_deref().unwrap();
        assert_eq!(def[16 * w as usize + 30], 0.0, "in-focus foreground should have zero defocus");
        assert_eq!(def[16 * w as usize + 36], 0.0, "1-px anti-aliased border of in-focus occluder should stay strictly gated");
        assert!(def[16 * w as usize + 10] >= 0.99, "background should be fully defocused");
        // In-focus candle edge pixels must remain crisp with zero dark background bleed.
        for x in [28usize, 35] {
            let px = acc[16 * w as usize + x];
            assert!(px[0] > 0.88, "in-focus foreground leaked background at x={x}: {px:?}");
        }
        // Defocused background 4 px downstream (1 frame of background motion away from
        // the anti-aliased candle border) must not ghost the candle's bright AA edge.
        for x in [23usize, 40] {
            let px = acc[16 * w as usize + x];
            assert!(px[0] < 0.17, "defocused background ghosted in-focus AA edge at x={x}: {px:?}");
        }
    }

    #[test]
    fn near_field_defocused_foreground_halo_avoids_ghosting_over_in_focus_background() {
        // Focus on far wall (z=10m); a close foreground object (z=1.5m) with large near-field
        // CoC moves quickly (+12 px/f) across the static in-focus wall (0 px/f).
        // Near-field CoC dilation must recognize the halo outside the foreground's pinhole
        // silhouette and damp temporal blending across the high-parallax overlap.
        let (w, h) = (96u32, 32u32);
        let mut win = SequenceWindow::new(2);
        for f in 0..5usize {
            let mut frame = constant_frame(w, h, [0.4, 0.4, 0.4], 10.0, 1, [0.0, 0.0]);
            frame.camera = dof_test_camera(w, h, 0.0);
            // At h=32 (fy≈62.6 px), aperture_radius=0.25 m yields near-field CoC ≈ 8.9 px at z=1.5 m.
            frame.lens_aperture_radius = 0.25;
            frame.lens_focus_distance = 10.0;
            frame.lens_aperture_ratio = 1.0;

            let fg_center = 24.0 + (f as f32) * 12.0;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let i = y * w as usize + x;
                    let dist = (x as f32 - fg_center).abs();
                    if dist <= 3.0 {
                        frame.ids[i] = 5;
                        frame.depth[i] = 1.5;
                        frame.motion[i] = [12.0, 0.0];
                    }
                    // Smooth near-field bokeh halo extends ~8 px beyond pinhole silhouette.
                    let halo = 1.0 - smoothstep(2.0, 10.0, dist);
                    let v = 0.4 * (1.0 - halo * 0.35) + 0.05 * (halo * 0.35);
                    frame.color[i] = [v, v, v, 1.0];
                }
            }
            win.push(frame);
        }

        let (acc, _stats) = win.accumulate(2, 0.);
        // Verify near-field dilation flagged the halo outside the foreground pinhole edge (x=54).
        assert!(
            win.frames[2].defocus.as_deref().unwrap()[16 * w as usize + 54] >= 0.9,
            "near-field bokeh dilation missed halo outside foreground pinhole edge"
        );
        // At frame 2, fg_center = 48. Outside the pinhole edge (x=52..56, inside the bokeh halo),
        // the output must stay faithful to frame 2 without imprinting a sharp step or ghost.
        let mut max_err = 0f32;
        for x in 44..=56 {
            let i = 16 * w as usize + x;
            let expected = win.frame(2).color[i][0];
            max_err = max_err.max((acc[i][0] - expected).abs());
        }
        assert!(
            max_err < 0.025,
            "near-field bokeh halo ghosted or stepped: max_err={max_err}"
        );
    }
}
