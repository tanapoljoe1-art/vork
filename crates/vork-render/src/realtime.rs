//! Frame-budgeted realtime mode for interactive raster sessions.
//!
//! A session `render` request can attach `frame_budget: { target_ms, min_scale? }`
//! to a raster profile (`std/final`, `std/previs`, or custom `primary: "raster"`).
//! While the camera or time moves, the controller drops secondary effects/denoising
//! first, then scales resolution down on a discrete ladder (never below `min_scale`,
//! default `0.25`) and holds one steady size through a movement. When the camera
//! and time stop, repeated budgeted renders of the same frame step back up to
//! full resolution, full effects, full samples, and final denoising (`refined: true`).

use anyhow::{Result, ensure};
use std::collections::HashMap;

/// Default minimum resolution scale floor per side (matching Blender 4x divider,
/// Unreal 25% screen percentage floor, Unity 0.25 minScale, and viewer requirements).
pub const DEFAULT_MIN_SCALE: f64 = 0.25;

/// Discrete resolution scale rungs from full resolution down to the default floor.
/// Using discrete rungs lets `Transients` hit its size-keyed cache across switches
/// and avoids VRAM churn during motion.
const SCALE_RUNGS: &[f64] = &[1.0, 0.75, 0.5, 0.35, 0.25];

/// Minimum render dimension per side in pixels (matches viewer ceiling minimum).
const MIN_DIMENSION_PX: u32 = 16;

/// Per-request frame-time budget attached to a session raster render.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrameBudget {
    /// Target render frame time in milliseconds (finite, > 0).
    pub target_ms: f64,
    /// Optional minimum resolution scale per side in `(0.0, 1.0]`. Defaults to `0.25`.
    #[serde(default)]
    pub min_scale: Option<f64>,
}

impl FrameBudget {
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.target_ms.is_finite() && self.target_ms > 0.0,
            "frame_budget.target_ms must be a finite positive number"
        );
        if let Some(floor) = self.min_scale {
            ensure!(
                floor.is_finite() && floor > 0.0 && floor <= 1.0,
                "frame_budget.min_scale must be in (0, 1]"
            );
        }
        Ok(self)
    }

    pub fn effective_min_scale(self) -> f64 {
        self.min_scale.unwrap_or(DEFAULT_MIN_SCALE)
    }
}

/// Quality tier selected for one frame along the raster degradation/refinement ladder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeTier {
    /// Direct lighting only (no GI/AO, ray reflections, subsurface blur, or OIDN).
    Direct,
    /// Full secondary effects (GI, reflections, subsurface) without OIDN denoising.
    Indirect,
    /// Full profile quality (all effects and denoising enabled).
    #[default]
    Final,
}

/// Per-frame pass/uniform overrides applied without reinstalling the scene or
/// recompiling shaders. All fields default to `false` (unbudgeted renders are
/// completely unaffected).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RealtimeOverrides {
    pub skip_indirect: bool,
    pub skip_reflections: bool,
    pub skip_subsurface: bool,
    pub skip_denoise: bool,
}

impl RealtimeOverrides {
    pub fn for_tier(tier: RealtimeTier, has_secondary: bool, has_denoise: bool) -> Self {
        match tier {
            RealtimeTier::Direct => Self {
                skip_indirect: has_secondary,
                skip_reflections: has_secondary,
                skip_subsurface: has_secondary,
                skip_denoise: has_denoise,
            },
            RealtimeTier::Indirect => Self {
                skip_indirect: false,
                skip_reflections: false,
                skip_subsurface: false,
                skip_denoise: has_denoise,
            },
            RealtimeTier::Final => Self::default(),
        }
    }
}

/// Reply payload reported under `result.frame_budget` for budgeted session renders.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FrameBudgetReport {
    pub target_ms: f64,
    pub frame_ms: f64,
    pub scale: f64,
    pub resolution: [u32; 2],
    pub target_resolution: [u32; 2],
    pub tier: RealtimeTier,
    pub samples: u32,
    pub target_samples: u32,
    pub shaders_pending: usize,
    pub refined: bool,
}

/// Identity of a stationary frame for detecting movement vs. still refinement.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StillKey {
    pub revision: u64,
    pub at: String,
    pub view: Option<String>,
    pub profile: String,
    pub target_resolution: [u32; 2],
}

/// Planned per-frame execution parameters produced by [`Controller::plan`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FramePlan {
    pub resolution: [u32; 2],
    pub scale: f64,
    pub samples: u32,
    pub tier: RealtimeTier,
    pub overrides: RealtimeOverrides,
    pub moving: bool,
}

/// Compute scaled render dimensions from ceiling `target` and `scale`, clamped
/// to `[min_scale, 1.0]` and at least `MIN_DIMENSION_PX` (or `target` if smaller).
/// Intermediate downscaled sizes round to even numbers so half-res passes align.
pub fn scaled_resolution(target: [u32; 2], scale: f64, min_scale: f64) -> ([u32; 2], f64) {
    let clamped = scale.clamp(min_scale.clamp(0.01, 1.0), 1.0);
    if clamped >= 0.999 {
        return (target, 1.0);
    }
    let scale_side = |dim: u32| -> u32 {
        let floor = ((f64::from(dim) * min_scale).ceil() as u32)
            .max(MIN_DIMENSION_PX.min(dim))
            .min(dim);
        let raw = ((f64::from(dim) * clamped).round() as u32).clamp(floor, dim);
        // Round to even when strictly between floor and target.
        let even = if raw < dim && raw > floor && raw % 2 == 1 {
            (raw + 1).min(dim)
        } else {
            raw
        };
        even.max(1)
    };
    let w = scale_side(target[0]);
    let h = scale_side(target[1]);
    let actual_scale = (f64::from(w) / f64::from(target[0].max(1))).min(1.0);
    // Keep clean rung reporting when within rounding tolerance.
    let reported_scale = if (actual_scale - clamped).abs() <= 2.0 / f64::from(target[0].max(1)) {
        clamped
    } else {
        actual_scale
    };
    ([w, h], reported_scale)
}

fn rungs_for(min_scale: f64) -> Vec<f64> {
    let floor = min_scale.clamp(0.01, 1.0);
    let mut rungs: Vec<f64> = SCALE_RUNGS.iter().copied().filter(|&r| r >= floor + 1e-6).collect();
    rungs.push(floor);
    rungs
}

fn next_lower_rung(current: f64, min_scale: f64) -> f64 {
    let rungs = rungs_for(min_scale);
    for &rung in &rungs {
        if rung < current - 1e-6 {
            return rung;
        }
    }
    *rungs.last().unwrap_or(&min_scale)
}

fn predicted_rung(current_scale: f64, frame_ms: f64, target_ms: f64, min_scale: f64) -> f64 {
    let rungs = rungs_for(min_scale);
    if frame_ms <= target_ms {
        return current_scale.clamp(min_scale, 1.0);
    }
    // Raster cost scales roughly as pixels^0.8 (side^1.6) due to fixed geometry/dispatch overhead.
    let desired = current_scale * ((target_ms * 0.85) / frame_ms.max(0.1)).powf(1.0 / 1.6);
    for &rung in &rungs {
        if rung <= desired + 1e-6 {
            return rung;
        }
    }
    *rungs.last().unwrap_or(&min_scale)
}

/// Number of distinct stationary `(revision, at, view, profile, target_resolution)`
/// keys tracked concurrently so one session serving multiple interleaved windows
/// refines each window independently without resetting the others.
const STILL_LRU_CAPACITY: usize = 8;

#[derive(Clone, Copy, Debug)]
struct LockedScale {
    scale: f64,
    target_ms: f64,
    samples_fast: bool,
    over_budget_streak: u32,
}

#[derive(Clone, Copy, Debug)]
struct StillState {
    tier: RealtimeTier,
    scale: f64,
    samples: u32,
    frame_ms: f64,
}

/// Stateful per-session frame-budget controller owned by `Worker`.
#[derive(Default)]
pub struct Controller {
    /// Bounded LRU of recent stationary keys (most recently used at the back).
    recent_stills: Vec<(StillKey, StillState)>,
    /// Locked moving scale per `(revision, profile, target_resolution)` so
    /// movement holds one constant resolution without mid-play resizing.
    locked_scales: HashMap<(u64, String, [u32; 2]), LockedScale>,
}

impl Controller {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Drop one specific stationary key from the LRU without disrupting other windows.
    pub fn forget_still(&mut self, still_key: &StillKey) {
        self.recent_stills.retain(|(k, _)| k != still_key);
    }

    fn recent_state(&self, still_key: &StillKey) -> Option<StillState> {
        self.recent_stills
            .iter()
            .rev()
            .find(|(k, _)| k == still_key)
            .map(|(_, state)| *state)
    }

    fn record_still(&mut self, still_key: StillKey, state: StillState) {
        if let Some(pos) = self.recent_stills.iter().position(|(k, _)| k == &still_key) {
            self.recent_stills.remove(pos);
        } else if self.recent_stills.len() >= STILL_LRU_CAPACITY {
            self.recent_stills.remove(0);
        }
        self.recent_stills.push((still_key, state));
    }

    pub fn plan(
        &mut self,
        still_key: &StillKey,
        budget: FrameBudget,
        target_samples: u32,
        has_secondary: bool,
        has_denoise: bool,
        shaders_pending: usize,
    ) -> FramePlan {
        let min_scale = budget.effective_min_scale();
        let target_samples = target_samples.max(1);
        let prior = self.recent_state(still_key);
        let lock_key = (still_key.revision, still_key.profile.clone(), still_key.target_resolution);

        let Some(prev) = prior else {
            let tier = if has_secondary || has_denoise {
                RealtimeTier::Direct
            } else {
                RealtimeTier::Final
            };
            let locked = self.locked_scales.get(&lock_key).copied().filter(|entry| {
                // Re-calibrate if the requested budget shifted substantially (e.g. 33 ms -> 16 ms).
                (entry.target_ms - budget.target_ms).abs() / budget.target_ms.max(1.0) <= 0.25
            });
            let (chosen_scale, samples_fast) = match locked {
                Some(entry) => (entry.scale.clamp(min_scale, 1.0), entry.samples_fast),
                None => (1.0, false),
            };
            let (resolution, scale) = scaled_resolution(still_key.target_resolution, chosen_scale, min_scale);
            let samples = if scale >= 0.999 && target_samples >= 2 && samples_fast {
                2
            } else {
                1
            };
            let overrides = RealtimeOverrides::for_tier(tier, has_secondary, has_denoise);
            return FramePlan { resolution, scale, samples, tier, overrides, moving: true };
        };

        // Stationary refinement: camera and time stopped on this key (even if other
        // windows interleaved requests in between).
        if let Some(locked) = self.locked_scales.get_mut(&lock_key) {
            locked.over_budget_streak = 0;
        }
        let (tier, chosen_scale, samples) = if prev.scale < 0.999 {
            // Step 1: snap to full ceiling resolution first for a crisp still.
            let tier = if has_secondary || has_denoise {
                RealtimeTier::Direct
            } else {
                RealtimeTier::Final
            };
            let samples = if !has_secondary && !has_denoise {
                target_samples
            } else {
                1
            };
            (tier, 1.0, samples)
        } else if shaders_pending > 0 && (prev.tier == RealtimeTier::Direct || (!has_secondary && !has_denoise)) {
            // Keep fast full-res direct updates while custom shaders finish compiling.
            (prev.tier, 1.0, 1)
        } else if prev.tier == RealtimeTier::Direct && (has_secondary || has_denoise) {
            if has_secondary {
                // Step 2: bring in GI, reflections, and subsurface with a fast
                // intermediate sample count before the full denoised Final pass.
                let step_samples = 2.min(target_samples);
                (RealtimeTier::Indirect, 1.0, step_samples)
            } else {
                // Denoise-only profile: jump straight to final.
                (RealtimeTier::Final, 1.0, target_samples)
            }
        } else if prev.tier == RealtimeTier::Indirect {
            if prev.samples * 2 < target_samples
                && target_samples > 16
                && prev.frame_ms > budget.target_ms * 4.0
            {
                // Only add an intermediate Indirect rung for very high-sample custom profiles.
                (RealtimeTier::Indirect, 1.0, (prev.samples.saturating_mul(2)).min(target_samples / 2))
            } else {
                // Final step: full profile quality + OIDN.
                (RealtimeTier::Final, 1.0, target_samples)
            }
        } else {
            // Already at Final tier at 1.0x (either waiting for shaders_pending == 0 or refined).
            (RealtimeTier::Final, 1.0, target_samples)
        };

        let (resolution, scale) = scaled_resolution(still_key.target_resolution, chosen_scale, min_scale);
        let overrides = RealtimeOverrides::for_tier(tier, has_secondary, has_denoise);
        FramePlan { resolution, scale, samples, tier, overrides, moving: false }
    }

    pub fn observe(
        &mut self,
        still_key: StillKey,
        budget: FrameBudget,
        plan: &FramePlan,
        frame_ms: f64,
        shaders_pending: usize,
        shaders_pending_before: usize,
        target_samples: u32,
        calibrate: bool,
    ) -> FrameBudgetReport {
        let min_scale = budget.effective_min_scale();
        let target_samples = target_samples.max(1);
        let lock_key = (still_key.revision, still_key.profile.clone(), still_key.target_resolution);

        if plan.moving && calibrate {
            let existing = self.locked_scales.get(&lock_key).copied().filter(|entry| {
                (entry.target_ms - budget.target_ms).abs() / budget.target_ms.max(1.0) <= 0.25
            });
            match existing {
                None => {
                    // First moving frame for this scene/budget: jump directly to the
                    // predicted rung and lock it for the movement.
                    let next_scale = predicted_rung(plan.scale, frame_ms, budget.target_ms, min_scale);
                    let samples_fast = next_scale >= 0.999 && frame_ms < budget.target_ms * 0.45;
                    self.locked_scales.insert(lock_key, LockedScale {
                        scale: next_scale,
                        target_ms: budget.target_ms,
                        samples_fast,
                        over_budget_streak: 0,
                    });
                }
                Some(mut entry) => {
                    // Hold steady during movement: never step UP mid-play; only step DOWN
                    // if consistently over budget or on a severe spike.
                    if frame_ms > budget.target_ms * 1.15 {
                        entry.over_budget_streak += 1;
                        if entry.over_budget_streak >= 2 || frame_ms > budget.target_ms * 1.6 {
                            if entry.samples_fast && plan.samples > 1 {
                                entry.samples_fast = false;
                            } else {
                                entry.scale = next_lower_rung(entry.scale, min_scale);
                            }
                            entry.over_budget_streak = 0;
                        }
                    } else {
                        entry.over_budget_streak = 0;
                    }
                    self.locked_scales.insert(lock_key, entry);
                }
            }
        }

        let target_resolution = still_key.target_resolution;
        self.record_still(still_key, StillState {
            tier: plan.tier,
            scale: plan.scale,
            samples: plan.samples,
            frame_ms,
        });

        let refined = plan.scale >= 0.999
            && plan.tier == RealtimeTier::Final
            && plan.samples >= target_samples
            && shaders_pending == 0
            && shaders_pending_before == 0;

        FrameBudgetReport {
            target_ms: budget.target_ms,
            frame_ms,
            scale: plan.scale,
            resolution: plan.resolution,
            target_resolution,
            tier: plan.tier,
            samples: plan.samples,
            target_samples,
            shaders_pending,
            refined,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(at: &str) -> StillKey {
        StillKey {
            revision: 1,
            at: at.into(),
            view: None,
            profile: "std/final".into(),
            target_resolution: [1920, 1080],
        }
    }

    #[test]
    fn validation_enforces_positive_target_and_unit_floor() {
        assert!(FrameBudget { target_ms: 33.3, min_scale: None }.validate().is_ok());
        assert!(FrameBudget { target_ms: 16.6, min_scale: Some(0.25) }.validate().is_ok());
        assert!(FrameBudget { target_ms: 0.0, min_scale: None }.validate().is_err());
        assert!(FrameBudget { target_ms: -5.0, min_scale: None }.validate().is_err());
        assert!(FrameBudget { target_ms: f64::NAN, min_scale: None }.validate().is_err());
        assert!(FrameBudget { target_ms: 33.3, min_scale: Some(0.0) }.validate().is_err());
        assert!(FrameBudget { target_ms: 33.3, min_scale: Some(1.5) }.validate().is_err());
    }

    #[test]
    fn moving_locks_predicted_scale_and_holds_steady_through_movement() {
        let mut ctrl = Controller::default();
        let budget = FrameBudget { target_ms: 33.3, min_scale: Some(0.25) };

        // Frame 0 (first move): probes at 1.0x Direct, takes 97 ms (Car Chase M4-like).
        let k0 = key("0.0");
        let p0 = ctrl.plan(&k0, budget, 8, true, true, 0);
        assert_eq!(p0.resolution, [1920, 1080]);
        assert_eq!(p0.tier, RealtimeTier::Direct);
        assert_eq!(p0.samples, 1);
        let r0 = ctrl.observe(k0, budget, &p0, 97.0, 0, 0, 8, true);
        assert!(!r0.refined);
        assert_eq!(r0.resolution, [1920, 1080]);

        // Frame 1: immediately jumps to predicted lower rung (0.35x -> 672x378) and holds it.
        let k1 = key("0.0416");
        let p1 = ctrl.plan(&k1, budget, 8, true, true, 0);
        assert!(p1.scale <= 0.5 && p1.scale >= 0.25, "unexpected scale {}", p1.scale);
        let locked_res = p1.resolution;
        ctrl.observe(k1, budget, &p1, 18.0, 0, 0, 8, true);

        // Frame 2..5: even though 18 ms is well under 33.3 ms, scale is HELD steady mid-movement!
        for i in 2..=5 {
            let ki = key(&format!("0.{i}"));
            let pi = ctrl.plan(&ki, budget, 8, true, true, 0);
            assert_eq!(pi.resolution, locked_res, "must hold one size through a movement");
            ctrl.observe(ki, budget, &pi, 18.0, 0, 0, 8, true);
        }
    }

    #[test]
    fn stationary_refines_from_scaled_direct_to_full_final() {
        let mut ctrl = Controller::default();
        let budget = FrameBudget { target_ms: 33.3, min_scale: Some(0.25) };

        // Move frame 0 (over budget -> locks 0.5x), move frame 1 (renders at 0.5x).
        let k0 = key("0.0");
        let p0 = ctrl.plan(&k0, budget, 8, true, true, 0);
        ctrl.observe(k0, budget, &p0, 80.0, 0, 0, 8, true);
        let k1 = key("1.0");
        let p1 = ctrl.plan(&k1, budget, 8, true, true, 0);
        assert!(p1.scale < 1.0);
        ctrl.observe(k1.clone(), budget, &p1, 20.0, 0, 0, 8, true);

        // Stop on k1 -> Step 1: full resolution direct.
        let s1 = ctrl.plan(&k1, budget, 8, true, true, 0);
        assert!(!s1.moving);
        assert_eq!(s1.resolution, [1920, 1080]);
        assert_eq!(s1.tier, RealtimeTier::Direct);
        let r1 = ctrl.observe(k1.clone(), budget, &s1, 45.0, 0, 0, 8, true);
        assert!(!r1.refined);

        // Step 2: full resolution indirect (GI/reflections on, OIDN off).
        let s2 = ctrl.plan(&k1, budget, 8, true, true, 0);
        assert_eq!(s2.tier, RealtimeTier::Indirect);
        assert!(!s2.overrides.skip_indirect && !s2.overrides.skip_reflections && s2.overrides.skip_denoise);
        let r2 = ctrl.observe(k1.clone(), budget, &s2, 55.0, 0, 0, 8, true);
        assert!(!r2.refined);

        // Step 3: final full quality + OIDN -> refined: true!
        let s3 = ctrl.plan(&k1, budget, 8, true, true, 0);
        assert_eq!(s3.tier, RealtimeTier::Final);
        assert_eq!(s3.samples, 8);
        assert_eq!(s3.overrides, RealtimeOverrides::default());
        let r3 = ctrl.observe(k1, budget, &s3, 180.0, 0, 0, 8, true);
        assert!(r3.refined);
        assert_eq!(r3.resolution, [1920, 1080]);
    }

    #[test]
    fn pending_shaders_prevent_marking_refined() {
        let mut ctrl = Controller::default();
        let budget = FrameBudget { target_ms: 33.3, min_scale: None };
        let k = StillKey {
            revision: 1,
            at: "0".into(),
            view: None,
            profile: "std/previs".into(),
            target_resolution: [1280, 720],
        };
        let p = ctrl.plan(&k, budget, 1, false, false, 2);
        let r = ctrl.observe(k.clone(), budget, &p, 10.0, 2, 2, 1, true);
        assert!(!r.refined);
        assert_eq!(r.shaders_pending, 2);

        // Even if shaders finish mid-frame (pending_before=1, pending_after=0),
        // the frame may have used the fallback and must not report refined yet.
        let p_mid = ctrl.plan(&k, budget, 1, false, false, 1);
        let r_mid = ctrl.observe(k.clone(), budget, &p_mid, 10.0, 0, 1, 1, true);
        assert!(!r_mid.refined);
        assert_eq!(r_mid.shaders_pending, 0);

        let p2 = ctrl.plan(&k, budget, 1, false, false, 0);
        let r2 = ctrl.observe(k, budget, &p2, 10.0, 0, 0, 1, true);
        assert!(r2.refined);
        assert_eq!(r2.shaders_pending, 0);
    }

    #[test]
    fn min_scale_floor_is_never_violated() {
        let mut ctrl = Controller::default();
        let budget = FrameBudget { target_ms: 16.0, min_scale: Some(0.25) };
        for i in 0..8 {
            let ki = key(&format!("{i}"));
            let pi = ctrl.plan(&ki, budget, 8, true, true, 0);
            assert!(pi.resolution[0] >= 480 && pi.resolution[1] >= 270, "violated 0.25 floor: {:?}", pi.resolution);
            ctrl.observe(ki, budget, &pi, 100.0, 0, 0, 8, true);
        }
    }

    #[test]
    fn direct_only_profile_reduces_samples_while_moving_and_refines_at_rest() {
        let mut ctrl = Controller::default();
        let budget = FrameBudget { target_ms: 33.3, min_scale: Some(0.25) };

        let k0 = key("0.0");
        let p0 = ctrl.plan(&k0, budget, 8, false, false, 0);
        assert_eq!(p0.tier, RealtimeTier::Final);
        assert_eq!(p0.scale, 1.0);
        assert_eq!(p0.samples, 1);
        let r0 = ctrl.observe(k0.clone(), budget, &p0, 5.0, 0, 0, 8, true);
        assert_eq!(r0.samples, 1);
        assert_eq!(r0.target_samples, 8);
        assert!(!r0.refined);

        let k1 = key("0.1");
        let p1 = ctrl.plan(&k1, budget, 8, false, false, 0);
        assert_eq!(p1.tier, RealtimeTier::Final);
        assert_eq!(p1.scale, 1.0);
        assert_eq!(p1.samples, 2);
        let r1 = ctrl.observe(k1.clone(), budget, &p1, 9.0, 0, 0, 8, true);
        assert_eq!(r1.samples, 2);
        assert_eq!(r1.target_samples, 8);
        assert!(!r1.refined);

        let s1 = ctrl.plan(&k1, budget, 8, false, false, 0);
        assert!(!s1.moving);
        assert_eq!(s1.tier, RealtimeTier::Final);
        assert_eq!(s1.scale, 1.0);
        assert_eq!(s1.samples, 8);
        let rs1 = ctrl.observe(k1, budget, &s1, 30.0, 0, 0, 8, true);
        assert_eq!(rs1.samples, 8);
        assert_eq!(rs1.target_samples, 8);
        assert!(rs1.refined);
    }

    #[test]
    fn interleaved_still_keys_refine_independently_in_lru() {
        let mut ctrl = Controller::default();
        let budget = FrameBudget { target_ms: 33.3, min_scale: Some(0.25) };
        let win_a = StillKey {
            revision: 1,
            at: "0.0".into(),
            view: Some("cam_a".into()),
            profile: "std/final".into(),
            target_resolution: [1920, 1080],
        };
        let win_b = StillKey {
            revision: 1,
            at: "0.0".into(),
            view: Some("cam_b".into()),
            profile: "std/final".into(),
            target_resolution: [1280, 720],
        };

        // Initial moving frame for both windows.
        let pa0 = ctrl.plan(&win_a, budget, 8, true, true, 0);
        assert!(pa0.moving);
        assert_eq!(pa0.tier, RealtimeTier::Direct);
        let ra0 = ctrl.observe(win_a.clone(), budget, &pa0, 15.0, 0, 0, 8, true);
        assert!(!ra0.refined);

        let pb0 = ctrl.plan(&win_b, budget, 8, true, true, 0);
        assert!(pb0.moving);
        assert_eq!(pb0.tier, RealtimeTier::Direct);
        let rb0 = ctrl.observe(win_b.clone(), budget, &pb0, 15.0, 0, 0, 8, true);
        assert!(!rb0.refined);

        // Interleaving A then B must NOT reset either ladder: both advance to Indirect.
        let pa1 = ctrl.plan(&win_a, budget, 8, true, true, 0);
        assert!(!pa1.moving, "window A must stay stationary across interleaved window B");
        assert_eq!(pa1.tier, RealtimeTier::Indirect);
        ctrl.observe(win_a.clone(), budget, &pa1, 40.0, 0, 0, 8, true);

        let pb1 = ctrl.plan(&win_b, budget, 8, true, true, 0);
        assert!(!pb1.moving, "window B must stay stationary across interleaved window A");
        assert_eq!(pb1.tier, RealtimeTier::Indirect);
        ctrl.observe(win_b.clone(), budget, &pb1, 35.0, 0, 0, 8, true);

        // Next interleaved pass reaches Final + refined: true for both windows.
        let pa2 = ctrl.plan(&win_a, budget, 8, true, true, 0);
        assert!(!pa2.moving);
        assert_eq!(pa2.tier, RealtimeTier::Final);
        assert_eq!(pa2.samples, 8);
        assert!(ctrl.observe(win_a.clone(), budget, &pa2, 120.0, 0, 0, 8, true).refined);

        let pb2 = ctrl.plan(&win_b, budget, 8, true, true, 0);
        assert!(!pb2.moving);
        assert_eq!(pb2.tier, RealtimeTier::Final);
        assert_eq!(pb2.samples, 8);
        assert!(ctrl.observe(win_b.clone(), budget, &pb2, 100.0, 0, 0, 8, true).refined);

        // Eviction beyond STILL_LRU_CAPACITY resets the oldest entry cleanly.
        for i in 0..STILL_LRU_CAPACITY {
            let extra = key(&format!("extra-{i}"));
            let pe = ctrl.plan(&extra, budget, 8, true, true, 0);
            ctrl.observe(extra, budget, &pe, 15.0, 0, 0, 8, true);
        }
        assert!(ctrl.plan(&win_a, budget, 8, true, true, 0).moving);
    }
}
