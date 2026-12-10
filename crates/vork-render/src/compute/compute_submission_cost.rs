use crate::constants;

const SUBMISSION_BUDGET_MS: f64 = constants::SAMPLE_GROUP_GPU_MS / 4.;
const MAX_KIND_CAP: usize = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct KindEstimate {
    pub(super) unit_ms: f64,
    /// Power-of-two multiplicity bound proven safe for this kind in one
    /// submission. Starts at 1 after the first observation so a single
    /// early-exit or empty dispatch cannot immediately pack thousands of
    /// repetitions into the next submission, then doubles as fast batches
    /// retire without introducing a global tile cap.
    pub(super) cap: usize,
}

impl KindEstimate {
    pub(super) const fn new(unit_ms: f64, cap: usize) -> Self {
        Self { unit_ms, cap }
    }

    #[cfg(test)]
    pub(super) const fn calibrated(unit_ms: f64) -> Self {
        Self { unit_ms, cap: usize::MAX }
    }

    fn admit_ms(self) -> f64 {
        let cap = self.cap.max(1);
        let floor = if cap == usize::MAX {
            0.
        } else {
            SUBMISSION_BUDGET_MS / cap as f64
        };
        self.unit_ms.max(floor)
    }
}

#[derive(Default)]
pub(super) struct SubmissionCost {
    // Count each distinct kind once for attribution when the pair retires.
    pub(super) kinds: Vec<usize>,
    counts: Vec<usize>,
    recorded_caps: Vec<usize>,
    total_tiles: usize,
    pub(super) estimated_ms: f64,
    admit_ms: f64,
}

impl SubmissionCost {
    pub(super) fn admit(&mut self, kind: usize, estimate: Option<KindEstimate>) -> bool {
        let estimate = estimate.filter(|est| est.unit_ms.is_finite() && est.unit_ms > 0.);
        let (ms, admit_ms, cap) = match estimate {
            Some(est) => (est.unit_ms, est.admit_ms(), est.cap.max(1)),
            None => (f64::INFINITY, f64::INFINITY, 0),
        };
        if (self.estimated_ms > 0. || self.admit_ms > 0. || !self.kinds.is_empty())
            && (self.estimated_ms + ms > SUBMISSION_BUDGET_MS
                || self.admit_ms + admit_ms > SUBMISSION_BUDGET_MS)
        {
            return false;
        }
        self.estimated_ms += ms;
        self.admit_ms += admit_ms;
        if kind >= self.counts.len() {
            self.counts.resize(kind + 1, 0);
            self.recorded_caps.resize(kind + 1, 0);
        }
        if self.counts[kind] == 0 {
            self.kinds.push(kind);
            self.recorded_caps[kind] = cap;
        }
        self.counts[kind] += 1;
        self.total_tiles += 1;
        true
    }

    pub(super) fn force_cut(&mut self) {
        self.estimated_ms = f64::INFINITY;
        self.admit_ms = f64::INFINITY;
    }

    pub(super) fn retire(&self, estimates: &mut Vec<Option<KindEstimate>>, duration: Option<f64>) {
        let duration = duration.filter(|ms| ms.is_finite() && *ms > 0.);
        for &kind in &self.kinds {
            estimates.resize(estimates.len().max(kind + 1), None);
            let previous = estimates[kind];
            estimates[kind] = duration.map(|ms| {
                let count = self.counts[kind] as f64;
                let unit = ms / count;
                let unit_ms = match previous {
                    Some(old) if self.kinds.len() > 1 => {
                        let excess = (ms - self.estimated_ms).max(0.);
                        old.unit_ms.max((old.unit_ms + excess / count).min(unit))
                    }
                    Some(old) if old.unit_ms > unit => old.unit_ms * 0.875 + unit * 0.125,
                    _ => unit,
                };
                let recorded_cap = self.recorded_caps[kind];
                let cap = match previous {
                    None => 1,
                    Some(old) if recorded_cap == 0 => old.cap,
                    Some(old) if ms < SUBMISSION_BUDGET_MS && self.total_tiles >= recorded_cap => {
                        let grown = if recorded_cap >= MAX_KIND_CAP {
                            recorded_cap
                        } else {
                            recorded_cap * 2
                        };
                        old.cap.max(grown)
                    }
                    Some(old) if ms >= SUBMISSION_BUDGET_MS && self.kinds.len() == 1 => {
                        let fit = (count * SUBMISSION_BUDGET_MS / ms).floor().max(1.) as usize;
                        let shrunk = 1usize << fit.ilog2();
                        old.cap.min(shrunk)
                    }
                    Some(old) => old.cap,
                };
                KindEstimate::new(unit_ms, cap)
            });
        }
    }

    pub(super) fn clear(&mut self) {
        for kind in self.kinds.drain(..) {
            self.counts[kind] = 0;
            self.recorded_caps[kind] = 0;
        }
        self.total_tiles = 0;
        self.estimated_ms = 0.;
        self.admit_ms = 0.;
    }
}

#[cfg(test)]
include!("../compute_submission_cost_unit_tests.rs");
