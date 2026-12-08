//! Sampling ranges and repeat counts in authored simulation step order.
use std::ops::Range;
use vork_scene::v2::{RepeatUntil, SimulationRepeat};

pub(super) use vork_scene::libraries::simulation::Sample;
pub(super) struct Runs {
    pub control: Option<String>,
    pub ranges: Vec<(Sample, Range<usize>, Vec<usize>)>,
    pub iterations: u64,
}

pub(super) fn plan<'a>(
    steps: &[String],
    repeats: &'a [SimulationRepeat],
    endpoint: impl Fn(&str) -> Sample,
    reserve: impl Fn(&str) -> Vec<usize>,
) -> Vec<(Runs, Option<&'a RepeatUntil>)> {
    let mut sections = Vec::new();
    let mut section = |range: Range<usize>, iterations, until, control| {
        let mut ranges: Vec<(Sample, Range<usize>, Vec<usize>)> = Vec::new();
        for step in range {
            let right = endpoint(&steps[step]);
            let reservation = reserve(&steps[step]);
            if let Some((_, run, end_reservation)) = ranges.last_mut().filter(|(previous, _, end)| *previous == right && end.is_empty()) {
                run.end = step + 1;
                *end_reservation = reservation;
            } else {
                ranges.push((right, step..step + 1, reservation));
            }
        }
        if !ranges.is_empty() {
            sections.push((Runs { ranges, iterations, control }, until));
        }
    };
    let mut start = 0;
    for block in repeats {
        section(start..block.start, 1, None, None);
        section(
            block.start..block.end,
            block.iterations,
            block.until.as_ref().filter(|_| block.iterations > 1),
            block.substeps.clone(),
        );
        start = block.end;
    }
    section(start..steps.len(), 1, None, None);
    sections
}

#[cfg(test)]
include!("../compute_tick_order_unit_tests.rs");
