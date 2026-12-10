//! Replay inputs, collider trajectory descriptors, event stream descriptors,
//! and geometry sample times of bundled simulation programs.
//!
//! Each simulation library declares its own contracts under `libraries/sim/replay.rs`
//! so the core scene crate never names a specific simulation.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sample { Start, Midpoint, Incoming, Outgoing, End }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoseInput {
    pub geometry: &'static str,
    pub reset: &'static str,
    pub speed: &'static str,
}

/// Bindings of a compute stage that samples moving collider frames into row indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrajectorySampler {
    pub geometries: &'static str,
    pub first_row: &'static str,
    pub local_centre: &'static str,
    pub link: &'static str,
}

/// Bindings of a compute stage that consumes adaptive piecewise-linear collider trajectories.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrajectoryConsumer {
    pub link: &'static str,
    pub ranges: &'static str,
    pub keys: &'static str,
    pub bound_radius: &'static str,
    pub sphere_radius: &'static str,
    pub tolerance_input: &'static str,
    pub tolerance_scale: f32,
}

/// Bindings of a compute stage that appends committed simulation events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventStream {
    pub count: &'static str,
    pub epochs: &'static str,
    pub payload: &'static str,
    pub row_bytes: u64,
}

/// Indirect compute dispatch backed by a packed `[gx, gy, gz]` u32 buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndirectDispatch {
    pub buffer: &'static str,
    pub slot_input: &'static str,
    pub gate: Option<(&'static str, u32)>,
    /// Optional `(input_name, value)` identifying a direct dispatch whose completion refreshes the gate.
    pub gate_read_on: Option<(&'static str, f32)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Replay {
    pub sample: Sample,
    pub pose: Option<PoseInput>,
    pub clock: Option<(&'static str, &'static str)>, // display frame input and budget column
    pub trajectory_sampler: Option<TrajectorySampler>,
    pub trajectory_consumer: Option<TrajectoryConsumer>,
    pub event_stream: Option<EventStream>,
    /// Demand buffer input name for a compute stage that reserves arena rows.
    pub row_reservation: Option<&'static str>,
    pub indirect: Option<IndirectDispatch>,
}

impl Replay {
    pub const DEFAULT: Self = Self {
        sample: Sample::Start,
        pose: None,
        clock: None,
        trajectory_sampler: None,
        trajectory_consumer: None,
        event_stream: None,
        row_reservation: None,
        indirect: None,
    };
}

/// Library-owned replay contract mapping one or more bundled compute programs to their
/// scheduler capabilities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayContract {
    pub programs: &'static [&'static str],
    pub replay: Replay,
}

const LIBRARIES: &[&[ReplayContract]] = include!("../../../../libraries/sim/replay.rs");

pub fn replay(program: Option<&str>) -> Replay {
    let Some(program) = program else {
        return Replay::DEFAULT;
    };
    LIBRARIES
        .iter()
        .flat_map(|contracts| contracts.iter())
        .find(|contract| contract.programs.contains(&program))
        .map_or(Replay::DEFAULT, |contract| contract.replay)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn registered_replay_contracts_are_unique_nonempty_and_resolve() {
        let mut seen = BTreeSet::new();
        for contract in LIBRARIES.iter().flat_map(|contracts| contracts.iter()) {
            assert!(!contract.programs.is_empty(), "empty replay contract");
            assert_ne!(
                contract.replay,
                Replay::DEFAULT,
                "no-op replay contract for {:?}",
                contract.programs
            );
            for &program in contract.programs {
                assert!(
                    seen.insert(program),
                    "duplicate replay contract for bundled program {program:?}"
                );
                assert!(
                    program.starts_with("sim/"),
                    "replay contract program {program:?} must live under sim/"
                );
                assert!(
                    crate::libraries::compute_program(program).is_some(),
                    "replay contract references unknown bundled compute program {program:?}"
                );
                assert_eq!(replay(Some(program)), contract.replay);
            }
        }
        assert!(!seen.is_empty(), "expected at least one registered replay contract");
        assert_eq!(replay(None), Replay::DEFAULT);
        assert_eq!(replay(Some("sim/nonexistent_program")), Replay::DEFAULT);
    }
}
