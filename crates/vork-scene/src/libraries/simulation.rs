//! Replay inputs and geometry sample times of bundled simulation programs.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sample { Start, Midpoint, Incoming, Outgoing, End }

#[derive(Clone, Copy)]
pub struct PoseInput {
    pub geometry: &'static str,
    pub reset: &'static str,
    pub speed: &'static str,
}

#[derive(Clone, Copy)]
pub struct Replay {
    pub sample: Sample,
    pub pose: Option<PoseInput>,
    pub clock: Option<(&'static str, &'static str)>, // display frame input and budget column
}

pub fn replay(program: Option<&str>) -> Replay {
    let mut replay = Replay { sample: Sample::Start, pose: None, clock: None };
    match program {
        Some("sim/rigid_sample_collider") => replay.sample = Sample::End,
        Some("sim/sparse_collider_midpoint") => replay.sample = Sample::Midpoint,
        Some("sim/sparse_collider_incoming") => replay.sample = Sample::Incoming,
        Some("sim/sparse_collider_vertices") => {
            replay.sample = Sample::Outgoing;
            replay.pose = Some(PoseInput {
                geometry: "collider", reset: "reset_pose", speed: "motion",
            });
        }
        Some("sim/sparse_collider_clock") => replay.clock = Some(("display_frame", "budget")),
        _ => {}
    }
    replay
}
