&[
    ReplayContract {
        programs: &["sim/sparse_collider_midpoint"],
        replay: Replay {
            sample: Sample::Midpoint,
            ..Replay::DEFAULT
        },
    },
    ReplayContract {
        programs: &["sim/sparse_collider_incoming"],
        replay: Replay {
            sample: Sample::Incoming,
            ..Replay::DEFAULT
        },
    },
    ReplayContract {
        programs: &["sim/sparse_collider_vertices"],
        replay: Replay {
            sample: Sample::Outgoing,
            pose: Some(PoseInput {
                geometry: "collider",
                reset: "reset_pose",
                speed: "motion",
            }),
            ..Replay::DEFAULT
        },
    },
    ReplayContract {
        programs: &["sim/sparse_collider_clock"],
        replay: Replay {
            clock: Some(("display_frame", "budget")),
            ..Replay::DEFAULT
        },
    },
    ReplayContract {
        programs: &["sim/sparse_reserve_rows"],
        replay: Replay {
            row_reservation: Some("required"),
            ..Replay::DEFAULT
        },
    },
]
