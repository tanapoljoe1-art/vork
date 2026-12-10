&[
    ReplayContract {
        programs: &["sim/rigid_sample_collider"],
        replay: Replay {
            sample: Sample::End,
            trajectory_sampler: Some(TrajectorySampler {
                geometries: "colliders",
                first_row: "body",
                local_centre: "local_centre",
                link: "start_position",
            }),
            ..Replay::DEFAULT
        },
    },
    ReplayContract {
        programs: &["sim/rigid_prepare_contacts", "sim/rigid_prepare_contacts_world"],
        replay: Replay {
            trajectory_consumer: Some(TrajectoryConsumer {
                link: "start_position",
                ranges: "motion_range",
                keys: "motion_keys",
                bound_radius: "bound_radius",
                sphere_radius: "sphere_radius",
                tolerance_input: "slop",
                tolerance_scale: 0.125,
            }),
            event_stream: Some(EventStream {
                count: "event_count",
                epochs: "event_epoch",
                payload: "event_words",
                row_bytes: 80,
            }),
            ..Replay::DEFAULT
        },
    },
    ReplayContract {
        programs: &["sim/rigid_dense_colour"],
        replay: Replay {
            indirect: Some(IndirectDispatch {
                buffer: "dense_dispatch",
                slot_input: "indirect_slot",
                gate: Some(("dense_counts", 99)),
                gate_read_on: Some(("phase", 15.0)),
            }),
            ..Replay::DEFAULT
        },
    },
    ReplayContract {
        programs: &[
            "sim/rigid_dense_solve",
            "sim/rigid_dense_solve_world",
        ],
        replay: Replay {
            indirect: Some(IndirectDispatch {
                buffer: "dense_dispatch",
                slot_input: "indirect_slot",
                gate: Some(("dense_counts", 99)),
                gate_read_on: None,
            }),
            ..Replay::DEFAULT
        },
    },
]
