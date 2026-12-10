&[
    ReceiptContract {
        name: "smoke_open_floor",
        status_binding: "open_floor_status",
        words: 1,
        suppressed_by_take_capture: false,
        line_only_codes: &["smoke_fire_at_open_floor"],
        readback_error_code: "smoke_diagnostic_readback_failed",
        on_readback_error: |error, occurrence, program| ReceiptDiagnostic {
            code: "smoke_diagnostic_readback_failed",
            payload: serde_json::json!({
                "occurrence": occurrence,
                "program": program,
                "face": "y_min",
            }),
            message: format!("open-floor diagnostic unavailable ({error})"),
        },
        failure_reason: None,
        decode: |words, occurrence, reported, _| {
            use std::sync::atomic::Ordering;

            let tick = words[0];
            if tick != u32::MAX && !reported.swap(true, Ordering::Relaxed) {
                vec![ReceiptDiagnostic {
                    code: "smoke_fire_at_open_floor",
                    payload: serde_json::json!({
                        "occurrence": occurrence,
                        "tick": tick,
                        "face": "y_min",
                    }),
                    message: format!(
                        "{occurrence}: ambient air is entering through the open floor (y_min) where fuel is present before ignition. Add a closed collider slab spanning the floor, with its top less than half a cell above the floor plane and its bottom at least one cell below it."
                    ),
                }]
            } else {
                Vec::new()
            }
        },
    },
]
