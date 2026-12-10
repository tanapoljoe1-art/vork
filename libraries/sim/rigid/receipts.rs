&[
    ReceiptContract {
        name: "rigid",
        status_binding: "ccd_status",
        words: crate::libraries::rigid_receipt::STATUS_WORDS as u32,
        suppressed_by_take_capture: true,
        line_only_codes: &[],
        readback_error_code: "rigid_diagnostic_readback_failed",
        on_readback_error: |error, occurrence, program| ReceiptDiagnostic {
            code: "rigid_diagnostic_readback_failed",
            payload: serde_json::json!({
                "occurrence": occurrence,
                "program": program,
                "status": "ccd_status",
                "tick": null,
            }),
            message: format!("rigid contact status ccd_status unavailable, tick unknown ({error})"),
        },
        failure_reason: Some(|code, required| {
            if required > 0 {
                let storage = if code == 0 { "pairs" } else { "clip vertices per polygon" };
                return format!("rigid contact storage needs {required} {storage}");
            }
            match code {
                2 => "collider world transform has a degenerate basis; use a finite, nonsingular transform",
                3 => "collider centre is nonfinite in world space; reduce the collider or ancestor transforms",
                4 => "integrated velocity is nonfinite; check initial velocity, gravity, and applied acceleration or reduce dt",
                5 => "invalid collision BVH range or escape; regenerate the rigid solver's collision buffers",
                _ => "simulation reported an unknown failure code",
            }
            .to_owned()
        }),
        decode: |words, occurrence, reported, exhausted_reported| {
            use crate::libraries::rigid_receipt as layout;
            use std::sync::atomic::Ordering;

            let mut out = Vec::new();
            let [tick, body, code, required] = words[layout::FAIL_TICK..layout::EXHAUSTED] else {
                unreachable!()
            };
            let [first, a, b, count] = words[layout::EXHAUSTED..layout::EXHAUSTED + 4] else {
                unreachable!()
            };
            if first != u32::MAX && !exhausted_reported.swap(true, Ordering::Relaxed) {
                let root = words[layout::EXHAUSTED_ROOT];
                let uncertified = words[layout::UNCERTIFIED_SECONDS];
                let bodies: Vec<_> = [a, b].into_iter().filter(|&id| id != u32::MAX).collect();
                let named = match bodies[..] {
                    [a, b] => format!("rows {a} and {b}"),
                    [a] => format!("row {a}"),
                    _ => "an unknown pair".to_owned(),
                };
                let rows = "numbers follow the body list, larger ones are collider elements";
                let seconds = f32::from_bits(uncertified);
                out.push(ReceiptDiagnostic {
                    code: "rigid_sweeps_exhausted",
                    payload: serde_json::json!({
                        "occurrence": occurrence,
                        "tick": first,
                        "bodies": bodies,
                        "components": count,
                        "component": root,
                        "uncertified_seconds": seconds,
                    }),
                    message: format!(
                        "tick {first}: component {root}, limited by {named}, could not certify more motion and advanced \
                         {seconds} seconds uncertified ({count} exhausted component(s) so far; {rows})"
                    ),
                });
            }
            if tick != u32::MAX && !reported.swap(true, Ordering::Relaxed) {
                if required > 0 {
                    let storage = if code == 0 { "pairs" } else { "clip vertices per polygon" };
                    out.push(ReceiptDiagnostic {
                        code: "rigid_contact_capacity",
                        payload: serde_json::json!({
                            "occurrence": occurrence,
                            "tick": tick,
                            "required": required,
                            "storage": storage,
                        }),
                        message: format!(
                            "rigid contact storage needs {required} {storage}; held the last certified pose"
                        ),
                    });
                } else {
                    let (warning, reason) = match code {
                        2 => (
                            "rigid_degenerate_collider",
                            "collider world transform has a degenerate basis; use a finite, nonsingular transform",
                        ),
                        3 => (
                            "rigid_nonfinite_collider_centre",
                            "collider centre is nonfinite in world space; reduce the collider or ancestor transforms",
                        ),
                        4 => (
                            "rigid_nonfinite_velocity",
                            "integrated velocity is nonfinite; check initial velocity, gravity, and applied acceleration or reduce dt",
                        ),
                        5 => (
                            "rigid_invalid_bvh",
                            "invalid collision BVH range or escape; regenerate the rigid solver's collision buffers",
                        ),
                        _ => ("rigid_unknown_failure", "simulation reported an unknown failure code"),
                    };
                    out.push(ReceiptDiagnostic {
                        code: warning,
                        payload: serde_json::json!({
                            "occurrence": occurrence,
                            "tick": tick,
                            "body": body,
                        }),
                        message: format!(
                            "tick {tick}, element {body}: {reason}; held the last certified pose"
                        ),
                    });
                }
            }
            out
        },
    },
]
