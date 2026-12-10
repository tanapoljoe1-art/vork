&[
    HookContract {
        name: "rigid_force",
        slot: "force",
        signature: "public float3 force(Point p, Inputs i)",
        outputs: &["acceleration", "status"],
        adapter: include_str!("adapters/force.slang"),
        context: None,
        diagnostic: HookDiagnostic {
            fields: ["x", "y", "z"],
            fix: "return finite acceleration that integrates to a finite velocity",
            invalid: "invalid_rigid_callback",
            unavailable: "rigid_diagnostic_readback_failed",
        },
    },
]
