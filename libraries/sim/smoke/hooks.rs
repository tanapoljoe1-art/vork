{
    const CONTEXT: HookContext = HookContext {
        source: include_str!("adapters/context.slang"),
        define_if_bound: &[
            ("__vork_sim_high", "#define SMOKE_OPEN\n"),
            ("__vork_sim_callback_delta", "#define SMOKE_FINE_CALLBACK_DELTA\n"),
        ],
        tile_binding: "__vork_sim_keys",
    };
    &[
        HookContract {
            name: "smoke_source",
            slot: "source",
            signature: "public SmokeRate source(Cell c, Inputs i)",
            outputs: &["rates", "status"],
            adapter: include_str!("adapters/source.slang"),
            context: Some(&CONTEXT),
            diagnostic: HookDiagnostic {
                fields: ["density", "temperature", "fuel"],
                fix: "return finite rates with nonnegative density and fuel; skipped the invalid channel",
                invalid: "invalid_smoke_callback",
                unavailable: "smoke_diagnostic_readback_failed",
            },
        },
        HookContract {
            name: "smoke_modifier",
            slot: "modifier",
            signature: "public SmokeValues modifier(Cell c, SmokeRate rate, Inputs i)",
            outputs: &["density", "temperature", "out_fuel", "callback_delta", "status"],
            adapter: include_str!("adapters/modifier.slang"),
            context: Some(&CONTEXT),
            diagnostic: HookDiagnostic {
                fields: ["density", "temperature", "fuel"],
                fix: "return finite nonnegative smoke values",
                invalid: "invalid_smoke_callback",
                unavailable: "smoke_diagnostic_readback_failed",
            },
        },
        HookContract {
            name: "smoke_force",
            slot: "force",
            signature: "public float3 force(Cell c, Inputs i)",
            outputs: &["v2", "high2", "status"],
            adapter: include_str!("adapters/force.slang"),
            context: Some(&CONTEXT),
            diagnostic: HookDiagnostic {
                fields: ["x", "y", "z"],
                fix: "return finite acceleration that integrates to a finite velocity",
                invalid: "invalid_smoke_callback",
                unavailable: "smoke_diagnostic_readback_failed",
            },
        },
    ]
}
