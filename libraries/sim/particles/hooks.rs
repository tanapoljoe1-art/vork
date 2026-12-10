&[
    HookContract {
        name: "particle_force",
        slot: "force",
        signature: "public float3 force(Point p, Inputs i)",
        outputs: &["acceleration", "status"],
        adapter: include_str!("force.slang"),
        context: None,
        diagnostic: HookDiagnostic {
            fields: ["x", "y", "z"],
            fix: "return finite acceleration that integrates to a finite velocity",
            invalid: "invalid_particle_callback",
            unavailable: "particle_diagnostic_readback_failed",
        },
    },
    HookContract {
        name: "particle_source",
        slot: "source",
        signature: "public ParticleBirth source(Point p, Inputs i)",
        outputs: &["position", "velocity", "alive", "size", "color", "temperature", "emission", "status"],
        adapter: include_str!("source.slang"),
        context: None,
        diagnostic: HookDiagnostic {
            fields: ["birth", "birth", "birth"],
            fix: "return finite particle attributes and a positive size",
            invalid: "invalid_particle_callback",
            unavailable: "particle_diagnostic_readback_failed",
        },
    },
]
