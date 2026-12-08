//! Generates the OpenPBR parameter table from the checked-in specification copy.
use std::{env, fmt::Write, fs, path::Path};

/// Lower the private solver recipe to ordinary shader bindings and the
/// snapshot contract. Both outputs use the key of the same buffer input.
fn rigid_recipe(out: &Path) {
    use serde::Deserialize;
    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum Rollback { AttemptScratch }

    let path = "../../libraries/sim/rigid/compute.json";
    println!("cargo:rerun-if-changed={path}");
    let mut recipe: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let programs = recipe["programs"].clone();
    let mut policies = std::collections::BTreeMap::new();
    for (name, material) in recipe["materials"].as_object_mut().unwrap() {
        let unit = programs[material["program"].as_str().unwrap()]["program"].as_str().unwrap();
        let mut scratch = Vec::new();
        for (alias, input) in material["inputs"].as_object_mut().unwrap() {
            let Some(binding) = input.as_object_mut() else { continue };
            let Some(value) = binding.remove("rollback") else { continue };
            let policy: Rollback = serde_json::from_value(value)
                .unwrap_or_else(|e| panic!("rigid {name}.{alias} rollback: {e}"));
            assert!(binding.get("buffer").and_then(|v| v.as_str()).is_some(),
                "rigid {name}.{alias}: rollback requires a buffer binding");
            match policy { Rollback::AttemptScratch => scratch.push(alias.clone()) }
        }
        scratch.sort_unstable();
        let policy = policies.entry(unit).or_insert_with(|| scratch.clone());
        assert_eq!(policy, &scratch, "rigid {name}: conflicting rollback policy for {unit}");
    }
    let mut arms = String::new();
    for (unit, scratch) in policies {
        if !scratch.is_empty() {
            writeln!(arms, "{unit:?} => &{scratch:?},").unwrap();
        }
    }
    fs::write(out.join("rigid_compute.json"), serde_json::value_to_vec(&recipe).unwrap()).unwrap();
    fs::write(out.join("rigid_scratch.rs"), format!("match unit {{ {arms} _ => &[] }}")).unwrap();
}

/// Shared word layout for CPU receipt decoding and rigid compute kernels.
fn rigid_receipt(out: &Path) {
    const OFFSETS: &[(&str, u32)] = &[
        // Status notice groups contain first tick, body A, body B and cumulative count.
        ("FAIL_TICK", 0),
        ("FAIL_BODY", 1),
        ("FAIL_CODE", 2),
        ("FAIL_REQUIRED", 3),
        ("EXHAUSTED", 4),
        ("EXHAUSTED_ROOT", 8),
        ("UNCERTIFIED_SECONDS", 9),
        ("STATUS_WORDS", 10),
        // Work counters.
        ("SWEEPS", 0),
        ("MAX_SWEEPS", 1),
        ("MAX_PAIRS", 2),
        ("MAX_COLOURS", 3),
        ("MAX_LOCAL_SWEEPS", 4),
        ("IMPACT_VISITS", 5),
        ("EXHAUSTED_SWEEPS", 6),
        ("MERGES", 7),
        ("IMPACT_PAIRS", 8),
        ("WORK_WORDS", 9),
    ];
    let mut rust = String::new();
    let mut slang = String::new();
    for (name, offset) in OFFSETS {
        writeln!(rust, "pub const {name}: usize = {offset};").unwrap();
        writeln!(slang, "static const uint RIGID_{name} = {offset};").unwrap();
    }
    fs::write(out.join("rigid_receipt.rs"), rust).expect("write Rust receipt offsets");
    fs::write(out.join("rigid_receipt.slang"), slang).expect("write Slang receipt offsets");
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(vork_switch_fixture)");
    let dir = Path::new(&env::var("OUT_DIR").unwrap()).to_path_buf();
    rigid_recipe(&dir);
    rigid_receipt(&dir);
    println!("cargo:rerun-if-changed=src/starter.json");
    let starter = fs::read_to_string("src/starter.json").expect("read starter scene");
    let starter = starter.replace("{VERSION}", &env::var("CARGO_PKG_VERSION").unwrap());
    fs::write(Path::new(&env::var("OUT_DIR").unwrap()).join("starter.json"), starter)
        .expect("write release-pinned starter scene");
    // Explicit opt-in: directory layout must not change test admission.
    println!("cargo:rustc-check-cfg=cfg(vork_private_tests)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=VORK_PRIVATE_TESTS");
    if std::env::var("VORK_PRIVATE_TESTS").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=vork_private_tests");
    }
    let source = "openpbr-params.md";
    println!("cargo:rerun-if-changed={source}");
    let text = fs::read_to_string(source).expect("read openpbr-params.md");
    let mut out = String::from("&[\n");
    let mut table = String::from("&[\n");
    // The renderer's evaluated surface: the same parameters, same names, as WGSL.
    let mut fields = String::new();
    let mut defaults = Vec::new();
    // The same closure as a Slang module, for the Slang raster passes.
    let mut slang_fields = String::new();
    let mut slang_defaults = Vec::new();
    for line in text.lines() {
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        // | `identifier` | type | range | norm | default | unit | meaning |
        let Some(name) = cells
            .get(1)
            .and_then(|c| c.strip_prefix('`')?.strip_suffix('`'))
        else {
            continue;
        };
        let (kind, range, default) = (cells[2], cells[3], cells[5]);
        let unit = cells[6];
        let meaning = cells[7];
        let default_text = default;
        let approximated = cells.get(8).copied() == Some("Approximation only");
        let closure = !approximated && cells.get(8).copied() != Some("Input only");
        let supported = cells.get(8).copied().unwrap_or("") != "Closure only";
        let kind = match kind {
            "float" => "Float",
            "color3" => "Color3",
            "boolean" => "Bool",
            "vector3" => "Vector3",
            other => panic!("{name}: unknown OpenPBR type {other}"),
        };
        let numbers = |s: &str| -> Vec<f32> {
            s.trim_matches(|c| "()[]".contains(c))
                .split(',')
                .map(|x| match x.trim() {
                    "∞" => f32::INFINITY,
                    x => x.parse().unwrap_or_else(|_| panic!("{name}: number {x}")),
                })
                .collect()
        };
        let default = match kind {
            "Bool" => vec![f32::from(default == "true")],
            "Vector3" => vec![],
            _ => numbers(default),
        };
        let (min, max, open_min, open_max) = if matches!(kind, "Bool" | "Vector3") {
            (0., 1., false, false)
        } else {
            let range = range.trim_end_matches('³');
            let bounds = numbers(range);
            (
                bounds[0],
                bounds[1],
                range.starts_with('('),
                range.ends_with(')'),
            )
        };
        let wgsl = |v: &[f32]| {
            v.iter()
                .map(|x| format!("{x:?}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        let (ty, value) = match kind {
            "Float" => ("f32", wgsl(&default)),
            "Color3" => ("vec3<f32>", format!("vec3({})", wgsl(&default))),
            "Bool" => ("bool", (default[0] != 0.).to_string()),
            _ => (
                "vec3<f32>",
                if name.ends_with("tangent") {
                    "tangent"
                } else {
                    "normal"
                }
                .into(),
            ),
        };
        if closure {
            writeln!(fields, "    {name}:{ty},").unwrap();
            let slang_ty = match ty {
                "f32" => "float",
                "bool" => "bool",
                _ => "float3",
            };
            writeln!(slang_fields, "    public {slang_ty} {name};").unwrap();
            slang_defaults.push(value.replace("vec3(", "float3("));
            defaults.push(value);
        }
        let mut descriptor = String::new();
        writeln!(
            descriptor,
            "    OpenPbrParam {{ name: {name:?}, kind: OpenPbrKind::{kind}, default: &{default:?}, unit: {unit:?}, meaning: {meaning:?}, default_text: {default_text:?}, supported: {supported}, closure: {closure}, approximated: {approximated}, \
             min: {}, max: {}, open_min: {open_min}, open_max: {open_max} }},",
            f(min),
            f(max),
        )
        .unwrap();
        out.push_str(&descriptor);
        if !approximated { table.push_str(&descriptor); }
    }
    out.push(']');
    table.push(']');
    let count = out.matches("OpenPbrParam {").count();
    assert_eq!(
        count, 42,
        "41 OpenPBR parameters plus std cutoff, table has {count}"
    );
    fs::write(dir.join("openpbr.rs"), out).unwrap();
    fs::write(dir.join("openpbr_table.rs"), table).unwrap();
    // Renderer-only optical preparation; this is absent from the authored Slang ABI.
    // Zero denotes an unresolved interface (every physical IOR is positive).
    fields.push_str("    optical_ior:f32,\n");
    slang_fields.push_str("#ifndef VORK_UNIT_IOR\n    public float optical_ior;\n#endif\n");
    defaults.push("0.0".into());
    // Renderer-only material semantics. The authored program ABI is generated
    // separately by vork-slang and contains only the public OpenPBR fields.
    fields.push_str("    gltf_flags:u32,\n");
    defaults.push("0u".into());
    slang_fields.push_str("#ifndef VORK_NO_GLTF_TINT\n    public uint gltf_flags;\n#endif\n");
    let closure = dir.join("closure.wgsl");
    let wgsl = format!(
        "// Generated from openpbr-params.md: OpenPBR Surface 1.1.1.\n\
         struct Closure {{\n{fields}}};\n\
         // OpenPBR defaults; normals and tangents default to the unperturbed frame.\n\
         fn closure_defaults(normal:vec3<f32>,tangent:vec3<f32>)->Closure {{\n    return Closure({});\n}}\n",
        defaults.join(",")
    );
    fs::write(&closure, wgsl).unwrap();
    let slang = format!(
        "// Generated from openpbr-params.md: OpenPBR Surface 1.1.1.\n\
         module closure;\n\
         public struct Closure {{\n{slang_fields}}};\n\
         // OpenPBR defaults; normals and tangents default to the unperturbed frame.\n\
         public Closure closure_defaults(float3 normal, float3 tangent) {{\n    return Closure({}\n#ifndef VORK_UNIT_IOR\n,0.0\n#endif\n#ifndef VORK_NO_GLTF_TINT\n,0u\n#endif\n);\n}}\n",
        slang_defaults.join(",")
    );
    fs::write(dir.join("closure.slang"), slang).unwrap();
    // Dependents (the renderer's shader build) read it through DEP_VORK_OPENPBR_CLOSURE.
    println!("cargo:closure={}", closure.display());
}

fn f(x: f32) -> String {
    if x.is_infinite() {
        "f32::INFINITY".into()
    } else {
        format!("{x:?}")
    }
}
