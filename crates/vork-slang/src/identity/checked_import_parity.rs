use super::*;
use filesystem::CheckedImport;

const GOOD: &str = "import helper;\n\
    RWStructuredBuffer<float> result;\n\
    [shader(\"compute\")][numthreads(1,1,1)]\n\
    void vork_entry() { result[0] = imported(1.0); }\n";
const HELPER: &str = "\npublic float imported(float x) { return x * 2.0; }\n";

struct Fixture {
    compiler: Compiler,
    work: Workspace,
    source: PathBuf,
    depfile: PathBuf,
}

impl Fixture {
    fn new() -> Result<Self> {
        let work = Workspace::new()?;
        let source = work.0.join(filesystem::PROGRAM_FILENAME);
        let depfile = work.0.join("out.d");
        fs::write(work.0.join("helper.slang"), HELPER)?;
        fs::write(&source, GOOD)?;
        Ok(Self {
            compiler: Compiler::discover(),
            work,
            source,
            depfile,
        })
    }

    fn command(&self, target: &str, code: Option<&Path>) -> Command {
        self.command_with_paths(target, code, &self.source, &self.work.0)
    }

    fn command_with_paths(
        &self,
        target: &str,
        code: Option<&Path>,
        source: &Path,
        include: &Path,
    ) -> Command {
        let mut command = Command::new(&self.compiler.executable);
        command.current_dir(&self.work.0).arg(source);
        command.arg(INITIALIZATION).arg("-I").arg(include);
        command.args([
            "-target",
            target,
            "-entry",
            "vork_entry",
            "-stage",
            "compute",
        ]);
        command
            .args(["-notes-disable", "88"])
            .arg("-depfile")
            .arg(&self.depfile);
        if let Some(code) = code {
            command.arg("-o").arg(code);
        } else {
            command.args(["-no-codegen", "-dump-ast"]);
        }
        command
    }

    fn checked_capture(
        &self,
        command: &mut Command,
        mode: CheckedImport<'_>,
    ) -> Result<((std::process::Output, Snapshot), Vec<u8>)> {
        let work = if matches!(mode, CheckedImport::Identity) {
            crate::compile_memory::SlangWork::Frontend
        } else {
            crate::compile_memory::SlangWork::Codegen(crate::compile_memory::SlangStage::Default)
        };
        filesystem::checked_route(|| {
            capture_unit_command(&self.work, command, &self.depfile, Some(mode), work)
        })
    }

    fn assert_codegen(&self, command: &mut Command, output: &Path, expected: &[u8]) -> Result<()> {
        let work = crate::compile_memory::SlangWork::Codegen(crate::compile_memory::SlangStage::Default);
        let (baseline, ordinary) = capture_command(&self.work, command, &self.depfile, work)?;
        let code = fs::read(output)?;
        let dependencies = fs::read(&self.depfile)?;
        fs::remove_file(output)?;
        fs::remove_file(&self.depfile)?;

        let ((result, checked), route) = self.checked_capture(command, CheckedImport::Wrapper)?;
        assert_eq!(route, expected, "{command:?}");
        assert_eq!(result.stdout, baseline.stdout);
        assert_eq!(result.stderr, baseline.stderr);
        assert!(fs::read(output)? == code, "code differs for {command:?}");
        assert_eq!(fs::read(&self.depfile)?, dependencies);
        self.assert_snapshot_parity(checked, &ordinary, matches!(expected, b"fresh" | b"reused"))
    }

    fn assert_snapshot_parity(
        &self,
        checked: Snapshot,
        ordinary: &Snapshot,
        checked_codegen: bool,
    ) -> Result<()> {
        assert_eq!(checked.files, ordinary.files);
        assert_eq!(checked.resolved, ordinary.resolved);
        assert_eq!(
            serde_json::to_value(checked.receipt(&self.work, Vec::new()))?,
            serde_json::to_value(ordinary.receipt(&self.work, Vec::new()))?,
        );
        let mut expected = ordinary.observations.clone();
        if checked_codegen {
            // Checked codegen supplies the generated root's bytes directly.
            // These two local probes do not participate in the receipt.
            for op in [1, 2] {
                assert!(
                    expected
                        .remove(&filesystem::Query {
                            op,
                            path: self.source.clone()
                        })
                        .is_some()
                );
            }
        }
        assert_eq!(checked.observations, expected);
        Ok(())
    }
}

#[test]
fn checked_import_codegen_parity() -> Result<()> {
    filesystem::isolate_worker(|| {
        let fixture = Fixture::new()?;
        for target in ["spirv", "metal", "wgsl"] {
            let output = fixture.work.0.join(format!("out.{target}"));
            let mut command = fixture.command(target, Some(&output));
            if target == "metal" {
                command.args(["-line-directive-mode", "none"]);
            }
            fixture.assert_codegen(&mut command, &output, b"fresh")?;
        }
        Ok(())
    })
}

#[test]
fn checked_import_diagnostic_parity() -> Result<()> {
    filesystem::isolate_worker(|| {
        let fixture = Fixture::new()?;
        let output = fixture.work.0.join("out.wgsl");
        for mode in [
            CheckedImport::Identity,
            CheckedImport::Wrapper,
            CheckedImport::Effects,
        ] {
            let code = if matches!(mode, CheckedImport::Identity) {
                None
            } else {
                Some(output.as_path())
            };
            let mut command = fixture.command("wgsl", code);
            for warning in [false, true] {
                let helper = fixture.work.0.join("helper.slang");
                fs::write(&fixture.source, GOOD)?;
                fs::write(&helper, HELPER)?;
                if warning {
                    fs::write(
                        &helper,
                        format!("#warning parity warning from import\n{HELPER}"),
                    )?;
                } else {
                    // Warm the import cache before the bad call, so fallback must
                    // still identify the declaration from the retained import.
                    let ((warm, _), route) = fixture.checked_capture(&mut command, mode)?;
                    assert!(warm.status.success());
                    assert_eq!(route, b"fresh");
                    fs::write(
                        &fixture.source,
                        GOOD.replace("imported(1.0)", "imported(1.0, 2.0)"),
                    )?;
                }

                let work = if matches!(mode, CheckedImport::Identity) {
                    crate::compile_memory::SlangWork::Frontend
                } else {
                    crate::compile_memory::SlangWork::Codegen(crate::compile_memory::SlangStage::Default)
                };
                let (ordinary, ordinary_observations) = filesystem::compile(&command, None, work)?;
                let ((checked, checked_observations), route) =
                    filesystem::checked_route(|| filesystem::compile_unit(&command, None, Some(mode), work))?;
                assert_eq!(route, b"ordinary");
                assert_eq!(checked.status, ordinary.status);
                assert_eq!(checked.status.success(), warning);
                assert_eq!(checked.stdout, ordinary.stdout);
                assert_eq!(checked.stderr, ordinary.stderr);
                assert_eq!(checked_observations, ordinary_observations);

                let diagnostic = std::str::from_utf8(&ordinary.stderr)?;
                let expected: &[&str] = if warning {
                    &[
                        "warning",
                        "helper.slang:1:",
                        "#warning parity warning from import",
                        "^",
                    ]
                } else {
                    &[
                        "error",
                        "program.slang:4:",
                        "imported(1.0, 2.0)",
                        "helper.slang:2:",
                        "public float imported(float x)",
                        "^",
                    ]
                };
                for excerpt in expected {
                    assert!(
                        diagnostic.contains(excerpt),
                        "missing {excerpt:?} in\n{diagnostic}"
                    );
                }
            }
        }
        Ok(())
    })
}

#[test]
fn checked_import_identity_parity() -> Result<()> {
    filesystem::isolate_worker(|| {
        let fixture = Fixture::new()?;
        let mut command = fixture.command("wgsl", None);
        let (baseline, ordinary) = capture_command(
            &fixture.work,
            &mut command,
            &fixture.depfile,
            crate::compile_memory::SlangWork::Frontend,
        )?;
        assert!(
            ordinary
                .observations
                .iter()
                .any(|(query, value)| query.op == 2 && value.is_none())
        );
        for expected in [b"fresh".as_slice(), b"reused"] {
            let ((output, snapshot), route) =
                fixture.checked_capture(&mut command, CheckedImport::Identity)?;
            assert_eq!(route, expected);
            assert_eq!(output.stdout, baseline.stdout);
            assert_eq!(output.stderr, baseline.stderr);
            fixture.assert_snapshot_parity(snapshot, &ordinary, false)?;
        }
        let modules = [("program", GOOD), ("helper", HELPER)];
        let prepare = || {
            fixture.compiler.prepare_identity(
                &modules,
                "program",
                &[],
                &["-target", "wgsl"],
                Some(true),
                None,
                &BTreeMap::new(),
                crate::compile_memory::SlangStage::Default,
            )
        };
        let baseline = filesystem::ordinary_only(prepare)?;
        let (checked, route) = filesystem::checked_route(prepare)?;
        assert_eq!(route, b"reused");
        assert_eq!(checked.identity(), baseline.identity());
        assert_eq!(
            serde_json::to_value(checked.receipt())?,
            serde_json::to_value(baseline.receipt())?
        );
        Ok(())
    })
}

#[test]
fn checked_import_probe_parity() -> Result<()> {
    filesystem::isolate_worker(|| {
        let compiler = Compiler::discover();
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let simple = r#"
import vork;
import std.color;
import blender.nodes;
struct Inputs {
    float3 base_color = float3(0.5, 0.25, 0.1);
    float roughness = 0.4;
    Image albedo;
};
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.base_color = inputs.base_color;
    c.specular_roughness = inputs.roughness;
    return c;
}
float3 displace(DisplacementContext ctx, Inputs inputs) { return float3(0.); }
"#;
        let origin = Path::new("probe-parity.slang");
        let prepared = compiler.prepare_program(&abi, simple, origin)?;
        let bound = prepared.compiler();
        let (ordinary_inputs, ordinary_decls) =
            filesystem::ordinary_only(|| bound.reflect_program(&abi, simple, origin))?;
        let ((checked_inputs, checked_decls), route) =
            filesystem::checked_route(|| bound.reflect_program(&abi, simple, origin))?;
        assert_eq!(route, b"reused", "probe should reuse identity's checked session");
        assert_eq!(
            serde_json::to_value(&checked_inputs)?,
            serde_json::to_value(&ordinary_inputs)?
        );
        for stage in ["surface", "medium", "displace", "aov", "lit", "compute", "vork_entry"] {
            assert_eq!(
                checked_decls.contains(stage),
                ordinary_decls.contains(stage),
                "stage declaration mismatch for {stage}"
            );
        }
        assert_eq!(checked_decls, ordinary_decls);

        // Enum inputs must fall back cleanly to the AST dump and recover exact enum metadata.
        let with_enum = r#"
import vork;
enum Finish { Matte = 17, Glossy = -3 };
struct Inputs { Finish finish = Finish::Glossy; float rough = 0.2; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.base_weight = float(int(inputs.finish));
    c.specular_roughness = inputs.rough;
    return c;
}
"#;
        let prepared_enum = compiler.prepare_program(&abi, with_enum, Path::new("probe-enum.slang"))?;
        let bound_enum = prepared_enum.compiler();
        let (ordinary_enum, ordinary_enum_decls) =
            filesystem::ordinary_only(|| bound_enum.reflect_program(&abi, with_enum, Path::new("probe-enum.slang")))?;
        let ((checked_enum, checked_enum_decls), enum_route) =
            filesystem::checked_route(|| bound_enum.reflect_program(&abi, with_enum, Path::new("probe-enum.slang")))?;
        assert_eq!(enum_route, b"ordinary");
        assert_eq!(
            serde_json::to_value(&checked_enum)?,
            serde_json::to_value(&ordinary_enum)?
        );
        assert_eq!(checked_enum_decls, ordinary_enum_decls);
        Ok(())
    })
}

#[test]
fn checked_import_eval_unit_parity() -> Result<()> {
    filesystem::isolate_worker(|| {
        let compiler = Compiler::discover();
        let helper = "public float shared_gain(float x) { return x * 3.0; }\n";
        let mat1 = "import helper;\npublic float eval_mat(float x) { return shared_gain(x) + 1.0; }\n";
        let mat2 = "import helper;\npublic float eval_mat(float x) { return shared_gain(x) + 2.0; }\n";
        let mat1_edited =
            "import helper;\npublic float eval_mat(float x) { return shared_gain(x) + 9.0; }\n";
        let unit = |name: &str| {
            format!(
                "import {name};\n\
                 RWStructuredBuffer<float> result;\n\
                 [shader(\"compute\")][numthreads(1,1,1)]\n\
                 void camera_program_eval() {{ result[0] = eval_mat(1.0); }}\n"
            )
        };

        for (target, extra) in [
            ("spirv", &["-target", "spirv"][..]),
            ("metal", &["-target", "metal", "-line-directive-mode", "none"][..]),
        ] {
            let cases: &[(&str, &str, &[u8])] = &[
                ("program_1", mat1, b"fresh"),
                ("program_2", mat2, b"reused"),
                // Same dynamic module name with new bytes must invalidate, not serve stale IR.
                ("program_1", mat1_edited, b"fresh"),
            ];
            for &(mat_name, mat_src, expected_route) in cases {
                let root_src = unit(mat_name);
                let modules = [
                    ("camera_program_eval_unit", root_src.as_str()),
                    (mat_name, mat_src),
                    ("helper", helper),
                ];
                let identities = BTreeMap::from([(
                    mat_name.to_string(),
                    blake3::hash(mat_src.as_bytes()).as_bytes().to_vec(),
                )]);
                let run = || {
                    compiler.prepare_identified_modules(
                        &modules,
                        "camera_program_eval_unit",
                        &[("camera_program_eval", "compute")],
                        extra,
                        &identities,
                    )
                };
                let ord = filesystem::ordinary_only(run)?;
                let (chk, route) = filesystem::checked_route(run)?;
                assert_eq!(
                    route, expected_route,
                    "target={target} mat={mat_name} unexpected route"
                );
                assert_eq!(chk.identity(), ord.identity());
                assert_eq!(
                    serde_json::to_value(chk.receipt())?,
                    serde_json::to_value(ord.receipt())?,
                );
                assert!(chk.captured_code.is_some());
                assert!(
                    chk.captured_code == ord.captured_code,
                    "compiled {target} code differed for {mat_name}"
                );
            }
        }
        Ok(())
    })
}

#[test]
fn checked_import_root_limit_and_fallback() -> Result<()> {
    filesystem::isolate_worker(|| {
        let fixture = Fixture::new()?;
        let output = fixture.work.0.join("out.wgsl");
        let mut command = fixture.command("wgsl", Some(&output));
        for index in 1..=131 {
            let source = GOOD.replace("imported(1.0)", &format!("imported({index}.0)"));
            let source = if index == 130 {
                format!(
                    "// __vork_checked_ is reserved by this worker
{source}"
                )
            } else {
                source
            };
            fs::write(&fixture.source, source)?;
            let expected: &[u8] = match index {
                1 | 129 | 131 => b"fresh",
                130 => b"ordinary",
                _ => b"reused",
            };
            fixture.assert_codegen(&mut command, &output, expected)?;
        }
        Ok(())
    })
}

#[test]
fn checked_import_native_path_material_parity() -> Result<()> {
    filesystem::isolate_worker(|| {
        let compiler = Compiler::discover();
        let shared_helper = "public float shared_scale(float x) { return x * 3.0; }\n";
        let mat_a = "import shared_helper;\npublic float eval_a(float x) { return shared_scale(x) + 1.0; }\n";
        let mat_b = "import shared_helper;\npublic float eval_b(float x) { return shared_scale(x) + 2.0; }\n";
        let mat_a_v2 = "import shared_helper;\npublic float eval_a(float x) { return shared_scale(x) + 9.0; }\n";
        let root_for = |target: &str, mat: &str, call: &str| {
            if target == "metal" {
                format!(
                    "import {mat};\nRWStructuredBuffer<float> out_buf;\n[shader(\"compute\")][numthreads(1,1,1)]\nvoid path_material() {{ out_buf[0] = {call}(2.0); }}\n"
                )
            } else {
                format!(
                    "import {mat};\nstruct Payload {{ float v; }};\n[shader(\"callable\")]\nvoid path_material(inout Payload p) {{ p.v = {call}(p.v); }}\n"
                )
            }
        };
        for target in ["metal", "spirv"] {
            let (args, stage): (Vec<&str>, &str) = if target == "metal" {
                (vec!["-target", "metal", "-line-directive-mode", "none"], "compute")
            } else {
                (vec!["-target", "spirv", "-profile", "spirv_1_5"], "callable")
            };
            let cases = [
                ("program_aaa", mat_a, "eval_a", b"fresh".as_slice()),
                ("program_bbb", mat_b, "eval_b", b"reused".as_slice()),
                // Reusing the same material module name must refresh the session cleanly.
                ("program_aaa", mat_a_v2, "eval_a", b"fresh".as_slice()),
            ];
            for (name, mat_src, call, expected_route) in cases {
                let root = root_for(target, name, call);
                let modules = [
                    ("path_material", root.as_str()),
                    ("shared_helper", shared_helper),
                    (name, mat_src),
                ];
                let mut ids = BTreeMap::new();
                ids.insert(name.to_owned(), format!("id-{name}-{call}").into_bytes());
                let prepare = || {
                    compiler.prepare_identified_modules(
                        &modules,
                        "path_material",
                        &[("path_material", stage)],
                        &args,
                        &ids,
                    )
                };
                let baseline = filesystem::ordinary_only(prepare)?;
                let (checked, route) = filesystem::checked_route(prepare)?;
                assert_eq!(route, expected_route, "target={target} module={name}");
                assert_eq!(checked.compile()?, baseline.compile()?, "code differs for {target}/{name}");
                assert_eq!(checked.identity(), baseline.identity(), "identity differs for {target}/{name}");
                assert_eq!(
                    serde_json::to_value(checked.receipt())?,
                    serde_json::to_value(baseline.receipt())?,
                    "receipt differs for {target}/{name}"
                );
            }
        }
        Ok(())
    })
}

#[cfg(windows)]
#[test]
fn checked_import_windows_paths_parity() -> Result<()> {
    let fixture = Fixture::new()?;
    let output = fixture.work.0.join("out.wgsl");
    let canonical = filesystem::compiler_path(&fixture.source);
    let windows = canonical.replace('/', "\\");
    let mixed = format!(
        "{}/{}",
        canonical.rsplit_once('/').unwrap().0.replace('/', "\\"),
        filesystem::PROGRAM_FILENAME
    );
    let include = filesystem::compiler_path(&fixture.work.0);
    for (source, include, expected) in [
        (&windows, include.clone(), b"fresh".as_slice()),
        (&mixed, include.replace('/', "\\"), b"reused"),
    ] {
        let mut command = fixture.command_with_paths(
            "wgsl",
            Some(&output),
            Path::new(source),
            Path::new(&include),
        );
        fixture.assert_codegen(&mut command, &output, expected)?;
    }
    Ok(())
}

#[test]
fn checked_import_does_not_leak_unrelated_module_probes() -> Result<()> {
    filesystem::isolate_worker(|| {
        let compiler = Compiler::discover();
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let root = std::env::temp_dir().join(format!(
            "vork-checked-probe-isolation-{}",
            std::process::id()
        ));
        fs::create_dir_all(&root)?;
        let mat_a = "import vork; import std.color; struct Inputs { float a = 0.5; }; Closure surface(ShadingContext ctx, Inputs inp) { Closure c = {}; c.base_color = color_to_hsv(float3(inp.a)); return c; }";
        let mat_b = "import vork; struct Inputs { float b = 0.25; }; Closure surface(ShadingContext ctx, Inputs inp) { Closure c = {}; c.base_color = float3(inp.b); return c; }";
        let origin_a = root.join("mat_a.slang");
        let origin_b = root.join("mat_b.slang");

        let prep_b = compiler.prepare_program(&abi, mat_b, &origin_b)?;
        let _prep_a = compiler.prepare_program(&abi, mat_a, &origin_a)?;
        // Re-preparing mat_b on the session that now also holds std.color from mat_a
        // must produce the exact same observation set (no std/color probes leaked).
        let (prep_b_reused, route) = filesystem::checked_route(|| {
            compiler.prepare_program(&abi, mat_b, &origin_b)
        })?;
        assert_eq!(route, b"reused");
        prep_b_reused.receipt().verify_proof(&prep_b.receipt())?;
        // Reflecting mat_b must likewise pass verify_proof with zero fallback.
        let ((_, decls), route) = filesystem::checked_route(|| {
            prep_b.compiler().reflect_program(&abi, mat_b, &origin_b)
        })?;
        assert_eq!(route, b"reused");
        assert!(decls.contains("surface"));
        let _ = fs::remove_dir_all(&root);
        Ok(())
    })
}

#[test]
fn checked_import_idprobe_and_dual_surface_parity() -> Result<()> {
    filesystem::isolate_worker(|| {
        let compiler = Compiler::discover();
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let closure_a = r#"
import vork;
import std.color;
import blender.nodes;
struct Inputs { float3 albedo = float3(0.4, 0.2, 0.1); float rough = 0.3; };
Closure surface(ShadingContext ctx, Inputs inp) {
    Closure c = {};
    c.base_color = color_to_hsv(inp.albedo);
    c.specular_roughness = inp.rough;
    return c;
}
"#;
        let closure_b = r#"
import vork;
struct Inputs { float3 albedo = float3(0.7, 0.5, 0.3); float coat = 0.25; };
Closure surface(ShadingContext ctx, Inputs inp) {
    Closure c = {};
    c.base_color = inp.albedo;
    c.coat_weight = inp.coat;
    return c;
}
"#;
        let blend_mat = r#"
import vork;
struct Inputs { float3 a = float3(0.8, 0.1, 0.1); float3 b = float3(0.1, 0.2, 0.8); float fac = 0.4; };
Blend surface(ShadingContext ctx, Inputs inp) {
    Closure c0 = {}; c0.base_color = inp.a;
    Closure c1 = {}; c1.base_color = inp.b; c1.specular_roughness = 0.2;
    return blend(c0, c1, inp.fac);
}
"#;
        let hair_mat = r#"
import vork;
struct Inputs { float3 color = float3(0.2, 0.1, 0.05); float rough = 0.35; };
Hair surface(ShadingContext ctx, Inputs inp) {
    Hair h = {};
    h.color = inp.color;
    h.roughness = inp.rough;
    return h;
}
"#;
        for (name, src, tag) in [
            ("dual_closure_a.slang", closure_a, "c0"),
            ("dual_closure_b.slang", closure_b, "c1"),
            ("dual_blend.slang", blend_mat, "b0"),
            ("dual_hair.slang", hair_mat, "h0"),
        ] {
            let origin = Path::new(name);
            let prep = compiler.prepare_program(&abi, src, origin)?;
            let roots = compiler.program_input_roots(origin)?;
            assert!(
                prep.receipt().closed(&roots).is_some(),
                "{name}: receipt must remain closed for alias deduplication (obs={:?})",
                prep.receipt().observations
            );
            let idprobe_refl = prep
                .reflection()
                .cloned()
                .expect("@idprobe should capture reflection for standard surface materials");
            let bound = prep.compiler();
            let ord_refl = filesystem::ordinary_only(|| bound.reflect_program(&abi, src, origin))?;
            assert_eq!(
                serde_json::to_value(&idprobe_refl.0)?,
                serde_json::to_value(&ord_refl.0)?,
                "{name}: @idprobe InputLayout mismatch"
            );
            assert_eq!(idprobe_refl.1, ord_refl.1, "{name}: @idprobe decls mismatch");

            let ord_prog = filesystem::ordinary_only(|| {
                bound.compile_reflected_surface(&abi, src, origin, tag, Some(ord_refl.clone()))
            })?;
            let (chk_prog, route) = filesystem::checked_route(|| {
                bound.compile_reflected_surface(&abi, src, origin, tag, Some(idprobe_refl.clone()))
            })?;
            assert_ne!(route, b"ordinary", "{name}: fell back to ordinary");
            assert_eq!(chk_prog.capabilities, ord_prog.capabilities, "{name}: capabilities mismatch");
            assert_eq!(chk_prog.wgsl, ord_prog.wgsl, "{name}: WGSL mismatch");
            assert_eq!(chk_prog.slang, ord_prog.slang, "{name}: slang mismatch");
            assert_eq!(
                chk_prog.effect_probe()?.capabilities(&[]),
                ord_prog.effect_probe()?.capabilities(&[]),
                "{name}: effect probe capabilities mismatch"
            );
            assert_eq!(
                chk_prog.effect_probe()?.spectral_requirement(&[]),
                ord_prog.effect_probe()?.spectral_requirement(&[]),
                "{name}: spectral requirement mismatch"
            );
        }
        Ok(())
    })
}

#[test]
fn checked_import_display_agx_verify_proof() -> Result<()> {
    filesystem::isolate_worker(|| {
        let compiler = Compiler::discover();
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let agx_src = crate::module_source("std/agx")
            .ok_or_else(|| anyhow::anyhow!("missing std/agx"))?;
        let origin = Path::new("std/agx.slang");
        // Warm the worker's @idprobe session with an unrelated material first,
        // matching prepare-release-shaders / multi-program installs.
        let warmup_src = "import vork; struct Inputs { float x = 1.0; }; Closure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = float3(i.x); return c; }";
        let _ = compiler.prepare_program(&abi, warmup_src, Path::new("warmup.slang"))?;
        let prep = compiler.prepare_program(&abi, agx_src, origin)?;
        let expected = prep.receipt();
        let (_disp, receipt) = compiler
            .with_identity(&expected)
            .capture_inputs(|c| c.compile_display(&abi, agx_src, origin, "agxtest"))?;
        receipt.verify_proof(&expected)?;
        Ok(())
    })
}

#[test]
fn checked_import_subdir_modules_cover_ordinary_source_verify_proof() -> Result<()> {
    filesystem::isolate_worker(|| {
        let compiler = Compiler::discover();
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let prewarm_dir = Workspace::new()?;
        compiler.prewarm_surface_stdlib(&abi, &prewarm_dir.0)?;
        // Warm the worker's checked session with a root-level import of
        // `vork_openpbr_constants` first so reused sessions are exercised alongside
        // precompiled `.slang-module` stdlib lookups.
        let warmup = "import vork; import vork_openpbr_constants; struct Inputs { float x = 1.0; }; Closure surface(ShadingContext ctx, Inputs i) { Closure c = {}; c.base_color = float3(i.x); return c; }";
        let _ = compiler.prepare_program(&abi, warmup, Path::new("warmup_const.slang"))?;

        // Medium program importing `std.grid` (`std/grid.slang` imports `vork_openpbr_constants`).
        // `compile_medium` compiles from source on disk (`precise = true`) without precompiled
        // `.slang-module` blobs, probing `compilerDirectory/vork_openpbr_constants.slang`.
        let grid_medium = r#"
import std.grid;
struct Inputs {
    FloatGrid density;
    float extinction = 1.6;
};
MediumCoefficients medium(MediumContext c, Inputs i) {
    float d = max(sample_grid(i.density, c.position), 0.0);
    MediumCoefficients m = {};
    m.scattering = float3(d * i.extinction);
    return m;
}
"#;
        let medium_origin = Path::new("smoke_medium.slang");
        let prep_medium = compiler.prepare_program(&abi, grid_medium, medium_origin)?;
        let medium_roots = compiler.program_input_roots(medium_origin)?;
        assert!(
            prep_medium.receipt().closed(&medium_roots).is_some(),
            "medium receipt must stay closed (obs={:?})",
            prep_medium.receipt().observations
        );
        let expected_medium = prep_medium.receipt();
        let (_med, med_receipt) = compiler
            .with_identity(&expected_medium)
            .capture_inputs(|c| c.compile_medium(&abi, grid_medium, medium_origin, "gridmed"))?;
        med_receipt.verify_proof(&expected_medium)?;

        // Subdirectory library imports whose downstream proof runs via ordinary source compile
        // (e.g. enum-input AST reflection fallback or ordinary codegen).
        let enum_blender = r#"
import vork;
import blender.nodes;
import std.hair_bsdf;
enum Mode { First = 0, Second = 1 };
struct Inputs {
    Mode mode = Mode::First;
    float3 tint = float3(0.4, 0.3, 0.2);
};
Closure surface(ShadingContext ctx, Inputs inp) {
    Closure c = {};
    c.base_color = inp.tint;
    return c;
}
"#;
        let surf_origin = Path::new("subdir_enum_surface.slang");
        let prep_surf = compiler.prepare_program(&abi, enum_blender, surf_origin)?;
        let surf_roots = compiler.program_input_roots(surf_origin)?;
        assert!(
            prep_surf.receipt().closed(&surf_roots).is_some(),
            "surface receipt must stay closed (obs={:?})",
            prep_surf.receipt().observations
        );
        let expected_surf = prep_surf.receipt();
        let (_, refl_receipt) = compiler
            .with_identity(&expected_surf)
            .capture_inputs(|c| c.reflect_program(&abi, enum_blender, surf_origin))?;
        refl_receipt.verify_proof(&expected_surf)?;
        let (_, ord_receipt) = filesystem::ordinary_only(|| {
            compiler
                .with_identity(&expected_surf)
                .capture_inputs(|c| c.compile_reflected_surface(&abi, enum_blender, surf_origin, "subenum", None))
        })?;
        ord_receipt.verify_proof(&expected_surf)?;
        Ok(())
    })
}

#[test]
fn checked_import_optimized_paint_and_composite_parity() -> Result<()> {
    filesystem::isolate_worker(|| {
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let paint_a = r#"
struct Inputs { float cut = 0.68; };
float4 paint(PaintContext c, Inputs i) {
    float light = c.uv.x + 0.35 * c.uv.y;
    float aa = max(fwidth(light), 0.0001);
    float band = smoothstep(i.cut - aa, i.cut + aa, light);
    return float4(lerp(float3(0.29, 0.13, 0.16), float3(0.89, 0.54, 0.40), band), 1);
}
"#;
        let paint_b = r#"
struct Inputs { float breadth = 0.34; };
float4 paint(PaintContext c, Inputs i) {
    float taper = sin(3.14159265 * c.stroke_uv.x);
    float d = abs(c.stroke_uv.y - 0.5) - (0.12 + i.breadth * taper * taper);
    float aa = max(fwidth(d), 0.0001);
    float alpha = 1 - smoothstep(-aa, aa, d);
    return float4(float3(0.09, 0.05, 0.08) * alpha, alpha);
}
"#;
        let composite_src = r#"
struct Inputs {
    float radius = 5;
    float3 ink = float3(0.16, 0.10, 0.16);
};
float4 composite(CompositeContext ctx, Inputs inputs) {
    float4 source = compositor_sample(ctx.uv);
    float coverage = source.a;
    for (int i = 0; i < 8; ++i) {
        float angle = float(i) * (6.2831853 / 8.0);
        float2 offset = inputs.radius * float2(cos(angle), sin(angle)) / ctx.size;
        coverage = max(coverage, compositor_sample(ctx.uv + offset).a);
    }
    return float4(source.rgb + inputs.ink * (coverage - source.a), coverage);
}
"#;

        let paint_compiler = Compiler::discover().for_paint();
        for (idx, (name, src, tag)) in [
            ("cloth.slang", paint_a, "paintcloth"),
            ("ink.slang", paint_b, "paintink"),
        ]
        .into_iter()
        .enumerate()
        {
            let origin = Path::new(name);
            let (prep, prep_route) =
                filesystem::checked_route(|| paint_compiler.prepare_program(&abi, src, origin))?;
            assert_eq!(
                prep_route,
                if idx == 0 { b"fresh".as_slice() } else { b"reused".as_slice() },
                "{name}: paint @idprobe route"
            );
            let expected = prep.receipt();
            let (ord_prog, ord_receipt) = filesystem::ordinary_only(|| {
                paint_compiler
                    .with_identity(&expected)
                    .capture_inputs(|c| c.compile_paint(&abi, src, origin, tag))
            })?;
            ord_receipt.verify_proof(&expected)?;
            let ((chk_prog, chk_receipt), cg_route) = filesystem::checked_route(|| {
                paint_compiler
                    .with_identity(&expected)
                    .capture_inputs(|c| c.compile_paint(&abi, src, origin, tag))
            })?;
            assert_eq!(
                cg_route,
                if idx == 0 { b"fresh".as_slice() } else { b"reused".as_slice() },
                "{name}: optimized paint codegen should stay in-process and reuse session"
            );
            chk_receipt.verify_proof(&expected)?;
            assert_eq!(chk_prog.wgsl, ord_prog.wgsl, "{name}: WGSL mismatch");
            assert_eq!(chk_prog.entry, ord_prog.entry);
            assert_eq!(
                serde_json::to_value(&chk_prog.inputs)?,
                serde_json::to_value(&ord_prog.inputs)?
            );
            assert_eq!(chk_prog.stroke_uv, ord_prog.stroke_uv);
            assert_eq!(chk_prog.time, ord_prog.time);
            assert_eq!(chk_prog.spatial, ord_prog.spatial);
            assert_eq!(chk_prog.dependencies, ord_prog.dependencies);
        }

        let base_compiler = Compiler::discover();
        let comp_origin = Path::new("outline.slang");
        let (comp_prep, comp_prep_route) = filesystem::checked_route(|| {
            base_compiler.prepare_program(&abi, composite_src, comp_origin)
        })?;
        assert_ne!(comp_prep_route, b"ordinary");
        let comp_expected = comp_prep.receipt();
        let (ord_comp, ord_comp_receipt) = filesystem::ordinary_only(|| {
            base_compiler
                .with_identity(&comp_expected)
                .capture_inputs(|c| c.compile_composite(&abi, composite_src, comp_origin, "outline"))
        })?;
        ord_comp_receipt.verify_proof(&comp_expected)?;
        let ((chk_comp, chk_comp_receipt), comp_cg_route) = filesystem::checked_route(|| {
            base_compiler
                .with_identity(&comp_expected)
                .capture_inputs(|c| c.compile_composite(&abi, composite_src, comp_origin, "outline"))
        })?;
        assert_ne!(
            comp_cg_route, b"ordinary",
            "optimized composite codegen should stay in-process"
        );
        chk_comp_receipt.verify_proof(&comp_expected)?;
        assert_eq!(chk_comp.wgsl, ord_comp.wgsl, "composite WGSL mismatch");
        assert_eq!(chk_comp.entry, ord_comp.entry);
        assert_eq!(
            serde_json::to_value(&chk_comp.inputs)?,
            serde_json::to_value(&ord_comp.inputs)?
        );
        assert_eq!(chk_comp.image_reads, ord_comp.image_reads);
        assert_eq!(chk_comp.dependencies, ord_comp.dependencies);
        Ok(())
    })
}
