use anyhow::Result;
use std::path::Path;
use vork_slang::registry::{LOOP_EXHAUSTED, LOOP_SITE_MATERIAL_VM, LOOP_SITE_WORD, SHADER_DIAGNOSTICS_WORDS, loop_exhausted_message};
use vork_slang::vm::{
    BLEND_SUM_FREE_A, BLEND_SUM_FREE_B, BLEND_SUM_MODE_LERP, OP_BLEND_FINISH, OP_BLEND_LEAF, OP_BLEND_SUM,
    OP_F2U, OP_FMA_F, OP_JMP, OP_JMP_IF_NZ, OP_JMP_IF_Z, OP_LOAD_IMM, OP_RET, OP_SUB_I, VM_FLAG_LOBES,
    VM_STATUS_MALFORMED, VM_STATUS_NO_PROGRAM, VM_STATUS_OK, VM_STATUS_STEP_LIMIT, VM_STEP_LIMIT,
    compile_surface_program,
};

fn enc_w0(op: u8, aux: u8, dst: u16) -> u32 {
    u32::from(op) | (u32::from(aux) << 8) | (u32::from(dst) << 16)
}

fn enc_w1(ra: u16, rb: u16) -> u32 {
    u32::from(ra) | (u32::from(rb) << 16)
}

const FRAME_STUB: &str = r#"
import vork_constants;
public struct FrameStub { public float4x4 view; public float4x4 vp; };
public struct ObjectStub { public uint reserved; };
public static FrameStub frame;
public static ObjectStub objects[1];
public float4x4 object_model(uint o) { return float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1); }
public float4x4 object_normal(uint o) { return float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1); }
"#;

const MATERIAL_STUB: &str = r#"
import vork_constants;
[[vk::binding(0,0)]] public StructuredBuffer<uint> material_words : register(t0);
[[vk::binding(1,0)]] public RWStructuredBuffer<uint> shader_errors : register(u1);
public struct MaterialAttributeSample { public float4 value; public float4 dx; public float4 dy; };
public float4 material_image(uint address, float2 uv, float2 dx, float2 dy) { return float4(0.); }
public MaterialAttributeSample material_attribute_sample(uint slot) { MaterialAttributeSample s = {}; return s; }
public float4 material_attribute(uint slot, uint deriv) { return float4(0.); }
public uint4 material_instance_words(uint slot) { return uint4(0u); }
"#;

const MATERIAL_BINDINGS_STUB: &str = r#"
import vork_constants;
[[vk::binding(0,0)]] public StructuredBuffer<uint> material_words : register(t0);
[[vk::binding(1,0)]] public RWStructuredBuffer<uint> shader_errors : register(u1);
"#;

#[test]
fn material_vm_compiles_with_production_modules_for_spirv_and_metal() -> Result<()> {
    let compiler = vork_slang::Compiler::discover();
    let entry_src = r#"
import vork_constants;
import frame;
import material;
import material_vm;

[[vk::binding(0,2)]] RWStructuredBuffer<uint> out_buf : register(u20);

[shader("compute")][numthreads(1,1,1)]
void check_vm(uint3 id : SV_DispatchThreadID) {
    float4 a[1];
    a[0] = float4(0.);
    float4 r[1];
    float2 lobes;
    float2 picked;
    uint flags;
    uint status = vm_eval_surface_status<1, 1>(1u, 1u, a, 0u, 0xffffffffu, 0.5, r, lobes, picked, flags);
    bool ok = vm_eval_surface<1, 1>(1u, 1u, a, 0u, 0xffffffffu, 0.5, r, lobes, picked, flags);
    if (!ok) vm_report_failure(status);
    out_buf[0] = status;
    out_buf[1] = ok ? 1u : 0u;
    out_buf[2] = asuint(r[0].x);
    out_buf[3] = VM_STEP_LIMIT;
}
"#;
    let mut modules: Vec<(&str, &str)> = crate::native::SOURCES.to_vec();
    modules.push(("material_vm_compile_check", entry_src));

    let (_, spv_target, spv_flags) = crate::forward_variant::SPIRV_TARGET;
    let mut spv_args = vec!["-target", spv_target];
    spv_args.extend_from_slice(crate::forward_variant::SLANG_FLAGS);
    spv_args.extend_from_slice(spv_flags);
    let spv = compiler.compile_modules(&modules, "material_vm_compile_check", &[("check_vm", "compute")], &spv_args)?;
    assert!(!spv.is_empty());

    let (_, metal_target, metal_flags) = crate::forward_variant::METAL_TARGET;
    let mut metal_args = vec!["-target", metal_target];
    metal_args.extend_from_slice(crate::forward_variant::SLANG_FLAGS);
    metal_args.extend_from_slice(metal_flags);
    let msl_bytes = compiler.compile_modules(&modules, "material_vm_compile_check", &[("check_vm", "compute")], &metal_args)?;
    let msl = std::str::from_utf8(&msl_bytes)?;
    assert!(!msl.is_empty());
    assert!(
        !msl.contains("sign(as_type<int>"),
        "Metal MSL must not emit ambiguous sign(int) overload for VM_OP_SIGN_I"
    );
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn material_vm_step_limit_and_termination_contract() -> Result<()> {
    let r = crate::test_renderer()?;
    let d = &r.device;
    let compiler = vork_slang::Compiler::discover();
    let metal = r.adapter_info.backend == wgpu::Backend::Metal;
    let (_, target, target_flags) = if metal {
        crate::forward_variant::METAL_TARGET
    } else {
        crate::forward_variant::SPIRV_TARGET
    };
    let mut slang_args = vec!["-target", target];
    slang_args.extend_from_slice(crate::forward_variant::SLANG_FLAGS);
    slang_args.extend_from_slice(target_flags);

    // -------------------------------------------------------------------------
    // Part A: Exact step-limit boundary (VM_STEP_LIMIT - 1, VM_STEP_LIMIT with
    // RET on the last permitted instruction, VM_STEP_LIMIT + 1 with pre-loop
    // writes + VM_OP_BLEND_FINISH), missing program, malformed bytecode, and
    // diagnostic reporting via vm_report_failure.
    // -------------------------------------------------------------------------
    let mut loop_code = Vec::new();
    // Setup (11 instructions, 24 code words):
    // Mutate r[0].x, lobes, and picked (via BLEND_FINISH) BEFORE the loop so
    // exhaustion proves none of those intermediate mutations leak to the caller.
    loop_code.extend_from_slice(&[
        enc_w0(OP_LOAD_IMM, 1, 7), 0.25f32.to_bits(),
        enc_w0(OP_LOAD_IMM, 1, 11), 0.5f32.to_bits(),
        enc_w0(OP_LOAD_IMM, 1, 12), 2.0f32.to_bits(),
        enc_w0(OP_LOAD_IMM, 1, 32), 0.5f32.to_bits(),
        enc_w0(OP_BLEND_LEAF, 4, 40), enc_w1(24, 0xffff),
        enc_w0(OP_BLEND_LEAF, 4, 48), enc_w1(28, 0xffff),
        enc_w0(OP_BLEND_SUM, BLEND_SUM_MODE_LERP | BLEND_SUM_FREE_A | BLEND_SUM_FREE_B, 56), enc_w1(40, 48), 32,
        enc_w0(OP_BLEND_FINISH, 4, 36), enc_w1(56, 33), 34 | (0xffff << 16),
        enc_w0(OP_F2U, 1, 20), enc_w1(0, 0),
        enc_w0(OP_F2U, 1, 22), enc_w1(1, 0),
        enc_w0(OP_LOAD_IMM, 1, 21), 1,
    ]);
    assert_eq!(loop_code.len(), 24);
    // Loop A at pc=24 (3 instructions per iteration):
    // Padding loop at pc=30 (P=0 -> 1 step, P=1 -> 3 steps, P=2 -> 5 steps):
    // Final material assignment + RET at pc=36:
    loop_code.extend_from_slice(&[
        enc_w0(OP_JMP_IF_Z, 0, 20), 30,
        enc_w0(OP_SUB_I, 1, 20), enc_w1(20, 21),
        enc_w0(OP_JMP, 0, 0), 24,
        enc_w0(OP_JMP_IF_Z, 0, 22), 36,
        enc_w0(OP_SUB_I, 1, 22), enc_w1(22, 21),
        enc_w0(OP_JMP_IF_NZ, 0, 22), 32,
        enc_w0(OP_LOAD_IMM, 1, 7), 0.75f32.to_bits(),
        enc_w0(OP_RET, 0, 0), 0,
    ]);

    // Program table at vm_table_base = 1 with 6 slots (5 words each -> words 1..31):
    //   slot 1: data-dependent loop with VM_FLAG_LOBES
    //   slot 2: empty (code_len = 0 -> VM_STATUS_NO_PROGRAM)
    //   slot 3: missing OP_RET (falls off code_len -> VM_STATUS_MALFORMED)
    //   slot 4: truncated 1-word program (code_len = 1 -> VM_STATUS_MALFORMED)
    //   slot 5: truncated 3-word op (OP_FMA_F without w2 -> VM_STATUS_MALFORMED)
    //   slot 6: unknown opcode 250 (-> VM_STATUS_MALFORMED)
    let mut mwords = vec![0u32; 1 + 6 * 5];
    let mut install_slot = |slot: usize, code: &[u32], blend_pool_base: u32, flags: u32| {
        let code_base = mwords.len() as u32;
        mwords.extend_from_slice(code);
        let hdr = 1 + (slot - 1) * 5;
        mwords[hdr] = code_base;
        mwords[hdr + 1] = code.len() as u32;
        mwords[hdr + 2] = 0;
        mwords[hdr + 3] = blend_pool_base;
        mwords[hdr + 4] = flags;
    };
    install_slot(1, &loop_code, 64, VM_FLAG_LOBES);
    install_slot(2, &[], 64, VM_FLAG_LOBES);
    install_slot(3, &[enc_w0(OP_LOAD_IMM, 1, 7), 0.75f32.to_bits()], 64, VM_FLAG_LOBES);
    install_slot(4, &[0u32], 64, VM_FLAG_LOBES);
    install_slot(5, &[enc_w0(OP_FMA_F, 1, 7), enc_w1(0, 0)], 64, VM_FLAG_LOBES);
    install_slot(6, &[enc_w0(250, 0, 0), 0u32], 64, VM_FLAG_LOBES);

    let boundary_shader = r#"
import vork_constants;
import frame;
import material;
import material_vm;

struct Case {
    uint table_base;
    uint slot;
    uint trips;
    uint pad;
    uint report;
};

[[vk::binding(2,0)]] StructuredBuffer<Case> cases : register(t2);
[[vk::binding(3,0)]] RWStructuredBuffer<uint> out_buf : register(u3);

[shader("compute")][numthreads(1,1,1)]
void run_cases(uint3 id : SV_DispatchThreadID) {
    let c = cases[id.x];
    float4 a[1];
    a[0] = float4(float(c.trips), float(c.pad), 0.0, 0.0);
    float4 res[1];
    float2 lobes;
    float2 picked;
    uint flags;
    uint status = vm_eval_surface_status<1, 1>(c.table_base, c.slot, a, 0u, 0xffffffffu, 0.75, res, lobes, picked, flags);
    if (c.report != 0u) {
        vm_report_failure(status);
    }
    float4 res_b[1];
    float2 lobes_b;
    float2 picked_b;
    uint flags_b;
    bool ok = vm_eval_surface<1, 1>(c.table_base, c.slot, a, 0u, 0xffffffffu, 0.75, res_b, lobes_b, picked_b, flags_b);
    uint o = id.x * 10u;
    out_buf[o + 0u] = status;
    out_buf[o + 1u] = ok ? 1u : 0u;
    out_buf[o + 2u] = asuint(res[0].x);
    out_buf[o + 3u] = asuint(lobes.x);
    out_buf[o + 4u] = asuint(lobes.y);
    out_buf[o + 5u] = asuint(picked.x);
    out_buf[o + 6u] = asuint(picked.y);
    out_buf[o + 7u] = flags;
    out_buf[o + 8u] = asuint(res_b[0].x);
    out_buf[o + 9u] = flags_b;
}
"#;
    let mut modules: Vec<(&str, &str)> = crate::native::SOURCES
        .iter()
        .copied()
        .filter(|(name, _)| !matches!(*name, "frame" | "material" | "material_bindings"))
        .collect();
    modules.push(("frame", FRAME_STUB));
    modules.push(("material", MATERIAL_STUB));
    modules.push(("material_bindings", MATERIAL_BINDINGS_STUB));
    modules.push(("vm_boundary_test", boundary_shader));

    let code = compiler.compile_modules(&modules, "vm_boundary_test", &[("run_cases", "compute")], &slang_args)?;
    let msl = metal.then(|| std::str::from_utf8(&code)).transpose()?;
    let math_mode = wgpu::ShaderMathMode::from_safe(vork_slang::metal_source::requests_safe_math(&slang_args));
    let shader = crate::native::module(d, "vm boundary test", (!metal).then_some(code.as_slice()), msl, (1, 1, 1), math_mode);
    let ro = |b| crate::pipelines::buffer_entry(b, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true });
    let rw = |b| crate::pipelines::buffer_entry(b, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false });
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[ro(0), rw(1), ro(2), rw(3)],
    });
    let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("run_cases"),
        compilation_options: Default::default(),
        cache: None,
    });
    r.errors.check()?;

    // Verify exact step counts against VM_STEP_LIMIT (131072):
    //   P=2, N=43684 -> 19 + 3*43684 = 131071 (1 below limit)
    //   P=1, N=43685 -> 17 + 3*43685 = 131072 (RET on exact last permitted step)
    //   P=0, N=43686 -> 15 + 3*43686 = 131073 (RET would be step 131073 -> exhausted!)
    let n_under = (VM_STEP_LIMIT - 1 - 19) / 3;
    let n_exact = (VM_STEP_LIMIT - 17) / 3;
    let n_over = (VM_STEP_LIMIT + 1 - 15) / 3;
    assert_eq!(19 + 3 * n_under, VM_STEP_LIMIT - 1);
    assert_eq!(17 + 3 * n_exact, VM_STEP_LIMIT);
    assert_eq!(15 + 3 * n_over, VM_STEP_LIMIT + 1);

    let run_cases = |case_words: &[[u32; 5]]| -> Result<(Vec<u32>, Vec<u32>)> {
        let flat_cases: Vec<u32> = case_words.iter().flat_map(|c| *c).collect();
        let mwords_buf = crate::init(d, "mwords", bytemuck::cast_slice(&mwords), wgpu::BufferUsages::STORAGE);
        let errors_bytes = 4 * u64::from(SHADER_DIAGNOSTICS_WORDS);
        let errors_buf = crate::init(
            d,
            "errors",
            bytemuck::cast_slice(&crate::materials::SHADER_DIAGNOSTICS_INIT),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let cases_buf = crate::init(d, "cases", bytemuck::cast_slice(&flat_cases), wgpu::BufferUsages::STORAGE);
        let out_bytes = (case_words.len() * 10 * 4) as u64;
        let out_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out_bytes + errors_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                crate::entry(0, mwords_buf.as_entire_binding()),
                crate::entry(1, errors_buf.as_entire_binding()),
                crate::entry(2, cases_buf.as_entire_binding()),
                crate::entry(3, out_buf.as_entire_binding()),
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(case_words.len() as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, out_bytes);
        enc.copy_buffer_to_buffer(&errors_buf, 0, &readback, out_bytes, errors_bytes);
        crate::command_finish::Segments::submit(&r.queue, enc);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |v| {
            let _ = tx.send(v);
        });
        r.wait(None)?;
        rx.recv()??;
        let all: Vec<u32> = bytemuck::cast_slice(&readback.get_mapped_range(..)).to_vec();
        readback.unmap();
        let split = case_words.len() * 10;
        Ok((all[..split].to_vec(), all[split..].to_vec()))
    };

    // Pass 1: native-fallback caller (report=0 on exhausted/malformed, report=1 on OK/NO_PROGRAM).
    let pass1_cases = [
        [1, 1, 10, 0, 1],       // 0: well below limit (report=1 must NOT touch shader_errors)
        [1, 1, n_under, 2, 1],  // 1: VM_STEP_LIMIT - 1
        [1, 1, n_exact, 1, 1],  // 2: RET on exact last permitted step (VM_STEP_LIMIT)
        [1, 1, n_over, 0, 0],   // 3: VM_STEP_LIMIT + 1 (exhausted, caller handles fallback -> no error)
        [1, 1, 100_000, 0, 0],  // 4: far past limit
        [0, 1, 0, 0, 1],        // 5: vm_table_base == 0 -> NO_PROGRAM
        [1, 0, 0, 0, 1],        // 6: program_slot == 0 -> NO_PROGRAM
        [1, 2, 0, 0, 1],        // 7: code_len == 0 -> NO_PROGRAM
        [1, 3, 0, 0, 0],        // 8: missing OP_RET -> MALFORMED
        [1, 4, 0, 0, 0],        // 9: code_len == 1 -> MALFORMED
        [1, 5, 0, 0, 0],        // 10: truncated 3-word op -> MALFORMED
        [1, 6, 0, 0, 0],        // 11: unknown opcode -> MALFORMED
    ];
    let (out1, err1) = run_cases(&pass1_cases)?;
    assert_eq!(
        err1, crate::materials::SHADER_DIAGNOSTICS_INIT,
        "OK, NO_PROGRAM, and fallback-handled exhaustion must leave shader_errors untouched"
    );

    let check_ok = |idx: usize, label: &str| {
        let o = idx * 10;
        assert_eq!(out1[o], VM_STATUS_OK, "{label}: status");
        assert_eq!(out1[o + 1], 1, "{label}: vm_eval_surface bool");
        assert!((f32::from_bits(out1[o + 2]) - 0.75).abs() < 1e-5, "{label}: r[0].x");
        assert!((f32::from_bits(out1[o + 3]) - 0.5).abs() < 1e-5, "{label}: lobes.x");
        assert!((f32::from_bits(out1[o + 4]) - 2.0).abs() < 1e-5, "{label}: lobes.y");
        assert!(f32::from_bits(out1[o + 5]) >= 0.0, "{label}: picked.x should reflect blend leaf");
        assert!((f32::from_bits(out1[o + 6]) - 0.5).abs() < 1e-5, "{label}: picked.y");
        assert_eq!(out1[o + 7], VM_FLAG_LOBES, "{label}: flags");
        assert!((f32::from_bits(out1[o + 8]) - 0.75).abs() < 1e-5, "{label}: bool wrapper r[0].x");
        assert_eq!(out1[o + 9], VM_FLAG_LOBES, "{label}: bool wrapper flags");
    };
    let check_fail = |idx: usize, expected_status: u32, label: &str| {
        let o = idx * 10;
        assert_eq!(out1[o], expected_status, "{label}: status");
        assert_eq!(out1[o + 1], 0, "{label}: vm_eval_surface bool must be false");
        assert_eq!(out1[o + 2], 0, "{label}: r[0].x must stay zeroed");
        assert_eq!(f32::from_bits(out1[o + 3]), 1.0, "{label}: lobes.x must stay default 1.0");
        assert_eq!(f32::from_bits(out1[o + 4]), 1.0, "{label}: lobes.y must stay default 1.0");
        assert_eq!(f32::from_bits(out1[o + 5]), -1.0, "{label}: picked.x must be reset to -1.0");
        assert_eq!(f32::from_bits(out1[o + 6]), 1.0, "{label}: picked.y must be reset to 1.0");
        assert_eq!(out1[o + 7], 0, "{label}: flags must stay 0");
        assert_eq!(out1[o + 8], 0, "{label}: bool wrapper r[0].x must stay 0");
        assert_eq!(out1[o + 9], 0, "{label}: bool wrapper flags must stay 0");
    };

    check_ok(0, "below limit");
    check_ok(1, "VM_STEP_LIMIT - 1");
    check_ok(2, "RET on exact last permitted step (VM_STEP_LIMIT)");
    check_fail(3, VM_STATUS_STEP_LIMIT, "VM_STEP_LIMIT + 1 (exact overflow)");
    check_fail(4, VM_STATUS_STEP_LIMIT, "far past VM_STEP_LIMIT");
    check_fail(5, VM_STATUS_NO_PROGRAM, "vm_table_base == 0");
    check_fail(6, VM_STATUS_NO_PROGRAM, "program_slot == 0");
    check_fail(7, VM_STATUS_NO_PROGRAM, "code_len == 0");
    check_fail(8, VM_STATUS_MALFORMED, "missing OP_RET");
    check_fail(9, VM_STATUS_MALFORMED, "code_len == 1");
    check_fail(10, VM_STATUS_MALFORMED, "truncated 3-word op");
    check_fail(11, VM_STATUS_MALFORMED, "unknown opcode");

    // Pass 2: diagnostic-reporting caller (report=1 on exhausted case) refuses the frame cleanly.
    let (_, err2) = run_cases(&[[1, 1, n_over, 0, 1]])?;
    assert_eq!(err2[0], LOOP_EXHAUSTED);
    assert_eq!(err2[LOOP_SITE_WORD as usize], LOOP_SITE_MATERIAL_VM);
    let msg = loop_exhausted_message(err2[LOOP_SITE_WORD as usize]);
    assert!(
        msg.contains("material_vm.slang") && msg.contains(&VM_STEP_LIMIT.to_string()),
        "diagnostic message should name material_vm.slang and step limit: {msg}"
    );

    // -------------------------------------------------------------------------
    // Part B: Real Slang-compiled data-dependent loop surface shader executed
    // on the GPU through material_vm.slang on both sides of VM_STEP_LIMIT.
    // -------------------------------------------------------------------------
    let abi = crate::programs::abi();
    let slang_src = r#"
import vork;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    int n = int(ctx.TEXCOORD_0.x);
    float acc = 0.0;
    [loop] for (int i = 0; i < n; ++i) {
        acc += 1.0;
    }
    Closure out_c = {};
    out_c.base_color = float3(0.75, acc, 0.25);
    return out_c;
}
"#;
    let prog = compiler.compile_surface(&abi, slang_src, Path::new("vm_data_loop.slang"), "vmdat")?;
    let vm = compile_surface_program(&prog, &abi)?;
    let c_vecs = (vm.context_words / 4) as usize;
    let k_vecs = (vm.closure_words / 4) as usize;
    let uv_word = {
        let mut off = 0usize;
        for f in &abi.context {
            if f.name == "TEXCOORD_0" { break; }
            off += f.ty.words();
        }
        off
    };
    let bc_word = {
        let mut off = 0usize;
        for f in &abi.closure {
            if f.name == "base_color" { break; }
            off += f.ty.words();
        }
        off
    };

    let const_base = 6u32;
    let code_base = const_base + vm.consts.len() as u32;
    let mut slang_mwords = vec![0u32, code_base, vm.code.len() as u32, const_base, vm.mem_words, vm.flags];
    slang_mwords.extend_from_slice(&vm.consts);
    slang_mwords.extend_from_slice(&vm.code);

    let slang_harness = format!(
        r#"
import vork_constants;
import frame;
import material;
import material_vm;

[[vk::binding(2,0)]] StructuredBuffer<uint> trips : register(t2);
[[vk::binding(3,0)]] RWStructuredBuffer<uint> out_buf : register(u3);

[shader("compute")][numthreads(1,1,1)]
void run_slang_vm(uint3 id : SV_DispatchThreadID) {{
    uint idx = id.x;
    float4 a[{c_vecs}];
    [ForceUnroll] for (uint i = 0u; i < {c_vecs}u; ++i) a[i] = float4(0.);
    a[{uv_vec}][{uv_lane}] = float(trips[idx]);
    float4 res[{k_vecs}];
    float2 lobes;
    float2 picked;
    uint flags;
    uint status = vm_eval_surface_status<{c_vecs}, {k_vecs}>(1u, 1u, a, 0u, 0xffffffffu, 0.5, res, lobes, picked, flags);
    uint o = idx * 4u;
    out_buf[o + 0u] = status;
    out_buf[o + 1u] = asuint(res[{bc_vec}][{bc_r}]);
    out_buf[o + 2u] = asuint(res[{bc_vec}][{bc_g}]);
    out_buf[o + 3u] = asuint(res[{bc_vec}][{bc_b}]);
}}
"#,
        c_vecs = c_vecs,
        k_vecs = k_vecs,
        uv_vec = uv_word / 4,
        uv_lane = uv_word % 4,
        bc_vec = bc_word / 4,
        bc_r = bc_word % 4,
        bc_g = (bc_word + 1) % 4,
        bc_b = (bc_word + 2) % 4,
    );
    let mut modules_b: Vec<(&str, &str)> = crate::native::SOURCES
        .iter()
        .copied()
        .filter(|(name, _)| !matches!(*name, "frame" | "material" | "material_bindings"))
        .collect();
    modules_b.push(("frame", FRAME_STUB));
    modules_b.push(("material", MATERIAL_STUB));
    modules_b.push(("material_bindings", MATERIAL_BINDINGS_STUB));
    modules_b.push(("vm_slang_test", &slang_harness));

    let code_b = compiler.compile_modules(&modules_b, "vm_slang_test", &[("run_slang_vm", "compute")], &slang_args)?;
    let msl_b = metal.then(|| std::str::from_utf8(&code_b)).transpose()?;
    let shader_b = crate::native::module(d, "vm slang test", (!metal).then_some(code_b.as_slice()), msl_b, (1, 1, 1), math_mode);
    let pipeline_b = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pl),
        module: &shader_b,
        entry_point: Some("run_slang_vm"),
        compilation_options: Default::default(),
        cache: None,
    });
    r.errors.check()?;

    // Run on both sides of VM_STEP_LIMIT: 10 iterations (well inside) and 50,000 iterations (exceeds 131072 steps).
    let trips: [u32; 2] = [10, 50_000];
    let mwords_buf_b = crate::init(d, "slang_mwords", bytemuck::cast_slice(&slang_mwords), wgpu::BufferUsages::STORAGE);
    let errors_buf_b = crate::init(d, "slang_errors", bytemuck::cast_slice(&crate::materials::SHADER_DIAGNOSTICS_INIT), wgpu::BufferUsages::STORAGE);
    let trips_buf = crate::init(d, "trips", bytemuck::cast_slice(&trips), wgpu::BufferUsages::STORAGE);
    let out_bytes_b = (trips.len() * 4 * 4) as u64;
    let out_buf_b = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_bytes_b,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback_b = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_bytes_b,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_b = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            crate::entry(0, mwords_buf_b.as_entire_binding()),
            crate::entry(1, errors_buf_b.as_entire_binding()),
            crate::entry(2, trips_buf.as_entire_binding()),
            crate::entry(3, out_buf_b.as_entire_binding()),
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline_b);
        pass.set_bind_group(0, &bind_b, &[]);
        pass.dispatch_workgroups(trips.len() as u32, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf_b, 0, &readback_b, 0, out_bytes_b);
    crate::command_finish::Segments::submit(&r.queue, enc);
    let (tx, rx) = std::sync::mpsc::channel();
    readback_b.map_async(wgpu::MapMode::Read, .., move |v| {
        let _ = tx.send(v);
    });
    r.wait(None)?;
    rx.recv()??;
    let words_b: Vec<u32> = bytemuck::cast_slice(&readback_b.get_mapped_range(..)).to_vec();
    readback_b.unmap();

    assert_eq!(words_b[0], VM_STATUS_OK);
    assert!((f32::from_bits(words_b[1]) - 0.75).abs() < 1e-5);
    assert!((f32::from_bits(words_b[2]) - 10.0).abs() < 1e-5);
    assert!((f32::from_bits(words_b[3]) - 0.25).abs() < 1e-5);

    assert_eq!(words_b[4], VM_STATUS_STEP_LIMIT);
    assert_eq!(words_b[5], 0);
    assert_eq!(words_b[6], 0);
    assert_eq!(words_b[7], 0);
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn material_vm_procedural_and_collision_native_parity() -> Result<()> {
    let r = crate::test_renderer()?;
    let d = &r.device;
    let compiler = vork_slang::Compiler::discover();
    let abi = crate::programs::abi();
    let metal = r.adapter_info.backend == wgpu::Backend::Metal;
    let (_, target, target_flags) = if metal {
        crate::forward_variant::METAL_TARGET
    } else {
        crate::forward_variant::SPIRV_TARGET
    };
    let mut slang_args = vec!["-target", target];
    slang_args.extend_from_slice(crate::forward_variant::SLANG_FLAGS);
    slang_args.extend_from_slice(target_flags);

    let ctx_word = |name: &str| -> usize {
        let mut off = 0usize;
        for f in &abi.context {
            if f.name == name { return off; }
            off += f.ty.words();
        }
        panic!("missing context field {name}");
    };
    let closure_word = |name: &str| -> usize {
        let mut off = 0usize;
        for f in &abi.closure {
            if f.name == name { return off; }
            off += f.ty.words();
        }
        panic!("missing closure field {name}");
    };

    let collide_src = r#"
import vork;
import std.procedurals;

[noinline]
float tex_perlin_custom(float3 p) { return p.x + 0.982; }

[noinline]
float tex_fbm_3d_custom(float3 p, float detail, float roughness, float lacunarity, bool normalize) {
    NoiseOptions o = NoiseOptions();
    o.scale = 1.0;
    o.detail = detail;
    return noise(p, o) + 4.0;
}

[noinline]
VoronoiResult tex_voronoi_custom(float4 p, float scale, int dimensions, float randomness,
                                 VoronoiFeature feature, DistanceMetric metric, float smoothness, float exponent) {
    VoronoiResult r = {};
    r.distance = p.x + 7.25;
    r.color = float3(0.2, 0.4, 0.6);
    r.position = float3(1.0, 2.0, 3.0);
    r.w = 0.5;
    r.radius = 0.75;
    return r;
}

[noinline]
float tex_fractal_custom(float4 p, int dimensions, float detail, float roughness,
                         float lacunarity, bool normalize, NoiseType type, float offset, float gain) {
    NoiseOptions o = NoiseOptions();
    o.scale = 1.0;
    o.detail = detail;
    float real_n = noise(p.xyz, o);
    return real_n * 0.0 + p.z + 3.5;
}

struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure out_c = {};
    out_c.base_color = float3(
        tex_perlin_custom(ctx.POSITION) + ctx.TEXCOORD_0.x,
        tex_fbm_3d_custom(ctx.POSITION, 2.5, 0.5, 2.0, true) + ctx.TEXCOORD_0.x,
        tex_voronoi_custom(float4(ctx.POSITION, 0.0), 1.0, 3, 1.0,
                           VoronoiFeature.F1, DistanceMetric.Euclidean, 0.0, 0.5).distance + ctx.TEXCOORD_0.x
    );
    out_c.specular_roughness = tex_fractal_custom(float4(ctx.POSITION, 0.0), 3, 2.5, 0.5, 2.0, true, NoiseType.FBM, 0.0, 1.0) + ctx.TEXCOORD_0.x;
    return out_c;
}
"#;

    let noise_src = r#"
import vork;
import std.procedurals;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    NoiseOptions o = NoiseOptions();
    o.scale = 3.25;
    o.detail = ctx.TEXCOORD_0.x;
    o.roughness = 0.55;
    o.lacunarity = 2.1;
    o.distortion = ctx.TEXCOORD_0.y;
    o.normalize = ctx.object_id != 0u;
    o.dimensions = int(ctx.instance_index);
    o.type = NoiseType(int(ctx.primitive_id));
    o.w = ctx.time;
    o.offset = 0.7;
    o.gain = 1.6;
    float3 nc = noise_color(ctx.POSITION, o);
    float n1 = noise(ctx.POSITION, o);
    Closure out_c = {};
    out_c.base_color = nc;
    out_c.specular_roughness = n1;
    return out_c;
}
"#;

    let voronoi_src = r#"
import vork;
import blender.procedurals;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    VoronoiOptions o = VoronoiOptions();
    o.scale = 3.5;
    o.randomness = 0.85;
    o.detail = ctx.TEXCOORD_0.x;
    o.roughness = 0.5;
    o.lacunarity = 2.0;
    o.smoothness = 0.4;
    o.exponent = 1.5;
    o.normalize = ctx.TEXCOORD_0.y > 0.5;
    o.dimensions = int(ctx.instance_index);
    o.feature = VoronoiFeature(int(ctx.object_id));
    o.metric = DistanceMetric(int(ctx.primitive_id));
    o.w = ctx.time;
    VoronoiResult v = voronoi(ctx.POSITION, o);
    Closure out_c = {};
    out_c.base_color = v.color;
    out_c.specular_color = v.position;
    out_c.specular_roughness = v.distance;
    out_c.coat_roughness = v.w;
    out_c.fuzz_roughness = v.radius;
    return out_c;
}
"#;

    let p_col = compiler.compile_surface(&abi, collide_src, Path::new("vm_par_col.slang"), "parcol")?;
    let p_noi = compiler.compile_surface(&abi, noise_src, Path::new("vm_par_noi.slang"), "parnoi")?;
    let p_vor = compiler.compile_surface(&abi, voronoi_src, Path::new("vm_par_vor.slang"), "parvor")?;

    let vm_col = compile_surface_program(&p_col, &abi)?;
    let vm_noi = compile_surface_program(&p_noi, &abi)?;
    let vm_vor = compile_surface_program(&p_vor, &abi)?;

    let c_vecs = (vm_col.context_words / 4) as usize;
    let k_vecs = (vm_col.closure_words / 4) as usize;

    // Pack 3 VM program slots at vm_table_base = 1 (words 1..16).
    let mut mwords = vec![0u32; 1 + 3 * 5];
    for (slot_idx, vm) in [&vm_col, &vm_noi, &vm_vor].iter().enumerate() {
        let const_base = mwords.len() as u32;
        mwords.extend_from_slice(&vm.consts);
        let code_base = mwords.len() as u32;
        mwords.extend_from_slice(&vm.code);
        let hdr = 1 + slot_idx * 5;
        mwords[hdr] = code_base;
        mwords[hdr + 1] = vm.code.len() as u32;
        mwords[hdr + 2] = const_base;
        mwords[hdr + 3] = vm.mem_words;
        mwords[hdr + 4] = vm.flags;
    }

    let pos_w = ctx_word("POSITION");
    let uv_w = ctx_word("TEXCOORD_0");
    let time_w = ctx_word("time");
    let obj_w = ctx_word("object_id");
    let inst_w = ctx_word("instance_index");
    let prim_w = ctx_word("primitive_id");

    let bc_w = closure_word("base_color");
    let sc_w = closure_word("specular_color");
    let sr_w = closure_word("specular_roughness");
    let cr_w = closure_word("coat_roughness");
    let fr_w = closure_word("fuzz_roughness");

    let harness = format!(
        r#"
import vork_constants;
import frame;
import material;
import material_vm;
import par_col;
import par_noi;
import par_vor;

struct ParityCase {{
    uint slot;
    float px;
    float py;
    float pz;
    float uvx;
    float uvy;
    float time;
    uint obj_id;
    uint inst_id;
    uint prim_id;
}};

[[vk::binding(2,0)]] StructuredBuffer<ParityCase> cases : register(t2);
[[vk::binding(3,0)]] RWStructuredBuffer<uint> out_buf : register(u3);

[shader("compute")][numthreads(1,1,1)]
void run_parity(uint3 id : SV_DispatchThreadID) {{
    let c = cases[id.x];
    float4 a[{c_vecs}];
    [ForceUnroll] for (uint i = 0u; i < {c_vecs}u; ++i) a[i] = float4(0.);
    a[{pos_v}][{pos_x}] = c.px;
    a[{pos_v1}][{pos_y}] = c.py;
    a[{pos_v2}][{pos_z}] = c.pz;
    a[{uv_v}][{uv_x}] = c.uvx;
    a[{uv_v1}][{uv_y}] = c.uvy;
    a[{time_v}][{time_l}] = c.time;
    a[{obj_v}][{obj_l}] = asfloat(c.obj_id);
    a[{inst_v}][{inst_l}] = asfloat(c.inst_id);
    a[{prim_v}][{prim_l}] = asfloat(c.prim_id);

    float4 nat[{k_vecs}];
    [ForceUnroll] for (uint i = 0u; i < {k_vecs}u; ++i) nat[i] = float4(0.);
    if (c.slot == 1u) vork_surface_parcol(a, 0u, nat);
    else if (c.slot == 2u) vork_surface_parnoi(a, 0u, nat);
    else vork_surface_parvor(a, 0u, nat);

    float4 vmr[{k_vecs}];
    float2 lobes;
    float2 picked;
    uint flags;
    uint status = vm_eval_surface_status<{c_vecs}, {k_vecs}>(1u, c.slot, a, 0u, 0xffffffffu, 0.5, vmr, lobes, picked, flags);

    // Output 20 words per case: [status, 9 native floats, 9 vm floats, 0]
    uint o = id.x * 20u;
    out_buf[o + 0u] = status;
    out_buf[o + 1u] = asuint(nat[{bc0v}][{bc0l}]);
    out_buf[o + 2u] = asuint(nat[{bc1v}][{bc1l}]);
    out_buf[o + 3u] = asuint(nat[{bc2v}][{bc2l}]);
    out_buf[o + 4u] = asuint(nat[{sc0v}][{sc0l}]);
    out_buf[o + 5u] = asuint(nat[{sc1v}][{sc1l}]);
    out_buf[o + 6u] = asuint(nat[{sc2v}][{sc2l}]);
    out_buf[o + 7u] = asuint(nat[{srv}][{srl}]);
    out_buf[o + 8u] = asuint(nat[{crv}][{crl}]);
    out_buf[o + 9u] = asuint(nat[{frv}][{frl}]);

    out_buf[o + 10u] = asuint(vmr[{bc0v}][{bc0l}]);
    out_buf[o + 11u] = asuint(vmr[{bc1v}][{bc1l}]);
    out_buf[o + 12u] = asuint(vmr[{bc2v}][{bc2l}]);
    out_buf[o + 13u] = asuint(vmr[{sc0v}][{sc0l}]);
    out_buf[o + 14u] = asuint(vmr[{sc1v}][{sc1l}]);
    out_buf[o + 15u] = asuint(vmr[{sc2v}][{sc2l}]);
    out_buf[o + 16u] = asuint(vmr[{srv}][{srl}]);
    out_buf[o + 17u] = asuint(vmr[{crv}][{crl}]);
    out_buf[o + 18u] = asuint(vmr[{frv}][{frl}]);
    out_buf[o + 19u] = 0u;
}}
"#,
        c_vecs = c_vecs,
        k_vecs = k_vecs,
        pos_v = pos_w / 4, pos_x = pos_w % 4,
        pos_v1 = (pos_w + 1) / 4, pos_y = (pos_w + 1) % 4,
        pos_v2 = (pos_w + 2) / 4, pos_z = (pos_w + 2) % 4,
        uv_v = uv_w / 4, uv_x = uv_w % 4,
        uv_v1 = (uv_w + 1) / 4, uv_y = (uv_w + 1) % 4,
        time_v = time_w / 4, time_l = time_w % 4,
        obj_v = obj_w / 4, obj_l = obj_w % 4,
        inst_v = inst_w / 4, inst_l = inst_w % 4,
        prim_v = prim_w / 4, prim_l = prim_w % 4,
        bc0v = bc_w / 4, bc0l = bc_w % 4,
        bc1v = (bc_w + 1) / 4, bc1l = (bc_w + 1) % 4,
        bc2v = (bc_w + 2) / 4, bc2l = (bc_w + 2) % 4,
        sc0v = sc_w / 4, sc0l = sc_w % 4,
        sc1v = (sc_w + 1) / 4, sc1l = (sc_w + 1) % 4,
        sc2v = (sc_w + 2) / 4, sc2l = (sc_w + 2) % 4,
        srv = sr_w / 4, srl = sr_w % 4,
        crv = cr_w / 4, crl = cr_w % 4,
        frv = fr_w / 4, frl = fr_w % 4,
    );

    let native_mods = abi.native_modules();
    let mut modules: Vec<(&str, &str)> = crate::native::SOURCES
        .iter()
        .copied()
        .filter(|(name, _)| !matches!(*name, "frame" | "material" | "material_bindings" | "vork_procedurals"))
        .collect();
    modules.push(("frame", FRAME_STUB));
    modules.push(("material", MATERIAL_STUB));
    modules.push(("material_bindings", MATERIAL_BINDINGS_STUB));
    for (name, src) in &native_mods {
        if !modules.iter().any(|(existing, _)| existing == name) {
            modules.push((name.as_str(), src.as_str()));
        }
    }
    modules.push(("par_col", &p_col.slang));
    modules.push(("par_noi", &p_noi.slang));
    modules.push(("par_vor", &p_vor.slang));
    modules.push(("vm_parity_test", &harness));

    let code = compiler.compile_modules(&modules, "vm_parity_test", &[("run_parity", "compute")], &slang_args)?;
    let msl = metal.then(|| std::str::from_utf8(&code)).transpose()?;
    let math_mode = wgpu::ShaderMathMode::from_safe(vork_slang::metal_source::requests_safe_math(&slang_args));
    let shader = crate::native::module(d, "vm parity test", (!metal).then_some(code.as_slice()), msl, (1, 1, 1), math_mode);

    let ro = |b| crate::pipelines::buffer_entry(b, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true });
    let rw = |b| crate::pipelines::buffer_entry(b, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false });
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[ro(0), rw(1), ro(2), rw(3)],
    });
    let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("run_parity"),
        compilation_options: Default::default(),
        cache: None,
    });
    r.errors.check()?;

    let mut cases: Vec<(String, [u32; 10])> = Vec::new();
    let push_case = |cases: &mut Vec<(String, [u32; 10])>,
                     label: String, slot: u32, p: [f32; 3], uv: [f32; 2], time: f32,
                     obj_id: u32, inst_id: u32, prim_id: u32| {
        cases.push((label, [
            slot, p[0].to_bits(), p[1].to_bits(), p[2].to_bits(),
            uv[0].to_bits(), uv[1].to_bits(), time.to_bits(),
            obj_id, inst_id, prim_id,
        ]));
    };

    // Slot 1: colliding authored functions (including origin counterexample from #6278)
    push_case(&mut cases, "collide origin".into(), 1, [0.0, 0.0, 0.0], [0.0, 0.0], 0.0, 0, 0, 0);
    push_case(&mut cases, "collide point".into(), 1, [0.37, -1.25, 2.81], [0.0, 0.0], 0.0, 0, 0, 0);

    // Slot 2: std.procedurals noise across octave boundaries, normalize, distortion, dims, and NoiseType
    let pt = [0.37f32, -1.25, 2.81];
    for &detail in &[-1.0f32, 0.0, 0.25, 1.0, 2.5, 14.5, 15.0, 15.5] {
        for &norm in &[0u32, 1u32] {
            push_case(&mut cases, format!("noise 3d fbm detail={detail} norm={norm}"), 2, pt, [detail, 0.0], 0.42, norm, 3, 0);
        }
    }
    push_case(&mut cases, "noise 3d distorted".into(), 2, pt, [2.5, 0.65], 0.42, 1, 3, 0);
    for dims in [1u32, 2, 4] {
        for ty in 0u32..5 {
            push_case(&mut cases, format!("noise {dims}d ty={ty} detail=2.75"), 2, pt, [2.75, 0.0], 0.42, 1, dims, ty);
        }
    }

    // Slot 3: std.procedurals voronoi across dims, features, metrics, detail
    for &(dims, feat, metric, detail, norm) in &[
        (1u32, 0u32, 0u32, 0.0f32, 0.0f32),
        (2, 1, 1, 0.5, 1.0),
        (3, 0, 0, 0.0, 0.0),
        (3, 1, 2, 1.25, 1.0),
        (3, 2, 0, 0.0, 0.0),
        (3, 3, 0, 0.0, 0.0),
        (3, 4, 0, 1.5, 0.0),
        (2, 0, 3, 0.75, 1.0),
        (4, 0, 0, 0.0, 0.0),
    ] {
        push_case(&mut cases, format!("voronoi {dims}d f={feat} m={metric} d={detail}"), 3, pt, [detail, norm], 0.63, feat, dims, metric);
    }

    let flat_cases: Vec<u32> = cases.iter().flat_map(|(_, words)| *words).collect();
    let mwords_buf = crate::init(d, "parity_mwords", bytemuck::cast_slice(&mwords), wgpu::BufferUsages::STORAGE);
    let errors_buf = crate::init(d, "parity_errors", bytemuck::cast_slice(&crate::materials::SHADER_DIAGNOSTICS_INIT), wgpu::BufferUsages::STORAGE);
    let cases_buf = crate::init(d, "parity_cases", bytemuck::cast_slice(&flat_cases), wgpu::BufferUsages::STORAGE);
    let out_bytes = (cases.len() * 20 * 4) as u64;
    let out_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            crate::entry(0, mwords_buf.as_entire_binding()),
            crate::entry(1, errors_buf.as_entire_binding()),
            crate::entry(2, cases_buf.as_entire_binding()),
            crate::entry(3, out_buf.as_entire_binding()),
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(cases.len() as u32, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, out_bytes);
    crate::command_finish::Segments::submit(&r.queue, enc);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |v| {
        let _ = tx.send(v);
    });
    r.wait(None)?;
    rx.recv()??;
    let words: Vec<u32> = bytemuck::cast_slice(&readback.get_mapped_range(..)).to_vec();
    readback.unmap();

    let field_names = ["base_color.r", "base_color.g", "base_color.b", "spec_color.r", "spec_color.g", "spec_color.b", "spec_rough", "coat_rough", "fuzz_rough"];
    for (idx, (label, _)) in cases.iter().enumerate() {
        let o = idx * 20;
        assert_eq!(words[o], VM_STATUS_OK, "{label}: VM status {}", words[o]);
        for k in 0..9 {
            let nat = f32::from_bits(words[o + 1 + k]);
            let vm = f32::from_bits(words[o + 10 + k]);
            let tol = 1e-4 * nat.abs().max(1.0);
            assert!(
                (nat - vm).abs() <= tol,
                "{label} {}: native={nat} vs vm={vm} (diff={})",
                field_names[k],
                (nat - vm).abs()
            );
        }
    }
    // Sanity-check the #6278 origin collision case directly against its authored values:
    assert!((f32::from_bits(words[10]) - 0.982).abs() < 1e-5, "origin tex_perlin_custom VM={}", f32::from_bits(words[10]));
    assert!((f32::from_bits(words[12]) - 7.25).abs() < 1e-5, "origin tex_voronoi_custom VM={}", f32::from_bits(words[12]));
    assert!((f32::from_bits(words[16]) - 3.5).abs() < 1e-5, "origin tex_fractal_custom VM={}", f32::from_bits(words[16]));
    Ok(())
}
