// Fixed, pre-built GPU register-machine bytecode interpreter for authored Slang
// surface programs (docs/design/cold-general-path.md).
//
// Bytecode and read-only constant pools live inside `material_words` (zero new
// bind-group slots, identical on Vulkan and Metal). Header table at `vm_table_base`:
//   hdr = vm_table_base + (program_slot - 1u) * 5u
//   [0] code_base  (word offset into material_words)
//   [1] code_len   (u32 words; 0 = no VM bytecode for this program)
//   [2] const_base (word offset into material_words)
//   [3] mem_words  (peak mem[] words used by this program)
//   [4] flags      (bit 0 = lobes/Blend, bit 1 = hair)
import vork_constants;
import frame;
import loop_bound;
import material;
import vork_procedurals;

static const uint VM_MAX_MEM_WORDS = 1024u;
public static const uint VM_FLAG_LOBES = 1u;
public static const uint VM_FLAG_HAIR = 2u;
public static const uint VM_FLAG_EMISSION = 4u;
public static const uint VM_FLAG_PHYSICAL_HAIR = 8u;

// Execution outcomes returned by `vm_eval_surface_status`.
public static const uint VM_STATUS_OK = 0u;
public static const uint VM_STATUS_NO_PROGRAM = 1u;
public static const uint VM_STATUS_STEP_LIMIT = 2u;
public static const uint VM_STATUS_MALFORMED = 3u;

static const uint VM_OP_RET = 0u;
static const uint VM_OP_MOV = 1u;
static const uint VM_OP_LOAD_IMM = 2u;
static const uint VM_OP_ZERO = 3u;
static const uint VM_OP_LOAD_CONST = 4u;
static const uint VM_OP_LOAD_CONST_IDX = 5u;
static const uint VM_OP_MEM_LOAD_IDX = 6u;
static const uint VM_OP_MEM_STORE_IDX = 7u;
static const uint VM_OP_JMP = 8u;
static const uint VM_OP_JMP_IF_Z = 9u;
static const uint VM_OP_JMP_IF_NZ = 10u;

static const uint VM_OP_ADD_F = 11u;
static const uint VM_OP_SUB_F = 12u;
static const uint VM_OP_MUL_F = 13u;
static const uint VM_OP_DIV_F = 14u;
static const uint VM_OP_MOD_F = 15u;
static const uint VM_OP_MIN_F = 16u;
static const uint VM_OP_MAX_F = 17u;
static const uint VM_OP_POW_F = 18u;

static const uint VM_OP_NEG_F = 19u;
static const uint VM_OP_ABS_F = 20u;
static const uint VM_OP_SQRT_F = 21u;
static const uint VM_OP_RSQRT_F = 22u;
static const uint VM_OP_FLOOR_F = 23u;
static const uint VM_OP_CEIL_F = 24u;
static const uint VM_OP_ROUND_F = 25u;
static const uint VM_OP_TRUNC_F = 26u;
static const uint VM_OP_FRACT_F = 27u;
static const uint VM_OP_SIN_F = 28u;
static const uint VM_OP_COS_F = 29u;
static const uint VM_OP_TAN_F = 30u;
static const uint VM_OP_ASIN_F = 31u;
static const uint VM_OP_ACOS_F = 32u;
static const uint VM_OP_ATAN_F = 33u;
static const uint VM_OP_EXP_F = 34u;
static const uint VM_OP_EXP2_F = 35u;
static const uint VM_OP_LOG_F = 36u;
static const uint VM_OP_LOG2_F = 37u;
static const uint VM_OP_SIGN_F = 38u;

static const uint VM_OP_ATAN2_F = 39u;
static const uint VM_OP_FMA_F = 40u;
static const uint VM_OP_MIX_F = 41u;
static const uint VM_OP_CLAMP_F = 42u;
static const uint VM_OP_SMOOTHSTEP_F = 43u;
static const uint VM_OP_STEP_F = 44u;
static const uint VM_OP_SELECT = 45u;

static const uint VM_OP_DOT_F = 46u;
static const uint VM_OP_LENGTH_F = 47u;
static const uint VM_OP_NORM_F = 48u;
static const uint VM_OP_CROSS_F = 49u;
static const uint VM_OP_SATURATE_F = 50u;

static const uint VM_OP_ADD_I = 51u;
static const uint VM_OP_SUB_I = 52u;
static const uint VM_OP_MUL_I = 53u;
static const uint VM_OP_DIV_I = 54u;
static const uint VM_OP_DIV_U = 55u;
static const uint VM_OP_MOD_I = 56u;
static const uint VM_OP_MOD_U = 57u;
static const uint VM_OP_NEG_I = 58u;
static const uint VM_OP_MIN_I = 59u;
static const uint VM_OP_MAX_I = 60u;
static const uint VM_OP_MIN_U = 61u;
static const uint VM_OP_MAX_U = 62u;
static const uint VM_OP_ABS_I = 63u;
static const uint VM_OP_BIT_AND = 64u;
static const uint VM_OP_BIT_OR = 65u;
static const uint VM_OP_BIT_XOR = 66u;
static const uint VM_OP_BIT_NOT = 67u;
static const uint VM_OP_SHL = 68u;
static const uint VM_OP_SHR_U = 69u;
static const uint VM_OP_SHR_I = 70u;

static const uint VM_OP_EQ_U = 71u;
static const uint VM_OP_NE_U = 72u;
static const uint VM_OP_EQ_F = 73u;
static const uint VM_OP_NE_F = 74u;
static const uint VM_OP_LT_F = 75u;
static const uint VM_OP_LE_F = 76u;
static const uint VM_OP_LT_I = 77u;
static const uint VM_OP_LE_I = 78u;
static const uint VM_OP_LT_U = 79u;
static const uint VM_OP_LE_U = 80u;

static const uint VM_OP_LOG_NOT = 81u;
static const uint VM_OP_F2I = 82u;
static const uint VM_OP_F2U = 83u;
static const uint VM_OP_I2F = 84u;
static const uint VM_OP_U2F = 85u;
static const uint VM_OP_ISNAN_F = 86u;
static const uint VM_OP_ISINF_F = 87u;
static const uint VM_OP_ALL_B = 88u;
static const uint VM_OP_ANY_B = 89u;

static const uint VM_OP_INPUT_WORD = 90u;
static const uint VM_OP_SAMPLE_TEX = 91u;
static const uint VM_OP_COORD_XFORM = 92u;
static const uint VM_OP_ATTR_PROBE = 93u;
static const uint VM_OP_BLEND_OVERFLOW = 94u;
static const uint VM_OP_SINH_F = 95u;
static const uint VM_OP_COSH_F = 96u;
static const uint VM_OP_TANH_F = 97u;
static const uint VM_OP_CLAMP_I = 98u;
static const uint VM_OP_CLAMP_U = 99u;
static const uint VM_OP_SIGN_I = 100u;
static const uint VM_OP_LDEXP_F = 101u;
static const uint VM_OP_COUNTBITS = 102u;
static const uint VM_OP_REVERSEBITS = 103u;
static const uint VM_OP_FIRSTBITLOW = 104u;
static const uint VM_OP_FIRSTBITHIGH = 105u;
static const uint VM_OP_BLEND_LEAF = 106u;
static const uint VM_OP_BLEND_SUM = 107u;
static const uint VM_OP_BLEND_FINISH = 108u;
static const uint VM_OP_PERLIN_3D = 109u;
static const uint VM_OP_FBM_3D = 110u;
static const uint VM_OP_VORONOI = 111u;
static const uint VM_OP_FRACTAL = 112u;

// Thin [noinline] wrappers around shared `vork_procedurals` kernels so the GPU
// VM interpreter shares exact Slang math with `std.procedurals` while keeping
// noise/Voronoi register pressure outlined from the main switch loop.
[noinline]
float vm_tex_perlin(float3 p) {
    return vork_std_perlin_3d(p);
}
[noinline]
float vm_tex_fbm_3d(float3 p, float detail, float roughness, float lacunarity, bool normalize) {
    return vork_std_fbm_3d(p, detail, roughness, lacunarity, normalize);
}
[noinline]
float vm_tex_fractal(float4 p, int dimensions, float detail, float roughness,
                     float lacunarity, bool normalize, int type, float offset, float gain) {
    return vork_std_fractal(p, dimensions, detail, roughness, lacunarity, normalize, type, offset, gain);
}
[noinline]
VorkVoronoiRaw vm_tex_voronoi(float4 p, float scale, int dimensions, float randomness,
                              int feature, int metric, float smoothness, float exponent) {
    return vork_std_voronoi(p, scale, dimensions, randomness, feature, metric, smoothness, exponent);
}

float3 vm_coord_xform(uint kind, uint obj, float3 v) {
    switch (kind) {
        case 0u: { // object_to_generated
            let bounds = objects[obj].reserved;
            let minimum = float3(asfloat(material_words[bounds]), asfloat(material_words[bounds + 1u]), asfloat(material_words[bounds + 2u]));
            let extent = float3(asfloat(material_words[bounds + 3u]), asfloat(material_words[bounds + 4u]), asfloat(material_words[bounds + 5u]));
            return (v - minimum) / select(extent != float3(0.), extent, float3(1.));
        }
        case 1u: return mul(float4(v, 1.), transpose(object_normal(obj))).xyz; // world_to_object
        case 2u: return mul(float4(v, 0.), transpose(object_normal(obj))).xyz; // world_vector_to_object
        case 3u: return normalize(mul(float4(v, 0.), object_model(obj)).xyz); // object_direction_to_world
        case 4u: return normalize(mul(float4(v, 0.), object_normal(obj)).xyz); // object_normal_to_world
        case 5u: return normalize(mul(float4(v, 0.), transpose(object_model(obj))).xyz); // world_normal_to_object
        case 6u: return mul(float4(v, 1.), frame.view).xyz; // world_to_camera
        default: { // world_to_window
            let clip = mul(float4(v, 1.), frame.vp);
            return float3(clip.xy / clip.w * .5 + .5, 0.);
        }
    }
}

// Report a non-OK VM execution status when the caller has no native evaluation
// fallback: records the shared bounded-loop diagnostic so the host refuses the
// frame cleanly instead of publishing truncated output. Callers that fall back
// to native evaluation handle the non-OK status without calling this.
public void vm_report_failure(uint status) {
    if (status == VM_STATUS_STEP_LIMIT || status == VM_STATUS_MALFORMED) {
        loop_report(REG_LOOP_SITE_MATERIAL_VM);
    }
}

[noinline]
public uint vm_eval_surface_status<let C : int, let K : int>(
    uint vm_table_base,
    uint program_slot,
    float4 a[C],
    uint input_base,
    uint lobe,
    float u,
    out float4 r[K],
    out float2 lobes,
    out float2 picked,
    out uint flags
) {
    [ForceUnroll] for (uint i = 0u; i < uint(K); ++i) r[i] = float4(0.);
    lobes = float2(1., 1.);
    picked = float2(-1., 1.);
    flags = 0u;
    if (vm_table_base == 0u || program_slot == 0u) return VM_STATUS_NO_PROGRAM;
    uint hdr = vm_table_base + (program_slot - 1u) * 5u;
    uint code_base = material_words[hdr];
    uint code_len = material_words[hdr + 1u];
    uint const_base = material_words[hdr + 2u];
    uint blend_pool_base = material_words[hdr + 3u];
    uint hdr_flags = material_words[hdr + 4u];
    if (code_len == 0u) return VM_STATUS_NO_PROGRAM;
    if (code_len < 2u) return VM_STATUS_MALFORMED;
    const uint code_last_pc = code_len - 2u;

    uint mem[VM_MAX_MEM_WORDS];
    const uint ctx_words = uint(C) * 4u;
    const uint out_words = uint(K) * 4u;
    [ForceUnroll] for (uint i = 0u; i < uint(C); ++i) {
        uint4 v = asuint(a[i]);
        mem[i * 4u] = v.x;
        mem[i * 4u + 1u] = v.y;
        mem[i * 4u + 2u] = v.z;
        mem[i * 4u + 3u] = v.w;
    }
    mem[ctx_words] = input_base;
    mem[ctx_words + 1u] = lobe;
    mem[ctx_words + 2u] = asuint(u);
    uint r_base = ctx_words + 3u;
    uint lobes_base = r_base + out_words;
    for (uint i = 0u; i < out_words + 2u; ++i) mem[r_base + i] = 0u;

    // Host Blend accumulator state (single-pass pick_replay semantics).
    uint blend_lobe = lobe;
    float blend_u = clamp(u, 0., 0.99999994);
    uint blend_rng = asuint(u) ^ 0x9e3779b9u;
    uint blend_leaf_cursor = 0u;
    uint blend_free_mask = 0xffffffffu;

    uint pc = 0u;
    uint status = VM_STATUS_STEP_LIMIT;
    [loop]
    for (uint vm_step = 0u; vm_step < VM_STEP_LIMIT; ++vm_step) {
        if (pc > code_last_pc) {
            status = VM_STATUS_MALFORMED;
            break;
        }
        uint w0 = material_words[code_base + pc];
        uint w1 = material_words[code_base + pc + 1u];
        pc += 2u;
        uint op = w0 & 0xffu;
        uint aux = (w0 >> 8u) & 0xffu;
        uint dst = (w0 >> 16u) & 0xffffu;
        uint ra = w1 & 0xffffu;
        uint rb = (w1 >> 16u) & 0xffffu;

        if (op == VM_OP_RET) {
            status = VM_STATUS_OK;
            break;
        }
        switch (op) {
            case VM_OP_MOV:
                if (aux == 1u) { mem[dst] = mem[ra]; }
                else if (aux == 3u) { mem[dst] = mem[ra]; mem[dst + 1u] = mem[ra + 1u]; mem[dst + 2u] = mem[ra + 2u]; }
                else if (aux == 4u) { mem[dst] = mem[ra]; mem[dst + 1u] = mem[ra + 1u]; mem[dst + 2u] = mem[ra + 2u]; mem[dst + 3u] = mem[ra + 3u]; }
                else { for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[ra + i]; }
                break;
            case VM_OP_LOAD_IMM:
                mem[dst] = w1;
                break;
            case VM_OP_ZERO: {
                uint n = aux == 0u ? w1 : aux;
                for (uint i = 0u; i < n; ++i) mem[dst + i] = 0u;
                break;
            }
            case VM_OP_LOAD_CONST:
                for (uint i = 0u; i < aux; ++i) mem[dst + i] = material_words[const_base + w1 + i];
                break;
            case VM_OP_LOAD_CONST_IDX: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint w2 = material_words[code_base + pc]; pc += 1u;
                uint stride = w2 & 0xffffu;
                uint limit = (w2 >> 16u) & 0xffffu;
                uint idx = min(mem[ra], limit > 0u ? limit - 1u : 0u);
                uint base = const_base + rb + idx * stride;
                for (uint i = 0u; i < aux; ++i) mem[dst + i] = material_words[base + i];
                break;
            }
            case VM_OP_MEM_LOAD_IDX: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint w2 = material_words[code_base + pc]; pc += 1u;
                uint stride = w2 & 0xffffu;
                uint limit = (w2 >> 16u) & 0xffffu;
                uint idx = min(mem[ra], limit > 0u ? limit - 1u : 0u);
                uint base = rb + idx * stride;
                for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[base + i];
                break;
            }
            case VM_OP_MEM_STORE_IDX: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint w2 = material_words[code_base + pc]; pc += 1u;
                uint stride = w2 & 0xffffu;
                uint limit = (w2 >> 16u) & 0xffffu;
                uint idx = min(mem[ra], limit > 0u ? limit - 1u : 0u);
                uint base = dst + idx * stride;
                for (uint i = 0u; i < aux; ++i) mem[base + i] = mem[rb + i];
                break;
            }
            case VM_OP_JMP: pc = w1; break;
            case VM_OP_JMP_IF_Z: if (mem[dst] == 0u) pc = w1; break;
            case VM_OP_JMP_IF_NZ: if (mem[dst] != 0u) pc = w1; break;

            case VM_OP_ADD_F:
                if (aux == 1u) mem[dst] = asuint(asfloat(mem[ra]) + asfloat(mem[rb]));
                else for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(asfloat(mem[ra + i]) + asfloat(mem[rb + i]));
                break;
            case VM_OP_SUB_F:
                if (aux == 1u) mem[dst] = asuint(asfloat(mem[ra]) - asfloat(mem[rb]));
                else for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(asfloat(mem[ra + i]) - asfloat(mem[rb + i]));
                break;
            case VM_OP_MUL_F:
                if (aux == 1u) mem[dst] = asuint(asfloat(mem[ra]) * asfloat(mem[rb]));
                else for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(asfloat(mem[ra + i]) * asfloat(mem[rb + i]));
                break;
            case VM_OP_DIV_F:
                if (aux == 1u) mem[dst] = asuint(asfloat(mem[ra]) / asfloat(mem[rb]));
                else for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(asfloat(mem[ra + i]) / asfloat(mem[rb + i]));
                break;
            case VM_OP_MOD_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(fmod(asfloat(mem[ra + i]), asfloat(mem[rb + i]))); break;
            case VM_OP_MIN_F:
                if (aux == 1u) mem[dst] = asuint(min(asfloat(mem[ra]), asfloat(mem[rb])));
                else for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(min(asfloat(mem[ra + i]), asfloat(mem[rb + i])));
                break;
            case VM_OP_MAX_F:
                if (aux == 1u) mem[dst] = asuint(max(asfloat(mem[ra]), asfloat(mem[rb])));
                else for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(max(asfloat(mem[ra + i]), asfloat(mem[rb + i])));
                break;
            case VM_OP_POW_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(pow(asfloat(mem[ra + i]), asfloat(mem[rb + i]))); break;

            case VM_OP_NEG_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(-asfloat(mem[ra + i])); break;
            case VM_OP_ABS_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(abs(asfloat(mem[ra + i]))); break;
            case VM_OP_SQRT_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(sqrt(asfloat(mem[ra + i]))); break;
            case VM_OP_RSQRT_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(rsqrt(asfloat(mem[ra + i]))); break;
            case VM_OP_FLOOR_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(floor(asfloat(mem[ra + i]))); break;
            case VM_OP_CEIL_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(ceil(asfloat(mem[ra + i]))); break;
            case VM_OP_ROUND_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(round(asfloat(mem[ra + i]))); break;
            case VM_OP_TRUNC_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(trunc(asfloat(mem[ra + i]))); break;
            case VM_OP_FRACT_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(frac(asfloat(mem[ra + i]))); break;
            case VM_OP_SIN_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(sin(asfloat(mem[ra + i]))); break;
            case VM_OP_COS_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(cos(asfloat(mem[ra + i]))); break;
            case VM_OP_TAN_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(tan(asfloat(mem[ra + i]))); break;
            case VM_OP_ASIN_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(asin(asfloat(mem[ra + i]))); break;
            case VM_OP_ACOS_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(acos(asfloat(mem[ra + i]))); break;
            case VM_OP_ATAN_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(atan(asfloat(mem[ra + i]))); break;
            case VM_OP_EXP_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(exp(asfloat(mem[ra + i]))); break;
            case VM_OP_EXP2_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(exp2(asfloat(mem[ra + i]))); break;
            case VM_OP_LOG_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(log(asfloat(mem[ra + i]))); break;
            case VM_OP_LOG2_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(log2(asfloat(mem[ra + i]))); break;
            case VM_OP_SIGN_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(sign(asfloat(mem[ra + i]))); break;
            case VM_OP_SATURATE_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(saturate(asfloat(mem[ra + i]))); break;
            case VM_OP_ATAN2_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(atan2(asfloat(mem[ra + i]), asfloat(mem[rb + i]))); break;
            case VM_OP_STEP_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(step(asfloat(mem[ra + i]), asfloat(mem[rb + i]))); break;
            case VM_OP_FMA_F: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint rc = material_words[code_base + pc] & 0xffffu; pc += 1u;
                for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(fma(asfloat(mem[ra + i]), asfloat(mem[rb + i]), asfloat(mem[rc + i])));
                break;
            }
            case VM_OP_MIX_F: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint rc = material_words[code_base + pc] & 0xffffu; pc += 1u;
                for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(lerp(asfloat(mem[ra + i]), asfloat(mem[rb + i]), asfloat(mem[rc + i])));
                break;
            }
            case VM_OP_CLAMP_F: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint rc = material_words[code_base + pc] & 0xffffu; pc += 1u;
                for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(clamp(asfloat(mem[ra + i]), asfloat(mem[rb + i]), asfloat(mem[rc + i])));
                break;
            }
            case VM_OP_SMOOTHSTEP_F: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint rc = material_words[code_base + pc] & 0xffffu; pc += 1u;
                for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(smoothstep(asfloat(mem[ra + i]), asfloat(mem[rb + i]), asfloat(mem[rc + i])));
                break;
            }
            case VM_OP_SELECT: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint rc = material_words[code_base + pc] & 0xffffu; pc += 1u;
                bool vec_c = (aux & 0x80u) != 0u;
                uint n = aux & 0x7fu;
                for (uint i = 0u; i < n; ++i) {
                    uint cond = mem[vec_c ? rc + i : rc];
                    mem[dst + i] = cond != 0u ? mem[ra + i] : mem[rb + i];
                }
                break;
            }
            case VM_OP_DOT_F: {
                float s = 0.;
                for (uint i = 0u; i < aux; ++i) s += asfloat(mem[ra + i]) * asfloat(mem[rb + i]);
                mem[dst] = asuint(s);
                break;
            }
            case VM_OP_LENGTH_F: {
                float s = 0.;
                for (uint i = 0u; i < aux; ++i) { float v = asfloat(mem[ra + i]); s += v * v; }
                mem[dst] = asuint(sqrt(s));
                break;
            }
            case VM_OP_NORM_F: {
                float s = 0.;
                for (uint i = 0u; i < aux; ++i) { float v = asfloat(mem[ra + i]); s += v * v; }
                float inv = rsqrt(s);
                for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(asfloat(mem[ra + i]) * inv);
                break;
            }
            case VM_OP_CROSS_F: {
                float3 va = float3(asfloat(mem[ra]), asfloat(mem[ra + 1u]), asfloat(mem[ra + 2u]));
                float3 vb = float3(asfloat(mem[rb]), asfloat(mem[rb + 1u]), asfloat(mem[rb + 2u]));
                float3 vc = cross(va, vb);
                mem[dst] = asuint(vc.x); mem[dst + 1u] = asuint(vc.y); mem[dst + 2u] = asuint(vc.z);
                break;
            }

            case VM_OP_ADD_I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[ra + i] + mem[rb + i]; break;
            case VM_OP_SUB_I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[ra + i] - mem[rb + i]; break;
            case VM_OP_MUL_I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[ra + i] * mem[rb + i]; break;
            case VM_OP_DIV_I: for (uint i = 0u; i < aux; ++i) { int d = asint(mem[rb + i]); mem[dst + i] = d != 0 ? asuint(asint(mem[ra + i]) / d) : 0u; } break;
            case VM_OP_DIV_U: for (uint i = 0u; i < aux; ++i) { uint d = mem[rb + i]; mem[dst + i] = d != 0u ? mem[ra + i] / d : 0u; } break;
            case VM_OP_MOD_I: for (uint i = 0u; i < aux; ++i) { int d = asint(mem[rb + i]); mem[dst + i] = d != 0 ? asuint(asint(mem[ra + i]) % d) : 0u; } break;
            case VM_OP_MOD_U: for (uint i = 0u; i < aux; ++i) { uint d = mem[rb + i]; mem[dst + i] = d != 0u ? mem[ra + i] % d : 0u; } break;
            case VM_OP_NEG_I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(-asint(mem[ra + i])); break;
            case VM_OP_MIN_I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(min(asint(mem[ra + i]), asint(mem[rb + i]))); break;
            case VM_OP_MAX_I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(max(asint(mem[ra + i]), asint(mem[rb + i]))); break;
            case VM_OP_MIN_U: for (uint i = 0u; i < aux; ++i) mem[dst + i] = min(mem[ra + i], mem[rb + i]); break;
            case VM_OP_MAX_U: for (uint i = 0u; i < aux; ++i) mem[dst + i] = max(mem[ra + i], mem[rb + i]); break;
            case VM_OP_ABS_I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(abs(asint(mem[ra + i]))); break;
            case VM_OP_BIT_AND: for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[ra + i] & mem[rb + i]; break;
            case VM_OP_BIT_OR: for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[ra + i] | mem[rb + i]; break;
            case VM_OP_BIT_XOR: for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[ra + i] ^ mem[rb + i]; break;
            case VM_OP_BIT_NOT: for (uint i = 0u; i < aux; ++i) mem[dst + i] = ~mem[ra + i]; break;
            case VM_OP_SHL: for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[ra + i] << (mem[rb + i] & 31u); break;
            case VM_OP_SHR_U: for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[ra + i] >> (mem[rb + i] & 31u); break;
            case VM_OP_SHR_I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(asint(mem[ra + i]) >> (mem[rb + i] & 31u)); break;

            case VM_OP_EQ_U: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(mem[ra + i] == mem[rb + i]); break;
            case VM_OP_NE_U: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(mem[ra + i] != mem[rb + i]); break;
            case VM_OP_EQ_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(asfloat(mem[ra + i]) == asfloat(mem[rb + i])); break;
            case VM_OP_NE_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(asfloat(mem[ra + i]) != asfloat(mem[rb + i])); break;
            case VM_OP_LT_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(asfloat(mem[ra + i]) < asfloat(mem[rb + i])); break;
            case VM_OP_LE_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(asfloat(mem[ra + i]) <= asfloat(mem[rb + i])); break;
            case VM_OP_LT_I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(asint(mem[ra + i]) < asint(mem[rb + i])); break;
            case VM_OP_LE_I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(asint(mem[ra + i]) <= asint(mem[rb + i])); break;
            case VM_OP_LT_U: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(mem[ra + i] < mem[rb + i]); break;
            case VM_OP_LE_U: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(mem[ra + i] <= mem[rb + i]); break;

            case VM_OP_LOG_NOT: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(mem[ra + i] == 0u); break;
            case VM_OP_F2I: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(int(asfloat(mem[ra + i]))); break;
            case VM_OP_F2U: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(asfloat(mem[ra + i])); break;
            case VM_OP_I2F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(float(asint(mem[ra + i]))); break;
            case VM_OP_U2F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(float(mem[ra + i])); break;
            case VM_OP_ISNAN_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(isnan(asfloat(mem[ra + i]))); break;
            case VM_OP_ISINF_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = uint(isinf(asfloat(mem[ra + i]))); break;
            case VM_OP_ALL_B: {
                bool ok = true;
                for (uint i = 0u; i < aux; ++i) ok = ok && (mem[ra + i] != 0u);
                mem[dst] = uint(ok);
                break;
            }
            case VM_OP_ANY_B: {
                bool ok = false;
                for (uint i = 0u; i < aux; ++i) ok = ok || (mem[ra + i] != 0u);
                mem[dst] = uint(ok);
                break;
            }
            case VM_OP_INPUT_WORD:
                mem[dst] = material_words[mem[ra]];
                break;
            case VM_OP_SAMPLE_TEX: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint w2 = material_words[code_base + pc]; pc += 1u;
                uint rdx = w2 & 0xffffu;
                uint rdy = (w2 >> 16u) & 0xffffu;
                uint slot = mem[ra];
                float2 uv = float2(asfloat(mem[rb]), asfloat(mem[rb + 1u]));
                float2 ddx = float2(asfloat(mem[rdx]), asfloat(mem[rdx + 1u]));
                float2 ddy = float2(asfloat(mem[rdy]), asfloat(mem[rdy + 1u]));
                float4 val = slot == 0xffffffffu ? float4(1.) : material_image(input_base + slot, uv, ddx, ddy);
                uint4 bits = asuint(val);
                mem[dst] = bits.x; mem[dst + 1u] = bits.y; mem[dst + 2u] = bits.z; mem[dst + 3u] = bits.w;
                break;
            }
            case VM_OP_COORD_XFORM: {
                float3 v = float3(asfloat(mem[rb]), asfloat(mem[rb + 1u]), asfloat(mem[rb + 2u]));
                float3 res = vm_coord_xform(aux, mem[ra], v);
                mem[dst] = asuint(res.x); mem[dst + 1u] = asuint(res.y); mem[dst + 2u] = asuint(res.z);
                break;
            }
            case VM_OP_ATTR_PROBE: {
                let sample = material_attribute_sample(mem[ra]);
                uint deriv = mem[rb];
                float4 v = deriv == 0u ? sample.value : (deriv == 1u ? sample.dx : sample.dy);
                uint4 bits = asuint(v);
                mem[dst] = bits.x; mem[dst + 1u] = bits.y; mem[dst + 2u] = bits.z; mem[dst + 3u] = bits.w;
                break;
            }
            case VM_OP_BLEND_OVERFLOW:
                break;
            case VM_OP_SINH_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(sinh(asfloat(mem[ra + i]))); break;
            case VM_OP_COSH_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(cosh(asfloat(mem[ra + i]))); break;
            case VM_OP_TANH_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(tanh(asfloat(mem[ra + i]))); break;
            case VM_OP_CLAMP_I: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint rc = material_words[code_base + pc] & 0xffffu; pc += 1u;
                for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(clamp(asint(mem[ra + i]), asint(mem[rb + i]), asint(mem[rc + i])));
                break;
            }
            case VM_OP_CLAMP_U: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint rc = material_words[code_base + pc] & 0xffffu; pc += 1u;
                for (uint i = 0u; i < aux; ++i) mem[dst + i] = clamp(mem[ra + i], mem[rb + i], mem[rc + i]);
                break;
            }
            case VM_OP_SIGN_I: for (uint i = 0u; i < aux; ++i) { int x = asint(mem[ra + i]); mem[dst + i] = asuint((x > 0 ? 1 : 0) - (x < 0 ? 1 : 0)); } break;
            case VM_OP_LDEXP_F: for (uint i = 0u; i < aux; ++i) mem[dst + i] = asuint(ldexp(asfloat(mem[ra + i]), asint(mem[rb + i]))); break;
            case VM_OP_COUNTBITS: for (uint i = 0u; i < aux; ++i) mem[dst + i] = countbits(mem[ra + i]); break;
            case VM_OP_REVERSEBITS: for (uint i = 0u; i < aux; ++i) mem[dst + i] = reversebits(mem[ra + i]); break;
            case VM_OP_FIRSTBITLOW: for (uint i = 0u; i < aux; ++i) mem[dst + i] = firstbitlow(mem[ra + i]); break;
            case VM_OP_FIRSTBITHIGH: for (uint i = 0u; i < aux; ++i) mem[dst + i] = firstbithigh(mem[ra + i]); break;
            case VM_OP_BLEND_LEAF: {
                uint slot = blend_free_mask != 0u ? firstbitlow(blend_free_mask) : 0u;
                blend_free_mask &= ~(1u << slot);
                uint pbase = blend_pool_base + slot * aux;
                if (pbase + aux <= VM_MAX_MEM_WORDS) {
                    for (uint i = 0u; i < aux; ++i) mem[pbase + i] = mem[ra + i];
                }
                float op = rb == 0xffffu ? 1. : saturate(asfloat(mem[ra + rb]));
                mem[dst] = 1u;
                mem[dst + 1u] = blend_leaf_cursor++;
                mem[dst + 2u] = asuint(op);
                mem[dst + 3u] = asuint(1. - op);
                mem[dst + 4u] = 0u;
                mem[dst + 5u] = asuint(op);
                mem[dst + 6u] = 1u;
                mem[dst + 7u] = slot;
                break;
            }
            case VM_OP_BLEND_SUM: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint w2 = material_words[code_base + pc]; pc += 1u;
                uint rc = w2 & 0xffffu;
                uint rd = (w2 >> 16u) & 0xffffu;
                uint mode = (aux >> 2u) & 3u;
                float wa = 1., wb = 1.;
                if (mode == 1u) {
                    wb = saturate(asfloat(mem[rc]));
                    wa = 1. - wb;
                } else if (mode == 0u) {
                    wa = asfloat(mem[rc]);
                    wb = asfloat(mem[rd]);
                }
                uint a_count = mem[ra];
                uint a_first = mem[ra + 1u];
                float a_energy = asfloat(mem[ra + 2u]);
                float a_transp = asfloat(mem[ra + 3u]);
                uint a_picked = mem[ra + 4u];
                float a_penergy = asfloat(mem[ra + 5u]);
                uint a_only = mem[ra + 6u];
                uint a_slot = mem[ra + 7u];

                uint b_count = mem[rb];
                float b_energy = asfloat(mem[rb + 2u]);
                float b_transp = asfloat(mem[rb + 3u]);
                uint b_picked = mem[rb + 4u];
                float b_penergy = asfloat(mem[rb + 5u]);
                uint b_only = mem[rb + 6u];
                uint b_slot = mem[rb + 7u];

                float ea = a_energy * wa;
                float eb = b_energy * wb;
                float total = ea + eb;
                bool random_pick = blend_lobe == 0xffffffffu;
                bool left;
                if (random_pick) {
                    left = eb <= 0. || (ea > 0. && blend_u * total < ea);
                    if (ea > 0. && eb > 0.) {
                        float p = ea / total;
                        if (p > 1.e-4 && p < 1. - 1.e-4) {
                            blend_u = left ? blend_u / p : (blend_u - p) / (1. - p);
                        } else {
                            blend_rng = blend_rng * 747796405u + 2891336453u;
                            uint w = ((blend_rng >> ((blend_rng >> 28u) + 4u)) ^ blend_rng) * 277803737u;
                            blend_u = float((w >> 22u) ^ w) * (1. / 4294967296.);
                        }
                        blend_u = clamp(blend_u, 0., 0.99999994);
                    }
                } else {
                    left = blend_lobe < a_first + a_count;
                }
                mem[dst] = a_count + b_count;
                mem[dst + 1u] = a_first;
                mem[dst + 2u] = asuint(total);
                mem[dst + 3u] = asuint(a_transp * wa + b_transp * wb);
                mem[dst + 4u] = left ? a_picked : (a_count + b_picked);
                mem[dst + 5u] = asuint(left ? (a_penergy * wa) : (b_penergy * wb));
                mem[dst + 6u] = (ea > 0. && eb > 0.) ? 0u : (left ? a_only : b_only);
                mem[dst + 7u] = left ? a_slot : b_slot;
                if (a_slot != b_slot) {
                    if (left && (aux & 2u) != 0u && b_slot < 32u) blend_free_mask |= (1u << b_slot);
                    if (!left && (aux & 1u) != 0u && a_slot < 32u) blend_free_mask |= (1u << a_slot);
                }
                break;
            }
            case VM_OP_BLEND_FINISH: {
                if (pc >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint w2 = material_words[code_base + pc]; pc += 1u;
                uint rc = w2 & 0xffffu;
                uint rd = (w2 >> 16u) & 0xffffu;
                uint count = mem[ra];
                float energy = asfloat(mem[ra + 2u]);
                float transp = asfloat(mem[ra + 3u]);
                uint picked_leaf = mem[ra + 4u];
                float picked_energy = asfloat(mem[ra + 5u]);
                uint only_leaf = mem[ra + 6u];
                uint slot = mem[ra + 7u];
                bool random_leaf = blend_lobe == 0xffffffffu;
                float root_opacity = 1. - min(transp, 1.);
                float p_energy = (!random_leaf && blend_lobe >= count) ? 0. : picked_energy;
                float weight = root_opacity > 0. ? (random_leaf ? energy : p_energy) / root_opacity : 0.;
                mem[rb] = asuint(weight);
                mem[rc] = count;
                float p_weight = root_opacity > 0. ? picked_energy / root_opacity : 0.;
                picked = float2((!random_leaf || only_leaf != 0u) ? -1. : float(picked_leaf), p_weight);
                uint pbase = blend_pool_base + slot * aux;
                if (pbase + aux <= VM_MAX_MEM_WORDS) {
                    for (uint i = 0u; i < aux; ++i) mem[dst + i] = mem[pbase + i];
                }
                if (rd != 0xffffu) mem[dst + rd] = asuint(root_opacity);
                if (slot < 32u) blend_free_mask |= (1u << slot);
                break;
            }
            case VM_OP_PERLIN_3D: {
                float3 p = float3(asfloat(mem[ra]), asfloat(mem[ra + 1u]), asfloat(mem[ra + 2u]));
                mem[dst] = asuint(vm_tex_perlin(p));
                break;
            }
            case VM_OP_FBM_3D: {
                if (pc + 1u >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint w2 = material_words[code_base + pc];
                uint w3 = material_words[code_base + pc + 1u];
                pc += 2u;
                uint rc = w2 & 0xffffu;
                uint rd = (w2 >> 16u) & 0xffffu;
                uint re = w3 & 0xffffu;
                float3 p = float3(asfloat(mem[ra]), asfloat(mem[ra + 1u]), asfloat(mem[ra + 2u]));
                mem[dst] = asuint(vm_tex_fbm_3d(p, asfloat(mem[rb]), asfloat(mem[rc]), asfloat(mem[rd]), mem[re] != 0u));
                break;
            }
            case VM_OP_VORONOI: {
                if (pc + 2u >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint w2 = material_words[code_base + pc];
                uint w3 = material_words[code_base + pc + 1u];
                uint w4 = material_words[code_base + pc + 2u];
                pc += 3u;
                uint rc = w2 & 0xffffu;
                uint rd = (w2 >> 16u) & 0xffffu;
                uint re = w3 & 0xffffu;
                uint rf = (w3 >> 16u) & 0xffffu;
                uint rg = w4 & 0xffffu;
                uint rh = (w4 >> 16u) & 0xffffu;
                float4 p = float4(asfloat(mem[ra]), asfloat(mem[ra + 1u]), asfloat(mem[ra + 2u]), asfloat(mem[ra + 3u]));
                VorkVoronoiRaw vr = vm_tex_voronoi(p, asfloat(mem[rb]), asint(mem[rc]), asfloat(mem[rd]),
                                                   asint(mem[re]), asint(mem[rf]), asfloat(mem[rg]), asfloat(mem[rh]));
                mem[dst] = asuint(vr.distance);
                mem[dst + 1u] = asuint(vr.color.x); mem[dst + 2u] = asuint(vr.color.y); mem[dst + 3u] = asuint(vr.color.z);
                mem[dst + 4u] = asuint(vr.position.x); mem[dst + 5u] = asuint(vr.position.y); mem[dst + 6u] = asuint(vr.position.z);
                mem[dst + 7u] = asuint(vr.w);
                mem[dst + 8u] = asuint(vr.radius);
                break;
            }
            case VM_OP_FRACTAL: {
                if (pc + 3u >= code_len) { status = VM_STATUS_MALFORMED; break; }
                uint w2 = material_words[code_base + pc];
                uint w3 = material_words[code_base + pc + 1u];
                uint w4 = material_words[code_base + pc + 2u];
                uint w5 = material_words[code_base + pc + 3u];
                pc += 4u;
                uint rc = w2 & 0xffffu;
                uint rd = (w2 >> 16u) & 0xffffu;
                uint re = w3 & 0xffffu;
                uint rf = (w3 >> 16u) & 0xffffu;
                uint rg = w4 & 0xffffu;
                uint rh = (w4 >> 16u) & 0xffffu;
                uint ri = w5 & 0xffffu;
                float4 p = float4(asfloat(mem[ra]), asfloat(mem[ra + 1u]), asfloat(mem[ra + 2u]), asfloat(mem[ra + 3u]));
                mem[dst] = asuint(vm_tex_fractal(p, asint(mem[rb]), asfloat(mem[rc]), asfloat(mem[rd]),
                                                 asfloat(mem[re]), mem[rf] != 0u, asint(mem[rg]),
                                                 asfloat(mem[rh]), asfloat(mem[ri])));
                break;
            }
            default:
                status = VM_STATUS_MALFORMED;
                pc = code_len;
                break;
        }
    }

    if (status != VM_STATUS_OK) {
        picked = float2(-1., 1.);
        return status;
    }

    flags = hdr_flags;
    [ForceUnroll] for (uint i = 0u; i < uint(K); ++i) {
        r[i] = asfloat(uint4(mem[r_base + i * 4u], mem[r_base + i * 4u + 1u], mem[r_base + i * 4u + 2u], mem[r_base + i * 4u + 3u]));
    }
    if ((hdr_flags & VM_FLAG_LOBES) != 0u) {
        lobes = asfloat(uint2(mem[lobes_base], mem[lobes_base + 1u]));
    }
    return VM_STATUS_OK;
}

public bool vm_eval_surface<let C : int, let K : int>(
    uint vm_table_base,
    uint program_slot,
    float4 a[C],
    uint input_base,
    uint lobe,
    float u,
    out float4 r[K],
    out float2 lobes,
    out float2 picked,
    out uint flags
) {
    return vm_eval_surface_status<C, K>(
        vm_table_base, program_slot, a, input_base, lobe, u, r, lobes, picked, flags
    ) == VM_STATUS_OK;
}
