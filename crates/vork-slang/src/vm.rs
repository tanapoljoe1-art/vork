//! Compact register-machine bytecode compiler for authored Slang surface programs.
//!
//! Lowers any validated `vork_surface_<tag>` function from `vork-slang`'s `naga::Module` IR
//! into a flat `u32` bytecode stream + read-only constant pool executed by the fixed GPU
//! `material_vm.slang` kernel (zero per-material GPU shader compilation on the critical path).

use anyhow::{Context, Result, bail, ensure};
use naga::{
    BinaryOperator as BinOp, Expression as E, Handle, MathFunction as MathFn, RelationalFunction,
    ScalarKind, Statement as S, TypeInner as TI, UnaryOperator as UnOp,
};
use std::collections::HashMap;

/// Maximum VM register-file size supported by `material_vm.slang` (`uint mem[VM_MAX_MEM_WORDS]`).
/// Host Blend accumulator intrinsics keep all real shaders (including multi-lobe Blender Blends)
/// inside a single fixed 1024-word (4 KB) per-thread register file.
pub const VM_MAX_MEM_WORDS: u32 = 1024;

/// Maximum dynamic instruction count permitted per VM invocation (shared with `material_vm.slang`).
pub use crate::registry::VM_STEP_LIMIT;

/// Execution outcomes shared with `vm_eval_surface_status` in `material_vm.slang`.
pub const VM_STATUS_OK: u32 = 0;
pub const VM_STATUS_NO_PROGRAM: u32 = 1;
pub const VM_STATUS_STEP_LIMIT: u32 = 2;
pub const VM_STATUS_MALFORMED: u32 = 3;

/// Size in 32-bit words of a host-managed `Blend` handle in VM memory:
/// `[count, first_leaf, energy, transparency, picked_leaf, picked_energy, only_leaf, slot]`.
pub const VM_BLEND_HANDLE_WORDS: u32 = 8;

/// Program header flags stored in the VM program table.
pub const VM_FLAG_LOBES: u32 = 1 << 0;
pub const VM_FLAG_HAIR: u32 = 1 << 1;
pub const VM_FLAG_EMISSION: u32 = 1 << 2;
pub const VM_FLAG_PHYSICAL_HAIR: u32 = 1 << 3;

// Opcode table shared with `crates/vork-render/shaders/material_vm.slang`.
pub const OP_RET: u8 = 0;
pub const OP_MOV: u8 = 1;
pub const OP_LOAD_IMM: u8 = 2;
pub const OP_ZERO: u8 = 3;
pub const OP_LOAD_CONST: u8 = 4;
pub const OP_LOAD_CONST_IDX: u8 = 5;
pub const OP_MEM_LOAD_IDX: u8 = 6;
pub const OP_MEM_STORE_IDX: u8 = 7;
pub const OP_JMP: u8 = 8;
pub const OP_JMP_IF_Z: u8 = 9;
pub const OP_JMP_IF_NZ: u8 = 10;

pub const OP_ADD_F: u8 = 11;
pub const OP_SUB_F: u8 = 12;
pub const OP_MUL_F: u8 = 13;
pub const OP_DIV_F: u8 = 14;
pub const OP_MOD_F: u8 = 15;
pub const OP_MIN_F: u8 = 16;
pub const OP_MAX_F: u8 = 17;
pub const OP_POW_F: u8 = 18;

pub const OP_NEG_F: u8 = 19;
pub const OP_ABS_F: u8 = 20;
pub const OP_SQRT_F: u8 = 21;
pub const OP_RSQRT_F: u8 = 22;
pub const OP_FLOOR_F: u8 = 23;
pub const OP_CEIL_F: u8 = 24;
pub const OP_ROUND_F: u8 = 25;
pub const OP_TRUNC_F: u8 = 26;
pub const OP_FRACT_F: u8 = 27;
pub const OP_SIN_F: u8 = 28;
pub const OP_COS_F: u8 = 29;
pub const OP_TAN_F: u8 = 30;
pub const OP_ASIN_F: u8 = 31;
pub const OP_ACOS_F: u8 = 32;
pub const OP_ATAN_F: u8 = 33;
pub const OP_EXP_F: u8 = 34;
pub const OP_EXP2_F: u8 = 35;
pub const OP_LOG_F: u8 = 36;
pub const OP_LOG2_F: u8 = 37;
pub const OP_SIGN_F: u8 = 38;

pub const OP_ATAN2_F: u8 = 39;
pub const OP_FMA_F: u8 = 40;
pub const OP_MIX_F: u8 = 41;
pub const OP_CLAMP_F: u8 = 42;
pub const OP_SMOOTHSTEP_F: u8 = 43;
pub const OP_STEP_F: u8 = 44;
pub const OP_SELECT: u8 = 45;

pub const OP_DOT_F: u8 = 46;
pub const OP_LENGTH_F: u8 = 47;
pub const OP_NORM_F: u8 = 48;
pub const OP_CROSS_F: u8 = 49;
pub const OP_SATURATE_F: u8 = 50;

pub const OP_ADD_I: u8 = 51;
pub const OP_SUB_I: u8 = 52;
pub const OP_MUL_I: u8 = 53;
pub const OP_DIV_I: u8 = 54;
pub const OP_DIV_U: u8 = 55;
pub const OP_MOD_I: u8 = 56;
pub const OP_MOD_U: u8 = 57;
pub const OP_NEG_I: u8 = 58;
pub const OP_MIN_I: u8 = 59;
pub const OP_MAX_I: u8 = 60;
pub const OP_MIN_U: u8 = 61;
pub const OP_MAX_U: u8 = 62;
pub const OP_ABS_I: u8 = 63;
pub const OP_BIT_AND: u8 = 64;
pub const OP_BIT_OR: u8 = 65;
pub const OP_BIT_XOR: u8 = 66;
pub const OP_BIT_NOT: u8 = 67;
pub const OP_SHL: u8 = 68;
pub const OP_SHR_U: u8 = 69;
pub const OP_SHR_I: u8 = 70;

pub const OP_EQ_U: u8 = 71;
pub const OP_NE_U: u8 = 72;
pub const OP_EQ_F: u8 = 73;
pub const OP_NE_F: u8 = 74;
pub const OP_LT_F: u8 = 75;
pub const OP_LE_F: u8 = 76;
pub const OP_LT_I: u8 = 77;
pub const OP_LE_I: u8 = 78;
pub const OP_LT_U: u8 = 79;
pub const OP_LE_U: u8 = 80;

pub const OP_LOG_NOT: u8 = 81;
pub const OP_F2I: u8 = 82;
pub const OP_F2U: u8 = 83;
pub const OP_I2F: u8 = 84;
pub const OP_U2F: u8 = 85;
pub const OP_ISNAN_F: u8 = 86;
pub const OP_ISINF_F: u8 = 87;
pub const OP_ALL_B: u8 = 88;
pub const OP_ANY_B: u8 = 89;

pub const OP_INPUT_WORD: u8 = 90;
pub const OP_SAMPLE_TEX: u8 = 91;
pub const OP_COORD_XFORM: u8 = 92;
pub const OP_ATTR_PROBE: u8 = 93;
pub const OP_BLEND_OVERFLOW: u8 = 94;
pub const OP_SINH_F: u8 = 95;
pub const OP_COSH_F: u8 = 96;
pub const OP_TANH_F: u8 = 97;
pub const OP_CLAMP_I: u8 = 98;
pub const OP_CLAMP_U: u8 = 99;
pub const OP_SIGN_I: u8 = 100;
pub const OP_LDEXP_F: u8 = 101;
pub const OP_COUNTBITS: u8 = 102;
pub const OP_REVERSEBITS: u8 = 103;
pub const OP_FIRSTBITLOW: u8 = 104;
pub const OP_FIRSTBITHIGH: u8 = 105;
pub const OP_BLEND_LEAF: u8 = 106;
pub const OP_BLEND_SUM: u8 = 107;
pub const OP_BLEND_FINISH: u8 = 108;
pub const OP_PERLIN_3D: u8 = 109;
pub const OP_FBM_3D: u8 = 110;
pub const OP_VORONOI: u8 = 111;
pub const OP_FRACTAL: u8 = 112;

/// `OP_BLEND_SUM` aux flags:
/// - bit 0: free left child's closure pool slot if right child wins
/// - bit 1: free right child's closure pool slot if left child wins
/// - bits 2..=3: weight mode (`0` = explicit `(wa, wb)` regs, `1` = `blend(a, b, w)`, `2` = `add(a, b)`)
pub const BLEND_SUM_FREE_A: u8 = 1 << 0;
pub const BLEND_SUM_FREE_B: u8 = 1 << 1;
pub const BLEND_SUM_MODE_WEIGHTS: u8 = 0 << 2;
pub const BLEND_SUM_MODE_LERP: u8 = 1 << 2;
pub const BLEND_SUM_MODE_ADD: u8 = 2 << 2;

pub const COORD_OBJECT_TO_GENERATED: u8 = 0;
pub const COORD_WORLD_TO_OBJECT: u8 = 1;
pub const COORD_WORLD_VECTOR_TO_OBJECT: u8 = 2;
pub const COORD_OBJECT_DIRECTION_TO_WORLD: u8 = 3;
pub const COORD_OBJECT_NORMAL_TO_WORLD: u8 = 4;
pub const COORD_WORLD_NORMAL_TO_OBJECT: u8 = 5;
pub const COORD_WORLD_TO_CAMERA: u8 = 6;
pub const COORD_WORLD_TO_WINDOW: u8 = 7;

#[derive(Clone, Debug)]
pub struct VmProgram {
    pub code: Vec<u32>,
    pub consts: Vec<u32>,
    pub mem_words: u32,
    pub blend_pool_slots: u32,
    pub closure_struct_words: u32,
    pub flags: u32,
    pub context_words: u32,
    pub closure_words: u32,
}

#[derive(Clone, Copy, Debug)]
struct BlendInfo {
    blend_ty: Handle<naga::Type>,
    closure_ty: Handle<naga::Type>,
    closure_words: u32,
    opacity_word_off: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
enum BlendIntrinsic {
    Leaf,
    Add { left_closure: bool, right_closure: bool },
    Blend3 { left_closure: bool, right_closure: bool },
    Sum,
    Count,
    Lobe { checked: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProceduralIntrinsic {
    Perlin3d,
    Fbm3d,
    Voronoi,
    Fractal,
}

#[derive(Clone, Copy, Debug)]
enum Addr {
    Static(u32),
    Dynamic { base: u32, idx_reg: u32, stride: u32, limit: u32 },
    ConstPool(u32),
    ConstDynamic { base: u32, idx_reg: u32, stride: u32, limit: u32 },
}

#[derive(Clone, Debug)]
struct ValueLoc {
    addr: Addr,
    ty: Handle<naga::Type>,
    is_ptr: bool,
}

#[derive(Clone, Debug)]
struct Frame {
    locals: HashMap<Handle<naga::LocalVariable>, u32>,
    local_last_stmt: HashMap<Handle<naga::LocalVariable>, usize>,
    /// Placed local intervals `(start_stmt, end_stmt, offset, len)` for tightening `min_sp`
    /// at each top-level statement so dead future/past locals don't bloat callee stack frames.
    placed_locals: Vec<(usize, usize, u32, u32)>,
    base_sp: u32,
    /// Last top-level statement index that mutates (stores to or passes by pointer) each local.
    /// `None` means the local is never mutated after its declaration/aliasing.
    local_last_write: HashMap<Handle<naga::LocalVariable>, Option<usize>>,
    /// Current top-level statement index (when not inside a loop).
    current_top_stmt: Option<usize>,
    args: Vec<ValueLoc>,
    exprs: HashMap<Handle<naga::Expression>, ValueLoc>,
    min_sp: u32,
    ret_dst: Option<u32>,
    ret_jumps: Vec<usize>,
    loop_stack: Vec<LoopTarget>,
}

#[derive(Clone, Debug)]
struct LoopTarget {
    is_switch: bool,
    break_jumps: Vec<usize>,
    continue_jumps: Vec<usize>,
}

struct Compiler<'a> {
    module: &'a naga::Module,
    types: naga::UniqueArena<naga::Type>,
    code: Vec<u32>,
    consts: Vec<u32>,
    const_cache: HashMap<Handle<naga::Constant>, (u32, u32)>, // (const_pool_offset, word_len)
    sp: u32,
    peak_sp: u32,
    fn_by_name: HashMap<&'a str, Handle<naga::Function>>,
    /// Maps a type handle to its flat word size.
    type_sizes: HashMap<Handle<naga::Type>, u32>,
    /// Synthetic scalar/vector types for temporary typing if needed.
    bool_ty: Option<Handle<naga::Type>>,
    u32_ty: Option<Handle<naga::Type>>,
    f32_ty: Option<Handle<naga::Type>>,
    /// Host Blend accumulator metadata & recognized Blend API functions.
    blend_info: Option<BlendInfo>,
    blend_intrinsics: HashMap<Handle<naga::Function>, BlendIntrinsic>,
    blend_slot_live: u32,
    blend_slot_peak: u32,
    /// Per-program `_<tag>` suffix stripped when matching compiler-reserved stdlib helpers.
    tag_suffix: Option<String>,
    /// Test-only switch to force normal inlining of `vork_std_*` procedural kernels
    /// so CPU tests can compare host opcodes directly against the inlined Slang IR.
    #[cfg(test)]
    enable_procedural_intrinsics: bool,
}

fn matches_slang_base_name(name: &str, base: &str, tag_suffix: Option<&str>) -> bool {
    let stripped = tag_suffix.and_then(|s| name.strip_suffix(s)).unwrap_or(name);
    stripped == base
        || stripped
            .strip_prefix(base)
            .is_some_and(|rest| rest.starts_with('_') && rest.len() > 1 && rest[1..].bytes().all(|b| b.is_ascii_digit()))
}

fn pack0(op: u8, aux: u8, dst: u32) -> u32 {
    debug_assert!(dst <= 0xffff);
    (op as u32) | ((aux as u32) << 8) | ((dst & 0xffff) << 16)
}

fn pack1(a: u32, b: u32) -> u32 {
    debug_assert!(a <= 0xffff && b <= 0xffff);
    (a & 0xffff) | ((b & 0xffff) << 16)
}

impl<'a> Compiler<'a> {
    fn new(module: &'a naga::Module) -> Self {
        let mut types = module.types.clone();
        for scalar in [naga::Scalar::F32, naga::Scalar::I32, naga::Scalar::U32, naga::Scalar::BOOL] {
            types.insert(naga::Type { name: None, inner: TI::Scalar(scalar) }, naga::Span::UNDEFINED);
            for size in [naga::VectorSize::Bi, naga::VectorSize::Tri, naga::VectorSize::Quad] {
                types.insert(naga::Type { name: None, inner: TI::Vector { size, scalar } }, naga::Span::UNDEFINED);
            }
        }
        let mut fn_by_name = HashMap::new();
        for (h, f) in module.functions.iter() {
            if let Some(name) = f.name.as_deref() {
                fn_by_name.insert(name, h);
            }
        }
        let mut bool_ty = None;
        let mut u32_ty = None;
        let mut f32_ty = None;
        for (h, t) in types.iter() {
            if let TI::Scalar(s) = t.inner {
                match s.kind {
                    ScalarKind::Bool => bool_ty = Some(h),
                    ScalarKind::Uint if s.width == 4 => u32_ty = Some(h),
                    ScalarKind::Float if s.width == 4 => f32_ty = Some(h),
                    _ => {}
                }
            }
        }
        Self {
            module,
            types,
            code: Vec::with_capacity(256),
            consts: Vec::new(),
            const_cache: HashMap::new(),
            sp: 0,
            peak_sp: 0,
            fn_by_name,
            type_sizes: HashMap::new(),
            bool_ty,
            u32_ty,
            f32_ty,
            blend_info: None,
            blend_intrinsics: HashMap::new(),
            blend_slot_live: 0,
            blend_slot_peak: 0,
            tag_suffix: None,
            #[cfg(test)]
            enable_procedural_intrinsics: true,
        }
    }

    /// Detect `openpbr::module`'s `Blend` struct and its closed set of API functions
    /// (`blend`, `add`, `blend_sum`, `vork_blend_count`, `vork_lobe`, `vork_checked_lobe`).
    /// When no reachable non-Blend function touches `Blend` fields directly, replace
    /// `struct Blend` (261–385+ words) with an 8-word host-managed handle so every
    /// multi-lobe Blender shader executes in a single pass inside `mem[1024]`.
    fn init_blend_intrinsics(&mut self, entry_h: Handle<naga::Function>, surface_name: &str) -> Result<()> {
        let tag_suffix = surface_name.rsplit_once("_0_").map(|(_, t)| format!("_{t}"));
        let tag = tag_suffix.as_deref();
        // Discover the exact `(blend_ty, closure_ty)` handles directly from `vork_lobe` /
        // `vork_checked_lobe` (the module may also contain an unused unsuffixed `Closure` type).
        let unwrap_val_ty = |ty: Handle<naga::Type>| -> Handle<naga::Type> {
            match self.module.types[ty].inner {
                TI::Pointer { base, .. } => base,
                _ => ty,
            }
        };
        let is_scalar = |ty: Handle<naga::Type>, kind: ScalarKind| -> bool {
            matches!(self.module.types[ty].inner, TI::Scalar(s) if s.kind == kind)
        };
        let is_ptr_to_scalar = |ty: Handle<naga::Type>, kind: ScalarKind| -> bool {
            matches!(self.module.types[ty].inner, TI::Pointer { base, .. } if is_scalar(base, kind))
        };

        let mut blend_ty = None;
        let mut closure_ty = None;
        for (_, f) in self.module.functions.iter() {
            let Some(name) = f.name.as_deref() else { continue };
            let Some(ret) = f.result.as_ref().map(|r| r.ty) else { continue };
            let args = &f.arguments;
            let is_lobe = matches_slang_base_name(name, "vork_lobe", tag)
                && args.len() == 5
                && is_scalar(args[1].ty, ScalarKind::Uint)
                && is_scalar(args[2].ty, ScalarKind::Float)
                && is_ptr_to_scalar(args[3].ty, ScalarKind::Float)
                && is_ptr_to_scalar(args[4].ty, ScalarKind::Uint);
            let is_checked = matches_slang_base_name(name, "vork_checked_lobe", tag)
                && args.len() == 6
                && is_scalar(args[1].ty, ScalarKind::Uint)
                && is_scalar(args[2].ty, ScalarKind::Uint)
                && is_scalar(args[3].ty, ScalarKind::Float)
                && is_ptr_to_scalar(args[4].ty, ScalarKind::Float)
                && is_ptr_to_scalar(args[5].ty, ScalarKind::Uint);
            if is_lobe || is_checked {
                let bty = unwrap_val_ty(args[0].ty);
                if let TI::Struct { members, .. } = &self.module.types[bty].inner
                    && members.iter().any(|m| m.name.as_deref().is_some_and(|n| matches_slang_base_name(n, "lobes", tag)))
                    && members.iter().any(|m| m.name.as_deref().is_some_and(|n| matches_slang_base_name(n, "weights", tag)))
                    && members.iter().any(|m| m.name.as_deref().is_some_and(|n| matches_slang_base_name(n, "count", tag)))
                {
                    blend_ty = Some(bty);
                    closure_ty = Some(ret);
                    break;
                }
            }
        }
        let (Some(blend_ty), Some(closure_ty)) = (blend_ty, closure_ty) else {
            return Ok(());
        };
        let closure_words = self.type_words(closure_ty)?;
        if closure_words == 0 || closure_words > 255 {
            return Ok(());
        }
        let opacity_word_off = match &self.module.types[closure_ty].inner {
            TI::Struct { members, .. } => {
                let mut off = 0u32;
                let mut found = None;
                for m in members {
                    if m.name.as_deref().is_some_and(|n| matches_slang_base_name(n, "geometry_opacity", tag)) {
                        found = Some(off);
                        break;
                    }
                    off += self.type_words(m.ty)?;
                }
                found
            }
            _ => None,
        };

        let mut intrinsics = HashMap::new();
        for (fh, f) in self.module.functions.iter() {
            let Some(name) = f.name.as_deref() else { continue };
            let ret = f.result.as_ref().map(|r| r.ty);
            let args = &f.arguments;
            if matches_slang_base_name(name, "blend", tag) && ret == Some(blend_ty) {
                if args.len() == 1 && unwrap_val_ty(args[0].ty) == closure_ty {
                    intrinsics.insert(fh, BlendIntrinsic::Leaf);
                } else if args.len() == 3 && is_scalar(args[2].ty, ScalarKind::Float) {
                    let a0 = unwrap_val_ty(args[0].ty);
                    let a1 = unwrap_val_ty(args[1].ty);
                    if (a0 == blend_ty || a0 == closure_ty) && (a1 == blend_ty || a1 == closure_ty) {
                        intrinsics.insert(
                            fh,
                            BlendIntrinsic::Blend3 {
                                left_closure: a0 == closure_ty,
                                right_closure: a1 == closure_ty,
                            },
                        );
                    }
                }
            } else if matches_slang_base_name(name, "add", tag) && ret == Some(blend_ty) && args.len() == 2 {
                let a0 = unwrap_val_ty(args[0].ty);
                let a1 = unwrap_val_ty(args[1].ty);
                if (a0 == blend_ty || a0 == closure_ty) && (a1 == blend_ty || a1 == closure_ty) {
                    intrinsics.insert(
                        fh,
                        BlendIntrinsic::Add {
                            left_closure: a0 == closure_ty,
                            right_closure: a1 == closure_ty,
                        },
                    );
                }
            } else if matches_slang_base_name(name, "blend_sum", tag)
                && ret == Some(blend_ty)
                && args.len() == 4
                && unwrap_val_ty(args[0].ty) == blend_ty
                && unwrap_val_ty(args[1].ty) == blend_ty
                && is_scalar(args[2].ty, ScalarKind::Float)
                && is_scalar(args[3].ty, ScalarKind::Float)
            {
                intrinsics.insert(fh, BlendIntrinsic::Sum);
            } else if matches_slang_base_name(name, "vork_blend_count", tag)
                && ret.is_some_and(|r| is_scalar(r, ScalarKind::Uint))
                && args.len() == 1
                && unwrap_val_ty(args[0].ty) == blend_ty
            {
                intrinsics.insert(fh, BlendIntrinsic::Count);
            } else if matches_slang_base_name(name, "vork_lobe", tag)
                && ret == Some(closure_ty)
                && args.len() == 5
                && unwrap_val_ty(args[0].ty) == blend_ty
                && is_scalar(args[1].ty, ScalarKind::Uint)
                && is_scalar(args[2].ty, ScalarKind::Float)
                && is_ptr_to_scalar(args[3].ty, ScalarKind::Float)
                && is_ptr_to_scalar(args[4].ty, ScalarKind::Uint)
            {
                intrinsics.insert(fh, BlendIntrinsic::Lobe { checked: false });
            } else if matches_slang_base_name(name, "vork_checked_lobe", tag)
                && ret == Some(closure_ty)
                && args.len() == 6
                && unwrap_val_ty(args[0].ty) == blend_ty
                && is_scalar(args[1].ty, ScalarKind::Uint)
                && is_scalar(args[2].ty, ScalarKind::Uint)
                && is_scalar(args[3].ty, ScalarKind::Float)
                && is_ptr_to_scalar(args[4].ty, ScalarKind::Float)
                && is_ptr_to_scalar(args[5].ty, ScalarKind::Uint)
            {
                intrinsics.insert(fh, BlendIntrinsic::Lobe { checked: true });
            }
        }
        if !intrinsics.values().any(|k| matches!(k, BlendIntrinsic::Lobe { .. })) {
            return Ok(());
        }

        // Verify no function reachable from `entry_h` (stopping at recognized Blend intrinsics)
        // directly accesses fields of `blend_ty` or composes a raw `blend_ty` struct.
        let mut visited = std::collections::HashSet::new();
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(entry_h);
        visited.insert(entry_h);
        let mut direct_blend_access = false;
        while let Some(fh) = queue.pop_front() {
            let f = &self.module.functions[fh];
            for (_, expr) in f.expressions.iter() {
                match expr {
                    E::Compose { ty, .. } if *ty == blend_ty => {
                        direct_blend_access = true;
                        break;
                    }
                    E::AccessIndex { base, .. } | E::Access { base, .. } => {
                        if self.expr_is_blend_ty(f, *base, blend_ty) {
                            direct_blend_access = true;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if direct_blend_access {
                break;
            }
            Self::collect_called_functions(&f.body, &mut |callee| {
                if !intrinsics.contains_key(&callee) && visited.insert(callee) {
                    queue.push_back(callee);
                }
            });
        }
        if direct_blend_access {
            return Ok(());
        }

        self.type_sizes.insert(blend_ty, VM_BLEND_HANDLE_WORDS);
        self.blend_info = Some(BlendInfo {
            blend_ty,
            closure_ty,
            closure_words,
            opacity_word_off,
        });
        self.blend_intrinsics = intrinsics;
        Ok(())
    }

    fn expr_is_blend_ty(&self, func: &naga::Function, h: Handle<naga::Expression>, blend_ty: Handle<naga::Type>) -> bool {
        let unwrap = |ty: Handle<naga::Type>| match self.module.types[ty].inner {
            TI::Pointer { base, .. } => base,
            _ => ty,
        };
        match func.expressions[h] {
            E::LocalVariable(lv) => unwrap(func.local_variables[lv].ty) == blend_ty,
            E::FunctionArgument(i) => unwrap(func.arguments[i as usize].ty) == blend_ty,
            E::Load { pointer } => self.expr_is_blend_ty(func, pointer, blend_ty),
            E::CallResult(fh) => self.module.functions[fh].result.as_ref().is_some_and(|r| unwrap(r.ty) == blend_ty),
            E::ZeroValue(ty) | E::Compose { ty, .. } => ty == blend_ty,
            _ => false,
        }
    }

    fn collect_called_functions(block: &naga::Block, visit: &mut impl FnMut(Handle<naga::Function>)) {
        for stmt in block.iter() {
            match stmt {
                S::Call { function, .. } => visit(*function),
                S::Block(b) => Self::collect_called_functions(b, visit),
                S::If { accept, reject, .. } => {
                    Self::collect_called_functions(accept, visit);
                    Self::collect_called_functions(reject, visit);
                }
                S::Switch { cases, .. } => {
                    for c in cases {
                        Self::collect_called_functions(&c.body, visit);
                    }
                }
                S::Loop { body, continuing, .. } => {
                    Self::collect_called_functions(body, visit);
                    Self::collect_called_functions(continuing, visit);
                }
                _ => {}
            }
        }
    }

    fn alloc(&mut self, words: u32) -> Result<u32> {
        let base = self.sp;
        let next = base.checked_add(words).context("VM memory overflow")?;
        ensure!(
            next <= VM_MAX_MEM_WORDS,
            "VM program requires {next} memory words, exceeding limit {VM_MAX_MEM_WORDS}"
        );
        self.sp = next;
        if next > self.peak_sp {
            self.peak_sp = next;
        }
        Ok(base)
    }

    fn type_words(&mut self, ty: Handle<naga::Type>) -> Result<u32> {
        if let Some(&w) = self.type_sizes.get(&ty) {
            return Ok(w);
        }
        let w = match &self.types[ty].inner {
            TI::Scalar(s) => {
                ensure!(s.width <= 4, "unsupported scalar width {}", s.width);
                1
            }
            TI::Vector { size, scalar } => {
                ensure!(scalar.width <= 4, "unsupported vector scalar width {}", scalar.width);
                *size as u32
            }
            TI::Matrix { columns, rows, .. } => (*columns as u32) * (*rows as u32),
            TI::Array { base, size: naga::ArraySize::Constant(n), .. } => {
                let (base, n) = (*base, n.get());
                self.type_words(base)? * n
            }
            TI::Struct { members, .. } => {
                let member_tys: Vec<_> = members.iter().map(|m| m.ty).collect();
                let mut total = 0u32;
                for mty in member_tys {
                    total += self.type_words(mty)?;
                }
                total
            }
            TI::Pointer { base, .. } => {
                let base = *base;
                self.type_words(base)?
            }
            other => bail!("unsupported naga type in VM: {other:?}"),
        };
        self.type_sizes.insert(ty, w);
        Ok(w)
    }

    fn member_offset(&mut self, struct_ty: Handle<naga::Type>, index: u32) -> Result<(u32, Handle<naga::Type>)> {
        let member_tys: Vec<_> = match &self.types[struct_ty].inner {
            TI::Struct { members, .. } => members.iter().map(|m| m.ty).collect(),
            _ => bail!("expected struct type for member access"),
        };
        let mut off = 0u32;
        for (i, mty) in member_tys.into_iter().enumerate() {
            if i as u32 == index {
                return Ok((off, mty));
            }
            off += self.type_words(mty)?;
        }
        bail!("struct member index {index} out of bounds")
    }

    fn elem_info(&mut self, ty: Handle<naga::Type>) -> Result<(u32, u32, Handle<naga::Type>)> {
        // Returns (stride_words, count, element_type_handle)
        match self.types[ty].inner.clone() {
            TI::Array { base, size: naga::ArraySize::Constant(n), .. } => {
                let stride = self.type_words(base)?;
                Ok((stride, n.get(), base))
            }
            TI::Vector { size, scalar } => {
                let scalar_h = self.find_scalar_ty(scalar)?;
                Ok((1, size as u32, scalar_h))
            }
            TI::Matrix { columns, rows, scalar } => {
                let col_h = self.find_vec_ty(rows, scalar)?;
                Ok((rows as u32, columns as u32, col_h))
            }
            other => bail!("cannot index into type {other:?}"),
        }
    }

    fn find_scalar_ty(&self, scalar: naga::Scalar) -> Result<Handle<naga::Type>> {
        for (h, t) in self.types.iter() {
            if let TI::Scalar(s) = t.inner && s == scalar {
                return Ok(h);
            }
        }
        // Fallback: any matching kind
        for (h, t) in self.types.iter() {
            if let TI::Scalar(s) = t.inner && s.kind == scalar.kind {
                return Ok(h);
            }
        }
        bail!("missing scalar type {scalar:?} in module")
    }

    fn find_vec_ty(&self, size: naga::VectorSize, scalar: naga::Scalar) -> Result<Handle<naga::Type>> {
        for (h, t) in self.types.iter() {
            if let TI::Vector { size: s, scalar: sc } = t.inner && s == size && sc == scalar {
                return Ok(h);
            }
        }
        bail!("missing vector type {size:?}x{scalar:?} in module")
    }

    fn scalar_kind(&self, ty: Handle<naga::Type>) -> Option<(ScalarKind, u8)> {
        match self.types[ty].inner {
            TI::Scalar(s) => Some((s.kind, 1)),
            TI::Vector { size, scalar } => Some((scalar.kind, size as u8)),
            _ => None,
        }
    }

    fn emit2(&mut self, op: u8, aux: u8, dst: u32, a: u32, b: u32) {
        self.code.push(pack0(op, aux, dst));
        self.code.push(pack1(a, b));
    }

    fn emit_imm(&mut self, op: u8, aux: u8, dst: u32, imm: u32) -> usize {
        let pos = self.code.len();
        self.code.push(pack0(op, aux, dst));
        self.code.push(imm);
        pos
    }

    fn emit3(&mut self, op: u8, aux: u8, dst: u32, a: u32, b: u32, c: u32, d: u32) {
        self.code.push(pack0(op, aux, dst));
        self.code.push(pack1(a, b));
        self.code.push(pack1(c, d));
    }

    fn patch_jump(&mut self, instr_word_pos: usize, target_pc: usize) {
        self.code[instr_word_pos + 1] = target_pc as u32;
    }

    fn emit_mov_words(&mut self, dst: u32, src: u32, mut words: u32) {
        let mut d = dst;
        let mut s = src;
        while words > 0 {
            let chunk = words.min(255);
            if d != s {
                self.emit2(OP_MOV, chunk as u8, d, s, 0);
            }
            d += chunk;
            s += chunk;
            words -= chunk;
        }
    }

    fn emit_zero_words(&mut self, dst: u32, words: u32) {
        if words == 0 {
            return;
        }
        if words <= 255 {
            self.emit_imm(OP_ZERO, words as u8, dst, 0);
        } else {
            self.emit_imm(OP_ZERO, 0, dst, words);
        }
    }

    fn emit_load_const_words(&mut self, dst: u32, const_off: u32, mut words: u32) {
        let mut d = dst;
        let mut c = const_off;
        while words > 0 {
            let chunk = words.min(255);
            self.emit_imm(OP_LOAD_CONST, chunk as u8, d, c);
            d += chunk;
            c += chunk;
            words -= chunk;
        }
    }

    fn materialize(&mut self, loc: &ValueLoc) -> Result<u32> {
        let words = self.type_words(loc.ty)?;
        match loc.addr {
            Addr::Static(off) => Ok(off),
            Addr::ConstPool(off) => {
                let dst = self.alloc(words)?;
                self.emit_load_const_words(dst, off, words);
                Ok(dst)
            }
            Addr::Dynamic { base, idx_reg, stride, limit } => {
                let dst = self.alloc(words)?;
                self.emit_dynamic_mem_load(dst, base, idx_reg, stride, limit, words);
                Ok(dst)
            }
            Addr::ConstDynamic { base, idx_reg, stride, limit } => {
                let dst = self.alloc(words)?;
                self.emit_dynamic_const_load(dst, base, idx_reg, stride, limit, words);
                Ok(dst)
            }
        }
    }

    fn emit_dynamic_mem_load(&mut self, dst: u32, base: u32, idx_reg: u32, stride: u32, limit: u32, words: u32) {
        // Clamp index to [0, limit-1] if needed, then load `words` from mem[base + idx * stride].
        let mut rem = words;
        let mut d = dst;
        let mut b = base;
        while rem > 0 {
            let chunk = rem.min(255);
            self.emit3(OP_MEM_LOAD_IDX, chunk as u8, d, idx_reg, b, stride, limit);
            d += chunk;
            b += chunk;
            rem -= chunk;
        }
    }

    fn emit_dynamic_const_load(&mut self, dst: u32, base: u32, idx_reg: u32, stride: u32, limit: u32, words: u32) {
        let mut rem = words;
        let mut d = dst;
        let mut b = base;
        while rem > 0 {
            let chunk = rem.min(255);
            self.emit3(OP_LOAD_CONST_IDX, chunk as u8, d, idx_reg, b, stride, limit);
            d += chunk;
            b += chunk;
            rem -= chunk;
        }
    }

    fn emit_store_to_addr(&mut self, dst: Addr, src_reg: u32, words: u32) -> Result<()> {
        match dst {
            Addr::Static(off) => {
                self.emit_mov_words(off, src_reg, words);
                Ok(())
            }
            Addr::Dynamic { base, idx_reg, stride, limit } => {
                let mut rem = words;
                let mut s = src_reg;
                let mut b = base;
                while rem > 0 {
                    let chunk = rem.min(255);
                    self.emit3(OP_MEM_STORE_IDX, chunk as u8, b, idx_reg, s, stride, limit);
                    s += chunk;
                    b += chunk;
                    rem -= chunk;
                }
                Ok(())
            }
            Addr::ConstPool(_) | Addr::ConstDynamic { .. } => {
                bail!("cannot store to read-only constant pool")
            }
        }
    }

    fn eval_global_expr_words(&mut self, h: Handle<naga::Expression>) -> Result<Vec<u32>> {
        match &self.module.global_expressions[h] {
            E::Literal(lit) => Ok(vec![literal_bits(*lit)?]),
            E::ZeroValue(ty) => {
                let w = self.type_words(*ty)?;
                Ok(vec![0u32; w as usize])
            }
            E::Constant(c) => {
                let init = self.module.constants[*c].init;
                self.eval_global_expr_words(init)
            }
            E::Compose { components, .. } => {
                let mut out = Vec::new();
                for &c in components {
                    out.extend(self.eval_global_expr_words(c)?);
                }
                Ok(out)
            }
            E::Splat { size, value } => {
                let v = self.eval_global_expr_words(*value)?;
                ensure!(v.len() == 1);
                Ok(vec![v[0]; *size as usize])
            }
            other => bail!("unsupported global expression in VM constant: {other:?}"),
        }
    }

    fn const_pool_for(&mut self, c: Handle<naga::Constant>) -> Result<(u32, u32)> {
        if let Some(&entry) = self.const_cache.get(&c) {
            return Ok(entry);
        }
        let init = self.module.constants[c].init;
        let words = self.eval_global_expr_words(init)?;
        let off = self.consts.len() as u32;
        let len = words.len() as u32;
        self.consts.extend_from_slice(&words);
        self.const_cache.insert(c, (off, len));
        Ok((off, len))
    }

    fn expr_type(&self, func: &naga::Function, frame: &Frame, h: Handle<naga::Expression>) -> Result<Handle<naga::Type>> {
        if let Some(loc) = frame.exprs.get(&h) {
            return Ok(loc.ty);
        }
        match &func.expressions[h] {
            E::Literal(lit) => {
                let scalar = match lit {
                    naga::Literal::F32(_) => naga::Scalar::F32,
                    naga::Literal::I32(_) => naga::Scalar::I32,
                    naga::Literal::U32(_) => naga::Scalar::U32,
                    naga::Literal::Bool(_) => naga::Scalar::BOOL,
                    other => bail!("unsupported literal {other:?}"),
                };
                self.find_scalar_ty(scalar)
            }
            E::Constant(c) => Ok(self.module.constants[*c].ty),
            E::ZeroValue(ty) => Ok(*ty),
            E::Compose { ty, .. } => Ok(*ty),
            E::LocalVariable(lv) => Ok(func.local_variables[*lv].ty),
            E::FunctionArgument(i) => Ok(frame.args[*i as usize].ty),
            E::Load { pointer } => self.expr_type(func, frame, *pointer),
            E::AccessIndex { base, index } => {
                let bty = self.expr_type(func, frame, *base)?;
                match &self.types[bty].inner {
                    TI::Struct { members, .. } => Ok(members[*index as usize].ty),
                    TI::Array { base, .. } => Ok(*base),
                    TI::Vector { scalar, .. } => self.find_scalar_ty(*scalar),
                    TI::Matrix { rows, scalar, .. } => self.find_vec_ty(*rows, *scalar),
                    TI::Pointer { base, .. } => match &self.types[*base].inner {
                        TI::Struct { members, .. } => Ok(members[*index as usize].ty),
                        TI::Array { base, .. } => Ok(*base),
                        TI::Vector { scalar, .. } => self.find_scalar_ty(*scalar),
                        TI::Matrix { rows, scalar, .. } => self.find_vec_ty(*rows, *scalar),
                        other => bail!("cannot access index on pointer to {other:?}"),
                    },
                    other => bail!("cannot access index on {other:?}"),
                }
            }
            E::Access { base, .. } => {
                let bty = self.expr_type(func, frame, *base)?;
                let bty = match self.types[bty].inner {
                    TI::Pointer { base, .. } => base,
                    _ => bty,
                };
                match &self.types[bty].inner {
                    TI::Array { base, .. } => Ok(*base),
                    TI::Vector { scalar, .. } => self.find_scalar_ty(*scalar),
                    TI::Matrix { rows, scalar, .. } => self.find_vec_ty(*rows, *scalar),
                    other => bail!("cannot dynamic-index into {other:?}"),
                }
            }
            E::Splat { size, value } => {
                let vty = self.expr_type(func, frame, *value)?;
                let TI::Scalar(s) = self.types[vty].inner else {
                    bail!("splat of non-scalar");
                };
                self.find_vec_ty(*size, s)
            }
            E::Swizzle { size, vector, .. } => {
                let vty = self.expr_type(func, frame, *vector)?;
                let TI::Vector { scalar, .. } = self.types[vty].inner else {
                    bail!("swizzle of non-vector");
                };
                self.find_vec_ty(*size, scalar)
            }
            E::Unary { expr, .. } => self.expr_type(func, frame, *expr),
            E::Binary { op, left, right } => {
                let lty = self.expr_type(func, frame, *left)?;
                let rty = self.expr_type(func, frame, *right)?;
                match op {
                    BinOp::Equal | BinOp::NotEqual | BinOp::Less | BinOp::LessEqual
                    | BinOp::Greater | BinOp::GreaterEqual | BinOp::LogicalAnd | BinOp::LogicalOr => {
                        match self.types[lty].inner {
                            TI::Vector { size, .. } => self.find_vec_ty(size, naga::Scalar::BOOL),
                            _ => self.bool_ty.context("missing bool type in module"),
                        }
                    }
                    BinOp::Multiply => {
                        match (&self.types[lty].inner, &self.types[rty].inner) {
                            (TI::Matrix { rows, scalar, .. }, TI::Vector { .. }) => self.find_vec_ty(*rows, *scalar),
                            (TI::Vector { .. }, TI::Matrix { columns, scalar, .. }) => self.find_vec_ty(*columns, *scalar),
                            (TI::Scalar(_), TI::Vector { .. } | TI::Matrix { .. }) => Ok(rty),
                            _ => Ok(lty),
                        }
                    }
                    _ => {
                        if matches!(self.types[lty].inner, TI::Scalar(_))
                            && matches!(self.types[rty].inner, TI::Vector { .. })
                        {
                            Ok(rty)
                        } else {
                            Ok(lty)
                        }
                    }
                }
            }
            E::Select { accept, .. } => self.expr_type(func, frame, *accept),
            E::As { expr, kind, .. } => {
                let ety = self.expr_type(func, frame, *expr)?;
                let scalar = naga::Scalar { kind: *kind, width: if *kind == ScalarKind::Bool { 1 } else { 4 } };
                match self.types[ety].inner {
                    TI::Vector { size, .. } => self.find_vec_ty(size, scalar),
                    _ => self.find_scalar_ty(scalar),
                }
            }
            E::Math { fun, arg, .. } => {
                let aty = self.expr_type(func, frame, *arg)?;
                match fun {
                    MathFn::Dot | MathFn::Length | MathFn::Distance => {
                        self.f32_ty.context("missing f32 type")
                    }
                    MathFn::Transpose => {
                        if let TI::Matrix { columns, rows, scalar } = self.types[aty].inner {
                            for (h, t) in self.types.iter() {
                                if let TI::Matrix { columns: c, rows: r, scalar: s } = t.inner
                                    && c == rows && r == columns && s == scalar
                                {
                                    return Ok(h);
                                }
                            }
                        }
                        Ok(aty)
                    }
                    _ => Ok(aty),
                }
            }
            E::Relational { fun, argument } => {
                let aty = self.expr_type(func, frame, *argument)?;
                match fun {
                    RelationalFunction::All | RelationalFunction::Any => {
                        self.bool_ty.context("missing bool type")
                    }
                    RelationalFunction::IsNan | RelationalFunction::IsInf => {
                        match self.types[aty].inner {
                            TI::Vector { size, .. } => self.find_vec_ty(size, naga::Scalar::BOOL),
                            _ => self.bool_ty.context("missing bool type"),
                        }
                    }
                }
            }
            E::CallResult(callee) => {
                self.module.functions[*callee]
                    .result
                    .as_ref()
                    .map(|r| r.ty)
                    .context("CallResult for void function")
            }
            other => bail!("cannot infer type of expression {other:?}"),
        }
    }

    fn eval_expr(&mut self, func: &naga::Function, frame: &mut Frame, h: Handle<naga::Expression>) -> Result<ValueLoc> {
        if let Some(loc) = frame.exprs.get(&h) {
            return Ok(loc.clone());
        }
        let loc = self.eval_expr_uncached(func, frame, h)?;
        // Only cache pure expressions or pointers; Load/CallResult are already in frame.exprs when
        // emitted. Inside loops, never cache lazy-emitting Literal/Constant/ZeroValue because a
        // `continue` before the first use would jump to `continuing` with that slot uninitialized.
        let skip_cache = matches!(func.expressions[h], E::Load { .. })
            || (!frame.loop_stack.is_empty()
                && matches!(func.expressions[h], E::Literal(_) | E::Constant(_) | E::ZeroValue(_)));
        if !skip_cache {
            frame.exprs.insert(h, loc.clone());
        }
        Ok(loc)
    }

    fn eval_expr_uncached(&mut self, func: &naga::Function, frame: &mut Frame, h: Handle<naga::Expression>) -> Result<ValueLoc> {
        match &func.expressions[h] {
            E::Literal(lit) => {
                let bits = literal_bits(*lit)?;
                let ty = self.expr_type(func, frame, h)?;
                let dst = self.alloc(1)?;
                self.emit_imm(OP_LOAD_IMM, 0, dst, bits);
                Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false })
            }
            E::Constant(c) => {
                let ty = self.module.constants[*c].ty;
                let (off, len) = self.const_pool_for(*c)?;
                if len == 1 {
                    let dst = self.alloc(1)?;
                    let val = self.consts[off as usize];
                    self.emit_imm(OP_LOAD_IMM, 0, dst, val);
                    Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false })
                } else {
                    Ok(ValueLoc { addr: Addr::ConstPool(off), ty, is_ptr: false })
                }
            }
            E::ZeroValue(ty) => {
                let words = self.type_words(*ty)?;
                let dst = self.alloc(words)?;
                self.emit_zero_words(dst, words);
                Ok(ValueLoc { addr: Addr::Static(dst), ty: *ty, is_ptr: false })
            }
            E::LocalVariable(lv) => {
                let &off = frame.locals.get(lv).context("missing local variable slot")?;
                let ty = func.local_variables[*lv].ty;
                Ok(ValueLoc { addr: Addr::Static(off), ty, is_ptr: true })
            }
            E::FunctionArgument(i) => Ok(frame.args[*i as usize].clone()),
            E::Load { pointer } => {
                let ptr = self.eval_expr(func, frame, *pointer)?;
                // Zero-copy load when the underlying local variable is immutable from this
                // statement onward (e.g. read-only `ShadingContext` aliases or unpacked structs).
                if let Addr::Static(off) = ptr.addr
                    && let Some(lv) = Self::root_local_var(func, *pointer)
                    && let Some(&last_w) = frame.local_last_write.get(&lv)
                {
                    let immutable = match last_w {
                        None => true,
                        Some(w_idx) => {
                            frame.loop_stack.is_empty()
                                && frame.current_top_stmt.is_some_and(|cur| cur > w_idx)
                        }
                    };
                    if immutable {
                        return Ok(ValueLoc { addr: Addr::Static(off), ty: ptr.ty, is_ptr: false });
                    }
                }
                let words = self.type_words(ptr.ty)?;
                let dst = self.alloc(words)?;
                let src = self.materialize(&ptr)?;
                self.emit_mov_words(dst, src, words);
                Ok(ValueLoc { addr: Addr::Static(dst), ty: ptr.ty, is_ptr: false })
            }
            E::AccessIndex { base, index } => {
                let b = self.eval_expr(func, frame, *base)?;
                let (off_add, elem_ty) = match self.types[b.ty].inner.clone() {
                    TI::Struct { .. } => self.member_offset(b.ty, *index)?,
                    TI::Array { base: eb, .. } => (self.type_words(eb)? * (*index), eb),
                    TI::Vector { scalar, .. } => (*index, self.find_scalar_ty(scalar)?),
                    TI::Matrix { rows, scalar, .. } => ((rows as u32) * (*index), self.find_vec_ty(rows, scalar)?),
                    other => bail!("AccessIndex on unsupported type {other:?}"),
                };
                let addr = match b.addr {
                    Addr::Static(base_off) => Addr::Static(base_off + off_add),
                    Addr::ConstPool(base_off) => Addr::ConstPool(base_off + off_add),
                    Addr::Dynamic { base, idx_reg, stride, limit } => {
                        Addr::Dynamic { base: base + off_add, idx_reg, stride, limit }
                    }
                    Addr::ConstDynamic { base, idx_reg, stride, limit } => {
                        Addr::ConstDynamic { base: base + off_add, idx_reg, stride, limit }
                    }
                };
                Ok(ValueLoc { addr, ty: elem_ty, is_ptr: b.is_ptr })
            }
            E::Access { base, index } => {
                let b = self.eval_expr(func, frame, *base)?;
                let idx_loc = self.eval_expr(func, frame, *index)?;
                let idx_reg = self.materialize(&idx_loc)?;
                let (stride, limit, elem_ty) = self.elem_info(b.ty)?;
                let addr = match b.addr {
                    Addr::Static(base_off) => Addr::Dynamic { base: base_off, idx_reg, stride, limit },
                    Addr::ConstPool(base_off) => Addr::ConstDynamic { base: base_off, idx_reg, stride, limit },
                    Addr::Dynamic { base: b0, idx_reg: idx0, stride: s0, limit: l0 } => {
                        // Flatten nested dynamic indexing: combined_offset = clamp(idx0, l0-1)*s0 + clamp(idx1, limit-1)*stride
                        let c0 = self.emit_clamped_scaled(idx0, s0, l0)?;
                        let c1 = self.emit_clamped_scaled(idx_reg, stride, limit)?;
                        let sum = self.alloc(1)?;
                        self.emit2(OP_ADD_I, 1, sum, c0, c1);
                        Addr::Dynamic { base: b0, idx_reg: sum, stride: 1, limit: l0 * s0 }
                    }
                    Addr::ConstDynamic { base: b0, idx_reg: idx0, stride: s0, limit: l0 } => {
                        let c0 = self.emit_clamped_scaled(idx0, s0, l0)?;
                        let c1 = self.emit_clamped_scaled(idx_reg, stride, limit)?;
                        let sum = self.alloc(1)?;
                        self.emit2(OP_ADD_I, 1, sum, c0, c1);
                        Addr::ConstDynamic { base: b0, idx_reg: sum, stride: 1, limit: l0 * s0 }
                    }
                };
                Ok(ValueLoc { addr, ty: elem_ty, is_ptr: b.is_ptr })
            }
            E::Compose { ty, components } => {
                let total = self.type_words(*ty)?;
                let dst = self.alloc(total)?;
                let mut cur = dst;
                for &comp in components {
                    let loc = self.eval_expr(func, frame, comp)?;
                    let w = self.type_words(loc.ty)?;
                    let src = self.materialize(&loc)?;
                    self.emit_mov_words(cur, src, w);
                    cur += w;
                }
                Ok(ValueLoc { addr: Addr::Static(dst), ty: *ty, is_ptr: false })
            }
            E::Splat { size, value } => {
                let loc = self.eval_expr(func, frame, *value)?;
                let src = self.materialize(&loc)?;
                let ty = self.expr_type(func, frame, h)?;
                let n = *size as u32;
                let dst = self.alloc(n)?;
                for k in 0..n {
                    self.emit2(OP_MOV, 1, dst + k, src, 0);
                }
                Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false })
            }
            E::Swizzle { size, vector, pattern } => {
                let loc = self.eval_expr(func, frame, *vector)?;
                let src = self.materialize(&loc)?;
                let ty = self.expr_type(func, frame, h)?;
                let n = *size as usize;
                let dst = self.alloc(n as u32)?;
                for (k, comp) in pattern[..n].iter().enumerate() {
                    self.emit2(OP_MOV, 1, dst + k as u32, src + (*comp as u32), 0);
                }
                Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false })
            }
            E::Unary { op, expr } => {
                let loc = self.eval_expr(func, frame, *expr)?;
                let src = self.materialize(&loc)?;
                let (kind, lanes) = self.scalar_kind(loc.ty).context("unary on non-scalar/vec")?;
                let dst = self.alloc(lanes as u32)?;
                let vm_op = match (op, kind) {
                    (UnOp::Negate, ScalarKind::Float) => OP_NEG_F,
                    (UnOp::Negate, ScalarKind::Sint | ScalarKind::Uint) => OP_NEG_I,
                    (UnOp::LogicalNot, _) => OP_LOG_NOT,
                    (UnOp::BitwiseNot, _) => OP_BIT_NOT,
                    _ => bail!("unsupported unary {op:?} on {kind:?}"),
                };
                self.emit2(vm_op, lanes, dst, src, 0);
                Ok(ValueLoc { addr: Addr::Static(dst), ty: loc.ty, is_ptr: false })
            }
            E::Binary { op, left, right } => self.eval_binary(func, frame, h, *op, *left, *right),
            E::Select { condition, accept, reject } => {
                let cloc = self.eval_expr(func, frame, *condition)?;
                let aloc = self.eval_expr(func, frame, *accept)?;
                let rloc = self.eval_expr(func, frame, *reject)?;
                let c = self.materialize(&cloc)?;
                let a = self.materialize(&aloc)?;
                let b = self.materialize(&rloc)?;
                let (_, c_lanes) = self.scalar_kind(cloc.ty).context("select cond")?;
                let words = self.type_words(aloc.ty)?;
                let dst = self.alloc(words)?;
                let vec_cond = c_lanes > 1;
                ensure!(!vec_cond || c_lanes as u32 == words, "vector select width mismatch");
                let mut rem = words;
                let mut off = 0u32;
                while rem > 0 {
                    let chunk = rem.min(127);
                    let aux = (chunk as u8) | if vec_cond { 0x80 } else { 0 };
                    let c_at = if vec_cond { c + off } else { c };
                    self.emit3(OP_SELECT, aux, dst + off, a + off, b + off, c_at, 0);
                    off += chunk;
                    rem -= chunk;
                }
                Ok(ValueLoc { addr: Addr::Static(dst), ty: aloc.ty, is_ptr: false })
            }
            E::As { expr, kind, convert } => {
                let loc = self.eval_expr(func, frame, *expr)?;
                let src = self.materialize(&loc)?;
                let (src_kind, lanes) = self.scalar_kind(loc.ty).context("As on non-scalar/vec")?;
                let ty = self.expr_type(func, frame, h)?;
                let dst = self.alloc(lanes as u32)?;
                if convert.is_none() || src_kind == *kind {
                    // Pure bitcast or identity conversion
                    self.emit_mov_words(dst, src, lanes as u32);
                } else {
                    match (src_kind, kind) {
                        (ScalarKind::Float, ScalarKind::Sint) => self.emit2(OP_F2I, lanes, dst, src, 0),
                        (ScalarKind::Float, ScalarKind::Uint) => self.emit2(OP_F2U, lanes, dst, src, 0),
                        (ScalarKind::Sint, ScalarKind::Float) => self.emit2(OP_I2F, lanes, dst, src, 0),
                        (ScalarKind::Uint, ScalarKind::Float) => self.emit2(OP_U2F, lanes, dst, src, 0),
                        (ScalarKind::Bool, ScalarKind::Float) => self.emit2(OP_U2F, lanes, dst, src, 0),
                        (ScalarKind::Sint, ScalarKind::Uint) | (ScalarKind::Uint, ScalarKind::Sint)
                        | (ScalarKind::Bool, ScalarKind::Uint | ScalarKind::Sint) => {
                            self.emit_mov_words(dst, src, lanes as u32);
                        }
                        (ScalarKind::Uint | ScalarKind::Sint, ScalarKind::Bool) => {
                            let z = self.alloc(lanes as u32)?;
                            self.emit_zero_words(z, lanes as u32);
                            self.emit2(OP_NE_U, lanes, dst, src, z);
                        }
                        (ScalarKind::Float, ScalarKind::Bool) => {
                            let z = self.alloc(lanes as u32)?;
                            self.emit_zero_words(z, lanes as u32);
                            self.emit2(OP_NE_F, lanes, dst, src, z);
                        }
                        _ => bail!("unsupported cast {src_kind:?} -> {kind:?}"),
                    }
                }
                Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false })
            }
            E::Math { fun, arg, arg1, arg2, arg3 } => {
                self.eval_math(func, frame, h, *fun, *arg, *arg1, *arg2, *arg3)
            }
            E::Relational { fun, argument } => {
                let loc = self.eval_expr(func, frame, *argument)?;
                let src = self.materialize(&loc)?;
                let (_, lanes) = self.scalar_kind(loc.ty).context("relational arg")?;
                let ty = self.expr_type(func, frame, h)?;
                let out_words = self.type_words(ty)?;
                let dst = self.alloc(out_words)?;
                let op = match fun {
                    RelationalFunction::All => OP_ALL_B,
                    RelationalFunction::Any => OP_ANY_B,
                    RelationalFunction::IsNan => OP_ISNAN_F,
                    RelationalFunction::IsInf => OP_ISINF_F,
                };
                self.emit2(op, lanes, dst, src, 0);
                Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false })
            }
            E::CallResult(_) => bail!("CallResult evaluated before its Statement::Call"),
            other => bail!("unsupported naga expression in VM: {other:?}"),
        }
    }

    fn emit_clamped_scaled(&mut self, idx_reg: u32, stride: u32, limit: u32) -> Result<u32> {
        let max_i = self.alloc(1)?;
        self.emit_imm(OP_LOAD_IMM, 0, max_i, limit.saturating_sub(1));
        let clamped = self.alloc(1)?;
        self.emit2(OP_MIN_U, 1, clamped, idx_reg, max_i);
        if stride == 1 {
            return Ok(clamped);
        }
        let s_reg = self.alloc(1)?;
        self.emit_imm(OP_LOAD_IMM, 0, s_reg, stride);
        let scaled = self.alloc(1)?;
        self.emit2(OP_MUL_I, 1, scaled, clamped, s_reg);
        Ok(scaled)
    }

    fn splat_if_scalar(&mut self, reg: u32, ty: Handle<naga::Type>, target_lanes: u8) -> Result<u32> {
        let (_, lanes) = self.scalar_kind(ty).context("expected scalar or vector")?;
        if lanes == target_lanes {
            return Ok(reg);
        }
        ensure!(lanes == 1, "mismatched vector lanes {lanes} vs {target_lanes}");
        let dst = self.alloc(target_lanes as u32)?;
        for k in 0..target_lanes as u32 {
            self.emit2(OP_MOV, 1, dst + k, reg, 0);
        }
        Ok(dst)
    }

    fn eval_binary(
        &mut self,
        func: &naga::Function,
        frame: &mut Frame,
        h: Handle<naga::Expression>,
        op: BinOp,
        left: Handle<naga::Expression>,
        right: Handle<naga::Expression>,
    ) -> Result<ValueLoc> {
        let lloc = self.eval_expr(func, frame, left)?;
        let rloc = self.eval_expr(func, frame, right)?;
        let lreg = self.materialize(&lloc)?;
        let rreg = self.materialize(&rloc)?;
        let ty = self.expr_type(func, frame, h)?;

        // Handle matrix * vector, vector * matrix, matrix * matrix, scalar * matrix
        if op == BinOp::Multiply {
            match (&self.types[lloc.ty].inner, &self.types[rloc.ty].inner) {
                (TI::Matrix { columns, rows, .. }, TI::Vector { .. }) => {
                    let cols = *columns as u32;
                    let r = *rows as u32;
                    let dst = self.alloc(r)?;
                    // dst = col[0]*v.x + col[1]*v.y + ...
                    let tmp = self.alloc(r)?;
                    for c in 0..cols {
                        let s = self.alloc(r)?;
                        for k in 0..r {
                            self.emit2(OP_MOV, 1, s + k, rreg + c, 0);
                        }
                        if c == 0 {
                            self.emit2(OP_MUL_F, r as u8, dst, lreg + c * r, s);
                        } else {
                            self.emit2(OP_MUL_F, r as u8, tmp, lreg + c * r, s);
                            self.emit2(OP_ADD_F, r as u8, dst, dst, tmp);
                        }
                    }
                    return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                (TI::Vector { .. }, TI::Matrix { columns, rows, .. }) => {
                    let cols = *columns as u32;
                    let r = *rows as u32;
                    let dst = self.alloc(cols)?;
                    for c in 0..cols {
                        self.emit2(OP_DOT_F, r as u8, dst + c, rreg, lreg + c * r);
                    }
                    // Wait: row_vec * mat: component c is dot(v, mat_col_c)!
                    // Fix argument order: dot(lreg, rreg + c * r)
                    self.code.truncate(self.code.len() - (cols as usize) * 2);
                    for c in 0..cols {
                        self.emit2(OP_DOT_F, r as u8, dst + c, lreg, rreg + c * r);
                    }
                    return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                (TI::Matrix { columns: lc, rows: lr, .. }, TI::Matrix { columns: rc, rows: rr, .. }) => {
                    let lc = *lc as u32;
                    let lr = *lr as u32;
                    let rc = *rc as u32;
                    let rr = *rr as u32;
                    ensure!(lc == rr, "matrix multiply dimension mismatch");
                    let dst = self.alloc(rc * lr)?;
                    let tmp = self.alloc(lr)?;
                    for j in 0..rc {
                        let out_col = dst + j * lr;
                        for k in 0..lc {
                            let s = self.alloc(lr)?;
                            for i in 0..lr {
                                self.emit2(OP_MOV, 1, s + i, rreg + j * rr + k, 0);
                            }
                            if k == 0 {
                                self.emit2(OP_MUL_F, lr as u8, out_col, lreg + k * lr, s);
                            } else {
                                self.emit2(OP_MUL_F, lr as u8, tmp, lreg + k * lr, s);
                                self.emit2(OP_ADD_F, lr as u8, out_col, out_col, tmp);
                            }
                        }
                    }
                    return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                (TI::Matrix { columns, rows, .. }, TI::Scalar(_)) => {
                    let n = (*columns as u32) * (*rows as u32);
                    let dst = self.alloc(n)?;
                    let s = self.alloc(1)?;
                    self.emit2(OP_MOV, 1, s, rreg, 0);
                    for k in 0..n {
                        self.emit2(OP_MUL_F, 1, dst + k, lreg + k, s);
                    }
                    return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                (TI::Scalar(_), TI::Matrix { columns, rows, .. }) => {
                    let n = (*columns as u32) * (*rows as u32);
                    let dst = self.alloc(n)?;
                    for k in 0..n {
                        self.emit2(OP_MUL_F, 1, dst + k, lreg, rreg + k);
                    }
                    return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                _ => {}
            }
        }

        let (lkind, llanes) = self.scalar_kind(lloc.ty).context("binary left")?;
        let (_, rlanes) = self.scalar_kind(rloc.ty).context("binary right")?;
        let lanes = llanes.max(rlanes);
        let a = self.splat_if_scalar(lreg, lloc.ty, lanes)?;
        let b = self.splat_if_scalar(rreg, rloc.ty, lanes)?;
        let dst = self.alloc(lanes as u32)?;

        let (vm_op, swap) = match (op, lkind) {
            (BinOp::Add, ScalarKind::Float) => (OP_ADD_F, false),
            (BinOp::Subtract, ScalarKind::Float) => (OP_SUB_F, false),
            (BinOp::Multiply, ScalarKind::Float) => (OP_MUL_F, false),
            (BinOp::Divide, ScalarKind::Float) => (OP_DIV_F, false),
            (BinOp::Modulo, ScalarKind::Float) => (OP_MOD_F, false),

            (BinOp::Add, ScalarKind::Sint | ScalarKind::Uint) => (OP_ADD_I, false),
            (BinOp::Subtract, ScalarKind::Sint | ScalarKind::Uint) => (OP_SUB_I, false),
            (BinOp::Multiply, ScalarKind::Sint | ScalarKind::Uint) => (OP_MUL_I, false),
            (BinOp::Divide, ScalarKind::Sint) => (OP_DIV_I, false),
            (BinOp::Divide, ScalarKind::Uint) => (OP_DIV_U, false),
            (BinOp::Modulo, ScalarKind::Sint) => (OP_MOD_I, false),
            (BinOp::Modulo, ScalarKind::Uint) => (OP_MOD_U, false),

            (BinOp::And | BinOp::LogicalAnd, _) => (OP_BIT_AND, false),
            (BinOp::InclusiveOr | BinOp::LogicalOr, _) => (OP_BIT_OR, false),
            (BinOp::ExclusiveOr, _) => (OP_BIT_XOR, false),
            (BinOp::ShiftLeft, _) => (OP_SHL, false),
            (BinOp::ShiftRight, ScalarKind::Sint) => (OP_SHR_I, false),
            (BinOp::ShiftRight, _) => (OP_SHR_U, false),

            (BinOp::Equal, ScalarKind::Float) => (OP_EQ_F, false),
            (BinOp::NotEqual, ScalarKind::Float) => (OP_NE_F, false),
            (BinOp::Equal, _) => (OP_EQ_U, false),
            (BinOp::NotEqual, _) => (OP_NE_U, false),

            (BinOp::Less, ScalarKind::Float) => (OP_LT_F, false),
            (BinOp::LessEqual, ScalarKind::Float) => (OP_LE_F, false),
            (BinOp::Greater, ScalarKind::Float) => (OP_LT_F, true),
            (BinOp::GreaterEqual, ScalarKind::Float) => (OP_LE_F, true),

            (BinOp::Less, ScalarKind::Sint) => (OP_LT_I, false),
            (BinOp::LessEqual, ScalarKind::Sint) => (OP_LE_I, false),
            (BinOp::Greater, ScalarKind::Sint) => (OP_LT_I, true),
            (BinOp::GreaterEqual, ScalarKind::Sint) => (OP_LE_I, true),

            (BinOp::Less, ScalarKind::Uint) => (OP_LT_U, false),
            (BinOp::LessEqual, ScalarKind::Uint) => (OP_LE_U, false),
            (BinOp::Greater, ScalarKind::Uint) => (OP_LT_U, true),
            (BinOp::GreaterEqual, ScalarKind::Uint) => (OP_LE_U, true),

            other => bail!("unsupported binary op {other:?}"),
        };
        let (x, y) = if swap { (b, a) } else { (a, b) };
        self.emit2(vm_op, lanes, dst, x, y);
        Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_math(
        &mut self,
        func: &naga::Function,
        frame: &mut Frame,
        h: Handle<naga::Expression>,
        fun: MathFn,
        arg: Handle<naga::Expression>,
        arg1: Option<Handle<naga::Expression>>,
        arg2: Option<Handle<naga::Expression>>,
        _arg3: Option<Handle<naga::Expression>>,
    ) -> Result<ValueLoc> {
        let a0 = self.eval_expr(func, frame, arg)?;
        let r0 = self.materialize(&a0)?;
        let ty = self.expr_type(func, frame, h)?;

        if fun == MathFn::Transpose {
            let TI::Matrix { columns, rows, .. } = self.types[a0.ty].inner else {
                bail!("transpose on non-matrix");
            };
            let cols = columns as u32;
            let r = rows as u32;
            let dst = self.alloc(cols * r)?;
            for c in 0..cols {
                for row in 0..r {
                    self.emit2(OP_MOV, 1, dst + row * cols + c, r0 + c * r + row, 0);
                }
            }
            return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
        }

        let (kind, lanes) = self.scalar_kind(a0.ty).context("math arg0")?;

        // Special vector-to-scalar or vector ops
        match fun {
            MathFn::Dot => {
                let a1 = self.eval_expr(func, frame, arg1.context("dot arg1")?)?;
                let r1 = self.materialize(&a1)?;
                let dst = self.alloc(1)?;
                self.emit2(OP_DOT_F, lanes, dst, r0, r1);
                return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
            }
            MathFn::Length => {
                let dst = self.alloc(1)?;
                if lanes == 1 {
                    self.emit2(OP_ABS_F, 1, dst, r0, 0);
                } else {
                    self.emit2(OP_LENGTH_F, lanes, dst, r0, 0);
                }
                return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
            }
            MathFn::Distance => {
                let a1 = self.eval_expr(func, frame, arg1.context("distance arg1")?)?;
                let r1 = self.materialize(&a1)?;
                let diff = self.alloc(lanes as u32)?;
                self.emit2(OP_SUB_F, lanes, diff, r0, r1);
                let dst = self.alloc(1)?;
                if lanes == 1 {
                    self.emit2(OP_ABS_F, 1, dst, diff, 0);
                } else {
                    self.emit2(OP_LENGTH_F, lanes, dst, diff, 0);
                }
                return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
            }
            MathFn::Normalize => {
                let dst = self.alloc(lanes as u32)?;
                self.emit2(OP_NORM_F, lanes, dst, r0, 0);
                return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
            }
            MathFn::Cross => {
                let a1 = self.eval_expr(func, frame, arg1.context("cross arg1")?)?;
                let r1 = self.materialize(&a1)?;
                let dst = self.alloc(3)?;
                self.emit2(OP_CROSS_F, 3, dst, r0, r1);
                return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
            }
            MathFn::Reflect => {
                // I - 2 * dot(N, I) * N
                let a1 = self.eval_expr(func, frame, arg1.context("reflect arg1")?)?;
                let r1 = self.materialize(&a1)?;
                let d = self.alloc(1)?;
                self.emit2(OP_DOT_F, lanes, d, r1, r0);
                let two = self.alloc(1)?;
                self.emit_imm(OP_LOAD_IMM, 0, two, 2.0f32.to_bits());
                let two_d = self.alloc(1)?;
                self.emit2(OP_MUL_F, 1, two_d, d, two);
                let splat = self.alloc(lanes as u32)?;
                for k in 0..lanes as u32 {
                    self.emit2(OP_MOV, 1, splat + k, two_d, 0);
                }
                let prod = self.alloc(lanes as u32)?;
                self.emit2(OP_MUL_F, lanes, prod, splat, r1);
                let dst = self.alloc(lanes as u32)?;
                self.emit2(OP_SUB_F, lanes, dst, r0, prod);
                return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
            }
            MathFn::Degrees => {
                let dst = self.alloc(lanes as u32)?;
                let k_reg = self.alloc(lanes as u32)?;
                let bits = (180.0f32 / std::f32::consts::PI).to_bits();
                for k in 0..lanes as u32 {
                    self.emit_imm(OP_LOAD_IMM, 0, k_reg + k, bits);
                }
                self.emit2(OP_MUL_F, lanes, dst, r0, k_reg);
                return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
            }
            MathFn::Radians => {
                let dst = self.alloc(lanes as u32)?;
                let k_reg = self.alloc(lanes as u32)?;
                let bits = (std::f32::consts::PI / 180.0f32).to_bits();
                for k in 0..lanes as u32 {
                    self.emit_imm(OP_LOAD_IMM, 0, k_reg + k, bits);
                }
                self.emit2(OP_MUL_F, lanes, dst, r0, k_reg);
                return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
            }
            _ => {}
        }

        // Unary math ops
        let unary_op = match (fun, kind) {
            (MathFn::Abs, ScalarKind::Float) => Some(OP_ABS_F),
            (MathFn::Abs, ScalarKind::Sint) => Some(OP_ABS_I),
            (MathFn::Sqrt, _) => Some(OP_SQRT_F),
            (MathFn::InverseSqrt, _) => Some(OP_RSQRT_F),
            (MathFn::Floor, _) => Some(OP_FLOOR_F),
            (MathFn::Ceil, _) => Some(OP_CEIL_F),
            (MathFn::Round, _) => Some(OP_ROUND_F),
            (MathFn::Trunc, _) => Some(OP_TRUNC_F),
            (MathFn::Fract, _) => Some(OP_FRACT_F),
            (MathFn::Sin, _) => Some(OP_SIN_F),
            (MathFn::Cos, _) => Some(OP_COS_F),
            (MathFn::Tan, _) => Some(OP_TAN_F),
            (MathFn::Asin, _) => Some(OP_ASIN_F),
            (MathFn::Acos, _) => Some(OP_ACOS_F),
            (MathFn::Atan, _) => Some(OP_ATAN_F),
            (MathFn::Sinh, _) => Some(OP_SINH_F),
            (MathFn::Cosh, _) => Some(OP_COSH_F),
            (MathFn::Tanh, _) => Some(OP_TANH_F),
            (MathFn::Exp, _) => Some(OP_EXP_F),
            (MathFn::Exp2, _) => Some(OP_EXP2_F),
            (MathFn::Log, _) => Some(OP_LOG_F),
            (MathFn::Log2, _) => Some(OP_LOG2_F),
            (MathFn::Sign, ScalarKind::Float) => Some(OP_SIGN_F),
            (MathFn::Sign, ScalarKind::Sint) => Some(OP_SIGN_I),
            (MathFn::Saturate, _) => Some(OP_SATURATE_F),
            (MathFn::CountOneBits, _) => Some(OP_COUNTBITS),
            (MathFn::ReverseBits, _) => Some(OP_REVERSEBITS),
            (MathFn::FirstTrailingBit, _) => Some(OP_FIRSTBITLOW),
            (MathFn::FirstLeadingBit, _) => Some(OP_FIRSTBITHIGH),
            _ => None,
        };
        if let Some(op) = unary_op {
            let dst = self.alloc(lanes as u32)?;
            self.emit2(op, lanes, dst, r0, 0);
            return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
        }

        // Binary math ops
        let bin_op = match (fun, kind) {
            (MathFn::Min, ScalarKind::Float) => Some(OP_MIN_F),
            (MathFn::Max, ScalarKind::Float) => Some(OP_MAX_F),
            (MathFn::Min, ScalarKind::Sint) => Some(OP_MIN_I),
            (MathFn::Max, ScalarKind::Sint) => Some(OP_MAX_I),
            (MathFn::Min, ScalarKind::Uint) => Some(OP_MIN_U),
            (MathFn::Max, ScalarKind::Uint) => Some(OP_MAX_U),
            (MathFn::Pow, _) => Some(OP_POW_F),
            (MathFn::Atan2, _) => Some(OP_ATAN2_F),
            (MathFn::Step, _) => Some(OP_STEP_F),
            (MathFn::Ldexp, _) => Some(OP_LDEXP_F),
            _ => None,
        };
        if let Some(op) = bin_op {
            let a1 = self.eval_expr(func, frame, arg1.context("binary math arg1")?)?;
            let r1 = self.materialize(&a1)?;
            let r1 = self.splat_if_scalar(r1, a1.ty, lanes)?;
            let dst = self.alloc(lanes as u32)?;
            self.emit2(op, lanes, dst, r0, r1);
            return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
        }

        // Ternary math ops
        let tern_op = match (fun, kind) {
            (MathFn::Fma, _) => Some(OP_FMA_F),
            (MathFn::Mix, _) => Some(OP_MIX_F),
            (MathFn::Clamp, ScalarKind::Float) => Some(OP_CLAMP_F),
            (MathFn::Clamp, ScalarKind::Sint) => Some(OP_CLAMP_I),
            (MathFn::Clamp, ScalarKind::Uint) => Some(OP_CLAMP_U),
            (MathFn::SmoothStep, _) => Some(OP_SMOOTHSTEP_F),
            _ => None,
        };
        if let Some(op) = tern_op {
            let a1 = self.eval_expr(func, frame, arg1.context("ternary math arg1")?)?;
            let a2 = self.eval_expr(func, frame, arg2.context("ternary math arg2")?)?;
            let r1 = self.materialize(&a1)?;
            let r2 = self.materialize(&a2)?;
            let (_, l1) = self.scalar_kind(a1.ty).context("ternary arg1")?;
            let (_, l2) = self.scalar_kind(a2.ty).context("ternary arg2")?;
            let out_lanes = lanes.max(l1).max(l2);
            let s0 = self.splat_if_scalar(r0, a0.ty, out_lanes)?;
            let s1 = self.splat_if_scalar(r1, a1.ty, out_lanes)?;
            let s2 = self.splat_if_scalar(r2, a2.ty, out_lanes)?;
            let dst = self.alloc(out_lanes as u32)?;
            self.emit3(op, out_lanes, dst, s0, s1, s2, 0);
            return Ok(ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
        }

        bail!("unsupported naga MathFunction::{fun:?} on {kind:?}")
    }

    fn collect_local_expr_refs(func: &naga::Function, h: Handle<naga::Expression>, out: &mut std::collections::HashSet<Handle<naga::LocalVariable>>) {
        match &func.expressions[h] {
            E::LocalVariable(lv) => { out.insert(*lv); }
            E::Load { pointer } => Self::collect_local_expr_refs(func, *pointer, out),
            E::AccessIndex { base, .. } => Self::collect_local_expr_refs(func, *base, out),
            E::Access { base, index } => {
                Self::collect_local_expr_refs(func, *base, out);
                Self::collect_local_expr_refs(func, *index, out);
            }
            E::Compose { components, .. } => for &c in components { Self::collect_local_expr_refs(func, c, out); },
            E::Splat { value, .. } => Self::collect_local_expr_refs(func, *value, out),
            E::Swizzle { vector, .. } => Self::collect_local_expr_refs(func, *vector, out),
            E::Unary { expr, .. } | E::As { expr, .. } | E::Relational { argument: expr, .. } => {
                Self::collect_local_expr_refs(func, *expr, out);
            }
            E::Binary { left, right, .. } => {
                Self::collect_local_expr_refs(func, *left, out);
                Self::collect_local_expr_refs(func, *right, out);
            }
            E::Select { condition, accept, reject } => {
                Self::collect_local_expr_refs(func, *condition, out);
                Self::collect_local_expr_refs(func, *accept, out);
                Self::collect_local_expr_refs(func, *reject, out);
            }
            E::Math { arg, arg1, arg2, arg3, .. } => {
                Self::collect_local_expr_refs(func, *arg, out);
                if let Some(a) = arg1 { Self::collect_local_expr_refs(func, *a, out); }
                if let Some(a) = arg2 { Self::collect_local_expr_refs(func, *a, out); }
                if let Some(a) = arg3 { Self::collect_local_expr_refs(func, *a, out); }
            }
            _ => {}
        }
    }

    fn collect_local_stmt_refs(func: &naga::Function, stmt: &S, out: &mut std::collections::HashSet<Handle<naga::LocalVariable>>) {
        match stmt {
            S::Emit(range) => for h in range.clone() { Self::collect_local_expr_refs(func, h, out); },
            S::Block(b) => for s in b.iter() { Self::collect_local_stmt_refs(func, s, out); },
            S::Store { pointer, value } => {
                Self::collect_local_expr_refs(func, *pointer, out);
                Self::collect_local_expr_refs(func, *value, out);
            }
            S::If { condition, accept, reject } => {
                Self::collect_local_expr_refs(func, *condition, out);
                for s in accept.iter() { Self::collect_local_stmt_refs(func, s, out); }
                for s in reject.iter() { Self::collect_local_stmt_refs(func, s, out); }
            }
            S::Switch { selector, cases } => {
                Self::collect_local_expr_refs(func, *selector, out);
                for c in cases {
                    for s in c.body.iter() { Self::collect_local_stmt_refs(func, s, out); }
                }
            }
            S::Loop { body, continuing, break_if } => {
                for s in body.iter() { Self::collect_local_stmt_refs(func, s, out); }
                for s in continuing.iter() { Self::collect_local_stmt_refs(func, s, out); }
                if let Some(bi) = break_if { Self::collect_local_expr_refs(func, *bi, out); }
            }
            S::Return { value: Some(v) } => Self::collect_local_expr_refs(func, *v, out),
            S::Call { arguments, .. } => for &a in arguments { Self::collect_local_expr_refs(func, a, out); },
            _ => {}
        }
    }

    fn root_local_var(func: &naga::Function, mut h: Handle<naga::Expression>) -> Option<Handle<naga::LocalVariable>> {
        loop {
            match func.expressions[h] {
                E::LocalVariable(lv) => return Some(lv),
                E::AccessIndex { base, .. } | E::Access { base, .. } => h = base,
                _ => return None,
            }
        }
    }

    /// Returns true if parameter `param_idx` of `callee_h` is a read-only `__constref` pointer
    /// parameter on a recognized Blend intrinsic (so passing `&lv` does not mutate `lv`).
    fn is_readonly_blend_ptr_param(&self, callee_h: Handle<naga::Function>, param_idx: usize) -> bool {
        match self.blend_intrinsics.get(&callee_h) {
            Some(BlendIntrinsic::Leaf | BlendIntrinsic::Count) => param_idx == 0,
            Some(BlendIntrinsic::Add { .. } | BlendIntrinsic::Blend3 { .. } | BlendIntrinsic::Sum) => {
                param_idx == 0 || param_idx == 1
            }
            Some(BlendIntrinsic::Lobe { .. }) => param_idx == 0,
            None => false,
        }
    }

    /// Find a single local variable eligible for Named Return Value Optimization (NRVO):
    /// every `Return` in `func` returns `Load(LocalVariable(lv))` of the exact same `lv`,
    /// `ret_dst` does not overlap any argument, and `lv` has type matching the return type.
    fn find_nrvo_local(
        &self,
        func: &naga::Function,
        args: &[ValueLoc],
        ret_dst: Option<u32>,
    ) -> Option<Handle<naga::LocalVariable>> {
        let ret_off = ret_dst?;
        let ret_ty = func.result.as_ref()?.ty;
        let ret_w = self.type_words_const(ret_ty).ok()?;
        // Verify ret_dst does not overlap any incoming argument's storage.
        for a in args {
            match a.addr {
                Addr::Static(off) => {
                    let aw = self.type_words_const(a.ty).ok()?;
                    if ret_off < off + aw && off < ret_off + ret_w {
                        return None;
                    }
                }
                Addr::ConstPool(_) => {}
                _ => return None,
            }
        }
        let mut candidate: Option<Handle<naga::LocalVariable>> = None;
        let mut ok = true;
        fn scan_returns(
            func: &naga::Function,
            block: &naga::Block,
            candidate: &mut Option<Handle<naga::LocalVariable>>,
            ok: &mut bool,
        ) {
            for stmt in block.iter() {
                if !*ok {
                    return;
                }
                match stmt {
                    S::Return { value: Some(v) } => {
                        let lv = match func.expressions[*v] {
                            E::Load { pointer } => match func.expressions[pointer] {
                                E::LocalVariable(lv) => Some(lv),
                                _ => None,
                            },
                            _ => None,
                        };
                        match (lv, *candidate) {
                            (Some(lv), None) => *candidate = Some(lv),
                            (Some(lv), Some(prev)) if lv == prev => {}
                            _ => *ok = false,
                        }
                    }
                    S::Return { value: None } => *ok = false,
                    S::Block(b) => scan_returns(func, b, candidate, ok),
                    S::If { accept, reject, .. } => {
                        scan_returns(func, accept, candidate, ok);
                        scan_returns(func, reject, candidate, ok);
                    }
                    S::Switch { cases, .. } => {
                        for c in cases {
                            scan_returns(func, &c.body, candidate, ok);
                        }
                    }
                    S::Loop { body, continuing, .. } => {
                        scan_returns(func, body, candidate, ok);
                        scan_returns(func, continuing, candidate, ok);
                    }
                    _ => {}
                }
            }
        }
        scan_returns(func, &func.body, &mut candidate, &mut ok);
        let lv = candidate.filter(|_| ok)?;
        if func.local_variables[lv].ty != ret_ty {
            return None;
        }
        Some(lv)
    }

    /// Find local variables that Slang's WGSL backend creates purely as read-only copies of
    /// by-value function arguments (e.g. `var ctx_1 = ctx_0;`) or other read-only locals
    /// (e.g. `_S101 = _S100;` before `__constref` calls).
    #[allow(clippy::type_complexity)]
    fn collect_readonly_aliases(
        &self,
        func: &naga::Function,
        args: &[ValueLoc],
    ) -> (
        HashMap<Handle<naga::LocalVariable>, u32>,
        HashMap<Handle<naga::LocalVariable>, Handle<naga::LocalVariable>>,
        std::collections::HashSet<usize>,
    ) {
        // Compute ranges of any pointer arguments so we never alias an arg that could be mutated via a pointer param.
        let mut ptr_ranges: Vec<(u32, u32)> = Vec::new();
        for (i, a) in args.iter().enumerate() {
            if matches!(self.types[func.arguments[i].ty].inner, TI::Pointer { .. }) {
                match a.addr {
                    Addr::Static(off) => {
                        if let Ok(w) = self.type_words_const(a.ty) {
                            ptr_ranges.push((off, off + w));
                        } else {
                            return (HashMap::new(), HashMap::new(), std::collections::HashSet::new());
                        }
                    }
                    _ => return (HashMap::new(), HashMap::new(), std::collections::HashSet::new()),
                }
            }
        }

        // Count stores (distinguishing whole-var top-level stores from nested/partial stores) and pointer escapes.
        let mut store_count: HashMap<Handle<naga::LocalVariable>, usize> = HashMap::new();
        let mut last_write_stmt: HashMap<Handle<naga::LocalVariable>, usize> = HashMap::new();
        let mut top_init_arg: HashMap<Handle<naga::LocalVariable>, (usize, u32)> = HashMap::new();
        let mut top_init_local: HashMap<Handle<naga::LocalVariable>, (usize, Handle<naga::LocalVariable>)> = HashMap::new();
        let mut disqualified: std::collections::HashSet<Handle<naga::LocalVariable>> = std::collections::HashSet::new();

        fn scan_block(
            this: &Compiler<'_>,
            func: &naga::Function,
            block: &naga::Block,
            top_idx: Option<usize>,
            store_count: &mut HashMap<Handle<naga::LocalVariable>, usize>,
            last_write_stmt: &mut HashMap<Handle<naga::LocalVariable>, usize>,
            top_init_arg: &mut HashMap<Handle<naga::LocalVariable>, (usize, u32)>,
            top_init_local: &mut HashMap<Handle<naga::LocalVariable>, (usize, Handle<naga::LocalVariable>)>,
            disqualified: &mut std::collections::HashSet<Handle<naga::LocalVariable>>,
        ) {
            for (idx, stmt) in block.iter().enumerate() {
                let cur_top = top_idx.unwrap_or(idx);
                let is_top = top_idx.is_none();
                match stmt {
                    S::Store { pointer, value } => {
                        if let Some(lv) = Compiler::root_local_var(func, *pointer) {
                            *store_count.entry(lv).or_insert(0) += 1;
                            last_write_stmt
                                .entry(lv)
                                .and_modify(|e| *e = (*e).max(cur_top))
                                .or_insert(cur_top);
                            if is_top && matches!(func.expressions[*pointer], E::LocalVariable(p) if p == lv) {
                                match func.expressions[*value] {
                                    E::FunctionArgument(ai) => {
                                        top_init_arg.entry(lv).or_insert((idx, ai));
                                    }
                                    E::Load { pointer: src_p } => {
                                        if let E::LocalVariable(src_lv) = func.expressions[src_p]
                                            && src_lv != lv
                                        {
                                            top_init_local.entry(lv).or_insert((idx, src_lv));
                                        } else {
                                            disqualified.insert(lv);
                                        }
                                    }
                                    _ => {
                                        disqualified.insert(lv);
                                    }
                                }
                            } else {
                                disqualified.insert(lv);
                            }
                        }
                    }
                    S::Call { function, arguments, .. } => {
                        let callee = &this.module.functions[*function];
                        for (ci, &ah) in arguments.iter().enumerate() {
                            if matches!(this.module.types[callee.arguments[ci].ty].inner, TI::Pointer { .. })
                                && !this.is_readonly_blend_ptr_param(*function, ci)
                                && let Some(lv) = Compiler::root_local_var(func, ah)
                            {
                                disqualified.insert(lv);
                                last_write_stmt
                                    .entry(lv)
                                    .and_modify(|e| *e = (*e).max(cur_top))
                                    .or_insert(cur_top);
                            }
                        }
                    }
                    S::Block(b) => scan_block(this, func, b, Some(cur_top), store_count, last_write_stmt, top_init_arg, top_init_local, disqualified),
                    S::If { accept, reject, .. } => {
                        scan_block(this, func, accept, Some(cur_top), store_count, last_write_stmt, top_init_arg, top_init_local, disqualified);
                        scan_block(this, func, reject, Some(cur_top), store_count, last_write_stmt, top_init_arg, top_init_local, disqualified);
                    }
                    S::Switch { cases, .. } => {
                        for c in cases {
                            scan_block(this, func, &c.body, Some(cur_top), store_count, last_write_stmt, top_init_arg, top_init_local, disqualified);
                        }
                    }
                    S::Loop { body, continuing, .. } => {
                        scan_block(this, func, body, Some(cur_top), store_count, last_write_stmt, top_init_arg, top_init_local, disqualified);
                        scan_block(this, func, continuing, Some(cur_top), store_count, last_write_stmt, top_init_arg, top_init_local, disqualified);
                    }
                    _ => {}
                }
            }
        }
        scan_block(self, func, &func.body, None, &mut store_count, &mut last_write_stmt, &mut top_init_arg, &mut top_init_local, &mut disqualified);

        let stmts: Vec<&S> = func.body.iter().collect();
        let mut arg_aliases = HashMap::new();
        let mut local_aliases = HashMap::new();
        let mut skip_stmts = std::collections::HashSet::new();

        for (lv_h, lv) in func.local_variables.iter() {
            if disqualified.contains(&lv_h) {
                continue;
            }
            let stores = store_count.get(&lv_h).copied().unwrap_or(0);
            let arg_cand = if let Some(init_h) = lv.init {
                if stores == 0 && let E::FunctionArgument(ai) = func.expressions[init_h] {
                    Some((ai, None))
                } else {
                    None
                }
            } else if stores == 1 && let Some(&(store_idx, ai)) = top_init_arg.get(&lv_h) {
                let mut read_before = false;
                for &s in &stmts[..store_idx] {
                    let mut touched = std::collections::HashSet::new();
                    Self::collect_local_stmt_refs(func, s, &mut touched);
                    if touched.contains(&lv_h) {
                        read_before = true;
                        break;
                    }
                }
                if !read_before { Some((ai, Some(store_idx))) } else { None }
            } else {
                None
            };
            if let Some((ai, skip_idx)) = arg_cand {
                if let Some(aloc) = args.get(ai as usize)
                    && !aloc.is_ptr
                    && aloc.ty == lv.ty
                    && let Addr::Static(off) = aloc.addr
                    && let Ok(w) = self.type_words_const(aloc.ty)
                    && !ptr_ranges.iter().any(|&(a, b)| off < b && a < off + w)
                {
                    arg_aliases.insert(lv_h, off);
                    if let Some(si) = skip_idx {
                        skip_stmts.insert(si);
                    }
                    continue;
                }
            }

            // Local-to-local copy alias: `lv = src_lv;` where `lv` is never written again
            // and `src_lv` is never mutated after `store_idx`.
            if lv.init.is_none()
                && stores == 1
                && let Some(&(store_idx, src_lv)) = top_init_local.get(&lv_h)
                && func.local_variables[src_lv].ty == lv.ty
                && last_write_stmt.get(&src_lv).is_none_or(|&w| w < store_idx)
            {
                let mut read_before = false;
                for &s in &stmts[..store_idx] {
                    let mut touched = std::collections::HashSet::new();
                    Self::collect_local_stmt_refs(func, s, &mut touched);
                    if touched.contains(&lv_h) {
                        read_before = true;
                        break;
                    }
                }
                if !read_before {
                    local_aliases.insert(lv_h, src_lv);
                    skip_stmts.insert(store_idx);
                    // Also skip the preceding pure `Emit(Load(src_lv))` if it only fed this Store!
                    if store_idx > 0
                        && let S::Store { value, .. } = stmts[store_idx]
                        && let S::Emit(range) = stmts[store_idx - 1]
                        && let Some((first, last)) = range.first_and_last()
                        && first == last
                        && first == *value
                    {
                        let mut used_elsewhere = false;
                        for (si, &s) in stmts.iter().enumerate() {
                            if si == store_idx || si == store_idx - 1 {
                                continue;
                            }
                            let mut refs = std::collections::HashSet::new();
                            Self::collect_stmt_refs(func, s, &mut refs);
                            if refs.contains(&first) {
                                used_elsewhere = true;
                                break;
                            }
                        }
                        if !used_elsewhere {
                            skip_stmts.insert(store_idx - 1);
                        }
                    }
                }
            }
        }
        (arg_aliases, local_aliases, skip_stmts)
    }

    fn type_words_const(&self, ty: Handle<naga::Type>) -> Result<u32> {
        if let Some(&w) = self.type_sizes.get(&ty) {
            return Ok(w);
        }
        match &self.types[ty].inner {
            TI::Scalar(s) => {
                ensure!(s.width <= 4, "unsupported scalar width {}", s.width);
                Ok(1)
            }
            TI::Vector { size, scalar } => {
                ensure!(scalar.width <= 4, "unsupported vector scalar width {}", scalar.width);
                Ok(*size as u32)
            }
            TI::Matrix { columns, rows, .. } => Ok((*columns as u32) * (*rows as u32)),
            TI::Array { base, size: naga::ArraySize::Constant(n), .. } => Ok(self.type_words_const(*base)? * n.get()),
            TI::Struct { members, .. } => {
                let mut total = 0u32;
                for m in members {
                    total += self.type_words_const(m.ty)?;
                }
                Ok(total)
            }
            TI::Pointer { base, .. } => self.type_words_const(*base),
            other => bail!("unsupported naga type in VM: {other:?}"),
        }
    }

    fn collect_local_writes_in_stmt(
        module: &naga::Module,
        func: &naga::Function,
        stmt: &S,
        out: &mut std::collections::HashSet<Handle<naga::LocalVariable>>,
    ) {
        match stmt {
            S::Store { pointer, .. } => {
                if let Some(lv) = Self::root_local_var(func, *pointer) {
                    out.insert(lv);
                }
            }
            S::Call { function, arguments, .. } => {
                let callee = &module.functions[*function];
                for (ci, &ah) in arguments.iter().enumerate() {
                    if matches!(module.types[callee.arguments[ci].ty].inner, TI::Pointer { .. })
                        && let Some(lv) = Self::root_local_var(func, ah)
                    {
                        out.insert(lv);
                    }
                }
            }
            S::Block(b) => for s in b.iter() { Self::collect_local_writes_in_stmt(module, func, s, out); },
            S::If { accept, reject, .. } => {
                for s in accept.iter() { Self::collect_local_writes_in_stmt(module, func, s, out); }
                for s in reject.iter() { Self::collect_local_writes_in_stmt(module, func, s, out); }
            }
            S::Switch { cases, .. } => {
                for c in cases {
                    for s in c.body.iter() { Self::collect_local_writes_in_stmt(module, func, s, out); }
                }
            }
            S::Loop { body, continuing, .. } => {
                for s in body.iter() { Self::collect_local_writes_in_stmt(module, func, s, out); }
                for s in continuing.iter() { Self::collect_local_writes_in_stmt(module, func, s, out); }
            }
            _ => {}
        }
    }

    /// Assign local variables to overlapping-safe register slots using top-level statement liveness.
    /// Returns `(locals_map, local_last_stmt, local_last_write, init_at_stmt, skip_stmts)`.
    #[allow(clippy::type_complexity)]
    fn allocate_locals(
        &mut self,
        func: &naga::Function,
        args: &[ValueLoc],
        ret_dst: Option<u32>,
    ) -> Result<(
        HashMap<Handle<naga::LocalVariable>, u32>,
        HashMap<Handle<naga::LocalVariable>, usize>,
        Vec<(usize, usize, u32, u32)>,
        u32,
        HashMap<Handle<naga::LocalVariable>, Option<usize>>,
        HashMap<usize, Vec<(u32, u32, Option<Handle<naga::Expression>>)>>,
        std::collections::HashSet<usize>,
    )> {
        let nrvo_local = self.find_nrvo_local(func, args, ret_dst);
        let (arg_aliases, local_aliases, skip_stmts) = self.collect_readonly_aliases(func, args);
        // Resolve chains of local aliases to their root target (checking for cycles).
        let resolve_root = |mut lv: Handle<naga::LocalVariable>| -> Handle<naga::LocalVariable> {
            for _ in 0..16 {
                if let Some(&next) = local_aliases.get(&lv) {
                    lv = next;
                } else {
                    break;
                }
            }
            lv
        };
        let stmts: Vec<&S> = func.body.iter().collect();
        let mut ranges: HashMap<Handle<naga::LocalVariable>, (usize, usize)> = HashMap::new();
        let mut local_last_write: HashMap<Handle<naga::LocalVariable>, Option<usize>> = HashMap::new();
        for (lv_h, _) in func.local_variables.iter() {
            local_last_write.insert(lv_h, None);
        }
        for (i, stmt) in stmts.iter().enumerate() {
            if skip_stmts.contains(&i) {
                continue;
            }
            let mut touched = std::collections::HashSet::new();
            Self::collect_local_stmt_refs(func, stmt, &mut touched);
            for lv in touched {
                ranges
                    .entry(lv)
                    .and_modify(|r| {
                        r.0 = r.0.min(i);
                        r.1 = r.1.max(i);
                    })
                    .or_insert((i, i));
                // Keep the root local alive through any alias's last use.
                let root = resolve_root(lv);
                if root != lv {
                    ranges
                        .entry(root)
                        .and_modify(|r| {
                            r.0 = r.0.min(i);
                            r.1 = r.1.max(i);
                        })
                        .or_insert((i, i));
                }
            }
            let mut written = std::collections::HashSet::new();
            Self::collect_local_writes_in_stmt(self.module, func, stmt, &mut written);
            for lv in written {
                local_last_write.insert(lv, Some(i));
            }
        }
        // Any local with an explicit initializer starts live at stmt 0.
        let mut items: Vec<(Handle<naga::LocalVariable>, usize, usize, u32, Option<Handle<naga::Expression>>)> = Vec::new();
        let mut locals = arg_aliases;
        let mut init_at_stmt: HashMap<usize, Vec<(u32, u32, Option<Handle<naga::Expression>>)>> = HashMap::new();
        if let (Some(nrvo_lv), Some(ret_off)) = (nrvo_local, ret_dst)
            && !locals.contains_key(&nrvo_lv)
            && !local_aliases.contains_key(&nrvo_lv)
        {
            locals.insert(nrvo_lv, ret_off);
            let w = self.type_words(func.local_variables[nrvo_lv].ty)?;
            let start = if func.local_variables[nrvo_lv].init.is_some() {
                0
            } else {
                ranges.get(&nrvo_lv).map_or(0, |&(s, _)| s)
            };
            init_at_stmt.entry(start).or_default().push((ret_off, w, func.local_variables[nrvo_lv].init));
        }
        for (lv_h, lv) in func.local_variables.iter() {
            if locals.contains_key(&lv_h) || local_aliases.contains_key(&lv_h) {
                continue;
            }
            let Some(&(start, end)) = ranges.get(&lv_h) else {
                continue; // Dead unused local variable!
            };
            let start = if lv.init.is_some() { 0 } else { start };
            let w = self.type_words(lv.ty)?;
            items.push((lv_h, start, end, w, lv.init));
        }
        // Sort deterministically by start ascending, then larger blocks first for tight packing.
        items.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.3.cmp(&a.3)).then_with(|| a.0.index().cmp(&b.0.index())));

        let base_sp = self.sp;
        let mut placed: Vec<(usize, usize, u32, u32)> = Vec::new(); // (start, end, off, len)
        let mut max_end_sp = base_sp;

        for (lv_h, start, end, w, init) in items {
            // Find lowest offset >= base_sp not overlapping any placed local whose range intersects [start, end].
            let mut active: Vec<(u32, u32)> = placed
                .iter()
                .filter(|&&(s, e, _, _)| s <= end && e >= start)
                .map(|&(_, _, off, len)| (off, off + len))
                .collect();
            active.sort_by_key(|&(a, _)| a);
            let mut candidate = base_sp;
            for (a, b) in active {
                if candidate + w <= a {
                    break;
                }
                if candidate < b {
                    candidate = b;
                }
            }
            ensure!(
                candidate + w <= VM_MAX_MEM_WORDS,
                "VM program requires {} memory words (local coloring in {} base_sp={} local {:?} ty={:?} w={}), exceeding limit {VM_MAX_MEM_WORDS}",
                candidate + w,
                func.name.as_deref().unwrap_or("<anon>"),
                base_sp,
                func.local_variables[lv_h].name,
                self.types[func.local_variables[lv_h].ty].name,
                w,
            );
            placed.push((start, end, candidate, w));
            locals.insert(lv_h, candidate);
            init_at_stmt.entry(start).or_default().push((candidate, w, init));
            max_end_sp = max_end_sp.max(candidate + w);
        }
        // Bind every local-to-local alias to its root local's assigned slot.
        for (&lv_h, _) in &local_aliases {
            let root = resolve_root(lv_h);
            if let Some(&off) = locals.get(&root) {
                locals.insert(lv_h, off);
                if let Some(&w) = local_last_write.get(&root) {
                    local_last_write.insert(lv_h, w);
                }
            }
        }
        // Keep every alias's `local_last_stmt` synchronized with its root local's end statement
        // so `blend_arg_is_dead` never frees a Blend slot still referenced via another alias.
        let mut local_last_stmt: HashMap<Handle<naga::LocalVariable>, usize> =
            ranges.iter().map(|(&lv, &(_, end))| (lv, end)).collect();
        for (&lv_h, _) in &local_aliases {
            let root = resolve_root(lv_h);
            if let Some(&root_end) = local_last_stmt.get(&root) {
                local_last_stmt.insert(lv_h, root_end);
            }
        }
        self.sp = max_end_sp;
        if max_end_sp > self.peak_sp {
            self.peak_sp = max_end_sp;
        }
        Ok((locals, local_last_stmt, placed, base_sp, local_last_write, init_at_stmt, skip_stmts))
    }

    fn emit_top_block(
        &mut self,
        func: &naga::Function,
        frame: &mut Frame,
        init_at_stmt: &HashMap<usize, Vec<(u32, u32, Option<Handle<naga::Expression>>)>>,
        skip_stmts: &std::collections::HashSet<usize>,
    ) -> Result<()> {
        let empty = std::collections::HashSet::new();
        self.emit_block_inner(func, frame, &func.body, &empty, Some((init_at_stmt, skip_stmts)))
    }

    fn emit_block(
        &mut self,
        func: &naga::Function,
        frame: &mut Frame,
        block: &naga::Block,
        live_after_block: &std::collections::HashSet<Handle<naga::Expression>>,
    ) -> Result<()> {
        self.emit_block_inner(func, frame, block, live_after_block, None)
    }

    fn emit_block_inner(
        &mut self,
        func: &naga::Function,
        frame: &mut Frame,
        block: &naga::Block,
        live_after_block: &std::collections::HashSet<Handle<naga::Expression>>,
        top_info: Option<(
            &HashMap<usize, Vec<(u32, u32, Option<Handle<naga::Expression>>)>>,
            &std::collections::HashSet<usize>,
        )>,
    ) -> Result<()> {
        let init_at_stmt = top_info.map(|(m, _)| m);
        let skip_stmts = top_info.map(|(_, s)| s);
        let stmts: Vec<&S> = block.iter().collect();
        let mut live_after: Vec<std::collections::HashSet<Handle<naga::Expression>>> =
            vec![std::collections::HashSet::new(); stmts.len()];
        let mut acc = live_after_block.clone();
        for i in (0..stmts.len()).rev() {
            live_after[i] = acc.clone();
            if skip_stmts.is_none_or(|s| !s.contains(&i)) {
                Self::collect_stmt_refs(func, stmts[i], &mut acc);
            }
        }
        let has_init = |idx: usize| init_at_stmt.is_some_and(|m| m.contains_key(&idx));
        let is_skipped = |idx: usize| skip_stmts.is_some_and(|s| s.contains(&idx));
        let mut i = 0;
        while i < stmts.len() {
            if top_info.is_some() {
                frame.current_top_stmt = Some(i);
            }
            if let Some(inits) = init_at_stmt.and_then(|m| m.get(&i)) {
                for &(slot, w, init) in inits {
                    if let Some(init_h) = init {
                        let loc = self.eval_expr(func, frame, init_h)?;
                        let src = self.materialize(&loc)?;
                        self.emit_mov_words(slot, src, w);
                    } else {
                        self.emit_zero_words(slot, w);
                    }
                }
            }
            if is_skipped(i) {
                i += 1;
                continue;
            }
            // Fast path 1: coalesce `Emit(Load(p))` followed by `Store(dst, Load)` or `Return(Load)`.
            if i + 1 < stmts.len()
                && !has_init(i + 1)
                && !is_skipped(i + 1)
                && let S::Emit(range) = stmts[i]
                && let Some((first, last)) = range.first_and_last()
                && first == last
                && let E::Load { pointer: src_ptr } = func.expressions[first]
                && !live_after[i + 1].contains(&first)
            {
                match stmts[i + 1] {
                    S::Store { pointer: dst_ptr, value } if *value == first => {
                        let dst = self.eval_expr(func, frame, *dst_ptr)?;
                        let src = self.eval_expr(func, frame, src_ptr)?;
                        let words = self.type_words(dst.ty)?;
                        let src_reg = self.materialize(&src)?;
                        self.emit_store_to_addr(dst.addr, src_reg, words)?;
                        self.reclaim_dead_temps(frame, &live_after[i + 1])?;
                        i += 2;
                        continue;
                    }
                    S::Return { value: Some(v) } if *v == first => {
                        let src = self.eval_expr(func, frame, src_ptr)?;
                        let words = self.type_words(src.ty)?;
                        let src_reg = self.materialize(&src)?;
                        let dst = frame.ret_dst.context("Return with value in void function")?;
                        self.emit_mov_words(dst, src_reg, words);
                        let j = self.emit_imm(OP_JMP, 0, 0, 0);
                        frame.ret_jumps.push(j);
                        self.reclaim_dead_temps(frame, &live_after[i + 1])?;
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            }
            // Fast path 2: zero-copy `Emit(Load)*` directly feeding a `Call`.
            let mut k = i;
            let mut pure_loads: Vec<(Handle<naga::Expression>, Handle<naga::Expression>)> = Vec::new();
            while k < stmts.len() && (k == i || (!has_init(k) && !is_skipped(k))) {
                if let S::Emit(range) = stmts[k] {
                    let mut all_loads = true;
                    let start_len = pure_loads.len();
                    for h in range.clone() {
                        if let E::Load { pointer } = func.expressions[h] {
                            pure_loads.push((h, pointer));
                        } else {
                            all_loads = false;
                            break;
                        }
                    }
                    if all_loads && pure_loads.len() > start_len {
                        k += 1;
                        continue;
                    }
                    pure_loads.truncate(start_len);
                }
                break;
            }
            if k < stmts.len()
                && !has_init(k)
                && !is_skipped(k)
                && let S::Call { function: callee_h, arguments, result } = stmts[k]
            {
                let callee = &self.module.functions[*callee_h];
                let name = callee.name.as_deref().unwrap_or("");
                let is_intrinsic =
                    self.is_intrinsic_name(name) || self.procedural_intrinsic(*callee_h, name).is_some();
                let is_blend_intrinsic = self.blend_intrinsics.contains_key(callee_h);
                // Zero-copy bind pure loads if they don't survive the call and don't alias any pointer arg.
                let loads_ok = !pure_loads.is_empty()
                    && !is_intrinsic
                    && pure_loads.iter().all(|(h, _)| !live_after[k].contains(h));
                let mut zero_copied = false;
                if loads_ok {
                    // Check if any pointer arg exists; if none, zero-copy is unconditionally safe.
                    let mut ptr_ranges: Vec<(u32, u32)> = Vec::new();
                    let mut has_dynamic_ptr = false;
                    for (ai, &arg_h) in arguments.iter().enumerate() {
                        if let TI::Pointer { base, .. } = self.types[callee.arguments[ai].ty].inner {
                            let loc = self.eval_expr(func, frame, arg_h)?;
                            match loc.addr {
                                Addr::Static(off) => ptr_ranges.push((off, off + self.type_words(base)?)),
                                _ => { has_dynamic_ptr = true; break; }
                            }
                        }
                    }
                    if !has_dynamic_ptr {
                        let mut resolved = Vec::with_capacity(pure_loads.len());
                        let mut ok = true;
                        for &(h, ptr_h) in &pure_loads {
                            let ploc = self.eval_expr(func, frame, ptr_h)?;
                            if let Addr::Static(off) = ploc.addr {
                                let w = self.type_words(ploc.ty)?;
                                let overlaps_ptr = ptr_ranges.iter().any(|&(a, b)| off < b && a < off + w);
                                if overlaps_ptr {
                                    ok = false;
                                    break;
                                }
                                resolved.push((h, ValueLoc { addr: Addr::Static(off), ty: ploc.ty, is_ptr: false }));
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            for (h, loc) in resolved {
                                frame.exprs.insert(h, loc);
                            }
                            zero_copied = true;
                        }
                    }
                }
                if zero_copied || k == i {
                    let top_k = init_at_stmt.map(|_| k);
                    if top_info.is_some() {
                        frame.current_top_stmt = Some(k);
                    }
                    // Fast path 3: RVO for `Call + Store` or `Call + Return` on non-intrinsic calls
                    // (and Blend intrinsics, writing directly into the destination slot).
                    if !is_intrinsic
                        && let Some(res_h) = *result
                        && k + 1 < stmts.len()
                        && !is_skipped(k + 1)
                    {
                        if let S::Store { pointer: dst_ptr, value } = stmts[k + 1]
                            && *value == res_h
                            && !live_after[k + 1].contains(&res_h)
                        {
                            let dloc = self.eval_expr(func, frame, *dst_ptr)?;
                            if let Addr::Static(dst_off) = dloc.addr {
                                let dw = self.type_words(dloc.ty)?;
                                // Allow RVO when `k + 1` has no local inits, or its only init is
                                // the redundant default zero-init of the exact `dst_off` we overwrite.
                                let inits_ok = match init_at_stmt.and_then(|m| m.get(&(k + 1))) {
                                    None => true,
                                    Some(inits) => inits.len() == 1
                                        && inits[0].0 == dst_off
                                        && inits[0].1 == dw
                                        && inits[0].2.is_none(),
                                };
                                // Ensure dst does not overlap any evaluated call argument.
                                let mut overlaps_arg = !inits_ok;
                                if !overlaps_arg {
                                    for &arg_h in arguments {
                                        let aloc = self.eval_expr(func, frame, arg_h)?;
                                        if let Addr::Static(aoff) = aloc.addr {
                                            let aw = self.type_words(aloc.ty)?;
                                            if dst_off < aoff + aw && aoff < dst_off + dw {
                                                overlaps_arg = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if !overlaps_arg {
                                    if is_blend_intrinsic {
                                        self.emit_blend_intrinsic(func, frame, *callee_h, arguments, None, Some(dst_off), &live_after[k], top_k)?;
                                    } else {
                                        self.inline_call(func, frame, *callee_h, arguments, None, Some(dst_off), &live_after[k + 1])?;
                                    }
                                    self.reclaim_dead_temps(frame, &live_after[k + 1])?;
                                    i = k + 2;
                                    continue;
                                }
                            }
                        } else if !has_init(k + 1)
                            && let S::Return { value: Some(v) } = stmts[k + 1]
                            && *v == res_h
                            && let Some(ret_dst) = frame.ret_dst
                        {
                            if is_blend_intrinsic {
                                self.emit_blend_intrinsic(func, frame, *callee_h, arguments, None, Some(ret_dst), &live_after[k], top_k)?;
                            } else {
                                self.inline_call(func, frame, *callee_h, arguments, None, Some(ret_dst), &live_after[k + 1])?;
                            }
                            let j = self.emit_imm(OP_JMP, 0, 0, 0);
                            frame.ret_jumps.push(j);
                            self.reclaim_dead_temps(frame, &live_after[k + 1])?;
                            i = k + 2;
                            continue;
                        }
                    }
                    if zero_copied {
                        self.emit_stmt(func, frame, stmts[k], &live_after[k], top_k)?;
                        self.reclaim_dead_temps(frame, &live_after[k])?;
                        i = k + 1;
                        continue;
                    }
                }
            }
            self.emit_stmt(func, frame, stmts[i], &live_after[i], init_at_stmt.map(|_| i))?;
            self.reclaim_dead_temps(frame, &live_after[i])?;
            i += 1;
        }
        Ok(())
    }

    fn collect_expr_refs(func: &naga::Function, h: Handle<naga::Expression>, out: &mut std::collections::HashSet<Handle<naga::Expression>>) {
        if !out.insert(h) {
            return;
        }
        match &func.expressions[h] {
            E::Load { pointer } => Self::collect_expr_refs(func, *pointer, out),
            E::AccessIndex { base, .. } => Self::collect_expr_refs(func, *base, out),
            E::Access { base, index } => {
                Self::collect_expr_refs(func, *base, out);
                Self::collect_expr_refs(func, *index, out);
            }
            E::Compose { components, .. } => {
                for &c in components {
                    Self::collect_expr_refs(func, c, out);
                }
            }
            E::Splat { value, .. } => Self::collect_expr_refs(func, *value, out),
            E::Swizzle { vector, .. } => Self::collect_expr_refs(func, *vector, out),
            E::Unary { expr, .. } | E::As { expr, .. } | E::Relational { argument: expr, .. } => {
                Self::collect_expr_refs(func, *expr, out);
            }
            E::Binary { left, right, .. } => {
                Self::collect_expr_refs(func, *left, out);
                Self::collect_expr_refs(func, *right, out);
            }
            E::Select { condition, accept, reject } => {
                Self::collect_expr_refs(func, *condition, out);
                Self::collect_expr_refs(func, *accept, out);
                Self::collect_expr_refs(func, *reject, out);
            }
            E::Math { arg, arg1, arg2, arg3, .. } => {
                Self::collect_expr_refs(func, *arg, out);
                if let Some(a) = arg1 { Self::collect_expr_refs(func, *a, out); }
                if let Some(a) = arg2 { Self::collect_expr_refs(func, *a, out); }
                if let Some(a) = arg3 { Self::collect_expr_refs(func, *a, out); }
            }
            _ => {}
        }
    }

    fn collect_stmt_refs(func: &naga::Function, stmt: &S, out: &mut std::collections::HashSet<Handle<naga::Expression>>) {
        match stmt {
            S::Emit(range) => {
                for h in range.clone() {
                    Self::collect_expr_refs(func, h, out);
                }
            }
            S::Block(b) => Self::collect_block_refs(func, b, out),
            S::Store { pointer, value } => {
                Self::collect_expr_refs(func, *pointer, out);
                Self::collect_expr_refs(func, *value, out);
            }
            S::If { condition, accept, reject } => {
                Self::collect_expr_refs(func, *condition, out);
                Self::collect_block_refs(func, accept, out);
                Self::collect_block_refs(func, reject, out);
            }
            S::Switch { selector, cases } => {
                Self::collect_expr_refs(func, *selector, out);
                for c in cases {
                    Self::collect_block_refs(func, &c.body, out);
                }
            }
            S::Loop { body, continuing, break_if } => {
                Self::collect_block_refs(func, body, out);
                Self::collect_block_refs(func, continuing, out);
                if let Some(bi) = break_if {
                    Self::collect_expr_refs(func, *bi, out);
                }
            }
            S::Return { value: Some(v) } => Self::collect_expr_refs(func, *v, out),
            S::Call { arguments, .. } => {
                for &a in arguments {
                    Self::collect_expr_refs(func, a, out);
                }
            }
            _ => {}
        }
    }

    fn collect_block_refs(func: &naga::Function, block: &naga::Block, out: &mut std::collections::HashSet<Handle<naga::Expression>>) {
        for stmt in block.iter() {
            Self::collect_stmt_refs(func, stmt, out);
        }
    }

    fn reclaim_dead_temps(&mut self, frame: &mut Frame, live: &std::collections::HashSet<Handle<naga::Expression>>) -> Result<()> {
        frame.exprs.retain(|h, _| live.contains(h));
        let mut high = frame.min_sp;
        let entries: Vec<(Addr, Handle<naga::Type>)> = frame.exprs.values().map(|v| (v.addr, v.ty)).collect();
        for (addr, ty) in entries {
            match addr {
                Addr::Static(off) => {
                    let w = self.type_words(ty)?;
                    high = high.max(off + w);
                }
                Addr::Dynamic { idx_reg, .. } | Addr::ConstDynamic { idx_reg, .. } => {
                    high = high.max(idx_reg + 1);
                }
                Addr::ConstPool(_) => {}
            }
        }
        if high < self.sp {
            self.sp = high;
        }
        Ok(())
    }

    fn emit_stmt(
        &mut self,
        func: &naga::Function,
        frame: &mut Frame,
        stmt: &S,
        live_after: &std::collections::HashSet<Handle<naga::Expression>>,
        top_stmt_idx: Option<usize>,
    ) -> Result<()> {
        match stmt {
            S::Emit(range) => {
                for h in range.clone() {
                    let loc = self.eval_expr_uncached(func, frame, h)?;
                    frame.exprs.insert(h, loc);
                }
                Ok(())
            }
            S::Block(b) => self.emit_block(func, frame, b, live_after),
            S::Store { pointer, value } => {
                let ptr = self.eval_expr(func, frame, *pointer)?;
                let words = self.type_words(ptr.ty)?;
                if matches!(func.expressions[*value], E::ZeroValue(_))
                    && let Addr::Static(off) = ptr.addr
                {
                    self.emit_zero_words(off, words);
                    return Ok(());
                }
                let val = self.eval_expr(func, frame, *value)?;
                let src = self.materialize(&val)?;
                self.emit_store_to_addr(ptr.addr, src, words)
            }
            S::If { condition, accept, reject } => {
                let cloc = self.eval_expr(func, frame, *condition)?;
                let cond = self.materialize(&cloc)?;
                let jmp_else = self.emit_imm(OP_JMP_IF_Z, 0, cond, 0);
                let saved_exprs = frame.exprs.clone();
                let saved_sp = self.sp;
                let saved_blend_live = self.blend_slot_live;
                self.emit_block(func, frame, accept, live_after)?;
                let accept_blend_live = self.blend_slot_live;
                frame.exprs = saved_exprs.clone();
                self.sp = saved_sp;
                if reject.is_empty() {
                    let after = self.code.len();
                    self.patch_jump(jmp_else, after);
                    self.blend_slot_live = saved_blend_live.max(accept_blend_live);
                } else {
                    let jmp_end = self.emit_imm(OP_JMP, 0, 0, 0);
                    let else_pc = self.code.len();
                    self.patch_jump(jmp_else, else_pc);
                    self.blend_slot_live = saved_blend_live;
                    self.emit_block(func, frame, reject, live_after)?;
                    self.blend_slot_live = accept_blend_live.max(self.blend_slot_live);
                    frame.exprs = saved_exprs;
                    self.sp = saved_sp;
                    let end_pc = self.code.len();
                    self.patch_jump(jmp_end, end_pc);
                }
                Ok(())
            }
            S::Switch { selector, cases } => {
                let sloc = self.eval_expr(func, frame, *selector)?;
                let sel = self.materialize(&sloc)?;
                let saved_exprs = frame.exprs.clone();
                let saved_sp = self.sp;
                let mut end_jumps = Vec::new();
                let mut case_patches: Vec<(usize, usize)> = Vec::new();
                let mut default_idx: Option<usize> = None;
                let mut case_pcs: Vec<usize> = vec![0; cases.len()];
                for (i, case) in cases.iter().enumerate() {
                    match case.value {
                        naga::SwitchValue::I32(v) => {
                            let imm = self.alloc(1)?;
                            self.emit_imm(OP_LOAD_IMM, 0, imm, v as u32);
                            let eq = self.alloc(1)?;
                            self.emit2(OP_EQ_U, 1, eq, sel, imm);
                            let j = self.emit_imm(OP_JMP_IF_NZ, 0, eq, 0);
                            case_patches.push((j, i));
                        }
                        naga::SwitchValue::U32(v) => {
                            let imm = self.alloc(1)?;
                            self.emit_imm(OP_LOAD_IMM, 0, imm, v);
                            let eq = self.alloc(1)?;
                            self.emit2(OP_EQ_U, 1, eq, sel, imm);
                            let j = self.emit_imm(OP_JMP_IF_NZ, 0, eq, 0);
                            case_patches.push((j, i));
                        }
                        naga::SwitchValue::Default => {
                            default_idx = Some(i);
                        }
                    }
                }
                let default_jmp = self.emit_imm(OP_JMP, 0, 0, 0);
                let saved_blend_live = self.blend_slot_live;
                let mut max_case_blend_live = saved_blend_live;
                frame.loop_stack.push(LoopTarget { is_switch: true, break_jumps: Vec::new(), continue_jumps: Vec::new() });
                for (i, case) in cases.iter().enumerate() {
                    case_pcs[i] = self.code.len();
                    frame.exprs = saved_exprs.clone();
                    self.sp = saved_sp;
                    self.blend_slot_live = saved_blend_live;
                    self.emit_block(func, frame, &case.body, live_after)?;
                    max_case_blend_live = max_case_blend_live.max(self.blend_slot_live);
                    if !case.fall_through {
                        end_jumps.push(self.emit_imm(OP_JMP, 0, 0, 0));
                    }
                }
                self.blend_slot_live = max_case_blend_live;
                let target = frame.loop_stack.pop().unwrap();
                end_jumps.extend(target.break_jumps);
                let end_pc = self.code.len();
                for (j, i) in case_patches {
                    self.patch_jump(j, case_pcs[i]);
                }
                if let Some(di) = default_idx {
                    self.patch_jump(default_jmp, case_pcs[di]);
                } else {
                    self.patch_jump(default_jmp, end_pc);
                }
                for j in end_jumps {
                    self.patch_jump(j, end_pc);
                }
                frame.exprs = saved_exprs;
                self.sp = saved_sp;
                Ok(())
            }
            S::Loop { body, continuing, break_if } => {
                let mut loop_live = live_after.clone();
                Self::collect_block_refs(func, body, &mut loop_live);
                Self::collect_block_refs(func, continuing, &mut loop_live);
                if let Some(bi) = break_if {
                    Self::collect_expr_refs(func, *bi, &mut loop_live);
                }
                let saved_exprs = frame.exprs.clone();
                let saved_sp = self.sp;
                let saved_blend_live = self.blend_slot_live;
                let loop_pc = self.code.len();
                frame.loop_stack.push(LoopTarget { is_switch: false, break_jumps: Vec::new(), continue_jumps: Vec::new() });
                self.emit_block(func, frame, body, &loop_live)?;
                let cont_pc = self.code.len();
                let target = frame.loop_stack.pop().unwrap();
                for j in target.continue_jumps {
                    self.patch_jump(j, cont_pc);
                }
                self.emit_block(func, frame, continuing, &loop_live)?;
                ensure!(
                    self.blend_slot_live <= saved_blend_live,
                    "VM Blend accumulator cannot leak live Blend slots across loop iterations"
                );
                if let Some(bi) = break_if {
                    let cloc = self.eval_expr(func, frame, *bi)?;
                    let c = self.materialize(&cloc)?;
                    self.emit_imm(OP_JMP_IF_Z, 0, c, loop_pc as u32);
                } else {
                    self.emit_imm(OP_JMP, 0, 0, loop_pc as u32);
                }
                let end_pc = self.code.len();
                for j in target.break_jumps {
                    self.patch_jump(j, end_pc);
                }
                frame.exprs = saved_exprs;
                self.sp = saved_sp;
                Ok(())
            }
            S::Break => {
                let j = self.emit_imm(OP_JMP, 0, 0, 0);
                frame.loop_stack.last_mut().context("Break outside loop/switch")?.break_jumps.push(j);
                Ok(())
            }
            S::Continue => {
                let j = self.emit_imm(OP_JMP, 0, 0, 0);
                frame
                    .loop_stack
                    .iter_mut()
                    .rev()
                    .find(|t| !t.is_switch)
                    .context("Continue outside loop")?
                    .continue_jumps
                    .push(j);
                Ok(())
            }
            S::Return { value } => {
                if let Some(v) = value {
                    let loc = self.eval_expr(func, frame, *v)?;
                    let words = self.type_words(loc.ty)?;
                    let src = self.materialize(&loc)?;
                    let dst = frame.ret_dst.context("Return with value in void function")?;
                    self.emit_mov_words(dst, src, words);
                }
                let j = self.emit_imm(OP_JMP, 0, 0, 0);
                frame.ret_jumps.push(j);
                Ok(())
            }
            S::Call { function: callee_h, arguments, result } => {
                if self.blend_intrinsics.contains_key(callee_h) {
                    return self.emit_blend_intrinsic(func, frame, *callee_h, arguments, *result, None, live_after, top_stmt_idx);
                }
                let callee = &self.module.functions[*callee_h];
                let name = callee.name.as_deref().unwrap_or("");
                if self.try_emit_intrinsic(func, frame, *callee_h, name, arguments, *result)? {
                    return Ok(());
                }
                self.inline_call(func, frame, *callee_h, arguments, *result, None, live_after)
            }
            S::Kill => bail!("discard/Kill unsupported in surface VM"),
            other => bail!("unsupported naga statement in VM: {other:?}"),
        }
    }

    fn is_intrinsic_name(&self, name: &str) -> bool {
        matches!(
            name,
            "vork_material_word"
                | "vork_sample_image"
                | "vork_attribute"
                | "vork_blend_overflow"
                | "vork_object_to_generated"
                | "vork_world_to_object"
                | "vork_world_vector_to_object"
                | "vork_object_direction_to_world"
                | "vork_object_normal_to_world"
                | "vork_world_normal_to_object"
                | "vork_world_to_camera"
                | "vork_world_to_window"
                | "vork_trace_field"
        )
    }

    fn unwrap_val_ty(&self, ty: Handle<naga::Type>) -> Handle<naga::Type> {
        match self.module.types[ty].inner {
            TI::Pointer { base, .. } => base,
            _ => ty,
        }
    }

    /// Recognize compiler-reserved procedural kernels from the bundled
    /// `vork_procedurals.slang` module. `reject_reserved` forbids authored source
    /// and user-imported modules from naming any `vork_*` identifier, so matching
    /// exact `vork_std_*` base names plus verified signatures can never collide
    /// with user-authored functions.
    fn procedural_intrinsic(&self, callee_h: Handle<naga::Function>, name: &str) -> Option<ProceduralIntrinsic> {
        #[cfg(test)]
        if !self.enable_procedural_intrinsics {
            return None;
        }
        let tag = self.tag_suffix.as_deref();
        let callee = &self.module.functions[callee_h];
        let arg_ty = |i: usize| &self.module.types[self.unwrap_val_ty(callee.arguments[i].ty)].inner;
        let is_f32 = |ti: &TI| matches!(ti, TI::Scalar(naga::Scalar::F32));
        let is_bool = |ti: &TI| matches!(ti, TI::Scalar(naga::Scalar::BOOL));
        let is_int = |ti: &TI| matches!(ti, TI::Scalar(s) if matches!(s.kind, ScalarKind::Sint | ScalarKind::Uint) && s.width == 4);
        let is_vec3 = |ti: &TI| matches!(ti, TI::Vector { size: naga::VectorSize::Tri, scalar: naga::Scalar::F32 });
        let is_vec4 = |ti: &TI| matches!(ti, TI::Vector { size: naga::VectorSize::Quad, scalar: naga::Scalar::F32 });
        let ret_is_f32 = || callee.result.as_ref().is_some_and(|r| is_f32(&self.module.types[r.ty].inner));

        if matches_slang_base_name(name, "vork_std_perlin_3d", tag) {
            if callee.arguments.len() == 1 && is_vec3(arg_ty(0)) && ret_is_f32() {
                return Some(ProceduralIntrinsic::Perlin3d);
            }
            return None;
        }
        if matches_slang_base_name(name, "vork_std_fbm_3d", tag) {
            if callee.arguments.len() == 5
                && is_vec3(arg_ty(0))
                && is_f32(arg_ty(1))
                && is_f32(arg_ty(2))
                && is_f32(arg_ty(3))
                && is_bool(arg_ty(4))
                && ret_is_f32()
            {
                return Some(ProceduralIntrinsic::Fbm3d);
            }
            return None;
        }
        if matches_slang_base_name(name, "vork_std_voronoi", tag) {
            if callee.arguments.len() != 8
                || !is_vec4(arg_ty(0))
                || !is_f32(arg_ty(1))
                || !is_int(arg_ty(2))
                || !is_f32(arg_ty(3))
                || !is_int(arg_ty(4))
                || !is_int(arg_ty(5))
                || !is_f32(arg_ty(6))
                || !is_f32(arg_ty(7))
            {
                return None;
            }
            // Verify return struct is the exact 9-word VorkVoronoiRaw layout:
            // (distance: f32, color: vec3<f32>, position: vec3<f32>, w: f32, radius: f32).
            let ret_ty = callee.result.as_ref()?.ty;
            let TI::Struct { members, .. } = &self.module.types[ret_ty].inner else { return None };
            if members.len() != 5 {
                return None;
            }
            let expected_names = ["distance", "color", "position", "w", "radius"];
            for (m, exp) in members.iter().zip(expected_names) {
                if !m.name.as_deref().is_some_and(|n| matches_slang_base_name(n, exp, tag)) {
                    return None;
                }
            }
            if is_f32(&self.module.types[members[0].ty].inner)
                && is_vec3(&self.module.types[members[1].ty].inner)
                && is_vec3(&self.module.types[members[2].ty].inner)
                && is_f32(&self.module.types[members[3].ty].inner)
                && is_f32(&self.module.types[members[4].ty].inner)
            {
                return Some(ProceduralIntrinsic::Voronoi);
            }
            return None;
        }
        if matches_slang_base_name(name, "vork_std_fractal", tag) {
            if callee.arguments.len() == 9
                && is_vec4(arg_ty(0))
                && is_int(arg_ty(1))
                && is_f32(arg_ty(2))
                && is_f32(arg_ty(3))
                && is_f32(arg_ty(4))
                && is_bool(arg_ty(5))
                && is_int(arg_ty(6))
                && is_f32(arg_ty(7))
                && is_f32(arg_ty(8))
                && ret_is_f32()
            {
                return Some(ProceduralIntrinsic::Fractal);
            }
            return None;
        }
        None
    }

    fn try_emit_intrinsic(
        &mut self,
        func: &naga::Function,
        frame: &mut Frame,
        callee_h: Handle<naga::Function>,
        name: &str,
        arguments: &[Handle<naga::Expression>],
        result: Option<Handle<naga::Expression>>,
    ) -> Result<bool> {
        if let Some(kind) = self.procedural_intrinsic(callee_h, name) {
            match kind {
                ProceduralIntrinsic::Voronoi => {
                    let mut rs = [0u32; 8];
                    for (i, &arg) in arguments.iter().enumerate() {
                        let v = self.eval_expr(func, frame, arg)?;
                        rs[i] = self.materialize(&v)?;
                    }
                    let dst = self.alloc(9)?;
                    self.code.push(pack0(OP_VORONOI, 0, dst));
                    self.code.push(pack1(rs[0], rs[1]));
                    self.code.push(pack1(rs[2], rs[3]));
                    self.code.push(pack1(rs[4], rs[5]));
                    self.code.push(pack1(rs[6], rs[7]));
                    if let Some(res) = result {
                        let ty = self.module.functions[callee_h].result.as_ref().context("missing voronoi result")?.ty;
                        frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                    }
                    return Ok(true);
                }
                ProceduralIntrinsic::Fractal => {
                    let mut rs = [0u32; 9];
                    for (i, &arg) in arguments.iter().enumerate() {
                        let v = self.eval_expr(func, frame, arg)?;
                        rs[i] = self.materialize(&v)?;
                    }
                    let dst = self.alloc(1)?;
                    self.code.push(pack0(OP_FRACTAL, 0, dst));
                    self.code.push(pack1(rs[0], rs[1]));
                    self.code.push(pack1(rs[2], rs[3]));
                    self.code.push(pack1(rs[4], rs[5]));
                    self.code.push(pack1(rs[6], rs[7]));
                    self.code.push(pack1(rs[8], 0));
                    if let Some(res) = result {
                        let ty = self.f32_ty.context("missing f32 type")?;
                        frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                    }
                    return Ok(true);
                }
                ProceduralIntrinsic::Perlin3d => {
                    let p = self.eval_expr(func, frame, arguments[0])?;
                    let p_r = self.materialize(&p)?;
                    let dst = self.alloc(1)?;
                    self.emit2(OP_PERLIN_3D, 0, dst, p_r, 0);
                    if let Some(res) = result {
                        let ty = self.f32_ty.context("missing f32 type")?;
                        frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                    }
                    return Ok(true);
                }
                ProceduralIntrinsic::Fbm3d => {
                    let p = self.eval_expr(func, frame, arguments[0])?;
                    let detail = self.eval_expr(func, frame, arguments[1])?;
                    let roughness = self.eval_expr(func, frame, arguments[2])?;
                    let lacunarity = self.eval_expr(func, frame, arguments[3])?;
                    let normalize = self.eval_expr(func, frame, arguments[4])?;
                    let p_r = self.materialize(&p)?;
                    let detail_r = self.materialize(&detail)?;
                    let rough_r = self.materialize(&roughness)?;
                    let lac_r = self.materialize(&lacunarity)?;
                    let norm_r = self.materialize(&normalize)?;
                    let dst = self.alloc(1)?;
                    self.code.push(pack0(OP_FBM_3D, 0, dst));
                    self.code.push(pack1(p_r, detail_r));
                    self.code.push(pack1(rough_r, lac_r));
                    self.code.push(pack1(norm_r, 0));
                    if let Some(res) = result {
                        let ty = self.f32_ty.context("missing f32 type")?;
                        frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                    }
                    return Ok(true);
                }
            }
        }
        match name {
            "vork_material_word" => {
                let idx = self.eval_expr(func, frame, arguments[0])?;
                let idx_r = self.materialize(&idx)?;
                let dst = self.alloc(1)?;
                self.emit2(OP_INPUT_WORD, 1, dst, idx_r, 0);
                if let Some(res) = result {
                    let ty = self.u32_ty.context("missing u32 type")?;
                    frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                Ok(true)
            }
            "vork_sample_image" => {
                let slot = self.eval_expr(func, frame, arguments[0])?;
                let uv = self.eval_expr(func, frame, arguments[1])?;
                let ddx = self.eval_expr(func, frame, arguments[2])?;
                let ddy = self.eval_expr(func, frame, arguments[3])?;
                let slot_r = self.materialize(&slot)?;
                let uv_r = self.materialize(&uv)?;
                let ddx_r = self.materialize(&ddx)?;
                let ddy_r = self.materialize(&ddy)?;
                let dst = self.alloc(4)?;
                self.emit3(OP_SAMPLE_TEX, 4, dst, slot_r, uv_r, ddx_r, ddy_r);
                if let Some(res) = result {
                    let ty = self.find_vec_ty(naga::VectorSize::Quad, naga::Scalar::F32)?;
                    frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                Ok(true)
            }
            "vork_attribute" => {
                let slot = self.eval_expr(func, frame, arguments[0])?;
                let deriv = self.eval_expr(func, frame, arguments[1])?;
                let slot_r = self.materialize(&slot)?;
                let deriv_r = self.materialize(&deriv)?;
                let dst = self.alloc(4)?;
                self.emit2(OP_ATTR_PROBE, 4, dst, slot_r, deriv_r);
                if let Some(res) = result {
                    let ty = self.find_vec_ty(naga::VectorSize::Quad, naga::Scalar::F32)?;
                    frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                Ok(true)
            }
            "vork_blend_overflow" => {
                let c = self.eval_expr(func, frame, arguments[0])?;
                let cap = self.eval_expr(func, frame, arguments[1])?;
                let cr = self.materialize(&c)?;
                let capr = self.materialize(&cap)?;
                self.emit2(OP_BLEND_OVERFLOW, 0, 0, cr, capr);
                Ok(true)
            }
            "vork_object_to_generated"
            | "vork_world_to_object"
            | "vork_world_vector_to_object"
            | "vork_object_direction_to_world"
            | "vork_object_normal_to_world"
            | "vork_world_normal_to_object" => {
                let kind = match name {
                    "vork_object_to_generated" => COORD_OBJECT_TO_GENERATED,
                    "vork_world_to_object" => COORD_WORLD_TO_OBJECT,
                    "vork_world_vector_to_object" => COORD_WORLD_VECTOR_TO_OBJECT,
                    "vork_object_direction_to_world" => COORD_OBJECT_DIRECTION_TO_WORLD,
                    "vork_object_normal_to_world" => COORD_OBJECT_NORMAL_TO_WORLD,
                    _ => COORD_WORLD_NORMAL_TO_OBJECT,
                };
                let obj = self.eval_expr(func, frame, arguments[0])?;
                let v = self.eval_expr(func, frame, arguments[1])?;
                let obj_r = self.materialize(&obj)?;
                let v_r = self.materialize(&v)?;
                let dst = self.alloc(3)?;
                self.emit2(OP_COORD_XFORM, kind, dst, obj_r, v_r);
                if let Some(res) = result {
                    let ty = self.find_vec_ty(naga::VectorSize::Tri, naga::Scalar::F32)?;
                    frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                Ok(true)
            }
            "vork_world_to_camera" | "vork_world_to_window" => {
                let kind = if name == "vork_world_to_camera" {
                    COORD_WORLD_TO_CAMERA
                } else {
                    COORD_WORLD_TO_WINDOW
                };
                let v = self.eval_expr(func, frame, arguments[0])?;
                let v_r = self.materialize(&v)?;
                let dst = self.alloc(3)?;
                self.emit2(OP_COORD_XFORM, kind, dst, 0, v_r);
                if let Some(res) = result {
                    let ty = self.find_vec_ty(naga::VectorSize::Tri, naga::Scalar::F32)?;
                    frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                Ok(true)
            }
            "vork_trace_field" => bail!("trace() geometric query unsupported in surface VM"),
            _ => Ok(false),
        }
    }

    fn blend_arg_is_dead(
        func: &naga::Function,
        frame: &Frame,
        arg_h: Handle<naga::Expression>,
        live_after: &std::collections::HashSet<Handle<naga::Expression>>,
        top_stmt_idx: Option<usize>,
    ) -> bool {
        if live_after.contains(&arg_h) {
            return false;
        }
        match func.expressions[arg_h] {
            E::CallResult(_) => true,
            E::Load { pointer } => {
                if let E::LocalVariable(lv) = func.expressions[pointer] {
                    frame.loop_stack.is_empty()
                        && top_stmt_idx.is_some_and(|idx| {
                            frame.local_last_stmt.get(&lv).is_some_and(|&end| idx >= end)
                        })
                } else {
                    false
                }
            }
            E::LocalVariable(lv) => {
                frame.loop_stack.is_empty()
                    && top_stmt_idx.is_some_and(|idx| {
                        frame.local_last_stmt.get(&lv).is_some_and(|&end| idx >= end)
                    })
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_blend_intrinsic(
        &mut self,
        func: &naga::Function,
        frame: &mut Frame,
        callee_h: Handle<naga::Function>,
        arguments: &[Handle<naga::Expression>],
        result: Option<Handle<naga::Expression>>,
        direct_ret_dst: Option<u32>,
        live_after: &std::collections::HashSet<Handle<naga::Expression>>,
        top_stmt_idx: Option<usize>,
    ) -> Result<()> {
        let info = self.blend_info.context("missing BlendInfo")?;
        let kind = *self.blend_intrinsics.get(&callee_h).context("missing BlendIntrinsic")?;
        let opacity_off = info.opacity_word_off.unwrap_or(0xffff);
        let cw = info.closure_words as u8;

        let emit_leaf = |this: &mut Self, closure_src: u32, dst_opt: Option<u32>| -> Result<u32> {
            let dst = match dst_opt {
                Some(d) => d,
                None => this.alloc(VM_BLEND_HANDLE_WORDS)?,
            };
            this.emit2(OP_BLEND_LEAF, cw, dst, closure_src, opacity_off);
            this.blend_slot_live += 1;
            this.blend_slot_peak = this.blend_slot_peak.max(this.blend_slot_live);
            Ok(dst)
        };

        match kind {
            BlendIntrinsic::Leaf => {
                let c_loc = self.eval_expr(func, frame, arguments[0])?;
                let c_reg = self.materialize(&c_loc)?;
                let dst = emit_leaf(self, c_reg, direct_ret_dst)?;
                if let Some(res) = result {
                    frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty: info.blend_ty, is_ptr: false });
                }
                Ok(())
            }
            BlendIntrinsic::Add { left_closure, right_closure }
            | BlendIntrinsic::Blend3 { left_closure, right_closure } => {
                let a_loc = self.eval_expr(func, frame, arguments[0])?;
                let a_raw = self.materialize(&a_loc)?;
                let (a_reg, free_a) = if left_closure {
                    (emit_leaf(self, a_raw, None)?, true)
                } else {
                    (a_raw, Self::blend_arg_is_dead(func, frame, arguments[0], live_after, top_stmt_idx))
                };
                let b_loc = self.eval_expr(func, frame, arguments[1])?;
                let b_raw = self.materialize(&b_loc)?;
                let (b_reg, free_b) = if right_closure {
                    (emit_leaf(self, b_raw, None)?, true)
                } else {
                    (b_raw, Self::blend_arg_is_dead(func, frame, arguments[1], live_after, top_stmt_idx))
                };
                let (mode_bits, w_reg) = if matches!(kind, BlendIntrinsic::Blend3 { .. }) {
                    let w_loc = self.eval_expr(func, frame, arguments[2])?;
                    (BLEND_SUM_MODE_LERP, self.materialize(&w_loc)?)
                } else {
                    (BLEND_SUM_MODE_ADD, 0)
                };
                let dst = match direct_ret_dst {
                    Some(d) => d,
                    None => self.alloc(VM_BLEND_HANDLE_WORDS)?,
                };
                let aux = mode_bits
                    | if free_a { BLEND_SUM_FREE_A } else { 0 }
                    | if free_b { BLEND_SUM_FREE_B } else { 0 };
                self.emit3(OP_BLEND_SUM, aux, dst, a_reg, b_reg, w_reg, 0);
                if free_a && free_b {
                    self.blend_slot_live = self.blend_slot_live.saturating_sub(1);
                }
                if let Some(res) = result {
                    frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty: info.blend_ty, is_ptr: false });
                }
                Ok(())
            }
            BlendIntrinsic::Sum => {
                let a_loc = self.eval_expr(func, frame, arguments[0])?;
                let a_reg = self.materialize(&a_loc)?;
                let free_a = Self::blend_arg_is_dead(func, frame, arguments[0], live_after, top_stmt_idx);
                let b_loc = self.eval_expr(func, frame, arguments[1])?;
                let b_reg = self.materialize(&b_loc)?;
                let free_b = Self::blend_arg_is_dead(func, frame, arguments[1], live_after, top_stmt_idx);
                let wa_loc = self.eval_expr(func, frame, arguments[2])?;
                let wa_reg = self.materialize(&wa_loc)?;
                let wb_loc = self.eval_expr(func, frame, arguments[3])?;
                let wb_reg = self.materialize(&wb_loc)?;
                let dst = match direct_ret_dst {
                    Some(d) => d,
                    None => self.alloc(VM_BLEND_HANDLE_WORDS)?,
                };
                let aux = BLEND_SUM_MODE_WEIGHTS
                    | if free_a { BLEND_SUM_FREE_A } else { 0 }
                    | if free_b { BLEND_SUM_FREE_B } else { 0 };
                self.emit3(OP_BLEND_SUM, aux, dst, a_reg, b_reg, wa_reg, wb_reg);
                if free_a && free_b {
                    self.blend_slot_live = self.blend_slot_live.saturating_sub(1);
                }
                if let Some(res) = result {
                    frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty: info.blend_ty, is_ptr: false });
                }
                Ok(())
            }
            BlendIntrinsic::Count => {
                let s_loc = self.eval_expr(func, frame, arguments[0])?;
                let s_reg = self.materialize(&s_loc)?;
                let dst = match direct_ret_dst {
                    Some(d) => d,
                    None => self.alloc(1)?,
                };
                if dst != s_reg {
                    self.emit2(OP_MOV, 1, dst, s_reg, 0);
                }
                if let Some(res) = result {
                    let ty = self.u32_ty.context("missing u32 type")?;
                    frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
                }
                Ok(())
            }
            BlendIntrinsic::Lobe { checked } => {
                let s_loc = self.eval_expr(func, frame, arguments[0])?;
                let s_reg = self.materialize(&s_loc)?;
                let weight_idx = if checked { 4 } else { 3 };
                let count_idx = if checked { 5 } else { 4 };
                let w_loc = self.eval_expr(func, frame, arguments[weight_idx])?;
                let Addr::Static(w_reg) = w_loc.addr else {
                    bail!("vork_lobe weight out-param must be a static local");
                };
                let cnt_loc = self.eval_expr(func, frame, arguments[count_idx])?;
                let Addr::Static(cnt_reg) = cnt_loc.addr else {
                    bail!("vork_lobe count out-param must be a static local");
                };
                let dst = match direct_ret_dst {
                    Some(d) => d,
                    None => self.alloc(info.closure_words)?,
                };
                self.emit3(OP_BLEND_FINISH, cw, dst, s_reg, w_reg, cnt_reg, opacity_off);
                self.blend_slot_live = self.blend_slot_live.saturating_sub(1);
                if let Some(res) = result {
                    frame.exprs.insert(res, ValueLoc { addr: Addr::Static(dst), ty: info.closure_ty, is_ptr: false });
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn inline_call(
        &mut self,
        caller: &naga::Function,
        caller_frame: &mut Frame,
        callee_h: Handle<naga::Function>,
        arguments: &[Handle<naga::Expression>],
        result: Option<Handle<naga::Expression>>,
        direct_ret_dst: Option<u32>,
        caller_live_after: &std::collections::HashSet<Handle<naga::Expression>>,
    ) -> Result<()> {
        let callee = &self.module.functions[callee_h];
        // Evaluate arguments first in the caller frame, then tighten the transient
        // callee stack floor to exclude caller locals that are not live at this statement
        // (dead past locals and uninitialized future locals). `self.sp` is restored on return.
        let mut arg_locs = Vec::with_capacity(arguments.len());
        for (i, &arg_h) in arguments.iter().enumerate() {
            let loc = self.eval_expr(caller, caller_frame, arg_h)?;
            let param_ty = callee.arguments[i].ty;
            if let TI::Pointer { base, .. } = self.types[param_ty].inner {
                // Pass pointer directly (alias caller storage)
                arg_locs.push(ValueLoc { addr: loc.addr, ty: base, is_ptr: true });
            } else {
                // Pass by value: copy if pointer or non-static, otherwise share read-only slot
                let src = self.materialize(&loc)?;
                arg_locs.push(ValueLoc { addr: Addr::Static(src), ty: param_ty, is_ptr: false });
            }
        }

        // Allocate return value slot in caller's stack frame BEFORE entering callee so it
        // survives callee teardown (never colliding with future caller locals), unless RVO
        // supplied an existing caller destination slot directly.
        let ret_dst = if let Some(dst) = direct_ret_dst {
            callee.result.as_ref().map(|r| (dst, r.ty))
        } else if let Some(res_ty) = callee.result.as_ref().map(|r| r.ty) {
            let w = self.type_words(res_ty)?;
            Some((self.alloc(w)?, res_ty))
        } else {
            None
        };
        let saved_sp = self.sp;

        // Compute the transient callee base above all live caller locals, live caller temps,
        // incoming arguments, and the return destination.
        let mut callee_base = if let Some(cur) = caller_frame.current_top_stmt
            && caller_frame.loop_stack.is_empty()
        {
            let mut floor = caller_frame.base_sp;
            for &(s, e, off, len) in &caller_frame.placed_locals {
                if s <= cur && cur <= e {
                    floor = floor.max(off + len);
                }
            }
            floor
        } else {
            caller_frame.min_sp
        };
        let live_expr_entries: Vec<(Addr, Handle<naga::Type>)> = caller_frame
            .exprs
            .iter()
            .filter(|(h, _)| caller_live_after.contains(h))
            .map(|(_, v)| (v.addr, v.ty))
            .collect();
        for (addr, ty) in live_expr_entries {
            match addr {
                Addr::Static(off) => callee_base = callee_base.max(off + self.type_words(ty)?),
                Addr::Dynamic { idx_reg, .. } | Addr::ConstDynamic { idx_reg, .. } => {
                    callee_base = callee_base.max(idx_reg + 1);
                }
                Addr::ConstPool(_) => {}
            }
        }
        for a in &arg_locs {
            match a.addr {
                Addr::Static(off) => callee_base = callee_base.max(off + self.type_words(a.ty)?),
                Addr::Dynamic { idx_reg, .. } | Addr::ConstDynamic { idx_reg, .. } => {
                    callee_base = callee_base.max(idx_reg + 1);
                }
                Addr::ConstPool(_) => {}
            }
        }
        if let Some((dst, res_ty)) = ret_dst {
            callee_base = callee_base.max(dst + self.type_words(res_ty)?);
        }
        self.sp = callee_base;
        if self.sp > self.peak_sp {
            self.peak_sp = self.sp;
        }

        let (locals, local_last_stmt, placed_locals, base_sp, local_last_write, init_at_stmt, skip_stmts) =
            self.allocate_locals(callee, &arg_locs, ret_dst.map(|(d, _)| d))?;
        let min_sp = self.sp;
        let mut sub_frame = Frame {
            locals,
            local_last_stmt,
            placed_locals,
            base_sp,
            local_last_write,
            current_top_stmt: None,
            args: arg_locs,
            exprs: HashMap::new(),
            min_sp,
            ret_dst: ret_dst.map(|(d, _)| d),
            ret_jumps: Vec::new(),
            loop_stack: Vec::new(),
        };

        self.emit_top_block(callee, &mut sub_frame, &init_at_stmt, &skip_stmts)?;
        let end_pc = self.code.len();
        for j in sub_frame.ret_jumps {
            self.patch_jump(j, end_pc);
        }

        // Reclaim all callee locals and temporaries!
        self.sp = saved_sp;

        if let (Some(res_h), Some((dst, ty))) = (result, ret_dst) {
            caller_frame.exprs.insert(res_h, ValueLoc { addr: Addr::Static(dst), ty, is_ptr: false });
        }
        Ok(())
    }

    fn compile_entry(&mut self, surface_name: &str, lobes: bool, hair: bool) -> Result<VmProgram> {
        self.tag_suffix = surface_name.rsplit_once("_0_").map(|(_, t)| format!("_{t}"));
        let &entry_h = self
            .fn_by_name
            .get(surface_name)
            .with_context(|| format!("VM compiler: missing surface entry `{surface_name}`"))?;
        if lobes {
            self.init_blend_intrinsics(entry_h, surface_name)?;
        }
        let entry = &self.module.functions[entry_h];

        // Signature of `vork_surface_<tag>`:
        // - Non-lobe: (a: array<vec4<f32>, C>, base: u32, r: ptr<function, array<vec4<f32>, K>>)
        // - Lobe:     (a: array<vec4<f32>, C>, base: u32, lobe: u32, u: f32, r: ptr<function, array<vec4<f32>, K>>, lobes: ptr<function, vec2<f32>>)
        let expected_args = if lobes { 6 } else { 3 };
        ensure!(
            entry.arguments.len() == expected_args,
            "VM entry `{surface_name}` expected {expected_args} args, found {}",
            entry.arguments.len()
        );

        let ctx_ty = entry.arguments[0].ty;
        let ctx_words = self.type_words(ctx_ty)?;
        let r_arg_idx = if lobes { 4 } else { 2 };
        let TI::Pointer { base: r_ty, .. } = self.types[entry.arguments[r_arg_idx].ty].inner else {
            bail!("expected pointer for closure output parameter");
        };
        let closure_words = self.type_words(r_ty)?;

        // Fixed ABI prefix in mem[]:
        // [0 .. ctx_words)                            = a (packed ShadingContext)
        // [ctx_words]                                 = base (u32)
        // [ctx_words + 1]                             = lobe (u32)
        // [ctx_words + 2]                             = u (f32)
        // [ctx_words + 3 .. + closure_words)          = r (packed Closure or Hair)
        // [ctx_words + 3 + closure_words .. + 2)      = lobes (float2(weight, count))
        let ctx_off = self.alloc(ctx_words)?;
        let base_off = self.alloc(1)?;
        let lobe_off = self.alloc(1)?;
        let u_off = self.alloc(1)?;
        let r_off = self.alloc(closure_words)?;
        let lobes_off = self.alloc(2)?;

        let mut args = Vec::with_capacity(expected_args);
        args.push(ValueLoc { addr: Addr::Static(ctx_off), ty: ctx_ty, is_ptr: false });
        args.push(ValueLoc { addr: Addr::Static(base_off), ty: entry.arguments[1].ty, is_ptr: false });
        if lobes {
            args.push(ValueLoc { addr: Addr::Static(lobe_off), ty: entry.arguments[2].ty, is_ptr: false });
            args.push(ValueLoc { addr: Addr::Static(u_off), ty: entry.arguments[3].ty, is_ptr: false });
            args.push(ValueLoc { addr: Addr::Static(r_off), ty: r_ty, is_ptr: true });
            let TI::Pointer { base: lobes_ty, .. } = self.types[entry.arguments[5].ty].inner else {
                bail!("expected pointer for lobes output parameter");
            };
            args.push(ValueLoc { addr: Addr::Static(lobes_off), ty: lobes_ty, is_ptr: true });
        } else {
            args.push(ValueLoc { addr: Addr::Static(r_off), ty: r_ty, is_ptr: true });
        }

        let (locals, local_last_stmt, placed_locals, base_sp, local_last_write, init_at_stmt, skip_stmts) =
            self.allocate_locals(entry, &args, None)?;
        let min_sp = self.sp;
        let mut frame = Frame {
            locals,
            local_last_stmt,
            placed_locals,
            base_sp,
            local_last_write,
            current_top_stmt: None,
            args,
            exprs: HashMap::new(),
            min_sp,
            ret_dst: None,
            ret_jumps: Vec::new(),
            loop_stack: Vec::new(),
        };

        self.emit_top_block(entry, &mut frame, &init_at_stmt, &skip_stmts)?;
        let end_pc = self.code.len();
        for j in frame.ret_jumps {
            self.patch_jump(j, end_pc);
        }
        self.emit2(OP_RET, 0, 0, 0, 0);

        let (blend_pool_slots, closure_struct_words) = if let Some(info) = self.blend_info && self.blend_slot_peak > 0 {
            let slots = self.blend_slot_peak;
            let total = self.peak_sp + slots * info.closure_words;
            ensure!(
                total <= VM_MAX_MEM_WORDS,
                "VM program requires {} memory words ({} frame + {}x{} blend pool), exceeding limit {VM_MAX_MEM_WORDS}",
                total,
                self.peak_sp,
                slots,
                info.closure_words,
            );
            (slots, info.closure_words)
        } else {
            (0, 0)
        };

        let flags = (u32::from(lobes) * VM_FLAG_LOBES) | (u32::from(hair) * VM_FLAG_HAIR);
        Ok(VmProgram {
            code: std::mem::take(&mut self.code),
            consts: std::mem::take(&mut self.consts),
            mem_words: self.peak_sp,
            blend_pool_slots,
            closure_struct_words,
            flags,
            context_words: ctx_words,
            closure_words,
        })
    }
}

fn literal_bits(lit: naga::Literal) -> Result<u32> {
    Ok(match lit {
        naga::Literal::F32(v) => v.to_bits(),
        naga::Literal::I32(v) => v as u32,
        naga::Literal::U32(v) => v,
        naga::Literal::Bool(v) => u32::from(v),
        other => bail!("unsupported naga literal {other:?}"),
    })
}

/// Compile a validated `vork-slang` `Program` into compact GPU VM bytecode.
pub fn compile_surface_program(program: &crate::Program, abi: &crate::Abi) -> Result<VmProgram> {
    let parsed = program.parsed_wgsl_source(abi)?;
    let (module, _) = &*parsed;
    let mut compiler = Compiler::new(module);
    compiler.compile_entry(
        &program.surface,
        program.capabilities.lobes,
        program.capabilities.hair,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn cpu_tex_rot(x: u32, k: u32) -> u32 {
        x.rotate_left(k)
    }

    fn cpu_tex_hash(x: u32, y: u32, z: u32) -> u32 {
        let mut a = 0xdeadbeefu32.wrapping_add(13).wrapping_add(x);
        let mut b = 0xdeadbeefu32.wrapping_add(13).wrapping_add(y);
        let mut c = 0xdeadbeefu32.wrapping_add(13).wrapping_add(z);
        c ^= b; c = c.wrapping_sub(cpu_tex_rot(b, 14));
        a ^= c; a = a.wrapping_sub(cpu_tex_rot(c, 11));
        b ^= a; b = b.wrapping_sub(cpu_tex_rot(a, 25));
        c ^= b; c = c.wrapping_sub(cpu_tex_rot(b, 16));
        a ^= c; a = a.wrapping_sub(cpu_tex_rot(c, 4));
        b ^= a; b = b.wrapping_sub(cpu_tex_rot(a, 14));
        c ^= b; c = c.wrapping_sub(cpu_tex_rot(b, 24));
        c
    }

    fn cpu_tex_grad(mut h: u32, p: [f32; 3]) -> f32 {
        h &= 15;
        let u = if h < 8 { p[0] } else { p[1] };
        let v = if h < 4 { p[1] } else if h == 12 || h == 14 { p[0] } else { p[2] };
        (if (h & 1) != 0 { -u } else { u }) + (if (h & 2) != 0 { -v } else { v })
    }

    fn cpu_tex_perlin(p: [f32; 3]) -> f32 {
        let cell = [p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32];
        let f = [p[0] - p[0].floor(), p[1] - p[1].floor(), p[2] - p[2].floor()];
        let fade = |v: f32| v * v * v * (v * (v * 6.0 - 15.0) + 10.0);
        let t = [fade(f[0]), fade(f[1]), fade(f[2])];
        let lerp = |a: f32, b: f32, w: f32| a + (b - a) * w;
        let x0 = cell[0] as u32; let x1 = cell[0].wrapping_add(1) as u32;
        let y0 = cell[1] as u32; let y1 = cell[1].wrapping_add(1) as u32;
        let z0 = cell[2] as u32; let z1 = cell[2].wrapping_add(1) as u32;
        let c00 = lerp(
            cpu_tex_grad(cpu_tex_hash(x0, y0, z0), f),
            cpu_tex_grad(cpu_tex_hash(x1, y0, z0), [f[0] - 1.0, f[1], f[2]]),
            t[0],
        );
        let c10 = lerp(
            cpu_tex_grad(cpu_tex_hash(x0, y1, z0), [f[0], f[1] - 1.0, f[2]]),
            cpu_tex_grad(cpu_tex_hash(x1, y1, z0), [f[0] - 1.0, f[1] - 1.0, f[2]]),
            t[0],
        );
        let c0 = lerp(c00, c10, t[1]);
        let c01 = lerp(
            cpu_tex_grad(cpu_tex_hash(x0, y0, z1), [f[0], f[1], f[2] - 1.0]),
            cpu_tex_grad(cpu_tex_hash(x1, y0, z1), [f[0] - 1.0, f[1], f[2] - 1.0]),
            t[0],
        );
        let c11 = lerp(
            cpu_tex_grad(cpu_tex_hash(x0, y1, z1), [f[0], f[1] - 1.0, f[2] - 1.0]),
            cpu_tex_grad(cpu_tex_hash(x1, y1, z1), [f[0] - 1.0, f[1] - 1.0, f[2] - 1.0]),
            t[0],
        );
        let c1 = lerp(c01, c11, t[1]);
        0.982 * lerp(c0, c1, t[2])
    }

    fn cpu_tex_fbm_3d(mut p: [f32; 3], detail: f32, roughness: f32, lacunarity: f32, normalize: bool) -> f32 {
        let detail = detail.clamp(0.0, 15.0);
        let roughness = roughness.max(0.0);
        let whole = detail.floor() as i32;
        let rem = detail - detail.floor();
        let last = whole + i32::from(rem > 0.0);
        let mut sum = 0.0f32;
        let mut amplitude = 1.0f32;
        let mut amplitude_sum = 0.0f32;
        let lerp = |a: f32, b: f32, w: f32| a + (b - a) * w;
        for i in 0..=last {
            let n = cpu_tex_perlin(p);
            if i > whole {
                let next = sum + n * amplitude;
                if normalize {
                    return lerp(0.5 + 0.5 * sum / amplitude_sum, 0.5 + 0.5 * next / (amplitude_sum + amplitude), rem);
                }
                return lerp(sum, next, rem);
            }
            sum += n * amplitude;
            amplitude_sum += amplitude;
            amplitude *= roughness;
            p = [p[0] * lacunarity, p[1] * lacunarity, p[2] * lacunarity];
        }
        if normalize { 0.5 + 0.5 * sum / amplitude_sum } else { sum }
    }

    fn cpu_tex_hash4(p: [i32; 4]) -> u32 {
        cpu_tex_hash(cpu_tex_hash(p[0] as u32, p[1] as u32, p[2] as u32), p[3] as u32, 0)
    }

    fn cpu_tex_perlin_nd(mut p: [f32; 4], dimensions: i32) -> f32 {
        let dimensions = dimensions.clamp(1, 4);
        if dimensions == 3 {
            return cpu_tex_perlin([p[0], p[1], p[2]]);
        }
        for axis in (dimensions as usize)..4 { p[axis] = 0.0; }
        let cell = [p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32, p[3].floor() as i32];
        let f = [p[0] - p[0].floor(), p[1] - p[1].floor(), p[2] - p[2].floor(), p[3] - p[3].floor()];
        let fade = |v: f32| v * v * v * (v * (v * 6.0 - 15.0) + 10.0);
        let t = [fade(f[0]), fade(f[1]), fade(f[2]), fade(f[3])];
        let mut sum = 0.0f32;
        for corner in 0..(1 << dimensions) {
            let delta = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1, (corner >> 3) & 1];
            let h = cpu_tex_hash4([
                cell[0].wrapping_add(delta[0]), cell[1].wrapping_add(delta[1]),
                cell[2].wrapping_add(delta[2]), cell[3].wrapping_add(delta[3]),
            ]);
            let mut weight = 1.0f32;
            let mut gradient = 0.0f32;
            for axis in 0..(dimensions as usize) {
                weight *= if delta[axis] != 0 { t[axis] } else { 1.0 - t[axis] };
                gradient += (if (h & (1u32 << axis)) != 0 { 1.0 } else { -1.0 }) * (f[axis] - delta[axis] as f32);
            }
            sum += gradient * weight;
        }
        sum * (2.0 / dimensions as f32)
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_tex_fractal(mut p: [f32; 4], dimensions: i32, detail: f32, roughness: f32, lacunarity: f32, normalize: bool, ty: i32, offset: f32, gain: f32) -> f32 {
        if dimensions == 3 && ty == 0 {
            return cpu_tex_fbm_3d([p[0], p[1], p[2]], detail, roughness, lacunarity, normalize);
        }
        let detail = detail.clamp(0.0, 15.0);
        let roughness = roughness.max(0.0);
        let mut sum = if ty == 1 { 1.0f32 } else { 0.0f32 };
        let mut amplitude = 1.0f32;
        let mut amplitude_sum = 0.0f32;
        let mut previous = 1.0f32;
        let mut weight = 1.0f32;
        let whole = detail.floor() as i32;
        let rem = detail - detail.floor();
        let lerp = |a: f32, b: f32, w: f32| a + (b - a) * w;
        for i in 0..17 {
            if i > whole + 1 { break; }
            if i == whole + 1 && rem == 0.0 {
                return if ty == 0 && normalize { 0.5 + 0.5 * sum / amplitude_sum } else { sum };
            }
            let n = cpu_tex_perlin_nd(p, dimensions);
            let next = match ty {
                0 => sum + n * amplitude,
                1 => sum * (1.0 + n * amplitude),
                4 => if i == 0 { offset + n } else { sum + (offset + n) * amplitude * sum },
                2 => {
                    let signal = (n + offset) * amplitude;
                    if i == 0 { weight = gain * signal; signal }
                    else { weight = weight.clamp(0.0, 1.0); let r = sum + weight * signal; weight *= gain * signal; r }
                }
                _ => {
                    let mut signal = offset - n.abs();
                    signal *= signal;
                    if i > 0 { signal *= (previous * gain).clamp(0.0, 1.0); }
                    previous = signal;
                    sum + signal * amplitude
                }
            };
            if i == whole + 1 {
                if ty == 0 && normalize {
                    return lerp(0.5 + 0.5 * sum / amplitude_sum, 0.5 + 0.5 * next / (amplitude_sum + amplitude), rem);
                }
                return lerp(sum, next, rem);
            }
            sum = next;
            amplitude_sum += amplitude;
            amplitude *= roughness;
            p = [p[0] * lacunarity, p[1] * lacunarity, p[2] * lacunarity, p[3] * lacunarity];
        }
        sum
    }

    fn cpu_tex_point_random(p: [i32; 4], dimensions: i32) -> [f32; 4] {
        if dimensions == 3 {
            let r = |q: [i32; 3]| (cpu_tex_hash(q[0] as u32, q[1] as u32, q[2] as u32) as f32) / 4294967295.0;
            [
                r([p[0], p[1], p[2]]),
                r([p[1].wrapping_add(19), p[2].wrapping_add(47), p[0].wrapping_add(101)]),
                r([p[2].wrapping_add(73), p[0].wrapping_add(11), p[1].wrapping_add(29)]),
                0.0,
            ]
        } else {
            let r4 = |q: [i32; 4]| (cpu_tex_hash4(q) as f32) / 4294967295.0;
            [
                r4(p),
                r4([p[0].wrapping_add(19), p[1].wrapping_add(47), p[2].wrapping_add(101), p[3].wrapping_add(73)]),
                r4([p[0].wrapping_add(73), p[1].wrapping_add(11), p[2].wrapping_add(29), p[3].wrapping_add(53)]),
                r4([p[0].wrapping_add(31), p[1].wrapping_add(67), p[2].wrapping_add(7), p[3].wrapping_add(97)]),
            ]
        }
    }

    fn cpu_tex_distance_nd(v: [f32; 4], dimensions: i32, metric: i32, exponent: f32) -> f32 {
        let mut sum = 0.0f32;
        let mut hi = 0.0f32;
        for i in 0..(dimensions as usize) {
            let a = v[i].abs();
            hi = hi.max(a);
            sum += match metric { 1 => a, 3 => a.powf(exponent), _ => a * a };
        }
        match metric {
            2 => hi,
            1 => sum,
            3 => sum.powf(1.0 / exponent),
            _ => sum.sqrt(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_tex_voronoi(p: [f32; 4], scale: f32, dimensions: i32, randomness: f32, feature: i32, metric: i32, smoothness: f32, exponent: f32) -> [f32; 9] {
        let cell = [p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32, p[3].floor() as i32];
        let local = [p[0] - p[0].floor(), p[1] - p[1].floor(), p[2] - p[2].floor(), p[3] - p[3].floor()];
        let (mut d1, mut d2) = (1e20f32, 1e20f32);
        let (mut pos1, mut pos2) = ([0.0f32; 4], [0.0f32; 4]);
        let (mut col1, mut col2) = ([0.0f32; 3], [0.0f32; 3]);
        let extent = if feature == 2 { 2 } else { 1 };
        let (ey, ez, ew) = (if dimensions > 1 { extent } else { 0 }, if dimensions > 2 { extent } else { 0 }, if dimensions > 3 { extent } else { 0 });
        let lerp = |a: f32, b: f32, w: f32| a + (b - a) * w;
        for iw in 0..=(2 * ew) {
            for iz in 0..=(2 * ez) {
                for iy in 0..=(2 * ey) {
                    for ix in 0..=(2 * extent) {
                        let offset = [ix - extent, iy - ey, iz - ez, iw - ew];
                        let rnd = cpu_tex_point_random([cell[0] + offset[0], cell[1] + offset[1], cell[2] + offset[2], cell[3] + offset[3]], dimensions);
                        let mut point = [0.0f32; 4];
                        for axis in 0..(dimensions as usize) {
                            point[axis] = offset[axis] as f32 + randomness * rnd[axis];
                        }
                        let diff = [point[0] - local[0], point[1] - local[1], point[2] - local[2], point[3] - local[3]];
                        let d = cpu_tex_distance_nd(diff, dimensions, metric, exponent.max(1e-6));
                        let color = [rnd[0], rnd[1], rnd[2]];
                        if feature == 2 && smoothness > 0.0 {
                            if d1 == 1e20 { d1 = d; pos1 = point; col1 = color; continue; }
                            let t = (0.5 + 0.5 * (d1 - d) / smoothness).clamp(0.0, 1.0);
                            let h = t * t * (3.0 - 2.0 * t);
                            let mut corr = smoothness * h * (1.0 - h);
                            d1 = lerp(d1, d, h) - corr;
                            corr /= 1.0 + 3.0 * smoothness;
                            for k in 0..3 { col1[k] = lerp(col1[k], color[k], h) - corr; }
                            for k in 0..4 { pos1[k] = lerp(pos1[k], point[k], h) - corr; }
                        } else if d < d1 {
                            d2 = d1; pos2 = pos1; col2 = col1;
                            d1 = d; pos1 = point; col1 = color;
                        } else if d < d2 {
                            d2 = d; pos2 = point; col2 = color;
                        }
                    }
                }
            }
        }
        let mut dist = d1;
        let mut col = col1;
        let mut radius = 0.0f32;
        if feature == 1 { dist = d2; col = col2; pos1 = pos2; }
        let position = if scale == 0.0 { [0.0; 4] } else {
            [(pos1[0] + cell[0] as f32) / scale, (pos1[1] + cell[1] as f32) / scale, (pos1[2] + cell[2] as f32) / scale, (pos1[3] + cell[3] as f32) / scale]
        };
        let mut pos_xyz = if dimensions == 1 { [0.0; 3] } else { [position[0], position[1], position[2]] };
        let w_out = if dimensions == 1 { position[0] } else { position[3] };
        if feature == 3 || feature == 4 {
            let (mut edge, mut rad) = (1e20f32, 1e20f32);
            let nearest = [pos1[0].floor() as i32, pos1[1].floor() as i32, pos1[2].floor() as i32, pos1[3].floor() as i32];
            let (ry, rz, rw) = (if dimensions > 1 { 1 } else { 0 }, if dimensions > 2 { 1 } else { 0 }, if dimensions > 3 { 1 } else { 0 });
            for iw in 0..=(2 * rw) {
                for iz in 0..=(2 * rz) {
                    for iy in 0..=(2 * ry) {
                        for x in -1..=1 {
                            let offset = [nearest[0] + x, nearest[1] + iy - ry, nearest[2] + iz - rz, nearest[3] + iw - rw];
                            let rnd = cpu_tex_point_random([cell[0] + offset[0], cell[1] + offset[1], cell[2] + offset[2], cell[3] + offset[3]], dimensions);
                            let mut point = [0.0f32; 4];
                            for axis in 0..(dimensions as usize) {
                                point[axis] = offset[axis] as f32 + randomness * rnd[axis];
                            }
                            let between = [point[0] - pos1[0], point[1] - pos1[1], point[2] - pos1[2], point[3] - pos1[3]];
                            let len = (between[0] * between[0] + between[1] * between[1] + between[2] * between[2] + between[3] * between[3]).sqrt();
                            if len > 1e-4 {
                                rad = rad.min(len * 0.5);
                                let d = ((point[0] + pos1[0]) * 0.5 - local[0]) * (between[0] / len)
                                    + ((point[1] + pos1[1]) * 0.5 - local[1]) * (between[1] / len)
                                    + ((point[2] + pos1[2]) * 0.5 - local[2]) * (between[2] / len)
                                    + ((point[3] + pos1[3]) * 0.5 - local[3]) * (between[3] / len);
                                edge = edge.min(d);
                            }
                        }
                    }
                }
            }
            radius = rad;
            if feature == 3 { dist = edge; }
        }
        let _ = &mut pos_xyz;
        [dist, col[0], col[1], col[2], pos_xyz[0], pos_xyz[1], pos_xyz[2], w_out, radius]
    }

    /// Reference CPU interpreter matching `material_vm.slang` (`vm_eval_surface_status`)
    /// instruction-for-instruction, including explicit `OP_RET` termination and step budget.
    fn eval_cpu_status(
        vm: &VmProgram,
        ctx_words: &[u32],
        input_base: u32,
        lobe: u32,
        u: f32,
        material_words: &[u32],
    ) -> (u32, Vec<u32>, [f32; 2], [f32; 2], usize) {
        let c = vm.context_words as usize;
        let k = vm.closure_words as usize;
        if vm.code.is_empty() {
            return (VM_STATUS_NO_PROGRAM, vec![0u32; k], [1.0, 1.0], [-1.0, 1.0], 0);
        }
        if vm.code.len() < 2 {
            return (VM_STATUS_MALFORMED, vec![0u32; k], [1.0, 1.0], [-1.0, 1.0], 0);
        }
        let code_last_pc = vm.code.len() - 2;
        let total_mem = (vm.mem_words + vm.blend_pool_slots * vm.closure_struct_words) as usize;
        let mut mem = vec![0u32; total_mem.max(VM_MAX_MEM_WORDS as usize)];
        mem[..ctx_words.len()].copy_from_slice(ctx_words);
        mem[c] = input_base;
        mem[c + 1] = lobe;
        mem[c + 2] = u.to_bits();

        let blend_pool_base = vm.mem_words as usize;
        let blend_lobe = lobe;
        let mut blend_u = u.clamp(0.0, 0.99999994);
        let mut blend_rng = u.to_bits() ^ 0x9e3779b9u32;
        let mut blend_leaf_cursor = 0u32;
        let mut blend_free_mask = if vm.blend_pool_slots > 0 {
            (1u32 << vm.blend_pool_slots.min(31)) - 1
        } else {
            0xffffffffu32
        };
        let mut blend_picked = [-1.0f32, 1.0f32];

        let mut pc = 0usize;
        let mut steps = 0usize;
        let mut status = VM_STATUS_STEP_LIMIT;
        for _vm_step in 0..VM_STEP_LIMIT {
            if pc > code_last_pc {
                status = VM_STATUS_MALFORMED;
                break;
            }
            steps += 1;
            let w0 = vm.code[pc];
            let w1 = vm.code[pc + 1];
            pc += 2;
            let op = (w0 & 0xff) as u8;
            let aux = ((w0 >> 8) & 0xff) as usize;
            let dst = ((w0 >> 16) & 0xffff) as usize;
            let a = (w1 & 0xffff) as usize;
            let b = ((w1 >> 16) & 0xffff) as usize;

            match op {
                OP_RET => {
                    status = VM_STATUS_OK;
                    break;
                }
                OP_MOV => {
                    for i in 0..aux {
                        mem[dst + i] = mem[a + i];
                    }
                }
                OP_LOAD_IMM => mem[dst] = w1,
                OP_ZERO => {
                    let n = if aux == 0 { w1 as usize } else { aux };
                    for i in 0..n {
                        mem[dst + i] = 0;
                    }
                }
                OP_LOAD_CONST => {
                    let off = w1 as usize;
                    for i in 0..aux {
                        mem[dst + i] = vm.consts[off + i];
                    }
                }
                OP_LOAD_CONST_IDX => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc];
                    pc += 1;
                    let stride = (w2 & 0xffff) as usize;
                    let limit = ((w2 >> 16) & 0xffff) as usize;
                    let idx = (mem[a] as usize).min(limit.saturating_sub(1));
                    let base = b + idx * stride;
                    for i in 0..aux {
                        mem[dst + i] = vm.consts[base + i];
                    }
                }
                OP_MEM_LOAD_IDX => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc];
                    pc += 1;
                    let stride = (w2 & 0xffff) as usize;
                    let limit = ((w2 >> 16) & 0xffff) as usize;
                    let idx = (mem[a] as usize).min(limit.saturating_sub(1));
                    let base = b + idx * stride;
                    for i in 0..aux {
                        mem[dst + i] = mem[base + i];
                    }
                }
                OP_MEM_STORE_IDX => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc];
                    pc += 1;
                    let stride = (w2 & 0xffff) as usize;
                    let limit = ((w2 >> 16) & 0xffff) as usize;
                    let idx = (mem[a] as usize).min(limit.saturating_sub(1));
                    let base = dst + idx * stride;
                    for i in 0..aux {
                        mem[base + i] = mem[b + i];
                    }
                }
                OP_JMP => pc = w1 as usize,
                OP_JMP_IF_Z => {
                    if mem[dst] == 0 {
                        pc = w1 as usize;
                    }
                }
                OP_JMP_IF_NZ => {
                    if mem[dst] != 0 {
                        pc = w1 as usize;
                    }
                }
                OP_ADD_F => for i in 0..aux { mem[dst + i] = (f32::from_bits(mem[a + i]) + f32::from_bits(mem[b + i])).to_bits(); },
                OP_SUB_F => for i in 0..aux { mem[dst + i] = (f32::from_bits(mem[a + i]) - f32::from_bits(mem[b + i])).to_bits(); },
                OP_MUL_F => for i in 0..aux { mem[dst + i] = (f32::from_bits(mem[a + i]) * f32::from_bits(mem[b + i])).to_bits(); },
                OP_DIV_F => for i in 0..aux { mem[dst + i] = (f32::from_bits(mem[a + i]) / f32::from_bits(mem[b + i])).to_bits(); },
                OP_MOD_F => for i in 0..aux { mem[dst + i] = (f32::from_bits(mem[a + i]) % f32::from_bits(mem[b + i])).to_bits(); },
                OP_MIN_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).min(f32::from_bits(mem[b + i])).to_bits(); },
                OP_MAX_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).max(f32::from_bits(mem[b + i])).to_bits(); },
                OP_POW_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).powf(f32::from_bits(mem[b + i])).to_bits(); },
                OP_NEG_F => for i in 0..aux { mem[dst + i] = (-f32::from_bits(mem[a + i])).to_bits(); },
                OP_ABS_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).abs().to_bits(); },
                OP_SQRT_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).sqrt().to_bits(); },
                OP_RSQRT_F => for i in 0..aux { mem[dst + i] = (1.0 / f32::from_bits(mem[a + i]).sqrt()).to_bits(); },
                OP_FLOOR_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).floor().to_bits(); },
                OP_CEIL_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).ceil().to_bits(); },
                OP_ROUND_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).round_ties_even().to_bits(); },
                OP_TRUNC_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).trunc().to_bits(); },
                OP_FRACT_F => for i in 0..aux { let x = f32::from_bits(mem[a + i]); mem[dst + i] = (x - x.floor()).to_bits(); },
                OP_SIN_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).sin().to_bits(); },
                OP_COS_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).cos().to_bits(); },
                OP_TAN_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).tan().to_bits(); },
                OP_ASIN_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).asin().to_bits(); },
                OP_ACOS_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).acos().to_bits(); },
                OP_ATAN_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).atan().to_bits(); },
                OP_EXP_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).exp().to_bits(); },
                OP_EXP2_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).exp2().to_bits(); },
                OP_LOG_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).ln().to_bits(); },
                OP_LOG2_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).log2().to_bits(); },
                OP_SIGN_F => for i in 0..aux { let x = f32::from_bits(mem[a + i]); mem[dst + i] = (if x > 0. { 1.0f32 } else if x < 0. { -1.0f32 } else { 0.0f32 }).to_bits(); },
                OP_SATURATE_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).clamp(0.0, 1.0).to_bits(); },
                OP_ATAN2_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).atan2(f32::from_bits(mem[b + i])).to_bits(); },
                OP_STEP_F => for i in 0..aux { mem[dst + i] = (if f32::from_bits(mem[b + i]) < f32::from_bits(mem[a + i]) { 0.0f32 } else { 1.0f32 }).to_bits(); },
                OP_FMA_F => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc]; pc += 1;
                    let c_reg = (w2 & 0xffff) as usize;
                    for i in 0..aux {
                        mem[dst + i] = f32::from_bits(mem[a + i]).mul_add(f32::from_bits(mem[b + i]), f32::from_bits(mem[c_reg + i])).to_bits();
                    }
                }
                OP_MIX_F => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc]; pc += 1;
                    let c_reg = (w2 & 0xffff) as usize;
                    for i in 0..aux {
                        let x = f32::from_bits(mem[a + i]);
                        let y = f32::from_bits(mem[b + i]);
                        let t = f32::from_bits(mem[c_reg + i]);
                        mem[dst + i] = (x + (y - x) * t).to_bits();
                    }
                }
                OP_CLAMP_F => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc]; pc += 1;
                    let c_reg = (w2 & 0xffff) as usize;
                    for i in 0..aux {
                        mem[dst + i] = f32::from_bits(mem[a + i]).clamp(f32::from_bits(mem[b + i]), f32::from_bits(mem[c_reg + i])).to_bits();
                    }
                }
                OP_SMOOTHSTEP_F => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc]; pc += 1;
                    let c_reg = (w2 & 0xffff) as usize;
                    for i in 0..aux {
                        let e0 = f32::from_bits(mem[a + i]);
                        let e1 = f32::from_bits(mem[b + i]);
                        let x = f32::from_bits(mem[c_reg + i]);
                        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
                        mem[dst + i] = (t * t * (3.0 - 2.0 * t)).to_bits();
                    }
                }
                OP_SELECT => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc]; pc += 1;
                    let c_reg = (w2 & 0xffff) as usize;
                    let vec_c = (aux & 0x80) != 0;
                    let n = aux & 0x7f;
                    for i in 0..n {
                        let cond = mem[if vec_c { c_reg + i } else { c_reg }] != 0;
                        mem[dst + i] = if cond { mem[a + i] } else { mem[b + i] };
                    }
                }
                OP_DOT_F => {
                    let mut sum = 0.0f32;
                    for i in 0..aux { sum += f32::from_bits(mem[a + i]) * f32::from_bits(mem[b + i]); }
                    mem[dst] = sum.to_bits();
                }
                OP_LENGTH_F => {
                    let mut sum = 0.0f32;
                    for i in 0..aux { let v = f32::from_bits(mem[a + i]); sum += v * v; }
                    mem[dst] = sum.sqrt().to_bits();
                }
                OP_NORM_F => {
                    let mut sum = 0.0f32;
                    for i in 0..aux { let v = f32::from_bits(mem[a + i]); sum += v * v; }
                    let inv = 1.0 / sum.sqrt();
                    for i in 0..aux { mem[dst + i] = (f32::from_bits(mem[a + i]) * inv).to_bits(); }
                }
                OP_CROSS_F => {
                    let ax = f32::from_bits(mem[a]); let ay = f32::from_bits(mem[a + 1]); let az = f32::from_bits(mem[a + 2]);
                    let bx = f32::from_bits(mem[b]); let by = f32::from_bits(mem[b + 1]); let bz = f32::from_bits(mem[b + 2]);
                    mem[dst] = (ay * bz - az * by).to_bits();
                    mem[dst + 1] = (az * bx - ax * bz).to_bits();
                    mem[dst + 2] = (ax * by - ay * bx).to_bits();
                }
                OP_ADD_I => for i in 0..aux { mem[dst + i] = mem[a + i].wrapping_add(mem[b + i]); },
                OP_SUB_I => for i in 0..aux { mem[dst + i] = mem[a + i].wrapping_sub(mem[b + i]); },
                OP_MUL_I => for i in 0..aux { mem[dst + i] = mem[a + i].wrapping_mul(mem[b + i]); },
                OP_DIV_I => for i in 0..aux { let d = mem[b + i] as i32; mem[dst + i] = if d != 0 { (mem[a + i] as i32).wrapping_div(d) as u32 } else { 0 }; },
                OP_DIV_U => for i in 0..aux { let d = mem[b + i]; mem[dst + i] = if d != 0 { mem[a + i] / d } else { 0 }; },
                OP_MOD_I => for i in 0..aux { let d = mem[b + i] as i32; mem[dst + i] = if d != 0 { (mem[a + i] as i32).wrapping_rem(d) as u32 } else { 0 }; },
                OP_MOD_U => for i in 0..aux { let d = mem[b + i]; mem[dst + i] = if d != 0 { mem[a + i] % d } else { 0 }; },
                OP_NEG_I => for i in 0..aux { mem[dst + i] = (mem[a + i] as i32).wrapping_neg() as u32; },
                OP_MIN_I => for i in 0..aux { mem[dst + i] = (mem[a + i] as i32).min(mem[b + i] as i32) as u32; },
                OP_MAX_I => for i in 0..aux { mem[dst + i] = (mem[a + i] as i32).max(mem[b + i] as i32) as u32; },
                OP_MIN_U => for i in 0..aux { mem[dst + i] = mem[a + i].min(mem[b + i]); },
                OP_MAX_U => for i in 0..aux { mem[dst + i] = mem[a + i].max(mem[b + i]); },
                OP_ABS_I => for i in 0..aux { mem[dst + i] = (mem[a + i] as i32).wrapping_abs() as u32; },
                OP_BIT_AND => for i in 0..aux { mem[dst + i] = mem[a + i] & mem[b + i]; },
                OP_BIT_OR => for i in 0..aux { mem[dst + i] = mem[a + i] | mem[b + i]; },
                OP_BIT_XOR => for i in 0..aux { mem[dst + i] = mem[a + i] ^ mem[b + i]; },
                OP_BIT_NOT => for i in 0..aux { mem[dst + i] = !mem[a + i]; },
                OP_SHL => for i in 0..aux { mem[dst + i] = mem[a + i].wrapping_shl(mem[b + i] & 31); },
                OP_SHR_U => for i in 0..aux { mem[dst + i] = mem[a + i].wrapping_shr(mem[b + i] & 31); },
                OP_SHR_I => for i in 0..aux { mem[dst + i] = ((mem[a + i] as i32).wrapping_shr(mem[b + i] & 31)) as u32; },
                OP_EQ_U => for i in 0..aux { mem[dst + i] = u32::from(mem[a + i] == mem[b + i]); },
                OP_NE_U => for i in 0..aux { mem[dst + i] = u32::from(mem[a + i] != mem[b + i]); },
                OP_EQ_F => for i in 0..aux { mem[dst + i] = u32::from(f32::from_bits(mem[a + i]) == f32::from_bits(mem[b + i])); },
                OP_NE_F => for i in 0..aux { mem[dst + i] = u32::from(f32::from_bits(mem[a + i]) != f32::from_bits(mem[b + i])); },
                OP_LT_F => for i in 0..aux { mem[dst + i] = u32::from(f32::from_bits(mem[a + i]) < f32::from_bits(mem[b + i])); },
                OP_LE_F => for i in 0..aux { mem[dst + i] = u32::from(f32::from_bits(mem[a + i]) <= f32::from_bits(mem[b + i])); },
                OP_LT_I => for i in 0..aux { mem[dst + i] = u32::from((mem[a + i] as i32) < (mem[b + i] as i32)); },
                OP_LE_I => for i in 0..aux { mem[dst + i] = u32::from((mem[a + i] as i32) <= (mem[b + i] as i32)); },
                OP_LT_U => for i in 0..aux { mem[dst + i] = u32::from(mem[a + i] < mem[b + i]); },
                OP_LE_U => for i in 0..aux { mem[dst + i] = u32::from(mem[a + i] <= mem[b + i]); },
                OP_LOG_NOT => for i in 0..aux { mem[dst + i] = u32::from(mem[a + i] == 0); },
                OP_F2I => for i in 0..aux { mem[dst + i] = (f32::from_bits(mem[a + i]) as i32) as u32; },
                OP_F2U => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]) as u32; },
                OP_I2F => for i in 0..aux { mem[dst + i] = ((mem[a + i] as i32) as f32).to_bits(); },
                OP_U2F => for i in 0..aux { mem[dst + i] = (mem[a + i] as f32).to_bits(); },
                OP_ISNAN_F => for i in 0..aux { mem[dst + i] = u32::from(f32::from_bits(mem[a + i]).is_nan()); },
                OP_ISINF_F => for i in 0..aux { mem[dst + i] = u32::from(f32::from_bits(mem[a + i]).is_infinite()); },
                OP_ALL_B => { mem[dst] = u32::from((0..aux).all(|i| mem[a + i] != 0)); }
                OP_ANY_B => { mem[dst] = u32::from((0..aux).any(|i| mem[a + i] != 0)); }
                OP_INPUT_WORD => {
                    let idx = mem[a] as usize;
                    mem[dst] = material_words.get(idx).copied().unwrap_or(0);
                }
                OP_SAMPLE_TEX => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    pc += 1;
                    for i in 0..4 { mem[dst + i] = 0.5f32.to_bits(); }
                }
                OP_COORD_XFORM => {
                    for i in 0..3 { mem[dst + i] = mem[b + i]; }
                }
                OP_ATTR_PROBE => {
                    for i in 0..4 { mem[dst + i] = 0; }
                }
                OP_BLEND_OVERFLOW => {}
                OP_SINH_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).sinh().to_bits(); },
                OP_COSH_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).cosh().to_bits(); },
                OP_TANH_F => for i in 0..aux { mem[dst + i] = f32::from_bits(mem[a + i]).tanh().to_bits(); },
                OP_CLAMP_I => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let c_reg = (vm.code[pc] & 0xffff) as usize; pc += 1;
                    for i in 0..aux { mem[dst + i] = (mem[a + i] as i32).clamp(mem[b + i] as i32, mem[c_reg + i] as i32) as u32; }
                }
                OP_CLAMP_U => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let c_reg = (vm.code[pc] & 0xffff) as usize; pc += 1;
                    for i in 0..aux { mem[dst + i] = mem[a + i].clamp(mem[b + i], mem[c_reg + i]); }
                }
                OP_SIGN_I => for i in 0..aux { let x = mem[a + i] as i32; mem[dst + i] = (i32::from(x > 0) - i32::from(x < 0)) as u32; },
                OP_LDEXP_F => for i in 0..aux { mem[dst + i] = (f32::from_bits(mem[a + i]) * 2.0f32.powi(mem[b + i] as i32)).to_bits(); },
                OP_COUNTBITS => for i in 0..aux { mem[dst + i] = mem[a + i].count_ones(); },
                OP_REVERSEBITS => for i in 0..aux { mem[dst + i] = mem[a + i].reverse_bits(); },
                OP_FIRSTBITLOW => for i in 0..aux { mem[dst + i] = if mem[a + i] == 0 { u32::MAX } else { mem[a + i].trailing_zeros() }; },
                OP_FIRSTBITHIGH => for i in 0..aux { mem[dst + i] = if mem[a + i] == 0 { u32::MAX } else { 31 - mem[a + i].leading_zeros() }; },
                OP_BLEND_LEAF => {
                    assert!(
                        blend_free_mask != 0,
                        "blend closure pool exhausted in CPU test VM (pool_slots={}, mem_words={}, pc={}, steps={})",
                        vm.blend_pool_slots, vm.mem_words, pc, steps
                    );
                    let slot = blend_free_mask.trailing_zeros();
                    blend_free_mask &= !(1u32 << slot);
                    let pbase = blend_pool_base + (slot as usize) * aux;
                    for i in 0..aux {
                        mem[pbase + i] = mem[a + i];
                    }
                    let op = if b == 0xffff {
                        1.0f32
                    } else {
                        f32::from_bits(mem[a + b]).clamp(0.0, 1.0)
                    };
                    mem[dst] = 1;
                    mem[dst + 1] = blend_leaf_cursor;
                    blend_leaf_cursor += 1;
                    mem[dst + 2] = op.to_bits();
                    mem[dst + 3] = (1.0 - op).to_bits();
                    mem[dst + 4] = 0;
                    mem[dst + 5] = op.to_bits();
                    mem[dst + 6] = 1;
                    mem[dst + 7] = slot;
                }
                OP_BLEND_SUM => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc];
                    pc += 1;
                    let rc = (w2 & 0xffff) as usize;
                    let rd = ((w2 >> 16) & 0xffff) as usize;
                    let mode = (aux >> 2) & 3;
                    let (wa, wb) = if mode == 2 {
                        (1.0f32, 1.0f32)
                    } else if mode == 1 {
                        let f = f32::from_bits(mem[rc]).clamp(0.0, 1.0);
                        (1.0 - f, f)
                    } else {
                        (f32::from_bits(mem[rc]), f32::from_bits(mem[rd]))
                    };
                    let a_count = mem[a];
                    let a_first = mem[a + 1];
                    let a_energy = f32::from_bits(mem[a + 2]);
                    let a_transp = f32::from_bits(mem[a + 3]);
                    let a_picked = mem[a + 4];
                    let a_penergy = f32::from_bits(mem[a + 5]);
                    let a_only = mem[a + 6];
                    let a_slot = mem[a + 7];

                    let b_count = mem[b];
                    let b_energy = f32::from_bits(mem[b + 2]);
                    let b_transp = f32::from_bits(mem[b + 3]);
                    let b_picked = mem[b + 4];
                    let b_penergy = f32::from_bits(mem[b + 5]);
                    let b_only = mem[b + 6];
                    let b_slot = mem[b + 7];

                    let ea = a_energy * wa;
                    let eb = b_energy * wb;
                    let total = ea + eb;
                    let random_pick = blend_lobe == u32::MAX;
                    let left = if random_pick {
                        let left = eb <= 0.0 || (ea > 0.0 && blend_u * total < ea);
                        if ea > 0.0 && eb > 0.0 {
                            let p = ea / total;
                            if p > 1.0e-4 && p < 1.0 - 1.0e-4 {
                                blend_u = if left { blend_u / p } else { (blend_u - p) / (1.0 - p) };
                            } else {
                                blend_rng = blend_rng.wrapping_mul(747796405).wrapping_add(2891336453);
                                let shift = (blend_rng >> 28) + 4;
                                let w = ((blend_rng >> shift) ^ blend_rng).wrapping_mul(277803737);
                                blend_u = (((w >> 22) ^ w) as f32) * (1.0 / 4294967296.0);
                            }
                            blend_u = blend_u.clamp(0.0, 0.99999994);
                        }
                        left
                    } else {
                        blend_lobe < a_first + a_count
                    };
                    mem[dst] = a_count + b_count;
                    mem[dst + 1] = a_first;
                    mem[dst + 2] = total.to_bits();
                    mem[dst + 3] = (a_transp * wa + b_transp * wb).to_bits();
                    mem[dst + 4] = if left { a_picked } else { a_count + b_picked };
                    mem[dst + 5] = (if left { a_penergy * wa } else { b_penergy * wb }).to_bits();
                    mem[dst + 6] = if ea > 0.0 && eb > 0.0 { 0 } else if left { a_only } else { b_only };
                    mem[dst + 7] = if left { a_slot } else { b_slot };
                    if a_slot != b_slot {
                        if left && (aux & 2) != 0 && b_slot < 32 {
                            blend_free_mask |= 1u32 << b_slot;
                        }
                        if !left && (aux & 1) != 0 && a_slot < 32 {
                            blend_free_mask |= 1u32 << a_slot;
                        }
                    }
                }
                OP_BLEND_FINISH => {
                    if pc >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc];
                    pc += 1;
                    let rc = (w2 & 0xffff) as usize;
                    let rd = ((w2 >> 16) & 0xffff) as usize;
                    let count = mem[a];
                    let energy = f32::from_bits(mem[a + 2]);
                    let transp = f32::from_bits(mem[a + 3]);
                    let picked_leaf = mem[a + 4];
                    let picked_energy = f32::from_bits(mem[a + 5]);
                    let only_leaf = mem[a + 6];
                    let slot = mem[a + 7];
                    let random_leaf = blend_lobe == u32::MAX;
                    let root_opacity = 1.0 - transp.min(1.0);
                    let p_energy = if !random_leaf && blend_lobe >= count { 0.0 } else { picked_energy };
                    let weight = if root_opacity > 0.0 {
                        (if random_leaf { energy } else { p_energy }) / root_opacity
                    } else {
                        0.0
                    };
                    mem[b] = weight.to_bits();
                    mem[rc] = count;
                    let p_weight = if root_opacity > 0.0 { picked_energy / root_opacity } else { 0.0 };
                    blend_picked = [
                        if !random_leaf || only_leaf != 0 { -1.0 } else { picked_leaf as f32 },
                        p_weight,
                    ];
                    let pbase = blend_pool_base + (slot as usize) * aux;
                    for i in 0..aux {
                        mem[dst + i] = mem[pbase + i];
                    }
                    if rd != 0xffff {
                        mem[dst + rd] = root_opacity.to_bits();
                    }
                    if slot < 32 {
                        blend_free_mask |= 1u32 << slot;
                    }
                }
                OP_PERLIN_3D => {
                    let p = [f32::from_bits(mem[a]), f32::from_bits(mem[a + 1]), f32::from_bits(mem[a + 2])];
                    mem[dst] = cpu_tex_perlin(p).to_bits();
                }
                OP_FBM_3D => {
                    if pc + 1 >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc];
                    let w3 = vm.code[pc + 1];
                    pc += 2;
                    let rc = (w2 & 0xffff) as usize;
                    let rd = ((w2 >> 16) & 0xffff) as usize;
                    let re = (w3 & 0xffff) as usize;
                    let p = [f32::from_bits(mem[a]), f32::from_bits(mem[a + 1]), f32::from_bits(mem[a + 2])];
                    let detail = f32::from_bits(mem[b]);
                    let roughness = f32::from_bits(mem[rc]);
                    let lacunarity = f32::from_bits(mem[rd]);
                    let normalize = mem[re] != 0;
                    mem[dst] = cpu_tex_fbm_3d(p, detail, roughness, lacunarity, normalize).to_bits();
                }
                OP_VORONOI => {
                    if pc + 2 >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc];
                    let w3 = vm.code[pc + 1];
                    let w4 = vm.code[pc + 2];
                    pc += 3;
                    let rc = (w2 & 0xffff) as usize;
                    let rd = ((w2 >> 16) & 0xffff) as usize;
                    let re = (w3 & 0xffff) as usize;
                    let rf = ((w3 >> 16) & 0xffff) as usize;
                    let rg = (w4 & 0xffff) as usize;
                    let rh = ((w4 >> 16) & 0xffff) as usize;
                    let p = [f32::from_bits(mem[a]), f32::from_bits(mem[a + 1]), f32::from_bits(mem[a + 2]), f32::from_bits(mem[a + 3])];
                    let res = cpu_tex_voronoi(
                        p, f32::from_bits(mem[b]), mem[rc] as i32, f32::from_bits(mem[rd]),
                        mem[re] as i32, mem[rf] as i32, f32::from_bits(mem[rg]), f32::from_bits(mem[rh]),
                    );
                    for i in 0..9 { mem[dst + i] = res[i].to_bits(); }
                }
                OP_FRACTAL => {
                    if pc + 3 >= vm.code.len() { status = VM_STATUS_MALFORMED; break; }
                    let w2 = vm.code[pc];
                    let w3 = vm.code[pc + 1];
                    let w4 = vm.code[pc + 2];
                    let w5 = vm.code[pc + 3];
                    pc += 4;
                    let rc = (w2 & 0xffff) as usize;
                    let rd = ((w2 >> 16) & 0xffff) as usize;
                    let re = (w3 & 0xffff) as usize;
                    let rf = ((w3 >> 16) & 0xffff) as usize;
                    let rg = (w4 & 0xffff) as usize;
                    let rh = ((w4 >> 16) & 0xffff) as usize;
                    let ri = (w5 & 0xffff) as usize;
                    let p = [f32::from_bits(mem[a]), f32::from_bits(mem[a + 1]), f32::from_bits(mem[a + 2]), f32::from_bits(mem[a + 3])];
                    mem[dst] = cpu_tex_fractal(
                        p, mem[b] as i32, f32::from_bits(mem[rc]), f32::from_bits(mem[rd]),
                        f32::from_bits(mem[re]), mem[rf] != 0, mem[rg] as i32,
                        f32::from_bits(mem[rh]), f32::from_bits(mem[ri]),
                    ).to_bits();
                }
                _ => {
                    status = VM_STATUS_MALFORMED;
                    break;
                }
            }
        }
        if status != VM_STATUS_OK {
            return (status, vec![0u32; k], [1.0, 1.0], [-1.0, 1.0], steps);
        }
        let r = mem[c + 3..c + 3 + k].to_vec();
        let lobes = if (vm.flags & VM_FLAG_LOBES) != 0 {
            [f32::from_bits(mem[c + 3 + k]), f32::from_bits(mem[c + 3 + k + 1])]
        } else {
            [1.0, 1.0]
        };
        (VM_STATUS_OK, r, lobes, blend_picked, steps)
    }

    fn eval_cpu_full(
        vm: &VmProgram,
        ctx_words: &[u32],
        input_base: u32,
        lobe: u32,
        u: f32,
        material_words: &[u32],
    ) -> (Vec<u32>, [f32; 2], [f32; 2], usize) {
        let (status, r, lobes, picked, steps) = eval_cpu_status(vm, ctx_words, input_base, lobe, u, material_words);
        assert_eq!(status, VM_STATUS_OK, "expected VM_STATUS_OK, got {status} after {steps} steps");
        (r, lobes, picked, steps)
    }

    fn eval_cpu(
        vm: &VmProgram,
        ctx_words: &[u32],
        input_base: u32,
        lobe: u32,
        u: f32,
        material_words: &[u32],
    ) -> (Vec<u32>, [f32; 2], usize) {
        let (r, lobes, _picked, steps) = eval_cpu_full(vm, ctx_words, input_base, lobe, u, material_words);
        (r, lobes, steps)
    }

    fn abi_for_test() -> crate::Abi {
        crate::Abi {
            aov_count: 0,
            context: crate::Abi::spec_context(),
            closure: crate::openpbr_fields(),
        }
    }

    fn closure_field_word(abi: &crate::Abi, name: &str) -> usize {
        let mut off = 0usize;
        for f in &abi.closure {
            if f.name == name {
                return off;
            }
            off += f.ty.words();
        }
        panic!("missing closure field {name}");
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn vm_blend_intrinsics_match_pick_replay_semantics() -> Result<()> {
        let compiler = crate::Compiler::discover();
        let abi = abi_for_test();
        let base_color_off = closure_field_word(&abi, "base_color");
        let opacity_off = closure_field_word(&abi, "geometry_opacity");

        // 1. Two-lobe Blend with partial opacity: verify random pick, explicit lobes, OOB lobe, picked_leaf, root_opacity.
        let src = r#"
import vork;
struct Inputs {};
Blend surface(ShadingContext ctx, Inputs inputs) {
    Closure a = {}; a.base_color = float3(1., 0., 0.); a.geometry_opacity = 0.4;
    Closure b = {}; b.base_color = float3(0., 1., 0.); b.geometry_opacity = 0.8;
    return blend(a, b, 0.5);
}
"#;
        let prog = compiler.compile_surface(&abi, src, Path::new("blend2.slang"), "b2")?;
        let vm = compile_surface_program(&prog, &abi)?;
        assert!(vm.blend_pool_slots > 0 && vm.blend_pool_slots <= 2, "expected <=2 blend pool slots, got {}", vm.blend_pool_slots);
        assert!(vm.mem_words + vm.blend_pool_slots * vm.closure_struct_words <= VM_MAX_MEM_WORDS);
        let ctx = vec![0u32; vm.context_words as usize];

        // ea = 0.5 * 0.4 = 0.2, eb = 0.5 * 0.8 = 0.4, total = 0.6
        // transp = 0.5 * 0.6 + 0.5 * 0.2 = 0.4 -> root_opacity = 0.6 -> random weight = 0.6 / 0.6 = 1.0
        let (r0, lobes0, picked0, _) = eval_cpu_full(&vm, &ctx, 0, u32::MAX, 0.1, &[]);
        assert!((f32::from_bits(r0[base_color_off]) - 1.0).abs() < 1e-5);
        assert!((f32::from_bits(r0[opacity_off]) - 0.6).abs() < 1e-5);
        assert!((lobes0[0] - 1.0).abs() < 1e-5);
        assert_eq!(lobes0[1], 2.0);
        assert_eq!(picked0[0], 0.0);
        assert!((picked0[1] - (0.2 / 0.6)).abs() < 1e-5);

        let (r1, lobes1, picked1, _) = eval_cpu_full(&vm, &ctx, 0, u32::MAX, 0.9, &[]);
        assert!((f32::from_bits(r1[base_color_off + 1]) - 1.0).abs() < 1e-5);
        assert!((f32::from_bits(r1[opacity_off]) - 0.6).abs() < 1e-5);
        assert!((lobes1[0] - 1.0).abs() < 1e-5);
        assert_eq!(picked1[0], 1.0);
        assert!((picked1[1] - (0.4 / 0.6)).abs() < 1e-5);

        // Explicit lobe 0 -> weight = 0.2 / 0.6, explicit lobe 1 -> 0.4 / 0.6, OOB lobe 5 -> 0.0
        let (re0, le0, pe0, _) = eval_cpu_full(&vm, &ctx, 0, 0, 0.5, &[]);
        assert!((f32::from_bits(re0[base_color_off]) - 1.0).abs() < 1e-5);
        assert!((le0[0] - (0.2 / 0.6)).abs() < 1e-5);
        assert_eq!(pe0[0], -1.0);

        let (re1, le1, _, _) = eval_cpu_full(&vm, &ctx, 0, 1, 0.5, &[]);
        assert!((f32::from_bits(re1[base_color_off + 1]) - 1.0).abs() < 1e-5);
        assert!((le1[0] - (0.4 / 0.6)).abs() < 1e-5);

        let (_, loob, _, _) = eval_cpu_full(&vm, &ctx, 0, 5, 0.5, &[]);
        assert_eq!(loob[0], 0.0);

        // 2. DAG reuse (`let x = blend(a); blend(blend(x, b, 0.5), x, 0.5)`) must never use-after-free `x`.
        let dag_src = r#"
import vork;
struct Inputs {};
Blend surface(ShadingContext ctx, Inputs inputs) {
    Closure a = {}; a.base_color = float3(0.25, 0.5, 0.75);
    Closure b = {}; b.base_color = float3(0.9, 0.1, 0.2);
    Blend x = blend(a);
    Blend y = blend(x, b, 0.5);
    return add(y, x);
}
"#;
        let dag_prog = compiler.compile_surface(&abi, dag_src, Path::new("dag.slang"), "dag")?;
        let dag_vm = compile_surface_program(&dag_prog, &abi)?;
        let (rd, ld, _, _) = eval_cpu_full(&dag_vm, &ctx, 0, 2, 0.5, &[]);
        assert_eq!(ld[1], 3.0);
        assert!((f32::from_bits(rd[base_color_off]) - 0.25).abs() < 1e-5);
        assert!((f32::from_bits(rd[base_color_off + 1]) - 0.5).abs() < 1e-5);
        assert!((f32::from_bits(rd[base_color_off + 2]) - 0.75).abs() < 1e-5);
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn compiles_real_authored_corpus_to_vm_bytecode() -> Result<()> {
        let compiler = crate::Compiler::discover();
        let abi = crate::Abi {
            aov_count: 0,
            context: crate::Abi::spec_context(),
            closure: crate::openpbr_fields(),
        };
        let dirs = [
            "scenes/agent-bench/night-terminal",
            "scenes/agent-bench/glassworks",
            "scenes/agent-bench/courier",
            "scenes/agent-bench/tea-tray",
            "bench/cold-corpus/authored/cycles/classroom",
            "bench/cold-corpus/authored/cycles/fishy",
        ];
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let mut all_files = Vec::new();
        for rel in dirs {
            let dir = root.join(rel);
            if !dir.is_dir() { continue; }
            let mut files: Vec<_> = std::fs::read_dir(&dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("slang"))
                .collect();
            files.sort();
            for file in files {
                let src = std::fs::read_to_string(&file)?;
                if src.contains("surface(") {
                    all_files.push((file, src));
                }
            }
        }
        let total = all_files.len();
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let results = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| loop {
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= total { break; }
                    let (file, src) = &all_files[i];
                    let t0 = std::time::Instant::now();
                    let prog = match compiler.compile_surface(&abi, src, file, &format!("vm{i}")) {
                        Ok(p) => p,
                        Err(e) => {
                            eprintln!("SKIP compile_surface {}: {e:#}", file.display());
                            continue;
                        }
                    };
                    let slang_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let t1 = std::time::Instant::now();
                    match compile_surface_program(&prog, &abi) {
                        Ok(vm) => {
                            let vm_ms = t1.elapsed().as_secs_f64() * 1000.0;
                            let ctx = vec![0u32; vm.context_words as usize];
                            let words = vec![0u32; 64];
                            let (_r, _lobes, steps) = std::panic::catch_unwind(|| eval_cpu(&vm, &ctx, 0, u32::MAX, 0.37, &words))
                                .unwrap_or_else(|e| panic!("eval_cpu panicked on {} (pool_slots={}, mem_words={}): {:?}", file.display(), vm.blend_pool_slots, vm.mem_words, e));
                            assert!(steps > 0 && steps < 100_000, "{} took {steps} steps", file.display());
                            results.lock().unwrap().push((true, vm.mem_words + vm.blend_pool_slots * vm.closure_struct_words, vm.code.len(), vm.consts.len(), steps, slang_ms, vm_ms));
                        }
                        Err(e) => {
                            eprintln!("FAIL VM {}: {e:#}", file.display());
                            results.lock().unwrap().push((false, 0, 0, 0, 0, slang_ms, 0.0));
                        }
                    }
                });
            }
        });
        let results = results.into_inner().unwrap();
        let ok = results.iter().filter(|r| r.0).count();
        let max_mem = results.iter().map(|r| r.1).max().unwrap_or(0);
        let max_code = results.iter().map(|r| r.2).max().unwrap_or(0);
        let max_consts = results.iter().map(|r| r.3).max().unwrap_or(0);
        let max_steps = results.iter().map(|r| r.4).max().unwrap_or(0);
        let slang_ms_sum: f64 = results.iter().map(|r| r.5).sum();
        let vm_lower_ms_sum: f64 = results.iter().map(|r| r.6).sum();
        eprintln!(
            "VM CORPUS AUDIT: {ok}/{total} compiled & executed! peak mem_words={max_mem}, max code_words={max_code}, max const_words={max_consts}, max steps={max_steps}, avg_slang={:.1}ms, avg_vm_lower={:.2}ms",
            slang_ms_sum / (ok.max(1) as f64),
            vm_lower_ms_sum / (ok.max(1) as f64),
        );
        assert_eq!(ok, total, "every authored surface material in corpus should compile to VM bytecode");
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn vm_loops_color_ramp_curve_segments_and_switch_continue() -> Result<()> {
        let compiler = crate::Compiler::discover();
        let abi = abi_for_test();
        let base_color_off = closure_field_word(&abi, "base_color");

        // 1. color_ramp with 4 stops + Linear/Constant/Ease/Cardinal/B_Spline + HSV
        let ramp_src = r#"
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    RampStop stops[4] = {
        {0.0, float4(0.1, 0.2, 0.3, 1.0)},
        {0.3, float4(0.4, 0.5, 0.6, 1.0)},
        {0.7, float4(0.8, 0.7, 0.6, 1.0)},
        {1.0, float4(1.0, 0.9, 0.8, 1.0)},
    };
    float x = ctx.TEXCOORD_0.x;
    float4 c = color_ramp(x, stops, RampInterpolation::Linear, RampColorMode::RGB, HueInterpolation::Near);
    Closure out_c = {};
    out_c.base_color = c.rgb;
    return out_c;
}
"#;
        let ramp_prog = compiler.compile_surface(&abi, ramp_src, Path::new("ramp.slang"), "ramp")?;
        let ramp_vm = compile_surface_program(&ramp_prog, &abi)?;
        let uv_off = {
            let mut off = 0usize;
            for f in &abi.context {
                if f.name == "TEXCOORD_0" { break; }
                off += f.ty.words();
            }
            off
        };
        for &(x, exp_r, exp_g, exp_b) in &[
            (0.0f32, 0.1f32, 0.2f32, 0.3f32),
            (0.15, 0.25, 0.35, 0.45),
            (0.5, 0.6, 0.6, 0.6),
            (0.85, 0.9, 0.8, 0.7),
            (1.0, 1.0, 0.9, 0.8),
        ] {
            let mut ctx = vec![0u32; ramp_vm.context_words as usize];
            ctx[uv_off] = x.to_bits();
            let (r, _, steps) = eval_cpu(&ramp_vm, &ctx, 0, u32::MAX, 0.5, &[]);
            assert!(steps < 5000, "color_ramp(x={x}) took {steps} steps (infinite loop?)");
            let got = [f32::from_bits(r[base_color_off]), f32::from_bits(r[base_color_off + 1]), f32::from_bits(r[base_color_off + 2])];
            assert!(
                (got[0] - exp_r).abs() < 1e-4 && (got[1] - exp_g).abs() < 1e-4 && (got[2] - exp_b).abs() < 1e-4,
                "color_ramp(x={x}) mismatch: got {got:?}, expected [{exp_r}, {exp_g}, {exp_b}] (steps={steps})"
            );
        }

        // 2. curve_segments with a 32-segment FloatGrid in material_words (exercises count > 16 guess + binary search loop)
        let curve_src = r#"
import vork;
import blender.color;
struct Inputs { FloatGrid curve; };
Closure surface(ShadingContext ctx, Inputs inputs) {
    float y = curve_segments(inputs.curve, ctx.TEXCOORD_0.x);
    Closure out_c = {};
    out_c.base_color = float3(y, y, y);
    return out_c;
}
"#;
        let curve_prog = compiler.compile_surface(&abi, curve_src, Path::new("curve.slang"), "curve")?;
        let curve_vm = compile_surface_program(&curve_prog, &abi)?;
        // material_words: word 0 is the `supplied` bitmask (1 = field 0 supplied), word 1 is FloatGrid slot (= 4),
        // and at word 4 is the header [0xffffffff, 4, 32, 1, 0, 0] + 32 segments.
        let mut mwords = vec![0u32; 4 + 6 + 32 * 4];
        mwords[0] = 1; // supplied mask: bit 0 = curve
        mwords[1] = 4; // inputs.curve slot
        let base = 4;
        mwords[base] = 0xffffffff;
        mwords[base + 1] = 4;
        mwords[base + 2] = 32;
        mwords[base + 3] = 1;
        for s in 0..32usize {
            let x0 = (s as f32) / 32.0;
            let x1 = ((s + 1) as f32) / 32.0;
            let inv = 1.0 / (x1 - x0);
            let y0 = x0 * x0;
            let y1 = x1 * x1;
            let at = base + 6 + 4 * s;
            mwords[at] = x0.to_bits();
            mwords[at + 1] = inv.to_bits();
            mwords[at + 2] = y0.to_bits();
            mwords[at + 3] = y1.to_bits();
        }
        for &x in &[0.0f32, 0.05, 0.25, 0.5, 0.73, 0.99] {
            let mut ctx = vec![0u32; curve_vm.context_words as usize];
            ctx[uv_off] = x.to_bits();
            let (r, _, steps) = eval_cpu(&curve_vm, &ctx, 0, u32::MAX, 0.5, &mwords);
            assert!(steps < 5000, "curve_segments(x={x}) took {steps} steps (infinite loop?)");
            let got = f32::from_bits(r[base_color_off]);
            let s = ((x * 32.0).floor() as usize).min(31);
            let x0 = (s as f32) / 32.0;
            let x1 = ((s + 1) as f32) / 32.0;
            let t = (x - x0) / (x1 - x0);
            let exp = (x0 * x0) + ((x1 * x1) - (x0 * x0)) * t;
            assert!((got - exp).abs() < 1e-4, "curve_segments(x={x}) mismatch: got {got}, exp {exp} (steps={steps})");
        }

        // 3. switch inside loop with continue
        let sw_src = r#"
import vork;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float acc = 0.0;
    int n = int(ctx.TEXCOORD_0.x);
    [loop] for (int i = 0; i < n; i++) {
        switch (i & 3) {
            case 1: continue;
            case 2: acc += 10.0; break;
            default: acc += 1.0; break;
        }
        acc += 0.5;
    }
    Closure out_c = {};
    out_c.base_color = float3(acc, 0.0, 0.0);
    return out_c;
}
"#;
        let sw_prog = compiler.compile_surface(&abi, sw_src, Path::new("swloop.slang"), "swloop")?;
        let sw_vm = compile_surface_program(&sw_prog, &abi)?;
        let mut ctx = vec![0u32; sw_vm.context_words as usize];
        ctx[uv_off] = 6.0f32.to_bits(); // i = 0(+1.5), 1(cont), 2(+10.5), 3(+1.5), 4(+1.5), 5(cont) -> 15.0
        let (r, _, steps) = eval_cpu(&sw_vm, &ctx, 0, u32::MAX, 0.5, &[]);
        assert!(steps < 5000, "switch-in-loop took {steps} steps (infinite loop?)");
        let got = f32::from_bits(r[base_color_off]);
        assert!((got - 15.0).abs() < 1e-4, "switch-in-loop got {got}, expected 15.0 (steps={steps})");
        Ok(())
    }

    fn enc_w0(op: u8, aux: u8, dst: u16) -> u32 {
        u32::from(op) | (u32::from(aux) << 8) | (u32::from(dst) << 16)
    }

    fn enc_w1(ra: u16, rb: u16) -> u32 {
        u32::from(ra) | (u32::from(rb) << 16)
    }

    #[test]
    fn vm_step_limit_termination_and_malformed_bytecode() {
        // Synthetic data-dependent loop with adjustable 1-step NOP padding (`MOV r22, r22`)
        // so we can hit `OP_RET` on the exact last permitted instruction (`VM_STEP_LIMIT`)
        // and exhaust on `VM_STEP_LIMIT + 1`.
        // Layout: C=4 words, input_base=4, lobe=5, u=6, r[0..4]=7..11, lobes=11..13,
        //         counter=20, const_one=21, pad_counter=22, blend_handle=32..40.
        let mut code = Vec::new();
        let mut emit = |w0: u32, w1: u32| {
            code.push(w0);
            code.push(w1);
        };
        // Pre-loop partial assignment to r[0] and lobes to prove exhaustion never leaks them:
        // 0: LOAD_IMM mem[7] = 0.25f
        emit(enc_w0(OP_LOAD_IMM, 1, 7), 0.25f32.to_bits());
        // 2: LOAD_IMM mem[11] = 0.5f (lobes.x)
        emit(enc_w0(OP_LOAD_IMM, 1, 11), 0.5f32.to_bits());
        // 4: LOAD_IMM mem[12] = 2.0f (lobes.y)
        emit(enc_w0(OP_LOAD_IMM, 1, 12), 2.0f32.to_bits());
        // 6: MOV mem[20] = mem[0] (loop trip count N)
        emit(enc_w0(OP_MOV, 1, 20), enc_w1(0, 0));
        // 8: MOV mem[22] = mem[1] (extra 1-step padding count P, 0..=2)
        emit(enc_w0(OP_MOV, 1, 22), enc_w1(1, 0));
        // 10: LOAD_IMM mem[21] = 1u
        emit(enc_w0(OP_LOAD_IMM, 1, 21), 1);
        // Loop A (3 instructions per iteration):
        // 12: JMP_IF_Z mem[20] -> 18
        emit(enc_w0(OP_JMP_IF_Z, 0, 20), 18);
        // 14: SUB_I mem[20] = mem[20] - mem[21]
        emit(enc_w0(OP_SUB_I, 1, 20), enc_w1(20, 21));
        // 16: JMP -> 12
        emit(enc_w0(OP_JMP, 0, 0), 12);
        // Padding branch (1 extra step per P via straight-line jumps):
        // 18: JMP_IF_Z mem[22] -> 24  (if P == 0: +1 step)
        emit(enc_w0(OP_JMP_IF_Z, 0, 22), 24);
        // 20: SUB_I mem[22] = mem[22] - mem[21] (+1 step)
        emit(enc_w0(OP_SUB_I, 1, 22), enc_w1(22, 21));
        // 22: JMP_IF_NZ mem[22] -> 20 (each extra P adds +2 steps)
        emit(enc_w0(OP_JMP_IF_NZ, 0, 22), 20);
        // 24: LOAD_IMM mem[7] = 0.75f (final value after loop)
        emit(enc_w0(OP_LOAD_IMM, 1, 7), 0.75f32.to_bits());
        // 26: OP_RET
        emit(enc_w0(OP_RET, 0, 0), 0);

        // Total steps = 6 (setup) + 3*N + 1 (exit A) + (1 if P==0 else 1 + 2*P) + 1 (final LOAD_IMM) + 1 (RET)
        //             = 10 + 3*N (for P=0), 12 + 3*N (for P=1), 14 + 3*N (for P=2).
        // For VM_STEP_LIMIT = 131072: 131072 % 3 == 2.
        //   P=2, N = (131072 - 14) / 3 = 43686 -> steps = 14 + 3*43686 = 131072 (RET on last permitted step!)
        //   P=0, N = (131073 - 10) / 3 = 43687 -> steps = 10 + 3*43687 = 131071 (1 below limit)
        //   P=1, N = 43687                     -> steps = 12 + 3*43687 = 131073 (1 past limit: exhausts!)
        let vm = VmProgram {
            code,
            consts: Vec::new(),
            mem_words: 32,
            blend_pool_slots: 0,
            closure_struct_words: 0,
            flags: VM_FLAG_LOBES,
            context_words: 4,
            closure_words: 4,
        };
        let n_exact = (VM_STEP_LIMIT - 14) / 3;
        assert_eq!(14 + 3 * n_exact, VM_STEP_LIMIT);
        let n_under = (VM_STEP_LIMIT - 1 - 10) / 3;
        assert_eq!(10 + 3 * n_under, VM_STEP_LIMIT - 1);

        // 1. Well below limit
        let (st, r, lobes, _, steps) = eval_cpu_status(&vm, &[10, 0, 0, 0], 0, u32::MAX, 0.5, &[]);
        assert_eq!(st, VM_STATUS_OK);
        assert_eq!(steps, 40);
        assert_eq!(f32::from_bits(r[0]), 0.75);
        assert_eq!(lobes, [0.5, 2.0]);

        // 2. One step below limit (VM_STEP_LIMIT - 1)
        let (st, r, _, _, steps) = eval_cpu_status(&vm, &[n_under, 0, 0, 0], 0, u32::MAX, 0.5, &[]);
        assert_eq!(st, VM_STATUS_OK);
        assert_eq!(steps, VM_STEP_LIMIT as usize - 1);
        assert_eq!(f32::from_bits(r[0]), 0.75);

        // 3. RET on the exact last permitted instruction (vm_step == VM_STEP_LIMIT - 1)
        let (st, r, lobes, _, steps) = eval_cpu_status(&vm, &[n_exact, 2, 0, 0], 0, u32::MAX, 0.5, &[]);
        assert_eq!(st, VM_STATUS_OK);
        assert_eq!(steps, VM_STEP_LIMIT as usize);
        assert_eq!(f32::from_bits(r[0]), 0.75);
        assert_eq!(lobes, [0.5, 2.0]);

        // 4. One step past limit (RET would be step VM_STEP_LIMIT + 1): must fail and NOT leak 0.25 or lobes!
        let (st, r, lobes, picked, steps) = eval_cpu_status(&vm, &[n_under, 1, 0, 0], 0, u32::MAX, 0.5, &[]);
        assert_eq!(st, VM_STATUS_STEP_LIMIT);
        assert_eq!(steps, VM_STEP_LIMIT as usize);
        assert_eq!(r, vec![0u32; 4], "exhausted VM must not leak partial output registers");
        assert_eq!(lobes, [1.0, 1.0], "exhausted VM must leave default lobes");
        assert_eq!(picked, [-1.0, 1.0], "exhausted VM must leave default picked");

        // 5. Missing OP_RET (falls off end of bytecode) -> VM_STATUS_MALFORMED
        let no_ret = VmProgram { code: vec![enc_w0(OP_LOAD_IMM, 1, 7), 0.75f32.to_bits()], ..vm.clone() };
        let (st, r, _, _, _) = eval_cpu_status(&no_ret, &[0; 4], 0, u32::MAX, 0.5, &[]);
        assert_eq!(st, VM_STATUS_MALFORMED);
        assert_eq!(r, vec![0u32; 4]);

        // 6. Empty code -> VM_STATUS_NO_PROGRAM
        let empty = VmProgram { code: Vec::new(), ..vm.clone() };
        let (st, _, _, _, _) = eval_cpu_status(&empty, &[0; 4], 0, u32::MAX, 0.5, &[]);
        assert_eq!(st, VM_STATUS_NO_PROGRAM);

        // 7. Truncated 1-word code, truncated 3-word op, unknown opcode -> VM_STATUS_MALFORMED
        let trunc1 = VmProgram { code: vec![0], ..vm.clone() };
        assert_eq!(eval_cpu_status(&trunc1, &[0; 4], 0, u32::MAX, 0.5, &[]).0, VM_STATUS_MALFORMED);
        let trunc3 = VmProgram { code: vec![enc_w0(OP_FMA_F, 1, 7), enc_w1(0, 0)], ..vm.clone() };
        assert_eq!(eval_cpu_status(&trunc3, &[0; 4], 0, u32::MAX, 0.5, &[]).0, VM_STATUS_MALFORMED);
        let bad_op = VmProgram { code: vec![enc_w0(250, 0, 0), 0], ..vm };
        assert_eq!(eval_cpu_status(&bad_op, &[0; 4], 0, u32::MAX, 0.5, &[]).0, VM_STATUS_MALFORMED);
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn vm_data_dependent_loop_respects_step_limit() -> Result<()> {
        let compiler = crate::Compiler::discover();
        let abi = abi_for_test();
        let base_color_off = closure_field_word(&abi, "base_color");
        let uv_off = {
            let mut off = 0usize;
            for f in &abi.context {
                if f.name == "TEXCOORD_0" { break; }
                off += f.ty.words();
            }
            off
        };
        let src = r#"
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
        let prog = compiler.compile_surface(&abi, src, Path::new("step_limit.slang"), "steplim")?;
        let vm = compile_surface_program(&prog, &abi)?;
        let run = |n: u32| {
            let mut ctx = vec![0u32; vm.context_words as usize];
            ctx[uv_off] = (n as f32).to_bits();
            eval_cpu_status(&vm, &ctx, 0, u32::MAX, 0.5, &[])
        };

        // Measure per-iteration step stride from two small trip counts.
        let (st0, _, _, _, s0) = run(0);
        let (st1, _, _, _, s1) = run(10);
        assert_eq!(st0, VM_STATUS_OK);
        assert_eq!(st1, VM_STATUS_OK);
        assert!(s1 > s0 && (s1 - s0) % 10 == 0, "expected linear loop step growth, got s0={s0}, s1={s1}");
        let per_iter = (s1 - s0) / 10;
        let max_n = ((VM_STEP_LIMIT as usize) - s0) / per_iter;

        // Just inside the budget -> succeeds with exact final material.
        let (st_ok, r_ok, _, _, steps_ok) = run(max_n as u32);
        assert_eq!(st_ok, VM_STATUS_OK);
        assert!(steps_ok <= VM_STEP_LIMIT as usize);
        assert!((f32::from_bits(r_ok[base_color_off]) - 0.75).abs() < 1e-5);
        assert!((f32::from_bits(r_ok[base_color_off + 1]) - max_n as f32).abs() < 1e-2);

        // One more iteration crosses VM_STEP_LIMIT -> fails with VM_STATUS_STEP_LIMIT and zeroed closure.
        let (st_over, r_over, lobes_over, picked_over, steps_over) = run((max_n + 1) as u32);
        assert_eq!(st_over, VM_STATUS_STEP_LIMIT);
        assert_eq!(steps_over, VM_STEP_LIMIT as usize);
        assert!(r_over.iter().all(|&w| w == 0), "exhausted program must return zeroed registers");
        assert_eq!(lobes_over, [1.0, 1.0]);
        assert_eq!(picked_over, [-1.0, 1.0]);
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn vm_color_ramp_spline_endpoint_continuity() -> Result<()> {
        let compiler = crate::Compiler::discover();
        let abi = abi_for_test();
        let base_color_off = closure_field_word(&abi, "base_color");
        let uv_off = {
            let mut off = 0usize;
            for f in &abi.context {
                if f.name == "TEXCOORD_0" {
                    break;
                }
                off += f.ty.words();
            }
            off
        };

        // Pack 3 independent ramps into base_color.rgb:
        // R: hair_comb 2-stop interior B_Spline [0.4618: 0, 0.9962: 1]
        // G: full-range 2-stop B_Spline [0.0: 0, 1.0: 1] (no jump at 0 or 1)
        // B: 3-stop interior B_Spline [0.2: 0, 0.5: 0.8, 0.8: 0.2]
        let bspline_src = r#"
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float x = ctx.TEXCOORD_0.x;
    RampStop s_hair[2] = { {0.4618, float4(0., 0., 0., 1.)}, {0.9962, float4(1., 1., 1., 1.)} };
    RampStop s_full[2] = { {0.0, float4(0., 0., 0., 1.)}, {1.0, float4(1., 1., 1., 1.)} };
    RampStop s_tri[3] = {
        {0.2, float4(0.0, 0.0, 0.0, 1.0)},
        {0.5, float4(0.8, 0.8, 0.8, 1.0)},
        {0.8, float4(0.2, 0.2, 0.2, 1.0)},
    };
    Closure out_c = {};
    out_c.base_color = float3(
        color_ramp(x, s_hair, RampInterpolation::B_Spline).r,
        color_ramp(x, s_full, RampInterpolation::B_Spline).r,
        color_ramp(x, s_tri, RampInterpolation::B_Spline).r,
    );
    return out_c;
}
"#;
        let bspline_prog = compiler.compile_surface(&abi, bspline_src, Path::new("bspline_ramp.slang"), "bspline")?;
        let bspline_vm = compile_surface_program(&bspline_prog, &abi)?;
        let eval_rgb = |vm: &VmProgram, x: f32| -> [f32; 3] {
            let mut ctx = vec![0u32; vm.context_words as usize];
            ctx[uv_off] = x.to_bits();
            let (r, _, steps) = eval_cpu(vm, &ctx, 0, u32::MAX, 0.5, &[]);
            assert!(steps < 5000, "color_ramp(x={x}) exceeded step budget ({steps})");
            [
                f32::from_bits(r[base_color_off]),
                f32::from_bits(r[base_color_off + 1]),
                f32::from_bits(r[base_color_off + 2]),
            ]
        };

        // hair_comb 2-stop B_Spline: continuous across stops[0]=0.4618 and stops[1]=0.9962.
        for &(x, exp_hair) in &[
            (-0.1f32, 0.0f32),
            (0.0, 0.0),
            (0.2309, 1.0 / 48.0),
            (0.45, 0.15421422),
            (0.46179, 0.16665581),
            (0.4618, 1.0 / 6.0),
            (0.46181, 0.16667601),
            (0.47, 0.17445531),
            (0.729, 0.5),
            (0.99619, 0.83332396),
            (0.9962, 5.0 / 6.0),
            (0.99621, 0.83463967),
            (0.9981, 47.0 / 48.0),
            (1.0, 1.0),
            (1.1, 1.0),
        ] {
            let got = eval_rgb(&bspline_vm, x)[0];
            assert!((got - exp_hair).abs() < 1e-4, "hair_comb B_Spline(x={x}): got {got}, expected {exp_hair}");
        }

        // Full-range [0, 1] B_Spline: continuous at x=0 (1/6) and x=1 (5/6), no step jump at x=1.
        for &(x, exp_full) in &[
            (-0.1f32, 1.0 / 6.0),
            (0.0, 1.0 / 6.0),
            (0.5, 0.5),
            (0.99999, 5.0 / 6.0),
            (1.0, 5.0 / 6.0),
            (1.1, 5.0 / 6.0),
        ] {
            let got = eval_rgb(&bspline_vm, x)[1];
            assert!((got - exp_full).abs() < 1e-4, "full B_Spline(x={x}): got {got}, expected {exp_full}");
        }

        // 3-stop interior B_Spline: smooth across [0, 0.2], [0.2, 0.5], [0.5, 0.8], [0.8, 1].
        for &(x, exp_tri) in &[
            (0.0f32, 0.0f32),
            (0.1, 0.8 / 48.0),
            (0.2, 0.8 / 6.0),
            (0.5, 3.4 / 6.0),
            (0.8, 1.8 / 6.0),
            (0.9, 0.2125),
            (1.0, 0.2),
        ] {
            let got = eval_rgb(&bspline_vm, x)[2];
            assert!((got - exp_tri).abs() < 1e-4, "3-stop B_Spline(x={x}): got {got}, expected {exp_tri}");
        }

        // Cardinal spline: smooth C1 extension outside outer stops, clamped to [0, 1] on overshoot,
        // plus N=1 single-stop ramp and HSV mode (which stays linear in HSV space).
        let cardinal_src = r#"
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float x = ctx.TEXCOORD_0.x;
    RampStop s_mid[3] = {
        {0.2, float4(0.5, 0.5, 0.5, 1.0)},
        {0.5, float4(0.9, 0.9, 0.9, 1.0)},
        {0.8, float4(0.5, 0.5, 0.5, 1.0)},
    };
    RampStop s_clamp[3] = {
        {0.2, float4(0.0, 0.0, 0.0, 1.0)},
        {0.5, float4(0.8, 0.8, 0.8, 1.0)},
        {0.8, float4(0.2, 0.2, 0.2, 1.0)},
    };
    RampStop s_one[1] = { {0.5, float4(0.3, 0.3, 0.3, 1.0)} };
    Closure out_c = {};
    out_c.base_color = float3(
        color_ramp(x, s_mid, RampInterpolation::Cardinal).r,
        color_ramp(x, s_clamp, RampInterpolation::Cardinal).r,
        color_ramp(x, s_one, RampInterpolation::B_Spline).r,
    );
    return out_c;
}
"#;
        let cardinal_prog = compiler.compile_surface(&abi, cardinal_src, Path::new("cardinal_ramp.slang"), "cardinal")?;
        let cardinal_vm = compile_surface_program(&cardinal_prog, &abi)?;
        for &(x, exp_mid, exp_clamp) in &[
            (-0.1f32, 0.5f32, 0.0f32),
            (0.0, 0.5, 0.0),
            (0.1, 0.4645, 0.0),
            (0.2, 0.5, 0.0),
            (0.35, 0.7355, 0.45325),
            (0.5, 0.9, 0.8),
            (0.8, 0.5, 0.2),
            (0.9, 0.4645, 0.14675),
            (1.0, 0.5, 0.2),
            (1.1, 0.5, 0.2),
        ] {
            let got = eval_rgb(&cardinal_vm, x);
            assert!((got[0] - exp_mid).abs() < 1e-4, "Cardinal mid(x={x}): got {}, expected {exp_mid}", got[0]);
            assert!((got[1] - exp_clamp).abs() < 1e-4, "Cardinal clamp(x={x}): got {}, expected {exp_clamp}", got[1]);
            assert!((got[2] - 0.3).abs() < 1e-4, "1-stop B_Spline(x={x}): got {}, expected 0.3", got[2]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn vm_color_ramp_cardinal_hdr_and_nominal_overshoot() -> Result<()> {
        let compiler = crate::Compiler::discover();
        let abi = abi_for_test();
        let base_color_off = closure_field_word(&abi, "base_color");
        let emission_color_off = closure_field_word(&abi, "emission_color");
        let uv_off = {
            let mut off = 0usize;
            for f in &abi.context {
                if f.name == "TEXCOORD_0" {
                    break;
                }
                off += f.ty.words();
            }
            off
        };
        let eval_field = |vm: &VmProgram, x: f32, field_off: usize| -> [f32; 3] {
            let mut ctx = vec![0u32; vm.context_words as usize];
            ctx[uv_off] = x.to_bits();
            let (r, _, steps) = eval_cpu(vm, &ctx, 0, u32::MAX, 0.5, &[]);
            assert!(steps < 5000, "color_ramp(x={x}) exceeded step budget ({steps})");
            [
                f32::from_bits(r[field_off]),
                f32::from_bits(r[field_off + 1]),
                f32::from_bits(r[field_off + 2]),
            ]
        };
        let eval_rgb = |vm: &VmProgram, x: f32| -> [f32; 3] { eval_field(vm, x, base_color_off) };

        // 1. One stop vs two identical HDR/negative stops must produce the exact same constant signal.
        let const_src = r#"
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float x = ctx.TEXCOORD_0.x;
    RampStop s_one[1] = { {0.0, float4(2.0, -0.5, 0.5, 1.0)} };
    RampStop s_two[2] = {
        {0.0, float4(2.0, -0.5, 0.5, 1.0)},
        {1.0, float4(2.0, -0.5, 0.5, 1.0)},
    };
    Closure out_c = {};
    out_c.emission_color = color_ramp(x, s_one, RampInterpolation::Cardinal).rgb;
    out_c.base_color = color_ramp(x, s_two, RampInterpolation::Cardinal).rgb;
    return out_c;
}
"#;
        let const_prog = compiler.compile_surface(&abi, const_src, Path::new("cardinal_const_hdr.slang"), "cardinalconsthdr")?;
        let const_vm = compile_surface_program(&const_prog, &abi)?;
        for &x in &[-0.2f32, 0.0, 0.25, 0.5, 0.75, 1.0, 1.2] {
            let one = eval_field(&const_vm, x, emission_color_off);
            let two = eval_rgb(&const_vm, x);
            assert!((one[0] - 2.0).abs() < 1e-4 && (two[0] - 2.0).abs() < 1e-4, "const HDR red(x={x}): 1-stop={} 2-stop={}, expected 2.0", one[0], two[0]);
            assert!((one[1] - (-0.5)).abs() < 1e-4 && (two[1] - (-0.5)).abs() < 1e-4, "const negative green(x={x}): 1-stop={} 2-stop={}, expected -0.5", one[1], two[1]);
            assert!((one[2] - 0.5).abs() < 1e-4 && (two[2] - 0.5).abs() < 1e-4, "const unit blue(x={x}): 1-stop={} 2-stop={}, expected 0.5", one[2], two[2]);
        }

        // 2. Unequal HDR stops (2-stop linear-spanning + 3-stop interior with lower overshoot clamping).
        let hdr_src = r#"
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float x = ctx.TEXCOORD_0.x;
    RampStop s_two_hdr[2] = {
        {0.0, float4(0.0, 0.5, -2.0, 1.0)},
        {1.0, float4(2.0, 2.5, 2.0, 1.0)},
    };
    RampStop s_tri_hdr[3] = {
        {0.2, float4(0.0, 0.0, 0.0, 1.0)},
        {0.5, float4(2.0, 2.0, 2.0, 1.0)},
        {0.8, float4(0.5, 0.5, 0.5, 1.0)},
    };
    Closure out_c = {};
    out_c.base_color = float3(
        color_ramp(x, s_two_hdr, RampInterpolation::Cardinal).r,
        color_ramp(x, s_two_hdr, RampInterpolation::Cardinal).b,
        color_ramp(x, s_tri_hdr, RampInterpolation::Cardinal).r,
    );
    return out_c;
}
"#;
        let hdr_prog = compiler.compile_surface(&abi, hdr_src, Path::new("cardinal_unequal_hdr.slang"), "cardinalunequalhdr")?;
        let hdr_vm = compile_surface_program(&hdr_prog, &abi)?;
        for &(x, exp_r, exp_b) in &[
            (0.0f32, 0.0f32, -2.0f32),
            (0.25, 0.445625, -1.10875),
            (0.5, 1.0, 0.0),
            (0.75, 1.554375, 1.10875),
            (1.0, 2.0, 2.0),
        ] {
            let got = eval_rgb(&hdr_vm, x);
            assert!((got[0] - exp_r).abs() < 1e-4, "2-stop HDR red(x={x}): got {}, expected {exp_r}", got[0]);
            assert!((got[1] - exp_b).abs() < 1e-4, "2-stop signed HDR blue(x={x}): got {}, expected {exp_b}", got[1]);
        }
        for &(x, exp_tri) in &[
            (0.0f32, 0.0f32),
            (0.1, 0.0),       // raw -0.1775 clamped to 0
            (0.2, 0.0),
            (0.35, 1.133125), // HDR > 1 preserved
            (0.5, 2.0),
            (0.65, 1.4275),   // HDR > 1 preserved
            (0.8, 0.5),
            (0.9, 0.366875),  // smooth interior dip preserved
            (1.0, 0.5),
        ] {
            let got = eval_rgb(&hdr_vm, x)[2];
            assert!((got - exp_tri).abs() < 1e-4, "3-stop HDR(x={x}): got {got}, expected {exp_tri}");
        }

        // 3. Overshooting nominal [0, 1] stops stay clamped to [0, 1], and per-channel bounds stay independent.
        let overshoot_src = r#"
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float x = ctx.TEXCOORD_0.x;
    // R: [1, 0, 0, 1] valley overshoots below 0 at x=0.5 (-0.1775 -> 0.0)
    // G: [0, 1, 1, 0] plateau overshoots above 1 at x=0.5 (1.1775 -> 1.0)
    // B: [0, 2, 2, 0] HDR plateau overshoots above 2 at x=0.5 (2.355 -> 2.0)
    RampStop s_over[4] = {
        {0.0, float4(1.0, 0.0, 0.0, 1.0)},
        {0.3, float4(0.0, 1.0, 2.0, 1.0)},
        {0.7, float4(0.0, 1.0, 2.0, 1.0)},
        {1.0, float4(1.0, 0.0, 0.0, 1.0)},
    };
    Closure out_c = {};
    out_c.base_color = color_ramp(x, s_over, RampInterpolation::Cardinal).rgb;
    return out_c;
}
"#;
        let over_prog = compiler.compile_surface(&abi, overshoot_src, Path::new("cardinal_overshoot.slang"), "cardinalovershoot")?;
        let over_vm = compile_surface_program(&over_prog, &abi)?;
        let mid = eval_rgb(&over_vm, 0.5);
        assert!((mid[0] - 0.0).abs() < 1e-4, "nominal lower overshoot(x=0.5): got {}, expected 0.0", mid[0]);
        assert!((mid[1] - 1.0).abs() < 1e-4, "nominal upper overshoot(x=0.5): got {}, expected 1.0", mid[1]);
        assert!((mid[2] - 2.0).abs() < 1e-4, "HDR upper overshoot(x=0.5): got {}, expected 2.0", mid[2]);
        // Also verify per-channel independence: HDR red (2.0) doesn't stop unit green ([0,1,1,0]) from clamping at 1.0,
        // while interior unit blue ([0.5, 0.9, 0.9, 0.5]) keeps its smooth 0.971 crest inside [0, 1].
        let mixed_src = r#"
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float x = ctx.TEXCOORD_0.x;
    RampStop s_mixed[4] = {
        {0.0, float4(2.0, 0.0, 0.5, 1.0)},
        {0.3, float4(2.0, 1.0, 0.9, 1.0)},
        {0.7, float4(2.0, 1.0, 0.9, 1.0)},
        {1.0, float4(2.0, 0.0, 0.5, 1.0)},
    };
    Closure out_c = {};
    out_c.base_color = color_ramp(x, s_mixed, RampInterpolation::Cardinal).rgb;
    return out_c;
}
"#;
        let mixed_prog = compiler.compile_surface(&abi, mixed_src, Path::new("cardinal_mixed.slang"), "cardinalmixed")?;
        let mixed_vm = compile_surface_program(&mixed_prog, &abi)?;
        let got = eval_rgb(&mixed_vm, 0.5);
        assert!((got[0] - 2.0).abs() < 1e-4, "mixed HDR red(x=0.5): got {}, expected 2.0", got[0]);
        assert!((got[1] - 1.0).abs() < 1e-4, "mixed unit overshoot green(x=0.5): got {}, expected 1.0", got[1]);
        assert!((got[2] - 0.971).abs() < 1e-4, "mixed unit crest blue(x=0.5): got {}, expected 0.971", got[2]);
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn vm_color_ramp_hue_interpolation_directions() -> Result<()> {
        let compiler = crate::Compiler::discover();
        let abi = abi_for_test();
        let base_color_off = closure_field_word(&abi, "base_color");
        let emission_color_off = closure_field_word(&abi, "emission_color");
        let uv_off = {
            let mut off = 0usize;
            for f in &abi.context {
                if f.name == "TEXCOORD_0" {
                    break;
                }
                off += f.ty.words();
            }
            off
        };
        let eval_fields = |vm: &VmProgram, x: f32, y: f32| -> ([f32; 3], [f32; 3]) {
            let mut ctx = vec![0u32; vm.context_words as usize];
            ctx[uv_off] = x.to_bits();
            ctx[uv_off + 1] = y.to_bits();
            let (r, _, steps) = eval_cpu(vm, &ctx, 0, u32::MAX, 0.5, &[]);
            assert!(steps < 5000, "color_ramp(x={x}, y={y}) exceeded step budget ({steps})");
            (
                [
                    f32::from_bits(r[base_color_off]),
                    f32::from_bits(r[base_color_off + 1]),
                    f32::from_bits(r[base_color_off + 2]),
                ],
                [
                    f32::from_bits(r[emission_color_off]),
                    f32::from_bits(r[emission_color_off + 1]),
                    f32::from_bits(r[emission_color_off + 2]),
                ],
            )
        };
        let assert_rgb = |label: &str, got: [f32; 3], exp: [f32; 3]| {
            for c in 0..3 {
                assert!(
                    (got[c] - exp[c]).abs() < 1e-3,
                    "{label}: got {got:?}, expected {exp:?}"
                );
            }
        };

        // 1. Blue (h=0.664) -> Green (h=0.249), d = -0.415 < 0 (index_of_nearest reproducer, #6325).
        // CW increases hue (Blue -> Purple/Magenta -> Red -> Green);
        // CCW decreases hue (Blue -> Cyan -> Green).
        let hsv_src = r#"
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float t = ctx.TEXCOORD_0.x;
    int which = int(ctx.TEXCOORD_0.y);
    RampStop blue_to_green[2] = {
        {0.0, float4(0.0, 0.014977, 1.0, 1.0)},
        {1.0, float4(0.506042, 1.0, 0.0, 1.0)},
    };
    RampStop green_to_blue[2] = {
        {0.0, float4(0.506042, 1.0, 0.0, 1.0)},
        {1.0, float4(0.0, 0.014977, 1.0, 1.0)},
    };
    RampStop orange_to_violet[2] = {
        {0.0, float4(1.0, 0.5, 0.0, 1.0)},
        {1.0, float4(1.0, 0.0, 1.0, 1.0)},
    };
    RampStop violet_to_orange[2] = {
        {0.0, float4(1.0, 0.0, 1.0, 1.0)},
        {1.0, float4(1.0, 0.5, 0.0, 1.0)},
    };
    RampStop same_hue[2] = {
        {0.0, float4(0.0, 0.4, 0.4, 1.0)},
        {1.0, float4(0.0, 1.0, 1.0, 1.0)},
    };
    Closure out_c = {};
    if (which == 0) {
        out_c.base_color = color_ramp(t, blue_to_green, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::CW).rgb;
        out_c.emission_color = color_ramp(t, blue_to_green, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::CCW).rgb;
    } else if (which == 1) {
        out_c.base_color = color_ramp(t, blue_to_green, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::Near).rgb;
        out_c.emission_color = color_ramp(t, blue_to_green, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::Far).rgb;
    } else if (which == 2) {
        out_c.base_color = color_ramp(t, green_to_blue, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::CW).rgb;
        out_c.emission_color = color_ramp(t, green_to_blue, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::CCW).rgb;
    } else if (which == 3) {
        out_c.base_color = color_ramp(t, orange_to_violet, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::CW).rgb;
        out_c.emission_color = color_ramp(t, orange_to_violet, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::CCW).rgb;
    } else if (which == 4) {
        out_c.base_color = color_ramp(t, violet_to_orange, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::CW).rgb;
        out_c.emission_color = color_ramp(t, violet_to_orange, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::CCW).rgb;
    } else {
        out_c.base_color = color_ramp(t, same_hue, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::CW).rgb;
        out_c.emission_color = color_ramp(t, same_hue, RampInterpolation::Linear, RampColorMode::HSV, HueInterpolation::CCW).rgb;
    }
    return out_c;
}
"#;
        let hsv_prog = compiler.compile_surface(&abi, hsv_src, Path::new("hue_interp_hsv.slang"), "hueinterphsv")?;
        let hsv_vm = compile_surface_program(&hsv_prog, &abi)?;

        // Blue -> Green (d = -0.415): CW = Purple/Red (increasing hue), CCW = Cyan (decreasing hue).
        let (cw_25, ccw_25) = eval_fields(&hsv_vm, 0.25, 0.0);
        assert_rgb("HSV Blue->Green CW t=0.25", cw_25, [0.862257, 0.0, 1.0]);
        assert_rgb("HSV Blue->Green CCW t=0.25", ccw_25, [0.0, 0.637743, 1.0]);
        let (cw_50, ccw_50) = eval_fields(&hsv_vm, 0.5, 0.0);
        assert_rgb("HSV Blue->Green CW t=0.5", cw_50, [1.0, 0.0, 0.26051]);
        assert_rgb("HSV Blue->Green CCW t=0.5", ccw_50, [0.0, 1.0, 0.73949]);

        // Near vs Far on Blue -> Green (|d| < 0.5): Near matches CCW, Far matches CW.
        let (near_25, far_25) = eval_fields(&hsv_vm, 0.25, 1.0);
        assert_rgb("HSV Blue->Green Near t=0.25", near_25, [0.0, 0.637743, 1.0]);
        assert_rgb("HSV Blue->Green Far t=0.25", far_25, [0.862257, 0.0, 1.0]);

        // Green -> Blue (d = +0.415): CW = Cyan (increasing hue), CCW = Red-Magenta (decreasing hue).
        let (rev_cw, rev_ccw) = eval_fields(&hsv_vm, 0.5, 2.0);
        assert_rgb("HSV Green->Blue CW t=0.5", rev_cw, [0.0, 1.0, 0.73949]);
        assert_rgb("HSV Green->Blue CCW t=0.5", rev_ccw, [1.0, 0.0, 0.26051]);

        // Large delta |d| = 0.75: Orange (h=1/12) <-> Violet (h=5/6).
        // Orange -> Violet (d = +0.75): CW goes long way via Green/Cyan (h=0.458), CCW wraps via Red (h=0.958).
        let (l_cw, l_ccw) = eval_fields(&hsv_vm, 0.5, 3.0);
        assert_rgb("HSV Orange->Violet CW t=0.5", l_cw, [0.0, 1.0, 0.75]);
        assert_rgb("HSV Orange->Violet CCW t=0.5", l_ccw, [1.0, 0.0, 0.25]);
        // Violet -> Orange (d = -0.75): CW wraps via Red (h=0.958), CCW goes long way via Cyan/Green (h=0.458).
        let (r_cw, r_ccw) = eval_fields(&hsv_vm, 0.5, 4.0);
        assert_rgb("HSV Violet->Orange CW t=0.5", r_cw, [1.0, 0.0, 0.25]);
        assert_rgb("HSV Violet->Orange CCW t=0.5", r_ccw, [0.0, 1.0, 0.75]);

        // Equal hue (d = 0): both CW and CCW keep the constant hue without spinning 360 degrees.
        let (same_cw, same_ccw) = eval_fields(&hsv_vm, 0.5, 5.0);
        assert_rgb("HSV same-hue CW t=0.5", same_cw, [0.0, 0.7, 0.7]);
        assert_rgb("HSV same-hue CCW t=0.5", same_ccw, [0.0, 0.7, 0.7]);

        // 2. HSL mode uses the same ramp_hue CW/CCW direction.
        let hsl_src = r#"
import vork;
import std.color;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    float t = ctx.TEXCOORD_0.x;
    RampStop stops[2] = {
        {0.0, float4(0.1, 0.2, 0.9, 1.0)},
        {1.0, float4(0.3, 0.9, 0.2, 1.0)},
    };
    Closure out_c = {};
    out_c.base_color = color_ramp(t, stops, RampInterpolation::Linear, RampColorMode::HSL, HueInterpolation::CW).rgb;
    out_c.emission_color = color_ramp(t, stops, RampInterpolation::Linear, RampColorMode::HSL, HueInterpolation::CCW).rgb;
    return out_c;
}
"#;
        let hsl_prog = compiler.compile_surface(&abi, hsl_src, Path::new("hue_interp_hsl.slang"), "hueinterphsl")?;
        let hsl_vm = compile_surface_program(&hsl_prog, &abi)?;
        let (hsl_cw, hsl_ccw) = eval_fields(&hsl_vm, 0.5, 0.0);
        assert_rgb("HSL Blue->Green CW t=0.5", hsl_cw, [0.899722, 0.150278, 0.25065]);
        assert_rgb("HSL Blue->Green CCW t=0.5", hsl_ccw, [0.150278, 0.899722, 0.79935]);
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn vm_perlin_and_fbm_intrinsics_match_reference() -> Result<()> {
        let compiler = crate::Compiler::discover();
        let abi = abi_for_test();
        let base_color_off = closure_field_word(&abi, "base_color");
        let pos_off = {
            let mut off = 0usize;
            for f in &abi.context {
                if f.name == "POSITION" { break; }
                off += f.ty.words();
            }
            off
        };
        let src = r#"
import vork;
import std.procedurals;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    NoiseOptions o = NoiseOptions();
    o.scale = 5.0;
    o.detail = 2.5;
    o.roughness = 0.5;
    o.lacunarity = 2.0;
    o.normalize = true;
    float3 c = noise_color(ctx.POSITION, o);
    Closure out_c = {};
    out_c.base_color = c;
    return out_c;
}
"#;
        let prog = compiler.compile_surface(&abi, src, Path::new("noise_vm.slang"), "noisevm")?;
        let vm = compile_surface_program(&prog, &abi)?;
        let n_fractal = vm.code.iter().filter(|&&w| (w & 0xff) as u8 == OP_FRACTAL).count();
        assert!(n_fractal > 0, "expected OP_FRACTAL in noise_color bytecode");
        let p = [0.37f32, -1.25f32, 2.81f32];
        let mut ctx = vec![0u32; vm.context_words as usize];
        ctx[pos_off] = p[0].to_bits();
        ctx[pos_off + 1] = p[1].to_bits();
        ctx[pos_off + 2] = p[2].to_bits();
        let (st, r, _, _, steps) = eval_cpu_status(&vm, &ctx, 0, u32::MAX, 0.5, &[]);
        assert_eq!(st, VM_STATUS_OK);
        assert!(steps < 1500, "noise_color should take <1500 VM steps with OP_FRACTAL, took {steps}");
        let seeds = [[0.0f32, 0.0, 0.0], [19.1, 7.3, 41.7], [73.2, 11.8, 29.6]];
        for ch in 0..3 {
            let sp = [p[0] * 5.0 + seeds[ch][0], p[1] * 5.0 + seeds[ch][1], p[2] * 5.0 + seeds[ch][2]];
            let expected = cpu_tex_fbm_3d(sp, 2.5, 0.5, 2.0, true);
            let got = f32::from_bits(r[base_color_off + ch]);
            assert!((got - expected).abs() < 1e-5, "ch={ch}: got {got}, expected {expected}");
        }

        // Voronoi intrinsic parity & step count check
        let vsrc = r#"
import vork;
import std.procedurals;
struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    VoronoiOptions o = VoronoiOptions();
    o.scale = 4.0;
    o.detail = 0.0;
    o.randomness = 0.8;
    let v = voronoi(ctx.POSITION, o);
    Closure out_c = {};
    out_c.base_color = v.color;
    out_c.specular_roughness = v.distance;
    return out_c;
}
"#;
        let vprog = compiler.compile_surface(&abi, vsrc, Path::new("voronoi_vm.slang"), "voronoivm")?;
        let vvm = compile_surface_program(&vprog, &abi)?;
        assert!(vvm.code.iter().any(|&w| (w & 0xff) as u8 == OP_VORONOI), "expected OP_VORONOI in voronoi bytecode");
        let mut vctx = vec![0u32; vvm.context_words as usize];
        vctx[pos_off] = p[0].to_bits();
        vctx[pos_off + 1] = p[1].to_bits();
        vctx[pos_off + 2] = p[2].to_bits();
        let (vst, vr, _, _, vsteps) = eval_cpu_status(&vvm, &vctx, 0, u32::MAX, 0.5, &[]);
        assert_eq!(vst, VM_STATUS_OK);
        assert!(vsteps < 1000, "voronoi should take <1000 VM steps with OP_VORONOI, took {vsteps}");
        let expected_v = cpu_tex_voronoi([p[0] * 4.0, p[1] * 4.0, p[2] * 4.0, 0.0], 4.0, 3, 0.8, 0, 0, 0.5, 0.5);
        for ch in 0..3 {
            let got = f32::from_bits(vr[base_color_off + ch]);
            assert!((got - expected_v[1 + ch]).abs() < 1e-5, "voronoi color ch={ch}: got {got}, expected {}", expected_v[1 + ch]);
        }
        Ok(())
    }

    fn compile_surface_program_inlined(program: &crate::Program, abi: &crate::Abi) -> Result<VmProgram> {
        let parsed = program.parsed_wgsl_source(abi)?;
        let (module, _) = &*parsed;
        let mut compiler = Compiler::new(module);
        compiler.enable_procedural_intrinsics = false;
        compiler.compile_entry(
            &program.surface,
            program.capabilities.lobes,
            program.capabilities.hair,
        )
    }

    fn count_opcode(code: &[u32], target_op: u8) -> usize {
        let mut pc = 0usize;
        let mut count = 0usize;
        while pc + 1 < code.len() {
            let op = (code[pc] & 0xff) as u8;
            if op == target_op {
                count += 1;
            }
            let words = match op {
                OP_LOAD_CONST_IDX
                | OP_MEM_LOAD_IDX
                | OP_MEM_STORE_IDX
                | OP_FMA_F
                | OP_MIX_F
                | OP_CLAMP_F
                | OP_SMOOTHSTEP_F
                | OP_SELECT
                | OP_SAMPLE_TEX
                | OP_CLAMP_I
                | OP_CLAMP_U
                | OP_BLEND_SUM
                | OP_BLEND_FINISH => 3,
                OP_FBM_3D => 4,
                OP_VORONOI => 5,
                OP_FRACTAL => 6,
                _ => 2,
            };
            pc += words;
        }
        count
    }

    fn ctx_field_word(abi: &crate::Abi, name: &str) -> usize {
        let mut off = 0usize;
        for f in &abi.context {
            if f.name == name {
                return off;
            }
            off += f.ty.words();
        }
        panic!("missing context field {name}");
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn vm_authored_functions_with_colliding_names_are_never_substituted() -> Result<()> {
        let compiler = crate::Compiler::discover();
        let abi = abi_for_test();
        let base_color_off = closure_field_word(&abi, "base_color");
        let spec_rough_off = closure_field_word(&abi, "specular_roughness");
        let coat_rough_off = closure_field_word(&abi, "coat_roughness");
        let pos_off = ctx_field_word(&abi, "POSITION");

        // 1. Standalone colliding shader (no std.procedurals import): exact former internal names
        //    AND custom prefixes, with matching literals (0.982, 0xdeadbeefu) and callee names
        //    (tex_hash_custom, tex_grad_custom). Must emit ZERO procedural opcodes.
        let standalone_src = r#"
import vork;

struct CustomVoronoi { float distance; float3 color; float3 position; float w; float radius; };

uint tex_hash_custom(uint x) { return x ^ 0xdeadbeefu; }
float tex_grad_custom(uint h, float3 p) { return float(h & 7u) * 0.125 + p.x; }

[noinline]
float tex_perlin_custom(float3 p) {
    return p.x + 0.982;
}

[noinline]
float tex_perlin(float3 p) {
    return tex_grad_custom(tex_hash_custom(1u), p) + 0.982;
}

[noinline]
float tex_fbm_3d(float3 p, float detail, float roughness, float lacunarity, bool normalize) {
    return p.y + 0.982 + tex_perlin_custom(p);
}

[noinline]
CustomVoronoi tex_voronoi(float4 p, float scale, int dimensions, float randomness,
                          int feature, int metric, float smoothness, float exponent) {
    CustomVoronoi r = {};
    r.distance = p.x + 7.25;
    r.color = float3(0.2, 0.4, 0.6);
    r.position = float3(1.0, 2.0, 3.0);
    r.w = 0.5;
    r.radius = 0.75;
    return r;
}

[noinline]
float tex_fractal(float4 p, int dimensions, float detail, float roughness,
                  float lacunarity, bool normalize, int type, float offset, float gain) {
    return tex_fbm_3d(p.xyz, detail, roughness, lacunarity, normalize) + 2.0;
}

struct Inputs {};
Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure out_c = {};
    out_c.base_color = float3(
        tex_perlin_custom(ctx.POSITION) + ctx.TEXCOORD_0.x,
        tex_fbm_3d(ctx.POSITION, 2.0, 0.5, 2.0, true) + ctx.TEXCOORD_0.x,
        tex_voronoi(float4(ctx.POSITION, 0.0), 1.0, 3, 1.0, 0, 0, 0.0, 0.5).distance + ctx.TEXCOORD_0.x
    );
    out_c.specular_roughness = tex_fractal(float4(ctx.POSITION, 0.0), 3, 2.0, 0.5, 2.0, true, 0, 0.0, 1.0) + ctx.TEXCOORD_0.x;
    out_c.coat_roughness = tex_perlin(ctx.POSITION) + ctx.TEXCOORD_0.x;
    return out_c;
}
"#;
        let standalone_prog = compiler.compile_surface(&abi, standalone_src, Path::new("collide_standalone.slang"), "colstd")?;
        let standalone_vm = compile_surface_program(&standalone_prog, &abi)?;
        assert_eq!(count_opcode(&standalone_vm.code, OP_PERLIN_3D), 0, "standalone colliding shader must not emit OP_PERLIN_3D");
        assert_eq!(count_opcode(&standalone_vm.code, OP_FBM_3D), 0, "standalone colliding shader must not emit OP_FBM_3D");
        assert_eq!(count_opcode(&standalone_vm.code, OP_VORONOI), 0, "standalone colliding shader must not emit OP_VORONOI");
        assert_eq!(count_opcode(&standalone_vm.code, OP_FRACTAL), 0, "standalone colliding shader must not emit OP_FRACTAL");

        let mut ctx = vec![0u32; standalone_vm.context_words as usize];
        let (st, r, _, _, _) = eval_cpu_status(&standalone_vm, &ctx, 0, u32::MAX, 0.5, &[]);
        assert_eq!(st, VM_STATUS_OK);
        // At origin (0, 0, 0):
        //   tex_perlin_custom(0) = 0.982
        //   tex_fbm_3d(0, ...)   = 0.982 + 0.982 = 1.964
        //   tex_voronoi(0, ...)  = 7.25
        //   tex_fractal(0, ...)  = 1.964 + 2.0 = 3.964
        //   tex_perlin(0)        = ((1 ^ 0xdeadbeef) & 7) * 0.125 + 0.982 = 6 * 0.125 + 0.982 = 1.732
        assert!((f32::from_bits(r[base_color_off]) - 0.982).abs() < 1e-5);
        assert!((f32::from_bits(r[base_color_off + 1]) - 1.964).abs() < 1e-5);
        assert!((f32::from_bits(r[base_color_off + 2]) - 7.25).abs() < 1e-5);
        assert!((f32::from_bits(r[spec_rough_off]) - 3.964).abs() < 1e-5);
        assert!((f32::from_bits(r[coat_rough_off]) - 1.732).abs() < 1e-5);

        // 2. Colliding authored functions alongside genuine `import std.procedurals;`,
        //    including a colliding wrapper that calls real `noise(...)` and transforms its output.
        let mixed_src = r#"
import vork;
import std.procedurals;

[noinline]
float tex_perlin_custom(float3 p) {
    return p.x + 0.982;
}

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
        tex_fbm_3d_custom(ctx.POSITION, 2.0, 0.5, 2.0, true) + ctx.TEXCOORD_0.x,
        tex_voronoi_custom(float4(ctx.POSITION, 0.0), 1.0, 3, 1.0,
                           VoronoiFeature.F1, DistanceMetric.Euclidean, 0.0, 0.5).distance + ctx.TEXCOORD_0.x
    );
    out_c.specular_roughness = tex_fractal_custom(float4(ctx.POSITION, 0.0), 3, 2.0, 0.5, 2.0, true, NoiseType.FBM, 0.0, 1.0) + ctx.TEXCOORD_0.x;
    return out_c;
}
"#;
        let mixed_prog = compiler.compile_surface(&abi, mixed_src, Path::new("collide_mixed.slang"), "colmix")?;
        let mixed_vm = compile_surface_program(&mixed_prog, &abi)?;
        let mixed_inlined = compile_surface_program_inlined(&mixed_prog, &abi)?;
        for p in [[0.0f32, 0.0, 0.0], [0.37, -1.25, 2.81]] {
            ctx[pos_off] = p[0].to_bits();
            ctx[pos_off + 1] = p[1].to_bits();
            ctx[pos_off + 2] = p[2].to_bits();
            let (st_vm, r_vm, _, _, _) = eval_cpu_status(&mixed_vm, &ctx, 0, u32::MAX, 0.5, &[]);
            let (st_in, r_in, _, _, _) = eval_cpu_status(&mixed_inlined, &ctx, 0, u32::MAX, 0.5, &[]);
            assert_eq!(st_vm, VM_STATUS_OK);
            assert_eq!(st_in, VM_STATUS_OK);
            assert!((f32::from_bits(r_vm[base_color_off]) - (p[0] + 0.982)).abs() < 1e-5);
            assert!((f32::from_bits(r_vm[base_color_off + 1]) - f32::from_bits(r_in[base_color_off + 1])).abs() < 1e-5);
            assert!(f32::from_bits(r_vm[base_color_off + 1]) > 3.5, "wrapper + 4.0 must not be replaced");
            assert!((f32::from_bits(r_vm[base_color_off + 2]) - (p[0] + 7.25)).abs() < 1e-5);
            assert!((f32::from_bits(r_vm[spec_rough_off]) - (p[2] + 3.5)).abs() < 1e-5);
        }

        // 3. Authored code attempting to spoof reserved `vork_std_*` names or import `vork_procedurals` is refused.
        for bad_src in [
            "import vork;\nimport vork_procedurals;\nstruct Inputs {};\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; return c; }\n",
            "import vork;\nfloat vork_std_perlin_3d(float3 p) { return p.x; }\nstruct Inputs {};\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; c.base_color = float3(vork_std_perlin_3d(ctx.POSITION)); return c; }\n",
            "import vork;\nfloat vork_std_fbm_3d(float3 p, float d, float r, float l, bool n) { return p.x; }\nstruct Inputs {};\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; return c; }\n",
            "import vork;\nfloat vork_std_fractal(float4 p, int d, float det, float r, float l, bool n, int t, float o, float g) { return p.x; }\nstruct Inputs {};\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; return c; }\n",
            "import vork;\nfloat vork_std_voronoi(float4 p) { return p.x; }\nstruct Inputs {};\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; return c; }\n",
        ] {
            let err = compiler.compile_surface(&abi, bad_src, Path::new("spoof.slang"), "spoof").unwrap_err();
            assert!(err.to_string().contains("reserved"), "expected reserved-name error, got: {err:#}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn vm_procedural_intrinsics_match_inlined_slang_ir_across_boundaries() -> Result<()> {
        let compiler = crate::Compiler::discover();
        let abi = abi_for_test();
        let base_color_off = closure_field_word(&abi, "base_color");
        let spec_color_off = closure_field_word(&abi, "specular_color");
        let spec_rough_off = closure_field_word(&abi, "specular_roughness");
        let coat_rough_off = closure_field_word(&abi, "coat_roughness");
        let fuzz_rough_off = closure_field_word(&abi, "fuzz_roughness");
        let pos_off = ctx_field_word(&abi, "POSITION");
        let uv_off = ctx_field_word(&abi, "TEXCOORD_0");
        let uv1_off = ctx_field_word(&abi, "TEXCOORD_1");
        let time_off = ctx_field_word(&abi, "time");
        let obj_off = ctx_field_word(&abi, "object_id");
        let inst_off = ctx_field_word(&abi, "instance_index");
        let prim_off = ctx_field_word(&abi, "primitive_id");

        // 1. Noise across octave boundaries, normalize, dimensions, all 5 NoiseTypes, and 3D distortion (OP_PERLIN_3D).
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
        let noise_prog = compiler.compile_surface(&abi, noise_src, Path::new("noise_bounds.slang"), "nbounds")?;
        let noise_vm = compile_surface_program(&noise_prog, &abi)?;
        let noise_inlined = compile_surface_program_inlined(&noise_prog, &abi)?;
        assert!(count_opcode(&noise_vm.code, OP_FRACTAL) > 0, "expected OP_FRACTAL for std.procedurals noise");
        assert!(count_opcode(&noise_vm.code, OP_PERLIN_3D) > 0, "expected OP_PERLIN_3D for distorted 3D noise");
        assert_eq!(count_opcode(&noise_inlined.code, OP_FRACTAL), 0);
        assert_eq!(count_opcode(&noise_inlined.code, OP_PERLIN_3D), 0);

        let p = [0.37f32, -1.25f32, 2.81f32];
        // Octave boundaries for 3D FBM (normalize true & false, with and without distortion)
        for &detail in &[-1.0f32, 0.0, 0.25, 1.0, 1.5, 2.5, 14.0, 14.5, 15.0, 15.5] {
            for &norm in &[0u32, 1u32] {
                for &dist in &[0.0f32, 0.65f32] {
                    // Skip inlined high-octave distortion combo if it would exceed VM_STEP_LIMIT in pure interpreted IR;
                    // still test all octave boundaries up to 15.5 on undistorted and distortion on 0.0 / 2.5.
                    if dist != 0.0 && detail > 3.0 { continue; }
                    let mut ctx = vec![0u32; noise_vm.context_words as usize];
                    ctx[pos_off] = p[0].to_bits();
                    ctx[pos_off + 1] = p[1].to_bits();
                    ctx[pos_off + 2] = p[2].to_bits();
                    ctx[uv_off] = detail.to_bits();
                    ctx[uv_off + 1] = dist.to_bits();
                    ctx[time_off] = 0.42f32.to_bits();
                    ctx[obj_off] = norm;
                    ctx[inst_off] = 3; // 3D
                    ctx[prim_off] = 0; // FBM
                    let (st_vm, r_vm, _, _, steps_vm) = eval_cpu_status(&noise_vm, &ctx, 0, u32::MAX, 0.5, &[]);
                    let (st_in, r_in, _, _, steps_in) = eval_cpu_status(&noise_inlined, &ctx, 0, u32::MAX, 0.5, &[]);
                    assert_eq!(st_vm, VM_STATUS_OK, "detail={detail} norm={norm} dist={dist}");
                    assert_eq!(st_in, VM_STATUS_OK, "inlined detail={detail} norm={norm} dist={dist}");
                    assert!(
                        steps_vm < steps_in && steps_vm < 6000,
                        "intrinsic noise should beat inlined IR (detail={detail} dist={dist}): vm={steps_vm} vs inlined={steps_in}"
                    );
                    for ch in 0..3 {
                        let g = f32::from_bits(r_vm[base_color_off + ch]);
                        let e = f32::from_bits(r_in[base_color_off + ch]);
                        assert!((g - e).abs() < 1e-5, "3D FBM detail={detail} norm={norm} dist={dist} ch={ch}: vm={g} inlined={e}");
                    }
                    let g1 = f32::from_bits(r_vm[spec_rough_off]);
                    let e1 = f32::from_bits(r_in[spec_rough_off]);
                    assert!((g1 - e1).abs() < 1e-5, "3D FBM scalar detail={detail} norm={norm} dist={dist}: vm={g1} inlined={e1}");
                }
            }
        }
        // All dimensions (1D..4D) and all 5 NoiseTypes at integer and fractional detail boundaries
        for dims in [1u32, 2, 3, 4] {
            for ty in 0u32..5 {
                for &detail in &[0.0f32, 0.35, 2.0, 2.75] {
                    let mut ctx = vec![0u32; noise_vm.context_words as usize];
                    ctx[pos_off] = p[0].to_bits();
                    ctx[pos_off + 1] = p[1].to_bits();
                    ctx[pos_off + 2] = p[2].to_bits();
                    ctx[uv_off] = detail.to_bits();
                    ctx[uv_off + 1] = 0.0f32.to_bits();
                    ctx[time_off] = 0.42f32.to_bits();
                    ctx[obj_off] = 1;
                    ctx[inst_off] = dims;
                    ctx[prim_off] = ty;
                    let (st_vm, r_vm, _, _, _) = eval_cpu_status(&noise_vm, &ctx, 0, u32::MAX, 0.5, &[]);
                    let (st_in, r_in, _, _, _) = eval_cpu_status(&noise_inlined, &ctx, 0, u32::MAX, 0.5, &[]);
                    assert_eq!(st_vm, VM_STATUS_OK, "dims={dims} ty={ty} detail={detail}");
                    assert_eq!(st_in, VM_STATUS_OK, "inlined dims={dims} ty={ty} detail={detail}");
                    let g = f32::from_bits(r_vm[spec_rough_off]);
                    let e = f32::from_bits(r_in[spec_rough_off]);
                    assert!((g - e).abs() < 1e-5, "fractal dims={dims} ty={ty} detail={detail}: vm={g} inlined={e}");
                }
            }
        }

        // 2. Voronoi across dimensions, features, metrics, detail boundaries, and all 9 output words.
        let vor_src = r#"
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
        let vor_prog = compiler.compile_surface(&abi, vor_src, Path::new("vor_bounds.slang"), "vbounds")?;
        let vor_vm = compile_surface_program(&vor_prog, &abi)?;
        let vor_inlined = compile_surface_program_inlined(&vor_prog, &abi)?;
        assert!(count_opcode(&vor_vm.code, OP_VORONOI) > 0, "expected OP_VORONOI for blender.procedurals voronoi");
        assert_eq!(count_opcode(&vor_inlined.code, OP_VORONOI), 0);

        for &(dims, feat, metric, detail, norm) in &[
            (1u32, 0u32, 0u32, 0.0f32, 0.0f32),
            (2, 1, 1, 0.5, 1.0),
            (3, 0, 0, 0.0, 0.0),
            (3, 1, 2, 1.25, 1.0),
            (3, 2, 0, 0.0, 0.0), // Smooth_F1
            (3, 3, 0, 0.0, 0.0), // Distance_To_Edge
            (3, 4, 0, 1.5, 0.0), // N_Sphere_Radius
            (2, 0, 3, 0.75, 1.0), // Minkowski
            (4, 0, 0, 0.0, 0.0), // 4D F1
        ] {
            let mut ctx = vec![0u32; vor_vm.context_words as usize];
            ctx[pos_off] = p[0].to_bits();
            ctx[pos_off + 1] = p[1].to_bits();
            ctx[pos_off + 2] = p[2].to_bits();
            ctx[uv_off] = detail.to_bits();
            ctx[uv_off + 1] = norm.to_bits();
            ctx[uv1_off] = 0;
            ctx[time_off] = 0.63f32.to_bits();
            ctx[obj_off] = feat;
            ctx[inst_off] = dims;
            ctx[prim_off] = metric;
            let (st_vm, r_vm, _, _, steps_vm) = eval_cpu_status(&vor_vm, &ctx, 0, u32::MAX, 0.5, &[]);
            let (st_in, r_in, _, _, _) = eval_cpu_status(&vor_inlined, &ctx, 0, u32::MAX, 0.5, &[]);
            assert_eq!(st_vm, VM_STATUS_OK, "voronoi dims={dims} feat={feat} metric={metric} detail={detail}");
            assert_eq!(st_in, VM_STATUS_OK, "inlined voronoi dims={dims} feat={feat} metric={metric} detail={detail}");
            assert!(steps_vm < 1500, "voronoi intrinsic took {steps_vm} steps");
            for (label, off) in [
                ("color.r", base_color_off),
                ("color.g", base_color_off + 1),
                ("color.b", base_color_off + 2),
                ("pos.x", spec_color_off),
                ("pos.y", spec_color_off + 1),
                ("pos.z", spec_color_off + 2),
                ("distance", spec_rough_off),
                ("w", coat_rough_off),
                ("radius", fuzz_rough_off),
            ] {
                let g = f32::from_bits(r_vm[off]);
                let e = f32::from_bits(r_in[off]);
                assert!((g - e).abs() < 1e-5, "voronoi {label} dims={dims} feat={feat} metric={metric} detail={detail}: vm={g} inlined={e}");
            }
        }
        Ok(())
    }
}
