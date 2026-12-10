use alloc::string::ToString as _;
use alloc::{borrow::ToOwned as _, string::String, sync::Arc, vec::Vec};
use core::ptr::NonNull;
use parking_lot::Mutex;
use std::time;

use bytemuck::TransparentWrapper;
use objc2::{
    available,
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::{ns_string, NSArray, NSError, NSProcessInfo, NSRange, NSString, NSUInteger, NSURL};
use objc2_metal::{
    MTLAccelerationStructure, MTLAccelerationStructureInstanceOptions, MTLBinaryArchive,
    MTLBinaryArchiveDescriptor, MTLBinaryArchiveDomain, MTLBinaryArchiveError, MTLBuffer,
    MTLCaptureManager, MTLCaptureScope, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCompileOptions, MTLComputePipelineDescriptor, MTLComputePipelineState,
    MTLCounterSampleBufferDescriptor, MTLCounterSet, MTLDepthClipMode, MTLDepthStencilDescriptor,
    MTLDevice, MTLFunction, MTLIndirectAccelerationStructureInstanceDescriptor, MTLLanguageVersion,
    MTLLibrary, MTLMeshRenderPipelineDescriptor, MTLMutability, MTLPackedFloat3, MTLPackedFloat4x3,
    MTLPipelineBufferDescriptorArray, MTLPipelineOption, MTLPixelFormat, MTLPrimitiveTopologyClass,
    MTLRenderPipelineColorAttachmentDescriptorArray, MTLRenderPipelineDescriptor, MTLResource,
    MTLResourceID, MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor,
    MTLSamplerMipFilter, MTLSamplerState, MTLSize, MTLStencilDescriptor, MTLStorageMode,
    MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTriangleFillMode, MTLVertexDescriptor,
    MTLVertexStepFunction,
};

use super::{ArchiveAdmission, ArchiveCheckpoint, ArchiveData, ArchivePipeline, compile_admission, conv, PassthroughShader, ShaderModuleSource};
use crate::{
    auxil::map_naga_stage,
    metal_shader::{
        bind_target_for_entry, build_vertex_buffer_mappings, lower_naga_to_msl, place_binding,
        place_immediates, specialize_argument_arrays,
    },
    TlasInstance,
};

/// One Metal visible-function material unit linked into a path compute stage.
#[derive(Debug, Clone)]
pub struct MaterialUnit {
    pub name: String,
    pub source: String,
    pub math_mode: wgt::ShaderMathMode,
}

impl MaterialUnit {
    pub fn empty() -> Self {
        Self {
            name: String::new(),
            source: String::new(),
            math_mode: wgt::ShaderMathMode::Fast,
        }
    }
}

type MaterialUnits = Arc<[MaterialUnit]>;

#[derive(Default)]
pub(super) struct PendingMaterials {
    threads: Mutex<std::collections::HashMap<std::thread::ThreadId, MaterialUnits>>,
}

impl PendingMaterials {
    fn with<T>(&self, units: Vec<MaterialUnit>, create: impl FnOnce() -> T) -> T {
        let thread = std::thread::current().id();
        struct Clear<'a>(&'a PendingMaterials, std::thread::ThreadId);
        impl Drop for Clear<'_> {
            fn drop(&mut self) {
                self.0.threads.lock().remove(&self.1);
            }
        }
        // Registration covers one synchronous request, including any allocation retry.
        match self.threads.lock().entry(thread) {
            std::collections::hash_map::Entry::Vacant(slot) => { slot.insert(units.into()); }
            std::collections::hash_map::Entry::Occupied(_) => panic!("nested Metal material registration"),
        }
        let _clear = Clear(self, thread);
        create()
    }

    fn current(&self) -> Option<MaterialUnits> {
        self.threads.lock().get(&std::thread::current().id()).cloned()
    }
}

// The native linker takes each function once. The visible table still has one
// handle for every logical slot, including aliases of a previously linked unit.
// Empty names mark unreachable slots left unset in the visible function table.
fn material_link_slots(units: &[MaterialUnit]) -> (Vec<usize>, Vec<Option<usize>>) {
    let mut by_key = std::collections::HashMap::new();
    let mut distinct = Vec::new();
    let slots = units.iter().enumerate().map(|(slot, unit)| {
        if unit.name.is_empty() { return None; }
        Some(*by_key.entry((unit.name.as_str(), unit.math_mode)).or_insert_with(|| {
            let index = distinct.len();
            distinct.push(slot);
            index
        }))
    }).collect();
    (distinct, slots)
}

const MAX_MATERIAL_BATCH_BYTES: usize = 1_048_576;

struct ParsedMaterialUnit<'a> {
    pragma_prefix: &'a str,
    bindings_block: &'a str,
    includes: Vec<&'a str>,
    body_before_entry: String,
    entry_tail: &'a str,
}

fn parse_material_unit<'a>(name: &str, source: &'a str) -> Option<ParsedMaterialUnit<'a>> {
    let pragma_end: usize = source
        .split_inclusive('\n')
        .take_while(|line| line.starts_with("#pragma"))
        .map(str::len)
        .sum();
    let (pragma_prefix, rest) = source.split_at(pragma_end);
    let bindings_start = rest.find("struct VorkBindings {\n")?;
    let func_alias = "using VorkFunction = void(thread void*, thread const VorkBindings*);\n";
    let alias_rel = rest[bindings_start..].find(func_alias)?;
    let bindings_end = bindings_start + alias_rel + func_alias.len();
    let bindings_block = &rest[bindings_start..bindings_end];
    let entry_marker = format!(
        "[[visible]] void {name}(thread void* payload, thread const VorkBindings* bindings)\n{{"
    );
    let after_bindings = &rest[bindings_end..];
    let entry_rel = after_bindings.find(&entry_marker)?;
    let entry_tail = &after_bindings[entry_rel + entry_marker.len()..];
    // Reject if the unit contains anything unexpected between bindings and entry.
    if !after_bindings[..entry_rel].trim().is_empty() {
        return None;
    }
    let mut includes = Vec::new();
    let mut body_before_entry = String::with_capacity(bindings_start);
    for line in rest[..bindings_start].lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("#include") {
            includes.push(trimmed);
        } else if trimmed == "using namespace metal;" {
            continue;
        } else {
            body_before_entry.push_str(line);
            body_before_entry.push('\n');
        }
    }
    Some(ParsedMaterialUnit {
        pragma_prefix,
        bindings_block,
        includes,
        body_before_entry,
        entry_tail,
    })
}

fn plan_material_batches<'a>(
    sorted: &[(&'a str, &'a str, wgt::ShaderMathMode)],
    workers: usize,
) -> Vec<Vec<(&'a str, &'a str, wgt::ShaderMathMode)>> {
    if sorted.is_empty() {
        return Vec::new();
    }
    let workers = workers.max(1);
    let mut groups: std::collections::BTreeMap<
        (wgt::ShaderMathMode, String, String),
        Vec<(&'a str, &'a str, wgt::ShaderMathMode)>,
    > = std::collections::BTreeMap::new();
    let mut unbatchable: Vec<(&'a str, &'a str, wgt::ShaderMathMode)> = Vec::new();
    for &(name, source, math_mode) in sorted {
        if let Some(parsed) = parse_material_unit(name, source) {
            groups
                .entry((
                    math_mode,
                    parsed.pragma_prefix.to_owned(),
                    parsed.bindings_block.to_owned(),
                ))
                .or_default()
                .push((name, source, math_mode));
        } else {
            unbatchable.push((name, source, math_mode));
        }
    }
    let mut batches = Vec::new();
    for unit in unbatchable {
        batches.push(vec![unit]);
    }
    for (_, group) in groups {
        let target_chunks = workers.min(group.len());
        let base_size = group.len() / target_chunks;
        let extra = group.len() % target_chunks;
        let mut offset = 0;
        for chunk_idx in 0..target_chunks {
            let count = base_size + usize::from(chunk_idx < extra);
            let slice = &group[offset..offset + count];
            offset += count;
            let mut current = Vec::new();
            let mut current_bytes = 0usize;
            for &(name, source, math_mode) in slice {
                if !current.is_empty()
                    && current_bytes.saturating_add(source.len()) > MAX_MATERIAL_BATCH_BYTES
                {
                    batches.push(core::mem::take(&mut current));
                    current_bytes = 0;
                }
                current.push((name, source, math_mode));
                current_bytes = current_bytes.saturating_add(source.len());
            }
            if !current.is_empty() {
                batches.push(current);
            }
        }
    }
    batches
}

fn combine_material_batch(units: &[(&str, &str, wgt::ShaderMathMode)]) -> Option<String> {
    if units.len() < 2 {
        return None;
    }
    let math_mode = units[0].2;
    if units.iter().any(|&(_, _, mode)| mode != math_mode) {
        return None;
    }
    let mut parsed = Vec::with_capacity(units.len());
    for &(name, source, _) in units {
        parsed.push((name, parse_material_unit(name, source)?));
    }
    let pragma_prefix = parsed[0].1.pragma_prefix;
    let bindings_block = parsed[0].1.bindings_block;
    let mut includes = Vec::new();
    let mut seen_includes = std::collections::HashSet::new();
    let mut total_len = pragma_prefix.len() + bindings_block.len() + 256;
    for (_, unit) in &parsed {
        if unit.pragma_prefix != pragma_prefix || unit.bindings_block != bindings_block {
            return None;
        }
        for &inc in &unit.includes {
            if seen_includes.insert(inc) {
                includes.push(inc);
                total_len += inc.len() + 1;
            }
        }
        total_len += unit.body_before_entry.len() + unit.entry_tail.len() + 256;
    }
    let mut out = String::with_capacity(total_len);
    out.push_str(pragma_prefix);
    for inc in includes {
        out.push_str(inc);
        out.push('\n');
    }
    out.push_str("using namespace metal;\n");
    out.push_str(bindings_block);
    for (idx, (name, unit)) in parsed.into_iter().enumerate() {
        use core::fmt::Write as _;
        let _ = writeln!(out, "namespace vork_batch_{idx} {{");
        out.push_str(&unit.body_before_entry);
        out.push_str(
            "inline void evaluate(thread void* payload, thread const VorkBindings* bindings)\n{",
        );
        out.push_str(unit.entry_tail);
        out.push_str("\n}\n");
        let _ = writeln!(
            out,
            "[[visible]] void {name}(thread void* payload, thread const VorkBindings* bindings) {{ vork_batch_{idx}::evaluate(payload, bindings); }}"
        );
    }
    Some(out)
}

/// Metal caller and function-table descriptor inputs. Slot numbers index
/// distinct linked functions in first-occurrence order, including aliases.
#[derive(Debug)]
pub struct StageTables {
    distinct: Vec<usize>,
    slots: Vec<Option<usize>>,
    visible_count: usize,
    stack_depth: Option<usize>,
    intersection: Option<(&'static str, usize, usize)>,
}

impl StageTables {
    pub const INTERSECTION_BUFFER: usize = 29;
    pub const MATERIAL_BUFFER: usize = 30;

    /// Stable encoding of the Metal function-table layout for setup archives.
    pub fn archive_descriptor(&self) -> Vec<u8> {
        fn number(bytes: &mut Vec<u8>, value: usize) {
            bytes.extend_from_slice(&(value as u64).to_le_bytes());
        }

        let mut bytes = b"metal-stage-tables-v1\0".to_vec();
        number(&mut bytes, self.distinct.len());
        for &index in &self.distinct {
            number(&mut bytes, index);
        }
        number(&mut bytes, self.slots.len());
        for &index in &self.slots {
            number(&mut bytes, index.unwrap_or(usize::MAX));
        }
        number(&mut bytes, self.visible_count);
        bytes.push(u8::from(self.stack_depth.is_some()));
        if let Some(depth) = self.stack_depth {
            number(&mut bytes, depth);
        }
        bytes.push(u8::from(self.intersection.is_some()));
        if let Some((name, count, slot)) = self.intersection {
            number(&mut bytes, name.len());
            bytes.extend_from_slice(name.as_bytes());
            number(&mut bytes, count);
            number(&mut bytes, slot);
        }
        number(&mut bytes, Self::INTERSECTION_BUFFER);
        number(&mut bytes, Self::MATERIAL_BUFFER);
        bytes
    }

    pub fn new(entry: &str, units: Option<&[MaterialUnit]>) -> Self {
        let (distinct, slots) = material_link_slots(units.unwrap_or_default());
        Self {
            visible_count: units.map_or(0, |_| slots.len().max(1)),
            stack_depth: units.map(|_| 2),
            intersection: (entry == "path_raygen").then_some(("vork_triangle_coverage", 1, 0)),
            distinct, slots,
        }
    }
}

type DeviceResult<T> = Result<T, crate::DeviceError>;

// Tier-2 argument buffers contain one 64-bit resource ID or device address per
// declared slot, even when PARTIALLY_BOUND_BINDING_ARRAY supplies only a prefix.
fn new_argument_buffer(
    count: core::num::NonZeroU32,
    allocate: impl FnOnce(usize, MTLResourceOptions) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
) -> DeviceResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
    allocate(
        size_of::<MTLResourceID>() * count.get() as usize,
        MTLResourceOptions::HazardTrackingModeUntracked | MTLResourceOptions::StorageModeShared,
    )
    .ok_or(crate::DeviceError::OutOfMemory)
}

fn fill_argument_buffer_tail<T: Copy>(contents: &mut [T], supplied: usize) {
    // Core rejects empty binding arrays. Reuse a supplied, already tracked
    // resource so every tail slot has a valid handle, including samplers.
    assert!(supplied > 0 && supplied <= contents.len());
    let fallback = contents[0];
    contents[supplied..].fill(fallback);
}

struct CompiledShader {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// Bytes of source behind `library`: what compiling a pipeline state from it is charged.
    source_bytes: u64,
    function: Retained<ProtocolObject<dyn MTLFunction>>,
    wg_size: MTLSize,
    wg_memory_sizes: Vec<u32>,

    /// Bindings of WGSL `storage` globals that contain variable-sized arrays.
    ///
    /// In order to implement bounds checks and the `arrayLength` function for
    /// WGSL runtime-sized arrays, we pass the entry point a struct with a
    /// member for each global variable that contains such an array. That member
    /// is a `u32` holding the variable's total size in bytes---which is simply
    /// the size of the `Buffer` supplying that variable's contents for the
    /// draw call.
    sized_bindings: Vec<naga::ResourceBinding>,

    immutable_buffer_mask: usize,
}

fn create_stencil_desc(
    face: &wgt::StencilFaceState,
    read_mask: u32,
    write_mask: u32,
) -> Retained<MTLStencilDescriptor> {
    let desc = MTLStencilDescriptor::new();
    desc.setStencilCompareFunction(conv::map_compare_function(face.compare));
    desc.setReadMask(read_mask);
    desc.setWriteMask(write_mask);
    desc.setStencilFailureOperation(conv::map_stencil_op(face.fail_op));
    desc.setDepthFailureOperation(conv::map_stencil_op(face.depth_fail_op));
    desc.setDepthStencilPassOperation(conv::map_stencil_op(face.pass_op));
    desc
}

fn create_depth_stencil_desc(
    state: &wgt::DepthStencilState,
) -> Retained<MTLDepthStencilDescriptor> {
    let desc = MTLDepthStencilDescriptor::new();
    desc.setDepthCompareFunction(conv::map_compare_function(
        state.depth_compare.unwrap_or_default(),
    ));
    desc.setDepthWriteEnabled(state.depth_write_enabled.unwrap_or_default());
    let s = &state.stencil;
    if s.is_enabled() {
        let front_desc = create_stencil_desc(&s.front, s.read_mask, s.write_mask);
        desc.setFrontFaceStencil(Some(&front_desc));
        let back_desc = create_stencil_desc(&s.back, s.read_mask, s.write_mask);
        desc.setBackFaceStencil(Some(&back_desc));
    }
    desc
}

pub(crate) fn tlas_instance_layout() -> crate::TlasInstanceLayout {
    crate::TlasInstanceLayout {
        stride: size_of::<MTLIndirectAccelerationStructureInstanceDescriptor>() as u32,
        transform: [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11],
        custom_index: (core::mem::offset_of!(MTLIndirectAccelerationStructureInstanceDescriptor, userID) / 4) as u32,
        mask: (core::mem::offset_of!(MTLIndirectAccelerationStructureInstanceDescriptor, mask) / 4) as u32,
        mask_shift: 0,
        triangle_flags: (core::mem::offset_of!(MTLIndirectAccelerationStructureInstanceDescriptor, options) / 4) as u32,
        disable_triangle_culling: MTLAccelerationStructureInstanceOptions::DisableTriangleCulling.bits(),
        force_non_opaque: MTLAccelerationStructureInstanceOptions::NonOpaque.bits(),
    }
}

pub(crate) fn tlas_instance_to_bytes(instance: TlasInstance) -> Vec<u8> {
    let temp = MTLIndirectAccelerationStructureInstanceDescriptor {
        transformationMatrix: MTLPackedFloat4x3 {
            columns: [
                MTLPackedFloat3 {
                    x: instance.transform[0],
                    y: instance.transform[4],
                    z: instance.transform[8],
                },
                MTLPackedFloat3 {
                    x: instance.transform[1],
                    y: instance.transform[5],
                    z: instance.transform[9],
                },
                MTLPackedFloat3 {
                    x: instance.transform[2],
                    y: instance.transform[6],
                    z: instance.transform[10],
                },
                MTLPackedFloat3 {
                    x: instance.transform[3],
                    y: instance.transform[7],
                    z: instance.transform[11],
                },
            ],
        },
        options: MTLAccelerationStructureInstanceOptions::None,
        mask: instance.mask as u32,
        intersectionFunctionTableOffset: 0,
        userID: instance.custom_data,
        accelerationStructureID: unsafe { MTLResourceID::from_raw(instance.blas_address) },
    };

    wgt::bytemuck_wrapper!(unsafe struct Desc(MTLIndirectAccelerationStructureInstanceDescriptor));

    bytemuck::bytes_of(&Desc::wrap(temp)).to_vec()
}

/// A unique temporary path for binary archive bytes handed between Metal and wgpu.
fn archive_path() -> std::path::PathBuf {
    static NEXT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    let next = NEXT.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    std::env::var_os("VORK_METAL_ARCHIVE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(alloc::format!("wgpu-metal-archive-{}-{next}.bin", std::process::id()))
}

fn file_url(path: &std::path::Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

type BinaryArchive = ProtocolObject<dyn MTLBinaryArchive>;
type AddPipeline = dyn Fn(&BinaryArchive) -> Result<(), Retained<NSError>>;

#[derive(Debug)]
pub(super) struct Archives {
    writable: Option<Retained<BinaryArchive>>,
    sealed: Vec<Retained<BinaryArchive>>,
    lookup: Retained<NSArray<BinaryArchive>>,
}

impl Archives {
    fn new(sealed: Vec<Retained<BinaryArchive>>, writable: Option<Retained<BinaryArchive>>) -> Self {
        let archives = sealed.iter().chain(writable.iter()).cloned().collect::<Vec<_>>();
        Self { writable, sealed, lookup: NSArray::from_retained_slice(&archives) }
    }
}

pub(super) struct ArchiveAddition {
    label: Option<String>,
    source_bytes: u64,
    add: alloc::rc::Rc<AddPipeline>,
    first_failure: Option<compile_admission::Failure>,
    capture: Option<ArchivePipeline>,
}

// The descriptor and its closure are only called under the cache's files lock.
unsafe impl Send for ArchiveAddition {}

impl core::fmt::Debug for ArchiveAddition {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ArchiveAddition").field("label", &self.label).finish()
    }
}

#[derive(Clone, Copy)]
enum Recording {
    Accepted,
    Refused,
}

fn record_pipeline(
    add: &(impl Fn(&BinaryArchive) -> Result<(), Retained<NSError>> + ?Sized),
    archive: &BinaryArchive,
    label: Option<&str>,
) -> Result<Recording, compile_admission::Failure> {
    match add(archive) {
        Ok(()) => Ok(Recording::Accepted),
        Err(error) => {
            let failure = compile_admission::Failure::new(&error, format!("{error:?}"));
            if !failure.is_interrupted() && is_archive_refusal(&error) {
                failure.warn_archive_refusal(label);
                Ok(Recording::Refused)
            } else {
                Err(failure)
            }
        }
    }
}

impl ArchiveAddition {
    fn record(&mut self, archive: &Retained<BinaryArchive>, admission: &compile_admission::Admission) -> Result<Recording, String> {
        let archive = archive.clone();
        let add = self.add.clone();
        let label = self.label.clone();
        let work = compile_admission::Deferred::new(self.label.as_deref(), self.source_bytes, move || {
            record_pipeline(&*add, &archive, label.as_deref())
        });
        let work = match self.first_failure.take() {
            Some(failure) if failure.is_interrupted() => work.after_interruption(failure),
            Some(failure) => return Err(failure.message),
            None => work,
        };
        admission.record_one(work).map_err(|error| format!("recording {:?}: {error}", self.label))
    }

    fn resolve(&self, admission: ArchiveAdmission) {
        if let Some(capture) = &self.capture {
            capture.set(admission);
        }
    }
}

impl super::PipelineCache {
    fn lookup(&self) -> Retained<NSArray<BinaryArchive>> {
        self.archives.read().lookup.clone()
    }

    // The caller holds files and has released its compilation permit.
    fn record_deferred(&self, archive: &Retained<BinaryArchive>, admission: &compile_admission::Admission) -> Result<(), String> {
        let mut deferred = core::mem::take(&mut *self.deferred.lock()).into_iter();
        let mut pending = self.pending.lock();
        while let Some(mut addition) = deferred.next() {
            match addition.record(archive, admission) {
                Ok(Recording::Accepted) => {
                    log::debug!("Metal binary archive accepted {:?} (deferred)", addition.label);
                    pending.push(addition);
                }
                Ok(Recording::Refused) => {
                    addition.resolve(ArchiveAdmission::Excluded);
                    self.coverage.lock().excluded += 1;
                }
                Err(error) => {
                    let mut queued = self.deferred.lock();
                    queued.push(addition);
                    queued.extend(deferred);
                    return Err(error);
                }
            }
        }
        Ok(())
    }
}

/// Create a pipeline through a binary archive. A hit loads the stored binary
/// without compiling, so it is not admitted. A miss compiles exactly as without
/// an archive, under the process's compile admission, then records the result
/// in the archive so the next process that supplies the serialized archive hits,
/// It never waits for a serialization: an addition that
/// meets one is deferred to whoever next holds the archive's lock, the next
/// serialization included, and is recorded there under its own admission.
fn through_archive<P>(
    cache: Option<&super::PipelineCache>,
    admission: &compile_admission::Admission,
    label: crate::Label<'_>,
    source_bytes: u64,
    create: impl Fn(Option<&NSArray<ProtocolObject<dyn MTLBinaryArchive>>>, MTLPipelineOption) -> Result<P, Retained<NSError>>,
    add: impl Fn(&ProtocolObject<dyn MTLBinaryArchive>) -> Result<(), Retained<NSError>> + Clone + 'static,
) -> Result<P, String> {
    let compile = || {
        create(None, MTLPipelineOption::empty())
            .map_err(|error| compile_admission::Failure::new(&error, alloc::format!("{error:?}")))
    };
    let capture = super::capture_archive_pipeline();
    let Some(cache) = cache else {
        if let Some(capture) = &capture {
            capture.set(ArchiveAdmission::Excluded);
        }
        return admission.compile(label, source_bytes, compile);
    };
    // A recipe can only take credit for a hit from a sealed segment. The
    // writable segment can still be dropped by Metal on export.
    let lookup = if capture.is_some() {
        NSArray::from_retained_slice(&cache.archives.read().sealed)
    } else {
        cache.lookup()
    };
    if !lookup.is_empty() {
        if let Ok(pipeline) = create(Some(&lookup), MTLPipelineOption::FailOnBinaryArchiveMiss) {
            crate::pipeline_cache_probe::record(true);
            if let Some(capture) = &capture {
                capture.set(ArchiveAdmission::Archived);
            }
            return Ok(pipeline);
        }
    }
    crate::pipeline_cache_probe::record(false);

    // A recording failure leaves the live pipeline usable. Pass it to the
    // checkpoint, which owns recording retries and reports any failure.
    admission.compile(label, source_bytes, || {
        let pipeline = compile()?;
        let mut addition = ArchiveAddition {
            label: label.map(String::from),
            source_bytes,
            add: alloc::rc::Rc::new(add.clone()),
            first_failure: None,
            capture: capture.clone(),
        };
        let defer = |addition| cache.deferred.lock().push(addition);
        let Some(_guard) = cache.files.try_lock() else {
            defer(addition);
            return Ok(pipeline);
        };
        let Some(archive) = cache.archives.read().writable.clone() else {
            defer(addition);
            return Ok(pipeline);
        };
        match record_pipeline(&add, &archive, label) {
            Ok(Recording::Accepted) => {
                log::debug!("Metal binary archive accepted {label:?}");
                cache.pending.lock().push(addition);
            }
            Ok(Recording::Refused) => {
                addition.resolve(ArchiveAdmission::Excluded);
                cache.coverage.lock().excluded += 1;
            }
            Err(failure) => {
                addition.first_failure = Some(failure);
                defer(addition);
            }
        }
        Ok(pipeline)
    })
}

impl super::PipelineCache {
    fn invalidate_writable(&self) {
        let mut archives = self.archives.write();
        *archives = Archives::new(archives.sealed.clone(), None);
    }
}

fn new_archive(device: &ProtocolObject<dyn MTLDevice>) -> Result<Retained<BinaryArchive>, Retained<NSError>> {
    device.newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new())
}

fn serialize_archive(archive: &BinaryArchive) -> Result<std::path::PathBuf, Retained<NSError>> {
    let path = archive_path();
    if let Err(error) = archive.serializeToURL_error(&file_url(&path)) {
        let _ = std::fs::remove_file(&path);
        return Err(error);
    }
    Ok(path)
}

fn archive_error(error: &NSError, code: MTLBinaryArchiveError) -> bool {
    &*error.domain() == unsafe { MTLBinaryArchiveDomain } && error.code() as usize == code.0
}

fn is_archive_refusal(error: &NSError) -> bool {
    archive_error(error, MTLBinaryArchiveError::CompilationFailure)
}

fn can_replay_archive(error: &NSError) -> bool {
    // UnexpectedElement can be an interaction between otherwise valid
    // descriptors. Only a singleton CompilationFailure is a refusal.
    is_archive_refusal(error) || archive_error(error, MTLBinaryArchiveError::UnexpectedElement)
}

fn recover_archives(
    device: &ProtocolObject<dyn MTLDevice>,
    admission: &compile_admission::Admission,
    pending: &mut [ArchiveAddition],
    excluded: &mut [bool],
    recovered: &mut Vec<(Retained<BinaryArchive>, std::path::PathBuf)>,
    serialize: &impl Fn(&BinaryArchive, &[ArchiveAddition]) -> Result<std::path::PathBuf, Retained<NSError>>,
) -> Result<(), String> {
    let archive = new_archive(device).map_err(|error| format!("creating a replay archive: {error:?}"))?;
    for (addition, excluded) in pending.iter_mut().zip(excluded.iter_mut()) {
        if !*excluded {
            *excluded = matches!(addition.record(&archive, admission)?, Recording::Refused);
        }
    }
    if excluded.iter().all(|excluded| *excluded) {
        return Ok(());
    }
    match serialize(&archive, pending) {
        Ok(path) => {
            recovered.push((archive, path));
            Ok(())
        }
        Err(error) if pending.len() > 1 && can_replay_archive(&error) => {
            let middle = pending.len() / 2;
            let (left, right) = pending.split_at_mut(middle);
            let (left_excluded, right_excluded) = excluded.split_at_mut(middle);
            recover_archives(device, admission, left, left_excluded, recovered, serialize)?;
            recover_archives(device, admission, right, right_excluded, recovered, serialize)
        }
        Err(error) if pending.len() == 1 && is_archive_refusal(&error) => {
            let failure = compile_admission::Failure::new(&error, format!("{error:?}"));
            if failure.is_interrupted() {
                return Err(format!("serializing a singleton replay: {error:?}"));
            }
            failure.warn_archive_refusal(pending[0].label.as_deref());
            excluded[0] = true;
            Ok(())
        }
        Err(error) => Err(format!("serializing a replay archive: {error:?}")),
    }
}

/// FNV-1a over the inputs, seeded so two seeds give 16 independent bytes.
fn fnv(seed: u64, parts: &[&[u8]]) -> u64 {
    parts.iter().flat_map(|part| part.iter().chain(&[0xff])).fold(seed, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

impl super::Device {
    /// Serialize native allocation with resource creation when the worker has an allowance.
    pub fn admit_memory(&self, label: Option<&str>, bytes: impl FnOnce() -> u64)
        -> DeviceResult<Option<parking_lot::MutexGuard<'static, ()>>>
    {
        let Some(limit) = crate::worker_memory::limit() else { return Ok(None); };
        static ALLOCATING: Mutex<()> = Mutex::new(());
        let guard = ALLOCATING.lock();
        self.check_worker_memory(limit, label, bytes())?;
        Ok(Some(guard))
    }

    fn check_worker_memory(&self, limit: u64, label: Option<&str>, bytes: u64) -> DeviceResult<()> {
        let device = &self.shared.device;
        let used = device.currentAllocatedSize() as u64;
        let ceiling = limit.min(device.recommendedMaxWorkingSetSize() as u64);
        let free = ceiling.saturating_sub(used);
        if used > ceiling || bytes > free {
            return Err(crate::DeviceError::AllocationOutOfMemory(alloc::format!(
                "{:?} needs {bytes} bytes, {free} bytes available after {used} bytes allocated within GPU memory budget of {limit} bytes",
                label.unwrap_or("Metal resource"))));
        }
        Ok(())
    }

    fn texture_descriptor(&self, desc: &crate::TextureDescriptor) -> Retained<MTLTextureDescriptor> {
        let mtl_format = self
        .shared
            .private_texture_format_caps
            .map_format(desc.format);

        let descriptor = MTLTextureDescriptor::new();

        let mtl_type = match desc.dimension {
            wgt::TextureDimension::D1 => MTLTextureType::Type1D,
            wgt::TextureDimension::D2 => {
                if desc.sample_count > 1 {
                    unsafe { descriptor.setSampleCount(desc.sample_count as usize) };
                    MTLTextureType::Type2DMultisample
                } else if desc.size.depth_or_array_layers > 1 {
                    unsafe {
                        descriptor.setArrayLength(desc.size.depth_or_array_layers as usize)
                    };
                    MTLTextureType::Type2DArray
                } else {
                    MTLTextureType::Type2D
                }
            }
            wgt::TextureDimension::D3 => {
                unsafe { descriptor.setDepth(desc.size.depth_or_array_layers as usize) };
                MTLTextureType::Type3D
            }
        };

        let mtl_storage_mode = if desc.usage.contains(wgt::TextureUses::TRANSIENT)
            && self.shared.private_caps.supports_memoryless_storage
        {
            MTLStorageMode::Memoryless
        } else {
            MTLStorageMode::Private
        };

        descriptor.setTextureType(mtl_type);
        unsafe { descriptor.setWidth(desc.size.width as usize) };
        unsafe { descriptor.setHeight(desc.size.height as usize) };
        unsafe { descriptor.setMipmapLevelCount(desc.mip_level_count as usize) };
        descriptor.setPixelFormat(mtl_format);
        descriptor.setUsage(conv::map_texture_usage(desc.format, desc.usage));
        descriptor.setStorageMode(mtl_storage_mode);

        descriptor
    }

    /// Scope the visible functions to this synchronous path pipeline request.
    pub fn with_stage_materials<T>(&self, units: Vec<MaterialUnit>, create: impl FnOnce() -> T) -> T {
        self.pending_materials.with(units, create)
    }

    fn material_function_from_library(
        library: &ProtocolObject<dyn MTLLibrary>,
        name: &str,
        source_bytes: u64,
    ) -> Result<Retained<ProtocolObject<dyn MTLFunction>>, String> {
        use objc2_metal::{MTLFunctionDescriptor, MTLFunctionOptions};
        let descriptor = MTLFunctionDescriptor::new();
        descriptor.setName(Some(&NSString::from_str(name)));
        descriptor.setOptions(MTLFunctionOptions::CompileToBinary);
        // A device-wide binary archive also retains each added function's bitcode.
        // Independently edited units belong to their linked tables.
        compile_admission::service().compile(Some("material function"), source_bytes, || {
            library.newFunctionWithDescriptor_error(&descriptor)
                .map_err(|error| compile_admission::Failure::new(&error, format!("{error:?}")))
        })
    }

    fn compile_material_units(
        &self,
        units: &[MaterialUnit],
        distinct: &[usize],
    ) -> Result<
        (
            std::collections::HashMap<super::MaterialFunctionKey, Retained<ProtocolObject<dyn MTLFunction>>>,
            usize,
        ),
        String,
    > {
        let mut resolved = std::collections::HashMap::with_capacity(distinct.len());
        let mut wait_for: Vec<(super::MaterialFunctionKey, Arc<super::InFlightMaterial>)> = Vec::new();
        let mut to_compile: Vec<(&str, &str, wgt::ShaderMathMode, Arc<super::InFlightMaterial>)> = Vec::new();
        {
            let mut cache = self.material_functions.lock();
            for &index in distinct {
                let unit = &units[index];
                let key = (unit.name.clone(), unit.math_mode);
                if let Some(entry) = cache.cached.get(&key) {
                    resolved.insert(key, entry.raw.clone());
                } else if let Some(flight) = cache.in_flight.get(&key) {
                    wait_for.push((key, Arc::clone(flight)));
                } else {
                    let flight = Arc::new(super::InFlightMaterial {
                        result: std::sync::Mutex::new(None),
                        ready: std::sync::Condvar::new(),
                    });
                    cache.in_flight.insert(key, Arc::clone(&flight));
                    to_compile.push((unit.name.as_str(), unit.source.as_str(), unit.math_mode, flight));
                }
            }
        }

        // Ensure every in-flight entry is always removed and notified, even on error or panic.
        struct InFlightGuard<'a> {
            cache: &'a Mutex<super::MaterialFunctionCache>,
            entries: Vec<(super::MaterialFunctionKey, Arc<super::InFlightMaterial>)>,
            completed: std::collections::HashMap<
                super::MaterialFunctionKey,
                Result<Retained<ProtocolObject<dyn MTLFunction>>, String>,
            >,
        }
        impl Drop for InFlightGuard<'_> {
            fn drop(&mut self) {
                if self.entries.is_empty() {
                    return;
                }
                {
                    let mut cache = self.cache.lock();
                    for (key, _) in &self.entries {
                        cache.in_flight.remove(key);
                    }
                }
                for (key, flight) in &self.entries {
                    let outcome = self.completed.remove(key).unwrap_or_else(|| {
                        Err("material compilation aborted before producing function".to_owned())
                    });
                    let mut slot = flight.result.lock().unwrap_or_else(|e| e.into_inner());
                    *slot = Some(outcome);
                    flight.ready.notify_all();
                }
            }
        }

        let built = to_compile.len();
        if !to_compile.is_empty() {
            let mut guard = InFlightGuard {
                cache: &self.material_functions,
                entries: to_compile
                    .iter()
                    .map(|(name, _, math_mode, flight)| (((*name).to_owned(), *math_mode), Arc::clone(flight)))
                    .collect(),
                completed: std::collections::HashMap::with_capacity(built),
            };
            // Sort deterministically by function name and math mode so batched MTLLibrary inputs
            // stay stable across processes and hit the system Metal shader cache.
            let mut sorted: Vec<(&str, &str, wgt::ShaderMathMode)> = to_compile
                .iter()
                .map(|&(name, source, math_mode, _)| (name, source, math_mode))
                .collect();
            sorted.sort_unstable_by_key(|&(name, _, math_mode)| (name, math_mode));
            let workers = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(12)
                .min(built);
            let batches = plan_material_batches(&sorted, workers);

            struct WorkQueue<'a> {
                lib_batches: std::collections::VecDeque<Vec<(&'a str, &'a str, wgt::ShaderMathMode)>>,
                bin_jobs: std::collections::VecDeque<(
                    Retained<ProtocolObject<dyn MTLLibrary>>,
                    &'a str,
                    wgt::ShaderMathMode,
                    u64,
                )>,
                active_libs: usize,
                failed: Option<String>,
            }
            let queue = std::sync::Mutex::new(WorkQueue {
                lib_batches: batches.into(),
                bin_jobs: std::collections::VecDeque::new(),
                active_libs: 0,
                failed: None,
            });
            let wake = std::sync::Condvar::new();
            let compiled = Mutex::new(std::collections::HashMap::with_capacity(built));

            enum Job<'a> {
                Lib(Vec<(&'a str, &'a str, wgt::ShaderMathMode)>),
                Bin(Retained<ProtocolObject<dyn MTLLibrary>>, &'a str, wgt::ShaderMathMode, u64),
            }

            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| loop {
                        let job = {
                            let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if q.failed.is_some() {
                                    return;
                                }
                                if let Some(batch) = q.lib_batches.pop_front() {
                                    q.active_libs += 1;
                                    break Some(Job::Lib(batch));
                                }
                                if let Some((lib, name, math_mode, bytes)) = q.bin_jobs.pop_front() {
                                    break Some(Job::Bin(lib, name, math_mode, bytes));
                                }
                                if q.active_libs == 0 {
                                    break None;
                                }
                                q = wake.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        let Some(job) = job else { return };
                        match job {
                            Job::Lib(batch) => {
                                let outcome: Result<
                                    Vec<(Retained<ProtocolObject<dyn MTLLibrary>>, &str, wgt::ShaderMathMode, u64)>,
                                    String,
                                > = autoreleasepool(|_| {
                                    if batch.len() >= 2 {
                                        if let Some(combined) = combine_material_batch(&batch) {
                                            if let Ok(lib) = self.compile_passthrough_msl(
                                                Some("batched material library"),
                                                &combined,
                                                batch[0].2,
                                            ) {
                                                return Ok(batch
                                                    .iter()
                                                    .map(|&(name, source, math_mode)| {
                                                        (lib.clone(), name, math_mode, source.len() as u64)
                                                    })
                                                    .collect());
                                            }
                                        }
                                    }
                                    let mut individual = Vec::with_capacity(batch.len());
                                    for &(name, source, math_mode) in &batch {
                                        let lib = self.compile_passthrough_msl(
                                            Some("separate material"),
                                            source,
                                            math_mode,
                                        )?;
                                        individual.push((lib, name, math_mode, source.len() as u64));
                                    }
                                    Ok(individual)
                                });
                                let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                                q.active_libs -= 1;
                                match outcome {
                                    Ok(items) => q.bin_jobs.extend(items),
                                    Err(err) => {
                                        if q.failed.is_none() {
                                            q.failed = Some(err);
                                        }
                                    }
                                }
                                wake.notify_all();
                            }
                            Job::Bin(lib, name, math_mode, bytes) => {
                                let result = autoreleasepool(|_| {
                                    Self::material_function_from_library(&lib, name, bytes)
                                });
                                match result {
                                    Ok(function) => {
                                        compiled.lock().insert((name.to_owned(), math_mode), function);
                                    }
                                    Err(err) => {
                                        let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                                        if q.failed.is_none() {
                                            q.failed = Some(err);
                                        }
                                        wake.notify_all();
                                        return;
                                    }
                                }
                            }
                        }
                    });
                }
            });

            let failed = queue.into_inner().unwrap_or_else(|e| e.into_inner()).failed;
            let compiled = compiled.into_inner();
            if let Some(err) = failed {
                for (key, function) in compiled {
                    guard.completed.insert(key, Ok(function));
                }
                for (key, _) in &guard.entries {
                    guard.completed.entry(key.clone()).or_insert_with(|| Err(err.clone()));
                }
                return Err(err);
            }
            for (key, function) in compiled {
                guard.completed.insert(key.clone(), Ok(function.clone()));
                resolved.insert(key, function);
            }
            drop(guard);
        }

        for (key, flight) in wait_for {
            let mut slot = flight.result.lock().unwrap_or_else(|e| e.into_inner());
            let outcome = loop {
                if let Some(outcome) = slot.as_ref() {
                    break outcome.clone();
                }
                slot = flight.ready.wait(slot).unwrap_or_else(|e| e.into_inner());
            };
            resolved.insert(key, outcome?);
        }

        Ok((resolved, built))
    }

    fn try_packaged_library(
        &self,
        label: crate::Label<'_>,
        source: &str,
        math_mode: wgt::ShaderMathMode,
    ) -> Option<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let packaged = super::PACKAGED_LIBRARY.get().and_then(|load| load(source, math_mode))?;
        match packaged.and_then(|bytes| {
            super::library_from_metallib::new_library_from_metallib_bytes(&self.shared.device, &bytes)
                .map_err(|_| ())
        }) {
            Ok(library) => {
                log::debug!("Loaded packaged Metal library for {label:?}");
                if std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some() {
                    diagnostic!("Metal library packaged {label:?} bytes={}", source.len());
                }
                Some(library)
            }
            Err(_) => {
                static WARNING: std::sync::Once = std::sync::Once::new();
                WARNING.call_once(|| diagnostic!("warning: could not load a packaged Metal shader library, recompiling from source"));
                None
            }
        }
    }

    fn compile_passthrough_msl(
        &self,
        label: crate::Label<'_>,
        source: &str,
        math_mode: wgt::ShaderMathMode,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
        if let Some(library) = self.try_packaged_library(label, source, math_mode) {
            return Ok(library);
        }
        if std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some() {
            diagnostic!("Metal library source {label:?} bytes={}", source.len());
        }
        let options = MTLCompileOptions::new();
        // Match Naga modules: honor invariant vertex positions in passthrough MSL.
        if available!(macos = 11.0, ios = 13.0, tvos = 14.0, visionos = 1.0) {
            options.setPreserveInvariance(true);
        }
        // metal_stdlib picks its function implementations (sqrt, rsqrt, trig,
        // normalize...) from the compile options, independently of any source
        // pragmas. Fast ones carry fast-math flags, so their results depend on
        // the surrounding code. A module whose descriptor requests safe math
        // compiles with MTLMathMode::Safe and precise FP32 library functions.
        if math_mode.is_safe() {
            if available!(macos = 15.0, ios = 18.0, tvos = 18.0, visionos = 2.0) {
                options.setMathMode(objc2_metal::MTLMathMode::Safe);
                options.setMathFloatingPointFunctions(
                    objc2_metal::MTLMathFloatingPointFunctions::Precise,
                );
            } else {
                #[allow(deprecated)]
                options.setFastMathEnabled(false);
            }
        }
        // Obtain the device from shared
        let device = &self.shared.device;
        let source_string = NSString::from_str(source);
        compile_admission::service().compile(label, source.len() as u64, || {
            device
                .newLibraryWithSource_options_error(&source_string, Some(&options))
                .map_err(|e| compile_admission::Failure::new(&e, format!("MSL: {e:?}")))
        })
    }

    fn load_shader(
        &self,
        stage: &crate::ProgrammableStage<super::ShaderModule>,
        vertex_buffer_mappings: &[naga::back::msl::VertexBufferMapping],
        layout: &super::PipelineLayout,
        primitive_class: MTLPrimitiveTopologyClass,
        naga_stage: naga::ShaderStage,
        label: crate::Label<'_>,
    ) -> Result<CompiledShader, crate::PipelineError> {
        match stage.module.source {
            ShaderModuleSource::Naga(ref naga_shader) => {
                let stage_bit = map_naga_stage(naga_stage);
                let ep_resources = &layout.per_stage_map[naga_stage];
                let lang_version = match self.shared.private_caps.msl_version {
                    #[allow(deprecated)]
                    MTLLanguageVersion::Version1_0 => (1, 0),
                    MTLLanguageVersion::Version1_1 => (1, 1),
                    MTLLanguageVersion::Version1_2 => (1, 2),
                    MTLLanguageVersion::Version2_0 => (2, 0),
                    MTLLanguageVersion::Version2_1 => (2, 1),
                    MTLLanguageVersion::Version2_2 => (2, 2),
                    MTLLanguageVersion::Version2_3 => (2, 3),
                    MTLLanguageVersion::Version2_4 => (2, 4),
                    MTLLanguageVersion::Version3_0 => (3, 0),
                    MTLLanguageVersion::Version3_1 => (3, 1),
                    MTLLanguageVersion::Version3_2 => (3, 2),
                    // Newer version, fall back to 3.2
                    _ => (3, 2),
                };
                let (module, module_info, source, info) = lower_naga_to_msl(
                    naga_shader,
                    stage.module.bounds_checks,
                    stage.entry_point,
                    stage.constants,
                    stage.zero_initialize_workgroup_memory,
                    ep_resources,
                    vertex_buffer_mappings,
                    matches!(primitive_class, MTLPrimitiveTopologyClass::Point),
                    naga_stage,
                    lang_version,
                )?;

                log::debug!(
                    "Naga generated shader for entry point '{}' and stage {:?}\n{}",
                    stage.entry_point,
                    naga_stage,
                    &source
                );

                let packaged = if self.shared.private_caps.msl_version == MTLLanguageVersion::Version3_2 {
                    self.try_packaged_library(label, &source, wgt::ShaderMathMode::Safe)
                } else {
                    None
                };
                let library = if let Some(library) = packaged {
                    library
                } else {
                    if std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some() {
                        diagnostic!("Metal library source {label:?} bytes={}", source.len());
                    }
                    let options = MTLCompileOptions::new();
                    options.setLanguageVersion(self.shared.private_caps.msl_version);
                    // WGSL defines no fast-math license, and SPIR-V backends do not
                    // reassociate it. Metal's default fast math let GPU-composed
                    // placements differ from the same CPU-authored transforms.
                    if available!(macos = 15.0, ios = 18.0, tvos = 18.0, visionos = 2.0) {
                        options.setMathMode(objc2_metal::MTLMathMode::Safe);
                        options.setMathFloatingPointFunctions(
                            objc2_metal::MTLMathFloatingPointFunctions::Precise,
                        );
                    } else {
                        #[allow(deprecated)]
                        options.setFastMathEnabled(false);
                    }

                    // https://developer.apple.com/documentation/metal/mtlcompileoptions/preserveinvariance
                    if available!(macos = 11.0, ios = 13.0, tvos = 14.0, visionos = 1.0) {
                        options.setPreserveInvariance(true);
                    }

                    let source_string = NSString::from_str(&source);
                    compile_admission::service()
                        .compile(label, source.len() as u64, || {
                            self.shared
                                .device
                                .newLibraryWithSource_options_error(&source_string, Some(&options))
                                .map_err(|err| compile_admission::Failure::new(&err, format!("Metal: {err}")))
                        })
                        .map_err(|err| {
                            log::debug!("Naga generated shader:\n{source}");
                            crate::PipelineError::Linkage(stage_bit, err)
                        })?
                };

                let ep_index = module
                    .entry_points
                    .iter()
                    .position(|ep| ep.stage == naga_stage && ep.name == stage.entry_point)
                    .ok_or(crate::PipelineError::EntryPoint(naga_stage))?;
                let ep = &module.entry_points[ep_index];
                let translated_ep_name = info.entry_point_names[0]
                    .as_ref()
                    .map_err(|e| crate::PipelineError::Linkage(stage_bit, format!("{e}")))?;

                let wg_size = MTLSize {
                    width: ep.workgroup_size[0] as _,
                    height: ep.workgroup_size[1] as _,
                    depth: ep.workgroup_size[2] as _,
                };

                let function = library
                    .newFunctionWithName(&NSString::from_str(translated_ep_name))
                    .ok_or_else(|| {
                        log::error!("Function '{translated_ep_name}' does not exist");
                        crate::PipelineError::EntryPoint(naga_stage)
                    })?;

                // collect sizes indices, immutable buffers, and work group memory sizes
                let ep_info = &module_info.get_entry_point(ep_index);
                let mut wg_memory_sizes = Vec::new();
                let mut sized_bindings = Vec::new();
                let mut immutable_buffer_mask = 0;
                for (var_handle, var) in module.global_variables.iter() {
                    match var.space {
                        naga::AddressSpace::WorkGroup => {
                            if !ep_info[var_handle].is_empty() {
                                let size = module.types[var.ty].inner.size(module.to_ctx());
                                wg_memory_sizes.push(size);
                            }
                        }
                        naga::AddressSpace::Uniform | naga::AddressSpace::Storage { .. } => {
                            let br = match var.binding {
                                Some(br) => br,
                                None => continue,
                            };
                            let storage_access_store = match var.space {
                                naga::AddressSpace::Storage { access } => {
                                    access.contains(naga::StorageAccess::STORE)
                                }
                                _ => false,
                            };

                            // check for an immutable buffer
                            if !ep_info[var_handle].is_empty() && !storage_access_store {
                                let slot = ep_resources.resources[&br].buffer.unwrap();
                                immutable_buffer_mask |= 1 << slot;
                            }

                            let mut dynamic_array_container_ty = var.ty;
                            if let naga::TypeInner::Struct { ref members, .. } =
                                module.types[var.ty].inner
                            {
                                dynamic_array_container_ty = members.last().unwrap().ty;
                            }
                            if let naga::TypeInner::Array {
                                size: naga::ArraySize::Dynamic,
                                ..
                            } = module.types[dynamic_array_container_ty].inner
                            {
                                sized_bindings.push(br);
                            }
                        }
                        _ => {}
                    }
                }

                Ok(CompiledShader {
                    library,
                    source_bytes: source.len() as u64,
                    function,
                    wg_size,
                    wg_memory_sizes,
                    sized_bindings,
                    immutable_buffer_mask,
                })
            }
            ShaderModuleSource::Passthrough(ref shader) => {
                let library = if let Some(source) = &shader.source {
                    let source = specialize_argument_arrays(source, &layout.argument_array_counts[naga_stage])
                        .map_err(|e| crate::PipelineError::Linkage(map_naga_stage(naga_stage), e))?;
                    self.compile_passthrough_msl(label, &source, shader.math_mode)
                        .map_err(|e| crate::PipelineError::Linkage(map_naga_stage(naga_stage), e))?
                } else {
                    shader.library.as_ref().unwrap().clone()
                };
                let function = library.newFunctionWithName(&NSString::from_str(stage.entry_point))
                    .ok_or(crate::PipelineError::EntryPoint(naga_stage))?;
                Ok(CompiledShader {
                    library,
                    source_bytes: shader.source_bytes,
                    function,
                    wg_size: MTLSize {
                        width: shader.num_workgroups.0 as usize,
                        height: shader.num_workgroups.1 as usize,
                        depth: shader.num_workgroups.2 as usize,
                    },
                    wg_memory_sizes: vec![],
                    sized_bindings: vec![],
                    immutable_buffer_mask: layout.immutable_buffers[naga_stage],
                })
            }
        }
    }

    fn set_buffers_mutability(
        buffers: &MTLPipelineBufferDescriptorArray,
        mut immutable_mask: usize,
    ) {
        while immutable_mask != 0 {
            let slot = immutable_mask.trailing_zeros();
            immutable_mask ^= 1 << slot;
            unsafe { buffers.objectAtIndexedSubscript(slot as usize) }
                .setMutability(MTLMutability::Immutable);
        }
    }

    pub unsafe fn texture_from_raw(
        raw: Retained<ProtocolObject<dyn MTLTexture>>,
        format: wgt::TextureFormat,
        raw_type: MTLTextureType,
        array_layers: u32,
        mip_levels: u32,
        copy_size: crate::CopyExtent,
    ) -> super::Texture {
        super::Texture {
            raw,
            format,
            raw_type,
            array_layers,
            mip_levels,
            copy_size,
        }
    }

    pub unsafe fn device_from_raw(
        raw: Retained<ProtocolObject<dyn MTLDevice>>,
        features: wgt::Features,
    ) -> super::Device {
        let capabilities_query = super::CapabilitiesQuery::new(&raw);
        let shared = super::AdapterShared::new(raw, &capabilities_query);
        super::Device {
            shared: Arc::new(shared),
            features,
            counters: Default::default(),
            material_functions: Default::default(),
            pending_materials: Default::default(),
        }
    }

    pub unsafe fn buffer_from_raw(
        raw: Retained<ProtocolObject<dyn MTLBuffer>>,
        size: wgt::BufferAddress,
    ) -> super::Buffer {
        super::Buffer { raw, size }
    }

    pub fn raw_device(&self) -> &Retained<ProtocolObject<dyn MTLDevice>> {
        &self.shared.device
    }

}

impl super::Device {
    /// Seal all outstanding additions. With a previously published segment
    /// generation, an unchanged checkpoint avoids reading its backing files.
    pub fn archive_checkpoint(
        &self,
        cache: &super::PipelineCache,
        published: Option<usize>,
    ) -> Result<ArchiveCheckpoint, String> {
        self.checkpoint_archive(cache, published, |archive, _| serialize_archive(archive))
    }

    fn checkpoint_archive(
        &self,
        cache: &super::PipelineCache,
        published: Option<usize>,
        serialize: impl Fn(&BinaryArchive, &[ArchiveAddition]) -> Result<std::path::PathBuf, Retained<NSError>>,
    ) -> Result<ArchiveCheckpoint, String> {
        autoreleasepool(|_| {
            let mut files = cache.files.lock();
            // After release_archive_files_for_exit no backing file may appear.
            if !super::archive_files_open() {
                return Err("the process released its Metal binary archive files for exit".into());
            }
            let device = &self.shared.device;
            let admission = compile_admission::service();
            let archive = {
                let mut archives = cache.archives.write();
                if archives.writable.is_none() {
                    let archive = new_archive(device).map_err(|error| format!("creating a recording archive: {error:?}"))?;
                    *archives = Archives::new(archives.sealed.clone(), Some(archive));
                    // The discarded archive may have lost its entire batch.
                    cache.deferred.lock().append(&mut cache.pending.lock());
                }
                archives.writable.as_ref().unwrap().clone()
            };
            cache.record_deferred(&archive, admission)?;
            let mut pending = cache.pending.lock();
            if !pending.is_empty() {
                // Allocate the next recording archive before exporting this one.
                let next = new_archive(device).map_err(|error| format!("creating the next archive: {error:?}"))?;
                let mut excluded = alloc::vec![false; pending.len()];
                let sealed = match serialize(&archive, &pending) {
                    Ok(path) => vec![(archive, path)],
                    Err(error) => {
                        cache.invalidate_writable();
                        if !can_replay_archive(&error)
                            || compile_admission::Failure::new(&error, String::new()).is_interrupted()
                        {
                            return Err(format!("serializing the recording archive: {error:?}"));
                        }
                        // Replay into clean archives so independently serializable
                        // groups cannot poison each other.
                        let mut recovered = Vec::new();
                        if let Err(error) = recover_archives(device, admission, &mut pending, &mut excluded, &mut recovered, &serialize) {
                            for (_, path) in recovered {
                                let _ = std::fs::remove_file(path);
                            }
                            return Err(error);
                        }
                        recovered
                    }
                };
                let mut archives = cache.archives.write();
                let mut lookup_archives = archives.sealed.clone();
                for (archive, path) in sealed {
                    lookup_archives.push(archive);
                    files.push(path);
                }
                *archives = Archives::new(lookup_archives, Some(next));
                let mut coverage = cache.coverage.lock();
                for (addition, excluded) in pending.drain(..).zip(excluded) {
                    if excluded {
                        coverage.excluded += 1;
                        addition.resolve(ArchiveAdmission::Excluded);
                    } else {
                        coverage.archived += 1;
                        addition.resolve(ArchiveAdmission::Archived);
                    }
                }
            }
            let coverage = *cache.coverage.lock();
            let data = if files.is_empty() {
                if coverage.excluded == 0 {
                    ArchiveData::Empty
                } else {
                    ArchiveData::AllExcluded
                }
            } else if published == Some(coverage.archived) {
                ArchiveData::Unchanged
            } else {
                let segments = files.iter().map(std::fs::read).collect::<Result<Vec<_>, _>>()
                    .map_err(|error| format!("reading sealed Metal binary archives: {error}"))?;
                ArchiveData::Archived(super::join_archive_segments(&segments))
            };
            Ok(ArchiveCheckpoint { data, coverage })
        })
    }

}

impl crate::Device for super::Device {
    type A = super::Api;

    unsafe fn create_buffer(&self, desc: &crate::BufferDescriptor) -> DeviceResult<super::Buffer> {
        let map_read = desc.usage.contains(wgt::BufferUses::MAP_READ);
        let map_write = desc.usage.contains(wgt::BufferUses::MAP_WRITE);

        let mut options = MTLResourceOptions::empty();
        options |= if map_read || map_write {
            // `crate::MemoryFlags::PREFER_COHERENT` is ignored here
            MTLResourceOptions::StorageModeShared
        } else {
            MTLResourceOptions::StorageModePrivate
        };
        options.set(MTLResourceOptions::CPUCacheModeWriteCombined, map_write);

        let _admission = self.admit_memory(desc.label, || self.shared.device.heapBufferSizeAndAlignWithLength_options(desc.size as usize, options).size as u64)?;

        autoreleasepool(|_| {
            let raw = self
                .shared
                .device
                .newBufferWithLength_options(desc.size as usize, options)
                .ok_or(crate::DeviceError::OutOfMemory)?;
            if let Some(label) = desc.label {
                raw.setLabel(Some(&NSString::from_str(label)));
            }
            self.counters.buffers.add(1);
            Ok(super::Buffer {
                raw,
                size: desc.size,
            })
        })
    }
    unsafe fn destroy_buffer(&self, _buffer: super::Buffer) {
        self.counters.buffers.sub(1);
    }

    unsafe fn add_raw_buffer(&self, _buffer: &super::Buffer) {
        self.counters.buffers.add(1);
    }

    unsafe fn map_buffer(
        &self,
        buffer: &super::Buffer,
        range: crate::MemoryRange,
    ) -> DeviceResult<crate::BufferMapping> {
        let ptr = buffer.raw.contents().cast::<u8>();
        Ok(crate::BufferMapping {
            ptr: NonNull::new(unsafe { ptr.as_ptr().offset(range.start as isize) }).unwrap(),
            is_coherent: true,
        })
    }

    unsafe fn unmap_buffer(&self, _buffer: &super::Buffer) {}
    unsafe fn flush_mapped_ranges<I>(&self, _buffer: &super::Buffer, _ranges: I) {}
    unsafe fn invalidate_mapped_ranges<I>(&self, _buffer: &super::Buffer, _ranges: I) {}

    fn texture_binding_size(&self, desc: &crate::TextureDescriptor) -> Option<u64> {
        autoreleasepool(|_| {
            let size = self.shared.device.heapTextureSizeAndAlignWithDescriptor(&self.texture_descriptor(desc)).size;
            (size != 0).then_some(size as u64)
        })
    }

    unsafe fn create_texture(
        &self,
        desc: &crate::TextureDescriptor,
    ) -> DeviceResult<super::Texture> {
        autoreleasepool(|_| {
            let descriptor = self.texture_descriptor(desc);
            let _admission = self.admit_memory(desc.label, || self.shared.device.heapTextureSizeAndAlignWithDescriptor(&descriptor).size as u64)?;
            let mtl_type = descriptor.textureType();
            let raw = self
                .shared
                .device
                .newTextureWithDescriptor(&descriptor)
                .ok_or(crate::DeviceError::OutOfMemory)?;
            if let Some(label) = desc.label {
                raw.setLabel(Some(&NSString::from_str(label)));
            }

            self.counters.textures.add(1);

            Ok(super::Texture {
                raw,
                format: desc.format,
                raw_type: mtl_type,
                mip_levels: desc.mip_level_count,
                array_layers: desc.array_layer_count(),
                copy_size: desc.copy_extent(),
            })
        })
    }

    unsafe fn destroy_texture(&self, _texture: super::Texture) {
        self.counters.textures.sub(1);
    }

    unsafe fn add_raw_texture(&self, _texture: &super::Texture) {
        self.counters.textures.add(1);
    }

    unsafe fn create_texture_view(
        &self,
        texture: &super::Texture,
        desc: &crate::TextureViewDescriptor,
    ) -> DeviceResult<super::TextureView> {
        let raw_type = if texture.raw_type == MTLTextureType::Type2DMultisample {
            texture.raw_type
        } else {
            conv::map_texture_view_dimension(desc.dimension)
        };

        let aspects = crate::FormatAspects::new(texture.format, desc.range.aspect);

        let raw_format = self
            .shared
            .private_texture_format_caps
            .map_view_format(desc.format, aspects);

        let format_equal = raw_format
            == self
                .shared
                .private_texture_format_caps
                .map_format(texture.format);
        let type_equal = raw_type == texture.raw_type;
        let range_full_resource =
            desc.range
                .is_full_resource(desc.format, texture.mip_levels, texture.array_layers);

        let raw = if format_equal && type_equal && range_full_resource {
            // Some images are marked as framebuffer-only, and we can't create aliases of them.
            // Also helps working around Metal bugs with aliased array textures.
            texture.raw.to_owned()
        } else {
            let mip_level_count = desc
                .range
                .mip_level_count
                .unwrap_or(texture.mip_levels - desc.range.base_mip_level);
            let array_layer_count = desc
                .range
                .array_layer_count
                .unwrap_or(texture.array_layers - desc.range.base_array_layer);

            autoreleasepool(|_| {
                let level_range = NSRange {
                    location: desc.range.base_mip_level as _,
                    length: mip_level_count as _,
                };
                let slice_range = NSRange {
                    location: desc.range.base_array_layer as _,
                    length: array_layer_count as _,
                };
                let raw = unsafe {
                    texture
                        .raw
                        .newTextureViewWithPixelFormat_textureType_levels_slices(
                            raw_format,
                            raw_type,
                            level_range,
                            slice_range,
                        )
                        .unwrap()
                };
                if let Some(label) = desc.label {
                    raw.setLabel(Some(&NSString::from_str(label)));
                }
                raw
            })
        };

        self.counters.texture_views.add(1);

        Ok(super::TextureView { raw, aspects })
    }

    unsafe fn destroy_texture_view(&self, _view: super::TextureView) {
        self.counters.texture_views.sub(1);
    }

    unsafe fn create_sampler(
        &self,
        desc: &crate::SamplerDescriptor,
    ) -> DeviceResult<super::Sampler> {
        autoreleasepool(|_| {
            let descriptor = MTLSamplerDescriptor::new();

            descriptor.setMinFilter(conv::map_filter_mode(desc.min_filter));
            descriptor.setMagFilter(conv::map_filter_mode(desc.mag_filter));
            descriptor.setMipFilter(match desc.mipmap_filter {
                wgt::MipmapFilterMode::Nearest if desc.lod_clamp == (0.0..0.0) => {
                    MTLSamplerMipFilter::NotMipmapped
                }
                wgt::MipmapFilterMode::Nearest => MTLSamplerMipFilter::Nearest,
                wgt::MipmapFilterMode::Linear => MTLSamplerMipFilter::Linear,
            });

            let [s, t, r] = desc.address_modes;
            descriptor.setSAddressMode(conv::map_address_mode(s));
            descriptor.setTAddressMode(conv::map_address_mode(t));
            descriptor.setRAddressMode(conv::map_address_mode(r));

            // Anisotropy is always supported on mac up to 16x
            descriptor.setMaxAnisotropy(desc.anisotropy_clamp as _);

            descriptor.setLodMinClamp(desc.lod_clamp.start);
            descriptor.setLodMaxClamp(desc.lod_clamp.end);

            if let Some(fun) = desc.compare {
                descriptor.setCompareFunction(conv::map_compare_function(fun));
            }

            if let Some(border_color) = desc.border_color {
                if let wgt::SamplerBorderColor::Zero = border_color {
                    if s == wgt::AddressMode::ClampToBorder {
                        descriptor.setSAddressMode(MTLSamplerAddressMode::ClampToZero);
                    }

                    if t == wgt::AddressMode::ClampToBorder {
                        descriptor.setTAddressMode(MTLSamplerAddressMode::ClampToZero);
                    }

                    if r == wgt::AddressMode::ClampToBorder {
                        descriptor.setRAddressMode(MTLSamplerAddressMode::ClampToZero);
                    }
                } else {
                    descriptor.setBorderColor(conv::map_border_color(border_color));
                }
            }

            if let Some(label) = desc.label {
                descriptor.setLabel(Some(&NSString::from_str(label)));
            }
            if self.features.contains(wgt::Features::TEXTURE_BINDING_ARRAY) {
                descriptor.setSupportArgumentBuffers(true);
            }
            let raw = self
                .shared
                .device
                .newSamplerStateWithDescriptor(&descriptor)
                .unwrap();

            self.counters.samplers.add(1);

            Ok(super::Sampler { raw })
        })
    }
    unsafe fn destroy_sampler(&self, _sampler: super::Sampler) {
        self.counters.samplers.sub(1);
    }

    unsafe fn create_command_encoder(
        &self,
        desc: &crate::CommandEncoderDescriptor<super::Queue>,
    ) -> Result<super::CommandEncoder, crate::DeviceError> {
        self.counters.command_encoders.add(1);
        Ok(super::CommandEncoder {
            shared: Arc::clone(&self.shared),
            queue_shared: Arc::clone(&desc.queue.shared),
            raw_cmd_buf: None,
            timestamp_barrier_needed: true,
            cmd_buf_resolved_timestamps: false,
            state: super::CommandState::default(),
            temp: super::Temp::default(),
            counters: Arc::clone(&self.counters),
        })
    }

    unsafe fn create_bind_group_layout(
        &self,
        desc: &crate::BindGroupLayoutDescriptor,
    ) -> DeviceResult<super::BindGroupLayout> {
        self.counters.bind_group_layouts.add(1);

        Ok(super::BindGroupLayout {
            entries: Arc::from(desc.entries),
        })
    }

    unsafe fn destroy_bind_group_layout(&self, _bg_layout: super::BindGroupLayout) {
        self.counters.bind_group_layouts.sub(1);
    }

    unsafe fn create_pipeline_layout(
        &self,
        desc: &crate::PipelineLayoutDescriptor<super::BindGroupLayout>,
    ) -> DeviceResult<super::PipelineLayout> {
        #[derive(Debug)]
        struct StageInfo {
            stage: naga::ShaderStage,
            counters: super::ResourceData<super::ResourceIndex>,
            pc_buffer: Option<super::ResourceIndex>,
            pc_limit: u32,
            sizes_buffer: Option<super::ResourceIndex>,
            need_sizes_buffer: bool,
            resources: naga::back::msl::BindingMap,
            argument_array_counts: Vec<(u32, u32)>,
            immutable_buffers: usize,
        }

        let mut stage_data = super::NAGA_STAGES.map(|stage| StageInfo {
            stage,
            counters: super::ResourceData::default(),
            pc_buffer: None,
            pc_limit: 0,
            sizes_buffer: None,
            need_sizes_buffer: false,
            resources: Default::default(),
            argument_array_counts: Vec::new(),
            immutable_buffers: 0,
        });
        let mut bind_group_infos = [const { None }; crate::MAX_BIND_GROUPS];

        // First, place the immediates
        for info in stage_data.iter_mut() {
            info.pc_limit = desc.immediate_size;

            // handle the immediate data buffer assignment and shader overrides
            info.pc_buffer = place_immediates(info.pc_limit, &mut info.counters.buffers);
            if let Some(slot) = info.pc_buffer.filter(|&slot| (slot as usize) < usize::BITS as usize) {
                info.immutable_buffers |= 1usize << slot;
            }
        }

        // Second, place the described resources
        for (group_index, bgl) in desc.bind_group_layouts.iter().enumerate() {
            let Some(bgl) = bgl else {
                continue;
            };

            // remember where the resources for this set start at each shader stage
            let base_resource_indices = stage_data.map_ref(|info| info.counters.clone());

            for entry in bgl.entries.iter() {
                if let wgt::BindingType::Buffer {
                    ty: wgt::BufferBindingType::Storage { .. },
                    ..
                } = entry.ty
                {
                    for info in stage_data.iter_mut() {
                        if entry.visibility.contains(map_naga_stage(info.stage)) {
                            info.need_sizes_buffer = true;
                        }
                    }
                }

                for info in stage_data.iter_mut() {
                    let Some(binding) = place_binding(
                        entry, map_naga_stage(info.stage), &mut info.counters.buffers,
                        &mut info.argument_array_counts,
                    ) else { continue };

                    let target = bind_target_for_entry(
                        entry,
                        &binding,
                        info.counters.textures,
                        info.counters.samplers,
                        &mut info.immutable_buffers,
                    );

                    let [_, textures, samplers] = binding.slots;
                    info.counters.textures += u32::from(textures);
                    info.counters.samplers += u32::from(samplers);

                    let br = naga::ResourceBinding {
                        group: group_index as u32,
                        binding: entry.binding,
                    };
                    info.resources.insert(br, target);
                }
            }

            bind_group_infos[group_index] = Some(super::BindGroupLayoutInfo {
                base_resource_indices,
            });
        }

        // Finally, make sure we fit the limits
        for info in stage_data.iter_mut() {
            if info.need_sizes_buffer || info.stage == naga::ShaderStage::Vertex {
                // Set aside space for the sizes_buffer, which is required
                // for variable-length buffers, or to support vertex pulling.
                info.sizes_buffer = Some(info.counters.buffers);
                info.counters.buffers += 1;
            }

            if info.counters.buffers > self.shared.private_caps.max_buffers_per_stage
                || info.counters.textures > self.shared.private_caps.max_textures_per_stage
                || info.counters.samplers > self.shared.private_caps.max_samplers_per_stage
            {
                let caps = &self.shared.private_caps;
                return Err(crate::DeviceError::ResourceLimit(format!(
                    "pipeline layout {:?} binds {} buffers, {} textures and {} samplers to the {:?} stage; \
                     Metal allows {} buffers, {} textures and {} samplers per stage",
                    desc.label, info.counters.buffers, info.counters.textures, info.counters.samplers,
                    info.stage, caps.max_buffers_per_stage, caps.max_textures_per_stage, caps.max_samplers_per_stage,
                )));
            }
        }

        let immediates_infos = stage_data.map_ref(|info| {
            info.pc_buffer.map(|buffer_index| super::ImmediateDataInfo {
                count: info.pc_limit,
                buffer_index,
            })
        });

        let total_counters = stage_data.map_ref(|info| info.counters.clone());

        let argument_array_counts = stage_data.map_ref(|info| info.argument_array_counts.clone());
        let immutable_buffers = stage_data.map_ref(|info| info.immutable_buffers);
        let per_stage_map = stage_data.map(|info| naga::back::msl::EntryPointResources {
            immediates_buffer: info
                .pc_buffer
                .map(|buffer_index| buffer_index as naga::back::msl::Slot),
            sizes_buffer: info
                .sizes_buffer
                .map(|buffer_index| buffer_index as naga::back::msl::Slot),
            resources: info.resources,
        });

        self.counters.pipeline_layouts.add(1);

        Ok(super::PipelineLayout {
            bind_group_infos,
            immediates_infos,
            total_counters,
            total_immediates: desc.immediate_size,
            per_stage_map,
            argument_array_counts,
            immutable_buffers,
        })
    }

    unsafe fn destroy_pipeline_layout(&self, _pipeline_layout: super::PipelineLayout) {
        self.counters.pipeline_layouts.sub(1);
    }

    unsafe fn create_bind_group(
        &self,
        desc: &crate::BindGroupDescriptor<
            super::BindGroupLayout,
            super::Buffer,
            super::Sampler,
            super::TextureView,
            super::AccelerationStructure,
        >,
    ) -> DeviceResult<super::BindGroup> {
        autoreleasepool(|_| {
            let mut bg = super::BindGroup::default();
            for (&stage, counter) in super::NAGA_STAGES.iter().zip(bg.counters.iter_mut()) {
                let stage_bit = map_naga_stage(stage);
                let mut dynamic_offsets_count = 0u32;
                let layout_and_entry_iter = desc.entries.iter().map(|entry| {
                    let layout = desc
                        .layout
                        .entries
                        .iter()
                        .find(|layout_entry| layout_entry.binding == entry.binding)
                        .expect("internal error: no layout entry found with binding slot");
                    (entry, layout)
                });
                for (entry, layout) in layout_and_entry_iter {
                    // Bindless path
                    if let Some(declared_count) = layout.count {
                        if !layout.visibility.contains(stage_bit) {
                            continue;
                        }

                        let count = entry.count;

                        let stages = conv::map_render_stages(layout.visibility);
                        let uses = conv::map_resource_usage(&layout.ty);

                        let _admission = self.admit_memory(desc.label, || u64::from(declared_count.get()) * size_of::<MTLResourceID>() as u64)?;
                        let buffer = new_argument_buffer(declared_count, |length, options| {
                            self.shared.device.newBufferWithLength_options(length, options)
                        })?;

                        let contents: &mut [MTLResourceID] = unsafe {
                            core::slice::from_raw_parts_mut(
                                buffer.contents().cast().as_ptr(),
                                declared_count.get() as usize,
                            )
                        };

                        match layout.ty {
                            wgt::BindingType::Buffer { .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + count as usize;
                                for (idx, source) in desc.buffers[start..end].iter().enumerate() {
                                    // Tier-2 argument buffers store device pointers directly.
                                    // Slang's ParameterBlock of StructuredBuffers uses this ABI.
                                    unsafe {
                                        contents
                                            .as_mut_ptr()
                                            .cast::<u64>()
                                            .add(idx)
                                            .write(source.buffer.raw.gpuAddress() + source.offset);
                                    }
                                    let use_info = bg
                                        .resources_to_use
                                        .entry(source.buffer.as_raw().cast())
                                        .or_default();
                                    use_info.stages |= stages;
                                    use_info.uses |= uses;
                                    use_info.visible_in_compute |=
                                        layout.visibility.contains(wgt::ShaderStages::COMPUTE);
                                }
                            }
                            wgt::BindingType::Texture { .. }
                            | wgt::BindingType::StorageTexture { .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + count as usize;
                                let textures = &desc.textures[start..end];

                                for (idx, tex) in textures.iter().enumerate() {
                                    contents[idx] = tex.view.raw.gpuResourceID();

                                    let use_info = bg
                                        .resources_to_use
                                        .entry(tex.view.as_raw().cast())
                                        .or_default();
                                    use_info.stages |= stages;
                                    use_info.uses |= uses;
                                    use_info.visible_in_compute |=
                                        layout.visibility.contains(wgt::ShaderStages::COMPUTE);
                                }
                            }
                            wgt::BindingType::Sampler { .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + count as usize;
                                let samplers = &desc.samplers[start..end];

                                for (idx, &sampler) in samplers.iter().enumerate() {
                                    contents[idx] = sampler.raw.gpuResourceID();
                                    // Samplers aren't resources like buffers and textures, so don't
                                    // need to be passed to useResource
                                }
                            }
                            wgt::BindingType::AccelerationStructure { .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + count as usize;
                                let acceleration_structures =
                                    &desc.acceleration_structures[start..end];

                                for (idx, &acceleration_structure) in
                                    acceleration_structures.iter().enumerate()
                                {
                                    contents[idx] = acceleration_structure.raw.gpuResourceID();

                                    let use_info = bg
                                        .resources_to_use
                                        .entry(acceleration_structure.as_raw().cast())
                                        .or_default();
                                    use_info.stages |= stages;
                                    use_info.uses |= uses;
                                    use_info.visible_in_compute |=
                                        layout.visibility.contains(wgt::ShaderStages::COMPUTE);
                                }
                            }
                            _ => {
                                unimplemented!();
                            }
                        }

                        fill_argument_buffer_tail(contents, count as usize);

                        bg.buffers.push(super::BufferLikeResource::Buffer {
                            ptr: NonNull::from(&*buffer),
                            offset: 0,
                            dynamic_index: None,
                            binding_size: None,
                            binding_location: layout.binding,
                        });
                        counter.buffers += 1;

                        bg.argument_buffers.push(buffer)
                    }
                    // Bindfull path
                    else {
                        if let wgt::BindingType::Buffer {
                            has_dynamic_offset: true,
                            ..
                        } = layout.ty
                        {
                            dynamic_offsets_count += 1;
                        }
                        if !layout.visibility.contains(stage_bit) {
                            continue;
                        }
                        match layout.ty {
                            wgt::BindingType::Buffer {
                                ty,
                                has_dynamic_offset,
                                ..
                            } => {
                                let start = entry.resource_index as usize;
                                let end = start + 1;
                                bg.buffers
                                    .extend(desc.buffers[start..end].iter().map(|source| {
                                        // Given the restrictions on `BufferBinding::offset`,
                                        // this should never be `None`.
                                        let remaining_size = wgt::BufferSize::new(
                                            source.buffer.size - source.offset,
                                        );
                                        let binding_size = match ty {
                                            wgt::BufferBindingType::Storage { .. } => {
                                                source.size.or(remaining_size)
                                            }
                                            _ => None,
                                        };
                                        super::BufferLikeResource::Buffer {
                                            ptr: source.buffer.as_raw(),
                                            offset: source.offset,
                                            dynamic_index: if has_dynamic_offset {
                                                Some(dynamic_offsets_count - 1)
                                            } else {
                                                None
                                            },
                                            binding_size,
                                            binding_location: layout.binding,
                                        }
                                    }));
                                counter.buffers += 1;
                            }
                            wgt::BindingType::Sampler { .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + 1;
                                bg.samplers.extend(
                                    desc.samplers[start..end].iter().map(|samp| samp.as_raw()),
                                );
                                counter.samplers += 1;
                            }
                            wgt::BindingType::Texture { .. }
                            | wgt::BindingType::StorageTexture { .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + 1;
                                bg.textures.extend(
                                    desc.textures[start..end]
                                        .iter()
                                        .map(|tex| tex.view.as_raw()),
                                );
                                counter.textures += 1;
                            }
                            wgt::BindingType::AccelerationStructure { .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + 1;
                                bg.buffers.extend(
                                    desc.acceleration_structures[start..end].iter().map(
                                        |acceleration_structure| {
                                            super::BufferLikeResource::AccelerationStructure(
                                                acceleration_structure.as_raw(),
                                            )
                                        },
                                    ),
                                );
                                counter.buffers += 1;
                            }
                            wgt::BindingType::ExternalTexture => {
                                // We don't yet support binding arrays of external textures.
                                // https://github.com/gfx-rs/wgpu/issues/8027
                                assert_eq!(entry.count, 1);
                                let external_texture =
                                    &desc.external_textures[entry.resource_index as usize];
                                bg.textures.extend(
                                    external_texture
                                        .planes
                                        .iter()
                                        .map(|plane| plane.view.as_raw()),
                                );
                                bg.buffers.push(super::BufferLikeResource::Buffer {
                                    ptr: external_texture.params.buffer.as_raw(),
                                    offset: external_texture.params.offset,
                                    dynamic_index: None,
                                    binding_size: None,
                                    binding_location: layout.binding,
                                });
                                counter.textures += 3;
                                counter.buffers += 1;
                            }
                        }
                    }
                }
            }

            self.counters.bind_groups.add(1);

            Ok(bg)
        })
    }

    unsafe fn destroy_bind_group(&self, _group: super::BindGroup) {
        self.counters.bind_groups.sub(1);
    }

    unsafe fn create_shader_module(
        &self,
        desc: &crate::ShaderModuleDescriptor,
        shader: crate::ShaderInput,
    ) -> Result<super::ShaderModule, crate::ShaderError> {
        self.counters.shader_modules.add(1);

        match shader {
            crate::ShaderInput::Naga(naga) => Ok(super::ShaderModule {
                source: ShaderModuleSource::Naga(naga),
                bounds_checks: desc.runtime_checks,
            }),
            crate::ShaderInput::MetalLib {
                file,
                num_workgroups,
            } => {
                // SAFETY: this creates a reference to `file` that is dropped before `file` is dropped.
                let library = super::library_from_metallib::new_library_from_metallib_bytes(
                    &self.shared.device,
                    file,
                )
                .map_err(|e| crate::ShaderError::Compilation(format!("Metallib: {e:?}")))?;
                Ok(super::ShaderModule {
                    source: ShaderModuleSource::Passthrough(PassthroughShader {
                        library: Some(library),
                        source: None,
                        source_bytes: file.len() as u64,
                        num_workgroups,
                        math_mode: wgt::ShaderMathMode::Fast,
                    }),
                    // This goes unused for passthrough shaders
                    bounds_checks: wgt::ShaderRuntimeChecks::unchecked(),
                })
            }
            crate::ShaderInput::Msl {
                shader: source,
                num_workgroups,
                math_mode,
            } => {
                let flexible = source.contains("[];");
                let library = if flexible { None } else {
                    Some(self.compile_passthrough_msl(desc.label, source, math_mode).map_err(crate::ShaderError::Compilation)?)
                };

                Ok(super::ShaderModule {
                    source: ShaderModuleSource::Passthrough(PassthroughShader {
                        library,
                        source: flexible.then(|| source.to_owned()),
                        source_bytes: source.len() as u64,
                        num_workgroups,
                        math_mode,
                    }),
                    // This goes unused for passthrough shaders
                    bounds_checks: wgt::ShaderRuntimeChecks::unchecked(),
                })
            }
            crate::ShaderInput::SpirV(_)
            | crate::ShaderInput::Dxil { .. }
            | crate::ShaderInput::Hlsl { .. }
            | crate::ShaderInput::Glsl { .. } => unreachable!(),
        }
    }

    unsafe fn destroy_shader_module(&self, _module: super::ShaderModule) {
        self.counters.shader_modules.sub(1);
    }

    unsafe fn create_render_pipeline(
        &self,
        desc: &crate::RenderPipelineDescriptor<
            super::PipelineLayout,
            super::ShaderModule,
            super::PipelineCache,
        >,
    ) -> Result<super::RenderPipeline, crate::PipelineError> {
        autoreleasepool(|_| {
            // Source behind every stage: what compiling the pipeline state is charged.
            let mut source_bytes = 0;
            enum MetalGenericRenderPipelineDescriptor {
                Standard(Retained<MTLRenderPipelineDescriptor>),
                Mesh(Retained<MTLMeshRenderPipelineDescriptor>),
            }
            macro_rules! descriptor_fn {
                ($descriptor:ident . $method:ident $( ( $($args:expr),* ) )? ) => {
                    match $descriptor {
                        MetalGenericRenderPipelineDescriptor::Standard(ref inner) => inner.$method$(($($args),*))?,
                        MetalGenericRenderPipelineDescriptor::Mesh(ref inner) => inner.$method$(($($args),*))?,
                    }
                };
            }
            #[allow(non_snake_case)]
            impl MetalGenericRenderPipelineDescriptor {
                unsafe fn setFragmentFunction(
                    &self,
                    function: Option<&ProtocolObject<dyn MTLFunction>>,
                ) {
                    unsafe { descriptor_fn!(self.setFragmentFunction(function)) };
                }
                fn fragmentBuffers(&self) -> Retained<MTLPipelineBufferDescriptorArray> {
                    descriptor_fn!(self.fragmentBuffers())
                }
                fn setDepthAttachmentPixelFormat(&self, pixel_format: MTLPixelFormat) {
                    descriptor_fn!(self.setDepthAttachmentPixelFormat(pixel_format));
                }
                fn colorAttachments(
                    &self,
                ) -> Retained<MTLRenderPipelineColorAttachmentDescriptorArray> {
                    descriptor_fn!(self.colorAttachments())
                }
                fn setStencilAttachmentPixelFormat(&self, pixel_format: MTLPixelFormat) {
                    descriptor_fn!(self.setStencilAttachmentPixelFormat(pixel_format));
                }
                fn setAlphaToCoverageEnabled(&self, enabled: bool) {
                    descriptor_fn!(self.setAlphaToCoverageEnabled(enabled));
                }
                fn setLabel(&self, label: Option<&NSString>) {
                    descriptor_fn!(self.setLabel(label));
                }
                unsafe fn setMaxVertexAmplificationCount(&self, count: NSUInteger) {
                    unsafe { descriptor_fn!(self.setMaxVertexAmplificationCount(count)) }
                }
            }

            // https://developer.apple.com/documentation/metal/mtlpipelinebufferdescriptor/mutability
            let supports_mutability =
                available!(macos = 10.13, ios = 11.0, tvos = 11.0, visionos = 1.0);

            let (primitive_class, raw_primitive_type) =
                conv::map_primitive_topology(desc.primitive.topology);

            let vs_info;
            let ts_info;
            let ms_info;

            // Create the pipeline descriptor and do vertex/mesh pipeline specific setup
            let descriptor = match desc.vertex_processor {
                crate::VertexProcessor::Standard {
                    vertex_buffers,
                    ref vertex_stage,
                } => {
                    // Vertex pipeline specific setup

                    let descriptor = MTLRenderPipelineDescriptor::new();
                    ts_info = None;
                    ms_info = None;

                    // Collect vertex buffer mappings
                    let vertex_buffer_mappings = build_vertex_buffer_mappings(
                        vertex_buffers,
                        self.shared.private_caps.max_vertex_buffers,
                    );

                    // Setup vertex shader
                    {
                        let vs = self.load_shader(
                            vertex_stage,
                            &vertex_buffer_mappings,
                            desc.layout,
                            primitive_class,
                            naga::ShaderStage::Vertex,
                            desc.label,
                        )?;
                        source_bytes += vs.source_bytes;

                        descriptor.setVertexFunction(Some(&vs.function));

                        if supports_mutability {
                            Self::set_buffers_mutability(
                                &descriptor.vertexBuffers(),
                                vs.immutable_buffer_mask,
                            );
                        }

                        vs_info = Some(super::PipelineStageInfo {
                            immediates: desc.layout.immediates_infos.vs,
                            sizes_slot: desc.layout.per_stage_map.vs.sizes_buffer,
                            sized_bindings: vs.sized_bindings,
                            vertex_buffer_mappings,
                            library: Some(vs.library),
                            raw_wg_size: MTLSize {
                                width: 0,
                                height: 0,
                                depth: 0,
                            },
                            work_group_memory_sizes: vec![],
                        });
                    }

                    // Validate vertex buffer count
                    if desc.layout.total_counters.vs.buffers + (vertex_buffers.len() as u32)
                        > self.shared.private_caps.max_vertex_buffers
                    {
                        let msg = format!(
                            "pipeline needs too many buffers in the vertex stage: {} vertex and {} layout",
                            vertex_buffers.len(),
                            desc.layout.total_counters.vs.buffers
                        );
                        return Err(crate::PipelineError::Linkage(
                            wgt::ShaderStages::VERTEX,
                            msg,
                        ));
                    }

                    // Set the pipeline vertex buffer info
                    if !vertex_buffers.is_empty() {
                        let vertex_descriptor = MTLVertexDescriptor::new();
                        for (i, vb) in vertex_buffers.iter().enumerate() {
                            let buffer_index =
                                self.shared.private_caps.max_vertex_buffers as usize - 1 - i;
                            let buffer_desc = unsafe {
                                vertex_descriptor
                                    .layouts()
                                    .objectAtIndexedSubscript(buffer_index)
                            };

                            // Metal expects the stride to be the actual size of the attributes.
                            // The semantics of array_stride == 0 can be achieved by setting
                            // the step function to constant and rate to 0.
                            if vb.array_stride == 0 {
                                let stride = vb
                                    .attributes
                                    .iter()
                                    .map(|attribute| attribute.offset + attribute.format.size())
                                    .max()
                                    .unwrap_or(0);
                                unsafe {
                                    buffer_desc.setStride(wgt::math::align_to(stride as _, 4))
                                };
                                buffer_desc.setStepFunction(MTLVertexStepFunction::Constant);
                                unsafe { buffer_desc.setStepRate(0) };
                            } else {
                                unsafe { buffer_desc.setStride(vb.array_stride as _) };
                                buffer_desc.setStepFunction(conv::map_step_mode(vb.step_mode));
                            }

                            for at in vb.attributes {
                                let attribute_desc = unsafe {
                                    vertex_descriptor
                                        .attributes()
                                        .objectAtIndexedSubscript(at.shader_location as _)
                                };
                                attribute_desc.setFormat(conv::map_vertex_format(at.format));
                                unsafe { attribute_desc.setBufferIndex(buffer_index) };
                                unsafe { attribute_desc.setOffset(at.offset as _) };
                            }
                        }
                        descriptor.setVertexDescriptor(Some(&vertex_descriptor));
                    }

                    MetalGenericRenderPipelineDescriptor::Standard(descriptor)
                }
                crate::VertexProcessor::Mesh {
                    ref task_stage,
                    ref mesh_stage,
                } => {
                    // Mesh pipeline specific setup

                    vs_info = None;
                    let descriptor = MTLMeshRenderPipelineDescriptor::new();

                    // Setup task stage
                    if let Some(ref task_stage) = task_stage {
                        let ts = self.load_shader(
                            task_stage,
                            &[],
                            desc.layout,
                            primitive_class,
                            naga::ShaderStage::Task,
                            desc.label,
                        )?;
                        source_bytes += ts.source_bytes;
                        unsafe { descriptor.setObjectFunction(Some(&ts.function)) };
                        if supports_mutability {
                            Self::set_buffers_mutability(
                                &descriptor.meshBuffers(),
                                ts.immutable_buffer_mask,
                            );
                        }
                        ts_info = Some(super::PipelineStageInfo {
                            immediates: desc.layout.immediates_infos.ts,
                            sizes_slot: desc.layout.per_stage_map.ts.sizes_buffer,
                            sized_bindings: ts.sized_bindings,
                            vertex_buffer_mappings: vec![],
                            library: Some(ts.library),
                            raw_wg_size: ts.wg_size,
                            work_group_memory_sizes: ts.wg_memory_sizes,
                        });
                    } else {
                        ts_info = None;
                    }

                    // Setup mesh stage
                    {
                        let ms = self.load_shader(
                            mesh_stage,
                            &[],
                            desc.layout,
                            primitive_class,
                            naga::ShaderStage::Mesh,
                            desc.label,
                        )?;
                        source_bytes += ms.source_bytes;
                        unsafe { descriptor.setMeshFunction(Some(&ms.function)) };
                        if supports_mutability {
                            Self::set_buffers_mutability(
                                &descriptor.meshBuffers(),
                                ms.immutable_buffer_mask,
                            );
                        }
                        ms_info = Some(super::PipelineStageInfo {
                            immediates: desc.layout.immediates_infos.ms,
                            sizes_slot: desc.layout.per_stage_map.ms.sizes_buffer,
                            sized_bindings: ms.sized_bindings,
                            vertex_buffer_mappings: vec![],
                            library: Some(ms.library),
                            raw_wg_size: ms.wg_size,
                            work_group_memory_sizes: ms.wg_memory_sizes,
                        });
                    }

                    MetalGenericRenderPipelineDescriptor::Mesh(descriptor)
                }
            };

            let raw_triangle_fill_mode = match desc.primitive.polygon_mode {
                wgt::PolygonMode::Fill => MTLTriangleFillMode::Fill,
                wgt::PolygonMode::Line => MTLTriangleFillMode::Lines,
                wgt::PolygonMode::Point => panic!(
                    "{:?} is not enabled for this backend",
                    wgt::Features::POLYGON_MODE_POINT
                ),
            };

            // Fragment shader
            let fs_info = match desc.fragment_stage {
                Some(ref stage) => {
                    let fs = self.load_shader(
                        stage,
                        &[],
                        desc.layout,
                        primitive_class,
                        naga::ShaderStage::Fragment,
                        desc.label,
                    )?;
                    source_bytes += fs.source_bytes;

                    unsafe { descriptor.setFragmentFunction(Some(&fs.function)) };
                    if supports_mutability {
                        Self::set_buffers_mutability(
                            &descriptor.fragmentBuffers(),
                            fs.immutable_buffer_mask,
                        );
                    }

                    Some(super::PipelineStageInfo {
                        immediates: desc.layout.immediates_infos.fs,
                        sizes_slot: desc.layout.per_stage_map.fs.sizes_buffer,
                        sized_bindings: fs.sized_bindings,
                        vertex_buffer_mappings: vec![],
                        library: Some(fs.library),
                        raw_wg_size: MTLSize {
                            width: 0,
                            height: 0,
                            depth: 0,
                        },
                        work_group_memory_sizes: vec![],
                    })
                }
                None => {
                    // TODO: This is a workaround for what appears to be a Metal validation bug
                    // A pixel format is required even though no attachments are provided
                    if desc.color_targets.is_empty() && desc.depth_stencil.is_none() {
                        descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
                    }
                    None
                }
            };

            // Setup pipeline color attachments
            for (i, ct) in desc.color_targets.iter().enumerate() {
                let at_descriptor =
                    unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(i) };
                let ct = if let Some(color_target) = ct.as_ref() {
                    color_target
                } else {
                    at_descriptor.setPixelFormat(MTLPixelFormat::Invalid);
                    continue;
                };

                let raw_format = self
                    .shared
                    .private_texture_format_caps
                    .map_format(ct.format);
                at_descriptor.setPixelFormat(raw_format);
                at_descriptor.setWriteMask(conv::map_color_write(ct.write_mask));

                if let Some(ref blend) = ct.blend {
                    at_descriptor.setBlendingEnabled(true);
                    let (color_op, color_src, color_dst) = conv::map_blend_component(&blend.color);
                    let (alpha_op, alpha_src, alpha_dst) = conv::map_blend_component(&blend.alpha);

                    at_descriptor.setRgbBlendOperation(color_op);
                    at_descriptor.setSourceRGBBlendFactor(color_src);
                    at_descriptor.setDestinationRGBBlendFactor(color_dst);

                    at_descriptor.setAlphaBlendOperation(alpha_op);
                    at_descriptor.setSourceAlphaBlendFactor(alpha_src);
                    at_descriptor.setDestinationAlphaBlendFactor(alpha_dst);
                }
            }

            // Setup depth stencil state
            let depth_stencil = match desc.depth_stencil {
                Some(ref ds) => {
                    let raw_format = self
                        .shared
                        .private_texture_format_caps
                        .map_format(ds.format);
                    let aspects = crate::FormatAspects::from(ds.format);
                    if aspects.contains(crate::FormatAspects::DEPTH) {
                        descriptor.setDepthAttachmentPixelFormat(raw_format);
                    }
                    if aspects.contains(crate::FormatAspects::STENCIL) {
                        descriptor.setStencilAttachmentPixelFormat(raw_format);
                    }

                    let ds_descriptor = create_depth_stencil_desc(ds);
                    let raw = self
                        .shared
                        .device
                        .newDepthStencilStateWithDescriptor(&ds_descriptor)
                        .unwrap();
                    Some((raw, ds.bias))
                }
                None => None,
            };

            // Setup multisample state
            if desc.multisample.count != 1 {
                //TODO: handle sample mask
                match descriptor {
                    MetalGenericRenderPipelineDescriptor::Standard(ref inner) => {
                        #[allow(deprecated)]
                        inner.setSampleCount(desc.multisample.count as _);
                    }
                    MetalGenericRenderPipelineDescriptor::Mesh(ref inner) => {
                        unsafe { inner.setRasterSampleCount(desc.multisample.count as _) };
                    }
                }
                descriptor.setAlphaToCoverageEnabled(desc.multisample.alpha_to_coverage_enabled);
                //descriptor.set_alpha_to_one_enabled(desc.multisample.alpha_to_one_enabled);
            }

            // Set debug label
            if let Some(name) = desc.label {
                descriptor.setLabel(Some(&NSString::from_str(name)));
            }
            if let Some(mv) = desc.multiview_mask {
                unsafe {
                    descriptor.setMaxVertexAmplificationCount(mv.get().count_ones() as usize)
                };
            }

            // Create the pipeline from descriptor
            // Some Apple GPUs accept vertex-only descriptors at add time
            // but reject the archive at serialization time. Mesh pipelines
            // also compile outside the archive.
            let archivable = matches!(&descriptor, MetalGenericRenderPipelineDescriptor::Standard(_))
                && desc.fragment_stage.is_some();
            let raw = match descriptor {
                MetalGenericRenderPipelineDescriptor::Standard(d) => through_archive(
                    desc.cache.filter(|_| archivable),
                    compile_admission::service(),
                    desc.label,
                    source_bytes,
                    |archives, options| {
                        d.setBinaryArchives(archives);
                        self.shared
                            .device
                            .newRenderPipelineStateWithDescriptor_options_reflection_error(
                                &d, options, None,
                            )
                    },
                    {
                        let d = d.clone();
                        move |archive: &ProtocolObject<dyn MTLBinaryArchive>| archive.addRenderPipelineFunctionsWithDescriptor_error(&d)
                    },
                ),
                MetalGenericRenderPipelineDescriptor::Mesh(d) => {
                    if let Some(capture) = super::capture_archive_pipeline() {
                        capture.set(ArchiveAdmission::Excluded);
                    }
                    compile_admission::service().compile(desc.label, source_bytes, || {
                        self.shared
                            .device
                            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                                &d,
                                MTLPipelineOption::empty(),
                                None,
                            )
                            .map_err(|e| compile_admission::Failure::new(&e, format!("{e:?}")))
                    })
                }
            }
            .map_err(|e| {
                crate::PipelineError::Linkage(
                    wgt::ShaderStages::VERTEX | wgt::ShaderStages::FRAGMENT,
                    format!("new_render_pipeline_state: {e}"),
                )
            })?;

            if let Some(cache) = desc.cache.filter(|_| !archivable) {
                log::debug!("Metal binary archive skipped pipeline {:?}", desc.label);
                cache.coverage.lock().excluded += 1;
            }
            self.counters.render_pipelines.add(1);

            Ok(super::RenderPipeline {
                raw,
                vs_info,
                fs_info,
                ts_info,
                ms_info,
                raw_primitive_type,
                raw_triangle_fill_mode,
                raw_front_winding: conv::map_winding(desc.primitive.front_face),
                raw_cull_mode: conv::map_cull_mode(desc.primitive.cull_mode),
                raw_depth_clip_mode: if self.features.contains(wgt::Features::DEPTH_CLIP_CONTROL) {
                    Some(if desc.primitive.unclipped_depth {
                        MTLDepthClipMode::Clamp
                    } else {
                        MTLDepthClipMode::Clip
                    })
                } else {
                    None
                },
                depth_stencil,
            })
        })
    }

    unsafe fn destroy_render_pipeline(&self, _pipeline: super::RenderPipeline) {
        self.counters.render_pipelines.sub(1);
    }

    unsafe fn create_compute_pipeline(
        &self,
        desc: &crate::ComputePipelineDescriptor<
            super::PipelineLayout,
            super::ShaderModule,
            super::PipelineCache,
        >,
    ) -> Result<super::ComputePipeline, crate::PipelineError> {
        autoreleasepool(|_| {
            let descriptor = MTLComputePipelineDescriptor::new();

            let cs = self.load_shader(
                &desc.stage,
                &[],
                desc.layout,
                MTLPrimitiveTopologyClass::Unspecified,
                naga::ShaderStage::Compute,
                desc.label,
            )?;

            descriptor.setComputeFunction(Some(&cs.function));
            let wg_threads = cs.wg_size.width * cs.wg_size.height * cs.wg_size.depth;
            if wg_threads > 0 && wg_threads % 32 == 0 {
                descriptor.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true);
            }
            let units = if desc.stage.entry_point == "path_raygen" {
                self.pending_materials.current()
            } else { None };
            let tables = StageTables::new(desc.stage.entry_point, units.as_deref());
            let intersection = tables.intersection.and_then(|(name, _, _)| {
                cs.library.newFunctionWithName(&NSString::from_str(name))
            });
            if let Some(function) = &intersection {
                let linked = objc2_metal::MTLLinkedFunctions::new();
                linked.setFunctions(Some(&NSArray::from_retained_slice(&[function.clone()])));
                descriptor.setLinkedFunctions(Some(&linked));
            }
            if let Some(depth) = tables.stack_depth {
                descriptor.setSupportAddingBinaryFunctions(true);
                descriptor.setMaxCallStackDepth(depth);
            }
            let cs_source_bytes = cs.source_bytes;

            // https://developer.apple.com/documentation/metal/mtlpipelinebufferdescriptor/mutability
            if available!(macos = 10.13, ios = 11.0, tvos = 11.0, visionos = 1.0) {
                Self::set_buffers_mutability(&descriptor.buffers(), cs.immutable_buffer_mask);
            }
            let wg_threads = cs.wg_size.width
                .saturating_mul(cs.wg_size.height)
                .saturating_mul(cs.wg_size.depth);
            if wg_threads > 0 && wg_threads % 64 == 0 {
                descriptor.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true);
            }
            // Path compute kernels compile as uber-kernels on Apple Silicon; without a
            // threadgroup-size hint the AGX backend settles at 384 threads/group on Apple8,
            // costing 5-10% occupancy while >=768 spills. Requesting 512 keeps spills flat
            // on Apple9 and improves both occupancy and pipeline compile time.
            if available!(macos = 10.15, ios = 13.0, tvos = 13.0, visionos = 1.0)
                && self.shared.device.supportsFamily(objc2_metal::MTLGPUFamily::Apple7)
                && desc.stage.entry_point == "path_raygen"
                && wg_threads > 0
                && wg_threads <= 512
            {
                descriptor.setMaxTotalThreadsPerThreadgroup(512);
            }

            let cs_info = super::PipelineStageInfo {
                library: Some(cs.library),
                immediates: desc.layout.immediates_infos.cs,
                sizes_slot: desc.layout.per_stage_map.cs.sizes_buffer,
                sized_bindings: cs.sized_bindings,
                vertex_buffer_mappings: vec![],
                raw_wg_size: cs.wg_size,
                work_group_memory_sizes: cs.wg_memory_sizes,
            };

            if let Some(name) = desc.label {
                descriptor.setLabel(Some(&NSString::from_str(name)));
            }

            let raw = through_archive(
                desc.cache,
                compile_admission::service(),
                desc.label,
                cs_source_bytes,
                |archives, options| {
                    descriptor.setBinaryArchives(archives);
                    self.shared
                        .device
                        .newComputePipelineStateWithDescriptor_options_reflection_error(
                            &descriptor,
                            options,
                            None,
                        )
                },
                {
                    let descriptor = descriptor.clone();
                    move |archive: &ProtocolObject<dyn MTLBinaryArchive>| archive.addComputePipelineFunctionsWithDescriptor_error(&descriptor)
                },
            );

            let raw: Retained<ProtocolObject<dyn MTLComputePipelineState>> =
                raw.map_err(|e| {
                    crate::PipelineError::Linkage(
                        wgt::ShaderStages::COMPUTE,
                        format!("new_compute_pipeline_state: {e}"),
                    )
                })?;

            let (raw, material_table, material_slots) = if let Some(units) = units.as_ref().filter(|_| !tables.distinct.is_empty()) {
                use objc2_metal::{MTLVisibleFunctionTable, MTLVisibleFunctionTableDescriptor};
                let fail = |message: String| crate::PipelineError::Linkage(wgt::ShaderStages::COMPUTE, message);
                let mut functions = Vec::new();
                let start = std::time::Instant::now();
                // The table can contain aliases. Install each distinct miss once,
                // without holding the cache mutex across Metal compilation or linking,
                // then reconstruct the original slot order for the handles.
                let (distinct, slots) = (&tables.distinct, &tables.slots);
                let (resolved, built) = self.compile_material_units(units, distinct).map_err(fail)?;
                for &index in distinct {
                    let unit = &units[index];
                    let key = (unit.name.clone(), unit.math_mode);
                    functions.push(resolved[&key].clone());
                }
                let compiled = start.elapsed();
                let trace_link = std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some();
                let additional = NSArray::from_retained_slice(&functions);
                // Every attached function is already compiled to binary via CompileToBinary.
                // Charge only the caller source bytes for link admission so linking does not
                // drain unrelated compiler work in flight.
                let linked = compile_admission::service().compile(desc.label, cs_source_bytes, || {
                    let started = trace_link.then(std::time::Instant::now);
                    let result = raw.newComputePipelineStateWithAdditionalBinaryFunctions_error(&additional);
                    if let Some(started) = started {
                        diagnostic!("Metal native material link {:?} functions={} elapsed_ms={:.3} success={}",
                            desc.label, functions.len(), started.elapsed().as_secs_f64()*1000., result.is_ok());
                    }
                    result
                        .map_err(|e| compile_admission::Failure::new(&e, format!("Metal material link: {e}")))
                }).map_err(fail)?;
                let descriptor = MTLVisibleFunctionTableDescriptor::new();
                descriptor.setFunctionCount(tables.visible_count);
                let table = linked.newVisibleFunctionTableWithDescriptor(&descriptor).ok_or_else(|| fail("material table allocation failed".into()))?;
                let handles = functions.iter().map(|function| {
                    linked.functionHandleWithFunction(function).ok_or_else(|| fail("material handle unavailable".into()))
                }).collect::<Result<Vec<_>, _>>()?;
                for (slot, index) in slots.iter().copied().enumerate() {
                    if let Some(index) = index {
                        let handle = &handles[index];
                        unsafe { table.setFunction_atIndex(Some(handle), slot) };
                    }
                }
                if trace_link {
                    diagnostic!("Metal material table {} slots, {} distinct functions, {built} newly compiled, compile {:?}, link and table {:?}", slots.len(), functions.len(), compiled, start.elapsed() - compiled);
                }
                // Publish only after every fallible link and table operation succeeds.
                // Each slot keeps its function available to other installations.
                let mut cache = self.material_functions.lock();
                let material_slots = units.iter().filter(|unit| !unit.name.is_empty()).map(|unit| {
                    let key = (unit.name.clone(), unit.math_mode);
                    cache
                        .cached
                        .entry(key.clone())
                        .or_insert_with(|| super::MaterialFunction {
                            raw: resolved[&key].clone(),
                            table_slots: 0,
                        })
                        .table_slots += 1;
                    key
                }).collect();
                (linked, Some(table), material_slots)
            } else if units.is_some() {
                // A linkable caller can run with builtin materials only.
                // Bind its table argument even though no slot can be called.
                let table_desc = objc2_metal::MTLVisibleFunctionTableDescriptor::new();
                table_desc.setFunctionCount(tables.visible_count);
                let table = raw.newVisibleFunctionTableWithDescriptor(&table_desc)
                    .ok_or_else(|| crate::PipelineError::Linkage(wgt::ShaderStages::COMPUTE,
                        "empty material table allocation failed".into()))?;
                (raw, Some(table), Vec::new())
            } else { (raw, None, Vec::new()) };
            let intersection_table = if let Some(function) = intersection {
                use objc2_metal::{MTLIntersectionFunctionTable, MTLIntersectionFunctionTableDescriptor};
                let fail = |message: &str| crate::PipelineError::Linkage(wgt::ShaderStages::COMPUTE,message.into());
                let descriptor = MTLIntersectionFunctionTableDescriptor::new();
                let (_, count, slot) = tables.intersection.unwrap();
                descriptor.setFunctionCount(count);
                let table = raw.newIntersectionFunctionTableWithDescriptor(&descriptor)
                    .ok_or_else(|| fail("closest intersection table allocation failed"))?;
                let handle = raw.functionHandleWithFunction(&function)
                    .ok_or_else(|| fail("closest intersection function handle unavailable"))?;
                unsafe { table.setFunction_atIndex(Some(&handle),slot); }
                Some(table)
            } else { None };
            self.counters.compute_pipelines.add(1);
            Ok(super::ComputePipeline { raw, cs_info, material_table, material_slots, intersection_table })
        })
    }

    unsafe fn destroy_compute_pipeline(&self, pipeline: super::ComputePipeline) {
        if !pipeline.material_slots.is_empty() {
            let mut cache = self.material_functions.lock();
            for name in pipeline.material_slots {
                let entry = cache.cached.get_mut(&name).unwrap();
                entry.table_slots -= 1;
                if entry.table_slots == 0 {
                    cache.cached.remove(&name);
                }
            }
        }
        self.counters.compute_pipelines.sub(1);
    }

    unsafe fn create_pipeline_cache(
        &self,
        desc: &crate::PipelineCacheDescriptor<'_>,
    ) -> Result<super::PipelineCache, crate::PipelineCacheError> {
        autoreleasepool(|_| {
            let segments = match desc.data {
                Some(data) => {
                    if !super::archive_files_open() {
                        return Err(crate::PipelineCacheError::Unavailable(
                            "the process released its Metal binary archive files for exit".into(),
                        ));
                    }
                    super::archive_segments(data).ok_or_else(|| {
                        crate::PipelineCacheError::Unavailable("the data is not a set of Metal binary archives".into())
                    })?
                }
                None => Vec::new(),
            };
            if desc.data.is_some() && segments.is_empty() {
                return Err(crate::PipelineCacheError::Rejected("the Metal binary archive contains no segments".into()));
            }
            // Registered before the first file exists, so no exit leaves one behind.
            let files = Arc::new(Mutex::new(Vec::new()));
            super::register_archive_files(&files);
            let open = |source: Option<&[u8]>| {
                let descriptor = MTLBinaryArchiveDescriptor::new();
                if let Some(data) = source {
                    let path = archive_path();
                    files.lock().push(path.clone());
                    std::fs::write(&path, data).map_err(|error| {
                        crate::PipelineCacheError::Unavailable(alloc::format!(
                            "cannot stage the Metal binary archive at {}: {error}",
                            path.display()
                        ))
                    })?;
                    descriptor.setUrl(Some(&file_url(&path)));
                }
                self.shared.device.newBinaryArchiveWithDescriptor_error(&descriptor).map_err(|error| {
                    let reason = alloc::format!(
                        "Metal could not open the binary archive: {}",
                        error.localizedDescription()
                    );
                    // SAFETY: Metal links this domain and exposes it on supported OS versions.
                    if source.is_some()
                        && &*error.domain() == unsafe { MTLBinaryArchiveDomain }
                        && matches!(
                            MTLBinaryArchiveError(error.code() as usize),
                            MTLBinaryArchiveError::InvalidFile | MTLBinaryArchiveError::UnexpectedElement
                        )
                    {
                        crate::PipelineCacheError::Rejected(reason)
                    } else {
                        crate::PipelineCacheError::Unavailable(reason)
                    }
                })
            };
            let opened = segments.iter().map(|segment| open(Some(segment))).collect::<Result<Vec<_>, _>>().and_then(|loaded| Ok((loaded, open(None)?)));
            let (loaded, archive) = match opened {
                Ok(opened) => opened,
                Err(error) => {
                    for path in files.lock().drain(..) {
                        let _ = std::fs::remove_file(path);
                    }
                    return Err(error);
                }
            };
            Ok(super::PipelineCache {
                archives: parking_lot::RwLock::new(Archives::new(loaded, Some(archive))),
                files,
                pending: Default::default(),
                deferred: Default::default(),
                coverage: Default::default(),
            })
        })
    }
    fn pipeline_cache_validation_key(&self) -> Option<[u8; 16]> {
        // The OS build supplies the Metal compiler; the device name the GPU.
        let os = NSProcessInfo::processInfo().operatingSystemVersionString();
        let os = alloc::string::ToString::to_string(&*os);
        let name = alloc::string::ToString::to_string(&*self.shared.device.name());
        let parts: [&[u8]; 3] = [b"wgpu-metal-binary-archives-v2", name.as_bytes(), os.as_bytes()];
        let mut key = [0; 16];
        key[..8].copy_from_slice(&fnv(0xcbf2_9ce4_8422_2325, &parts).to_be_bytes());
        key[8..].copy_from_slice(&fnv(0x8422_2325_cbf2_9ce4, &parts).to_be_bytes());
        Some(key)
    }
    unsafe fn pipeline_cache_get_data(&self, cache: &super::PipelineCache) -> Option<Vec<u8>> {
        match self.archive_checkpoint(cache, None) {
            Ok(ArchiveCheckpoint { data: ArchiveData::Archived(data), .. }) => Some(data),
            Ok(_) => None,
            Err(error) => {
                log::warn!("Metal binary archive checkpoint failed: {error}");
                None
            }
        }
    }
    unsafe fn destroy_pipeline_cache(&self, _: super::PipelineCache) {}

    unsafe fn create_query_set(
        &self,
        desc: &wgt::QuerySetDescriptor<crate::Label>,
    ) -> DeviceResult<super::QuerySet> {
        autoreleasepool(|_| {
            match desc.ty {
                wgt::QueryType::Occlusion => {
                    let size = desc.count as u64 * crate::QUERY_SIZE;
                    let _admission = self.admit_memory(desc.label, || size)?;
                    let options = MTLResourceOptions::empty();
                    //TODO: HazardTrackingModeUntracked
                    let raw_buffer = self
                        .shared
                        .device
                        .newBufferWithLength_options(size as usize, options)
                        .ok_or(crate::DeviceError::OutOfMemory)?;
                    if let Some(label) = desc.label {
                        raw_buffer.setLabel(Some(&NSString::from_str(label)));
                    }
                    Ok(super::QuerySet {
                        raw_buffer,
                        counter_sample_buffer: None,
                        ty: desc.ty,
                    })
                }
                wgt::QueryType::Timestamp => {
                    let size = desc.count as usize * crate::QUERY_SIZE as usize;
                    let device = &self.shared.device;
                    let options = MTLResourceOptions::empty();
                    let admission = self.admit_memory(desc.label, || {
                        device.heapBufferSizeAndAlignWithLength_options(size, options).size as u64
                    })?;
                    // The timer-query blit fallback uses this for a dummy write.
                    let destination_buffer = device
                        .newBufferWithLength_options(size, options)
                        .ok_or(crate::DeviceError::OutOfMemory)?;

                    let csb_desc = MTLCounterSampleBufferDescriptor::new();
                    csb_desc.setStorageMode(MTLStorageMode::Shared);
                    unsafe { csb_desc.setSampleCount(desc.count as _) };
                    if let Some(label) = desc.label {
                        csb_desc.setLabel(&NSString::from_str(label));
                    }

                    let counter_sets = device.counterSets().ok_or(crate::DeviceError::Unexpected)?;
                    let timestamp_counter = match counter_sets
                        .iter()
                        .find(|cs| &*cs.name() == ns_string!("timestamp"))
                    {
                        Some(counter) => counter,
                        None => {
                            log::error!("Failed to obtain timestamp counter set.");
                            return Err(crate::DeviceError::Unexpected);
                        }
                    };
                    csb_desc.setCounterSet(Some(&timestamp_counter));

                    let limit = crate::worker_memory::limit();
                    if let Some(limit) = limit {
                        let sample_bytes = desc.count as usize * size_of::<objc2_metal::MTLCounterResultTimestamp>();
                        self.check_worker_memory(
                            limit,
                            desc.label,
                            objc2_foundation::NSRoundUpToMultipleOfPageSize(sample_bytes) as u64,
                        )?;
                    }

                    let counter_sample_buffer =
                        match device.newCounterSampleBufferWithDescriptor_error(&csb_desc) {
                            Ok(buffer) => buffer,
                            Err(err) => {
                                log::error!("Failed to create counter sample buffer: {err:?}");
                                if &*err.domain() == unsafe { objc2_metal::MTLCounterErrorDomain }
                                    && err.code() == objc2_metal::MTLCounterSampleBufferError::OutOfMemory.0 {
                                    return Err(crate::DeviceError::AllocationOutOfMemory(format!(
                                        "Metal counter buffer {:?} ({} samples): {err:?}", desc.label, desc.count
                                    )));
                                }
                                return Err(crate::DeviceError::Unexpected);
                            }
                        };

                    // The counter buffer uses a driver-specific layout. Check
                    // the actual charge before releasing the allocation lock.
                    if let Some(limit) = limit {
                        self.check_worker_memory(limit, desc.label, 0)?;
                    }
                    drop(admission);
                    self.counters.query_sets.add(1);

                    Ok(super::QuerySet {
                        raw_buffer: destination_buffer,
                        counter_sample_buffer: Some(counter_sample_buffer),
                        ty: desc.ty,
                    })
                }
                _ => {
                    todo!()
                }
            }
        })
    }

    unsafe fn destroy_query_set(&self, _set: super::QuerySet) {
        self.counters.query_sets.sub(1);
    }

    unsafe fn create_fence(&self) -> DeviceResult<super::Fence> {
        self.counters.fences.add(1);
        // https://developer.apple.com/documentation/metal/mtlsharedevent
        let shared_event = if available!(macos = 10.14, ios = 12.0, tvos = 12.0, visionos = 1.0) {
            self.shared.device.newSharedEvent() // This should be supported on said devices, but some sandbox environments may still restrict it, making it return `None`.
        } else {
            None
        };
        Ok(super::Fence {
            completion: None,
            completed_value: 0,
            pending_signals: Vec::new(),
            shared_event,
        })
    }

    unsafe fn destroy_fence(&self, _fence: super::Fence) {
        self.counters.fences.sub(1);
    }

    unsafe fn get_fence_value(&self, fence: &super::Fence) -> DeviceResult<crate::FenceValue> {
        fence.get_latest()
    }
    unsafe fn wait(
        &self,
        fence: &super::Fence,
        wait_value: crate::FenceValue,
        timeout: Option<core::time::Duration>,
    ) -> DeviceResult<bool> {
        let start = time::Instant::now();
        loop {
            // Poll every buffer even when this fence value was already reached.
            // A device failure must precede readback, not become a successful wait.
            if fence.get_latest()? >= wait_value { return Ok(true); }
            // The queue serial that signals this value: every buffer up to it must finish.
            let Some(serial) = fence.pending_signals.iter().find(|(value, _)| *value >= wait_value).map(|(_, serial)| *serial) else {
                return Err(crate::DeviceError::LostWithReason(format!(
                    "Metal has no active command buffer for fence value {wait_value}"
                )));
            };
            let remaining = match timeout {
                Some(timeout) => match timeout.checked_sub(start.elapsed()) {
                    Some(remaining) if !remaining.is_zero() => Some(remaining),
                    _ => return Ok(false),
                },
                None => None,
            };
            // A pending signal was pushed by a submission, which set the fence's queue. Sleep until the queue's
            // completed handlers have reported every buffer up to that serial (one wake-up, when the last of them
            // finishes), then poll again: the statuses are what publishes the fence.
            let Some(completion) = fence.completion.as_ref() else { return Ok(false) };
            completion.wait_for(serial, remaining);
        }
    }

    unsafe fn start_graphics_debugger_capture(&self) -> bool {
        // https://developer.apple.com/documentation/metal/mtlcapturemanager
        if !available!(macos = 10.13, ios = 11.0, tvos = 11.0, visionos = 1.0) {
            return false;
        }
        let device = &self.shared.device;
        let shared_capture_manager = unsafe { MTLCaptureManager::sharedCaptureManager() };
        let default_capture_scope = shared_capture_manager.newCaptureScopeWithDevice(device);
        shared_capture_manager.setDefaultCaptureScope(Some(&default_capture_scope));
        #[allow(deprecated)]
        shared_capture_manager.startCaptureWithScope(&default_capture_scope);
        default_capture_scope.beginScope();
        true
    }

    unsafe fn stop_graphics_debugger_capture(&self) {
        let shared_capture_manager = unsafe { MTLCaptureManager::sharedCaptureManager() };
        if let Some(default_capture_scope) = shared_capture_manager.defaultCaptureScope() {
            default_capture_scope.endScope();
        }
        shared_capture_manager.stopCapture();
    }

    unsafe fn get_acceleration_structure_build_sizes(
        &self,
        descriptor: &crate::GetAccelerationStructureBuildSizesDescriptor<super::Buffer>,
    ) -> crate::AccelerationStructureBuildSizes {
        let acceleration_structure_descriptor =
            conv::map_acceleration_structure_descriptor(descriptor.entries, descriptor.flags);
        let info = self
            .shared
            .device
            .accelerationStructureSizesWithDescriptor(&acceleration_structure_descriptor);
        crate::AccelerationStructureBuildSizes {
            acceleration_structure_size: info.accelerationStructureSize as u64,
            update_scratch_size: info.refitScratchBufferSize as u64,
            build_scratch_size: info.buildScratchBufferSize as u64,
        }
    }

    unsafe fn get_acceleration_structure_device_address(
        &self,
        acceleration_structure: &super::AccelerationStructure,
    ) -> wgt::BufferAddress {
        acceleration_structure.raw.gpuResourceID().to_raw()
    }

    unsafe fn create_acceleration_structure(
        &self,
        descriptor: &crate::AccelerationStructureDescriptor,
    ) -> Result<super::AccelerationStructure, crate::DeviceError> {
        let _admission = self.admit_memory(descriptor.label, || descriptor.size)?;
        autoreleasepool(|_| {
            Ok(super::AccelerationStructure {
                raw: self
                    .shared
                    .device
                    .newAccelerationStructureWithSize(descriptor.size as usize)
                    .ok_or(crate::DeviceError::OutOfMemory)?,
            })
        })
    }

    unsafe fn destroy_acceleration_structure(
        &self,
        _acceleration_structure: super::AccelerationStructure,
    ) {
        // self.counters.acceleration_structures.sub(1);
    }

    fn tlas_instance_layout(&self) -> Option<crate::TlasInstanceLayout> {
        Some(tlas_instance_layout())
    }

    fn tlas_instance_to_bytes(&self, instance: TlasInstance) -> Vec<u8> {
        tlas_instance_to_bytes(instance)
    }

    fn get_internal_counters(&self) -> wgt::HalCounters {
        self.counters.as_ref().clone()
    }

    fn check_if_oom(&self) -> Result<(), crate::DeviceError> {
        // TODO: see https://github.com/gfx-rs/wgpu/issues/7460

        Ok(())
    }
}

#[cfg(test)]
mod compute_pipeline_tests {
    use super::*;
    use crate::Device as _;

    #[test]
    fn material_link_preserves_aliased_slot_order() {
        let units = ["b", "", "a", "b", "c", "a"].map(|name| MaterialUnit {
            name: name.to_owned(),
            source: String::new(),
            math_mode: wgt::ShaderMathMode::Fast,
        });
        let (distinct, slots) = material_link_slots(&units);
        assert_eq!(distinct, [0, 2, 4]);
        assert_eq!(slots, [Some(0), None, Some(1), Some(0), Some(2), Some(1)]);
        for (slot, index) in slots.into_iter().enumerate() {
            match index {
                Some(index) => assert_eq!(units[distinct[index]].name, units[slot].name),
                None => assert!(units[slot].name.is_empty()),
            }
        }
        // Distinct math modes for the same function name never alias.
        let mixed = [
            MaterialUnit { name: "m".into(), source: String::new(), math_mode: wgt::ShaderMathMode::Fast },
            MaterialUnit { name: "m".into(), source: String::new(), math_mode: wgt::ShaderMathMode::Safe },
        ];
        let (distinct, slots) = material_link_slots(&mixed);
        assert_eq!(distinct, [0, 1]);
        assert_eq!(slots, [Some(0), Some(1)]);
    }

    #[test]
    fn failed_caller_releases_scoped_materials() {
        let pending = PendingMaterials::default();
        for entered_hal in [false, true] {
            let result = pending.with(
                vec![MaterialUnit {
                    name: "material".into(),
                    source: "source".into(),
                    math_mode: wgt::ShaderMathMode::Fast,
                }],
                || {
                    if entered_hal {
                        assert_eq!(pending.current().unwrap()[0].name, "material");
                    }
                    Err::<(), _>("caller failed")
                },
            );
            assert!(result.is_err());
            assert!(pending.current().is_none(), "next table-free request inherited a material");
        }
    }

    #[test]
    fn failed_material_linkage_does_not_count_a_live_pipeline() {
        let raw = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal GPU required");
        let device = unsafe { super::super::Device::device_from_raw(raw, wgt::Features::empty()) };
        let layout = unsafe {
            device.create_pipeline_layout(&crate::PipelineLayoutDescriptor {
                label: None,
                flags: crate::PipelineLayoutFlags::empty(),
                bind_group_layouts: &[],
                immediate_size: 0,
            })
        }.unwrap();
        let module = unsafe {
            device.create_shader_module(
                &crate::ShaderModuleDescriptor {
                    label: None,
                    runtime_checks: wgt::ShaderRuntimeChecks::default(),
                },
                crate::ShaderInput::Msl {
                    shader: "kernel void path_raygen() {}",
                    num_workgroups: (1, 1, 1),
                    math_mode: wgt::ShaderMathMode::Fast,
                },
            )
        }.unwrap();
        let descriptor = crate::ComputePipelineDescriptor {
            label: None,
            layout: &layout,
            stage: crate::ProgrammableStage {
                module: &module,
                entry_point: "path_raygen",
                constants: &Default::default(),
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        };
        let live = &device.counters.compute_pipelines;
        let before = live.read();
        let bad_caller = unsafe {
            device.create_shader_module(
                &crate::ShaderModuleDescriptor { label: None, runtime_checks: Default::default() },
                crate::ShaderInput::Msl {
                    shader: "kernel void another_entry() {}",
                    num_workgroups: (1, 1, 1),
                    math_mode: wgt::ShaderMathMode::Fast,
                },
            )
        }.unwrap();
        let caller_request = crate::ComputePipelineDescriptor {
            stage: crate::ProgrammableStage { module: &bad_caller, ..descriptor.stage.clone() },
            ..descriptor
        };
        let result = device.with_stage_materials(
            vec![MaterialUnit {
                name: "unexpected".into(),
                source: "#error stale unit".into(),
                math_mode: wgt::ShaderMathMode::Fast,
            }],
            || unsafe { device.create_compute_pipeline(&caller_request) },
        );
        assert!(matches!(result, Err(crate::PipelineError::EntryPoint(naga::ShaderStage::Compute))), "{result:?}");
        let plain = unsafe { device.create_compute_pipeline(&descriptor) }.unwrap();
        assert!(plain.material_table.is_none());
        unsafe { device.destroy_compute_pipeline(plain); device.destroy_shader_module(bad_caller); }

        let result = device.with_stage_materials(
            vec![MaterialUnit {
                name: "broken_material".into(),
                source: "#error deliberate material test failure".into(),
                math_mode: wgt::ShaderMathMode::Fast,
            }],
            || unsafe { device.create_compute_pipeline(&descriptor) },
        );
        assert!(matches!(
            result,
            Err(crate::PipelineError::Linkage(stages, ref message))
                if stages == wgt::ShaderStages::COMPUTE && message.contains("deliberate material test failure")
        ), "{result:?}");
        assert_eq!(live.read(), before);

        let pipeline = unsafe { device.create_compute_pipeline(&descriptor) }.unwrap();
        let expected = wgt::HalCounters::default().compute_pipelines;
        expected.add(1); // Counters only record deltas with wgpu-types/counters enabled.
        assert_eq!(live.read(), before + expected.read());
        unsafe {
            device.destroy_compute_pipeline(pipeline);
            device.destroy_shader_module(module);
            device.destroy_pipeline_layout(layout);
        }
        assert_eq!(live.read(), before);
    }

    #[test]
    fn batched_material_libraries_preserve_pragmas_and_isolate_namespaces() {
        let bindings = "struct VorkBindings {\n    constant void* b0;\n};\nusing VorkFunction = void(thread void*, thread const VorkBindings*);\n";
        let unit = |pragma: &str, name: &str, value: u32| {
            format!(
                "{pragma}#include <metal_stdlib>\nusing namespace metal;\nstruct Helper {{ uint x; }};\n{bindings}[[visible]] void {name}(thread void* payload, thread const VorkBindings* bindings)\n{{\n    Helper h = {{ {value}u }};\n    *static_cast<thread uint*>(payload) = h.x;\n}}\n"
            )
        };
        let a = unit("", "material_a", 1);
        let b = unit("", "material_b", 2);
        // Safe-math units are partitioned by explicit ShaderMathMode even when
        // a leading comment precedes the pragma or no pragma is present.
        let c = unit("// leading comment\n#pragma METAL fp math_mode(safe)\n", "material_c", 3);
        let d = unit("// leading comment\n#pragma METAL fp math_mode(safe)\n", "material_d", 4);
        let e = unit("", "material_e", 5);
        let sorted = [
            ("material_a", a.as_str(), wgt::ShaderMathMode::Fast),
            ("material_b", b.as_str(), wgt::ShaderMathMode::Fast),
            ("material_c", c.as_str(), wgt::ShaderMathMode::Safe),
            ("material_d", d.as_str(), wgt::ShaderMathMode::Safe),
            ("material_e", e.as_str(), wgt::ShaderMathMode::Safe),
        ];
        // Fast-math and safe-math units must never share a batch even with identical pragmas.
        let batches = plan_material_batches(&sorted, 1);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].iter().map(|&(n, _, _)| n).collect::<Vec<_>>(), vec!["material_a", "material_b"]);
        assert!(batches[0].iter().all(|&(_, _, m)| m == wgt::ShaderMathMode::Fast));
        assert_eq!(batches[1].iter().map(|&(n, _, _)| n).collect::<Vec<_>>(), vec!["material_c", "material_d", "material_e"]);
        assert!(batches[1].iter().all(|&(_, _, m)| m == wgt::ShaderMathMode::Safe));

        let combined_fast = combine_material_batch(&batches[0]).expect("fast batch combines");
        assert_eq!(combined_fast.matches("#include <metal_stdlib>").count(), 1);
        assert_eq!(combined_fast.matches("struct VorkBindings {").count(), 1);
        assert!(combined_fast.contains("namespace vork_batch_0 {"));
        assert!(combined_fast.contains("namespace vork_batch_1 {"));
        assert!(combined_fast.contains("[[visible]] void material_a("));
        assert!(combined_fast.contains("[[visible]] void material_b("));

        let combined_safe = combine_material_batch(&batches[1]).expect("safe batch combines");
        assert!(combined_safe.contains("[[visible]] void material_c("));
        assert!(combined_safe.contains("[[visible]] void material_d("));
        assert!(combined_safe.contains("[[visible]] void material_e("));
        assert!(combine_material_batch(&[
            ("material_a", a.as_str(), wgt::ShaderMathMode::Fast),
            ("material_e", e.as_str(), wgt::ShaderMathMode::Safe),
        ]).is_none());
    }

    #[test]
    fn passthrough_safe_math_policy_applies_without_leading_pragmas() {
        use objc2_metal::{MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder};
        autoreleasepool(|_| {
            let raw = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal GPU required");
            let queue = raw.newCommandQueue().expect("Metal command queue required");
            let device = unsafe { super::super::Device::device_from_raw(raw.clone(), wgt::Features::empty()) };
            let cases = [
                "// leading comment before pragma\n#pragma METAL fp math_mode(safe)\n",
                "\n#pragma METAL fp math_mode(safe)\n",
                "#define VORK_MARKER 1\n#pragma METAL fp math_mode(safe)\n",
                "// no pragma at all\n",
            ];
            let bind_group_layout = unsafe {
                device.create_bind_group_layout(&crate::BindGroupLayoutDescriptor {
                    label: None,
                    flags: crate::BindGroupLayoutFlags::empty(),
                    entries: &[
                        wgt::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgt::ShaderStages::COMPUTE,
                            ty: wgt::BindingType::Buffer {
                                ty: wgt::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgt::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgt::ShaderStages::COMPUTE,
                            ty: wgt::BindingType::Buffer {
                                ty: wgt::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                })
            }
            .unwrap();
            let pipeline_layout = unsafe {
                device.create_pipeline_layout(&crate::PipelineLayoutDescriptor {
                    label: None,
                    flags: crate::PipelineLayoutFlags::empty(),
                    bind_group_layouts: &[Some(&bind_group_layout)],
                    immediate_size: 0,
                })
            }
            .unwrap();
            let flex_group_layout = unsafe {
                device.create_bind_group_layout(&crate::BindGroupLayoutDescriptor {
                    label: None,
                    flags: crate::BindGroupLayoutFlags::empty(),
                    entries: &[
                        wgt::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgt::ShaderStages::COMPUTE,
                            ty: wgt::BindingType::Buffer {
                                ty: wgt::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgt::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgt::ShaderStages::COMPUTE,
                            ty: wgt::BindingType::Buffer {
                                ty: wgt::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgt::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgt::ShaderStages::COMPUTE,
                            ty: wgt::BindingType::Buffer {
                                ty: wgt::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: core::num::NonZeroU32::new(1),
                        },
                    ],
                })
            }
            .unwrap();
            let flex_pipeline_layout = unsafe {
                device.create_pipeline_layout(&crate::PipelineLayoutDescriptor {
                    label: None,
                    flags: crate::PipelineLayoutFlags::empty(),
                    bind_group_layouts: &[Some(&flex_group_layout)],
                    immediate_size: 0,
                })
            }
            .unwrap();

            let dispatch = |pipeline: &super::super::ComputePipeline| -> (u32, f32) {
                let input = raw.newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared).unwrap();
                let output = raw.newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared).unwrap();
                unsafe {
                    let ptr = input.contents().cast::<f32>().as_ptr();
                    ptr.add(0).write(f32::NAN);
                    ptr.add(1).write(100_000.0_f32);
                }
                let cmd = queue.commandBuffer().unwrap();
                let enc = cmd.computeCommandEncoder().unwrap();
                enc.setComputePipelineState(&pipeline.raw);
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&input), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&output), 0, 1);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: 1, height: 1, depth: 1 },
                    MTLSize { width: 1, height: 1, depth: 1 },
                );
                enc.endEncoding();
                cmd.commit();
                cmd.waitUntilCompleted();
                unsafe {
                    let out = output.contents().cast::<u32>().as_ptr();
                    (*out.add(0), f32::from_bits(*out.add(1)))
                }
            };

            let run = |prefix: &str, flexible: bool, math_mode: wgt::ShaderMathMode| -> (u32, f32) {
                let (extra_decl, extra_arg, layout) = if flexible {
                    (
                        "struct DummyTable { uint device* handles[]; };\n",
                        ", DummyTable constant* unused_table [[buffer(2)]]",
                        &flex_pipeline_layout,
                    )
                } else {
                    ("", "", &pipeline_layout)
                };
                let source = format!(
                    r#"{prefix}#include <metal_stdlib>
using namespace metal;
{extra_decl}kernel void check(device const float* input [[buffer(0)]], device uint* out_bits [[buffer(1)]]{extra_arg},
    uint i [[thread_position_in_grid]]) {{
    if (i != 0) return;
    out_bits[0] = uint(isnan(input[0]));
    out_bits[1] = as_type<uint>(sin(input[1]));
}}
"#
                );
                let module = unsafe {
                    device.create_shader_module(
                        &crate::ShaderModuleDescriptor {
                            label: Some("safe math policy test"),
                            runtime_checks: wgt::ShaderRuntimeChecks::unchecked(),
                        },
                        crate::ShaderInput::Msl {
                            shader: &source,
                            num_workgroups: (1, 1, 1),
                            math_mode,
                        },
                    )
                }
                .expect("create passthrough shader module");
                let pipeline = unsafe {
                    device.create_compute_pipeline(&crate::ComputePipelineDescriptor {
                        label: Some("safe math policy pipeline"),
                        layout,
                        stage: crate::ProgrammableStage {
                            module: &module,
                            entry_point: "check",
                            constants: &Default::default(),
                            zero_initialize_workgroup_memory: false,
                        },
                        cache: None,
                    })
                }
                .expect("create passthrough compute pipeline");
                let result = dispatch(&pipeline);
                unsafe {
                    device.destroy_compute_pipeline(pipeline);
                    device.destroy_shader_module(module);
                }
                result
            };

            let expected_sin = 100_000.0_f32.sin();
            // Sanity check: fast math degrades sin(100000.0f) via fast FP32 library functions.
            let (_, fast_sin) = run(cases[0], false, wgt::ShaderMathMode::Fast);
            assert!(
                (fast_sin - expected_sin).abs() > 1e-3,
                "expected fast FP32 sin(100000) to diverge from precise sin ({expected_sin}), got {fast_sin}"
            );
            // Every prefix variant must preserve NaN and use precise FP32 sin under ShaderMathMode::Safe,
            // both when compiled eagerly in create_shader_module and lazily for flexible argument tables.
            for flexible in [false, true] {
                for prefix in cases {
                    let (is_nan, safe_sin) = run(prefix, flexible, wgt::ShaderMathMode::Safe);
                    assert_eq!(
                        is_nan, 1,
                        "expected isnan(NaN)==1 under Safe math (flexible={flexible}) for prefix {prefix:?}"
                    );
                    assert!(
                        (safe_sin - expected_sin).abs() < 1e-5,
                        "expected precise sin(100000) ({expected_sin}) under Safe math (flexible={flexible}) for prefix {prefix:?}, got {safe_sin}"
                    );
                }
            }
            unsafe {
                device.destroy_pipeline_layout(flex_pipeline_layout);
                device.destroy_bind_group_layout(flex_group_layout);
                device.destroy_pipeline_layout(pipeline_layout);
                device.destroy_bind_group_layout(bind_group_layout);
            }
        });
    }
}

#[cfg(test)]
mod argument_buffer_tests {
    use super::*;

    #[test]
    fn argument_buffer_allocation_failure_is_out_of_memory() {
        let count = core::num::NonZeroU32::new(16).unwrap();
        let result = new_argument_buffer(count, |length, _| {
            assert_eq!(length, 16 * size_of::<MTLResourceID>());
            None
        });
        assert!(matches!(result, Err(crate::DeviceError::OutOfMemory)));
    }
    #[test]
    fn flexible_argument_tables_use_each_binding_capacity() {
        let source = r#"
struct Textures;
struct Textures { texture2d<float> handles[]; };
struct Samplers { sampler handles[]; };
struct Buffers { uint device* buffers[]; };
struct Fixed { uint device* buffers[3]; };
kernel void check(Textures constant* t [[buffer(14)]], Samplers constant* s [[buffer(15)]],
                  Buffers constant* b [[buffer(21)]], Fixed constant* f [[buffer(22)]]) {}
"#;
        for (textures, samplers, buffers) in [(1, 1, 1), (1025, 65, 7)] {
            let actual = specialize_argument_arrays(source, &[(14, textures), (15, samplers), (21, buffers)]).unwrap();
            assert!(actual.contains(&format!("texture2d<float> handles[{textures}];")));
            assert!(actual.contains(&format!("sampler handles[{samplers}];")));
            assert!(actual.contains(&format!("uint device* buffers[{buffers}];")));
            assert!(actual.contains("uint device* buffers[3];"));
            assert!(!actual.contains("[];"));
        }
        assert!(specialize_argument_arrays(source, &[(14, 1)]).is_err());
        let conflict = source.replace("Fixed constant* f", "Textures constant* f");
        assert!(specialize_argument_arrays(&conflict, &[(14, 1), (15, 1), (21, 1), (22, 2)]).is_err());
        let unknown = "struct Mixed { uint count; sampler handles[]; };";
        assert!(specialize_argument_arrays(unknown, &[]).is_err());
    }



    /// Execute the last declared slot, including a padded tail. Real resource
    /// handles and a nonzero buffer offset exercise the native Tier-2 ABI.
    #[test]
    #[allow(deprecated)] // Match the HAL's sampled-texture residency usage.
    fn native_argument_prefix_tail_execution() {
        use objc2_metal::{MTLCommandQueue, MTLComputeCommandEncoder,
            MTLCommandEncoder, MTLResourceUsage, MTLRegion, MTLOrigin, MTLTextureUsage};
        autoreleasepool(|_| {
            let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal GPU required");
            let queue = device.newCommandQueue().expect("Metal command queue required");
            let texture_desc = MTLTextureDescriptor::new();
            texture_desc.setPixelFormat(MTLPixelFormat::RGBA32Float);
            texture_desc.setStorageMode(MTLStorageMode::Shared);
            texture_desc.setUsage(MTLTextureUsage::ShaderRead);
            unsafe { texture_desc.setWidth(1); texture_desc.setHeight(1); }
            let texture = device.newTextureWithDescriptor(&texture_desc).unwrap();
            let pixel = [3.0f32; 4];
            unsafe { texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize { width: 1, height: 1, depth: 1 } },
                0, NonNull::new(pixel.as_ptr().cast_mut().cast()).unwrap(), 16); }
            let sampler_desc = MTLSamplerDescriptor::new();
            sampler_desc.setSupportArgumentBuffers(true);
            let sampler = device.newSamplerStateWithDescriptor(&sampler_desc).unwrap();
            let data = device.newBufferWithLength_options((1024 + 64) * 4, MTLResourceOptions::StorageModeShared).unwrap();
            for index in 0..1024 {
                unsafe { data.contents().cast::<u32>().as_ptr().add(64 + index).write(17 + index as u32); }
            }
            for capacity in [16, 64, 1024] {
                let source = format!(r#"
#include <metal_stdlib>
using namespace metal;
struct Args {{ array<texture2d<float>, {capacity}> t [[id(0)]];
    array<sampler, {capacity}> s [[id({capacity})]];
    array<device uint*, {capacity}> b [[id({twice})]]; }};
kernel void check(constant Args& a [[buffer(0)]], device uint* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {{
    out[i] = a.b[i][0] + uint(a.t[i].sample(a.s[i], float2(0.5)).x);
}}
"#, twice = capacity * 2);
                let library = device.newLibraryWithSource_options_error(&NSString::from_str(&source), None).unwrap();
                let function = library.newFunctionWithName(&NSString::from_str("check")).unwrap();
                let pipeline = device.newComputePipelineStateWithFunction_error(&function).unwrap();
                for supplied in [1, 2, capacity] {
                    // Three contiguous arrays use the same production allocation/tail helper.
                    let args = new_argument_buffer(
                        core::num::NonZeroU32::new(capacity * 3).unwrap(),
                        |length, options| device.newBufferWithLength_options(length, options),
                    ).unwrap();
                    assert_eq!(args.length(), capacity as usize * 3 * 8);
                    let slots = unsafe { core::slice::from_raw_parts_mut(args.contents().cast::<u64>().as_ptr(), capacity as usize * 3) };
                    for (kind, (array, handle)) in slots.chunks_exact_mut(capacity as usize).zip([
                        texture.gpuResourceID().to_raw(), sampler.gpuResourceID().to_raw(), data.gpuAddress() + 256]).enumerate() {
                        array.fill(u64::MAX);
                        for (index, slot) in array[..supplied as usize].iter_mut().enumerate() {
                            *slot = handle + if kind == 2 { index as u64 * 4 } else { 0 };
                        }
                        fill_argument_buffer_tail(array, supplied as usize);
                    }
                    let output = device.newBufferWithLength_options(capacity as usize * 4, MTLResourceOptions::StorageModeShared).unwrap();
                    let command = queue.commandBuffer().unwrap();
                    let encoder = command.computeCommandEncoder().unwrap();
                    encoder.setComputePipelineState(&pipeline);
                    unsafe {
                        encoder.setBuffer_offset_atIndex(Some(&args), 0, 0);
                        encoder.setBuffer_offset_atIndex(Some(&output), 0, 1);
                    }
                    encoder.useResource_usage(ProtocolObject::from_ref(&*data), MTLResourceUsage::Read);
                    encoder.useResource_usage(ProtocolObject::from_ref(&*texture), MTLResourceUsage::Sample);
                    encoder.dispatchThreads_threadsPerThreadgroup(
                        MTLSize { width: capacity as usize, height: 1, depth: 1 },
                        MTLSize { width: 1, height: 1, depth: 1 });
                    encoder.endEncoding();
                    command.commit();
                    command.waitUntilCompleted();
                    assert_eq!(command.status(), MTLCommandBufferStatus::Completed, "{:?}", command.error());
                    let result = unsafe { core::slice::from_raw_parts(output.contents().cast::<u32>().as_ptr(), capacity as usize) };
                    for (index, &value) in result.iter().enumerate() {
                        let expected = 20 + if index < supplied as usize { index as u32 } else { 0 };
                        assert_eq!(value, expected, "capacity={capacity} prefix={supplied} slot={index}");
                    }
                }
            }
        });
    }

    #[test]
    fn partially_bound_arrays_have_full_storage_and_valid_tail() {
        let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal device required");
        // Texture, sampler, and buffer array capacities; test both one and
        // multiple supplied handles, plus the fully bound case.
        for capacity in [1024, 64, 16] {
            for supplied in [1, 2, capacity] {
                let buffer = new_argument_buffer(
                    core::num::NonZeroU32::new(capacity).unwrap(),
                    |length, options| device.newBufferWithLength_options(length, options),
                ).unwrap();
                assert_eq!(buffer.length(), capacity as usize * 8);
                let contents = unsafe {
                    core::slice::from_raw_parts_mut(
                        buffer.contents().cast::<u64>().as_ptr(),
                        capacity as usize,
                    )
                };
                // Poison all slots so the test catches an uninitialized tail.
                contents.fill(u64::MAX);
                for (index, handle) in contents[..supplied as usize].iter_mut().enumerate() {
                    *handle = 100 + index as u64;
                }
                fill_argument_buffer_tail(contents, supplied as usize);
                for (index, &handle) in contents.iter().enumerate() {
                    assert_eq!(
                        handle,
                        if index < supplied as usize {
                            100 + index as u64
                        } else {
                            100
                        }
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod binary_archive_tests {
    use super::*;
    use crate::Device as _;

    #[test]
    fn archive_add_failure_preserves_the_pipeline_and_later_saves() {
        autoreleasepool(|_| {
            let raw = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal GPU required");
            let source = NSString::from_str("kernel void refused() {} kernel void saved(device uint* out [[buffer(0)]]) { *out = 17; }");
            let library = raw.newLibraryWithSource_options_error(&source, None).unwrap();
            let descriptor = |name| {
                let descriptor = MTLComputePipelineDescriptor::new();
                descriptor.setComputeFunction(Some(&library.newFunctionWithName(&NSString::from_str(name)).unwrap()));
                descriptor
            };
            let refused = descriptor("refused");
            let saved = descriptor("saved");
            let create = |descriptor: &Retained<MTLComputePipelineDescriptor>| {
                let descriptor = descriptor.clone();
                let raw = &raw;
                move |archives: Option<&NSArray<ProtocolObject<dyn MTLBinaryArchive>>>, options| {
                    descriptor.setBinaryArchives(archives);
                    raw.newComputePipelineStateWithDescriptor_options_reflection_error(&descriptor, options, None)
                }
            };
            for deferred in [false, true] {
                let device = unsafe { super::super::Device::device_from_raw(raw.clone(), wgt::Features::PIPELINE_CACHE) };
                let cache = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: None }) }.unwrap();
                let add_attempts = Arc::new(core::sync::atomic::AtomicUsize::new(0));
                let attempts = add_attempts.clone();
                let serializing = deferred.then(|| cache.files.lock());
                let pipeline = through_archive(
                    Some(&cache), compile_admission::service(),
                    Some("refused"), 0, create(&refused), move |_| {
                        attempts.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                        // SAFETY: The domain is a valid NSString and there is no user info.
                        Err(unsafe {
                            NSError::errorWithDomain_code_userInfo(
                                MTLBinaryArchiveDomain, MTLBinaryArchiveError::CompilationFailure.0 as isize, None,
                            )
                        })
                    },
                ).expect("archive recording must preserve the pipeline");
                drop(serializing);
                assert!(pipeline.maxTotalThreadsPerThreadgroup() > 0);
                let checkpoint = device.archive_checkpoint(&cache, None).unwrap();
                assert!(matches!(checkpoint.data, ArchiveData::AllExcluded));
                let coverage = checkpoint.coverage;
                assert_eq!((coverage.archived, coverage.excluded), (0, 1));
                assert_eq!(add_attempts.load(core::sync::atomic::Ordering::Relaxed), 1);
                through_archive(
                    Some(&cache), compile_admission::service(),
                    Some("saved"), 0, create(&saved), add(&saved),
                ).unwrap();
                assert_eq!(cache.pending.lock().len(), 1);
                let data = unsafe { device.pipeline_cache_get_data(&cache) }.expect("saved after refused addition");
                let reloaded = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: Some(&data) }) }.unwrap();
                assert!(create(&saved)(Some(&reloaded.lookup()), MTLPipelineOption::FailOnBinaryArchiveMiss).is_ok());
            }
        });
    }

    fn add(descriptor: &Retained<MTLComputePipelineDescriptor>) -> impl Fn(&ProtocolObject<dyn MTLBinaryArchive>) -> Result<(), Retained<NSError>> + Clone + 'static {
        let descriptor = descriptor.clone();
        move |archive: &ProtocolObject<dyn MTLBinaryArchive>| archive.addComputePipelineFunctionsWithDescriptor_error(&descriptor)
    }

    #[test]
    fn archive_checkpoint_recovers_survivors_and_reports_exclusions() {
        autoreleasepool(|_| {
            let raw = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal GPU required");
            let device = unsafe { super::super::Device::device_from_raw(raw.clone(), wgt::Features::PIPELINE_CACHE) };
            let id = std::process::id();
            let source = format!(
                "#include <metal_stdlib>\n\
                 kernel void survivor(device uint* out [[buffer(0)]]) {{ *out = {id}u; }}\n\
                 kernel void refused(device uint* out [[buffer(0)]]) {{ *out = {id}u + 1u; }}"
            );
            let library = raw.newLibraryWithSource_options_error(&NSString::from_str(&source), None).unwrap();
            let descriptor = |name: &str| {
                let descriptor = MTLComputePipelineDescriptor::new();
                let function = library.newFunctionWithName(&NSString::from_str(name)).unwrap();
                descriptor.setComputeFunction(Some(&function));
                descriptor
            };
            let survivor = descriptor("survivor");
            let refused = descriptor("refused");
            let open = |data| unsafe {
                device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data }).unwrap()
            };
            let queue = |cache: &super::super::PipelineCache| {
                let (_, captures) = super::super::capture_archive_recipe(|| {
                    let additions = [("survivor", &survivor), ("refused", &refused)].map(|(label, descriptor)| ArchiveAddition {
                        label: Some(label.into()),
                        source_bytes: source.len() as u64,
                        add: alloc::rc::Rc::new(add(descriptor)),
                        first_failure: None,
                        capture: super::super::capture_archive_pipeline(),
                    });
                    cache.deferred.lock().extend(additions);
                });
                captures
            };
            let comp_failure = || unsafe {
                NSError::errorWithDomain_code_userInfo(
                    MTLBinaryArchiveDomain, MTLBinaryArchiveError::CompilationFailure.0 as isize, None,
                )
            };
            let cache = open(None);
            let fresh = device.archive_checkpoint(&cache, None).unwrap();
            assert!(matches!(fresh.data, ArchiveData::Empty));
            let captures = queue(&cache);
            assert!(captures.iter().all(|capture| capture.admission() == ArchiveAdmission::Pending));
            let checkpoint = device.checkpoint_archive(&cache, None, |archive, batch| {
                if batch.iter().any(|item| item.label.as_deref() == Some("refused")) {
                    return Err(comp_failure());
                }
                serialize_archive(archive)
            }).unwrap();
            let ArchiveData::Archived(data) = checkpoint.data else { panic!("the surviving pipeline must be serialized"); };
            assert_eq!((checkpoint.coverage.archived, checkpoint.coverage.excluded), (1, 1));
            assert_eq!(captures[0].admission(), ArchiveAdmission::Archived);
            assert_eq!(captures[1].admission(), ArchiveAdmission::Excluded);
            let reopened = open(Some(&data));
            let lookup = |descriptor: &MTLComputePipelineDescriptor| {
                descriptor.setBinaryArchives(Some(&reopened.lookup()));
                raw.newComputePipelineStateWithDescriptor_options_reflection_error(
                    descriptor, MTLPipelineOption::FailOnBinaryArchiveMiss, None,
                )
            };
            assert!(lookup(&survivor).is_ok());
            assert!(lookup(&refused).is_err());
            survivor.setBinaryArchives(None);
            refused.setBinaryArchives(None);

            let empty = open(None);
            let captures = queue(&empty);
            let error = device.checkpoint_archive(&empty, None, |_, _| Err(unsafe {
                NSError::errorWithDomain_code_userInfo(
                    MTLBinaryArchiveDomain, MTLBinaryArchiveError::InvalidFile.0 as isize, None,
                )
            })).unwrap_err();
            assert!(error.contains("serializing the recording archive"), "{error}");
            assert!(captures.iter().all(|capture| capture.admission() == ArchiveAdmission::Pending));
            let checkpoint = device.checkpoint_archive(&empty, None, |_, _| Err(comp_failure())).unwrap();
            assert!(matches!(checkpoint.data, ArchiveData::AllExcluded));
            assert_eq!((checkpoint.coverage.archived, checkpoint.coverage.excluded), (0, 2));
            assert!(captures.iter().all(|capture| capture.admission() == ArchiveAdmission::Excluded));
            assert!(empty.files.lock().is_empty());
            for _ in 0..3 {
                let checkpoint = device.checkpoint_archive(&empty, None, |_, _| panic!("exclusions were final")).unwrap();
                assert!(matches!(checkpoint.data, ArchiveData::AllExcluded));
                assert_eq!((checkpoint.coverage.archived, checkpoint.coverage.excluded), (0, 2));
            }
            assert!(matches!(
                unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor {
                    label: None, data: Some(&0u32.to_le_bytes()),
                }) },
                Err(crate::PipelineCacheError::Rejected(_))
            ));

            let captures = queue(&empty);
            let checkpoint = device.checkpoint_archive(&empty, None, |archive, _| serialize_archive(archive)).unwrap();
            assert!(matches!(checkpoint.data, ArchiveData::Archived(_)));
            assert_eq!((checkpoint.coverage.archived, checkpoint.coverage.excluded), (2, 2));
            assert!(captures.iter().all(|capture| capture.admission() == ArchiveAdmission::Archived));

            queue(&reopened);
            let retained = device.checkpoint_archive(&reopened, Some(0), |_, _| Err(comp_failure())).unwrap();
            assert!(matches!(retained.data, ArchiveData::Unchanged));
            assert_eq!((retained.coverage.archived, retained.coverage.excluded), (0, 2));
            assert_eq!(unsafe { device.pipeline_cache_get_data(&reopened) }.as_deref(), Some(data.as_slice()));
        });
    }

    #[test]
    fn archive_checkpoint_fails_on_an_exhausted_deferred_retry() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        use objc2_foundation::{NSDictionary, NSLocalizedDescriptionKey};

        autoreleasepool(|_| {
            let raw = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal GPU required");
            let device = unsafe { super::super::Device::device_from_raw(raw, wgt::Features::PIPELINE_CACHE) };
            let cache = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor {
                label: None, data: None,
            }) }.unwrap();
            let attempts = Arc::new(AtomicUsize::new(0));
            let count = attempts.clone();
            let (_, captures) = super::super::capture_archive_recipe(|| {
                cache.deferred.lock().push(ArchiveAddition {
                    label: Some("interrupted recording".into()),
                    source_bytes: 0,
                    add: alloc::rc::Rc::new(move |_| {
                        count.fetch_add(1, Ordering::Relaxed);
                        let message = ns_string!("Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED");
                        let info = NSDictionary::<NSString, objc2::runtime::AnyObject>::from_slices(
                            &[unsafe { NSLocalizedDescriptionKey }],
                            &[message],
                        );
                        Err(unsafe { NSError::errorWithDomain_code_userInfo(
                            MTLBinaryArchiveDomain, MTLBinaryArchiveError::CompilationFailure.0 as isize,
                            Some(info.as_ref()),
                        ) })
                    }),
                    first_failure: None,
                    capture: super::super::capture_archive_pipeline(),
                });
            });
            let error = device.checkpoint_archive(&cache, None, |_, _| panic!("failed additions cannot be sealed")).unwrap_err();
            assert!(error.contains("the one retry"), "{error}");
            assert!(error.contains("XPC_ERROR_CONNECTION_INTERRUPTED"), "{error}");
            assert_eq!(attempts.load(Ordering::Relaxed), 2);
            assert_eq!(cache.coverage.lock().excluded, 0);
            assert_eq!(cache.deferred.lock().len(), 1);
            assert_eq!(captures[0].admission(), ArchiveAdmission::Pending);
        });
    }

    /// A process serializes its archive more than once: a session after each render that
    /// compiled something, a 3D shot after preparation and again at its end. Pipelines added
    /// after one serialization must be in the next, and one that met a serialization in
    /// progress (deferred) must be in the one after it.
    #[test]
    fn additions_after_a_serialization_are_in_the_next_serialization() {
        autoreleasepool(|_| {
            let raw = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal GPU required");
            let device = unsafe { super::super::Device::device_from_raw(raw.clone(), wgt::Features::PIPELINE_CACHE) };
            let source = alloc::format!(
                "#include <metal_stdlib>\nkernel void first(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ out[i] = i * {0}u + 11u; }}\nkernel void second(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ out[i] = i * {0}u + 13u; }}\nkernel void third(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ out[i] = i * {0}u + 17u; }}\n",
                std::process::id()
            );
            let library = raw.newLibraryWithSource_options_error(&NSString::from_str(&source), None).unwrap();
            let descriptors: Vec<_> = ["first", "second", "third"].into_iter().map(|name| {
                let descriptor = MTLComputePipelineDescriptor::new();
                descriptor.setComputeFunction(Some(&library.newFunctionWithName(&NSString::from_str(name)).unwrap()));
                descriptor
            }).collect();
            let create = |descriptor: &Retained<MTLComputePipelineDescriptor>| {
                let (raw, descriptor) = (raw.clone(), descriptor.clone());
                move |archives: Option<&NSArray<ProtocolObject<dyn MTLBinaryArchive>>>, options| {
                    descriptor.setBinaryArchives(archives);
                    raw.newComputePipelineStateWithDescriptor_options_reflection_error(&descriptor, options, None)
                }
            };
            let cache = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: None }) }.unwrap();
            through_archive(Some(&cache), compile_admission::service(), None, 0, create(&descriptors[0]), add(&descriptors[0])).unwrap();
            let one = unsafe { device.pipeline_cache_get_data(&cache) }.expect("first serialization");
            through_archive(Some(&cache), compile_admission::service(), None, 0, create(&descriptors[1]), add(&descriptors[1])).unwrap();
            // The third meets a serialization in progress: it is created at once and recorded later.
            {
                let _serializing = cache.files.lock();
                assert_eq!(cache.pending.lock().len(), 1);
                through_archive(Some(&cache), compile_admission::service(), Some("third"), 4096, create(&descriptors[2]), add(&descriptors[2])).unwrap();
                assert_eq!(cache.deferred.lock().len(), 1);
                // The deferred recording keeps what it is admitted with when it is drained.
                let deferred = cache.deferred.lock();
                assert_eq!((deferred[0].label.as_deref(), deferred[0].source_bytes), (Some("third"), 4096));
            }
            let three = unsafe { device.pipeline_cache_get_data(&cache) }.expect("second serialization");
            assert_eq!(cache.coverage.lock().archived, 3);
            assert!(cache.deferred.lock().is_empty());
            assert!(three.len() > one.len(), "the second serialization holds no more than the first: {} and {} bytes", three.len(), one.len());
            let reloaded = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: Some(&three) }) }.unwrap();
            let archives = reloaded.lookup();
            for (name, descriptor) in ["first", "second", "third"].into_iter().zip(&descriptors) {
                assert!(create(descriptor)(Some(&archives), MTLPipelineOption::FailOnBinaryArchiveMiss).is_ok(),
                    "the second serialization lost the pipeline {name}");
            }
        });
    }

    /// Cache data loaded by a later process keeps every pipeline it holds, however
    /// often that process serializes and whatever it adds. Metal cannot serialize an
    /// archive opened from a file after it gains a render pipeline sharing a stage
    /// function with a stored one, and the failure empties the archive: vork 0.6.0
    /// then published only the pipelines added after it (setup's 16 MB of engines
    /// became 0.6 MB after one std/draft MP4).
    #[test]
    fn loaded_pipelines_survive_additions_and_repeated_serializations() {
        autoreleasepool(|_| {
            let raw = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal GPU required");
            let device = unsafe { super::super::Device::device_from_raw(raw.clone(), wgt::Features::PIPELINE_CACHE) };
            let id = std::process::id();
            let source = alloc::format!(
                "#include <metal_stdlib>\nstruct Out {{ float4 position [[position]]; }};\nvertex Out shared_vertex(uint v [[vertex_id]]) {{ Out o; o.position = float4(float(v) * {id}.0, 0.5, 0.5, 1.0); return o; }}\nfragment float4 stored(Out i [[stage_in]]) {{ return float4(i.position.x * {id}.0, 0, 0, 1); }}\nfragment float4 added(Out i [[stage_in]]) {{ return float4(0, i.position.y * {id}.0, 0, 1); }}\nkernel void first(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ out[i] = i * {id}u + 23u; }}\nkernel void second(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ out[i] = i * {id}u + 29u; }}\nkernel void third(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ out[i] = i * {id}u + 31u; }}\n"
            );
            let library = raw.newLibraryWithSource_options_error(&NSString::from_str(&source), None).unwrap();
            let function = |name: &str| library.newFunctionWithName(&NSString::from_str(name)).unwrap();
            // One pipeline: the lookup that needs an archive entry, and the recording in an archive.
            type Lookup = alloc::boxed::Box<dyn Fn(Option<&NSArray<ProtocolObject<dyn MTLBinaryArchive>>>, MTLPipelineOption) -> Result<(), Retained<NSError>>>;
            type Record = alloc::rc::Rc<dyn Fn(&ProtocolObject<dyn MTLBinaryArchive>) -> Result<(), Retained<NSError>>>;
            let render = |fragment: Option<&str>| -> (Lookup, Record) {
                let descriptor = MTLRenderPipelineDescriptor::new();
                descriptor.setVertexFunction(Some(&function("shared_vertex")));
                descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
                if let Some(fragment) = fragment {
                    descriptor.setFragmentFunction(Some(&function(fragment)));
                    unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
                }
                let (raw, looked, recorded) = (raw.clone(), descriptor.clone(), descriptor);
                (alloc::boxed::Box::new(move |archives, options| {
                    looked.setBinaryArchives(archives);
                    raw.newRenderPipelineStateWithDescriptor_options_reflection_error(&looked, options, None).map(drop)
                }), alloc::rc::Rc::new(move |archive| archive.addRenderPipelineFunctionsWithDescriptor_error(&recorded)))
            };
            let compute = |name: &str| -> (Lookup, Record) {
                let descriptor = MTLComputePipelineDescriptor::new();
                descriptor.setComputeFunction(Some(&function(name)));
                let (raw, looked, recorded) = (raw.clone(), descriptor.clone(), descriptor);
                (alloc::boxed::Box::new(move |archives, options| {
                    looked.setBinaryArchives(archives);
                    raw.newComputePipelineStateWithDescriptor_options_reflection_error(&looked, options, None).map(drop)
                }), alloc::rc::Rc::new(move |archive| archive.addComputePipelineFunctionsWithDescriptor_error(&recorded)))
            };
            let pipelines = [
                ("vertex only", render(None)), ("stored fragment", render(Some("stored"))), ("first", compute("first")),
                ("added fragment", render(Some("added"))), ("second", compute("second")), ("third", compute("third")),
            ];
            let create = |cache: &super::super::PipelineCache, index: usize| {
                let (lookup, record) = &pipelines[index].1;
                let record = record.clone();
                through_archive(Some(cache), compile_admission::service(), None, 0, lookup, move |archive| record(archive)).unwrap();
            };
            let open = |data: &[u8]| unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: Some(data) }) }.unwrap();
            let held = |data: &[u8], count: usize, when: &str| {
                let cache = open(data);
                for (name, (lookup, _)) in &pipelines[..count] {
                    assert!(lookup(Some(&cache.lookup()), MTLPipelineOption::FailOnBinaryArchiveMiss).is_ok(), "{when}: the cache data lost the pipeline {name}");
                }
            };
            let data = |cache: &super::super::PipelineCache, when: &str| unsafe { device.pipeline_cache_get_data(cache) }.unwrap_or_else(|| panic!("{when}: no cache data"));

            // The first process (setup): a depth-only pipeline and one with a fragment stage on the same vertex function.
            let setup = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: None }) }.unwrap();
            for index in 0..3 { create(&setup, index); }
            let stored = data(&setup, "setup");
            held(&stored, 3, "setup");
            drop(setup);

            // The second process adds the same vertex function with another fragment stage, and
            // serializes after its preparation, again after a later pipeline, and at its end.
            let render = open(&stored);
            for index in 0..3 { create(&render, index); }
            assert!(render.pending.lock().is_empty(), "stored pipelines must hit");
            assert!(data(&render, "before additions") == stored);
            create(&render, 3);
            create(&render, 4);
            let prepared = data(&render, "after preparation");
            let previous = render.files.lock().last().unwrap().clone();
            assert!(previous.exists());
            held(&prepared, 5, "after preparation");
            create(&render, 5);
            let finished = data(&render, "after a later pipeline");
            let current = render.files.lock().last().unwrap().clone();
            assert_ne!(previous, current);
            assert!(previous.exists(), "the sealed segment was removed");
            assert!(current.exists());
            assert_eq!(render.files.lock().len(), 3);
            assert!(render.files.lock().iter().all(|path| path.exists()));
            for (name, (lookup, _)) in &pipelines {
                assert!(lookup(Some(&render.lookup()), MTLPipelineOption::FailOnBinaryArchiveMiss).is_ok(),
                    "the live cache lost the pipeline {name} after the next segment was sealed");
            }
            held(&finished, 6, "after a later pipeline");
            for _ in 0..3 {
                assert!(data(&render, "at the end") == finished, "an unchanged cache serialized differently");
            }
            drop(render);

            // A third process finds everything and writes the same data back.
            let warm = open(&finished);
            for index in 0..6 { create(&warm, index); }
            assert!(warm.pending.lock().is_empty());
            assert!(data(&warm, "warm") == finished);
        });
    }

    /// Cache data is a list of archives; anything else is refused before Metal sees it.
    #[test]
    fn archive_segments_round_trip_and_refuse_malformed_data() {
        let segments = [b"one".to_vec(), Vec::new(), b"three".to_vec()];
        let data = super::super::join_archive_segments(&segments);
        assert_eq!(super::super::archive_segments(&data).unwrap(), segments.iter().map(Vec::as_slice).collect::<Vec<_>>());
        assert_eq!(super::super::archive_segments(&super::super::join_archive_segments(&[])).unwrap().len(), 0);
        for malformed in [&data[..data.len() - 1], &[data.as_slice(), b"x"].concat(), &data[..3], &[0xff; 12]] {
            assert!(super::super::archive_segments(malformed).is_none());
        }
    }

    /// A pipeline compiled through an empty archive is stored; the serialized
    /// archive, reloaded as a new cache, serves it without compiling, and data
    /// Metal cannot open is a named rejection rather than device loss.
    #[test]
    fn binary_archive_round_trip_serves_pipelines_without_compiling() {
        autoreleasepool(|_| {
            let raw = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal GPU required");
            let device = unsafe { super::super::Device::device_from_raw(raw.clone(), wgt::Features::PIPELINE_CACHE) };
            let source = alloc::format!(
                "#include <metal_stdlib>\nkernel void archived(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ out[i] = i * {}u + 7u; }}\n",
                std::process::id()
            );
            let library = raw.newLibraryWithSource_options_error(&NSString::from_str(&source), None).unwrap();
            let function = library.newFunctionWithName(&NSString::from_str("archived")).unwrap();
            let descriptor = MTLComputePipelineDescriptor::new();
            descriptor.setComputeFunction(Some(&function));
            let create = |archives: Option<&NSArray<ProtocolObject<dyn MTLBinaryArchive>>>, options| {
                descriptor.setBinaryArchives(archives);
                raw.newComputePipelineStateWithDescriptor_options_reflection_error(&descriptor, options, None)
            };
            let empty = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: None }) }.unwrap();
            let only_empty = empty.lookup();
            // The probe really requires an archive entry, whatever Apple's shared cache holds.
            assert!(create(Some(&only_empty), MTLPipelineOption::FailOnBinaryArchiveMiss).is_err());
            assert!(empty.pending.lock().is_empty());
            through_archive(Some(&empty), compile_admission::service(), None, 0, &create, add(&descriptor)).unwrap();
            assert!(create(Some(&only_empty), MTLPipelineOption::FailOnBinaryArchiveMiss).is_ok());
            // The miss was recorded as an addition.
            assert_eq!(empty.pending.lock().len(), 1);

            let data = unsafe { device.pipeline_cache_get_data(&empty) }.expect("serialized archive");
            // Any number of times: Metal itself moves an unchanged archive's file away
            // on the second serialization and fails the third.
            for _ in 0..3 {
                assert!(unsafe { device.pipeline_cache_get_data(&empty) }.expect("an archive serializes repeatedly") == data);
            }
            assert!(!data.is_empty());
            let reloaded = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: Some(&data) }) }.unwrap();
            let staged = reloaded.files.lock()[0].clone();
            assert!(staged.exists());
            let archives = reloaded.lookup();
            assert!(create(Some(&archives), MTLPipelineOption::FailOnBinaryArchiveMiss).is_ok());
            // A hit neither compiles nor adds to the archive.
            through_archive(Some(&reloaded), compile_admission::service(), None, 0, &create, |_| panic!("an archive hit must not compile or add")).unwrap();
            assert!(reloaded.pending.lock().is_empty());
            for _ in 0..3 {
                assert!(unsafe { device.pipeline_cache_get_data(&reloaded) }.expect("a reloaded archive serializes") == data);
            }
            let files = reloaded.files.lock().clone();
            drop(reloaded);
            assert!(files.iter().all(|file| !file.exists()), "dropping the cache removes its files");

            let rejected = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: Some(b"not a metal archive") }) };
            match rejected {
                Err(crate::PipelineCacheError::Unavailable(reason)) => assert!(reason.contains("binary archive"), "{reason}"),
                other => panic!("invalid archive framing must fail before driver admission, got {other:?}"),
            }
            // The OS build and GPU name key the archive; the key is stable within a process.
            assert_eq!(device.pipeline_cache_validation_key(), device.pipeline_cache_validation_key());
        });
    }

    /// A process that ends without destructors (vork's successful one-shot
    /// `_exit`) releases live caches' backing files first; afterwards nothing new
    /// is written, while the in-memory archive still serves pipelines. Runs in a
    /// child process because the release is process-wide and final.
    #[test]
    fn exit_release_removes_backing_files_and_stops_new_ones() {
        const CHILD: &str = "WGPU_METAL_ARCHIVE_EXIT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "metal::device::binary_archive_tests::exit_release_removes_backing_files_and_stops_new_ones", "--nocapture"])
                .env(CHILD, "1").status().unwrap();
            assert!(status.success(), "archive exit child failed");
            return;
        }
        autoreleasepool(|_| {
            let raw = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal GPU required");
            let device = unsafe { super::super::Device::device_from_raw(raw.clone(), wgt::Features::PIPELINE_CACHE) };
            let source = alloc::format!(
                "#include <metal_stdlib>\nkernel void exiting(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ out[i] = i * {}u + 3u; }}\n",
                std::process::id()
            );
            let library = raw.newLibraryWithSource_options_error(&NSString::from_str(&source), None).unwrap();
            let function = library.newFunctionWithName(&NSString::from_str("exiting")).unwrap();
            let descriptor = MTLComputePipelineDescriptor::new();
            descriptor.setComputeFunction(Some(&function));
            let create = |archives: Option<&NSArray<ProtocolObject<dyn MTLBinaryArchive>>>, options| {
                descriptor.setBinaryArchives(archives);
                raw.newComputePipelineStateWithDescriptor_options_reflection_error(&descriptor, options, None)
            };
            let empty = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: None }) }.unwrap();
            through_archive(Some(&empty), compile_admission::service(), None, 0, &create, add(&descriptor)).unwrap();
            let data = unsafe { device.pipeline_cache_get_data(&empty) }.expect("serialized archive");
            let warm = unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: Some(&data) }) }.unwrap();
            let files: Vec<_> = [empty.files.lock().clone(), warm.files.lock().clone()].concat();
            assert_eq!(files.len(), 2);
            assert!(files.iter().all(|file| file.exists()));

            assert_eq!(super::super::release_archive_files_for_exit(), 2);
            assert!(files.iter().all(|file| !file.exists()), "exit release left backing files");
            // The released archive still serves the stored pipeline without compiling.
            through_archive(Some(&warm), compile_admission::service(), None, 0, &create, |_| panic!("a released archive must still hit")).unwrap();
            // No new backing file appears after the release.
            assert!(unsafe { device.pipeline_cache_get_data(&warm) }.is_none());
            assert!(warm.files.lock().is_empty());
            assert!(matches!(
                unsafe { device.create_pipeline_cache(&crate::PipelineCacheDescriptor { label: None, data: Some(&data) }) },
                Err(crate::PipelineCacheError::Unavailable(_))
            ));
        });
    }
}
