//! Compute's immutable geometric-query provider. Logical buffer writes and AS
//! readers are admitted separately; no query can read its own changing geometry.
use crate::*;

pub(crate) struct Scene<'a> {
    pub nodes:&'a [install::EvalNode],
    pub objects:&'a [Object],
    pub materials:&'a [Material],
    pub integrator:&'a vork_scene::Integrator,
    pub words:&'a [u32],
    pub word_base:usize,
    pub identity:Option<blake3::Hash>,
}
pub(crate) struct Queries {
    pub(crate) metal: bool,
    pub identity:blake3::Hash,
    snapshot:rt::ComputeSnapshot,
    frame:wgpu::Buffer,
    global:wgpu::BindGroup,
    tables:wgpu::BindGroup,
    hits:wgpu::BindGroup,
    layouts:[wgpu::BindGroupLayout;3],
}
pub(crate) struct Diagnostics {
    pub buffer: wgpu::Buffer,
    publish:wgpu::ComputePipeline,
}
const COMPUTE_TRACE_ARGS: &[&str] = &[
    "-target", "spirv", "-O2", "-matrix-layout-row-major", "-emit-spirv-directly",
    "-fvk-use-entrypoint-name", "-DVORK_COMPUTE_TRACE_TABLES",
];
fn compute_trace_tables(metal_base: Option<usize>) -> String {
    match metal_base {
        Some(base) => format!(
            r#"
import vork_constants;
import hit_geometry;
[[vk::binding(0,2)]] public StructuredBuffer<uint> material_words : register(t{base});
[[vk::binding(1,2)]] public RWStructuredBuffer<uint> shader_errors : register(u{});
[[vk::binding(2,2)]] public RaytracingAccelerationStructure compute_scene : register(t{});
[[vk::binding(3,2)]] public StructuredBuffer<uint> compute_words : register(t{});
[[vk::binding(0,3)]] public ParameterBlock<RayHitBuffersTable> compute_hit_buffers : register(b{});
"#,
            base + 1,
            base + 2,
            base + 3,
            base + 4,
        ),
        None => r#"
import vork_constants;
[[vk::binding(0,2)]] public StructuredBuffer<uint> material_words;
[[vk::binding(1,2)]] public RWStructuredBuffer<uint> shader_errors;
[[vk::binding(2,2)]] public RaytracingAccelerationStructure compute_scene;
[[vk::binding(3,2)]] public StructuredBuffer<uint> compute_words;
[[vk::binding(0,3)]] public StructuredBuffer<uint> compute_hit_buffers[REG_RAY_HIT_BUFFERS];
"#
        .to_owned(),
    }
}

fn metal_register_prefix(decl: &str) -> char {
    let trimmed = decl.trim_start();
    if trimmed.starts_with("ConstantBuffer") {
        'b'
    } else if trimmed.starts_with("RWStructuredBuffer") {
        'u'
    } else {
        't'
    }
}

fn remap_header_for_metal(native_header: &str, dense: &std::collections::BTreeMap<u32, usize>, total: usize, max_binding: u32) -> String {
    let mut header = native_header.to_owned();
    for binding in 0..=max_binding {
        let needle = format!("[[vk::binding({binding},0)]]");
        let slot = dense.get(&binding).copied().unwrap_or(total + binding as usize);
        let replacement = format!("[[vk::binding({slot},1)]]");
        let mut cursor = 0;
        while let Some(rel) = header[cursor..].find(&needle) {
            let start = cursor + rel;
            let after_attr = start + needle.len();
            let Some(semi_rel) = header[after_attr..].find(';') else {
                header.replace_range(start..after_attr, &replacement);
                cursor = start + replacement.len();
                continue;
            };
            let semi = after_attr + semi_rel;
            let reg = if dense.contains_key(&binding) {
                let prefix = metal_register_prefix(&header[after_attr..semi]);
                format!(" : register({prefix}{})", 2 + slot)
            } else {
                String::new()
            };
            let body = header[after_attr..semi].to_owned();
            let full = format!("{replacement}{body}{reg};");
            header.replace_range(start..=semi, &full);
            cursor = start + full.len();
        }
    }
    header
}
const PROVIDER:&str=r#"
import compute_trace_tables;
import geometric_trace;
import hit_geometry;
typedef RayGeometry ComputeGeometry;
export TraceHit native_geometric_trace(float3 o,float3 d,float lo,float hi,uint mask,uint object) {
    return geometric_trace<ComputeGeometry>(ComputeGeometry(compute_words,compute_hit_buffers),compute_scene,o,d,lo,hi,mask,object);
}
"#;

fn provider_entries() -> ([wgpu::BindGroupLayoutEntry; 2], [wgpu::BindGroupLayoutEntry; 4], [wgpu::BindGroupLayoutEntry; 1]) {
    let stage = wgpu::ShaderStages::COMPUTE;
    let storage = |binding, read_only| pipelines::buffer_entry(binding, stage, wgpu::BufferBindingType::Storage { read_only });
    let global = [pipelines::buffer_entry(0, stage, wgpu::BufferBindingType::Uniform), storage(1, true)];
    let tables = [
        storage(0, true),
        storage(1, false),
        wgpu::BindGroupLayoutEntry {
            binding: 2, visibility: stage,
            ty: wgpu::BindingType::AccelerationStructure { vertex_return: false },
            count: None,
        },
        storage(3, true),
    ];
    let hits = [rt::hit_buffers_entry(0, stage)];
    (global, tables, hits)
}

pub(crate) fn scalar_storage_bindings() -> usize {
    let (global, tables, hits) = provider_entries();
    global.iter().chain(&tables).chain(&hits).filter(|entry| {
        entry.count.is_none() && matches!(entry.ty, wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { .. }, ..
        })
    }).count()
}

impl Queries {
    pub(crate) fn new(r:&Renderer,diagnostics:&wgpu::Buffer,filters:&[vork_slang::QueryFilter],source:&vork_scene::v2::Scene,scene:Scene<'_>,roots:&[install::MeshRoot],draws:&[install::Draw])->Result<Self> {
        let mut identity=blake3::Hasher::new();identity.update(scene.identity.expect("query snapshot identity").as_bytes());identity.update(bytemuck::cast_slice(scene.objects));
        let snapshot=rt::ComputeSnapshot::new(r,filters,source,scene.nodes,roots,draws,scene.objects,scene.materials,scene.integrator)?;
        identity.update(&[u8::from(snapshot.has_curves), u8::from(snapshot.has_hidden_colliders)]);

        let mut words=vec![0u32;scene.word_base];words.extend_from_slice(scene.words);if words.is_empty() {words.push(0);}
        let words=init(&r.device,"compute query identities",bytemuck::cast_slice(&words),wgpu::BufferUsages::STORAGE);
        let layout=|label,entries:&[_]|r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some(label),entries});
        let (global_entries, table_entries, hit_entries) = provider_entries();
        let global_layout=layout("compute query objects",&global_entries);
        let table_layout=layout("compute query snapshot",&table_entries);
        let hit_layout=layout("compute query geometry",&hit_entries);
        let bind=|label,layout,entries:&[_]|r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:Some(label),layout,entries});
        let mut frame = Uniform::zeroed();
        #[cfg(test)]
        let (initial, ceiling) = (r.test_initial_candidate_allowance, r.test_candidate_allowance);
        #[cfg(not(test))]
        let (initial, ceiling) = (None, None);
        frame.integrator[1] = crate::rt::candidate_allowance(0, initial, ceiling);
        let frame = init(&r.device, "compute query frame", bytemuck::bytes_of(&frame), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let global=bind("compute query objects",&global_layout,&[entry(0,frame.as_entire_binding()),entry(1,snapshot.objects.as_entire_binding())]);
        let tables=bind("compute query snapshot",&table_layout,&[entry(0,words.as_entire_binding()),entry(1,diagnostics.as_entire_binding()),entry(2,wgpu::BindingResource::AccelerationStructure(&snapshot.tlas)),entry(3,snapshot.rays.alpha.as_entire_binding())]);
        let buffers:Vec<_>=snapshot.rays.hit_buffers.iter().map(|b|match b {rt::HitBuffer::Static(b)=>b.as_entire_buffer_binding(),_=>unreachable!("static query snapshot")}).collect();
        let hits=bind("compute query geometry",&hit_layout,&[entry(0,wgpu::BindingResource::BufferArray(&buffers))]);
        Ok(Self {metal: r.adapter_info.backend == wgpu::Backend::Metal,identity:identity.finalize(),snapshot,frame,global,tables,hits,layouts:[global_layout,table_layout,hit_layout]})
    }
    pub(crate) fn set_candidate_allowance(&self, r: &Renderer, allowance: u32) {
        r.queue.write_buffer(&self.frame, (std::mem::offset_of!(Uniform, integrator) + 4) as u64, bytemuck::bytes_of(&allowance));
    }
    pub(crate) fn bind<'a>(&'a self,pass:&mut wgpu::ComputePass<'a>) {
        pass.set_bind_group(0,&self.global,&[]);pass.set_bind_group(2,&self.tables,&[]);pass.set_bind_group(3,&self.hits,&[]);
    }
    pub(crate) fn pipeline(&self, device:&wgpu::Device, compiler_cache:&pipelines::Compiler,
        store:&disk_cache::Store, prepared:&compute::PreparedProgram, native_header:&str,
        types:&[(u32,Option<bool>)], simulation_identity:Option<&mut blake3::Hasher>)->Result<wgpu::ComputePipeline> {
        let dense:std::collections::BTreeMap<_,_>=types.iter().map(|(binding,_)|*binding).collect::<std::collections::BTreeSet<_>>().into_iter().enumerate().map(|(slot,binding)|(binding,slot)).collect();
        let binding=dense.get(&prepared.input_binding).copied().unwrap_or(0);
        let max_binding = dense.keys().copied().max().unwrap_or(0).max(prepared.input_binding + 1);
        let header = if self.metal {
            remap_header_for_metal(native_header, &dense, types.len(), max_binding)
        } else {
            let mut header = native_header.to_owned();
            for binding in 0..=max_binding {
                // Native modules bypass Naga's resource remap. Match Vulkan's dense
                // slots while leaving eliminated declarations at unused unique slots.
                let slot=dense.get(&binding).copied().unwrap_or(types.len()+binding as usize);
                header=header.replace(&format!("[[vk::binding({binding},0)]]"),&format!("[[vk::binding({slot},1)]]"));
            }
            header
        };
        let inputs = if prepared.artifact.inputs.fields.is_empty() {
            "public uint compute_input(uint i){return 0u;}".to_owned()
        } else if self.metal {
            format!(
                "[[vk::binding({binding},1)]] StructuredBuffer<uint> compute_inputs : register(t{});public uint compute_input(uint i){{return compute_inputs[i];}}",
                2 + binding
            )
        } else {
            format!("[[vk::binding({binding},1)]] StructuredBuffer<uint> compute_inputs;public uint compute_input(uint i){{return compute_inputs[i];}}")
        };
        let tables = compute_trace_tables(self.metal.then_some(2 + dense.len()));
        let mut modules:Vec<(String,String)>=native::SOURCES.iter().map(|(n,s)|((*n).into(),(*s).into())).collect();
        for (name,mut text) in programs::abi().native_modules() {
            if name=="vork" {text=format!("import compute_inputs;\n{}",text.replace("return material_words[index];","return compute_input(index);"));}
            if let Some(module)=modules.iter_mut().find(|m|m.0==name) {*module=(name,text);} else {modules.push((name,text));}
        }
        modules.push(("compute_trace_tables".into(),tables));modules.push(("compute_inputs".into(),inputs));
        modules.push(("compute_query_provider".into(),PROVIDER.into()));
        modules.push(("compute_query_main".into(),format!("import compute_query_provider;\n{}",prepared.artifact.slang.replacen(&prepared.native_header,&header,1))));
        let modules:Vec<_>=modules.iter().map(|(n,s)|(n.as_str(),s.as_str())).collect();
        let mut args: Vec<&str> = if self.metal {
            let (_, target, flags) = forward_variant::METAL_TARGET;
            ["-target", target, "-O2", "-matrix-layout-row-major", "-DVORK_COMPUTE_TRACE_TABLES"]
                .into_iter()
                .chain(flags.iter().copied())
                .collect()
        } else {
            COMPUTE_TRACE_ARGS.to_vec()
        };
        if self.snapshot.has_curves { args.push("-DVORK_NATIVE_CURVES"); }
        if self.snapshot.has_hidden_colliders { args.push("-DVORK_COMPUTE_HIDDEN_COLLIDERS"); }
        let include=prepared.origin.parent().unwrap_or(std::path::Path::new("."));let include=include.to_string_lossy();args.extend(["-I",include.as_ref()]);
        let compiler=vork_slang::Compiler::discover();
        let cache=|hash|store.path("slang-variant",1,hash);
        let identities=std::collections::BTreeMap::new();
        let inputs=std::slice::from_ref(&prepared.identity);
        let (identity,prepared_native)=programs::native_input_identity(&cache,&compiler,&modules,"compute_query_main",&[("vork_entry","compute")],&args,&identities,inputs)?;
        let receipt_path=programs::native_input_receipt_path(&cache,&compiler,&modules,"compute_query_main",&[("vork_entry","compute")],&args,&identities,inputs)?;
        let (code, identity)=programs::native_code(identity,prepared_native,inputs,&receipt_path,
            |identity|cache(blake3::hash(identity)),
            ||compiler.prepare_identified_modules(&modules,"compute_query_main",&[("vork_entry","compute")],&args,&identities),
            |prepared|prepared.compile())?;
        if let Some(hash) = simulation_identity { hash.update(blake3::hash(&code).as_bytes()); }
        crate::programs::session_inputs::record(&identity)?;
        let math_mode = wgpu::ShaderMathMode::from_safe(vork_slang::metal_source::requests_safe_math(&args));
        let module = if self.metal {
            let msl = std::str::from_utf8(&code).context("compute geometric query MSL must be UTF-8")?;
            native::module(device, "compute geometric query", None, Some(msl), (constants::PROGRAM_WORKGROUP, 1, 1), math_mode)
        } else {
            native::module(device, "compute geometric query", Some(&code), None, (0, 0, 0), wgpu::ShaderMathMode::Fast)
        };
        crate::setup_audit::scene_dependent(device, &module);
        let mut entries:Vec<_>=types.iter().map(|(binding,ty)|pipelines::buffer_entry(*binding,wgpu::ShaderStages::COMPUTE,ty.map_or(wgpu::BufferBindingType::Uniform,|read_only|wgpu::BufferBindingType::Storage {read_only}))).collect();
        entries.sort_by_key(|entry| entry.binding);
        let compute_layout=device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some("compute query buffers"),entries:&entries});
        let layout=device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {label:Some("compute query layout"),bind_group_layouts:&[Some(&self.layouts[0]),Some(&compute_layout),Some(&self.layouts[1]),Some(&self.layouts[2])],immediate_size:0});
        Ok(compiler_cache.compute(&wgpu::ComputePipelineDescriptor {label:Some("compute geometric query"),layout:Some(&layout),module:&module,entry_point:Some("vork_entry"),compilation_options:Default::default(),cache:compiler_cache.cache()}))
    }
}

impl Diagnostics {
    pub fn new(r:&Renderer)->Self {
        let diagnostics=init(&r.device,"compute query diagnostics",bytemuck::cast_slice(&materials::SHADER_DIAGNOSTICS_INIT),wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_DST);
        let low=vork_slang::registry::TRACE_RAYS_WORD;
        let high=low+1;
        let loop_site=vork_slang::registry::LOOP_SITE_WORD;
        let budget_site=vork_slang::registry::RAY_QUERY_BUDGET_SITE_WORD;
        let low_diversity_site=vork_slang::registry::RAY_QUERY_LOW_DIVERSITY_SITE_WORD;
        let census = if vork_slang::registry::LOOP_CENSUS_ENABLED != 0 {
            format!("for(var i={}u;i<{}u;i++) {{atomicMax(&destination[i],atomicExchange(&source[i],0u));}}",
                vork_slang::registry::LOOP_CENSUS_BASE, vork_slang::registry::SHADER_DIAGNOSTICS_WORDS)
        } else { String::new() };
        let source=format!(r#"
            @group(0) @binding(0) var<storage,read_write> source:array<atomic<u32>>;
            @group(0) @binding(1) var<storage,read_write> destination:array<atomic<u32>>;
            @compute @workgroup_size(1) fn main() {{
                atomicMax(&destination[0],atomicExchange(&source[0],0u));
                atomicMax(&destination[{loop_site}],atomicExchange(&source[{loop_site}],0u));
                atomicMax(&destination[{budget_site}],atomicExchange(&source[{budget_site}],0u));
                atomicMax(&destination[{low_diversity_site}],atomicExchange(&source[{low_diversity_site}],0u));
                atomicMin(&destination[1],atomicExchange(&source[1],0xffffffffu));
                {census}
                let lo=atomicExchange(&source[{low}],0u);
                let hi=atomicExchange(&source[{high}],0u);
                let previous=atomicAdd(&destination[{low}],lo);
                atomicAdd(&destination[{high}],hi+u32(previous>0xffffffffu-lo));
            }}"#);
        let publish=compute::pipeline_layout(r,&source,"compute query diagnostics",&[Some(false),Some(false)],"main");
        Self {buffer:diagnostics,publish}
    }
    pub(crate) fn publish(&self,r:&Renderer,encoder:&mut wgpu::CommandEncoder,destination:&wgpu::Buffer) {
        let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("compute query diagnostics"),layout:&self.publish.get_bind_group_layout(0),entries:&[entry(0,self.buffer.as_entire_binding()),entry(1,destination.as_entire_binding())]});
        let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&self.publish);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(1,1,1);
    }
}

#[cfg(test)]
include!("../compute_trace_unit_tests.rs");
