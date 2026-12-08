//! Installed Slang dispatches over retained named-buffer pages. Queue submission
//! and the simulation cursor share one lock, so frame slots cannot race state.
#[path = "compute_tick_order.rs"]
mod tick_order;
#[path = "compute_snapshot.rs"]
mod snapshot;
use crate::buffers::{AttributeBinding, ProgramBuffers};
use crate::*;
use ::vork_scene::v2::{self, ComputeSchedule};
use vork_slang::{ComputeAccess, ComputeBinding};
use std::{collections::{BTreeMap, BTreeSet}, fmt::Write as _, sync::{Arc, Mutex}};

#[path = "compute_sim_status.rs"]
mod sim_status;
pub(crate) use sim_status::rigid_failure_reason;

pub(crate) type InputSampler<'a> = dyn FnMut(&mut wgpu::CommandEncoder, ComputeSchedule, &vork_time::Request) -> Result<()> + 'a;

pub(crate) const CONTEXT_BINDINGS: &str = "struct VorkTick { uint frame; float time; float dt; uint reserved; };\n[[vk::binding(0,0)]] ConstantBuffer<VorkTick> vork_tick;\nstruct VorkOffset { uint4 value; };\n[[vk::binding(1,0)]] ConstantBuffer<VorkOffset> vork_offset;\n";

// Integer exponent checks remain valid under native fast-math compilation.
pub(crate) const FINITE_WGSL: &str = r#"
fn finite_f32(v:f32)->bool {return (bitcast<u32>(v) & 0x7f800000u)!=0x7f800000u;}
fn finite3(v:vec3<f32>)->bool {return all((bitcast<vec3<u32>>(v) & vec3<u32>(0x7f800000u))!=vec3<u32>(0x7f800000u));}
fn finite4(v:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
"#;

pub(crate) struct PreparedProgram {
    pub artifact:vork_slang::ComputeProgram,
    active_bindings: std::sync::OnceLock<BTreeSet<u32>>,
    wgsl_body_len: usize,
    native_template: String,
    #[cfg(test)]
    pub header:String,
    #[cfg(test)]
    native_pages:String,
    pub native_header:String,
    pub origin:std::path::PathBuf,
    pub identity:vork_slang::InputIdentity,
    pub input_binding:u32,
    #[cfg(test)]
    key: blake3::Hash,
    lineage:blake3::Hash,
    used:BTreeSet<u32>,
    writable_pages:BTreeSet<u32>,
    layout:Vec<[u32;4]>,
    binding_records: usize,
    uniform_layout: bool,
    contiguous: bool,
    implicit:Vec<GeometryInputBinding>,
    stop_buffer: Option<String>,
    transaction_writes: Option<BTreeSet<String>>,
}
impl PreparedProgram {
    fn storage_writes(&self, scene: &v2::Scene, material: &v2::Material) -> Vec<String> {
        if let Some(writes) = &self.transaction_writes {
            return writes.iter().cloned().collect();
        }
        material.buffer_inputs()
            .map(|(_, name)| name)
            .filter(|name| scene.compute_binding_writable(&material.program, name))
            .cloned()
            .collect()
    }

    fn add_input_binding(&self, shader: &mut String) -> Result<()> {
        if !self.artifact.inputs.fields.is_empty() {
            let binding = self.input_binding;
            writeln!(shader, "@group(0) @binding({binding}) var<storage,read> vork_compute_inputs:array<u32>; fn vork_material_word(i:u32)->u32{{return vork_compute_inputs[i];}}")?;
        }
        Ok(())
    }

    fn active_bindings(&self, shader: &str) -> Result<&BTreeSet<u32>> {
        if let Some(active) = self.active_bindings.get() {
            return Ok(active);
        }
        let active = used_compute_bindings(shader)?;
        Ok(self.active_bindings.get_or_init(|| active))
    }

    fn dispatch_shader(&self) -> Result<(String, Vec<(u32, Option<bool>)>, BTreeSet<u32>)> {
        let mut shader = self.artifact.wgsl.clone();
        let mut types = vec![(0, None), (1, None), (2, (!self.uniform_layout).then_some(true))];
        types.extend(self.used.iter().enumerate().map(|(index, page)|
            (index as u32 + 4, Some(!self.writable_pages.contains(page)))));
        if !self.artifact.inputs.fields.is_empty() {
            types.push((self.input_binding, Some(true)));
            self.add_input_binding(&mut shader)?;
        }
        let active = self.active_bindings(&shader)?;
        if active.contains(&(self.input_binding + 1)) {
            types.push((self.input_binding + 1, Some(false)));
        }
        types.extend(self.implicit.iter().filter(|input| active.contains(&input.binding))
            .map(|input| (input.binding, Some(true))));
        Ok((shader, types, active.clone()))
    }
}
pub(crate) type Prepared=std::collections::BTreeMap<(String,Option<String>),std::sync::Arc<PreparedProgram>>;
/// Use the same shader and explicit binding layout that installation gives the driver.
pub(crate) fn warm_rigid_pipelines(r: &Renderer, prepared: &Prepared) -> Result<()> {
    let jobs: Vec<_> = prepared.iter().collect();
    programs::parallel_map(&jobs, |&((name, _), unit)| {
        let (shader, types, _) = unit.dispatch_shader()?;
        pipeline_layout_explicit(r, &shader, name, &types, "vork_entry");
        Ok(())
    })?;
    Ok(())
}

/// Reflection needs logical records before install. The provisional host layout
/// is already a witness if every dispatch fits its stage budget.
pub(crate) fn admit_seed<T>(
    r: &Renderer, scene: &v2::Scene, base: &std::path::Path, seed: &mut crate::buffers::SeedBuffers,
    sources: &[Option<&v2::Node>], packed: &BTreeSet<String>,
    reserve: impl Fn(&crate::buffers::SeedBuffers) -> Result<T>,
) -> Result<(Prepared,T)> {
    use crate::buffers_storage_planner::{self as planner, Column, Pass};
    let compile = |attrs: &ProgramBuffers| prepare_with_packed(r, scene, base, Some(attrs), sources, packed);
    let prepared = compile(&seed.declarations)?;
    // Count the first undo generation alongside seed/initial/previous pages.
    // Use the same reflected stores as the transaction manifest; columns with
    // no tick stores (such as a fixed tile directory) need no undo space.
    if let Some(sim) = &scene.simulation
        && scene.geometry.values().any(|g| g.tile_grid.is_some()) {
        let mut writes = BTreeSet::new();
        for ((name, _), pass) in &prepared {
            let material = &scene.materials[name];
            if !sim.steps.contains(&material.program) { continue; }
            writes.extend(pass.storage_writes(scene, material).into_iter()
                .filter(|name| scene.is_simulation_state(name) && !scene.take_destinations().contains(name)));
        }
        let undo = writes.iter().try_fold(0u64, |bytes, name| {
            let binding = &seed.declarations.bindings[name];
            bytes.checked_add(u64::from(binding.count) * u64::from(binding.width) * 4)
        }).context("simulation seed undo size overflow")?;
        let bytes = seed.storage_bytes()?.checked_mul(3)
            .and_then(|bytes| bytes.checked_add(undo)).context("simulation seed phase size overflow")?;
        admit_simulation_memory(&r.device, bytes, "smoke seed grid", "install and replay first tick")?;
    }
    let Some(sim) = scene.simulation.as_ref().filter(|s| s.repeats.iter().any(|r| r.grow.is_some())) else {
        return Ok((prepared, reserve(seed)?));
    };
    let cheap_fit = prepared.values().all(|shader| {
        let upper = shader.used.len() + shader.implicit.len() + query_storage_bindings(shader)
            + usize::from(!shader.uniform_layout) + usize::from(!shader.artifact.inputs.fields.is_empty()) + 1;
        upper <= storage_budget(r, shader.uniform_layout) as usize
    });
    if cheap_fit {
        match reserve(seed) {
            Ok(handles) => return Ok((prepared, handles)),
            Err(error) if contacts::AllocationRefused::verdict(&error, &r.device).is_none() => return Err(error),
            Err(_) => {}
        }
    }
    let separates_state = scene.frame_reads_simulation();
    let mut names = Vec::new();
    let mut by_name = BTreeMap::new();
    let mut columns = Vec::new();
    let mut classes = BTreeMap::new();
    for (arena, grow) in sim.repeats.iter().filter_map(|repeat| repeat.grow.as_ref()).enumerate() {
        for name in &grow.buffers {
            let binding = &seed.declarations.bindings[name];
            let key = (arena, separates_state && scene.is_simulation_state(name),
                r.device.features().contains(wgpu::Features::SHADER_FLOAT32_ATOMIC) && scene.buffers[name].element_type == v2::BufferType::F32);
            let next = classes.len();
            let class = *classes.entry(key).or_insert(next);
            by_name.insert(name.as_str(), columns.len());
            names.push(name.as_str());
            columns.push(Column { class, size: u64::from(binding.count) * u64::from(binding.width),
                alignment: 1, current: Vec::new(), previous: Vec::new() });
        }
    }
    let mut passes = Vec::new();
    let mut pass_names = Vec::new();
    let mut fits = true;
    for ((name, scope), shader) in &prepared {
        if scope.is_some() { continue; }
        let (_, types, active) = shader.dispatch_shader()?;
        let slots = storage_budget(r, shader.uniform_layout) as usize;
        let fixed = types.iter().filter(|(_, kind)| kind.is_some()).count() - shader.used.len()
            + query_storage_bindings(shader) - shader.implicit.iter().filter(|input|
                active.contains(&input.binding) && matches!(input.input, GeometryInput::Previous(_))).count();
        let mut current = BTreeSet::new();
        let mut previous = BTreeSet::new();
        let mut fixed_current = BTreeSet::new();
        let mut fixed_previous = BTreeSet::new();
        for (i, (_, name)) in scene.materials[name].buffer_inputs().enumerate() {
            let history = shader.artifact.previous_columns.contains(&(i as u32));
            if let Some(&index) = by_name.get(name.as_str()) {
                columns[index].current.push(passes.len());
                if history { columns[index].previous.push(passes.len()); }
            }
            for span in &seed.declarations.bindings[name].spans {
                current.insert(span.page);
                if history { previous.insert(span.page); }
                if !by_name.contains_key(name.as_str()) {
                    fixed_current.insert(span.page);
                    if history { fixed_previous.insert(span.page); }
                }
            }
        }
        fits &= fixed + current.len() + previous.len() <= slots;
        passes.push(Pass { fixed: fixed + fixed_current.len() + fixed_previous.len(), slots });
        pass_names.push(name);
    }
    if fits && !cheap_fit {
        match reserve(seed) {
            Ok(handles) => return Ok((prepared, handles)),
            Err(error) if contacts::AllocationRefused::verdict(&error, &r.device).is_none() => return Err(error),
            Err(_) => {}
        }
    }
    let device = r.device.limits();
    let limit = (device.max_storage_buffer_binding_size.min(device.max_buffer_size) / 4).min(u32::MAX.into());
    let (_, admitted) = planner::place_with_reservation(&columns, &passes, limit, planner::MAX_STORAGE_PLAN_BACKTRACK_ATTEMPTS, |witness| {
        let candidate = (|| {
            seed.repack(&names, witness)?;
            let programs = compile(&seed.declarations)?;
            Ok((programs, reserve(seed)?))
        })();
        if let Err(error) = &candidate && let Some(verdict) = contacts::AllocationRefused::verdict(error, &r.device) {
            return Err(verdict);
        }
        Ok(candidate)
    })
        .map_err(|error| match error {
            planner::Failure::Slots { pass, requested, limit: slots } =>
                grow_stage_error(pass_names[pass], requested, slots,
                    columns.iter().filter(|c| c.current.contains(&pass)).map(|c| c.size * 4).sum(),
                    limit * 4, classes.len()),
            planner::Failure::PlanningBudget => contacts::PlanningExhausted { columns: columns.len() }.into(),
            other => anyhow::anyhow!("simulation seed placement: {other:?}"),
        })?;
    admitted
}

/// Count the seed columns before the decoder materializes zero-filled grids.
pub(crate) fn admit_tiled_volume_seeds(r: &Renderer, scene: &v2::Scene) -> Result<()> {
    let Some(sim) = &scene.simulation else { return Ok(()); };
    let mut columns = BTreeSet::new();
    let mut domains = Vec::new();
    for (name, geometry) in &scene.geometry {
        let Some(grid) = &geometry.tile_grid else { continue; };
        let Some(grow) = sim.repeats.iter().filter_map(|repeat| repeat.grow.as_ref())
            .find(|grow| grow.count == grid.count) else { continue; };
        domains.push(format!("{name} {:?}", grid.dimensions));
        columns.extend(&grow.buffers);
    }
    if columns.is_empty() { return Ok(()); }
    let owner = format!("smoke domain {}", domains.join(", "));
    let mut bytes = 0u64;
    for name in columns {
        let buffer = scene.buffers.get(name).with_context(|| format!("{owner}: missing seed column {name}"))?;
        let elements = buffer.len().with_context(|| format!("{owner}: missing element count for {name}"))? as u64;
        let size = elements.checked_mul(buffer.element_type.width() as u64 * 4)
            .context("smoke seed column size overflow")?;
        crate::gpu_memory::storage_binding(&r.device.limits(), name, size, "reduce smoke domain resolution")?;
        bytes = bytes.checked_add(size).context("smoke seed size overflow")?;
    }
    // Seed packing overlaps decoded words. Compute installation retains the
    // live seed, replay initial state and previous placement pose concurrently.
    let host = bytes.checked_mul(2).context("smoke host seed size overflow")?;
    let device = bytes.checked_mul(3).context("smoke device seed size overflow")?;
    let host_budget = crate::subdivision::host_budget();
    ensure!(host <= host_budget,
        "{owner} needs at least {host} host bytes to decode and pack seed columns, with {host_budget} available; reduce domain resolution");
    admit_simulation_memory(&r.device, device, &owner, "install seed columns")
}

fn admit_simulation_memory(device: &wgpu::Device, bytes: u64, owner: &str, phase: &str) -> Result<()> {
    if bytes == 0 { return Ok(()); }
    let available = || crate::residency::gpu_headroom(device).or_else(|| crate::residency::available(device));
    if let Some(free) = available().filter(|free| *free < bytes) {
        crate::gpu_memory::ledger(device).evict(bytes - free);
        let free = available().unwrap_or(free);
        ensure!(bytes <= free, crate::gpu_memory::device_limit(
            format_args!("{owner} {phase}"), format_args!("{bytes} new buffer bytes"),
            format_args!("{free} available bytes"), "reduce simulation resolution"));
    }
    Ok(())
}

pub(crate) fn prepare_with_packed(r:&Renderer,source:&v2::Scene,base:&std::path::Path,attributes:Option<&ProgramBuffers>,sources:&[Option<&v2::Node>],packed:&BTreeSet<String>)->Result<Prepared> {
    if !source.programs.values().any(|program|program.is_compute()) {return Ok(Default::default());}
    let named=attributes.context("compute requires named buffers")?;
    let recorded = source.take_destinations();
    let mut geometry=std::collections::BTreeMap::new();
    for node in sources.iter().flatten() {
        if let v2::NodeKind::Mesh {geometry:name,..}=&node.kind {
            let Some(shape)=source.geometry.get(name).filter(|shape|crate::computed_geometry::dynamic(source,shape)) else {continue;};
            if geometry.contains_key(name) {continue;}
            let names:BTreeSet<String>=shape.buffer_dependencies().cloned().collect();
            let (programs,state)=geometry_solver_dependencies(source,names.clone());
            let plan=private_geometry_plan(named,&state,&names,recorded)?;
            geometry.insert(name.clone(),(programs,plan.buffers));
        }
    }
    let global=global_solver_consumers(source,sources);
    // A unique non-instanced mesh can supply evaluated predecessor geometry
    // while its growable solver uses the global transaction's named columns.
    let grown: BTreeSet<_> = source.simulation.iter().flat_map(|s| &s.repeats)
        .filter_map(|r| r.grow.as_ref()).flat_map(|g| &g.buffers).collect();
    let mut global_shapes = BTreeMap::new();
    for (shape_name, (programs, _)) in &geometry {
        if !programs.is_subset(&global) || !programs.iter().any(|name|
            source.materials[name].buffer_inputs().any(|(_, column)| grown.contains(column))) {
            continue;
        }
        for node in sources.iter().flatten() {
            let v2::NodeKind::Mesh {geometry: node_shape, instances, ..} = &node.kind else {continue};
            if node_shape != shape_name { continue; }
            for program in programs {
                global_shapes.entry(program).and_modify(|shape| *shape=None)
                    .or_insert_with(|| instances.is_none().then_some(shape_name));
            }
        }
    }
    let mut jobs = Vec::new();
    for (name,material,program) in source.compute_materials() {
        if !global.contains(name) && geometry.values().any(|(programs,_)|programs.contains(name)) {continue;}
        jobs.push((name, global_shapes.get(name).copied().flatten(), named, material, program));
    }
    for (geometry,(programs,buffers)) in &geometry {
        // Global consumers compile without a geometry header: they cannot read
        // predecessor pages or per-object constants. Share only whole closures.
        if programs.is_subset(&global) { continue; }
        for name in programs {
            let material = &source.materials[name];
            jobs.push((name, Some(geometry), buffers, material, &source.programs[&material.program]));
        }
    }
    // The input and artifact cache locks coalesce identical requests while
    // independent programs prepare on the same workers.
    let mut prepared: Prepared = programs::parallel_map(&jobs, |&(name, geometry, buffers, material, program)| {
        let shape = geometry.map(|name| &source.geometry[name]);
        let packed = geometry.is_some_and(|name| packed.contains(name));
        let compiled = prepare_program(r, source, base, named, buffers, shape, packed, material, program)?;
        Ok(((name.clone(), geometry.cloned()), compiled))
    })?.into_iter().collect();
    for (program, shape) in global_shapes {
        if let Some(shape) = shape {
            // Global keys participate in seed and growth admission. The shape
            // key identifies the same artifact to predecessor allocation.
            let unit = prepared[&(program.clone(), Some(shape.clone()))].clone();
            prepared.insert((program.clone(), None), unit);
        }
    }
    Ok(prepared)
}
struct ComputeInput<'a> {
    alias: &'a String,
    buffer: &'a String,
    dims: Option<[u32; 3]>,
    current: ComputeBinding,
    previous: Option<ComputeBinding>,
    adapter_only: bool,
}

fn compute_inputs<'a>(scene: &v2::Scene, material: &'a v2::Material) -> Vec<ComputeInput<'a>> {
    let callback = scene.programs[&material.program].sim_callback.is_some();
    material.buffer_inputs().map(|(alias, buffer)| {
        let definition = &scene.buffers[buffer];
        let internal = callback.then(|| alias.strip_prefix("__vork_sim_")).flatten();
        let access = if callback && internal.is_none() {
            ComputeAccess::CallbackInput
        } else if scene.compute_binding_writable(&material.program, buffer) {
            ComputeAccess::Writable
        } else {
            ComputeAccess::ReadOnly
        };
        ComputeInput {
            alias,
            buffer,
            dims: definition.dims,
            current: ComputeBinding { alias: internal.unwrap_or(alias).into(), kind: definition.element_type, access },
            previous: (!callback).then(|| ComputeBinding {
                alias: format!("previous_{alias}"), kind: definition.element_type, access: ComputeAccess::Previous,
            }),
            adapter_only: internal.is_some(),
        }
    }).collect()
}

/// Declarations only: stage discovery checks the whole module, while only a
/// compute installation supplies implementations and resource bindings.
pub(crate) fn stage_declarations(scene:&v2::Scene, material:&v2::Material)->Result<String> {
    fn accessor(header:&mut String,name:&str,kind:v2::BufferType)->Result<&'static str> {
        let ty=match kind {
            v2::BufferType::F32=>"float",v2::BufferType::I32=>"int",v2::BufferType::U32=>"uint",
            v2::BufferType::Vec2=>"float2",v2::BufferType::Vec3=>"float3",v2::BufferType::Vec4=>"float4",
            v2::BufferType::Ivec2=>"int2",v2::BufferType::Ivec3=>"int3",v2::BufferType::Ivec4=>"int4",v2::BufferType::Uvec2=>"uint2",v2::BufferType::Uvec3=>"uint3",v2::BufferType::Uvec4=>"uint4",v2::BufferType::Mat4=>"VorkMat4",
        };
        if ty=="VorkMat4" && !header.contains("struct VorkMat4") {header.push_str("#ifndef VorkMat4_DEFINED\n#define VorkMat4_DEFINED\nstruct VorkMat4 {float4 c0;float4 c1;float4 c2;float4 c3;};\n#endif\n");}
        writeln!(header,"#ifndef {name}_count\nextern static const uint {name}_count; {ty} {name}_load(uint i);\n#endif")?;
        Ok(ty)
    }
    let program = &scene.programs[&material.program];
    if !program.is_compute() {return Ok(Default::default());}
    let mut header=String::new();
    let inputs = compute_inputs(scene, material);
    if scene.programs.get(&material.program).and_then(|program| program.bundled_compute.as_deref()) == Some("sim/rigid_sample_collider") {
        header.push_str("Geometry collider_for_lane(Geometry first,uint lane); bool distinct_colliders();\n");
    }
    for input in inputs.iter().filter(|input| !input.adapter_only) {
        let ComputeBinding { alias, kind, access } = &input.current;
        let ty = accessor(&mut header, alias, *kind)?;
        input.current.declare_read_only_writes(&mut header)?;
        let writable = *access == ComputeAccess::Writable;
        if writable {
            if alias=="fluid_status" {header.push_str("#define VORK_FLUID_STATUS_BOUND 1\n");}
            writeln!(header,"void {alias}_store(uint i,{ty} value);")?;
            if program.stop_output.as_ref() == Some(input.alias) {
                header.push_str("void publish_stop(uint value);\n");
            }
        }
        if let Some(previous) = &input.previous {
            accessor(&mut header, &previous.alias, previous.kind)?;
            previous.declare_read_only_writes(&mut header)?;
        }
        if input.dims.is_some() {writeln!(header,"#ifndef {alias}_count\nextern static const uint3 {alias}_dims;\n#endif")?;}
        if !writable { continue; }
        if matches!(kind,v2::BufferType::F32|v2::BufferType::U32) {
            writeln!(header,"{ty} {alias}_atomic_add(uint i,{ty} value);")?;
        }
        if *kind==v2::BufferType::U32 {
            for operation in ["sub","min","max","and","or","xor","exchange"] {
                writeln!(header,"uint {alias}_atomic_{operation}(uint i,uint value);")?;
            }
            writeln!(header,"uint {alias}_atomic_compare_exchange(uint i,uint expected,uint desired);")?;
        }
    }
    // Use one of this kernel's actual geometry contexts to type-check its
    // unused body. Installation still compiles every referenced context.
    let name=scene.materials.iter().find_map(|(name,m)|std::ptr::eq(m,material).then_some(name));
    if let Some(geometry)=name.and_then(|name|scene.geometry.values().find(|geometry| {
        let names=geometry.buffer_dependencies().cloned().collect();
        geometry_solver_dependencies(scene,names).0.contains(name)
    })) {
        for (index,(semantic,buffer)) in geometry.attributes.iter().enumerate() {
            let kind=scene.buffers[buffer].element_type;
            accessor(&mut header,&format!("geometry_attribute_{index}"),kind)?;
            if matches!(semantic.as_str(),"POSITION"|"NORMAL"|"TANGENT")
                || ["TEXCOORD_","COLOR_","JOINTS_","WEIGHTS_"].iter().any(|prefix|
                    semantic.strip_prefix(*prefix).is_some_and(|index|!index.is_empty() && index.bytes().all(|c|c.is_ascii_digit()))) {
                accessor(&mut header,&format!("geometry_{semantic}"),kind)?;
            }
        }
        for (alias,buffer) in [("width",&geometry.widths),("id",&geometry.ids),("count",&geometry.count)] {
            if let Some(buffer)=buffer {accessor(&mut header,&format!("geometry_{alias}"),scene.buffers[buffer].element_type)?;}
        }
        header.push_str("extern static const uint geometry_attribute_count; extern static const uint geometry_vertex_capacity; uint geometry_vertex_count(); uint geometry_source_vertex(uint i);\n");
    }
    header.push_str("uint geometry_vertex_count(Geometry g); uint geometry_object_id(Geometry g); uint geometry_source_vertex_load(Geometry g,uint i); uint geometry_triangle_count(Geometry g); float3 geometry_POSITION_load(Geometry g,uint i); float3 geometry_NORMAL_load(Geometry g,uint i); uint3 geometry_triangle_load(Geometry g,uint i); float3 geometry_to_world(Geometry g,float3 p); float3 geometry_relative_translation(Geometry g,float3 origin,float3 residual); float3 geometry_direction_to_world(Geometry g,float3 direction); float3 geometry_rest_position(Geometry g,uint i); float3 geometry_skin_point(Geometry g,uint joint,float3 p);\n");
    header.push_str("float3 _vork_geometry_tick_end_position(Geometry g,uint i); float3 _vork_geometry_tick_end_direction(Geometry g,float3 direction);\n");
    Ok(header)
}

// Each binding has two uint4 records followed (after all binding records) by
// its span table. Page slots are dense within the resource class.
#[derive(Default)]
struct BindingTable {
    records: Vec<[u32; 4]>,
    spans: Vec<[u32; 4]>,
    geometry_slots: Vec<[u32; 4]>,
}

impl BindingTable {
    fn column_record(count: u32, dims: Option<[u32; 3]>) -> [u32; 4] {
        let [x, y, z] = dims.unwrap_or_default();
        [x, y, z, count]
    }

    fn address_record(offset: u32, slot: u32, count: u32, width: u32) -> Result<[u32;4]> {
        Ok([offset, 0, slot, count.checked_mul(width).context("compute binding exceeds u32 word addressing")?])
    }

    fn contiguous(
        span: &crate::buffers::AttributeSpan,
        width: u32,
        dims: Option<[u32; 3]>,
        slot: u32,
    ) -> Result<[[u32; 4]; 2]> {
        Ok([Self::column_record(span.count, dims), Self::address_record(span.offset, slot, span.count, width)?])
    }

    fn add(&mut self, layout: &AttributeBinding, dims: Option<[u32; 3]>, pages: &BTreeSet<u32>) -> Result<usize> {
        let record = self.records.len();
        if let [span] = layout.spans.as_slice() {
            let slot = pages.iter().position(|page| *page == span.page).context("missing compute page")?;
            self.records.extend(Self::contiguous(span, layout.width, dims, slot.try_into()?)?);
            return Ok(record);
        }
        layout.count.checked_mul(layout.width).context("compute binding exceeds u32 word addressing")?;
        self.records.push(Self::column_record(layout.count, dims));
        self.records.push([self.spans.len().try_into()?,layout.spans.len().try_into()?,0,0]);
        for span in &layout.spans {
            let slot = pages.iter().position(|page| *page == span.page).context("missing compute page")?;
            self.spans.push([span.first * layout.width, (span.first + span.count) * layout.width,
                span.offset, slot.try_into()?]);
        }
        Ok(record)
    }

    fn finish(mut self) -> Result<Vec<[u32;4]>> {
        let base: u32 = self.records.len().try_into()?;
        for record in self.records.iter_mut().skip(1).step_by(2) {
            if record[1] != 0 {
                record[0] = record[0].checked_add(base).context("compute span table too large")?;
            }
        }
        self.records.append(&mut self.spans);
        self.records.append(&mut self.geometry_slots);
        if self.records.is_empty() {self.records.push([0;4]);}
        Ok(self.records)
    }
}

fn address_header(header: &mut String, name: &str, record: usize) -> Result<()> {
    writeln!(header,"property uint {name}_count {{get {{return vork_binding_record({record}u).w;}}}}")?;
    writeln!(header,"uint2 _vork_{name}_address(uint word) {{return vork_binding_address({}u,word);}}",record+1)?;
    Ok(())
}

fn load_header(header:&mut String, name:&str, address:&str, reader:&str) -> Result<()> {
    writeln!(header,"uint _vork_{name}_load(uint word) {{return {reader}(_vork_{address}_address(word));}}")?;
    Ok(())
}

fn atomic_accessors(header:&mut String, name:&str, ty:v2::BufferType, write_record: Option<usize>, bound: &str) -> Result<()> {
    if ty==v2::BufferType::U32 {
        for (opcode,op) in vork_slang::COMPUTE_ATOMICS.iter().enumerate() {
            let (params,args)=if *op=="compare_exchange" {("uint expected,uint desired","expected,desired")} else {("uint value","value,0u")};
            let missing=if *op=="min" {"0xffffffffu"} else {"0u"};
            let atomic = match write_record {
                Some(record) => format!("vork_column_atomic({record}u,i,{opcode}u,{args})"),
                None => format!("vork_page_atomic(_vork_{name}_address(i),{opcode}u,{args})"),
            };
            writeln!(header,"uint {name}_atomic_{op}(uint i,{params}) {{if(i>={bound}) return {missing}; return {atomic};}}")?;
        }
    } else if ty==v2::BufferType::F32 {
        let atomic = match write_record {
            Some(record) => format!("vork_column_atomic({record}u,i,9u,asuint(value),0u)"),
            None => format!("vork_page_atomic(_vork_{name}_address(i),9u,asuint(value),0u)"),
        };
        writeln!(header,"float {name}_atomic_add(uint i,float value) {{if(i>={bound}) return 0.; return asfloat({atomic});}}")?;
    }
    Ok(())
}

// Keep the logical column literal at the actual write in the portable
// executable. Physical pages can pack several columns, so page access flags
// alone cannot distinguish a store to the stop word from its neighbors.
const COLUMN_WRITE_ACCESSORS: &str = r#"
void vork_column_store(uint record, uint word, uint value) {
#ifdef VORK_NATIVE_COMPUTE_PAGES
    vork_page_write(vork_binding_address(record,word),value);
#else
    __target_switch {
        case wgsl: __intrinsic_asm "vork_page_write(vork_binding_address($0,$1),$2)";
    }
#endif
}
uint vork_column_atomic(uint record, uint word, uint op, uint value, uint desired) {
#ifdef VORK_NATIVE_COMPUTE_PAGES
    return vork_page_atomic(vork_binding_address(record,word),op,value,desired);
#else
    __target_switch {
        case wgsl: __intrinsic_asm "vork_page_atomic(vork_binding_address($0,$1),$2,$3,$4)";
    }
#endif
}
"#;

#[derive(Default)]
struct ColumnWrites {
    any: BTreeSet<usize>,
    unclassified: bool,
}
fn reflected_writes(program: &PreparedProgram) -> Result<ColumnWrites> {
    let mut shader = program.artifact.wgsl.clone();
    program.add_input_binding(&mut shader)?;
    if !program.artifact.queries.is_empty() {
        // Only the entry's buffer effects matter. The native trace provider
        // supplies this renderer intrinsic when it links the executable.
        shader.push_str("fn vork_trace_field(o:vec3<f32>,d:vec3<f32>,lo:f32,hi:f32,mask:u32,object:u32,field:u32)->vec4<f32>{return vec4<f32>();}\n");
    }
    let module = wgpu::naga::front::wgsl::parse_str(&shader)
        .map_err(|error| anyhow::anyhow!(error.emit_to_string(&shader)))?;
    column_write_records(&module)
}

fn column_write_records(
    module: &wgpu::naga::Module,
) -> Result<ColumnWrites> {
    use wgpu::naga::{Block, Expression, Function, Handle, Literal, Statement};

    fn visit(block: &Block, call: &mut impl FnMut(Handle<Function>, &[Handle<Expression>], Option<Handle<Expression>>)) {
        for statement in block.iter() {
            match statement {
                Statement::Call { function, arguments, result } => call(*function, arguments, *result),
                Statement::Block(body) => visit(body, call),
                Statement::If { accept, reject, .. } => {
                    visit(accept, call);
                    visit(reject, call);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases { visit(&case.body, call); }
                }
                Statement::Loop { body, continuing, .. } => {
                    visit(body, call);
                    visit(continuing, call);
                }
                _ => {}
            }
        }
    }

    let entry = module.entry_points.iter().find(|entry| entry.name == "vork_entry")
        .context("simulation compute entry missing")?;
    let mut result = ColumnWrites::default();
    let mut visited = BTreeSet::new();
    let mut pending = vec![&entry.function];
    while let Some(function) = pending.pop() {
        let mut addresses = BTreeMap::new();
        visit(&function.body, &mut |handle, arguments, value| {
            let callee = &module.functions[handle];
            match callee.name.as_deref() {
                Some("vork_binding_address") => {
                    if let (Some(value), Expression::Literal(Literal::U32(record))) =
                        (value, &function.expressions[arguments[0]])
                    {
                        addresses.insert(value, *record as usize);
                    }
                }
                Some("vork_page_write" | "vork_page_atomic") => {
                    if let Some(&record) = addresses.get(&arguments[0]) {
                        result.any.insert(record);
                    } else {
                        result.unclassified = true;
                    }
                }
                _ => {
                    if visited.insert(handle) {
                        pending.push(callee);
                    }
                }
            }
        });
    }
    Ok(result)
}

fn storage_budget(r: &Renderer, uniform_layout: bool) -> u32 {
    crate::pipelines::scalar_storage_limit(
        &r.device.limits(), r.adapter_info.backend == wgpu::Backend::Metal,
        2 + u32::from(uniform_layout),
    )
}

fn grow_stage_error(name: &str, required: usize, limit: usize, bytes: u64, cap: u64, classes: usize) -> anyhow::Error {
    crate::gpu_memory::device_limit(format_args!("compute {name}"),
        format_args!("{required} storage bindings, {bytes} bytes in current and previous buffer pages, {classes} grow classes"),
        format_args!("{limit} bindings per stage and {cap} bytes per binding"),
        "reduce buffer sizes or the number of buffer inputs").into()
}

fn query_storage_bindings(prepared: &PreparedProgram) -> usize {
    // Objects, identity words, shader errors and alpha words in the trace
    // provider's bind groups. Its geometry binding array has a separate limit.
    if prepared.artifact.queries.is_empty() { 0 } else { crate::compute_trace::scalar_storage_bindings() }
}

fn prepare_program(r:&Renderer,scene:&v2::Scene,base:&std::path::Path,named:&ProgramBuffers,
    attributes:&ProgramBuffers,geometry:Option<&v2::Geometry>,packed:bool,material:&v2::Material,program:&v2::Program)->Result<std::sync::Arc<PreparedProgram>> {
    let result = prepare_program_inner(r,r.device.features(),scene,base,named,attributes,geometry,packed,material,program).map(std::sync::Arc::new);
    let Some(role) = program.sim_callback else { return result; };
    let signature = match role {
        v2::SimCallback::SmokeSource => "public SmokeRate source(Cell c, Inputs i)",
        v2::SimCallback::SmokeModifier => "public SmokeValues modifier(Cell c, SmokeRate rate, Inputs i)",
        v2::SimCallback::SmokeForce => "public float3 force(Cell c, Inputs i)",
        v2::SimCallback::RigidForce => "public float3 force(Point p, Inputs i)",
    };
    result.with_context(||format!("{}: program {} must export {signature}",material.program,
        program.callback_origin.as_deref().unwrap_or(&material.program)))
}

fn prepare_program_inner(r:&Renderer,features:wgpu::Features,source:&v2::Scene,base:&std::path::Path,named:&ProgramBuffers,attributes:&ProgramBuffers,geometry:Option<&v2::Geometry>,packed:bool,material:&v2::Material,program:&v2::Program)->Result<PreparedProgram> {
    let name = &material.program;
            let inputs = compute_inputs(source, material);
            let pages = |buffer: &String| attributes.bindings[buffer].spans.iter().map(|span| span.page);
            let used: BTreeSet<_> = inputs.iter().flat_map(|input| pages(input.buffer)).collect();
            let writes = || inputs.iter().filter(|input| input.current.access == ComputeAccess::Writable);
            let writable_pages: BTreeSet<_> = writes().flat_map(|input| pages(input.buffer)).collect();
            let atomic_pages: BTreeSet<_> = writes()
                .filter(|input| matches!(input.current.kind, v2::BufferType::U32 | v2::BufferType::F32))
                .flat_map(|input| pages(input.buffer)).collect();
            let float_pages: Option<BTreeSet<_>> = features.contains(wgpu::Features::SHADER_FLOAT32_ATOMIC).then(|| {
                writes().filter(|input| input.current.kind == v2::BufferType::F32)
                    .flat_map(|input| pages(input.buffer)).collect()
            });
            let mut header = String::from(CONTEXT_BINDINGS);
            #[cfg(test)]
            match ACCESSOR_REVISION.load(std::sync::atomic::Ordering::Relaxed) {
                0 => {}
                revision => writeln!(header, "static const uint _vork_accessor_revision = {revision}u;")?,
            }
            let mut readers = String::from(vork_slang::COMPUTE_PAGE_INTERFACE);
            let mut table=BindingTable::default();
            header.push_str(vork_slang::COMPUTE_PAGE_INTERFACE);
            let simulation_operation = program.schedule == Some(ComputeSchedule::Simulation);
            if simulation_operation {
                header.push_str(COLUMN_WRITE_ACCESSORS);
            }
            let mut stop_buffer = None;
            for input in &inputs {
                let buffer = input.buffer;
                let ComputeBinding { alias: binding, kind, access } = &input.current;
                let record = table.add(&attributes.bindings[buffer], input.dims, &used)?;
                let user_read = *access == ComputeAccess::CallbackInput;
                let output = if user_read { &mut readers } else { &mut header };
                input.current.declare_read_only_writes(output)?;
                address_header(output,binding,record)?;
                if input.dims.is_some() {writeln!(output,"property uint3 {binding}_dims {{get {{return vork_binding_record({record}u).xyz;}}}}")?;}
                load_header(output,binding,binding,"vork_page_read")?;
                if user_read {
                    typed_element_accessors(output,binding,*kind,false)?;
                    continue;
                }
                let writable = *access == ComputeAccess::Writable;
                // Init observes the seed count even when its demand has admitted a
                // longer addressable span. Grow declarations are contiguous.
                let grow_init = source.simulation.as_ref().is_some_and(|s| s.init.contains(name) && s.repeats.iter().filter_map(|r| r.grow.as_ref()).any(|g| g.buffers.iter().any(|b| b == buffer)));
                let bound = if grow_init {
                    format!("(vork_binding_record({}u).w / {}u)", record + 1, kind.width())
                } else { format!("{binding}_count") };
                if writable {
                    let write_record = simulation_operation.then_some(record + 1);
                    let store = if let Some(record) = write_record {
                        format!("vork_column_store({record}u,word,value)")
                    } else {
                        format!("vork_page_write(_vork_{binding}_address(word),value)")
                    };
                    writeln!(header,"void _vork_{binding}_store(uint word,uint value) {{{store};}}")?;
                    atomic_accessors(&mut header,binding,*kind,write_record,&bound)?;
                    if binding=="fluid_status" {header.push_str("#define VORK_FLUID_STATUS_BOUND 1\n");}
                }
                bounded_element_accessors(&mut header, binding, *kind, writable, &bound)?;
                if program.stop_output.as_ref() == Some(input.alias) {
                    stop_buffer = Some(buffer.clone());
                    writeln!(header, "void publish_stop(uint value) {{{binding}_store(0u,value);}}")?;
                }
            }
            let mut implicit = if program.sim_callback.is_some() {
                Vec::new()
            } else {
                for (column, input) in inputs.iter().enumerate() {
                    let Some(previous) = &input.previous else { continue; };
                    let alias = &input.current.alias;
                    let name = &previous.alias;
                    writeln!(header,"property uint {name}_count {{get {{return {alias}_count;}}}}")?;
                    writeln!(header,"uint _vork_{name}_load(uint word) {{return vork_previous_read(_vork_{alias}_address(word),{column}u);}}")?;
                    previous.declare_read_only_writes(&mut header)?;
                    typed_element_accessors(&mut header, name, previous.kind, false)?;
                }
                geometry_input_header(&mut header,source,geometry,packed,named,material,&used,used.len() as u32+4,&mut table)?
            };
            let input_binding=used.len() as u32+4+implicit.len() as u32;
            let contiguous=table.spans.is_empty();
            let binding_records = table.records.len();
            let mut layout=table.finish()?;
            let uniform_layout=layout.len() <= UNIFORM_LAYOUT_RECORDS;
            if uniform_layout {layout.resize(UNIFORM_LAYOUT_RECORDS,[0;4]);}
            let (text, origin) = programs::program_source(base, name, program)?;
            let mut lineage = blake3::Hasher::new();
            lineage.update(blake3::hash(text.as_bytes()).as_bytes());
            let mut compiler=vork_slang::Compiler::discover();
            let text = if let Some(role) = program.sim_callback {
                use v2::SimCallback::*;
                compiler = compiler.with_sim_callback(&text, &readers)?;
                let adapter = match role {
                    SmokeSource => include_str!("../../../../libraries/sim/smoke/adapters/source.slang"),
                    SmokeModifier => include_str!("../../../../libraries/sim/smoke/adapters/modifier.slang"),
                    SmokeForce => include_str!("../../../../libraries/sim/smoke/adapters/force.slang"),
                    RigidForce => include_str!("../../../../libraries/sim/rigid/adapters/force.slang"),
                };
                if role == RigidForce { adapter.to_owned() } else {
                    let define = if material.inputs.contains_key("__vork_sim_high") { "#define SMOKE_OPEN\n" } else { "" };
                    let text = format!("{define}{}\n{adapter}", include_str!("../../../../libraries/sim/smoke/adapters/context.slang"));
                    if material.inputs.contains_key("__vork_sim_keys") {
                        let lanes = program.dispatch.context("missing tile dispatch")?.threads()[0] / 512;
                        vork_std::sim::sparse_source(&text,lanes)
                    } else { text }
                }
            } else { text };
            let key = blake3::hash(
                format!(
                    "compute-runtime-dispatch:{}:{}:{}:{header}:{text}",
                    programs::admit(&|key|r.disk_cache.path("slang-input",1,key),&compiler)?.version(),
                    vork_slang::ABI_VERSION,
                    constants::PROGRAM_WORKGROUP,
                )
                .as_bytes(),
            );
            let abi=programs::abi();
            let inputs=programs::bound_program_identity(&r.disk_cache,&compiler,&abi,&text,&origin,&header)?;
            lineage.update(blake3::hash(text.as_bytes()).as_bytes());
            // The compiler's input identity covers its version, prelude, the
            // generated accessors and every bundled module the program reads.
            // Accessors address pages through binding records, so packing is not part of it.
            lineage.update(&inputs.identity);
            lineage.update(&vork_slang::ABI_VERSION.to_le_bytes());
            lineage.update(&constants::PROGRAM_WORKGROUP.to_le_bytes());
            for (path, fingerprint) in inputs.loaded_files() {
                let path = path.strip_prefix(base).unwrap_or(path);
                serde_json::to_writer(&mut lineage, &path)?;
                lineage.update(fingerprint);
            }
            let compiler=compiler.with_identity(&inputs);
            let mut artifact: vork_slang::ComputeProgram = programs::cached(
                r,
                key,
                &compiler,
                &abi, &text, &origin,
                |compiler| {
                    compiler.compile_compute_with_reflection(
                        &text,
                        &origin,
                        &header,
                        constants::PROGRAM_WORKGROUP,
                        |reflect| programs::cached_proof(
                            &r.disk_cache, blake3::hash(b"compute-input-layout-v2"),
                            compiler, &abi, &text, &origin, |compiler| reflect(compiler),
                        ),
                    )
                },
            )?;
    // Compiler integration can change the lowered program with identical inputs.
    // Record the logical translation before the device page layout is appended.
    if simulation_operation {
        let logical_program = if artifact.queries.is_empty() { &artifact.wgsl } else { &artifact.slang };
        lineage.update(blake3::hash(logical_program.as_bytes()).as_bytes());
    }
    let history_pages: BTreeSet<_> = material.buffer_inputs().map(|(_, name)| name).enumerate()
        .filter(|(column,_)| artifact.previous_columns.contains(&(*column as u32)))
        .flat_map(|(_,name)| attributes.bindings[name].spans.iter().map(|span|span.page))
        .collect();
    implicit.retain(|entry| !matches!(entry.input, GeometryInput::Previous(page) if !history_pages.contains(&page)));
    let mut physical = ComputePages::new(&used,&writable_pages,&atomic_pages,&implicit,uniform_layout,contiguous);
    physical.error_binding = input_binding+1;
    if let Some(float_pages) = float_pages {
        physical.float_pages = used.iter().enumerate().filter_map(|(slot,page)|float_pages.contains(page).then_some(slot)).collect();
    }
    let wgsl_body_len = artifact.wgsl.len();
    artifact.wgsl.push_str(&physical.wgsl(&layout[..binding_records]));
    let native_header = if artifact.queries.is_empty() {
        String::new()
    } else {
        let native_pages = physical.slang();
        let native_pages = if !simulation_operation {
            native_pages
        } else {
            format!("#define VORK_NATIVE_COMPUTE_PAGES\n{native_pages}")
        };
        let native=header.replacen(vork_slang::COMPUTE_PAGE_INTERFACE,&native_pages,1);
        artifact.slang=artifact.slang.replacen(&header,&native,1);
        native
    };
    let native_template = if native_header.is_empty() { String::new() } else if !simulation_operation {
        header.clone()
    } else {
        header.replacen(vork_slang::COMPUTE_PAGE_INTERFACE,
            &format!("#define VORK_NATIVE_COMPUTE_PAGES\n{}", vork_slang::COMPUTE_PAGE_INTERFACE), 1)
    };
    let mut prepared = PreparedProgram {artifact,active_bindings: Default::default(),wgsl_body_len,native_template,#[cfg(test)] header,#[cfg(test)] native_pages:physical.slang(),native_header,origin,identity:inputs,#[cfg(test)] key,lineage:lineage.finalize(),used,writable_pages,layout,binding_records,uniform_layout,contiguous,implicit,input_binding,stop_buffer, transaction_writes:None};
    if simulation_operation {
        let effects = reflected_writes(&prepared)?;
        if !effects.unclassified {
            prepared.transaction_writes = Some(material.buffer_inputs().enumerate()
                .filter(|(index, _)| effects.any.contains(&(index * 2 + 1)))
                .map(|(_, (_, name))| name.clone()).collect());
        }
    }
    Ok(prepared)
}

/// Allocate evaluated inputs only for entries that actually read them.
pub(crate) fn predecessor_geometries(prepared: &Prepared) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for ((_, geometry), program) in prepared {
        let Some(geometry) = geometry else { continue; };
        if program.implicit.is_empty() {continue;}
        let mut shader = program.artifact.wgsl.clone();
        program.add_input_binding(&mut shader)?;
        let used = program.active_bindings(&shader)?;
        if program.implicit.iter().any(|binding| used.contains(&binding.binding)
            && matches!(binding.input, GeometryInput::Predecessor(_))) {
            names.insert(geometry.clone());
        }
    }
    Ok(names)
}
/// Named tables use the same reflected entry bindings as predecessor columns.
pub(crate) fn reference_geometries(scene: &v2::Scene, prepared: &Prepared) -> Result<(BTreeSet<String>, BTreeSet<String>)> {
    let mut names = BTreeSet::new();
    let mut rest_positions = BTreeSet::new();
    for ((program_name, _), program) in prepared {
        if program.implicit.is_empty() {continue;}
        let mut shader = program.artifact.wgsl.clone();
        program.add_input_binding(&mut shader)?;
        let used = program.active_bindings(&shader)?;
        if program.implicit.iter().any(|binding| used.contains(&binding.binding)
            && matches!(binding.input, GeometryInput::Reference(_))) {
            let targets = scene.materials.get(program_name).into_iter()
                .flat_map(|material| material.inputs.values()).filter_map(|input| match input {
                    v2::Input::Geometry(binding) => Some(binding.geometry.clone()), _ => None,
                });
            if program.artifact.reads_rest_positions {
                rest_positions.extend(targets.clone());
            }
            names.extend(targets);
        }
    }
    Ok((names, rest_positions))
}
pub(crate) fn writes_instance_attributes(scene: &v2::Scene, node: &v2::Node, columns: &[&str]) -> bool {
    scene.writes_instance_attributes(node, columns)
}
pub(crate) fn spatial_instances(scene: &v2::Scene, node: &v2::Node) -> bool {
    writes_instance_attributes(scene,node,&["TRANSLATION","ROTATION","SCALE"])
}
/// A mesh whose instances a compute program places: it writes their transforms or count
/// on the GPU. Raster, hit shading and native TLAS descriptors share the resulting
/// frame-private object snapshot.
pub(crate) fn places_instances(scene: &v2::Scene, node: &v2::Node) -> bool {
    scene.places_instances(node)
}

// State is canonical as a whole: scratch and private ping-pong buffers can
// contain geometry even when only one column is published to a mesh. Never
// split that state into a GPU geometry tier and a partial disk checkpoint.
// Placement-only simulations retain whole-state disk snapshots: those opaque
// bytes are never consumed as CPU geometry or used to construct a draw.
// Named collider inputs are sampled geometry too: their input history joins
// the disk lineage (geometry_reference::lineage), and colliders whose history
// it cannot name retain GPU-only state.
fn geometry_checkpoints(scene: &v2::Scene) -> bool {
    scene.simulation.is_some()
        && (scene.geometry.values().any(|g| crate::computed_geometry::dynamic(scene, g))
            || (!crate::geometry_reference::names(scene).is_empty()
                && crate::geometry_reference::lineage(scene).is_none()))
}

fn displaced_collider(scene: &v2::Scene, sources: &[Option<&v2::Node>], roots: &[install::MeshRoot], draws: &[install::Draw]) -> bool {
    let colliders = crate::geometry_reference::names(scene);
    !colliders.is_empty() && draws.iter().any(|draw| draw.displacement.is_some()
        && sources.get(roots[draw.object as usize].node).copied().flatten().is_some_and(|node| colliders.contains(&node.name)))
}

include!("geometry_solver.rs");
include!("geometry_inputs.rs");
include!("compute_pages.rs");

#[path = "compute_contacts.rs"]
mod contacts;
pub(crate) use contacts::upload as storage_upload;

#[derive(Clone, Eq, PartialEq, Hash)]
struct TileKind {
    pipeline: wgpu::ComputePipeline,
    threads: [u32; 3],
    groups: [u32; 3],
    active_x: u32,
    storage_binding: Option<usize>,
    shutter: bool,
}

struct Dispatch {
    tile_kinds: Vec<[usize; 2]>,
    rebind: Option<contacts::DispatchBindings>,
    scope: Option<usize>,
    samples_position: bool,
    endpoint_inputs: bool,
    collider_pose: Option<(crate::geometry_sampling::ColliderNodes,usize)>,
    display_frame: Option<usize>,
    queries: bool,
    pipeline: wgpu::ComputePipeline,
    tiles: Vec<(wgpu::BindGroup, [u32; 3])>,
    schedule: ComputeSchedule,
    inputs: Option<(wgpu::Buffer, Vec<u32>, Option<programs::InputAnimation>)>,
    name: String,
    writes_placement: bool,
    storage_writes: Vec<String>,
    writes: Vec<String>,
}
impl Dispatch {
    fn publish(&self, cursor: &mut Cursor) {
        if self.writes_placement { cursor.publish_placement(); }
        for name in &self.writes { cursor.publish_source(name); }
    }
}
pub(crate) struct Compute {
    queue: wgpu::Queue,
    errors: crate::gpu_memory::Errors,
    compiler: pipelines::Compiler,
    arenas: Vec<contacts::Arena>,
    init_ranges: Vec<(usize, u64, u64)>,
    init_can_grow: bool,
    immutable_tick_demands: bool,
    transaction_ranges: Vec<(usize, u64, u64)>,
    published_contact_ranges:Vec<(usize,u64,u64)>,
    diagnostics: crate::compute_trace::Diagnostics,
    sim_receipts: Vec<sim_status::Receipt>,
    pub(crate) takes: Option<crate::take_playback::Takes>,
    geometry_inputs: Option<crate::geometry_sampling::Inputs>,
    trace: Option<crate::compute_trace::Queries>,
    dispatches: Vec<Dispatch>,
    dispatch_indices: std::collections::HashMap<String, Vec<usize>>,
    geometry_scopes: Vec<GeometryScope>,
    pub(crate) material_buffer_copies: Vec<install::MaterialBufferCopy>,
    previous_state: PreviousState,
    pages: Vec<wgpu::Buffer>,
    /// Placement readers bind the original named namespace, not solver pages.
    named_pages: usize,
    initial: Vec<wgpu::Buffer>,
    previous: Vec<wgpu::Buffer>,
    placement_ranges: Vec<(usize, u64, u64)>,
    device: wgpu::Device,
    timestamp_period: f32,
    replay_timing: Arc<ReplayTiming>,
    replay_marker: Option<Arc<crate::timing::Marker>>,
    simulation: Option<v2::Simulation>,
    tick_runs: Vec<(tick_order::Runs, Option<RepeatStop>, Option<SubstepControl>)>,
    snapshot_columns: Vec<snapshot::Column>,
    recorded_state_columns: Vec<snapshot::Column>,
    simulation_ranges: Vec<(usize, u64, u64)>,
    frame_ranges: Vec<FrameRange>,
    frame_sources: Vec<String>,
    exposure_ranges: Vec<ExposurePage>,
    exposure_placement_ranges: Vec<(usize, u64, u64)>,
    frame_reads_simulation: bool,
    checkpoint_store: disk_cache::Store,
    gpu_only_checkpoints: bool,
    /// Staging slots held by requested and passing checkpoints.
    checkpoint_staging: Arc<std::sync::atomic::AtomicUsize>,
    /// Passing checkpoints staged and not yet written.
    checkpoint_writing: Arc<std::sync::atomic::AtomicUsize>,
    identity: blake3::Hash,
    tick: wgpu::Buffer,
    fps: f32,
    rate: vork_time::Time,
    frames: u32,
    pub(crate) cursor: Mutex<Cursor>,
    instances: Vec<Instance>,
    rigid_upper: crate::rigid_publication::Upper,
    /// Installed copies from retained source ranges to object-owned material rows.
    material_attributes: Vec<AttributeColumn>,
    attribute_pipeline: Option<wgpu::ComputePipeline>,
    bridge: Option<(
        Option<wgpu::ComputePipeline>,
        wgpu::ComputePipeline,
        u32,
        wgpu::Buffer,
    )>,
}
// Policy limits, never scene appearance controls. A request stages one
// checkpoint for itself; its replay also keeps checkpoints at the stride,
// written after their submission completes, at most two at a time.
const CHECKPOINT_INTERVAL: u32 = 64;
const PASSING_CHECKPOINTS: usize = 2;

pub(crate) struct Checkpoint {
    pub buffers: Vec<wgpu::Buffer>,
    path: PathBuf,
    layout: Vec<u8>,
    _staging: snapshot::StagingReservation,
}
impl Checkpoint {
    pub fn publish(self) {
        let mapped: Vec<_> = self.buffers.iter().map(|buffer|buffer.get_mapped_range(..)).collect();
        let parts: Vec<&[u8]> = std::iter::once(self.layout.as_slice())
            .chain(mapped.iter().map(|view| &view[..])).collect();
        // Cache disabled/full/unwritable is an optimization miss. Stream the
        // retained pages through the existing checksum/atomic cache writer.
        let _ = disk_cache::write_parts(&self.path, &parts);
        drop(parts);drop(mapped);
        for buffer in self.buffers {buffer.unmap();}
    }
}
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ComputeTimeKey {
    pub(crate) tick: u32,
    frame: u32,
    pose: Vec<u8>,
}
impl ComputeTimeKey {
    pub(crate) fn nominal(tick: u32, frame: u32) -> Self {
        Self { tick, frame, pose: Vec::new() }
    }
    pub(crate) fn append(&self, bytes: &mut Vec<u8>) {
        bytes.extend(self.tick.to_le_bytes());
        bytes.extend(self.frame.to_le_bytes());
        bytes.extend((self.pose.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&self.pose);
    }
}
struct ResidentSnapshot {
    tick: u32,
    payload: crate::residency::Cache<wgpu::Buffer>,
    arena_rows: Vec<u32>,
}

#[derive(Default)]
pub(crate) struct Cursor {
    contact_storage: contacts::Generation,
    #[cfg(test)]
    pub(crate) replay_ticks: u64,
    #[cfg(test)]
    disk_checkpoint_candidates: u32,
    #[cfg(test)]
    pub(crate) frame_dispatches: u64,
    #[cfg(test)]
    pub(crate) test_legacy_shutter: bool,
    pub(crate) exposure: Option<Exposure>,
    frame: Option<u32>,
    posed_sample: Option<ComputeTimeKey>,
    nominal_pose: Vec<wgpu::Buffer>,
    #[cfg(test)]
    measure_tick: bool,
    #[cfg(test)]
    disable_timestamps: bool,
    executor: Option<SubmissionExecutor>,
    simulation: Option<u32>,
    simulation_dirty: bool,
    smoke_column_work: BTreeMap<(i32, usize), u64>,
    resident: std::collections::VecDeque<ResidentSnapshot>,
    pub(crate) requested: std::collections::BTreeMap<u32,usize>,
    placement_history: std::collections::BTreeMap<ComputeTimeKey, crate::residency::Cache<wgpu::Buffer>>,
    retention_stride: Option<u32>,
    pub(crate) placement_revision: u64,
    pub(crate) publications: std::collections::BTreeMap<String, u64>,
}
impl Cursor {
    #[cfg(test)]
    pub(crate) fn test_exposure_bytes(&self) -> u64 {
        let exposure = self.exposure.as_ref().unwrap();
        exposure.snapshots.values().flatten().chain(exposure.previous_placement.values())
            .map(wgpu::Buffer::size).sum()
    }
    #[cfg(test)]
    pub(crate) fn test_resident_count(&self) -> usize {
        self.resident.len()
    }

    pub(crate) fn publish_source(&mut self, name: &str) {
        let revision = self.publications.entry(name.into()).or_default();
        *revision = revision.checked_add(1).expect("geometry source revision exhausted");
    }
    pub(crate) fn publish_placement(&mut self) {
        self.placement_revision = self.placement_revision.checked_add(1).expect("placement revision exhausted");
    }
}
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ExposureRead { Geometry, Frame }
struct ExposureRange {
    offset: u64,
    packed: u64,
    size: u64,
    geometry: bool,
    frame: bool,
}
struct ExposurePage {
    page: usize,
    bytes: u64,
    ranges: Vec<ExposureRange>,
}
pub(crate) struct Exposure {
    snapshots: std::collections::BTreeMap<ComputeTimeKey, Vec<wgpu::Buffer>>,
    previous_placement: std::collections::BTreeMap<ComputeTimeKey, wgpu::Buffer>,
    canonical: ComputeTimeKey,
    presented: Option<ComputeTimeKey>,
    /// The generation the working pages hold when it is not the canonical
    /// one, and the reader whose ranges it replaced. An exposure that reads
    /// a single generation never copies, so it needs no snapshots.
    held: Option<(ComputeTimeKey, ExposureRead)>,
}

/// The exposure owns the publication transaction under the scene submission lock.
pub(crate) struct ExposureGuard<'a> {
    compute: &'a Compute,
    queue: &'a wgpu::Queue,
    submitted: bool,
}
impl<'a> ExposureGuard<'a> {
    pub(crate) fn new(compute: &'a Compute, queue: &'a wgpu::Queue) -> Self {
        Self { compute, queue, submitted: false }
    }

    pub(crate) fn submitted(&mut self) { self.submitted = true; }
}
impl Drop for ExposureGuard<'_> {
    fn drop(&mut self) {
        let Ok(mut cursor) = self.compute.cursor.lock() else { return; };
        if let Some(exposure) = cursor.exposure.take() {
            // An interop pass can submit a sample before the encoder reaches
            // its restoration copy. Repair the working pages on an early exit.
            if !self.submitted && !exposure.snapshots.is_empty() && !crate::gpu_memory::is_lost(&self.compute.device) {
                let mut encoder = self.compute.device.create_command_encoder(&Default::default());
                self.compute.copy_exposure_sample(&mut encoder, &exposure, &exposure.canonical, ExposureRead::Frame);
                crate::command_finish::Segments::submit(self.queue, encoder);
            }
            if let Some(key) = exposure.presented {
                self.compute.publish_sample(&mut cursor, &key, &exposure.canonical);
            }
        }
        if cursor.requested.is_empty() {
            cursor.resident.clear();
        }
    }
}
#[derive(Default)]
enum ReplayCost {
    #[default]
    Unknown,
    Pending {
        buffer: wgpu::Buffer,
        serial: std::sync::mpsc::Receiver<wgpu::SubmissionIndex>,
        ready: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
        period: f32,
        /// The render request that submitted this pair; it alone is credited.
        render: Option<ReplayCredit>,
    },
    Measured(Option<f64>),
    /// `map_async` reported a backend error after `wgpu`'s wrapper already
    /// marked the buffer mapped; keep the slot retired so it is never re-mapped.
    Failed,
}
/// Simulation replay GPU time, kept per render request. Each replay
/// submission is credited to the render that recorded it, so a timestamp pair
/// that resolves after its render ended never counts toward a later render on
/// the same install. A submission recorded without a timestamp pair, or whose
/// pair never resolved, is unmeasured, so unavailable timing is never zero.
#[derive(Default)]
pub(crate) struct ReplayTiming {
    render: std::sync::Mutex<Arc<RenderReplay>>,
}
/// One render request's replay submissions.
#[derive(Default)]
pub(crate) struct RenderReplay {
    measured_ns: std::sync::atomic::AtomicU64,
    unmeasured: std::sync::atomic::AtomicU64,
}
/// Admission weights travel with the timestamp pair, even if a restore
/// invalidates the cost model before the interval retires.
struct ReplayCredit {
    owner: Arc<RenderReplay>,
    replay_ms: f64,
    total_ms: f64,
}

impl ReplayCredit {
    fn measured(&self, elapsed: Option<f64>) {
        // An unknown tile runs alone with an infinite admission cost.
        let share = if self.replay_ms == self.total_ms { 1. } else { self.replay_ms / self.total_ms };
        self.owner.measured(elapsed.map(|ms| ms * share));
    }
}
impl ReplayTiming {
    /// The current render request; submissions recorded now are its own.
    fn render(&self) -> Arc<RenderReplay> { self.render.lock().unwrap().clone() }
    /// Start a render request on an install that earlier renders used.
    fn begin_render(&self) { *self.render.lock().unwrap() = Default::default(); }
}
impl RenderReplay {
    fn measured(&self, ms: Option<f64>) {
        use std::sync::atomic::Ordering::Relaxed;
        match ms {
            Some(ms) => { self.measured_ns.fetch_add((ms * 1_000_000.) as u64, Relaxed); }
            None => self.unmeasured(),
        }
    }
    fn unmeasured(&self) { self.unmeasured.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
    fn time(&self, pending: u64) -> ReplayTime {
        use std::sync::atomic::Ordering::Relaxed;
        ReplayTime { measured_ns: self.measured_ns.load(Relaxed), unmeasured: self.unmeasured.load(Relaxed) + pending }
    }
}
/// One render request's replay GPU time on one install.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ReplayTime {
    measured_ns: u64,
    unmeasured: u64,
}
impl ReplayTime {
    pub(crate) fn plus(self, other: Self) -> Self {
        Self { measured_ns: self.measured_ns + other.measured_ns, unmeasured: self.unmeasured + other.unmeasured }
    }
    /// Milliseconds of replay GPU time: zero when nothing replayed, absent when
    /// any replay submission went unmeasured.
    pub(crate) fn ms(self) -> Option<f64> {
        (self.unmeasured == 0).then(|| self.measured_ns as f64 / 1_000_000.)
    }
}
impl ReplayCost {
    fn value(&mut self) -> Option<f64> {
        if let Self::Pending { buffer, ready, period, render, .. } = self {
            let (value, failed) = match ready.try_recv() {
                Ok(Ok(())) => {
                    let data = buffer.get_mapped_range(..);
                    let pair = crate::timing::read_pair(&data);
                    let ms = crate::timing::elapsed_ms(pair[0], pair[1], *period);
                    drop(data);
                    buffer.unmap();
                    (ms, false)
                }
                Ok(Err(_)) => (None, true),
                Err(std::sync::mpsc::TryRecvError::Empty) => return None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => (None, false),
            };
            if let Some(render) = render { render.measured(value); }
            *self = if failed { Self::Failed } else { Self::Measured(value) };
        }
        match self { Self::Measured(ms) => *ms, _ => None }
    }
}

const REPLAY_SLOTS: usize = 3;
struct SubmissionTimer {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    slots: [(wgpu::Buffer, ReplayCost, usize); REPLAY_SLOTS],
    next: usize,
    encoder_timestamps: bool,
    marker: Option<Arc<crate::timing::Marker>>,
}

impl SubmissionTimer {
    fn new(compute: &Compute) -> Self {
        let device = &compute.device;
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("simulation submissions"), ty: wgpu::QueryType::Timestamp,
            count: 2 * REPLAY_SLOTS as u32,
        });
        let buffer = |label, size, usage| crate::gpu_memory::buffer(device, &wgpu::BufferDescriptor {
            label: Some(label), size, usage, mapped_at_creation: false,
        });
        Self {
            queries,
            resolved: buffer("simulation timing resolve", 16, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            slots: std::array::from_fn(|_| (buffer("simulation timing readback", 16, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST), ReplayCost::Unknown, 0)),
            next: 0,
            marker: compute.replay_marker.clone(),
            encoder_timestamps: device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
        }
    }

    fn stamp(&self, encoder: &mut wgpu::CommandEncoder, end: bool) {
        let index = (self.next * 2 + usize::from(end)) as u32;
        if let Some(marker) = &self.marker {
            marker.encode(encoder, &self.queries, index);
        } else if self.encoder_timestamps {
            encoder.write_timestamp(&self.queries, index);
        } else {
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("simulation timestamp"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &self.queries, beginning_of_pass_write_index: (!end).then_some(index),
                    end_of_pass_write_index: end.then_some(index),
                }),
            });
        }
    }

    #[cfg(test)]
    fn finish(&mut self, encoder: &mut wgpu::CommandEncoder, tiles: usize, period: f32) {
        self.resolve(encoder, tiles, period, None);
    }

    fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder, tiles: usize, period: f32,
        render: Option<ReplayCredit>) {
        self.stamp(encoder, true);
        let start = self.next as u32 * 2;
        let (buffer, cost, count) = &mut self.slots[self.next];
        encoder.resolve_query_set(&self.queries, start..start + 2, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, buffer, 0, 16);
        let (send, ready) = std::sync::mpsc::channel();
        encoder.map_buffer_on_submit(&*buffer, wgpu::MapMode::Read, .., move |result| { let _ = send.send(result); });
        let (submitted, serial) = std::sync::mpsc::channel();
        encoder.on_submitted(move |index| { let _ = submitted.send(index); });
        *cost = ReplayCost::Pending {
            buffer: buffer.clone(), ready, period, serial, render,
        };
        *count = tiles;
        self.next = (self.next + 1) % REPLAY_SLOTS;
    }
}

/// The physical schedule and its publication counts are stable until an arena
/// changes size. Observers sample publications between runs, never within one.
#[derive(Default)]
struct DispatchRun {
    dispatches: Vec<(usize, usize)>,
    tile_count: usize,
    writes: std::collections::BTreeMap<String, u64>,
    placements: u64,
    shutter: bool,
}
/// A measured numerical retry uses the existing tick undo transaction. The
/// control's clock belongs only to its range of steps on the shared timeline.
const COLLIDER_FRAME_LIMIT:u32=256;
type ReceiptWord=(usize,u64,u64);
struct ColliderClock {
    budget: ReceiptWord,
    speeds: Vec<(ReceiptWord,String)>,
    column_candidates: u32,
}
struct SubstepControl {
    collider: Option<ColliderClock>,
    statuses: Vec<((usize,u64,u64),String)>,
    words: Vec<(usize,u64,u64)>,
    readback: wgpu::Buffer,
    initial: wgpu::Buffer,
}
impl SubstepControl {
    fn new(device:&wgpu::Device, words:Vec<(usize,u64,u64)>, statuses:Vec<((usize,u64,u64),String)>, collider:Option<ColliderClock>)->Result<Self> {
        let readback=contacts::allocate(device,"substep displacement receipt",(words.len()+statuses.len()+collider.as_ref().map_or(0,|c|1+c.speeds.len())) as u64*4,
            wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ)?;
        let initial=contacts::upload(device,"single substep",bytemuck::cast_slice(&[0u32,0,1]),wgpu::BufferUsages::COPY_SRC)?;
        Ok(Self { words, statuses, collider,readback, initial })
    }
    fn reset(&self, compute:&Compute, cursor:&Cursor, encoder:&mut wgpu::CommandEncoder, source:Option<(&wgpu::Buffer,u64)>) {
        let (source,at)=source.unwrap_or((&self.initial,0));
        for &word in &self.words {
            let (buffer,offset,_)=cursor.contact_storage.range(&compute.pages,word);
            encoder.copy_buffer_to_buffer(source,at,buffer,offset,12);
        }
    }
    fn request(&self, compute:&Compute, cursor:&Cursor, encoder:&mut wgpu::CommandEncoder)
        ->std::sync::mpsc::Receiver<Result<(),wgpu::BufferAsyncError>> {
        let motion=self.collider.iter().flat_map(|c|std::iter::once(&c.budget).chain(c.speeds.iter().map(|(w,_)|w)));
        let first_motion = self.words.len()+self.statuses.len();
        for (index,&word) in self.words.iter().chain(self.statuses.iter().map(|(word,_)|word)).chain(motion).enumerate() {
            let (buffer,offset,_)=cursor.contact_storage.range(&compute.pages,word);
            // Resolve the generation by the column base before selecting its receipt word.
            let field_offset=if index>=first_motion {4} else {0};
            encoder.copy_buffer_to_buffer(buffer,offset+field_offset,&self.readback,index as u64*4,4);
        }
        let (tx,rx)=std::sync::mpsc::channel();
        encoder.map_buffer_on_submit(&self.readback,wgpu::MapMode::Read,..,move |r|{let _=tx.send(r);});
        rx
    }
    fn factor(&self,rx:std::sync::mpsc::Receiver<Result<(),wgpu::BufferAsyncError>>, admitted:bool, count:u32, frame_span:u64)->Result<u32> {
        rx.recv()??;
        let mapped=self.readback.get_mapped_range(..);
        let (factors,status)=bytemuck::cast_slice::<u8,u32>(&mapped).split_at(self.words.len());
        let factor=factors.iter().copied().max().unwrap_or(1);
        let failure=status.iter().zip(&self.statuses).find(|(flag,_)|**flag!=0)
            .map(|(flag,(_,message))|format!("{message} ({flag})"));
        let over_budget=self.collider.as_ref().and_then(|collider| {
            let extra=&status[self.statuses.len()..];
            let needed=u64::from(count)+u64::from(factor.saturating_sub(1));
            if extra[0]<=COLLIDER_FRAME_LIMIT && needed<=frame_span.saturating_mul(u64::from(COLLIDER_FRAME_LIMIT)) {return None;}
            let (name,speed)=collider.speeds.iter().zip(&extra[1..]).max_by_key(|(_,speed)|**speed)
                .map(|((_,name),speed)|(name.as_str(),f32::from_bits(*speed))).unwrap_or(("unknown",0.));
            Some(format!("collider {name} at {speed} cells/s: interval requires {needed} substeps, {} spent in this frame; limit {COLLIDER_FRAME_LIMIT} per frame",extra[0]))
        });
        drop(mapped);
        self.readback.unmap();
        if admitted && let Some(error)=over_budget { anyhow::bail!("{error}"); }
        if admitted && factor<=1 && let Some(error)=failure { anyhow::bail!("{error}"); }
        Ok(factor)
    }
}
#[derive(Debug)]
struct SubstepRetry { section:usize, index:u32, factor:u32, collider:bool }
impl std::fmt::Display for SubstepRetry {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {
        write!(f,"section {} requested a subdivision factor of {}",self.section,self.factor)
    }
}
impl std::error::Error for SubstepRetry {}

fn substep_time(sim:&v2::Simulation,tick:u32,index:u32,count:u32)->vork_time::Request {
    if index==0 || index==count {
        return vork_time::Request::Tick(tick+u32::from(index==count),sim.t0.clone(),sim.dt.clone());
    }
    use vork_time::exact::{Germ,Rational};
    let fraction=Rational::new((u64::from(tick)*u64::from(count)+u64::from(index)).into(),count.into());
    vork_time::Request::Exact(Germ::point(sim.t0.exact()+fraction*sim.dt.exact()))
}

/// Ordered absolute pose-key times. Numerical retries split each continuous
/// piece equally and keep its exact endpoints, including the final jump.
struct PoseIntervals {
    edges: Vec<vork_time::exact::Rational>,
    resets: BTreeMap<vork_time::exact::Rational,BTreeSet<usize>>,
}
impl PoseIntervals {
    fn count(&self) -> Result<u32> { Ok(u32::try_from(self.edges.len() - 1)?) }

    fn endpoint(&self, index:u32) -> vork_time::Request {
        use vork_time::exact::Germ;
        vork_time::Request::Exact(Germ::point(self.edges[index as usize].clone()))
    }
    fn refine(&mut self, index:u32, factor:u32) {
        let index = index as usize;
        let interior = Self::split_points(&self.edges[index], &self.edges[index+1], factor);
        self.edges.splice(index+1..index+1, interior);
    }

    fn split_points(left: &vork_time::exact::Rational, right: &vork_time::exact::Rational,
        factor: u32) -> impl Iterator<Item = vork_time::exact::Rational> + use<> {
        use vork_time::exact::Rational;
        let stride = (right - left) / Rational::from_integer(factor.into());
        let left = left.clone();
        (1..factor).map(move |i| &left + &stride * Rational::from_integer(i.into()))
    }
}

struct RepeatStop {
    words: Vec<(usize, u64, u64)>,
    equals: u32,
    demand_words: usize,
    readbacks: Option<wgpu::Buffer>,
}

impl RepeatStop {
    fn new(device: &wgpu::Device, words: Vec<(usize, u64, u64)>, equals: u32, iterations: u64, demand_words: usize) -> Result<Self> {
        let readbacks = if words.is_empty() || iterations <= 1 {
            None
        } else {
            let reserve = || contacts::allocate(device, "simulation repeat condition", (words.len() + demand_words) as u64 * 4,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
            Some(reserve()?)
        };
        Ok(Self { words, equals, demand_words, readbacks })
    }

    fn submit(&self, compute: &Compute, encoder: &mut wgpu::CommandEncoder, cursor: &Cursor, receipt: bool) -> Option<RepeatRead<'_>> {
        let readback = self.readbacks.as_ref()?;
        for (index, &word) in self.words.iter().enumerate() {
            let (buffer, offset, _) = cursor.contact_storage.range(&compute.pages, word);
            encoder.copy_buffer_to_buffer(buffer, offset, readback, index as u64 * 4, 4);
        }
        let include_demands = receipt && self.demand_words != 0;
        if include_demands {
            for (i, arena) in compute.arenas.iter().enumerate() {
                encoder.copy_buffer_to_buffer(&arena.required.0, arena.required.1,
                    readback, (self.words.len() + i) as u64 * 4, 4);
            }
        }
        let (send, ready) = std::sync::mpsc::channel();
        encoder.map_buffer_on_submit(readback, wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        let next = compute.device.create_command_encoder(&Default::default());
        let serial = crate::command_finish::Segments::submit(&compute.queue, std::mem::replace(encoder, next));
        Some(RepeatRead { readback, serial, ready, stop_words: self.words.len(), include_demands })
    }
}

struct RepeatRead<'a> {
    readback: &'a wgpu::Buffer,
    stop_words: usize,
    include_demands: bool,
    serial: wgpu::SubmissionIndex,
    ready: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl RepeatRead<'_> {
    fn matches(&self, compute: &Compute, equals: u32, storage: &mut contacts::Generation, demands: &mut Option<Vec<(usize,u32)>>) -> Result<bool> {
        crate::gpu_memory::wait(&compute.device, &compute.queue, &compute.errors, Some(self.serial.clone()))?;
        self.ready.recv()??;
        let mapped = self.readback.get_mapped_range(..);
        let (condition, rows) = bytemuck::cast_slice::<u8, u32>(&mapped).split_at(self.stop_words);
        let done = condition.iter().all(|&word| word == equals);
        if done && self.include_demands {
            *demands = Some(storage.check_demands(compute, rows));
        }
        Ok(done)
    }
}

impl Drop for RepeatRead<'_> {
    fn drop(&mut self) {
        // Release the mapped receipt before the next decision reuses its staging buffer.
        self.readback.unmap();
    }
}

/// One paged upload supplies replay clocks and animated numeric inputs. Reusing
/// its source buffer avoids an encoder tracker entry for every tick/pass upload.
struct ReplayUpload {
    buffer: wgpu::Buffer,
    first: u32,
    end: u32,
    stride: u64,
    inputs: Vec<Option<(u64,u64)>>,
    separate: BTreeMap<usize, wgpu::Buffer>,
}
#[derive(Clone, Copy)]
enum DispatchInputs<'a> {
    Sample(f32),
    Uploaded(&'a ReplayUpload, u32),
}

impl ReplayUpload {
    fn offset(&self, step: u32) -> u64 {u64::from(step-self.first)*self.stride}
}

#[path = "compute_submission_cost.rs"]
mod submission_cost;
use submission_cost::SubmissionCost;

/// Start the queue promptly after a dependency leaves it idle. Size the next
/// launch from work actually recorded between receipts; a repeat maximum is
/// not a prediction of how many sweeps will run.
struct ReceiptPacing {
    since: Option<std::time::Instant>,
    tiles: usize,
    launch_ms: Option<f64>,
    first: usize,
    limit: usize,
}

impl Default for ReceiptPacing {
    fn default() -> Self {
        Self { since: None, tiles: 0, launch_ms: None, first: usize::MAX, limit: usize::MAX }
    }
}

impl ReceiptPacing {
    fn begin(&mut self) {
        self.since = Some(std::time::Instant::now());
        self.tiles = 0;
        self.limit = self.first;
    }

    fn receipt(&mut self) {
        if let (Some(start), Some(launch_ms)) = (self.since, self.launch_ms) {
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            if self.tiles > 0 && elapsed > 0. {
                // Balance fixed launch overhead and the tail left at the next fence.
                self.first = ((self.tiles as f64) * (launch_ms / elapsed).sqrt()).ceil().max(1.) as usize;
            }
        }
        self.begin();
    }

    fn finish(&mut self) {
        self.since = None;
        self.limit = usize::MAX;
    }
}

/// Compare median CPU costs and periodically retry larger groups. Production
/// replay callbacks finish through Segments synchronously (simulation views stream),
/// so this includes native validation and queue publication, not just recording.
struct SubmissionExecutor {
    estimates: Vec<Option<f64>>,
    batch: SubmissionCost,
    samples: [SubmissionCost; REPLAY_SLOTS],
    #[cfg(test)]
    tick_sample: Option<TickSample>,
    #[cfg(test)]
    measuring_tick: bool,
    submission_ms: Option<f64>,
    timer: Option<SubmissionTimer>,
    interval_replay: Option<ReplayCredit>,
    pacing: ReceiptPacing,
    timing: bool,
    queued_tiles: usize,
    ticks: u32,
    target: u32,
    unit_cpu_ms: Option<f64>,
    best_target: u32,
    warming_up: bool,
    observations: Vec<f64>,
    retry_after: u32,
    started: std::time::Instant,
}
impl SubmissionExecutor {
    fn new(tick_ms: Option<f64>) -> Self {Self {estimates:Vec::new(),batch:Default::default(),samples:Default::default(),
        #[cfg(test)] tick_sample:None, #[cfg(test)] measuring_tick:false, submission_ms:tick_ms,timer:None,interval_replay:None,pacing:Default::default(),timing:false,queued_tiles:0,ticks:0,target:1,unit_cpu_ms:None,best_target:1,warming_up:true,observations:Vec::new(),retry_after:0,started:std::time::Instant::now()}}
    fn invalidate_generation(&mut self) {
        self.estimates.clear();
        for sample in &mut self.samples { sample.clear(); }
        // If a restore is encoded after live tiles, force their submission
        // before admitting replacement work. Ignore that interval on retirement.
        self.batch.clear();
        if self.queued_tiles > 0 { self.batch.estimated_ms = f64::INFINITY; }
        self.submission_ms = None;
        self.pacing = ReceiptPacing::default();
        #[cfg(test)]
        if self.measuring_tick { self.tick_sample = Some(TickSample::default()); }
    }

    fn execute(&mut self, compute: &Compute, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, run: &DispatchRun,
        schedule: ComputeSchedule, inputs: DispatchInputs<'_>,
        boundary: &mut dyn FnMut(&mut wgpu::CommandEncoder)) -> Result<()> {
        let mut tiles = run.dispatches.iter().flat_map(|&(index, count)|
            (0..count).map(move |tile| (index, tile))).peekable();
        while tiles.peek().is_some() {
            let previous_ms = self.batch.estimated_ms;
            let count = {
                if self.queued_tiles == 0 { self.start_submission(compute, encoder)?; }
                let room = self.pacing.limit.saturating_sub(self.queued_tiles);
                let count = tiles.clone().take(room).take_while(|&(index, tile)| {
                    let dispatch = &compute.dispatches[index];
                    let kind = dispatch.tile_kinds[tile][usize::from(run.shutter)];
                    let estimate = self.estimates.get(kind).copied().flatten().filter(|_| self.timing);
                    self.batch.admit(kind, estimate)
                }).count();
                if count == 0 {
                    #[cfg(feature = "frame-profile")]
                    crate::frame_profile::count(if room == 0 { "sim_host_cut" } else { "sim_cost_cut" }, 1);
                    self.cut(encoder, compute.timestamp_period, boundary);
                    continue;
                }
                count
            };
            if schedule == ComputeSchedule::Simulation {
                let credit = self.interval_replay.get_or_insert_with(|| ReplayCredit {
                    owner: compute.replay_timing.render(), replay_ms: 0., total_ms: 0.,
                });
                credit.replay_ms += self.batch.estimated_ms - previous_ms;
            }
            if let Some(credit) = &mut self.interval_replay {
                credit.total_ms = self.batch.estimated_ms;
            }
            let mut work = tiles.by_ref().take(count).peekable();
            while let Some((index, tile)) = work.next() {
                let dispatch = &compute.dispatches[index];
                if tile == 0 {
                    match inputs {
                        DispatchInputs::Uploaded(page, step) => {
                        if let Some((offset, bytes)) = page.inputs[index] {
                            let input = &dispatch.inputs.as_ref().unwrap().0;
                            let (source, start) = match page.separate.get(&index) {
                                Some(buffer) => (buffer, 0),
                                None => (&page.buffer, page.offset(step) + offset),
                            };
                            encoder.copy_buffer_to_buffer(source, start, input, 0, bytes);
                        }
                        }
                        DispatchInputs::Sample(time) => compute.inputs(encoder, dispatch, time),
                    }
                }
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:None,timestamp_writes:None});
                let mut current = (index, tile);
                loop {
                    let (index, tile) = current;
                    let dispatch = &compute.dispatches[index];
                    pass.set_pipeline(cursor.contact_storage.pipelines.get(&index).unwrap_or(&dispatch.pipeline));
                    if dispatch.queries {compute.trace.as_ref().unwrap().bind(&mut pass);}
                    let (bind, groups) = &cursor.contact_storage.tiles.get(&index).unwrap_or(&dispatch.tiles)[tile];
                    pass.set_bind_group(if dispatch.queries {1} else {0}, bind, &[]);
                    pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                    let Some(&(next, tile)) = work.peek() else { break };
                    let needs_copy = match inputs {
                        DispatchInputs::Uploaded(page, _) => page.inputs[next].is_some(),
                        DispatchInputs::Sample(_) => matches!(compute.dispatches[next].inputs, Some((_, _, Some(_)))),
                    };
                    if tile == 0 && needs_copy { break; }
                    work.next();
                    current = (next, tile);
                }
            }
            self.queued_tiles += count;
            self.pacing.tiles = self.pacing.tiles.saturating_add(count);
            if self.batch.estimated_ms > constants::SAMPLE_GROUP_GPU_MS / 4. {
                #[cfg(feature = "frame-profile")]
                crate::frame_profile::count(if self.batch.estimated_ms.is_infinite() { "sim_unknown" } else { "sim_oversize" }, 1);
                self.cut(encoder, compute.timestamp_period, boundary);
            }
        }
        cursor.placement_revision = cursor.placement_revision.checked_add(run.placements).expect("placement revision exhausted");
        for (name, count) in &run.writes {
            let revision = cursor.publications.entry(name.clone()).or_default();
            *revision = revision.checked_add(*count).expect("geometry source revision exhausted");
        }
        Ok(())
    }
    fn cut(&mut self, encoder: &mut wgpu::CommandEncoder, period: f32,
        boundary: &mut dyn FnMut(&mut wgpu::CommandEncoder)) {
        let singleton = (self.pacing.since.is_some() && self.queued_tiles == 1).then(std::time::Instant::now);
        self.end_submission(encoder, period);
        boundary(encoder);
        self.pacing.limit = self.pacing.limit.saturating_mul(2);
        if let Some(start) = singleton {
            let ms = start.elapsed().as_secs_f64() * 1000.;
            self.pacing.launch_ms = Some(self.pacing.launch_ms.map_or(ms, |best| best.min(ms)));
        }
    }
    fn begin_advance(&mut self) {
        self.ticks = 0;
        self.queued_tiles = 0;
        self.started = std::time::Instant::now();
        self.warming_up = true;
    }
    fn tick(&mut self) -> bool {
        self.ticks+=1;
        self.ticks>=self.target
            || self.started.elapsed().as_secs_f64()*1000.>=constants::SIMULATION_RECORD_MS
    }
    fn finished(&mut self) {
        self.measured(self.started.elapsed().as_secs_f64()*1000.);
    }
    fn start_submission(&mut self, compute: &Compute, encoder: &mut wgpu::CommandEncoder) -> Result<()> {
        compute.errors.check()?;
        let Some(timer) = &mut self.timer else { return Ok(()) };
        // Consume completed samples in submission order. Wait only when all
        // slots are occupied, never allocate another device counter buffer.
        let oldest = timer.next;
        for offset in 0..REPLAY_SLOTS {
            let i = (oldest + offset) % REPLAY_SLOTS;
            let (_, cost, count) = &mut timer.slots[i];
            let mut ms = cost.value();
            if i == timer.next && let ReplayCost::Pending { serial, .. } = cost
                && let Ok(index) = serial.try_recv()
            {
                #[cfg(feature = "frame-profile")]
                let _span = crate::frame_profile::span("sim_ring_wait");
                crate::gpu_memory::wait(&compute.device, &compute.queue, &compute.errors, Some(index))?;
                ms = cost.value();
            }
            if matches!(cost, ReplayCost::Pending { .. }) { break; }
            // Failed mappings retire their sample but never accept another.
            if i == timer.next && matches!(cost, ReplayCost::Failed) {
                timer.next = (i + 1) % REPLAY_SLOTS;
            }
            if *count == 0 { continue; }
            if !self.samples[i].kinds.is_empty() {
                self.submission_ms = ms;
                self.samples[i].retire(&mut self.estimates, ms);
            }
            #[cfg(test)]
            if let Some(sample) = &mut self.tick_sample { sample.consume(i, ms); }
            *count = 0;
        }
        compute.errors.check()?;
        self.timing = timer.slots[timer.next].2 == 0 && !matches!(timer.slots[timer.next].1, ReplayCost::Failed);
        if self.timing { timer.stamp(encoder, false); } else {
            #[cfg(test)]
            if let Some(sample) = self.tick_sample.as_mut().filter(|_| self.measuring_tick) { sample.missing = true; }
        }
        Ok(())
    }

    fn end_submission(&mut self, encoder: &mut wgpu::CommandEncoder, period: f32) {
        if self.timing {
            let timer = self.timer.as_mut().unwrap();
            std::mem::swap(&mut self.samples[timer.next], &mut self.batch);
            #[cfg(test)]
            if let Some(sample) = self.tick_sample.as_mut().filter(|_| self.measuring_tick) { sample.pending[timer.next] = true; }
            timer.resolve(encoder, self.queued_tiles, period, self.interval_replay.take());
            self.timing = false;
        } else if let Some(replay) = self.interval_replay.take() {
            replay.owner.unmeasured();
        }
        #[cfg(test)]
        if self.queued_tiles > 0 && self.timer.is_none() {
            if let Some(sample) = self.tick_sample.as_mut().filter(|_| self.measuring_tick) { sample.missing = true; }
        }
        self.batch.clear();
        self.queued_tiles = 0;
    }

    fn measured(&mut self, elapsed_ms: f64) {
        let unit=elapsed_ms/f64::from(self.ticks);
        if self.warming_up {
            // The first cut also retires the view's upload/setup prologue.
            self.warming_up=false;
        } else if elapsed_ms>constants::SIMULATION_RECORD_MS {
            self.target=(f64::from(self.ticks)*constants::SIMULATION_RECORD_MS/elapsed_ms).floor().max(1.) as u32;
            self.observations.clear();
        } else {
            if self.ticks!=self.target {
                // GPU/host scheduling may cut a trial before its target.
                self.target=self.ticks;self.observations.clear();
            }
            self.observations.push(unit);
            if self.observations.len()==constants::SIMULATION_GROUP_OBSERVATIONS {
                self.observations.sort_by(f64::total_cmp);
                let unit=self.observations[self.observations.len()/2];
                self.observations.clear();
                if self.target==self.best_target || self.unit_cpu_ms.is_none_or(|best|unit<best) {
                    // Refresh the baseline rather than comparing forever against
                    // the luckiest observation from an earlier workload.
                    self.unit_cpu_ms=Some(unit);self.best_target=self.target;
                    if self.retry_after==0 {self.target=self.best_target.saturating_add(1);}
                    else {self.retry_after-=1;}
                } else {
                    self.target=self.best_target;
                    self.retry_after=constants::SIMULATION_GROUP_RETRY;
                }
            }
        }
        self.ticks=0;self.started=std::time::Instant::now();
    }

}

/// Convert a render request to a canonical tick, never rounding to output frames.
pub(crate) fn simulation_tick(sim:&v2::Simulation,time:impl Into<vork_time::Request>)->Result<u32> {
    let time=time.into().exact()?;
    let dt=sim.dt.exact();
    ensure!(dt>vork_time::exact::Rational::from_integer(0.into()),"simulation dt must be positive");
    let tick=time.sub(&vork_time::exact::Germ::point(sim.t0.exact())).scale(&dt.recip()).floor();
    if tick<0.into() {return Ok(0)}
    let tick:u32=tick.try_into().context("simulation time exceeds tick capacity")?;
    ensure!(tick<u32::MAX,"simulation time exceeds tick capacity");
    Ok(tick)
}

#[derive(Clone, PartialEq)]
pub(crate) struct SimulationShutterSample {
    pub next: vork_time::Request,
    pub elapsed: f32,
    pub duration: f32,
}

impl SimulationShutterSample {
    pub(crate) fn can_reuse(published: Option<&Self>, requested: Option<&Self>) -> bool {
        published == requested
    }
}

fn simulation_shutter_sample(
    sim: &v2::Simulation, time: &vork_time::Request,
) -> Result<Option<SimulationShutterSample>> {
    use vork_time::Request;

    let tick = simulation_tick(sim, time)?;
    let left = Request::Tick(tick, sim.t0.clone(), sim.dt.clone());
    let offset = time.exact()?.sub(&left.exact()?).numeric()?;
    // An approached left endpoint can have weight one in the preceding
    // interval. A right endpoint and pre-roll use the committed state.
    if offset <= 0. {
        return Ok(None);
    }
    let next = Request::Tick(tick + 1, sim.t0.clone(), sim.dt.clone());
    Ok(Some(SimulationShutterSample { next, elapsed: offset, duration: sim.dt.as_f64() as f32 }))
}

struct FrameRange {
    page: usize,
    offset: u64,
    bytes: u64,
    installed: Option<wgpu::Buffer>,
    before_pose: Option<wgpu::Buffer>,
}

struct AttributeColumn {
    source: String,
    count: Option<String>,
    page: usize,
    count_page: usize,
    mapping: wgpu::Buffer,
    parameters: wgpu::Buffer,
    groups: u32,
    #[cfg(test)]
    rows: Vec<[u32; 3]>,
    #[cfg(test)]
    width: u32,
}

struct Instance {
    node: usize,
    draw: usize,
    trs: [Option<AttributeBinding>; 3],
    rigid: Option<crate::rigid_publication::Pose>,
    ids: Option<AttributeBinding>,
    capacity: u32,
    count: Option<AttributeBinding>,
    indices: Vec<u32>,
}
pub(crate) struct Slot {
    pub(crate) parents: wgpu::Buffer,
    pub(crate) errors: wgpu::Buffer,
    pub(crate) error_readback: wgpu::Buffer,
    map: Option<(wgpu::ComputePipeline,wgpu::BindGroup)>,
    pipeline: wgpu::ComputePipeline,
    binds: Vec<wgpu::BindGroup>,
    groups: u32,
    width: u32,
    objects: Vec<std::ops::Range<u32>>,
    rigid_upper: Option<wgpu::Buffer>,
}
impl Compute {
    #[cfg(test)]
    pub(crate) fn inject_geometric_exhaustion(&self, r: &Renderer) {
        use vork_slang::registry::{LOOP_EXHAUSTED, LOOP_SITE_GEOMETRIC_TRACE, LOOP_SITE_WORD};
        r.queue.write_buffer(&self.diagnostics.buffer, 0, bytemuck::cast_slice(&[LOOP_EXHAUSTED, 7]));
        r.queue.write_buffer(&self.diagnostics.buffer, u64::from(LOOP_SITE_WORD) * 4, bytemuck::bytes_of(&LOOP_SITE_GEOMETRIC_TRACE));
    }

    pub(crate) fn has_trace_snapshot(&self) -> bool { self.trace.is_some() }

    #[cfg(test)]
    pub(crate) fn test_install(r:&Renderer,source:&v2::Scene,base:&std::path::Path,attributes:Option<&ProgramBuffers>,sources:&[Option<&v2::Node>],roots:&[install::MeshRoot],draws:&[install::Draw],rate:vork_time::Time,duration:impl Into<vork_time::Clock>)->Result<Option<Self>> {
        let prepared=prepare(r,source,base,attributes,sources)?;
        Self::install(r,source,base,attributes,&prepared,None,sources,roots,draws,rate,duration,None,None,None,&[],&Default::default())
    }
    pub(crate) fn install(
        r: &Renderer,
        source: &v2::Scene,
        base: &std::path::Path,
        attributes: Option<&ProgramBuffers>,
        prepared: &Prepared,
        query_scene: Option<crate::compute_trace::Scene<'_>>,
        sources: &[Option<&v2::Node>],
        roots: &[install::MeshRoot],
        draws: &[install::Draw],
        rate: vork_time::Time,
        duration: impl Into<vork_time::Clock>,
        geometry_inputs: Option<crate::geometry_sampling::Inputs>,
        takes: Option<crate::take_playback::Takes>,
        mut sample: Option<&mut InputSampler<'_>>,
        material_buffers: &[(String, u32)],
        opened: &crate::footage::Opened,
    ) -> Result<Option<Self>> {
        if !source.programs.values().any(|p| p.is_compute()) && !draws.iter().any(|draw|draw.computed) && takes.is_none() {
            return Ok(None);
        }
        let fps=rate.as_f32();
        let attributes = attributes.context("compute requires named buffers")?;
        let limits = r.device.limits();
        let growth_limit = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let arenas=source.simulation.iter().flat_map(|sim| &sim.repeats)
            .filter_map(|r|r.grow.as_ref()).map(|spec|contacts::Arena::new(spec,attributes,growth_limit,source,r.device.features().contains(wgpu::Features::SHADER_FLOAT32_ATOMIC)))
            .collect::<Result<Vec<_>>>()?;
        let contact_pages:BTreeSet<_>=arenas.iter().flat_map(contacts::Arena::pages).collect();
        let mut pages = attributes.storage.clone();
        let global_programs = global_solver_consumers(source, sources);
        let positions = source.geometry.values()
            .filter(|g| matches!(g.topology, v2::Topology::Triangles | v2::Topology::Curves))
            .filter_map(|g| g.attributes.get("POSITION").cloned()).collect();
        let position_programs = sampled_position_programs(source, positions);
        let recorded = source.take_destinations();
        let mut geometry_scopes = Vec::new();
        let mut copy = r.device.create_command_encoder(&Default::default());
        for draw in draws.iter().filter(|draw| draw.computed) {
            let root = &roots[draw.object as usize];
            if let Some(scope) = geometry_scopes.iter_mut().find(|scope: &&mut GeometryScope|
                scope.node == root.node && scope.instance == root.instance_index) {
                scope.objects.insert(draw.object);
                continue;
            }
            let Some(v2::Node { kind: v2::NodeKind::Mesh { geometry, .. }, .. }) = sources[root.node] else { continue; };
            let geometry_name = geometry.clone();
            let geometry = &source.geometry[&geometry_name];
            let names: BTreeSet<String> = geometry.buffer_dependencies().cloned().collect();
            let (programs, state) = geometry_solver_dependencies(source, names.clone());
            if !programs.is_empty() && programs.is_subset(&global_programs) {
                // Keep the geometry view, but alias its geometry-independent named
                // state and schedule the connected programs only once globally.
                geometry_scopes.push(GeometryScope {objects:BTreeSet::from([draw.object]),node:root.node,
                    instance:root.instance_index,geometry:geometry_name,programs:BTreeSet::new(),outputs:names,
                    buffers:ProgramBuffers {storage:attributes.storage.clone(),bindings:attributes.bindings.clone(),initial_identity:attributes.initial_identity.clone()},
                    pages:(0..attributes.storage.len()).collect()});
                continue;
            }
            let (buffers, scope_pages) = private_geometry_buffers(r, attributes, &state, &names, recorded, &mut pages, &mut copy)?;
            geometry_scopes.push(GeometryScope { objects: BTreeSet::from([draw.object]), node: root.node,
                instance: root.instance_index, geometry: geometry_name, programs, outputs:names, buffers, pages: scope_pages });
        }
        if !geometry_scopes.is_empty() { crate::command_finish::Segments::submit(&r.queue, copy); }
        let mut initial = Vec::new();
        let mut previous = Vec::new();
        let mut encoder = r.device.create_command_encoder(&Default::default());
        for (index, page) in pages.iter().enumerate() {
            let buffer = crate::gpu_memory::buffer(
                &r.device,
                &wgpu::BufferDescriptor {
                    label: Some("compute initial page"),
                    size: page.size(),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                },
            );
            encoder.copy_buffer_to_buffer(page, 0, &buffer, 0, page.size());
            initial.push(buffer);
            if index < attributes.storage.len() { previous.push(crate::gpu_memory::buffer(
                &r.device,
                &wgpu::BufferDescriptor {
                    label: Some("requested previous placement pose"),
                    size: page.size(),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                        | if cfg!(test) { wgpu::BufferUsages::COPY_SRC } else { wgpu::BufferUsages::empty() },
                    mapped_at_creation: false,
                },
            )); }
        }
        let mut previous_state = PreviousState::default();
        let mut dispatches = Vec::new();
        let mut endpoint_readers = BTreeSet::new();
        let mut kinds = std::collections::HashMap::new();
        let mut identity = blake3::Hasher::new();
        identity.update(&serde_json::to_vec(&source.simulation)?);
        let materials: std::collections::BTreeMap<_, _> = source.materials.iter()
            .filter(|(_, material)| source.programs.get(&material.program)
                .is_some_and(|p| p.schedule == Some(ComputeSchedule::Simulation))).collect();
        identity.update(&serde_json::to_vec(&materials)?);
        if let Some(sim) = &source.simulation {
            // Use decoded initial bytes, not reopened files or unrelated render inputs.
            for (name, digest) in &attributes.initial_identity {
                if source.is_simulation_state(name) { continue; }
                identity.update(name.as_bytes());
                serde_json::to_writer(&mut identity, &source.buffers[name])?;
                identity.update(digest.as_bytes());
            }
            for name in &sim.state {
                identity.update(name.as_bytes());
                identity.update(attributes.initial_identity[name].as_bytes());
            }
            if !crate::geometry_reference::names(source).is_empty() {
                if let Some(colliders) = crate::geometry_reference::lineage(source) {
                    identity.update(colliders.as_bytes());
                }
                if let Some(table) = geometry_inputs.as_ref().and_then(|inputs| inputs.reference.as_ref()) {
                    table.identity(&mut identity);
                }
            }
        }

        let tick = init(
            &r.device,
            "compute tick",
            &[0; 16],
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let mut placement_sources = BTreeSet::new();
        // Named frame consumers bind instance columns, dense grids, and
        // implicit status. Object-local gathers add their own mesh outputs.
        let mut frame_readers: BTreeSet<_> = source.buffers.iter().filter(|(_, buffer)| buffer.dims.is_some())
            .map(|(name, _)| name.clone()).collect();
        frame_readers.extend(source.geometry.values().filter(|g| matches!(g.topology, v2::Topology::Implicit))
            .filter_map(|g| g.status.as_ref().map(|status| status.buffer.clone())));
        // Reuse the installed draw sources; no second scene-tree walk or capacity registry.
        for node in sources.iter().flatten() {
            if let v2::NodeKind::Mesh { instances: Some(inst), .. } = &node.kind {
                for key in ["TRANSLATION", "ROTATION", "SCALE"] {
                    if let Some(name) = inst.attributes.get(key) { placement_sources.insert(name.clone()); }
                }
                placement_sources.extend(inst.count.iter().chain(inst.ids.iter()).cloned());
                frame_readers.extend(inst.attributes.values().chain(inst.count.iter()).chain(inst.ids.iter()).cloned());
            }
        }
        let filters:Vec<_>=prepared.values().flat_map(|p|p.artifact.queries.iter().copied()).collect();
        let diagnostics = crate::compute_trace::Diagnostics::new(r);
        let trace=if filters.is_empty() {None} else {Some(crate::compute_trace::Queries::new(r,&diagnostics.buffer,&filters,source,query_scene.context("compute trace requires an installed geometry snapshot")?,roots,draws)?)};
        if let Some(trace)=&trace {identity.update(trace.identity.as_bytes());}
        // Global named readers retain their original namespace. Geometry
        // consumers bind only their object's dependency slice.
        let mut programs = Vec::new();
        for (name, material, program) in source.compute_materials() {
            if global_programs.contains(name) || !geometry_scopes.iter().any(|scope| scope.programs.contains(name)) {
                programs.push((name, material, program, attributes, None));
            }
            programs.extend(geometry_scopes.iter().enumerate().filter(|(_, scope)| scope.programs.contains(name))
                .map(|(index, scope)| (name, material, program, &scope.buffers, Some(index))));
        }
        let global_predecessors: BTreeSet<_> = prepared.keys().filter_map(|(name, shape)|
            shape.as_ref().filter(|_| prepared.contains_key(&(name.clone(), None)))
                .map(|shape| (name.clone(), shape.clone()))).collect();
        programs.sort_by_key(|(_, material, _, _, _)| &material.program);
        // Rigid kernels with explicit bindings can build their pipelines before
        // buffer installation. Each worker uses the ordinary driver cache.
        let mut fixed = std::collections::BTreeMap::new();
        for &(name, _, program, _, scope) in &programs {
            if scope.is_some() || !program.bundled_compute.as_deref().is_some_and(|p| p.starts_with("sim/rigid_")) {
                continue;
            }
            let unit = &prepared[&(name.clone(), None)];
            if unit.implicit.is_empty() && unit.artifact.queries.is_empty() {
                // Layout and scalar values live in each dispatch's bindings.
                // Equal shader text and binding types can share the driver pipeline.
                let (shader, types, _) = unit.dispatch_shader()?;
                if types.iter().filter(|(_, ty)| ty.is_some()).count() > storage_budget(r, unit.uniform_layout) as usize {
                    continue; // Installation reports the pass and its complete layout below.
                }
                fixed.entry((shader, types)).or_insert_with(Vec::new).push(name);
            }
        }
        let fixed: Vec<_> = fixed.into_iter().collect();
        let mut fixed_pipelines = std::collections::HashMap::new();
        for (aliases, pipeline) in programs::parallel_map(&fixed, |((shader, types), aliases)| {
            Ok((aliases.clone(), pipeline_layout_explicit(r, shader, aliases[0], types, "vork_entry")))
        })? {
            for name in aliases {
                fixed_pipelines.insert(name.clone(), pipeline.clone());
            }
        }
        let mut sim_receipts = Vec::new();
        let smoke_projects: BTreeSet<_> = source.simulation.iter().flat_map(|sim| &sim.solvers)
            .filter(|record| record.library == "sim/smoke")
            .filter_map(|record| record.options.get("name").and_then(serde_json::Value::as_str))
            .map(|name| format!("{name}_project"))
            .collect();
        let controls: BTreeSet<_> = source.simulation.iter().flat_map(|sim| &sim.repeats)
            .filter_map(|block| block.substeps.as_deref()).collect();
        let mut control_words = BTreeMap::<String,BTreeSet<(usize,u64,u64)>>::new();
        let mut stop_words = BTreeMap::<_, BTreeSet<_>>::new();
        for (name, material, program, attributes, scope_index) in programs {
            let receipt = if let Some(role) = program.sim_callback {
                Some(sim_status::Kind::Callback(role))
            } else if program.bundled_compute.as_deref() == Some("sim/rigid_clock")
                && matches!(material.inputs.get("operation"), Some(v2::Input::Number(v)) if *v == 2.) {
                Some(sim_status::Kind::Rigid)
            } else if smoke_projects.contains(name)
                && material.inputs.contains_key(vork_std::sim::OPEN_FLOOR_STATUS) {
                Some(sim_status::Kind::SmokeOpenFloor)
            } else {
                None
            };
            if let Some(kind) = receipt {
                sim_receipts.push(sim_status::Receipt::new(source,attributes,name,material,program,kind)?);
            }
            let threads = program
                .dispatch
                .context("compute dispatch required")?
                .threads();
            let groups = [
                threads[0].div_ceil(constants::PROGRAM_WORKGROUP),
                threads[1],
                threads[2],
            ];
            let tiles = dispatch_tiles(
                groups,
                r.device.limits().max_compute_workgroups_per_dimension,
            );
            let scope = scope_index.map(|index| &geometry_scopes[index]);
            let prepared=prepared.get(&(name.clone(),scope.map(|scope|scope.geometry.clone())))
                .with_context(||format!("compute {name}: missing prepared geometry context"))?;
            let artifact=&prepared.artifact;
            for (_, name) in material.buffer_inputs().filter(|(_, name)| controls.contains(name.as_str())) {
                let binding = &attributes.bindings[name];
                ensure!(binding.spans.len()==1 && binding.spans[0].count==3,"substep control {name} must be contiguous");
                let span=&binding.spans[0];
                let page=scope.map_or(span.page as usize,|scope|scope.pages[span.page as usize]);
                control_words.entry(name.to_owned()).or_default().insert((page,u64::from(span.offset)*4,12));
            }
            if let Some(buffer) = &prepared.stop_buffer {
                let span = &attributes.bindings[buffer].spans[0];
                let page = scope.map_or(span.page as usize, |scope| scope.pages[span.page as usize]);
                stop_words.entry((material.program.as_str(), buffer.as_str())).or_default()
                    .insert((page, u64::from(span.offset) * 4, 4));
            }
            let used=&prepared.used;
            let geometry_object = scope.and_then(|scope| scope.objects.first()).or_else(|| {
                geometry_scopes.iter().find(|scope| scope.programs.is_empty()
                    && global_predecessors.contains(&(name.clone(), scope.geometry.clone())))
                    .and_then(|scope|scope.objects.first())
            });
            let implicit=&prepared.implicit;
            let input_binding=prepared.input_binding;
            if program.schedule == Some(ComputeSchedule::Simulation) {
                identity.update(prepared.lineage.as_bytes());
                serde_json::to_writer(&mut identity, program)?;
                identity.update(bytemuck::cast_slice(&threads));
                identity.update(&serde_json::to_vec(&material.buffer_inputs().collect::<Vec<_>>())?);
                // Bind retained simulation to the compiled code and reflected
                // defaults, never to dependency bytes reopened after compilation.
                serde_json::to_writer(&mut identity, &artifact.inputs)?;
            }
            if !artifact.warnings.trim().is_empty() {
                crate::warnings::diagnostic(&vork_slang::compute_diagnostic(artifact.warnings.trim(), &prepared.origin));
            }
            let layout_usage=if prepared.uniform_layout {wgpu::BufferUsages::UNIFORM} else {wgpu::BufferUsages::STORAGE};
            let layout_buffer=init(&r.device,"compute binding layout",bytemuck::cast_slice(&prepared.layout),layout_usage);
            let (shader, types, active) = prepared.dispatch_shader()?;
            let reads_geometry = |sample| implicit.iter().any(|entry|
                matches!(entry.input, GeometryInput::Reference(phase) if phase == sample)
                    && active.contains(&entry.binding));
            let reads_endpoint = reads_geometry(tick_order::Sample::End);
            if reads_endpoint {
                // The table is sampled once per dispatch. A second phase requires a separate pass.
                ensure!(!reads_geometry(tick_order::Sample::Start),
                    "compute {name}: split ordinary and tick-end geometry reads into separate passes");
                endpoint_readers.insert(material.program.clone());
            }
            let has_inputs = !artifact.inputs.fields.is_empty();
            let mut implicit_buffers = Vec::new();
            for binding in implicit.iter().filter(|binding| active.contains(&binding.binding)) {
                let buffer = match binding.input {
                    GeometryInput::Predecessor(page) => geometry_object
                        .and_then(|object| geometry_inputs.as_ref().and_then(|inputs| inputs.page(*object,page)))
                        .unwrap_or(&initial[page as usize]).clone(),
                    GeometryInput::Reference(_) => geometry_inputs.as_ref().and_then(|inputs|inputs.reference.as_ref()).context("geometry reference table was not installed")?.buffer.clone(),
                    GeometryInput::Previous(local_page) => {
                        let page = scope.map_or(local_page as usize, |scope| scope.pages[local_page as usize]);
                        let snapshot = previous_state.bind(r, &pages, page).clone();
                        let schedule = program.schedule.context("compute schedule required")?;
                        for (column,name) in material.buffer_inputs().map(|(_, name)| name).enumerate() {
                            if !artifact.previous_columns.contains(&(column as u32)) { continue; }
                            let layout = &attributes.bindings[name];
                            for span in layout.spans.iter().filter(|span| span.page == local_page) {
                                let range = (schedule, page, u64::from(span.offset)*4, u64::from(span.count)*u64::from(layout.width)*4);
                                if !previous_state.ranges.contains(&range) { previous_state.ranges.push(range); }
                            }
                        }
                        snapshot
                    }
                };
                implicit_buffers.push((binding.binding, buffer));
            }
            let storage_limit=storage_budget(r, prepared.uniform_layout);
            let storage_bindings = types.iter().filter(|(_, ty)| ty.is_some()).count() + query_storage_bindings(prepared);
            if storage_bindings > storage_limit as usize {
                let previous = implicit.iter().filter_map(|b| match b.input {
                    GeometryInput::Previous(page) if active.contains(&b.binding) => Some(&attributes.storage[page as usize]),
                    _ => None,
                });
                let bytes = used.iter().map(|p| &attributes.storage[*p as usize]).chain(previous).map(wgpu::Buffer::size).sum();
                let classes = arenas.iter().map(|arena| arena.used_classes(used)).sum();
                return Err(grow_stage_error(name, storage_bindings, storage_limit as usize, bytes,
                    limits.max_storage_buffer_binding_size, classes));
            }
            let query_program=!artifact.queries.is_empty();
            let group=if query_program {1} else {0};
            let pipeline=if query_program {trace.as_ref().unwrap().pipeline(&r.device, &r.compiler, &r.disk_cache, prepared, &prepared.native_header, &types,
                (program.schedule == Some(ComputeSchedule::Simulation)).then_some(&mut identity))?}
                else if let Some(pipeline) = fixed_pipelines.remove(name) {pipeline}
                else {pipeline_layout_explicit(r,&shader,name,&types,"vork_entry")};
            {
                let mut values = material.inputs.iter().filter(|(key, value)| !matches!(value, v2::Input::Buffer(_))
                    && !(program.bundled_compute.as_deref() == Some("sim/rigid_sample_collider")
                        && key.starts_with("collider_") && matches!(value, v2::Input::Geometry(_))))
                    .map(|(key, value)| Ok((key.clone(), serde_json::to_value(value)?)))
                    .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
                let replay = vork_scene::libraries::simulation::replay(program.bundled_compute.as_deref());
                // Supply replay-owned inputs through the regular packer, including its presence mask.
                for field in replay.clock.map(|(frame, _)| frame).into_iter()
                    .chain(replay.pose.map(|pose| pose.reset)) {
                    values.insert(field.to_owned(), serde_json::Value::from(0));
                }
                let mut words = artifact.inputs.pack(&values, |name,value| {
                    ensure!(artifact.inputs.fields.iter().any(|field|field.name==name && field.ty==vork_slang::Type::Geometry),"compute input {name}: use a numeric input or a Geometry handle");
                    let target=value.get("geometry").and_then(serde_json::Value::as_str).with_context(||format!("compute input {name}: Geometry requires {{geometry: mesh-node-name}}"))?;
                    crate::geometry_reference::handle(source,target)
                })?;
                let offset = |name: &str| artifact.inputs.fields.iter().find(|field| field.name == name)
                    .map(|field| field.offset).with_context(|| format!("missing replay input {name}"));
                let display_frame = replay.clock.map(|(frame, _)| offset(frame)).transpose()?;
                let collider_pose = replay.pose.map(|pose| -> Result<_> {
                    let Some(v2::Input::Geometry(binding)) = material.inputs.get(pose.geometry) else {
                        anyhow::bail!("missing collider geometry input {}", pose.geometry);
                    };
                    Ok((geometry_inputs.as_ref().context("missing collider sampling plan")?
                        .collider_nodes(&binding.geometry)?, offset(pose.reset)?))
                }).transpose()?;
                let animation = programs::InputAnimation::new_in(source, base, name, &artifact.inputs, &mut words, opened)?;
                if program.schedule == Some(ComputeSchedule::Simulation) {
                    if let Some(animation) = &animation { identity.update(animation.identity().as_bytes()); }
                }
                let input = has_inputs.then(|| {
                    init(
                        &r.device,
                        "compute inputs",
                        bytemuck::cast_slice(&words),
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    )
                });
                let mut rebind = if scope_index.is_none() {
                    contacts::DispatchBindings::new(r, prepared, material, source, attributes, &contact_pages, &types)?
                } else {
                    None
                };
                let mut bindings = Vec::new();
                let mut tile_kinds = Vec::new();
                let samples_position = position_programs.contains(name);
                // Two installations of one pipeline can rebind to different
                // arena extents in the same generation.
                let storage_binding = rebind.is_some().then_some(dispatches.len());
                for &(groups, mut offset) in &tiles {
                    // Y and Z dispatch exactly. Only X rounds up to the workgroup size.
                    offset[3] = threads[0] - offset[0];
                    let active_x = offset[3].min(groups[0].saturating_mul(constants::PROGRAM_WORKGROUP));
                    let next = kinds.len();
                    let kind = TileKind { pipeline: pipeline.clone(), threads, groups, active_x,
                        storage_binding, shutter: false };
                    let nominal = *kinds.entry(kind.clone()).or_insert(next);
                    // Fractional inputs can take a different path in the same kernel.
                    let shutter = if samples_position && program.schedule == Some(ComputeSchedule::Frame) {
                        let next = kinds.len();
                        *kinds.entry(TileKind { shutter: true, ..kind }).or_insert(next)
                    } else { nominal };
                    tile_kinds.push([nominal, shutter]);
                    let offset = init(
                        &r.device,
                        "compute dispatch offset",
                        bytemuck::cast_slice(&offset),
                        wgpu::BufferUsages::UNIFORM,
                    );
                    let mut entries = vec![
                        entry(0, tick.as_entire_binding()),
                        entry(1, offset.as_entire_binding()),
                        entry(2, layout_buffer.as_entire_binding()),
                    ];
                    if active.contains(&(input_binding+1)) {entries.push(entry(input_binding+1,diagnostics.buffer.as_entire_binding()));}
                    for (i, page) in used.iter().enumerate() {
                        entries.push(entry(
                            i as u32 + 4,
                            attributes.storage[*page as usize].as_entire_binding(),
                        ));
                    }
                    if has_inputs {
                        entries.push(entry(
                            input_binding,
                            input.as_ref().unwrap().as_entire_binding(),
                        ));
                    }
                    for (binding, buffer) in &implicit_buffers { entries.push(entry(*binding, buffer.as_entire_binding())); }
                    if let Some(recipe) = &mut rebind {
                        recipe.retain_tile(&entries);
                    }
                    let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(name),
                        layout: &pipeline.get_bind_group_layout(group),
                        entries: &entries,
                    });
                    bindings.push((bind, groups));
                }
                let writes: Vec<_> = material.buffer_inputs().map(|(_, b)| b)
                    .filter(|name| source.compute_binding_writable(&material.program, name)).cloned().collect();
                dispatches.push(Dispatch {
                    tile_kinds,
                    rebind,
                    scope: scope_index,
                    samples_position,
                    collider_pose,
                    display_frame,
                    endpoint_inputs: reads_endpoint || replay.sample != tick_order::Sample::Start,
                    queries:query_program,
                    name: material.program.clone(),
                    storage_writes: prepared.storage_writes(source, material),
                    writes_placement: writes.iter().any(|name| placement_sources.contains(name)),
                    writes,
                    pipeline: pipeline.clone(),
                    tiles: bindings,
                    schedule: program.schedule.context("compute schedule required")?,
                    inputs: input.map(|input| (input, words, animation)),
                });
            }
        }
        let mut instances = Vec::new();
        let rigid_groups = crate::rigid_publication::groups(source);
        let mut rigid_upper = crate::rigid_publication::Upper::new();
        let mut rigid_poses = BTreeMap::new();
        for (i, draw) in draws.iter().enumerate() {
            let root = &roots[draw.object as usize];
            if let Some(node @ ::vork_scene::v2::Node {
                kind:
                    ::vork_scene::v2::NodeKind::Mesh {
                        instances: Some(inst),
                        ..
                    },
                ..
            }) = sources[root.node]
            {
                if places_instances(source, node) {
                    let binding = |column: Option<&String>| -> Result<Option<AttributeBinding>> {
                        column.map(|name| attributes.bindings.get(name).cloned()
                            .context("compute instance column must be a retained binding")).transpose()
                    };
                    let trs = [binding(inst.attributes.get("TRANSLATION"))?,binding(inst.attributes.get("ROTATION"))?,binding(inst.attributes.get("SCALE"))?];
                    let capacity = inst.ids.iter().chain(inst.attributes.values()).next().and_then(|name| attributes.bindings.get(name))
                        .context("instance columns require a retained binding")?.count;
                    let count = inst
                        .count
                        .as_ref()
                        .map(|b| {
                            attributes
                                .bindings
                                .get(b)
                                .cloned()
                                .context("instance count must be a compute binding")
                        })
                        .transpose()?;
                    ensure!(
                        count.as_ref().is_none_or(|b| b.count == 1 && b.width == 1),
                        "instance count requires exactly one u32"
                    );
                    let rigid = rigid_poses.entry(root.node).or_insert_with(|| {
                        if inst.take.is_some() {
                            return Some(rigid_upper.add_archive(root.node, &attributes.bindings[&inst.attributes["POSITION"]]));
                        }
                        inst.attributes.get("TRANSLATION").and_then(|name| rigid_groups.get(name))
                            .filter(|group| inst.attributes.get("ROTATION") == Some(&group.rotation)
                                && inst.attributes.get("POSITION") == Some(&group.centre)
                                && inst.attributes.get("turn") == Some(&group.turn))
                            .and_then(|group| rigid_upper.add(group, attributes))
                    }).clone();
                    instances.push(Instance {
                        rigid,
                        node: root.node,
                        draw: i,
                        trs,
                        ids: binding(inst.ids.as_ref())?,
                        capacity,
                        count,
                        indices: draw
                            .instances
                            .clone()
                            .map(|object| {
                                roots[object as usize]
                                    .instance_index
                                    .expect("compute instance index")
                            })
                            .collect(),
                    });
                }
            }
        }
        // Only TRS and membership participate in the object bridge. In
        // particular a cloth/particle solver's unrelated dense scratch must
        // not be copied for every shutter sample's historical placement.
        let mut placement_ranges: Vec<_> = instances.iter()
            .flat_map(|instance| instance.trs.iter().flatten().chain(instance.count.iter()).chain(instance.ids.iter()))
            .flat_map(|binding| binding.spans.iter().map(move |span|
                (span.page as usize, u64::from(span.offset)*4,
                 u64::from(span.count)*u64::from(binding.width)*4)))
            .collect();
        placement_ranges.sort_unstable();
        placement_ranges.dedup();
        let count=if dispatches.iter().any(|d|d.schedule==ComputeSchedule::Frame) {
            (duration.into().exact()*vork_time::exact::decimal(&rate.to_string())?).ceil().to_integer()
        }else{1.into()};
        let frames:u32=count.try_into().context("compute frame grid exceeds u32 capacity")?;
        ensure!(frames>0,"compute frame grid must be nonempty");
        // Geometry adds immutable retained columns to these pages. Only producer-
        // owned ranges reset and publish on seeks; sharing a page is not a write.
        let frame_sources: Vec<String> = dispatches.iter()
            .filter(|d| d.schedule == ComputeSchedule::Frame)
            .flat_map(|d| d.writes.iter().cloned()).collect::<BTreeSet<_>>().into_iter().collect();
        let posed_sources: BTreeSet<_> = dispatches.iter()
            .filter(|d| d.samples_position && d.schedule == ComputeSchedule::Frame)
            .flat_map(|d| &d.writes).collect();
        let mut simulation_ranges = Vec::new();
        let mut exposure_ranges: BTreeMap<_, _> = rigid_upper.receipt_ranges()
            .map(|range| (range, (false, true))).collect();
        let install_sources: BTreeSet<_> = dispatches.iter().filter(|d| d.schedule == ComputeSchedule::Install)
            .flat_map(|d| &d.writes).collect();
        let mut frame_ranges = std::collections::BTreeMap::<_, (bool, bool)>::new();
        // A surface copies from the unique private producer when there is one.
        // Resolve ownership once. The copy and its exposure reader are built from
        // the same physical span, for both intermediate state and mesh outputs.
        let surface_bindings: std::collections::BTreeMap<_, _> = material_buffers.iter().map(|(name, address)| {
            let mut owners = geometry_scopes.iter().enumerate().filter(|(_, scope)|
                !scope.programs.is_empty() && scope.buffers.bindings.contains_key(name));
            let owner = owners.next().filter(|_| owners.next().is_none()).map(|(index, _)| index);
            (name.as_str(), (owner, *address))
        }).collect();
        let mut public_buffers:BTreeSet<&String>=source.geometry.values().flat_map(v2::Geometry::buffer_dependencies).collect();
        for node in sources.iter().flatten() {
            if let v2::NodeKind::Mesh{instances:Some(instances),..}=&node.kind {
                public_buffers.extend(instances.attributes.values().chain(instances.ids.iter()).chain(instances.count.iter()));
            }
        }
        // Only the recorded solver can invoke these kernels. The clock initializes
        // these columns before their first use on every attempt; ask admits the
        // same set as unreadable (Scene::rigid_attempt_scratch).
        let rigid_scratch = source.rigid_attempt_scratch()?;
        let tick_writes: BTreeSet<_> = source.simulation.iter().flat_map(|sim| dispatches.iter().filter(|d| sim.steps.contains(&d.name)))
            .flat_map(|d| d.storage_writes.iter().map(move |name| (d.scope, name))).collect();
        let init_writes: BTreeSet<_> = source.simulation.iter()
            .flat_map(|sim| dispatches.iter().filter(|d| sim.init.contains(&d.name)))
            .flat_map(|d| d.storage_writes.iter().map(move |name| (d.scope, name))).collect();
        let init_can_grow = arenas.iter().any(|arena| init_writes.contains(&(None, &arena.name)));
        // Growth counters are fixed simulation state. Frame programs cannot
        // write them. A take or a possible tick store defeats this proof.
        let immutable_tick_demands = arenas.iter().all(|a|
            !tick_writes.contains(&(None, &a.name)) && !source.take_destinations().contains(&a.name));
        let mut init_ranges = BTreeSet::new();
        let mut snapshot_columns = Vec::new();
        // These columns can be read from playback, but replay checkpoints
        // must never save or restore them.
        let recorded_state_columns = source.simulation.iter().flat_map(|sim| &sim.state)
            .filter(|name| takes.as_ref().is_some_and(|takes| takes.has_destination(name))
                && !source.is_volume_take_destination(name))
            .map(|name| snapshot::Column::new(None, name, source.buffers[name].element_type,
                source.buffers[name].dims, &attributes.bindings[name], None, false))
            .collect();
        let mut transaction_ranges = Vec::new();
        let mut published_contact_ranges=Vec::new();
        let mut material_buffer_copies = Vec::new();
        let global_pages = attributes.storage.len();
        for (scope_index, attributes, scope) in std::iter::once((None, attributes, None))
            .chain(geometry_scopes.iter().enumerate().map(|(index, scope)| (Some(index), &scope.buffers, Some(scope)))) {
            for (name, binding) in &attributes.bindings {
                let material = surface_bindings.get(name.as_str()).filter(|(owner, _)| *owner == scope_index);
                let simulated = source.simulation.as_ref().is_some_and(|s| s.state.contains(name));
                let recorded = recorded.contains(name);
                let varies = recorded || simulated || frame_sources.contains(name);
                if !varies && material.is_none() { continue; }
                // Aliased geometry scopes and shared geometry bindings reference global
                // pages already recorded under scope None. Snapshot only pages owned by
                // this scope so resident and disk checkpoints pack each state span once.
                let owns_pages = scope.is_none_or(|scope| {
                    !binding.spans.is_empty()
                        && binding.spans.iter().all(|span| scope.pages[span.page as usize] >= global_pages)
                });
                if owns_pages && simulated && !recorded && !rigid_scratch.contains(name.as_str()) {
                    let pages = scope.map(|scope| scope.pages.as_slice());
                    let mut add = |previous| snapshot_columns.push(snapshot::Column::new(scope_index, name,
                        source.buffers[name].element_type, source.buffers[name].dims, binding, pages, previous));
                    add(false);
                    if binding.spans.iter().any(|span| previous_state.ranges.iter().any(|&(_, page, offset, _)|
                        page == pages.map_or(span.page as usize, |ids| ids[span.page as usize]) && offset == u64::from(span.offset) * 4)) {
                        add(true);
                    }
                }
                for span in &binding.spans {
                    let page = scope.map_or(span.page as usize, |scope| scope.pages[span.page as usize]);
                    let range = (page, u64::from(span.offset) * 4, u64::from(span.count) * u64::from(binding.width) * 4);
                    if scope_index.is_none() && contact_pages.contains(&page)
                        && (public_buffers.contains(name) || material.is_some()) {
                        published_contact_ranges.push(range);
                    }
                    if let Some((_, address)) = material {
                        material_buffer_copies.push(install::MaterialBufferCopy {
                            name: name.clone(), source: pages[page].clone(), source_bytes: range.1,
                            destination_bytes: 4 * (u64::from(*address) + u64::from(span.first) * u64::from(binding.width)),
                            size_bytes: range.2,
                        });
                    }
                    if !varies || rigid_scratch.contains(name.as_str()) { continue; }
                    let geometry = scope.is_some_and(|scope| scope.outputs.contains(name));
                    let frame = material.is_some() || (frame_readers.contains(name) && (scope.is_none() || geometry));
                    if geometry || frame {
                        let readers = exposure_ranges.entry(range).or_default();
                        readers.0 |= geometry;
                        readers.1 |= frame;
                    }
                    // Recorded columns select their own samples on replay. Only
                    // solver-owned ranges are reset from seeds and checkpoints.
                    if recorded { continue; }
                    if simulated {
                        simulation_ranges.push(range);
                        if tick_writes.contains(&(scope_index, name)) { transaction_ranges.push(range); }
                        if init_can_grow && init_writes.contains(&(scope_index, name)) { init_ranges.insert(range); }
                    } else {
                        let flags = frame_ranges.entry(range).or_default();
                        flags.0 |= install_sources.contains(name);
                        flags.1 |= posed_sources.contains(name);
                    }
                }
            }
        }
        simulation_ranges.sort_unstable();
        simulation_ranges.dedup();
        transaction_ranges.sort_unstable();
        transaction_ranges.dedup();
        let transaction_ranges = transaction_ranges.into_iter().fold(
            Vec::<(usize, u64, u64)>::new(), |mut ranges, (page, offset, size)| {
                if let Some(last) = ranges.last_mut().filter(|last| !contact_pages.contains(&page) && last.0 == page && last.1 + last.2 == offset) {
                    last.2 += size;
                } else {
                    ranges.push((page, offset, size));
                }
                ranges
            });
        // Only overlapping install and frame outputs need a replay seed. Each
        // seed fits the same binding limit as the source span it snapshots.
        let frame_ranges = frame_ranges.into_iter().map(|((page, offset, bytes), (written_at_install, sampled))| {
            let installed = written_at_install.then(|| crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
                label: Some("installed frame replay seed"), size: bytes,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
            }));
            let before_pose = sampled.then(|| crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
                label: Some("geometry frame input state"), size: bytes,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
            }));
            FrameRange { page, offset, bytes, installed, before_pose }
        }).collect();
        // Static placement columns already have their correct values in the
        // working pages, even when the requested previous key differs.
        let exposure_placement_ranges = placement_ranges.iter()
            .filter(|range| exposure_ranges.contains_key(range)).copied().collect();
        let mut exposure_pages: Vec<ExposurePage> = Vec::new();
        for ((page, offset, size), (geometry, frame)) in exposure_ranges {
            if exposure_pages.last().is_none_or(|p| p.page != page) {
                exposure_pages.push(ExposurePage { page, bytes: 0, ranges: Vec::new() });
            }
            let packed = exposure_pages.last_mut().unwrap();
            packed.ranges.push(ExposureRange { offset, packed: packed.bytes, size, geometry, frame });
            packed.bytes += size;
        }
        let mut tick_runs = Vec::new();
        if let Some(sim) = &source.simulation {
            let endpoint = |name: &str| {
                if endpoint_readers.contains(name) {
                    tick_order::Sample::End
                } else {
                    vork_scene::libraries::simulation::replay(source.programs[name].bundled_compute.as_deref()).sample
                }
            };
            let mut reservations = std::collections::BTreeMap::new();
            for (_, material, program) in source.compute_materials() {
                let name = &material.program;
                if sim.steps.contains(name) && program.bundled_compute.as_deref() == Some("sim/sparse_reserve_rows") {
                    ensure!(program.dispatch.is_some_and(|d| d.threads() == [64, 1, 1]),
                        "row reservation requires a single 64-thread group");
                    let (_, count) = material.buffer_inputs().find(|(input, _)| *input == "required")
                        .context("row reservation requires a demand buffer")?;
                    let arena = arenas.iter().position(|arena| &arena.name == count)
                        .context("row reservation requires a matching grow declaration")?;
                    let arenas = reservations.entry(name.as_str()).or_insert_with(Vec::new);
                    if !arenas.contains(&arena) { arenas.push(arena); }
                }
            }
            for (runs, until) in tick_order::plan(&sim.steps, &sim.repeats, endpoint, |name| reservations.get(name).cloned().unwrap_or_default()) {
                let stop = until.map(|condition| {
                    let words: BTreeSet<_> = runs.ranges.iter().flat_map(|(_, range, _)| &sim.steps[range.clone()])
                        .filter_map(|name| stop_words.get(&(name.as_str(), condition.buffer.as_str())))
                        .flatten().copied().collect();
                    // A successful stop is already a host dependency. Its fence also
                    // certifies growth if the remaining passes and sampled inputs
                    // cannot change any demand word before commit.
                    let end = runs.ranges.last().unwrap().1.end;
                    let suffix = &sim.steps[end..];
                    let final_demands = arenas.iter().all(|a|
                        !source.take_destinations().contains(&a.name) &&
                        !dispatches.iter().any(|d| d.scope.is_none() && suffix.contains(&d.name)
                            && d.storage_writes.contains(&a.name)));
                    RepeatStop::new(&r.device, words.into_iter().collect(), condition.equals,
                        runs.iterations, if final_demands { arenas.len() } else { 0 })
                }).transpose()?;
                let control = runs.control.as_ref().map(|name| -> Result<_> {
                    let words=control_words.get(name).context("substeps requires a bound control buffer")?;
                    let count=sim.repeats.iter().find(|repeat|repeat.substeps.as_ref()==Some(name))
                        .and_then(|repeat|repeat.grow.as_ref()).map(|grow|&grow.count);
                    let statuses=source.geometry.values().filter(|g|count.is_some() && g.tile_grid.as_ref().map(|grid|&grid.count)==count)
                        .filter_map(|g|g.status.as_ref()).map(|status|{
                            let span=&attributes.bindings[&status.buffer].spans[0];
                            ((span.page as usize,u64::from(span.offset)*4,4),status.message.clone())
                        }).collect();
                    let mut speeds=Vec::new();
                    let mut budget=None;
                    for pass in runs.ranges.iter().flat_map(|(_,range,_)| &sim.steps[range.clone()]) {
                        let stage=&source.programs[pass];
                        let replay = vork_scene::libraries::simulation::replay(stage.bundled_compute.as_deref());
                        let speed = replay.pose.map(|pose| (pose.geometry, pose.speed));
                        if replay.clock.is_none() && speed.is_none() { continue; }
                        let material=source.materials.values().find(|m|m.program==*pass)
                            .context("missing collider clock material")?;
                        let second_word=|slot:&str|->Result<ReceiptWord>{
                            let Some(v2::Input::Buffer(b))=material.inputs.get(slot) else {anyhow::bail!("missing collider {slot} buffer");};
                            let binding=&attributes.bindings[&b.buffer];
                            ensure!(binding.spans.len()==1 && binding.spans[0].count>=2,"collider {slot} requires two contiguous words");
                            let span=&binding.spans[0];
                            Ok((span.page as usize,u64::from(span.offset)*4,8))
                        };
                        if let Some((_, column)) = replay.clock { budget = Some(second_word(column)?); }
                        if let Some((geometry, column)) = speed
                            && let Some(v2::Input::Geometry(b)) = material.inputs.get(geometry) {
                            speeds.push((second_word(column)?, b.geometry.clone()));
                        }
                    }
                    let column_candidates = source.solver_ownership.smoke_column_candidates.get(name).copied().unwrap_or(0);
                    let collider=budget.map(|budget|ColliderClock {budget,speeds,column_candidates});
                    SubstepControl::new(&r.device,words.iter().copied().collect(),statuses,collider)
                }).transpose()?;
                tick_runs.push((runs, stop, control));
            }
        }
        let mut dispatch_indices = std::collections::HashMap::<_, Vec<_>>::new();
        for (index, dispatch) in dispatches.iter().enumerate() {
            dispatch_indices.entry(dispatch.name.clone()).or_default().push(index);
        }
        // Recorded columns follow an archive and its node's local clock. The
        // disk key has neither, so keep replay checkpoints local to this install.
        let recorded_inputs = takes.as_ref().is_some_and(|takes|
            crate::take_playback::simulation_bindings(source).any(|name| takes.has_destination(name)));
        let result = Self {
            published_contact_ranges,
            immutable_tick_demands, init_can_grow, init_ranges: init_ranges.into_iter().collect(), transaction_ranges,
            compiler: r.compiler.clone(), dispatch_indices, arenas, queue:r.queue.clone(), errors:r.errors.clone(),
            tick_runs,
            diagnostics,
            sim_receipts,
            takes,
            geometry_inputs,
            trace,
            dispatches,
            geometry_scopes,
            material_buffer_copies,
            previous_state,
            named_pages: attributes.storage.len(),
            pages,
            initial,
            previous,
            placement_ranges,
            device: r.device.clone(),
            timestamp_period: r.queue.get_timestamp_period(),
            replay_timing: Default::default(),
            replay_marker: (r.adapter_info.backend == wgpu::Backend::Metal
                && r.device.features().contains(wgpu::Features::TIMESTAMP_QUERY))
                .then(|| Arc::new(crate::timing::Marker::new(r))),
            simulation: source.simulation.clone(),
            snapshot_columns, recorded_state_columns, simulation_ranges,
            frame_ranges,
            frame_sources,
            exposure_ranges: exposure_pages,
            exposure_placement_ranges,
            frame_reads_simulation: source.frame_reads_simulation(),
            checkpoint_store: r.disk_cache.clone(),
            // Independent exports replay from admitted inputs. Disk checkpoints
            // belong to the install cache and are outside the export proof.
            // A displaced collider's rows follow its render material, which
            // the collider lineage does not carry.
            gpu_only_checkpoints: recorded_inputs || geometry_checkpoints(source) || displaced_collider(source, sources, roots, draws)
                || programs::session_inputs::current()
                .is_some_and(|inputs| inputs.lock().unwrap().sources_sealed()),
            checkpoint_staging: Default::default(),
            checkpoint_writing: Default::default(),
            identity: identity.finalize(),
            tick,
            fps,
            rate,
            frames,
            cursor: Mutex::new(Cursor::default()),
            instances,
            rigid_upper,
            material_attributes: Vec::new(),
            attribute_pipeline: None,
            bridge: None,
        };
        // Install dispatches run now; seeks replay them from the same initial bytes.
        let mut cursor = result.cursor.lock().expect("compute cursor poisoned");
        if result.dispatches.iter().any(|dispatch| dispatch.schedule == ComputeSchedule::Install) {
            result.sample_inputs(&mut encoder, &mut cursor, &vork_time::Request::Frame(0, result.rate))?;
            if let Some(sample) = sample.as_mut() {
                sample(&mut encoder, ComputeSchedule::Install, &vork_time::Request::Frame(0, result.rate))?;
            }
        }
        let mut cut = |encoder: &mut wgpu::CommandEncoder| {
            let next = r.device.create_command_encoder(&Default::default());
            crate::command_finish::Segments::submit(&r.queue, std::mem::replace(encoder, next));
        };
        let install = result.dispatch_run(&cursor, result.dispatches.iter().enumerate()
            .filter(|(_, d)| d.schedule == ComputeSchedule::Install).map(|(i, _)| i));
        result.record_run(&mut encoder, &mut cursor, &install, ComputeSchedule::Install, DispatchInputs::Sample(0.), &mut cut)?;
        for range in &result.frame_ranges {
            if let Some(seed) = &range.installed {
                encoder.copy_buffer_to_buffer(&result.pages[range.page], range.offset, seed, 0, range.bytes);
            }
        }
        if let Some(sim) = &result.simulation {
            result.sample_inputs(&mut encoder, &mut cursor, &vork_time::Request::Tick(0, sim.t0.clone(), sim.dt.clone()))?;
            if let Some(sample) = sample.as_mut() {
                sample(&mut encoder, ComputeSchedule::Install, &vork_time::Request::Tick(0, sim.t0.clone(), sim.dt.clone()))?;
            }
            result.set_tick(&mut encoder, 0, sim.t0.as_f64(), 0., sim.seed);
            result.run_init(&mut encoder, &mut cursor, sim, &mut cut)?;
        }
        result.close_interval(&mut cursor, &mut encoder);
        crate::command_finish::Segments::submit(&r.queue, encoder);
        drop(cursor);
        Ok(Some(result))
    }
    pub(crate) fn geometry_buffers(&self, object: u32) -> Option<&ProgramBuffers> {
        self.geometry_scopes.iter().find(|scope| scope.objects.contains(&object)).map(|scope| &scope.buffers)
    }
    pub(crate) fn varying(&self, sources: &BTreeSet<String>) -> bool {
        self.takes.as_ref().is_some_and(|takes| takes.varies(sources)) || self.dispatches.iter().any(|d|d.schedule != ComputeSchedule::Install && d.writes.iter().any(|n|sources.contains(n)))
    }
    pub(crate) fn geometry_uses_simulation_clock(&self, sources: &[String]) -> bool {
        self.simulation.is_some() && !self.dispatches.iter().any(|d|d.schedule==ComputeSchedule::Frame && d.writes.iter().any(|n|sources.contains(n)))
    }
    /// Whether a geometry's take columns change only at simulation ticks: no per-frame
    /// producer and no played take writes any buffer it reads.
    pub(crate) fn holds_between_ticks(&self, g: &v2::Geometry) -> bool {
        let sources: BTreeSet<String> = g.take_columns().map(|(_, name)| name).chain(&g.count)
            .chain(g.status.iter().map(|s| &s.buffer))
            .chain(g.tile_grid.iter().flat_map(|grid| [&grid.keys, &grid.count]))
            .cloned().collect();
        self.geometry_uses_simulation_clock(&sources.iter().cloned().collect::<Vec<_>>())
            && !self.takes.as_ref().is_some_and(|takes| takes.varies(&sources))
    }
    pub(crate) fn geometry_time_key(&self,sources:&[String],time:impl Into<vork_time::Request>)->Result<ComputeTimeKey> {
        self.time_key(&time.into(), |d| d.writes.iter().any(|n| sources.contains(n)))
    }
    pub(crate) fn request_key(&self,time:&vork_time::Request)->Result<ComputeTimeKey> {
        self.time_key(time, |_| true)
    }
    fn time_key(&self, time: &vork_time::Request, relevant: impl Fn(&Dispatch) -> bool) -> Result<ComputeTimeKey> {
        let mut key = ComputeTimeKey::nominal(0, 0);
        if let Some(sim) = &self.simulation {
            if self.dispatches.iter().any(|d| d.schedule == ComputeSchedule::Simulation && relevant(d)) {
                key.tick = simulation_tick(sim, time)?;
            }
        }
        let mut frames = self.dispatches.iter().filter(|d| d.schedule == ComputeSchedule::Frame && relevant(d)).peekable();
        if frames.peek().is_some() {
            key.frame = nominal_frame(time, self.rate, self.frames)?;
            if frames.any(|d| d.samples_position) { time.exact()?.append_key(&mut key.pose); }
        }
        if let Some(takes)=&self.takes {takes.append_key(time,&mut key.pose)?;}
        Ok(key)
    }
    /// Resolve the generation strictly after an in-between simulation sample.
    /// Compute the offset before converting to floats so long takes retain
    /// sub-tick precision.
    pub(crate) fn volume_shutter_sample(
        &self, time: &vork_time::Request,
    ) -> Result<Option<SimulationShutterSample>> {
        let Some(sim) = &self.simulation else { return Ok(None); };
        simulation_shutter_sample(sim, time)
    }

    pub(crate) fn rigid_shutter_sample(
        &self, time: &vork_time::Request,
    ) -> Result<Option<SimulationShutterSample>> {
        if self.rigid_upper.has_live() {
            return self.volume_shutter_sample(time);
        }
        Ok(None)
    }

    pub(crate) fn capture_rigid_upper(&self, encoder: &mut wgpu::CommandEncoder, slot: &Slot) {
        if let Some(upper) = &slot.rigid_upper {
            self.rigid_upper.capture(&self.pages, encoder, upper);
        }
    }

    pub(crate) fn has_rigid_take(&self) -> bool {
        !self.rigid_upper.archive.is_empty()
    }

    pub(crate) fn stage_rigid_take_upper(
        &self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, slot: &Slot,
        time: &vork_time::Request, enabled: bool,
    ) -> Result<()> {
        if self.has_rigid_take() {
            self.takes.as_ref().context("missing rigid take playback")?.rigid_upper(
                time, enabled, &self.rigid_upper.archive, &self.device, encoder,
                slot.rigid_upper.as_ref().context("missing rigid shutter storage")?,
            )?;
            if enabled {
                cursor.publish_placement();
            }
        }
        Ok(())
    }

    pub(crate) fn validate_request(&self,time:&vork_time::Request)->Result<()> {
        time.numeric()?;
        if let Some(sim)=&self.simulation {
            let tick=simulation_tick(sim,time)?;
            vork_time::Request::Tick(tick,sim.t0.clone(),sim.dt.clone()).numeric()?;
        }
        Ok(())
    }
    pub(crate) fn bind_material_attributes(&mut self, r: &Renderer, buffers: &ProgramBuffers,
        rows: Vec<(String, Option<String>, u32, u32)>) -> Result<()> {
        if rows.is_empty() { return Ok(()); }
        let mut columns = std::collections::BTreeMap::new();
        for (source, count, index, destination) in rows {
            let mut owners = self.geometry_scopes.iter().filter(|scope| scope.outputs.contains(&source));
            let owner = owners.next().filter(|_| owners.next().is_none());
            let binding = &owner.map_or(buffers, |scope| &scope.buffers).bindings[&source];
            let span = binding.spans.iter().find(|span| index >= span.first && index - span.first < span.count)
                .context("material attribute row has no installed range")?;
            let page = owner.map_or(span.page as usize, |scope| scope.pages[span.page as usize]);
            columns.entry((source, count, page, binding.width)).or_insert_with(Vec::new)
                .push([index, span.offset + (index - span.first) * binding.width, destination]);
        }
        self.attribute_pipeline = Some(pipeline_layout(r, include_str!("attribute_publication.wgsl"),
            "publish instance column", &[Some(true), Some(true), Some(true), Some(false), None], "publish"));
        for ((source, count, page, width), mut rows) in columns {
            rows.sort_unstable();
            let live = count.as_ref().map(|name| &buffers.bindings[name].spans[0]);
            let count_page = live.map_or(page, |s| s.page as usize);
            let groups = u32::try_from(rows.len())?.div_ceil(64).min(256);
            let params = [width, live.map_or(u32::MAX, |s| s.offset), groups * 64, rows.len() as u32];
            self.material_attributes.push(AttributeColumn { source, count, page, count_page, groups,
                mapping: init(&r.device, "attribute destinations", bytemuck::cast_slice(&rows), wgpu::BufferUsages::STORAGE),
                parameters: init(&r.device, "attribute column extent", bytemuck::cast_slice(&params), wgpu::BufferUsages::UNIFORM),
                #[cfg(test)] rows, #[cfg(test)] width,
            });
        }
        Ok(())
    }
    pub(crate) fn has_material_attributes(&self) -> bool { !self.material_attributes.is_empty() }
    pub(crate) fn publish_material_attributes(&self, encoder: &mut wgpu::CommandEncoder,
        cursor: &Cursor, changes: &mut values::ChangeTracker, records: &wgpu::Buffer) {
        let Some(pipeline) = &self.attribute_pipeline else { return };
        for (index, column) in self.material_attributes.iter().enumerate() {
            let revisions = [cursor.publications.get(&column.source).copied().unwrap_or(0),
                column.count.as_ref().and_then(|name| cursor.publications.get(name)).copied().unwrap_or(0)];
            if !changes.changed(values::ChangeKey::MaterialColumn(index), bytemuck::cast_slice(&revisions)) { continue; }
            changes.publish(values::ChangeKey::MaterialAttributes);
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("publish instance column"), layout: &pipeline.get_bind_group_layout(0),
                entries: &[entry(0,self.pages[column.page].as_entire_binding()),
                    entry(1,self.pages[column.count_page].as_entire_binding()), entry(2,column.mapping.as_entire_binding()),
                    entry(3,records.as_entire_binding()), entry(4,column.parameters.as_entire_binding())],
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(column.groups, 1, 1);
        }
    }
    pub(crate) fn publish_queries(&self,r:&Renderer,encoder:&mut wgpu::CommandEncoder,destination:&wgpu::Buffer) {
        self.diagnostics.publish(r,encoder,destination);
        if let Some(inputs)=&self.geometry_inputs {inputs.publish_errors(r,encoder,destination);}
    }
    pub(crate) fn has_simulation(&self) -> bool { self.simulation.is_some() }
    pub(crate) fn streams_dispatches(&self) -> bool {
        self.has_simulation() || self.dispatches.iter().any(|d| d.schedule == ComputeSchedule::Frame)
    }

    /// Start a render request on a reused install: replay time from here on,
    /// including pairs resolving late, is credited only to its submitter.
    pub(crate) fn begin_render_timing(&self) { self.replay_timing.begin_render(); }
    /// Replay GPU time of the current render request (since install, or since
    /// `begin_render_timing`).
    pub(crate) fn simulation_time(&self) -> ReplayTime {
        // The render has collected its fences. Retire the last replay
        // measurements, which no later replay group would consume; one of this
        // render's own still unresolved is unmeasured in this snapshot.
        let render = self.replay_timing.render();
        let mut cursor = self.cursor.lock().unwrap();
        let mut pending = 0;
        if let Some(timer) = cursor.executor.as_mut().and_then(|group| group.timer.as_mut()) {
            for (_, measurement, _) in &mut timer.slots {
                measurement.value();
                pending += u64::from(matches!(measurement,
                    ReplayCost::Pending { render: Some(credit), .. } if Arc::ptr_eq(&credit.owner, &render)));
            }
        }
        render.time(pending)
    }
    pub(crate) fn simulation_clock(&self) -> Option<f64> {
        let tick = self.cursor.lock().unwrap().simulation?;
        let sim = self.simulation.as_ref()?;
        Some(sim.t0.as_f64() + f64::from(tick) * sim.dt.as_f64())
    }
    pub(crate) fn has_instances(&self) -> bool {
        !self.instances.is_empty()
    }
    pub(crate) fn computed_draw(&self, draw: usize) -> bool {
        self.instances.iter().any(|i| i.draw == draw)
    }
    fn inputs(&self, encoder: &mut wgpu::CommandEncoder, dispatch: &Dispatch, time: f32) {
        if let Some((input, words, Some(animation))) = &dispatch.inputs {
            let mut words = words.clone();
            animation.words(time, &mut words);
            let upload = init(&self.device, "compute sampled inputs", bytemuck::cast_slice(&words), wgpu::BufferUsages::COPY_SRC);
            encoder.copy_buffer_to_buffer(&upload, 0, input, 0, upload.size());
        }
    }
    fn set_tick(&self, encoder: &mut wgpu::CommandEncoder, index: u32, time: f64, dt: f64, seed: u32) {
        let bytes = [index, (time as f32).to_bits(), (dt as f32).to_bits(), seed];
        let upload = init(&self.device, "simulation clock", bytemuck::cast_slice(&bytes), wgpu::BufferUsages::COPY_SRC);
        encoder.copy_buffer_to_buffer(&upload, 0, &self.tick, 0, 16);
    }

    fn run_init(&self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, sim: &v2::Simulation,
        cut: &mut dyn FnMut(&mut wgpu::CommandEncoder),
    ) -> Result<()> {
        let time = sim.t0.as_f64() as f32;
        let animated = sim.init.iter().flat_map(|n| self.dispatch_indices.get(n)).flatten()
            .any(|&index| matches!(self.dispatches[index].inputs, Some((_, _, Some(_)))));
        let upload = animated.then(|| self.replay_upload(sim, &sim.init, true, 0, 1,
            self.device.limits().max_buffer_size)).transpose()?;
        let inputs = upload.as_ref().map(|page| (page, 0));
        if !self.init_can_grow {
            return self.execute_names(encoder, cursor, &sim.init, time, inputs, cut);
        }
        // Reserve timestamps before the storage attempt starts writing.
        cursor.executor = Some(self.take_executor(cursor));
        let mut transaction = contacts::Transaction::begin(self, cursor, encoder, contacts::Operation::Init)?;
        loop {
            if transaction.attempt(cursor, encoder, |_, cursor, encoder| {
                cursor.contact_storage.swap_init_bindings();
                let run = self.execute_names(encoder, cursor, &sim.init, time, inputs, cut);
                cursor.contact_storage.swap_init_bindings();
                run?;
                self.close_interval(cursor, encoder);
                Ok((cursor.contact_storage.requests(self, encoder)?, ()))
            })?.is_some() {
                cursor.contact_storage.release_init_undo();
                cursor.contact_storage.publish(encoder, self);
                return Ok(());
            }
            if let Some(group) = &mut cursor.executor { group.invalidate_generation(); }
        }
    }

    fn execute_names(&self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, names: &[String], time: f32, upload: Option<(&ReplayUpload,u32)>, cut: &mut dyn FnMut(&mut wgpu::CommandEncoder)) -> Result<()> {
        let run = self.replay_run(cursor, names.iter());
        let inputs = upload.map_or(DispatchInputs::Sample(time), |(page, step)| DispatchInputs::Uploaded(page, step));
        self.record_run(encoder, cursor, &run, ComputeSchedule::Simulation, inputs, cut)
    }

    fn record_run(&self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, run: &DispatchRun,
        schedule: ComputeSchedule, inputs: DispatchInputs<'_>, boundary: &mut dyn FnMut(&mut wgpu::CommandEncoder)) -> Result<()> {
        cursor.contact_storage.capture_previous(encoder, self, schedule);
        if run.tile_count == 0 && run.writes.is_empty() && run.placements == 0 { return Ok(()); }
        #[cfg(test)]
        if schedule == ComputeSchedule::Frame { cursor.frame_dispatches += run.tile_count as u64; }
        let mut executor = self.take_executor(cursor);
        executor.execute(self, encoder, cursor, run, schedule, inputs, boundary)?;
        cursor.executor = Some(executor);
        Ok(())
    }

    fn close_interval(&self, cursor: &mut Cursor, encoder: &mut wgpu::CommandEncoder) -> bool {
        if let Some(group) = cursor.executor.as_mut().filter(|g| g.queued_tiles > 0) {
            group.end_submission(encoder, self.timestamp_period);
            return true;
        }
        false
    }
    fn replay_run<'a>(&self, cursor: &Cursor, names: impl Iterator<Item=&'a String>) -> DispatchRun {
        self.dispatch_run(cursor, names.filter_map(|name| self.dispatch_indices.get(name)).flatten().copied())
    }
    fn dispatch_run(&self, cursor: &Cursor, indices: impl Iterator<Item=usize>) -> DispatchRun {
        let mut run = DispatchRun::default();
        for index in indices {
            let dispatch = &self.dispatches[index];
            run.placements += u64::from(dispatch.writes_placement);
            for name in &dispatch.writes { *run.writes.entry(name.clone()).or_default() += 1; }
            let tiles = cursor.contact_storage.tiles.get(&index).unwrap_or(&dispatch.tiles);
            let physical_count = tiles.len();
            run.dispatches.push((index, physical_count));
            run.tile_count += physical_count;
        }
        run
    }
    fn collider_intervals(&self, sim: &v2::Simulation, step: u32) -> Result<BTreeMap<usize,PoseIntervals>> {
        let mut result = BTreeMap::new();
        let Some(geometry) = &self.geometry_inputs else { return Ok(result) };
        let mut pose_changes = BTreeMap::new();
        for (section,(run,_,control)) in self.tick_runs.iter().enumerate() {
            if control.is_none() { continue; }
            let mut edges=BTreeSet::new();
            let mut resets=BTreeMap::<_,BTreeSet<usize>>::new();
            for name in run.ranges.iter().flat_map(|(_, range, _)| &sim.steps[range.clone()]) {
                for &index in self.dispatch_indices.get(name).into_iter().flatten() {
                    let Some((nodes,_))=&self.dispatches[index].collider_pose else {continue};
                    let lo=substep_time(sim,step,0,1).exact()?;
                    let hi=substep_time(sim,step,1,1).exact()?;
                    for (time,jump) in geometry.collider_events(nodes,&mut pose_changes,lo.value(),hi.value())? {
                        if jump { resets.entry(time.clone()).or_default().insert(index); }
                        if &time < hi.value() { edges.insert(time); }
                    }
                }
            }
            if !edges.is_empty() || !resets.is_empty() {
                edges.insert(substep_time(sim,step,0,1).exact()?.value().clone());
                edges.insert(substep_time(sim,step,1,1).exact()?.value().clone());
                result.insert(section,PoseIntervals {edges:edges.into_iter().collect(),resets});
            }
        }
        Ok(result)
    }

    fn subdivision_pages(&self,sim:&v2::Simulation,step:u32,total:u32,limit:u64,
        poses:Option<&PoseIntervals>) -> Result<Vec<ReplayUpload>> {
        if let Some(plan) = poses {
            ensure!(plan.count()? == total, "substep plan differs from admitted interval count");
        }
        let mut pages=Vec::new();
        let mut index=0;
        while index<total {
            let upload=self.replay_upload_part(sim,&sim.steps,false,index,total,limit,Some((step,total,poses)))?;
            index=upload.end;
            pages.push(upload);
        }
        Ok(pages)
    }

    fn replay_upload(&self, sim: &v2::Simulation, names: &[String], init: bool, first: u32, target: u32, page_bytes: u64) -> Result<ReplayUpload> {
        self.replay_upload_part(sim,names,init,first,target,page_bytes,None)
    }
    fn replay_upload_part(&self, sim:&v2::Simulation, names:&[String], init:bool, first:u32, target:u32,
        page_bytes:u64, part:Option<(u32,u32,Option<&PoseIntervals>)>)->Result<ReplayUpload> {
        let limit=page_bytes.min(self.device.limits().max_buffer_size).max(16);
        let clock_words=if part.is_some() {7} else {4};
        let mut words_per_tick=clock_words;
        let mut inputs=vec![None;self.dispatches.len()];
        for (index,dispatch) in self.dispatches.iter().enumerate().filter(|(_,d)|names.contains(&d.name)) {
            if let Some((_,words,animation))=&dispatch.inputs
                && (animation.is_some() || dispatch.collider_pose.is_some() || dispatch.display_frame.is_some()) {
                inputs[index]=Some((words_per_tick as u64*4,words.len() as u64*4));
                words_per_tick+=words.len();
            }
        }
        // If one tick crosses the page limit, admit individual uploads for that
        // tick before recording any dispatch. Retries reuse precisely these bytes.
        let split = words_per_tick as u64 * 4 > limit;
        if split { words_per_tick = clock_words; }
        let mut separate = BTreeMap::new();
        let stride=words_per_tick as u64*4;
        let count = if split { 1 } else { u64::from(target-first).min(limit/stride) as u32 };
        let end=first+count;
        let mut data=Vec::with_capacity(count as usize*words_per_tick);
        for slot in first..end {
            let (step,parts,poses)=part.unwrap_or((slot,1,None));
            let index=if part.is_some() {slot} else {0};
            let right=poses.map(|plan|plan.endpoint(index+1));
            let (time,dt)=if let (Some(plan),Some(right))=(poses,right.as_ref()) {
                let left=plan.endpoint(index).exact()?;
                (left.seconds()?,right.exact()?.sub(&left).seconds()?)
            } else {
                let dt=sim.dt.as_f64()/f64::from(parts);
                (sim.t0.as_f64()+f64::from(step)*sim.dt.as_f64()+f64::from(index)*dt,dt)
            };
            data.extend_from_slice(&[step,(time as f32).to_bits(),(dt as f32).to_bits(),sim.seed]);
            if part.is_some() { data.extend_from_slice(&[0,index,parts]); }
            for (index,dispatch) in self.dispatches.iter().enumerate() {
                if inputs[index].is_none() {continue;}
                let (_,words,animation)=dispatch.inputs.as_ref().unwrap();
                let sample_time = if !init && dispatch.endpoint_inputs {
                    right.clone().unwrap_or_else(||substep_time(sim,step,if part.is_some() {slot+1} else {1},parts)).numeric()?
                } else { time as f32 };
                let sample = |sampled: &mut [u32]| -> Result<()> {
                    if let Some(animation)=animation { animation.words(sample_time,sampled); }
                    if let Some(word)=dispatch.display_frame {
                        let slot_index=if part.is_some() {slot} else {0};
                        let left=poses.map_or_else(||substep_time(sim,step,slot_index,parts),|plan|plan.endpoint(slot_index));
                        let frame=left.exact()?.scale(&self.rate.exact()).floor();
                        sampled[word]=i32::try_from(frame).context("collider display frame exceeds the clock range")? as u32;
                    }
                    if let Some((_,word))=&dispatch.collider_pose {
                        sampled[*word] = if let (Some(plan),Some(right))=(poses,&right) {
                            u32::from(plan.resets.get(right.exact()?.value()).is_some_and(|set|set.contains(&index)))
                        } else { 0 };
                    }
                    Ok(())
                };
                if split {
                    let mut sampled = words.clone();
                    sample(&mut sampled)?;
                    separate.insert(index, contacts::upload(&self.device, "simulation sampled inputs",
                        bytemuck::cast_slice(&sampled), wgpu::BufferUsages::COPY_SRC)?);
                } else {
                    let start=data.len();data.extend_from_slice(words);
                    sample(&mut data[start..])?;
                }
            }
        }
        Ok(ReplayUpload {buffer:contacts::upload(&self.device,"simulation replay clocks and inputs",bytemuck::cast_slice(&data),wgpu::BufferUsages::COPY_SRC)?,first,end,stride,inputs,separate})
    }
    // Resident and disk snapshots represent the same canonical declared state.
    // Cursor ownership and queue order make restoration safe across frame slots.
    pub(crate) fn plan_requests(&self, cursor: &mut Cursor, times: impl Iterator<Item = vork_time::Request>) -> Result<()> {
        cursor.requested.clear();
        cursor.retention_stride=None;
        if let Some(sim) = &self.simulation {
            for time in times { *cursor.requested.entry(simulation_tick(sim,time)?).or_default() += 1; }
        }
        Ok(())
    }
    pub(crate) fn plan_exposure(&self, cursor: &mut Cursor, shutter_open: vork_time::Request,
        first: &vork_time::Request, last_tick: u32, retain_successor: bool) -> Result<()> {
        self.plan_requests(cursor, retain_successor.then_some(shutter_open).into_iter())?;
        if let Some(sim) = &self.simulation {
            let history_tick = simulation_tick(sim, first)?;
            // A forward or backward seek to a non-zero tick needs the previous
            // shutter's pose on retry (tick 0 restores from the initial seed with
            // zero replay ticks). On a final advancing exposure (!retain_successor),
            // keep an already-resident history checkpoint alive until the frame is
            // accepted so a FrameRedo retry does not replay from disk or tick 0.
            if history_tick > 0
                && (cursor.simulation.is_none_or(|tick| tick < history_tick || tick >= last_tick)
                    || (!retain_successor
                        && cursor.resident.iter().any(|entry| entry.tick == history_tick && entry.payload.is_resident())))
            {
                cursor.requested.entry(history_tick).or_insert(1);
            }
        }
        Ok(())
    }
    pub(crate) fn release_resident_checkpoints(&self) {
        let mut cursor = self.cursor.lock().expect("compute cursor poisoned");
        cursor.requested.clear();
        cursor.resident.clear();
    }
    pub(crate) fn consume_request(&self, cursor: &mut Cursor, time: impl Into<vork_time::Request>) -> Result<()> {
        if cursor.exposure.is_some() { return Ok(()); }
        if let Some(sim) = &self.simulation {
            let tick=simulation_tick(sim,time)?;
            if let Some(count)=cursor.requested.get_mut(&tick) {
                *count-=1;
                if *count==0 { cursor.requested.remove(&tick); }
            }
        }
        Ok(())
    }
    pub(crate) fn has_exposure_outputs(&self) -> bool {
        !self.exposure_ranges.is_empty()
    }

    /// Admit all output buffers before advancing. Under memory pressure the
    /// caller can use the ordinary seek path with the original sample requests.
    pub(crate) fn allocate_exposure(
        &self, current: &BTreeSet<ComputeTimeKey>, previous: &BTreeSet<ComputeTimeKey>,
        canonical: ComputeTimeKey,
    ) -> Option<Exposure> {
        let mut snapshots = std::collections::BTreeMap::new();
        if current.len() > 1 {
            for key in current {
                let buffers = self.exposure_ranges.iter().map(|page| {
                    crate::gpu_memory::retention_buffer(&self.device, &wgpu::BufferDescriptor {
                        label: Some("exposure producer columns"), size: page.bytes,
                        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                }).collect::<Option<Vec<_>>>()?;
                snapshots.insert(key.clone(), buffers);
            }
        }
        let mut previous_placement = std::collections::BTreeMap::new();
        let size = self.exposure_placement_ranges.iter().map(|range| range.2).sum::<u64>();
        if size != 0 {
            for key in previous.difference(current) {
                let buffer = self.retain_placement_columns("exposure producer columns", size)?;
                previous_placement.insert(key.clone(), buffer);
            }
        }
        Some(Exposure { snapshots, previous_placement, canonical, presented: None, held: None })
    }
    pub(crate) fn save_exposure_sample(
        &self, encoder: &mut wgpu::CommandEncoder, exposure: &Exposure, key: &ComputeTimeKey,
    ) {
        if let Some(buffers) = exposure.snapshots.get(key) {
            for (page, buffer) in self.exposure_ranges.iter().zip(buffers) {
                for range in &page.ranges {
                    encoder.copy_buffer_to_buffer(&self.pages[page.page], range.offset, buffer, range.packed, range.size);
                }
            }
        } else if let Some(buffer) = exposure.previous_placement.get(key) {
            self.copy_placement_to(encoder, buffer, &self.exposure_placement_ranges);
        }
    }
    fn copy_exposure_sample(
        &self, encoder: &mut wgpu::CommandEncoder, exposure: &Exposure,
        key: &ComputeTimeKey, reader: ExposureRead,
    ) {
        for (page, buffer) in self.exposure_ranges.iter().zip(&exposure.snapshots[key]) {
            for range in page.ranges.iter().filter(|range| match reader {
                ExposureRead::Geometry => range.geometry,
                ExposureRead::Frame => range.frame,
            }) {
                encoder.copy_buffer_to_buffer(buffer, range.packed, &self.pages[page.page], range.offset, range.size);
            }
        }
    }
    fn publish_sample(&self, cursor: &mut Cursor, previous: &ComputeTimeKey, current: &ComputeTimeKey) {
        if previous.pose != current.pose {
            if let Some(takes) = &self.takes { takes.publish_sources(cursor); }
        }
        for dispatch in self.dispatches.iter().filter(|dispatch| match dispatch.schedule {
            ComputeSchedule::Install => false,
            ComputeSchedule::Simulation => previous.tick != current.tick,
            ComputeSchedule::Frame => previous.frame != current.frame
                || (dispatch.samples_position && previous.pose != current.pose),
        }) {
            dispatch.publish(cursor);
        }
    }
    /// Select presentation columns for this command stream: copy the
    /// generation onto the working pages unless they already hold it. The
    /// caller restores the canonical columns after the final read.
    pub(crate) fn select_exposure_sample(
        &self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, time: &vork_time::Request, reader: ExposureRead,
    ) -> Result<()> {
        let key = self.request_key(time)?;
        let mut exposure = cursor.exposure.take().context("missing producer exposure")?;
        if exposure.held.as_ref().is_some_and(|&(_, held)| held != reader) {
            self.restore_held(encoder, &mut exposure);
        }
        let holds = exposure.held.as_ref().map_or(&exposure.canonical, |(held, _)| held);
        if *holds != key {
            if key == exposure.canonical {
                self.restore_held(encoder, &mut exposure);
            } else {
                self.copy_exposure_sample(encoder, &exposure, &key, reader);
                exposure.held = Some((key.clone(), reader));
            }
        }
        let previous = exposure.presented.as_ref().unwrap_or(&exposure.canonical);
        self.publish_sample(cursor, previous, &key);
        exposure.presented = Some(key);
        cursor.exposure = Some(exposure);
        Ok(())
    }
    /// Whether a selection left a noncanonical generation on the pages.
    #[cfg(test)]
    pub(crate) fn exposure_holds_noncanonical(cursor: &Cursor) -> bool {
        cursor.exposure.as_ref().is_some_and(|exposure| exposure.held.is_some())
    }
    fn restore_held(&self, encoder: &mut wgpu::CommandEncoder, exposure: &mut Exposure) {
        if let Some((_, reader)) = exposure.held.take() {
            self.copy_exposure_sample(encoder, exposure, &exposure.canonical, reader);
        }
    }
    /// Return the working pages to the canonical generation if a selection
    /// replaced it. Nothing to do without an exposure or after no copy.
    pub(crate) fn restore_exposure_canonical(&self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor) {
        if let Some(exposure) = cursor.exposure.as_mut() { self.restore_held(encoder, exposure); }
    }
    pub(crate) fn select_exposure_previous(
        &self, encoder: &mut wgpu::CommandEncoder, cursor: &Cursor, time: &vork_time::Request,
    ) -> Result<()> {
        let key = self.request_key(time)?;
        let exposure = cursor.exposure.as_ref().unwrap();
        self.snapshot_placement_previous(encoder);
        if key == exposure.canonical || self.exposure_placement_ranges.is_empty() { return Ok(()); }
        if let Some(buffer) = exposure.previous_placement.get(&key) {
            self.copy_placement_to_previous(encoder, buffer, &self.exposure_placement_ranges);
            return Ok(());
        }
        for (page, buffer) in self.exposure_ranges.iter().zip(&exposure.snapshots[&key]) {
            for range in &page.ranges {
                if self.exposure_placement_ranges.contains(&(page.page, range.offset, range.size)) {
                    encoder.copy_buffer_to_buffer(buffer, range.packed, &self.previous[page.page], range.offset, range.size);
                }
            }
        }
        Ok(())
    }
    fn single_growable_sample(&self, times: &[vork_time::Request]) -> bool {
        times.len() == 1 && !self.arenas.is_empty()
            && self.geometry_scopes.iter().all(|scope| scope.programs.is_empty())
            && !self.dispatches.iter().any(|d| d.schedule == ComputeSchedule::Frame)
    }
    /// Historical placement is a sampled output, not another solver advance.
    pub(crate) fn plan_placement_requests(&self, cursor: &mut Cursor, times: &[vork_time::Request], solver_only: &[vork_time::Request], cut: bool) -> Result<()> {
        let previous=times.iter().map(|time|if cut {Ok(time.clone())}else{time.previous(self.rate)})
            .collect::<Result<Vec<_>>>()?;
        let wanted=times.iter().chain(&previous).map(|time|self.request_key(time)).collect::<Result<BTreeSet<_>>>()?;
        cursor.placement_history.retain(|key,cache|wanted.contains(key) && cache.is_resident());
        // With the previous placement already resident, the one current sample
        // consumes the live cursor directly. Neither request revisits a solver
        // state. Retaining all pair/manifold scratch here can cost hundreds of
        // megabytes per picture. A miss after planning can replay normally.
        if solver_only.is_empty() && self.single_growable_sample(times)
            && (cut || cursor.placement_history.contains_key(&self.request_key(&previous[0])?))
        {
            return self.plan_requests(cursor,std::iter::empty());
        }
        self.plan_requests(cursor,times.iter().chain(&previous).chain(solver_only).cloned())
    }
    fn placement_history_buffer(&self, cursor: &Cursor) -> Option<wgpu::Buffer> {
        let size=self.placement_ranges.iter().map(|range|range.2).sum::<u64>();
        if size==0 || size>self.device.limits().max_buffer_size {return None;}
        let headroom = crate::residency::gpu_headroom(&self.device);
        if headroom.is_some_and(|free|free<size) {return None;}
        self.retain_placement_columns("historical placement columns", size)
    }
    fn retain_placement_columns(&self, label: &str, size: u64) -> Option<wgpu::Buffer> {
        if size > self.device.limits().max_buffer_size { return None; }
        crate::gpu_memory::retention_buffer(&self.device, &wgpu::BufferDescriptor {
            label: Some(label), size,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        })
    }
    fn copy_placement_to(&self, encoder: &mut wgpu::CommandEncoder, buffer: &wgpu::Buffer, ranges: &[(usize, u64, u64)]) {
        let mut destination=0;
        for &(page, offset, size) in ranges {
            encoder.copy_buffer_to_buffer(&self.pages[page], offset, buffer, destination, size);
            destination += size;
        }
    }
    fn copy_placement_to_previous(&self, encoder: &mut wgpu::CommandEncoder, buffer: &wgpu::Buffer, ranges: &[(usize, u64, u64)]) {
        let mut source=0;
        for &(page, offset, size) in ranges {
            encoder.copy_buffer_to_buffer(buffer, source, &self.previous[page], offset, size);
            source += size;
        }
    }
    fn save_placement_history(&self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, key: ComputeTimeKey, buffer: wgpu::Buffer) {
        self.copy_placement_to(encoder, &buffer, &self.placement_ranges);
        let cache=crate::residency::Cache::new(&crate::gpu_memory::ledger(&self.device));
        let bytes = buffer.size();
        cache.insert(buffer,bytes);
        cursor.placement_history.insert(key,cache);
    }
    pub(crate) fn retain_placement_history(&self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, time: &vork_time::Request) -> Result<()> {
        let key=self.request_key(time)?;
        if cursor.placement_history.get(&key).is_some_and(|cache|cache.is_resident()) {return Ok(());}
        if let Some(buffer)=self.placement_history_buffer(cursor) {self.save_placement_history(encoder,cursor,key,buffer);}
        Ok(())
    }
    pub(crate) fn restore_placement_history(&self, encoder: &mut wgpu::CommandEncoder, cursor: &Cursor, time: &vork_time::Request) -> Result<bool> {
        let Some(buffer)=cursor.placement_history.get(&self.request_key(time)?).and_then(|cache|cache.get()) else {return Ok(false);};
        self.copy_placement_to_previous(encoder, &buffer, &self.placement_ranges);
        Ok(true)
    }
    /// Gather missing historical columns in clock order before current shutter
    /// evaluation. Cache hits never move the canonical simulation/frame cursor.
    pub(crate) fn prepare_placement_history(&self, r: &Renderer, cursor: &mut Cursor, times: &[vork_time::Request], cut: bool, checkpoint: &mut Option<Checkpoint>) -> Result<()> {
        let current = times.first().filter(|_| self.single_growable_sample(times));
        if cut && current.is_none() {return Ok(());}
        let mut times=times.iter().map(|time| {
            let previous=time.previous(self.rate)?;
            Ok((previous.exact()?,previous))
        }).collect::<Result<Vec<_>>>()?;
        times.sort_by(|a,b|a.0.compare(&b.0));
        let mut encoder=r.device.create_command_encoder(&Default::default());
        for (_,time) in times.into_iter().filter(|_| !cut) {
            let key=self.request_key(&time)?;
            if cursor.placement_history.get(&key).is_some_and(|cache|cache.is_resident()) {continue;}
            // A residency miss falls back at the consumer, without first doing
            // an unretainable historical replay in this preparation pass.
            let Some(buffer)=self.placement_history_buffer(cursor) else {continue;};
            let saved=self.advance_submitting(&mut encoder, cursor, &time, true)?;
            if checkpoint.is_none() {*checkpoint=saved;}
            self.save_placement_history(&mut encoder,cursor,key,buffer);
        }
        if let Some(time) = current {
            let previous = self.request_key(&time.previous(self.rate)?)?;
            if cut || cursor.placement_history.get(&previous).is_some_and(|cache| cache.is_resident()) {
                let saved = self.advance_submitting(&mut encoder, cursor, time, true)?;
                if checkpoint.is_none() { *checkpoint = saved; }
            }
        }
        crate::command_finish::Segments::submit(&r.queue,encoder);
        Ok(())
    }
    #[cfg(test)]
    fn advance(&self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, time: impl Into<vork_time::Request>) -> Result<Option<Checkpoint>> {
        self.advance_with(encoder, cursor, time, |encoder| self.submit(encoder))
    }
    pub(crate) fn advance_with(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor,
        time: impl Into<vork_time::Request>,
        boundary: impl FnMut(&mut wgpu::CommandEncoder),
    ) -> Result<Option<Checkpoint>> {
        self.advance_paged(encoder,cursor,time,constants::SCENE_BUFFER_PAGE_BYTES as u64,boundary)
    }
    /// Use the existing cursor while refreshing external geometry at canonical
    /// dispatch times. Installation receives the same sampler separately.
    pub(crate) fn advance_observing(
        &self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor,
        time: impl Into<vork_time::Request>,
        boundary: impl FnMut(&mut wgpu::CommandEncoder),
        sample: Option<&mut InputSampler<'_>>,
        observe: impl FnMut(&mut wgpu::CommandEncoder,u32),
    ) -> Result<Option<Checkpoint>> {
        self.advance_paged_sampling(encoder,cursor,time,true,constants::SCENE_BUFFER_PAGE_BYTES as u64,boundary,sample,observe,None)
    }
    /// Independent recordings submit at replay budget boundaries.
    fn submit(&self, encoder: &mut wgpu::CommandEncoder) {
        let next = self.device.create_command_encoder(&Default::default());
        crate::command_finish::Segments::submit(&self.queue, std::mem::replace(encoder, next));
    }

    pub(crate) fn omit_simulation_replay(&mut self) {
        self.simulation = None;
    }

    /// Independent readers and publishers submit at the same replay boundaries
    /// as render. State reads and pre-roll select simulation ticks alone.
    pub(crate) fn advance_submitting(&self, encoder: &mut wgpu::CommandEncoder,
        cursor: &mut Cursor, time: impl Into<vork_time::Request>, run_frames: bool) -> Result<Option<Checkpoint>> {
        self.advance_paged_sampling(encoder, cursor, time, run_frames, constants::SCENE_BUFFER_PAGE_BYTES as u64,
            |encoder| self.submit(encoder), None, |_, _| {}, None)
    }
    /// During pre-roll, the archived solver state precedes every frame program.
    /// Advancing to frame zero here would run the entire pre-roll before the
    /// caller could validate its first committed tick.
    pub(crate) fn advance_take(
        &self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor,
        time: &vork_time::Request, rigid_statuses: Option<&BTreeSet<String>>,
    ) -> Result<()> {
        // Publishing samples each tick in order. The scratch island columns
        // exist on the committed live pages and are absent from checkpoints.
        self.advance_paged_sampling(encoder, cursor, time, time.numeric()? >= 0., constants::SCENE_BUFFER_PAGE_BYTES as u64,
            |encoder| self.submit(encoder), None, |_, _| {}, rigid_statuses)?;
        Ok(())
    }
    fn advance_paged(
        &self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor,
        time: impl Into<vork_time::Request>, upload_page_bytes: u64,
        boundary: impl FnMut(&mut wgpu::CommandEncoder),
    ) -> Result<Option<Checkpoint>> {
        self.advance_paged_sampling(encoder,cursor,time,true,upload_page_bytes,boundary,None,|_,_| {},None)
    }
    fn sample_inputs(&self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, time: &vork_time::Request) -> Result<()> {
        if let Some(takes) = self.takes.as_ref().filter(|takes| takes.canonical_inputs) {
            takes.upload(time, &self.device, encoder, cursor)?;
        }
        if let Some(inputs) = &self.geometry_inputs { inputs.sample(encoder, time)?; }
        Ok(())
    }
    pub(crate) fn present_takes(&self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, time: &vork_time::Request) -> Result<()> {
        if let Some(takes) = &self.takes { takes.upload(time, &self.device, encoder, cursor)?; }
        Ok(())
    }
    /// Refresh read-only geometry inputs before a canonical dispatch group.
    /// Sampling happens at the tick's left endpoint, including replay; observing
    /// happens after the group. Neither callback owns or advances a clock.
    fn advance_paged_sampling(
        &self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor,
        time: impl Into<vork_time::Request>, run_frames: bool, upload_page_bytes: u64,
        mut boundary: impl FnMut(&mut wgpu::CommandEncoder),
        mut sample: Option<&mut InputSampler<'_>>,
        mut observe: impl FnMut(&mut wgpu::CommandEncoder,u32),
        rigid_statuses: Option<&BTreeSet<String>>,
    ) -> Result<Option<Checkpoint>> {
        let time=time.into();
        let sample_key = run_frames.then(|| self.request_key(&time)).transpose()?;
        if sample_key.is_some() && cursor.posed_sample == sample_key {
            self.present_takes(encoder, cursor, &time)?;
            return Ok(None);
        }
        if let Some(group) = &mut cursor.executor {
            // Keep queued ticks across interleaved nominal frame passes.
            group.begin_advance();
        }
        let finish_replay = |cursor: &mut Cursor, encoder: &mut wgpu::CommandEncoder, boundary: &mut dyn FnMut(&mut wgpu::CommandEncoder)| {
            if self.close_interval(cursor, encoder) { boundary(encoder); }
        };
        let posed_ranges = || self.frame_ranges.iter().filter_map(|r| r.before_pose.as_ref().map(|before| (r,before)));
        if run_frames && cursor.posed_sample.take().is_some() {
            for ((range,_), nominal) in posed_ranges().zip(&cursor.nominal_pose) {
                encoder.copy_buffer_to_buffer(nominal, 0, &self.pages[range.page], range.offset, range.bytes);
            }
            for dispatch in self.dispatches.iter().filter(|d| d.samples_position && d.schedule == ComputeSchedule::Frame) {
                dispatch.publish(cursor);
            }
        }
        // Independent schedules can finish all solver work up front. Dependent
        // frame replay instead requests the solver state at each grid point.
        let mut checkpoint = None;
        if !run_frames || !self.frame_reads_simulation {
            self.advance_simulation(encoder, cursor, &time, upload_page_bytes,
                &mut boundary, &mut sample, &mut observe, &mut checkpoint, rigid_statuses)?;
        }
        if !run_frames || !self.dispatches.iter().any(|d| d.schedule == ComputeSchedule::Frame) {
            finish_replay(cursor, encoder, &mut boundary);
            if run_frames { self.present_takes(encoder, cursor, &time)?; }
            return Ok(checkpoint);
        }
        let frame=nominal_frame(&time,self.rate,self.frames)?;

        let rewinding = cursor.frame.is_some_and(|last| frame < last);
        if rewinding {
            for range in &self.frame_ranges {
                let (source, start) = range.installed.as_ref().map_or((&self.initial[range.page], range.offset), |seed| (seed, 0));
                encoder.copy_buffer_to_buffer(source, start, &self.pages[range.page], range.offset, range.bytes);
            }
            for name in &self.frame_sources { cursor.publish_source(name); }
            if self.dispatches.iter().any(|d| d.schedule == ComputeSchedule::Frame && d.writes_placement) {
                cursor.publish_placement();
            }
            cursor.frame = None;
        }
        let start = cursor.frame.map_or(0, |f| f + 1);
        // Growth rebinds existing tiles without changing their order or count.
        // Budget pose producers at nominal times too, since the next request
        // can record a shutter sample on the same encoder.
        let frame_run = (start <= frame).then(|| {
            self.dispatch_run(cursor, self.dispatches.iter().enumerate()
                .filter(|(_, d)| d.schedule == ComputeSchedule::Frame).map(|(index, _)| index))
        });
        for step in start..=frame {
            let frame_time = vork_time::Request::Frame(step, self.rate);
            if self.frame_reads_simulation {
                // The solver records whole ticks in ordered compute passes.
                // The frame pass reads the completed state on the same queue,
                // including when a replay boundary submits the last tick.
                self.advance_simulation(encoder, cursor, &frame_time, upload_page_bytes,
                    &mut boundary, &mut sample, &mut observe, &mut checkpoint, rigid_statuses)?;
            }
            self.sample_inputs(encoder, cursor, &frame_time)?;
            if let Some(sample) = sample.as_mut() {
                sample(encoder, ComputeSchedule::Frame, &frame_time)?;
            }
            self.set_tick(encoder,step,f64::from(step)*self.rate.denominator() as f64/self.rate.numerator() as f64,if step==0 {0.}else{self.rate.denominator() as f64/self.rate.numerator() as f64},0);
            for (range, before) in posed_ranges() {
                encoder.copy_buffer_to_buffer(&self.pages[range.page], range.offset, before, 0, range.bytes);
            }
            if let Some(run) = &frame_run {
                self.record_run(encoder, cursor, run, ComputeSchedule::Frame, DispatchInputs::Sample(step as f32 / self.fps), &mut boundary)?;
                #[cfg(test)]
                if cursor.measure_tick { finish_replay(cursor, encoder, &mut boundary); }
            }
            cursor.frame = Some(step);
        }
        if self.frame_reads_simulation {
            // Direct render consumers and sample-time geometry producers still
            // see the solver at the actual request, including its approached side.
            self.advance_simulation(encoder, cursor, &time, upload_page_bytes,
                &mut boundary, &mut sample, &mut observe, &mut checkpoint, rigid_statuses)?;
        }
        // A shutter sample sees the same predecessor as its nominal frame. Keep
        // the nominal result for replay so visiting extra samples never integrates
        // another frame of a stateful producer.
        let seconds = time.numeric()?;
        if posed_ranges().next().is_some() && time.exact()? != vork_time::Request::Frame(frame, self.rate).exact()? {
            if cursor.nominal_pose.is_empty() {
                cursor.nominal_pose = posed_ranges().map(|(r,_)| crate::gpu_memory::buffer(&self.device, &wgpu::BufferDescriptor {
                    label: Some("nominal geometry frame state"), size: r.bytes,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
                })).collect();
            }
            for ((range,before), nominal) in posed_ranges().zip(&cursor.nominal_pose) {
                encoder.copy_buffer_to_buffer(&self.pages[range.page], range.offset, nominal, 0, range.bytes);
                encoder.copy_buffer_to_buffer(before, 0, &self.pages[range.page], range.offset, range.bytes);
            }
            self.sample_inputs(encoder, cursor, &time)?;
            if let Some(sample) = sample.as_mut() { sample(encoder, ComputeSchedule::Frame, &time)?; }
            let dt = if frame == 0 { 0. } else { self.rate.denominator() as f64 / self.rate.numerator() as f64 };
            self.set_tick(encoder, frame, f64::from(seconds), dt, 0);
            let mut run = self.dispatch_run(cursor, self.dispatches.iter().enumerate()
                .filter(|(_, d)| d.schedule == ComputeSchedule::Frame && d.samples_position).map(|(index, _)| index));
            run.shutter = true;
            self.record_run(encoder, cursor, &run, ComputeSchedule::Frame, DispatchInputs::Sample(seconds), &mut boundary)?;
            cursor.posed_sample = sample_key;
        }
        finish_replay(cursor, encoder, &mut boundary);
        self.present_takes(encoder, cursor, &time)?;
        Ok(checkpoint)
    }

    fn take_executor(&self, cursor: &mut Cursor) -> SubmissionExecutor {
        let mut group = cursor.executor.take().unwrap_or_else(|| SubmissionExecutor::new(None));
        let timestamps = self.device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        #[cfg(test)]
        let timestamps = timestamps && !cursor.disable_timestamps;
        if group.timer.is_none() && timestamps {
            group.timer = Some(SubmissionTimer::new(self));
        }
        group
    }

    fn advance_simulation(
        &self, encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor,
        time: &vork_time::Request, upload_page_bytes: u64,
        boundary: &mut impl FnMut(&mut wgpu::CommandEncoder),
        sample: &mut Option<&mut InputSampler<'_>>,
        observe: &mut impl FnMut(&mut wgpu::CommandEncoder, u32),
        checkpoint: &mut Option<Checkpoint>,
        rigid_statuses: Option<&BTreeSet<String>>,
    ) -> Result<()> {
        if let Some(sim) = &self.simulation {
            let target = simulation_tick(sim, time)?;
            if !cursor.simulation_dirty && cursor.simulation == Some(target) {
                self.retain_resident(encoder, cursor, target);
                if cursor.requested.is_empty() { cursor.resident.clear(); }
                return Ok(());
            }
            let status = self.sim_receipts.iter().map(|receipt| {
                if receipt.rigid_status().is_some_and(|name| rigid_statuses.is_some_and(|names| names.contains(name))) {
                    Ok(None)
                } else {
                    receipt.reserve(&self.device)
                }
            })
                .collect::<Result<Vec<_>>>()?;
            let report = |encoder: &mut wgpu::CommandEncoder| {
                for (receipt, buffer) in self.sim_receipts.iter().zip(status) {
                    if let Some(buffer) = buffer { receipt.collect(encoder, buffer); }
                }
            };
            let resident = cursor.resident.iter()
                .filter(|entry| entry.tick <= target && entry.payload.is_resident())
                .map(|entry| entry.tick).max().unwrap_or(0);
            let live = cursor.simulation.filter(|&tick| tick <= target).unwrap_or(0);
            let seek_disk = |cursor: &mut Cursor, encoder: &mut wgpu::CommandEncoder, tick, minimum| {
                rigid_statuses.is_none().then(|| self.seek_disk(cursor, encoder, tick, minimum)).flatten()
            };
            let restored = seek_disk(cursor, encoder, target, live.max(resident))
                .or_else(|| self.restore_resident(encoder, cursor, target))
                .or_else(|| (resident > live).then(|| seek_disk(cursor, encoder, resident, live)).flatten());
            if let Some(tick) = restored {
                cursor.smoke_column_work.clear();
                cursor.simulation_dirty = false;
                for name in &sim.state { cursor.publish_source(name); }
                if self.dispatches.iter().any(|d| d.schedule == ComputeSchedule::Simulation && d.writes_placement) {
                    cursor.publish_placement();
                }
                cursor.simulation = Some(tick);
                if tick == target {
                    cursor.contact_storage.publish(encoder, self);
                    self.retain_resident(encoder, cursor, tick);
                    if cursor.requested.is_empty() { cursor.resident.clear(); }
                    report(encoder);
                    return Ok(());
                }
            }
            if cursor.simulation_dirty || cursor.simulation.is_some_and(|last| target < last) {
                self.sample_inputs(encoder, cursor, &vork_time::Request::Tick(0, sim.t0.clone(), sim.dt.clone()))?;
                if let Some(sample) = sample.as_mut() {
                    sample(encoder, ComputeSchedule::Install, &vork_time::Request::Tick(0, sim.t0.clone(), sim.dt.clone()))?;
                }
                self.rewind_seed(cursor,encoder,sim,boundary)?;
                cursor.smoke_column_work.clear();
            }
            self.retain_resident(encoder,cursor,cursor.simulation.unwrap_or(0));
            // Seeks keep a checkpoint at the target and others along the way.
            // Playback that advances a few ticks keeps only the stride ones.
            let start = cursor.simulation.unwrap_or(0);
            let requested = (target.saturating_sub(start) >= CHECKPOINT_INTERVAL)
                .then_some(target / CHECKPOINT_INTERVAL * CHECKPOINT_INTERVAL);
            let stride = self.checkpoint_stride(cursor, target);
            let mut group = self.take_executor(cursor);
            let mut upload: Option<ReplayUpload>=None;
            // Growth, repeat receipts, and input sampling can fail or request
            // a retry after a submitted prefix. Ordinary fixed ticks can fail
            // here only at a GPU wait, where recovery can replay a checkpoint.
            let needs_undo = !self.arenas.is_empty()
                || self.tick_runs.iter().any(|(_, stop, control)| stop.is_some() || control.is_some())
                || sample.is_some() || self.geometry_inputs.is_some()
                || self.takes.as_ref().is_some_and(|takes| takes.canonical_inputs);
            let seconds = |tick: u32| sim.t0.as_f64() + f64::from(tick) * sim.dt.as_f64();
            let progress = vork_slang::progress::simulation(seconds(start), seconds(target));
            for step in start..target {
                #[cfg(feature = "frame-profile")]
                let _tick_profile = crate::frame_profile::event("simulation_tick", step, (sim.t0.as_f64() + f64::from(step) * sim.dt.as_f64()) as f32);
                #[cfg(test)] { cursor.replay_ticks += 1; }
                #[cfg(test)]
                if cursor.measure_tick {
                    if group.queued_tiles > 0 {
                        group.end_submission(encoder, self.timestamp_period);
                        boundary(encoder);
                    }
                    group.measuring_tick = true;
                    group.tick_sample = Some(TickSample::default());
                }
                if upload.as_ref().is_none_or(|page|step>=page.end) {
                    if let Some(progress) = &progress { progress.at(seconds(step)); }
                    // Materialize only the next measured group; the upload
                    // policy below bounds bytes independently of the clock.
                    let count=group.target;
                    upload=Some(self.replay_upload(sim,&sim.steps,false,step,target.min(step.saturating_add(count)),upload_page_bytes)?);
                }
                let page=upload.as_ref().unwrap();
                if !cursor.smoke_column_work.is_empty() {
                    let left = substep_time(sim, step, 0, 1);
                    let frame = i32::try_from(left.exact()?.scale(&self.rate.exact()).floor())?;
                    cursor.smoke_column_work = cursor.smoke_column_work.split_off(&(frame, 0));
                }
                let mut poses=self.collider_intervals(sim,step)?;
                let mut subdivisions=BTreeMap::<usize,Vec<ReplayUpload>>::new();
                for (&section,intervals) in &poses {
                    subdivisions.insert(section,self.subdivision_pages(sim,step,intervals.count()?,
                        upload_page_bytes,Some(intervals))?);
                }
                let mut transaction = contacts::Transaction::begin_tick(self, cursor, encoder, step, needs_undo)?;
                if Some(step + 1) == requested {
                    // Release the preceding frame's target before staging its successor.
                    drop(checkpoint.take());
                }
                let (resident, saved, passing) = loop {
                    let mut resident = self.reserve_resident(cursor, step + 1);
                    let mut saved = (Some(step + 1) == requested)
                        .then(|| self.reserve_snapshot(cursor, step + 1)).flatten();
                    let mut passing = (saved.is_none() && (step + 1) % stride == 0 && self.checkpoint_writer_free())
                        .then(|| self.reserve_snapshot(cursor, step + 1)).flatten();
                    let committed = transaction.attempt(cursor, encoder, |transaction, cursor, encoder| {
                        encoder.copy_buffer_to_buffer(&page.buffer,page.offset(step),&self.tick,0,16);
                        let receipt = !self.arenas.is_empty() &&
                            !(self.immutable_tick_demands && cursor.contact_storage.demands_fit);
                        cursor.contact_storage.capture_previous(encoder,self,ComputeSchedule::Simulation);
                        let schedule = cursor.contact_storage.tick_schedule.get_or_init(|| {
                            Arc::new(self.tick_runs.iter().map(|(runs, _, _)| {
                                runs.ranges.iter().map(|(_, range, _)|
                                    self.replay_run(cursor, sim.steps[range.clone()].iter())
                                ).collect()
                            }).collect())
                        }).clone();
                        if receipt || self.tick_runs.iter().any(|(_, stop, control)| stop.is_some() || control.is_some()) {
                            group.pacing.begin();
                        }
                        let mut sampled = None;
                        let outer_left = vork_time::Request::Tick(step, sim.t0.clone(), sim.dt.clone());
                        let mut sample_at = |encoder: &mut wgpu::CommandEncoder, cursor: &mut Cursor, time:&vork_time::Request, endpoint:bool| -> Result<()> {
                            if sampled.as_ref().is_none_or(|(last,was_endpoint)|last!=time || *was_endpoint!=endpoint) {
                                self.sample_inputs(encoder, cursor, time)?;
                                if !endpoint && let Some(sample) = sample.as_mut() {
                                    sample(encoder, ComputeSchedule::Simulation, time)?;
                                }
                                sampled=Some((time.clone(),endpoint));
                            }
                            Ok(())
                        };
                        let mut certified_demands = None;
                        for (section, (runs, stop, control)) in self.tick_runs.iter().enumerate() {
                          let parts=subdivisions.get(&section);
                          let count=parts.and_then(|pages|pages.last()).map_or(1,|page|page.end);
                          for index in 0..count {
                            let subpage=parts.map(|pages|&pages[pages.partition_point(|page|page.end<=index)]);
                            let slot=if subpage.is_some() {index} else {step};
                            let clock=subpage.unwrap_or(page);
                            if subpage.is_some() || !subdivisions.is_empty() {
                                encoder.copy_buffer_to_buffer(&clock.buffer,clock.offset(slot),&self.tick,0,16);
                            }
                            if let Some(control)=control {
                                control.reset(self,cursor,encoder,subpage.map(|p|(&p.buffer,p.offset(slot)+16)));
                            }
                            let sample_time=|i|poses.get(&section).map_or_else(||substep_time(sim,step,i,count),|plan|plan.endpoint(i));
                            let left=sample_time(index);
                            let right=sample_time(index+1);
                            if let Some(collider) = control.as_ref().and_then(|c| c.collider.as_ref())
                                && collider.column_candidates != 0
                            {
                                let rate = self.rate.exact();
                                let frame = i32::try_from(left.exact()?.scale(&rate).floor())?;
                                let start = vork_time::exact::Rational::from_integer(frame.into()) / &rate;
                                let end = &start + rate.recip();
                                let t0 = sim.t0.exact();
                                let dt = sim.dt.exact();
                                let first = ((start - &t0) / &dt).floor().to_integer();
                                let last = ((end - t0) / dt).ceil().to_integer();
                                let nominal = u64::try_from(last - first)?.max(1);
                                let limit = nominal.saturating_mul(u64::from(vork_std::sim::SMOKE_COLLIDER_COLUMN_LIMIT));
                                // Keep attempted work outside the tick transaction. A numerical
                                // retry restores the GPU state but still spends this frame's budget.
                                let used = cursor.smoke_column_work.entry((frame, section)).or_default();
                                let next = used.saturating_add(u64::from(collider.column_candidates));
                                ensure!(next <= limit,
                                    "smoke collider column work exceeds {limit} candidate visits in display frame {frame}; use a simpler closed collision proxy or set VORK_EXPERIMENTAL=1");
                                *used = next;
                            }
                            let iterations = runs.iterations;
                            for sweep in 1..=iterations {
                                for ((endpoint, _, reserve), run) in runs.ranges.iter().zip(&schedule[section]) {
                                    let sided;
                                    let time=match endpoint {
                                        tick_order::Sample::Start=>&left,
                                        tick_order::Sample::End=>&right,
                                        tick_order::Sample::Midpoint=>{
                                            use vork_time::exact::{Germ, Rational};
                                            let middle = (left.exact()?.value() + right.exact()?.value())
                                                / Rational::from_integer(2.into());
                                            sided = vork_time::Request::Exact(Germ::point(middle));
                                            &sided
                                        }
                                        tick_order::Sample::Incoming | tick_order::Sample::Outgoing=>{
                                            // Reuse the ordinary endpoint for a continuous sample.
                                            // A discontinuity keeps the incoming path and point distinct.
                                            if let Some(plan)=poses.get(&section) && plan.resets.contains_key(right.exact()?.value()) {
                                                let time = right.exact()?.value().clone();
                                                use vork_time::exact::Germ;
                                                sided = vork_time::Request::Exact(if *endpoint == tick_order::Sample::Incoming {
                                                    Germ::left(time)
                                                } else {
                                                    Germ::right(time)
                                                });
                                                &sided
                                            } else { &right }
                                        }
                                    };
                                    sample_at(encoder,cursor,time,*endpoint!=tick_order::Sample::Start)?;
                                    group.execute(self, encoder, cursor, run, ComputeSchedule::Simulation, DispatchInputs::Uploaded(clock, slot), boundary)?;
                                    if !reserve.is_empty() {
                                        group.end_submission(encoder, self.timestamp_period);
                                        if transaction.reserve_counted(cursor, encoder, reserve)? {
                                            group.invalidate_generation();
                                            cursor.retention_stride = None;
                                            // Grown storage changes the snapshot layout.
                                            resident = self.reserve_resident(cursor, step + 1);
                                            drop(saved.take());
                                            drop(passing.take());
                                            saved = (Some(step + 1) == requested)
                                                .then(|| self.reserve_snapshot(cursor, step + 1)).flatten();
                                            passing = (saved.is_none() && (step + 1) % stride == 0 && self.checkpoint_writer_free())
                                                .then(|| self.reserve_snapshot(cursor, step + 1)).flatten();
                                        }
                                        group.pacing.receipt();
                                    }
                                }
                                if let Some(stop) = stop.as_ref().filter(|_| sweep < iterations) {
                                    let check = iterations <= 255 || matches!(sweep, 1 | 3) || sweep % 8 == 7;
                                    if check && stop.readbacks.is_some() {
                                        #[cfg(feature = "frame-profile")]
                                        let _span = crate::frame_profile::span("sim_stop_receipt");
                                        group.end_submission(encoder, self.timestamp_period);
                                        if let Some(read) = stop.submit(self, encoder, cursor, receipt) {
                                            let done = read.matches(self, stop.equals, &mut cursor.contact_storage, &mut certified_demands)?;
                                            group.pacing.receipt();
                                            if done { break; }
                                        }
                                    }
                                }
                            }
                            if let Some(control)=control {
                                group.end_submission(encoder,self.timestamp_period);
                                let control_read=control.request(self,cursor,encoder);
                                let needs=cursor.contact_storage.requests(self,encoder)?;
                                let frames=if control.collider.is_some() {
                                    let a=outer_left.exact()?.scale(&self.rate.exact()).floor();
                                    let b=substep_time(sim,step,1,1).exact()?.scale(&self.rate.exact());
                                    let end=b.value().ceil().to_integer();
                                    u64::try_from(end-a).context("collider frame span exceeds clock capacity")?.max(1)
                                } else {1};
                                let factor=control.factor(control_read,needs.is_empty(),count,frames)?;
                                if !needs.is_empty() { return Ok((needs,(resident,saved,passing))); }
                                certified_demands = (section + 1 == self.tick_runs.len()).then(Vec::new);
                                group.pacing.receipt();
                                if factor>1 { return Err(SubstepRetry {section,index,factor,collider:control.collider.is_some()}.into()); }
                            }
                          }
                        }
                        if !subdivisions.is_empty() {encoder.copy_buffer_to_buffer(&page.buffer,page.offset(step),&self.tick,0,16);}
                        sample_at(encoder, cursor, &outer_left,false)?;
                        let needs = if let Some(needs) = certified_demands { needs } else if receipt {
                            #[cfg(feature = "frame-profile")]
                            let _span = crate::frame_profile::span("sim_growth_receipt");
                            group.end_submission(encoder, self.timestamp_period);
                            let needs = cursor.contact_storage.requests(self, encoder)?;
                            group.pacing.receipt();
                            needs
                        } else {
                            Vec::new()
                        };
                        group.pacing.finish();
                        Ok((needs, (resident, saved, passing)))
                    });
                    match committed {
                        Ok(Some(outputs))=>break outputs,
                        Ok(None)=>{},
                        Err(error)=> {
                            let retry=error.downcast::<SubstepRetry>()?;
                            let previous=subdivisions.get(&retry.section).and_then(|pages|pages.last()).map_or(1,|page|page.end);
                            let total=if retry.collider { previous.checked_add(retry.factor-1) }
                                else { previous.checked_mul(retry.factor) }
                                .context("simulation subdivision count overflow")?;
                            ensure!(u64::from(total)*28 <= self.device.limits().max_buffer_size,
                                "substep clock exceeds device capacity; reduce simulation dt or forcing");
                            if retry.collider {
                                let start = substep_time(sim,step,0,1).exact()?.value().clone();
                                let end = substep_time(sim,step,1,1).exact()?.value().clone();
                                let plan = poses.entry(retry.section).or_insert_with(|| PoseIntervals {
                                    edges: vec![start,end], resets: BTreeMap::new(),
                                });
                                plan.refine(retry.index,retry.factor);
                            }
                            let pages=self.subdivision_pages(sim,step,total,upload_page_bytes,poses.get(&retry.section))?;
                            subdivisions.insert(retry.section,pages);
                            transaction=contacts::Transaction::begin(self,cursor,encoder,contacts::Operation::Tick(step))?;
                        }
                    }
                    // An early growth receipt can leave the suffix recorded.
                    // Retire that failed interval before resetting tick attribution.
                    if group.queued_tiles > 0 {
                        group.end_submission(encoder, self.timestamp_period);
                        boundary(encoder);
                    }
                    group.invalidate_generation();
                    cursor.retention_stride = None;
                };
                cursor.simulation = Some(step + 1);
                cursor.contact_storage.publish(encoder,self);
                observe(encoder,step+1);
                if let Some(buffer) = resident {
                    self.commit_resident(encoder, cursor, step + 1, buffer);
                }
                if let Some(saved) = saved {
                    self.copy_snapshot(cursor, encoder, &saved);
                    *checkpoint = Some(saved);
                }
                if let Some(passing) = passing {
                    self.copy_snapshot(cursor, encoder, &passing);
                    self.write_on_submit(encoder, passing);
                }
                let cut = group.tick();
                #[cfg(test)]
                let cut = cut || cursor.measure_tick;
                if cut {
                    if group.queued_tiles > 0 {
                        group.end_submission(encoder, self.timestamp_period);
                        boundary(encoder);
                    }
                    group.finished();
                }
                #[cfg(test)]
                { group.measuring_tick = false; }
            }
            cursor.contact_storage.publish(encoder,self);
            report(encoder);
            cursor.executor=Some(group);
            cursor.simulation = Some(target);
            if cursor.requested.is_empty() { cursor.resident.clear(); }
        }
        Ok(())
    }
    /// Snapshot an explicitly requested output pose, never an incidental producer
    /// tick. The submission owner holds the single cursor lock through the copy,
    /// subsequent current-pose evaluation and bridge consumption.
    pub(crate) fn snapshot_placement_previous(&self, encoder: &mut wgpu::CommandEncoder) {
        for &(page, offset, size) in &self.placement_ranges {
            encoder.copy_buffer_to_buffer(&self.pages[page], offset, &self.previous[page], offset, size);
        }
    }
    pub(crate) fn commands(r: &Renderer, draws: &[install::Draw]) -> wgpu::Buffer {
        let args: Vec<_> = draws
            .iter()
            .map(|draw| wgpu::util::DrawIndexedIndirectArgs {
                index_count: draw.count,
                instance_count: draw.instances.len() as u32,
                first_index: 0,
                base_vertex: 0,
                first_instance: draw.instances.start,
            })
            .collect();
        let empty = wgpu::util::DrawIndexedIndirectArgs::default();
        init(
            &r.device,
            "compute draw commands",
            if args.is_empty() {
                bytemuck::bytes_of(&empty)
            } else {
                bytemuck::cast_slice(&args)
            },
            wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC,
        )
    }
    pub(crate) fn slot(
        &self,
        r: &Renderer,
        s: &InstalledScene,
        objects: &wgpu::Buffer,
        commands: wgpu::Buffer,
    ) -> Result<Slot> {
        ensure!(
            r.device
                .features()
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            "compute instances require INDIRECT_FIRST_INSTANCE"
        );
        let parent_values: Vec<_> = self
            .instances
            .iter()
            .map(|instance| s.objects[s.draws[instance.draw].instances.start as usize])
            .collect();
        let parents = init(
            &r.device,
            "compute parent objects",
            bytemuck::cast_slice(&parent_values),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let count = self.named_pages;
        let (map_pipeline, pipeline, groups, indices) = self
            .bridge
            .as_ref()
            .context("missing installed instance bridge")?;
        let mut owners = BTreeSet::new();
        let words = self.instances.iter().filter(|i| i.ids.is_some() && owners.insert(i.node))
            .map(|i| 2+4*u64::from(i.capacity).next_power_of_two()).sum::<u64>() + 2;
        ensure!(words*4 <= u64::from(r.device.limits().max_storage_buffer_binding_size), "instance identity table exceeds storage binding capacity");
        let errors=r.device.create_buffer(&wgpu::BufferDescriptor {label:Some("compute placement receipt and identity tables"),size:words*4,usage:wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
        let error_readback=r.device.create_buffer(&wgpu::BufferDescriptor {label:Some("compute placement errors readback"),size:8,usage:wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
        let rigid_upper = (self.rigid_upper.words > 1).then(|| r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("upper rigid shutter poses"),
            size: self.rigid_upper.words * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let mut map = None;
        let mut binds = Vec::new();
        for output in [&commands] {
            let mut entries = Vec::new();
            for i in 0..count {
                entries.push(entry(i as u32, self.pages[i].as_entire_binding()));
                entries.push(entry(
                    (count + i) as u32,
                    self.previous[i].as_entire_binding(),
                ));
            }
            entries.push(entry((count * 2) as u32, parents.as_entire_binding()));
            entries.push(entry((count * 2 + 1) as u32, objects.as_entire_binding()));
            entries.push(entry((count * 2 + 2) as u32, output.as_entire_binding()));
            entries.push(entry((count * 2 + 3) as u32, indices.as_entire_binding()));
            entries.push(entry((count * 2 + 4) as u32, errors.as_entire_binding()));
            if let Some(upper) = &rigid_upper {
                entries.push(entry((count * 2 + 5) as u32, upper.as_entire_binding()));
            }
            map = map_pipeline.as_ref().map(|p| (p.clone(), r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("map instance identities"), layout: &p.get_bind_group_layout(0), entries: &entries,
            })));
            binds.push(r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("compute instance bridge"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            }));
        }
        Ok(Slot {
            parents, errors, error_readback, map, rigid_upper,
            pipeline: pipeline.clone(),
            binds,
            groups: *groups,
            width: (*groups).min(r.device.limits().max_compute_workgroups_per_dimension),
            objects: self
                .instances
                .iter()
                .map(|i| s.draws[i.draw].instances.clone())
                .collect(),
        })
    }
    pub(crate) fn prepare_bridge(
        &mut self,
        r: &Renderer,
        draws: &[install::Draw],
        objects: &[Object],
    ) -> Result<()> {
        if self.has_instances() {
            self.bridge = Some(self.build_bridge(r, draws, objects)?);
        }
        Ok(())
    }
    fn build_bridge(
        &self,
        r: &Renderer,
        draws: &[install::Draw],
        objects: &[Object],
    ) -> Result<(
        Option<wgpu::ComputePipeline>,
        wgpu::ComputePipeline,
        u32,
        wgpu::Buffer,
    )> {
        let mut code = String::from(FINITE_WGSL);
        let count = self.named_pages;
        let storage_limit=crate::pipelines::scalar_storage_limit(&r.device.limits(),r.adapter_info.backend==wgpu::Backend::Metal,0);
        let rigid = self.rigid_upper.words > 1;
        let bindings = 2 * count as u32 + 5 + u32::from(rigid);
        ensure!(self.rigid_upper.words * 4 <= u64::from(r.device.limits().max_storage_buffer_binding_size),
            "rigid shutter pose storage exceeds device binding size");
        ensure!(
            bindings <= storage_limit,
            crate::gpu_memory::device_limit("compute instance bridge", format_args!("{bindings} storage bindings"), format_args!("{} storage bindings",storage_limit), "reduce compute buffer pool size or the number of named buffers")
        );
        for i in 0..count {
            writeln!(
                code,
                "@group(0) @binding({}) var<storage,read> current_{i}:array<u32>;\n@group(0) @binding({}) var<storage,read> previous_{i}:array<u32>;",
                i,
                count + i
            )?;
        }
        code.push_str("struct Object { model:mat4x4<f32>, previous_model:mat4x4<f32>, next_model:mat4x4<f32>, opacity:vec4<f32>, material_index:vec4<u32>, metadata:vec4<u32> };\nstruct Args { indices:u32, instances:u32, first:u32, base:i32, object:u32 };\n");
        code.push_str(&crate::object_abi::wgsl("GpuObject"));
        code.push_str("fn affine_rows(m:mat4x4<f32>)->mat3x4<f32> { let t=transpose(m); return mat3x4<f32>(t[0],t[1],t[2]); }\n");
        writeln!(
            code,
            "@group(0) @binding({}) var<storage,read> parents:array<Object>;\n@group(0) @binding({}) var<storage,read_write> objects:array<GpuObject>;\n@group(0) @binding({}) var<storage,read_write> commands:array<Args>;",
            count * 2,
            count * 2 + 1,
            count * 2 + 2
        )?;
        writeln!(
            code,
            "@group(0) @binding({}) var<storage,read> source_indices:array<u32>;",
            count * 2 + 3
        )?;
        let mut indices: Vec<u32> = self
            .instances
            .iter()
            .flat_map(|instance| {
                instance
                    .indices
                    .iter()
                    .zip(draws[instance.draw].instances.clone())
                    .flat_map(|(&source, object)| {
                        [source, objects[object as usize].opacity[1] as u32, objects[object as usize].metadata[2]]
                    })
            })
            .collect();
        // Draws can partition one instance table by animation phase. The
        // previous row's draw owns its sampled parent at the previous time.
        let mut parents_by_node = std::collections::BTreeMap::new();
        for (parent, instance) in self.instances.iter().enumerate().filter(|(_,i)|i.ids.is_some()) {
            let base = *parents_by_node.entry(instance.node).or_insert_with(|| {
                let base = indices.len();
                indices.resize(base + instance.capacity as usize, parent as u32);
                base
            });
            for &row in &instance.indices { indices[base + row as usize] = parent as u32; }
        }
        let indices = init(
            &r.device,
            "compute source instance indices",
            bytemuck::cast_slice(&indices),
            wgpu::BufferUsages::STORAGE,
        );
        writeln!(code,"@group(0) @binding({}) var<storage,read_write> placement_errors:array<atomic<u32>>;",count*2+4)?;
        if rigid {
            writeln!(code, "@group(0) @binding({}) var<storage,read> rigid_upper:array<u32>;", count*2+5)?;
            code.push_str(crate::rigid_publication::SHADER);
        }
        let mut mapping = String::new();
        let mut next_table = 2u64;
        let mut tables = std::collections::BTreeMap::new();
        if self.instances.iter().any(|i| i.ids.is_some()) { code.push_str(crate::row_identity::HASH); }
        let mut offset = 0;
        for instance in &self.instances {
            // Pose/material grouping partitions the original transform domain.
            writeln!(
                code,
                "fn source_{}(i:u32)->u32 {{ return source_indices[({offset}u+i)*3u]; }}",
                instance.draw
            )?;
            offset += instance.indices.len();
            if let Some(pose) = &instance.rigid {
                pose.shader(&mut code, instance.draw)?;
            }
            for previous in [false, true] {
                let prefix = if previous { "previous" } else { "current" };
                if let Some(ids) = &instance.ids {
                    writeln!(code,"fn id_{prefix}_{}(row:u32)->u32 {{",instance.draw)?;
                    for span in &ids.spans {
                        writeln!(code,"if(row>={}u && row<{}u) {{return {prefix}_{}[{}u+row-{}u];}}",span.first,span.first+span.count,span.page,span.offset,span.first)?;
                    }
                    code.push_str("return 0u;}\n");
                }
                for (column, binding) in instance.trs.iter().enumerate() {
                    if let Some(binding) = binding {
                        writeln!(code,"fn load_{prefix}_draw_{}_{}(word:u32)->f32 {{",instance.draw,column)?;
                        for span in &binding.spans {
                            let first = span.first * binding.width;
                            let end = (span.first + span.count) * binding.width;
                            writeln!(code,"if(word >= {first}u && word < {end}u) {{ return bitcast<f32>({prefix}_{}[{}u+word-{first}u]); }}",span.page,span.offset)?;
                        }
                        code.push_str("return 0.; }\n");
                    }
                }
                let vector = |column:usize,width:u32,default:&str| {
                    if instance.trs[column].is_none() { return default.to_owned(); }
                    format!("vec{width}<f32>({})",(0..width).map(|component|
                        format!("load_{prefix}_draw_{}_{}(i*{width}u+{component}u)",instance.draw,column)).collect::<Vec<_>>().join(","))
                };
                let t=vector(0,3,"vec3<f32>(0.)");
                let q=vector(1,4,"vec4<f32>(0.,0.,0.,1.)");
                let scale=vector(2,3,"vec3<f32>(1.)");
                let pose = if !previous && instance.rigid.is_some() {
                    format!("let posed=rigid_pose_{}(i,seed_t,normalize(raw_q)); if(!posed.valid) {{ atomicOr(&placement_errors[0],2u); return mat4x4<f32>(vec4(1.,0.,0.,0.),vec4(0.,1.,0.,0.),vec4(0.,0.,1.,0.),vec4(0.,0.,0.,1.)); }} let t=posed.origin; let q=posed.rotation;", instance.draw)
                } else {
                    "let t=seed_t; let q=normalize(raw_q);".to_string()
                };
                writeln!(code,"fn matrix_{prefix}_{}(i:u32)->mat4x4<f32> {{
                    let seed_t={t}; let raw_q={q}; let s={scale};
                    let q_length=dot(raw_q,raw_q);
                    if(!finite3(seed_t) || !finite3(s) || !finite4(raw_q) || !finite_f32(q_length) || !(abs(q_length-1.)<=0.001)) {{
                        atomicOr(&placement_errors[0],2u);
                        return mat4x4<f32>(vec4(1.,0.,0.,0.),vec4(0.,1.,0.,0.),vec4(0.,0.,1.,0.),vec4(0.,0.,0.,1.));
                    }}
                    {pose}
                    let x=q.x; let y=q.y; let z=q.z; let w=q.w;
                    return mat4x4<f32>(
                        vec4<f32>(vec3<f32>(1.-2.*(y*y+z*z),2.*(x*y+w*z),2.*(x*z-w*y))*s.x,0.),
                        vec4<f32>(vec3<f32>(2.*(x*y-w*z),1.-2.*(x*x+z*z),2.*(y*z+w*x))*s.y,0.),
                        vec4<f32>(vec3<f32>(2.*(x*z+w*y),2.*(y*z-w*x),1.-2.*(x*x+y*y))*s.z,0.),
                        vec4<f32>(t,1.)); }}",instance.draw)?;
            }
        }
        writeln!(code, "fn update(i:u32) {{")?;
        let mut groups = 1;
        let mut id_offset = 0;
        for (parent_index, instance) in self.instances.iter().enumerate() {
            let draw = &draws[instance.draw];
            let capacity = draw.instances.end - draw.instances.start;
            groups = groups.max(capacity.div_ceil(constants::PROGRAM_WORKGROUP));
            let identity = instance.indices.iter().copied().eq(0..capacity);
            let source_live = instance
                .count
                .as_ref()
                .map(|b| {
                    let sp = &b.spans[0];
                    format!(
                        "min(current_{}[{}u],{}u)",
                        sp.page, sp.offset, instance.capacity
                    )
                })
                .unwrap_or(format!("{}u", instance.capacity));
            if let Some(binding)=&instance.count {
                let span=&binding.spans[0];
                writeln!(code,"if(i==0u && current_{}[{}u]>{}u) {{ atomicOr(&placement_errors[0],1u); }}",span.page,span.offset,instance.capacity)?;
            }
            let previous_live=source_live.replace("current_","previous_");
            let prior = if instance.ids.is_some() {
                let slots = 2*u64::from(instance.capacity).next_power_of_two();
                groups = groups.max(instance.capacity.div_ceil(constants::PROGRAM_WORKGROUP));
                let first = !tables.contains_key(&instance.node);
                let table_base = *tables.entry(instance.node).or_insert_with(|| {
                    let base = next_table;
                    next_table += 2*(slots+1);
                    base
                });
                if first { for (prefix, live, base) in [("previous",&previous_live,table_base),("current",&source_live,table_base+slots+1)] {
                    let read = format!("id_{prefix}_{}",instance.draw);
                    let claim = crate::row_identity::claim("placement_errors",base,slots,live,&format!("{read}(entry-1u)"),"atomicOr(&placement_errors[0],4u);");
                    writeln!(mapping,"if(row<{live}) {{let id={read}(row);{claim}}}")?;
                }}
                let other = format!("id_previous_{}(entry-1u)",instance.draw);
                let lookup = crate::row_identity::lookup("placement_errors",table_base,slots,&previous_live,&other,"prior=entry-1u;");
                format!("var prior=0xffffffffu;if(source<{source_live}) {{let id=id_current_{}(source);{lookup}}}",instance.draw)
            } else { "let prior=source;".into() };
            let birth_pose = if instance.ids.is_some() { "mat3x4<f32>()" } else { "value.model" };
            let previous_parent = parents_by_node.get(&instance.node)
                .map_or_else(|| "parent".into(), |base| format!("parents[source_indices[{base}u+prior]]"));
            let live = if identity {
                format!("min({source_live},{capacity}u)")
            } else {
                format!("{capacity}u")
            };
            writeln!(
                code,
                "if(i < {capacity}u) {{ let o={}u+i; let parent=parents[{parent_index}u]; var value:GpuObject; value.opacity=vec2(parent.opacity.x,f32(source_indices[({id_offset}u+i)*3u+1u])); value.material_index=parent.material_index.x; value.metadata=parent.metadata.xy; value.reserved=source_indices[({id_offset}u+i)*3u+2u]; let source=source_{}(i); value.padding=vec2(parent.material_index.y,source); if(source >= {source_live}) {{ value.metadata.y=0u; }} var model=parent.model; if(source < {source_live}) {{ model=parent.model * matrix_current_{}(source); }} if(!finite4(model[0]) || !finite4(model[1]) || !finite4(model[2]) || !finite4(model[3])) {{ atomicOr(&placement_errors[0],2u); value.metadata.y=0u; model=mat4x4<f32>(vec4(1.,0.,0.,0.),vec4(0.,1.,0.,0.),vec4(0.,0.,1.,0.),vec4(0.,0.,0.,1.)); }} value.model=affine_rows(model); value.next_model=affine_rows(model); value.previous_model={birth_pose}; {prior} if(source < {source_live} && prior < {previous_live}) {{ value.previous_model=affine_rows({previous_parent}.previous_model * matrix_previous_{}(prior)); }} let det=dot(model[0].xyz,cross(model[1].xyz,model[2].xyz)); if(!finite_f32(det)) {{ atomicOr(&placement_errors[0],2u); }} if(det==0. || !finite_f32(det)) {{ value.metadata.y=0u; }} objects[o]=value; if(i==0u) {{ commands[{}u].instances={live}; }} }}",
                draw.instances.start, instance.draw, instance.draw, instance.draw, instance.draw
            )?;
            id_offset += instance.indices.len();
        }
        let width = groups.min(r.device.limits().max_compute_workgroups_per_dimension);
        writeln!(
            code,
            "}}\n@compute @workgroup_size({0}) fn vork_entry(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {{ let g=group.y*{width}u+group.x; if(g<{groups}u) {{ update(g*{0}u+lane); }} }}",
            constants::PROGRAM_WORKGROUP
        )?;
        let mut types = vec![Some(true); count * 2 + 1];
        types.extend([Some(false), Some(false), Some(true), Some(false)]);
        if rigid { types.push(Some(true)); }
        let pipeline = pipeline_layout(r, &code, "compute instance bridge", &types, "vork_entry");
        let map = if mapping.is_empty() {None} else {
            writeln!(code,"@compute @workgroup_size({0}) fn map_ids(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32) {{let row=(g.y*{width}u+g.x)*{0}u+lane;{mapping}}}",constants::PROGRAM_WORKGROUP)?;
            Some(pipeline_layout(r,&code,"map instance identities",&types,"map_ids"))
        };
        Ok((map, pipeline, groups, indices))
    }
}
impl Slot {
    pub(crate) fn parent_offset(&self, object: usize) -> Option<u64> {
        self.objects
            .iter()
            .position(|range| range.start == object as u32)
            .map(|index| (index * std::mem::size_of::<Object>()) as u64)
    }
    pub(crate) fn set_rigid_weight(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, weight: f32) {
        let Some(upper) = &self.rigid_upper else { return; };
        if weight == 0. {
            encoder.clear_buffer(upper, 0, Some(4));
        } else {
            let parameter = init(device, "rigid shutter weight", &weight.to_le_bytes(), wgpu::BufferUsages::COPY_SRC);
            encoder.copy_buffer_to_buffer(&parameter, 0, upper, 0, 4);
        }
    }
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some((pipeline, bind)) = &self.map {
            encoder.clear_buffer(&self.errors,8,None);
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0,bind,&[]);
            pass.dispatch_workgroups(self.width,self.groups.div_ceil(self.width),1);
        }
        for bind in &self.binds {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind, &[]);
            let groups = self.groups;
            let width = groups.min(self.width);
            pass.dispatch_workgroups(width, groups.div_ceil(width), 1);
        }
    }
}
// Explicit layouts preserve declared bindings even when Slang eliminates unused accessors.
pub(crate) fn pipeline_layout(
    r: &Renderer,
    source: &str,
    label: &str,
    types: &[Option<bool>],
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let bindings: Vec<_> = types.iter().enumerate().map(|(index, ty)| (index as u32, *ty)).collect();
    pipeline_layout_explicit(r, source, label, &bindings, entry_point)
}
fn pipeline_layout_explicit(
    r: &Renderer, source: &str, label: &str, types: &[(u32, Option<bool>)], entry_point: &str,
) -> wgpu::ComputePipeline {
    dispatch_pipeline(&r.device, &r.compiler, source, label, types, entry_point)
}
fn dispatch_pipeline(device: &wgpu::Device, compiler: &pipelines::Compiler,
    source: &str, label: &str, types: &[(u32, Option<bool>)], entry_point: &str,
) -> wgpu::ComputePipeline {
    let entries: Vec<_> = types
        .iter()
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding: *binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: ty.map_or(wgpu::BufferBindingType::Uniform, |read_only| {
                    wgpu::BufferBindingType::Storage { read_only }
                }),
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    let group = device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        });
    let layout = device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
    let module = crate::timing::shader_module(device, wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    compiler.compute(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: compiler.cache(),
    })
}

// Offset each physical dispatch in the authored thread domain. Every tile is
// independent; the entry guard runs before addition to avoid u32 wrap at the edge.
fn dispatch_tiles(groups: [u32; 3], limit: u32) -> Vec<([u32; 3], [u32; 4])> {
    let mut tiles = Vec::new();
    for z in (0..groups[2]).step_by(limit as usize) {
        for y in (0..groups[1]).step_by(limit as usize) {
            for x in (0..groups[0]).step_by(limit as usize) {
                tiles.push((
                    [
                        (groups[0] - x).min(limit),
                        (groups[1] - y).min(limit),
                        (groups[2] - z).min(limit),
                    ],
                    [x * constants::PROGRAM_WORKGROUP, y, z, 0],
                ));
            }
        }
    }
    tiles
}

fn nominal_frame(time:&vork_time::Request,fps:vork_time::Time,frames:u32)->Result<u32> {
    Ok(time.exact()?.scale(&vork_time::exact::decimal(&fps.to_string())?).floor_clamped(0,i64::from(frames)-1)? as u32)
}

/// Typed element access over the shared tightly packed storage pages.
pub(crate) fn typed_element_accessors(header: &mut String, binding: &str, kind: v2::BufferType, writable: bool) -> Result<()> {
    bounded_element_accessors(header, binding, kind, writable, &format!("{binding}_count"))
}

fn bounded_element_accessors(header: &mut String, binding: &str, kind: v2::BufferType, writable: bool, bound: &str) -> Result<()> {
    use vork_scene::v2::BufferType::*;
    let (ty, width, decode, encode) = match kind {
        F32 => ("float", 1, "asfloat", "asuint"),
        I32 => ("int", 1, "asint", "asuint"),
        U32 => ("uint", 1, "", ""),
        Vec2 => ("float2", 2, "asfloat", "asuint"),
        Vec3 => ("float3", 3, "asfloat", "asuint"),
        Vec4 => ("float4", 4, "asfloat", "asuint"),
        Ivec2 => ("int2", 2, "asint", "asuint"),
        Ivec3 => ("int3", 3, "asint", "asuint"),
        Ivec4 => ("int4", 4, "asint", "asuint"),
        Uvec2 => ("uint2", 2, "", ""),
        Uvec3 => ("uint3", 3, "", ""),
        Uvec4 => ("uint4", 4, "", ""),
        Mat4 => ("VorkMat4", 16, "asfloat", "asuint"),
    };
    // Column vectors preserve the scene buffer's column-major matrix layout.
    if matches!(kind, Mat4) && !header.contains("struct VorkMat4") {
        header.push_str("#ifndef VorkMat4_DEFINED\n#define VorkMat4_DEFINED\nstruct VorkMat4 { float4 c0; float4 c1; float4 c2; float4 c3; };\n#endif\n");
    }
    writeln!(
        header,
        "{ty} {binding}_load(uint i) {{ {ty} value; if(i >= {bound}) return ({ty})0;"
    )?;
    for word in 0..width {
        let field = if width == 1 {
            String::new()
        } else if width == 16 {
            format!(".c{}[{}]", word / 4, word % 4)
        } else {
            format!("[{word}]")
        };
        writeln!(
            header,
            "value{field} = {decode}(_vork_{binding}_load(i*{width}+{word}));"
        )?;
    }
    writeln!(header, "return value; }}")?;
    if !writable { return Ok(()); }
    writeln!(header, "void {binding}_store(uint i, {ty} value) {{ if(i >= {bound}) return;")?;
    for word in 0..width {
        let field = if width == 1 {
            String::new()
        } else if width == 16 {
            format!(".c{}[{}]", word / 4, word % 4)
        } else {
            format!("[{word}]")
        };
        writeln!(
            header,
            "_vork_{binding}_store(i*{width}+{word}, {encode}(value{field}));"
        )?;
    }
    header.push_str("}\n");
    Ok(())
}

#[cfg(all(test, vork_private_tests))]
include!("../compute_tests_private.rs");

#[cfg(test)]
#[path = "../cloth_tests.rs"]
mod cloth_rim_tests;

#[cfg(test)]
#[path = "../compute_declarations_tests.rs"]
mod compute_declarations_tests;

#[cfg(test)]
include!("../compute_unit_tests.rs");

#[cfg(test)]
#[path = "../gi_field_budget_tests.rs"]
mod gi_field_budget_tests;
