//! The callable bank is input until the selected surface finishes evaluating.
//! Returning the closure reuses the same storage, including the AOV tail.
use super::*;

/// The unit's output record contains only its reflected AOV handles.
fn native_callable(program: &Program) -> Result<Native> {
    let abi = Abi { aov_count: program.inputs.aov_count(), ..super::abi() };
    native(&abi, std::slice::from_ref(program), program.capabilities.physical_hair, false)
}

/// Assemble direct and SBT declarations from the same evaluator source.
pub(crate) struct DirectDispatch {
    imports: String,
    cases: String,
    payload: &'static str,
}

impl DirectDispatch {
    pub(crate) fn new(module: &str, payload: &'static str) -> Self {
        Self { imports: format!("import {module};\n"), cases: String::new(), payload }
    }

    pub(crate) fn add(&mut self, shell: &mut Native, unit: &Native, slot: usize,
        source: impl FnOnce(&str) -> String) -> Result<()> {
        for (name, source) in &unit.modules {
            if !shell.modules.iter().any(|(id, _)| id == name) {
                shell.modules.push((name.clone(), source.clone()));
            }
        }
        shell.include.extend(unit.include.iter().cloned());
        shell.inputs.extend(unit.inputs.iter().cloned());
        shell.identities.extend(unit.identities.clone());
        let name = format!("direct_path_slot_{slot}");
        let body = source(&format!("public void {name}"));
        let body = crate::forward_variant::variant_module(0, false, false, true, None, &body);
        shell.modules.push((name.clone(), body));
        writeln!(self.imports, "import {name};")?;
        writeln!(self.cases, "case {slot}: {name}(data); break;")?;
        Ok(())
    }

    pub(crate) fn finish(self, shell: &mut Native) -> Result<()> {
        let Self { mut imports, cases, payload } = self;
        ensure!(!cases.is_empty(), "stage has no {payload} callable");
        writeln!(imports, "public void direct_path_call(uint slot, inout {payload} data) {{switch(slot) {{{cases} default: CallShader(slot,data);}}}}")?;
        shell.modules.push(("direct_dispatch".into(), imports));
        Ok(())
    }
}

pub(crate) const CALLABLE_ENTRY: &str = r#"[shader("callable")] void path_material"#;

impl Programs {
    fn callable_variants(&self) -> (Vec<usize>, Vec<usize>) {
        let coverage = self.compiled.iter().any(|p| p.capabilities.opacity);
        let coverage_units = self.compiled.iter().enumerate()
            .filter_map(|(i, p)| (crate::proofs::Group::Coverage.disabled() || (coverage && (p.capabilities.opacity || p.capabilities.hair))).then_some(i))
            .collect();
        // One callable serves every installed instance of this program. Tracked
        // inputs are unknown in the proof; an edit changing these facts reinstalls.
        let mut emits = vec![crate::proofs::Group::Constant.disabled(); self.compiled.len()];
        for (instance, &index) in &self.instances {
            let facts = self.bound.get(instance).map_or(&self.compiled[index].capabilities, |bound| &bound.facts.transport.capabilities);
            emits[index] |= facts.emission;
        }
        let emission_units = emits.into_iter().enumerate()
            .filter_map(|(i, emits)| emits.then_some(i)).collect();
        (coverage_units, emission_units)
    }

    fn lit_units(&self) -> impl Iterator<Item = usize> + '_ {
        self.compiled.iter().enumerate()
            .filter_map(|(index, program)| program.capabilities.lit.then_some(index))
    }

    pub(crate) fn has_surface_programs(&self) -> bool { !self.compiled.is_empty() }

    pub(crate) fn callable_count(&self) -> u32 {
        let (coverage, emission) = self.callable_variants();
        (self.compiled.len() + coverage.len() + emission.len() + self.lit_units().count()) as u32
    }

    /// Coverage, emission and lit callable indices preceding the reflected input block.
    pub(crate) fn callable_slots(&self) -> Vec<[u32; 3]> {
        let mut slots = vec![[u32::MAX; 3]; self.compiled.len()];
        let (coverage, emission) = self.callable_variants();
        let mut next = self.compiled.len() as u32;
        for (column, programs) in [coverage, emission, self.lit_units().collect()].into_iter().enumerate() {
            for program in programs {
                slots[program][column] = next;
                next += 1;
            }
        }
        slots
    }

    pub(crate) fn path_stages(&self, slots: Option<&[usize]>, direct_surface: bool, lit_reads_direction: bool) -> Result<(Native, Vec<Option<Native>>)> {
        let mut abi = abi();
        abi.aov_count = 0;
        let c = abi.context_vec4s();
        let k = abi.closure_vec4s();
        let a = abi.aov_count.max(1);
        let aov_count = abi.aov_count;
        let position_limit = vork_slang::registry::SURFACE_PROOF_POSITION_LIMIT;
        let answer = k + aov_count;
        let mesh_bank = answer.max(9);
        let scale = abi.context_components();
        let input = (scale + 1).div_ceil(4);
        let scale_slot = format!("bank[{}][{}]", scale / 4, scale % 4);
        let payload = format!("#ifndef VORK_ATTRIBUTES
            #define VORK_ATTRIBUTES 0
            #endif
            public struct SurfaceCall {{
            public uint4 request;
            // The callee consumes the scale, context and attributes before writing the closure.
            #ifdef VORK_MESH_SURFACE_CALLS
            public float4 bank[{mesh_bank}];
            #elif {input}+3*VORK_ATTRIBUTES > {answer}
            public float4 bank[{input}+3*VORK_ATTRIBUTES];
            #else
            public float4 bank[{answer}];
            #endif
        }};
        public struct MeshEmissionCall {{
            public float local_z;
            public uint4 hit;
            public float4 point;
            public float4 ray;
        }};
        public struct MeshCoverageCall {{
            public MeshEmissionCall sample;
            public float4 rows[3];
        }};");
        let lit_payload = |direction: bool| {
            let direction_slot = usize::from(direction);
            let lit_bank = (c + 2 + direction_slot).max(k);
            // AMD's Vulkan compiler returns a raygen's largest callable payload in registers
            // at every call. The lit request therefore matches SurfaceCall: the surface
            // request and lighting vectors go in, and the closure comes back.
            let lit_mesh_bank = k.max(11 + direction_slot);
            format!("public struct LitCall {{
            // One vector in both thread-local and structured-buffer payload layouts.
            public uint4 header;
            #ifdef VORK_MESH_SURFACE_CALLS
            public float4 bank[{lit_mesh_bank}];
            #else
            #ifdef VORK_HIT_ATTRIBUTE_TABLE
            public uint buffer, count, instance_row;
            public uint3 corner;
            public float3 weights;
            public float4 db;
            public uint surface_gradient;
            #elif VORK_ATTRIBUTES > 0
            public float4 attributes[3*VORK_ATTRIBUTES];
            #endif
            // The input context and lighting have been consumed when the closure returns.
            public float4 bank[{lit_bank}];
            #endif
        }};")
        };
        // Both material entry points receive the same shape, ray and world position.
        let callable_triangle = r#"    HitTriangle triangle;
    var bary=data.bank[1].xy;
#ifdef VORK_NATIVE_CURVES
    if((id.x&0x40000000u)!=0u && (id.x&0x80000000u)==0u) {
        let instance=id.x&0x3fffffffu;
        let model=object_model(id.z);
        let local=mul((float3x3)inverse,data.bank[8].xyz-model[3].xyz);
        triangle=curve_surface_plane<RayGeometry>(geom,instance,id.z,id.y,data.bank[1].x,
            local,data.bank[2].xyz,inverse,bary);
    } else
#endif
    if((id.x&0x80000000u)!=0u)
        triangle=gaussian_local_triangle<RayGeometry>(geom,id.x&0x7fffffffu,id.y,id.z,inverse,mul((float3x3)inverse,data.bank[8].xyz-object_model(id.z)[3].xyz));
    else triangle=hit_triangle<RayGeometry>(geom,id.x,id.y,id.z,inverse);
"#;
        let geometry = r#"[[vk::binding(12,0)]] StructuredBuffer<uint> mesh_words : register(t7);
#if defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)
#define mesh_buffers staged_hit_buffers
#elif defined(VORK_METAL)
[[vk::binding(0,3)]] ParameterBlock<RayHitBuffersTable> mesh_buffers : register(VORK_HIT_REGISTER);
#else
[[vk::binding(0,3)]] StructuredBuffer<uint> mesh_buffers[REG_RAY_HIT_BUFFERS];
#endif"#;
        // In Vulkan's direct stage every inlined surface imports one authored API
        // module. It must hold the largest material-local result in this bank.
        let shared_aovs = if direct_surface {
            self.compiled.iter().map(|p| p.inputs.aov_count()).max().unwrap_or(0)
        } else { 0 };
        let shell_abi = Abi { aov_count: shared_aovs, ..abi.clone() };
        let mut shell = native(&shell_abi, &[], self.physical_hair, false)?;
        let pack = pack_surface_context(&abi);
        let lit_pack = pack.replace("s.closure.geometry_normal", "s.normal");
        let lit_unpack = abi.unpack_closure_slang("o.closure", "v.object");
        let unpack = abi.unpack_closure_slang("o.closure", "v.object") + CLAMPS;
        let (coverage_units, emission_units) = self.callable_variants();
        shell.capabilities.lit_reads_direction = lit_reads_direction;
        shell.modules.push(("surface_call".into(),payload.clone()));
        shell.modules.push(("lit_call".into(), lit_payload(lit_reads_direction)));
        let mesh_direction = if lit_reads_direction { "data.bank[11]=float4(lighting.direct_direction,0.);" } else { "" };
        let context_direction = if lit_reads_direction { format!("data.bank[{}]=float4(lighting.direct_direction,0.);", c + 2) } else { String::new() };
        shell.code = format!(r#"import vork_constants;
import material;
import frame;
import stream;
import closure;
import surface;
import surface_call;
import lit_call;
#ifdef VORK_METAL
#define CallShader(slot,data) data=metal_path_call(slot,data,vork_table_args)
#endif
struct Programs : IProgram {{
#ifdef VORK_MESH_SURFACE_CALLS
    override static bool mesh_lit_call() {{return true;}}
#endif
    static const bool surface = true;
    static const bool coverage = true;
    static bool mesh_request(uint program,uint instance,uint primitive,uint object,float3 location,float3 direction,float2 pixel,float3x3 normal_matrix,bool emission,out float4 result) {{
        result=float4(0.);
        if(program==0u) return false;
        #ifdef VORK_PROGRAM_TRACE
        return false;
        #endif
        MeshEmissionCall q;
        q.hit=uint4(instance,primitive,object,asuint(vork_path_wavelength));
        q.point=float4(location.xy,pixel);
        q.local_z=location.z;
        q.ray=float4(direction,material_texture_scale);
        if(emission) {{
            let slot=material_words[material_records[material_record(object)].tag.w-1u];
            if(slot==0xffffffffu) {{
                // A glTF unlit record transfers base color to emission after surface evaluation.
                return (material_records[material_record(object)].tag.z&REG_FLAG_GLTF_UNLIT)==0u;
            }}
            CallShader(slot,q);
            result=q.ray;
            return true;
        }}
        if(!coverage) return false;
        let slot=material_words[material_records[material_record(object)].tag.w-2u];
        if(slot==0xffffffffu) {{result.w=1.;return true;}}
        MeshCoverageCall cov;
        cov.sample=q;
        [ForceUnroll] for(uint i=0;i<3u;i++) cov.rows[i]=float4(normal_matrix[i],0.);
        CallShader(slot,cov);
        result.w=cov.sample.ray.w;
        return true;
    }}
    static const bool lobes = true;
    static const bool lit = false;
    static const bool lit_reflects = false;
#ifdef VORK_LIT_DIRECTION
    static const bool lit_reads_direction = {lit_reads_direction};
#endif
    static bool gradient_material(uint object) {{ return (material_records[material_record(object)].tag.z & REG_FLAG_SURFACE_DIFFERENTIALS) != 0u; }}
    static bool lit_material(Varying v) {{
        let record=material_records[material_record(v.object)];
        return (record.tag.z&REG_FLAG_LIT_HOOK)!=0u;
    }}
    static Surface apply_lit(Varying v, Surface s, Coordinates k, SurfaceLighting lighting) {{
        let record=material_records[material_record(v.object)];
        #ifdef VORK_MESH_SURFACE_CALLS
        // The lit unit rebuilds this hit exactly as its surface unit does.
        LitCall data = {{}};
        data.header=uint4(record.tag.w,0u,0u,0u);
        data.bank[0]=asfloat(uint4(k.triangle_id,v.object,asuint(vork_path_wavelength)));
        data.bank[1]=k.bary_pixel;
        data.bank[2]=float4(-k.incoming,material_texture_scale);
        [ForceUnroll] for(uint i=0;i<3;i++) data.bank[3+i]=float4(k.normal_matrix[i],v.rest[i]);
        data.bank[6]=float4(s.normal,0.);
        data.bank[7]=float4(k.material_filter,0.);
        data.bank[8]=float4(v.world,float(s.front_facing));
        data.bank[9]=float4(lighting.color,lighting.alpha);
        data.bank[10]=float4(lighting.direct,0.);
        {mesh_direction}
        #else
        surface_material_context(v,k);
        let true_normal=coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);
        float4 a[{c}]={{}};
        {lit_pack}
        LitCall data;
        data.header=uint4(record.tag.w,asuint(material_texture_scale),0u,0u);
        [ForceUnroll] for(uint i=0;i<{c};++i) data.bank[i]=a[i];
        #ifdef VORK_HIT_ATTRIBUTE_TABLE
        data.buffer=attribute_buffer;
        data.count=attribute_count;
        data.instance_row=attribute_instance_row;
        data.corner=attribute_corner;
        data.weights=attribute_weights;
        data.db=attribute_db;
        data.surface_gradient=uint(attribute_surface_gradient);
        #elif VORK_ATTRIBUTES > 0
        data.header.z=attribute_instance_row;
        [ForceUnroll] for(uint i=0;i<VORK_ATTRIBUTES;i++) {{
            data.attributes[i]=material_attributes[i];
            data.attributes[i+VORK_ATTRIBUTES]=material_attribute_dx[i];
            data.attributes[i+2*VORK_ATTRIBUTES]=material_attribute_dy[i];
        }}
        #endif
        data.bank[{c}]=float4(lighting.color,lighting.alpha);
        data.bank[{c}+1]=float4(lighting.direct,0.);
        {context_direction}
        #endif
        let packed=(record.tag.z&REG_FLAG_CONSTANT_SURFACE)!=0u ? 4u*{k}u : 0u;
        let optical=(record.tag.z&REG_FLAG_CONSTANT_BOUNDARY)!=0u ? OPTICAL_WORDS : 0u;
        CallShader(material_words[record.tag.w-3u-packed-optical],data);
        float4 r[{k}];
        [ForceUnroll] for(uint i=0;i<{k};++i) r[i]=data.bank[i];
        var o=s;
        o.weight=1.;o.lobes=1u;
        o.closure=closure_defaults(s.normal,v.TANGENT.xyz);
        {lit_unpack}
        o.closure.geometry_opacity=s.closure.geometry_opacity;
        o.closure.transmission_weight=0.;
        return o;
    }}
    static Surface apply(Varying v, Surface s, Coordinates k, Lobe lobe) {{
        let record = material_records[material_record(v.object)];
        if (record.tag.x == 0u) return s;
        // The interval proof uses this same POSITION domain. Outside it,
        // including unordered coordinates, execute the original material.
        if ((record.tag.z & REG_FLAG_CONSTANT_SURFACE) != 0u && all(abs(v.world)<={position_limit:e}f)) {{
            float4 r[{k}];
            let optical=(record.tag.z & REG_FLAG_CONSTANT_BOUNDARY) != 0u ? OPTICAL_WORDS : 0u;
            let base=record.tag.w-2u-optical-4u*{k}u;
            [unroll] for(uint i=0;i<{k}u;++i) {{
                let w=base+4u*i;
                r[i]=asfloat(uint4(material_words[w],material_words[w+1u],material_words[w+2u],material_words[w+3u]));
            }}
            var o=s;
            for (uint i=0; i<{aov_count}; ++i) o.aovs[i]=float4(0.);
            o.closure=closure_defaults(s.closure.geometry_normal,v.TANGENT.xyz);
            {unpack}
            return o;
        }}
        SurfaceCall data = {{}};
        #ifdef VORK_MESH_SURFACE_CALLS
        data.bank[0]=asfloat(uint4(k.triangle_id,v.object,asuint(vork_path_wavelength)));
        data.bank[1]=k.bary_pixel;
        data.bank[2]=float4(-k.incoming,material_texture_scale);
        [ForceUnroll] for(uint i=0;i<3;i++) data.bank[3+i]=float4(k.normal_matrix[i],v.rest[i]);
        data.bank[6]=float4(s.closure.geometry_normal,0.);
        data.bank[7]=float4(k.material_filter,0.);
        data.bank[8]=float4(v.world,float(s.front_facing));
        data.request=uint4(record.tag.w,lobe.index,asuint(lobe.u),material_output_offset);
        #else
        let true_normal = coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);
        float4 a[{c}] = {{}};
        {pack}
        [ForceUnroll] for (uint i=0; i<{c}; ++i) data.bank[i] = a[i];
        data.request = uint4(record.tag.w,lobe.index,asuint(lobe.u),0);
        data.{scale_slot} = material_texture_scale;
        #if VORK_ATTRIBUTES > 0
        data.request.w = attribute_instance_row;
        [ForceUnroll] for (uint i=0; i<VORK_ATTRIBUTES; ++i) {{
            data.bank[{input}+i] = material_attributes[i];
            data.bank[{input}+i+VORK_ATTRIBUTES] = material_attribute_dx[i];
            data.bank[{input}+i+2*VORK_ATTRIBUTES] = material_attribute_dy[i];
        }}
        #endif
        #endif
        #ifdef VORK_DIRECT_SURFACE
        direct_path_call(record.tag.x-1u,data);
        #else
        CallShader(record.tag.x-1u,data);
        #endif
        var o = s;
        [ForceUnroll] for (uint i=0; i<{aov_count}; ++i) o.aovs[i] = data.bank[{k}+i];
        if (data.request.x == 3u) {{
            o.hair0=data.bank[0]; o.hair1=data.bank[1];
            o.is_hair=true && data.bank[2].w!=0.; o.strand=v.TANGENT.xyz;
            o.closure.specular_weight=0.; o.closure.coat_weight=0.; o.closure.fuzz_weight=0.;
            o.closure.base_color=data.bank[2].xyz; o.closure.base_weight=select(o.is_hair,0.,1.);
            o.closure.base_metalness=0.; o.closure.transmission_weight=0.;
            return o;
        }}
        float4 r[{k}];
        [ForceUnroll] for (uint i=0; i<{k}; ++i) r[i]=data.bank[i];
        o.closure=closure_defaults(s.closure.geometry_normal,v.TANGENT.xyz);
        {unpack}
        if ((data.request.x & 3u)==2u) {{
            o.picked_leaf=asint(data.request.x)>>2;
            o.weight=asfloat(data.request.y);o.lobes=data.request.z;o.picked_weight=asfloat(data.request.w);
        }}
        return o;
    }}
}};
"#);
        let mut units = Vec::with_capacity(self.compiled.len());
        let requested = |index: usize| slots.is_none_or(|slots| slots.contains(&(index + 1)));
        let mut dispatch = direct_surface.then(|| DirectDispatch::new("surface_call", "SurfaceCall"));
        for program in &self.compiled {
            if !requested(units.len()) { units.push(None); continue; }
            let mut unit = native_callable(program)?;
            let tag = program.surface.strip_prefix("vork_surface_").context("surface export")?
                .split("_0_").next().context("surface tag")?;
            let mut eval = String::new();
            if program.aov.is_some() {
                let slots = program.inputs.aov_count().max(shared_aovs).max(1);
                writeln!(eval,"if(data.request.w!=0u) {{ float4 outputs[{slots}]; vork_aov_{tag}(a,base,outputs);")?;
                let first_local = program.inputs.words - program.inputs.aov_count();
                for (local, field) in program.inputs.fields.iter().filter(|f| f.ty == vork_slang::Type::Aov).enumerate() {
                    writeln!(eval,"{{let dst=material_words[base+{}u]; if(material_words[base+{}u]=={local}u) {{
                        if ((data.request.w&PATH_BATCH_AOV_OFFSET)==0u) film_aovs[data.request.w-1u+dst]=outputs[{local}];
                        else {{ uint at=(data.request.w&PATH_BATCH_AOV_ADDRESS)+4u*dst; for(uint c=0u;c<4u;++c) batch_fields[at+c]=asuint(outputs[{local}][c]); }}
                    }} }}",field.offset, first_local+local)?;
                }
                eval.push_str("}\n");
            }
            let kind = if program.capabilities.hair {
                writeln!(eval,"float4 h[{}]; vork_surface_{tag}(a,base,h); for(uint i=0;i<{};++i) r[i]=h[i];",
                    vork_slang::HAIR_VEC4S,vork_slang::HAIR_VEC4S)?;
                3
            } else if program.capabilities.lobes {
                writeln!(eval, "vork_surface_{tag}(a,base,data.request.y,asfloat(data.request.z),r,lobes);")?;
                2
            } else {
                writeln!(eval, "vork_surface_{tag}(a,base,r);")?;
                1
            };
            unit.modules.push(("surface_call".into(), payload.clone()));
            let gradient = program.capabilities.dependencies.surface_differentials;
            let uses_trace = u8::from(program.capabilities.dependencies.trace);
            let source = |entry: &str| {
                let mut code = format!(r#"import surface_call;
import program_{tag};
import material;
import frame;
import vork;
#ifdef VORK_MESH_SURFACE_CALLS
import implicit_scene;
import gaussian_geometry;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
import surface;
import stream;
[[vk::binding(19,0)]] RWStructuredBuffer<float4> film_aovs : register(u12);
[[vk::binding(25,0)]] RWStructuredBuffer<uint> batch_fields : register(u15);
#endif
#if defined(VORK_MESH_SURFACE_CALLS) || {uses_trace}
import hit;
import vork_constants;
#include "path_uniform_flags.slang"
{geometry}
#endif
{entry}(inout SurfaceCall data) {{
    float4 a[{c}] = {{}};
    uint base=data.request.x;
    #ifdef VORK_MESH_SURFACE_CALLS
    let id=asuint(data.bank[0]);
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let inverse=float3x4(data.bank[3],data.bank[4],data.bank[5]);
    HitSurface point;
    if (id.x==~0u) {{
        FieldHit field={{}};
        field.local=data.bank[3].xyz;
        field.normal=data.bank[4].xyz;
        field.shading_normal=data.bank[5].xyz;
        point=field_point(id.z,field,data.bank[2].xyz,data.bank[1].zw,{gradient});
    }} else {{
{callable_triangle}
    point=triangle_point(triangle,id.y,bary,data.bank[2].xyz,data.bank[1].zw,{gradient});
    }}
    // These values are already present at the caller for every geometry type.
    // A unit using only these inputs needs no second hit reconstruction.
    var v=point.v;
    v.world=data.bank[8].xyz;
    v.rest=float3(data.bank[3].w,data.bank[4].w,data.bank[5].w);
    v.object=id.z;
    var k=point.k;
    k.incoming=-data.bank[2].xyz;
    k.material_filter=data.bank[7].xyz;
    material_texture_scale=data.bank[2].w;
    vork_path_wavelength=asfloat(id.w);
    surface_material_context(v,k);
    Surface s={{}};
    s.front_facing=data.bank[8].w!=0.;
    s.geometric=surface_geometric(v,s.front_facing);
    s.closure.geometry_normal=data.bank[6].xyz;
    let true_normal=coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);
    {pack}
    #else
    [ForceUnroll] for(uint i=0;i<{c};++i) a[i]=data.bank[i];
    material_texture_scale=data.{scale_slot};
    vork_path_wavelength=vork_shading_context(a).wavelength;
    #if VORK_ATTRIBUTES > 0
    attribute_instance_row=data.request.w;
    material_instance_mask=attribute_instance_row==0u ? 0u : material_words[attribute_instance_row];
    [ForceUnroll] for(uint i=0;i<VORK_ATTRIBUTES;++i) {{
        material_attributes[i]=data.bank[{input}+i];
        material_attribute_dx[i]=data.bank[{input}+i+VORK_ATTRIBUTES];
        material_attribute_dy[i]=data.bank[{input}+i+2*VORK_ATTRIBUTES];
    }}
    #endif
    #endif
    float4 aovs[{a}]={{}};
    float4 r[{k}]={{}};
    float4 lobes=float4(1.,1.,-1.,1.);
    {eval}
    uint reply_tag={kind}u;
    if ({kind}u==2u) reply_tag|=uint(int(lobes.z))<<2u;
    data.request=uint4(reply_tag,asuint(lobes.x),uint(lobes.y),asuint(lobes.w));
    [ForceUnroll] for(uint i=0;i<{k};++i) data.bank[i]=r[i];
    #if {aov_count} > 0
    [ForceUnroll] for(uint i=0;i<{aov_count};++i) data.bank[{k}+i]=aovs[i];
    #endif
}}
"#);
                if program.capabilities.dependencies.trace {
                    code.push_str(QUERY_PROVIDER);
                }
                code
            };
            unit.code = source(CALLABLE_ENTRY);
            if let Some(dispatch) = &mut dispatch {
                dispatch.add(&mut shell, &unit, units.len(), source)?;
            }
            units.push(Some(unit));
        }
        // Reconstruct the same hit inside the selected material unit. Layer weights and
        // attenuation are evaluated here, so even a Blend returns only radiance and coverage.
        for (index, emission) in coverage_units.into_iter().map(|i|(i,false))
            .chain(emission_units.into_iter().map(|i|(i,true))) {
            if !requested(units.len()) { units.push(None); continue; }
            let program = &self.compiled[index];
            let mut unit = native_callable(program)?;
            unit.modules.push(("surface_call".into(), payload.clone()));
            // This unit owns exactly one program. Its ordinary switch uses local tag one.
            unit.code = unit.code.replace("record.tag.x", "1u");
            let (ty,sample,matrix,answer) = if emission {
                ("MeshEmissionCall","data","(float3x3)object_normal(q.hit.z)",
                 "data.ray=float4(h.s.discarded ? float3(0.) : emitter_mesh_sum<Key,Programs>(h),h.s.closure.geometry_opacity);")
            } else {
                ("MeshCoverageCall","data.sample","float3x3(data.rows[0].xyz,data.rows[1].xyz,data.rows[2].xyz)",
                 "data.sample.ray.w=h.s.closure.geometry_opacity;")
            };
            let hit_context = if emission {
                r#"HitSurface h;
    if(q.hit.x==~0u) {
        FieldHit field={};
        uint at=q.hit.y;
        field.local=asfloat(uint3(hit_state[at],hit_state[at+1u],hit_state[at+2u]));
        field.normal=asfloat(uint3(hit_state[at+3u],hit_state[at+4u],hit_state[at+5u]));
        field.shading_normal=asfloat(uint3(hit_state[at+6u],hit_state[at+7u],hit_state[at+8u]));
        h=field_surface<Key,Programs>(q.hit.z,field,q.ray.xyz,q.point.zw,Lobe(0u,0.));
    } else {
        HitTriangle triangle;
        var bary=q.point.xy;
        if((q.hit.x&0x80000000u)!=0u) {
            triangle=gaussian_local_triangle<RayGeometry>(geom,q.hit.x&0x7fffffffu,q.hit.y,q.hit.z,inverse,float3(bary,q.local_z));
            bary=float2(0.);
        } else {
            triangle=hit_triangle<RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse);
        }
        h=triangle_surface<Key,Programs>(triangle,q.hit.y,bary,q.ray.xyz,q.point.zw,Lobe(0u,0.));
    }"#
            } else {
                "let h=hit_surface<Unspecialized,Programs,RayGeometry>(geom,q.hit.x,q.hit.y,q.hit.z,inverse,q.point.xy,q.ray.xyz,q.point.zw,Lobe(0u,0.));"
            };
            writeln!(unit.code,r#"import hit;
import gaussian_geometry;
import implicit_scene;
import vork_constants;
import emitter_mesh;
import surface_call;
[[vk::binding(25,0)]] RWStructuredBuffer<uint> hit_state : register(u15);
{geometry}
[shader("callable")] void path_material(inout {ty} data) {{
    let q={sample};
    vork_path_wavelength=asfloat(q.hit.w);
    material_texture_scale={scale};
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let m={matrix};
    let inverse=float3x4(float4(m[0],0.),float4(m[1],0.),float4(m[2],0.));
    {hit_context}
    {answer}
}}"#, scale=if emission {"q.ray.w"} else {"0."})?;
            if program.capabilities.dependencies.trace {
                unit.code.push_str(QUERY_PROVIDER);
            }
            units.push(Some(unit));
        }
        // Lit units receive the original receiver context and resolved local lighting.
        // The caller preserves coverage and applies the returned closure.
        let callee_payload = std::cell::LazyCell::new(|| lit_payload(self.has_lit_direction()));
        for index in self.lit_units() {
            if !requested(units.len()) { units.push(None); continue; }
            let program = &self.compiled[index];
            let mut unit = native_callable(program)?;
            let tag = program.surface.strip_prefix("vork_surface_").context("surface export")?
                .split("_0_").next().context("surface tag")?;
            unit.modules.push(("lit_call".into(), callee_payload.clone()));
            let reads_direction = program.capabilities.lit_reads_direction;
            let light_slots = if reads_direction { 3 } else { 2 };
            let mesh_direction = if reads_direction { ",data.bank[11]" } else { "" };
            let context_direction = if reads_direction { format!(",data.bank[{}]", c + 2) } else { String::new() };
            let gradient = program.capabilities.dependencies.surface_differentials;
            let uses_trace = u8::from(program.capabilities.dependencies.trace);
            unit.code = format!(r#"import lit_call;
import vork_prelude;
import program_{tag};
import material;
import vork;
#ifdef VORK_MESH_SURFACE_CALLS
import frame;
import implicit_scene;
import gaussian_geometry;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
import surface;
import stream;
#endif
#if defined(VORK_MESH_SURFACE_CALLS) || {uses_trace}
import hit;
import vork_constants;
{geometry}
#endif
[shader("callable")] void path_material(inout LitCall data) {{
    #ifdef VORK_MESH_SURFACE_CALLS
    // The same hit reconstruction as this program's surface unit.
    float4 a[{c}] = {{}};
    let id=asuint(data.bank[0]);
    let geom=RayGeometry(mesh_words,mesh_buffers);
    let inverse=float3x4(data.bank[3],data.bank[4],data.bank[5]);
    HitSurface point;
    if (id.x==~0u) {{
        FieldHit field={{}};
        field.local=data.bank[3].xyz;
        field.normal=data.bank[4].xyz;
        field.shading_normal=data.bank[5].xyz;
        point=field_point(id.z,field,data.bank[2].xyz,data.bank[1].zw,{gradient});
    }} else {{
{callable_triangle}
    point=triangle_point(triangle,id.y,bary,data.bank[2].xyz,data.bank[1].zw,{gradient});
    }}
    var v=point.v;
    v.world=data.bank[8].xyz;
    v.rest=float3(data.bank[3].w,data.bank[4].w,data.bank[5].w);
    v.object=id.z;
    var k=point.k;
    k.incoming=-data.bank[2].xyz;
    k.material_filter=data.bank[7].xyz;
    material_texture_scale=data.bank[2].w;
    vork_path_wavelength=asfloat(id.w);
    surface_material_context(v,k);
    Surface s={{}};
    s.front_facing=data.bank[8].w!=0.;
    s.geometric=surface_geometric(v,s.front_facing);
    s.normal=data.bank[6].xyz;
    let true_normal=coordinates_true_normal(k,s.geometric)*select(s.front_facing,1.,-1.);
    {lit_pack}
    float4 light[{light_slots}]={{data.bank[9],data.bank[10]{mesh_direction}}};
    float4 result[{k}];
    vork_lit_{tag}(a,data.header.x,light,result);
    #else
    #ifdef VORK_HIT_ATTRIBUTE_TABLE
    attribute_buffer=data.buffer;
    attribute_count=data.count;
    attribute_instance_row=data.instance_row;
    attribute_corner=data.corner;
    attribute_weights=data.weights;
    attribute_db=data.db;
    attribute_surface_gradient=data.surface_gradient!=0u;
    #elif VORK_ATTRIBUTES > 0
    attribute_instance_row=data.header.z;
    material_instance_mask=attribute_instance_row==0u ? 0u : material_words[attribute_instance_row];
    [ForceUnroll] for(uint i=0;i<VORK_ATTRIBUTES;i++) {{
        material_attributes[i]=data.attributes[i];
        material_attribute_dx[i]=data.attributes[i+VORK_ATTRIBUTES];
        material_attribute_dy[i]=data.attributes[i+2*VORK_ATTRIBUTES];
    }}
    #endif
    material_texture_scale=asfloat(data.header.y);
    float4 context[{c}];
    [ForceUnroll] for(uint i=0u;i<{c}u;i++) context[i]=data.bank[i];
    float4 light[{light_slots}]={{data.bank[{c}],data.bank[{c}+1]{context_direction}}};
    float4 result[{k}];
    vork_path_wavelength=vork_shading_context(context).wavelength;
    vork_lit_{tag}(context,data.header.x,light,result);
    #endif
    [ForceUnroll] for(uint i=0u;i<{k}u;i++) data.bank[i]=result[i];
}}
"#);
            if program.capabilities.dependencies.trace {
                unit.code.push_str(QUERY_PROVIDER);
            }
            units.push(Some(unit));
        }
        if let Some(dispatch) = dispatch { dispatch.finish(&mut shell)?; }
        Ok((shell,units))
    }
}

const QUERY_PROVIDER: &str = r#"
import geometric_trace;
[[vk::binding(11,0)]] RaytracingAccelerationStructure query_scene : register(t6);
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<RayGeometry>(RayGeometry(mesh_words,mesh_buffers),query_scene,origin,direction,minimum,maximum,mask,object);
}
"#;
