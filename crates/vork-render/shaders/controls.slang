// Standalone raster control stages (normal, ID, ambient baseline, motion, denoise albedo).
// Independent of surface_lighting, shadows, rays, probes and quadrature so authored
// control pipelines compile only the response fields pack_response consumes.
import vork_constants;
import vork_prelude;
import openpbr_core;
import frame;
import closure;
import material_layout;
import material;
__exported import stream;
__exported import surface;
import bsdf;
import variant;
import vork_visibility;
import surface_albedo;
#ifdef VORK_IMPLICIT_CONTROLS
import implicit_controls;
#endif
#ifdef VORK_SOFTWARE_RASTER
import software_surface;
#endif
#ifdef VORK_PROGRAM_TRACE
import vork_rays;
#endif

// Control targets, attachment order.
struct Output {
#if defined(VORK_IMPLICIT_CONTROLS) || defined(VORK_SOFTWARE_RASTER)
    float depth : SV_Depth;
#endif
    uint4 id : SV_Target0; float4 normal : SV_Target1; float4 ambient : SV_Target2; float4 motion : SV_Target3;
#ifdef VORK_DENOISE
    float4 albedo : SV_Target4;
#endif
};

// Packed specular response shared by raster controls and decoupled slot controls.
bool control_world_specular(uint object) {
    return light_receives(frame.environment_links.x,frame.environment_links.y,objects[object].metadata.x) && (frame.environment_links.x&REG_RAY_SPECULAR)!=0u;
}
float control_reflection_tag(float value,uint object) {
    let world_specular=control_world_specular(object);
    return select(world_specular,value,-value-REG_WORLD_SPECULAR_OFFSET);
}
float control_reflection_roughness_payload(float roughness) {return REG_REFLECTION_PACK_BASE*round(roughness*REG_REFLECTION_PACK_LEVELS);}
float2 control_reflection_payload(float3 reflected,float roughness,uint object) {
    let packed=round(sqrt(clamp(reflected,float3(0.),float3(1.)))*REG_REFLECTION_PACK_LEVELS);
    let rg=packed.x+REG_REFLECTION_PACK_BASE*packed.y;
    return float2(control_reflection_tag(rg,object),
        surface_encode_visibility(packed.z+control_reflection_roughness_payload(roughness),objects[object].metadata.y));
}

struct ControlResponse {
    float3 normal;
    float3 baseline_diffuse;
    float3 reflected;
#ifdef VORK_DENOISE
    float3 diffuse;
#endif
    float roughness;
};

float control_reflects(ControlResponse r) {return max(r.reflected.r,max(r.reflected.g,r.reflected.b));}

#if defined(VORK_SURFACE_SLANG_OUTLINE) && defined(VORK_NO_IMPLICIT)
[noinline]
#endif
ControlResponse control_terms<V:IVariant>(Varying v, Surface s) {
#ifdef VORK_NO_STUDIO_LIGHTING
    let studio=false;
#else
    let studio=(frame.integrator.w & REG_INTEGRATOR_STUDIO_CLAY)!=0u;
#endif
    if (base_color_lighting() || studio) {
        ControlResponse result={};
        result.normal=s.normal;
        result.roughness=1.;
        return result;
    }
    var c=s.closure;
    let l=layers<V>(c,s.view);
    let specular=specular_response<V>(l.base,s.view);
    if (object_grey_lighting()) {
        c.base_color=float3(frame.clay_surface.x);
        c.emission_luminance=0.;
    }
    let n=c.geometry_normal;
    let view=s.view;
    let roughness=specular_roughness(l.base.specular_roughness);
    var packed_roughness=roughness;
    let diffuse_albedo=diffuse_quadrature(l.base) ? specular.directional_albedo : float3(-1.);
    let base_response=base_albedo<V>(c,l,view,specular,diffuse_albedo,1.);
    var diffuse=base_response.diffuse;
    var reflected=base_response.reflected;
    let linked=light_receives(frame.environment_links.x,frame.environment_links.y,objects[v.object].metadata.x);
    let world_diffuse=linked && (frame.environment_links.x&REG_RAY_DIFFUSE)!=0u;
    let glossy_enabled=frame.projection.z!=REG_REFLECTIONS_OFF;
    let layer=material_layers<V>(c,l,view,true,glossy_enabled);
    var baseline_diffuse=float3(0.);
    if (world_diffuse && !(V.has_hair && s.is_hair)) {
        var irradiance=frame.radiance.xyz;
        if (frame.environment.x>0.) {
            irradiance+=frame.environment.x*frame.environment.y*frame.environment_color.rgb*
                env_diffuse.SampleLevel(env_sampler,environment_uv(n,frame.environment_rotation),0.).rgb;
        }
        baseline_diffuse=diffuse*irradiance;
        if (layer.active) {
            baseline_diffuse=l.throughput*l.scale*baseline_diffuse+layer.fuzz*irradiance;
        }
    }
    if (layer.active) {
        let base_reflected=l.throughput*l.scale*reflected;
        let base_strength=max(base_reflected.r,max(base_reflected.g,base_reflected.b));
        packed_roughness=(base_strength*roughness+layer.coat_reflected*specular_roughness(c.coat_roughness))/max(base_strength+layer.coat_reflected,REG_POSITIVE_EPSILON);
        let response=layer.apply(base_response);
        reflected=response.reflected;
        diffuse=response.diffuse;
    }
    if (V.has_hair && s.is_hair) {
        reflected=float3(0.);diffuse=float3(0.);packed_roughness=1.;
    }
    let material_visibility=material_occlusion<V>(v,material_uv(v));
    let visible=visible_albedo(SurfaceAlbedo(diffuse,reflected),material_visibility);
    ControlResponse r={};
    r.normal=n;
    r.baseline_diffuse=baseline_diffuse*material_visibility*frame.radiance.w;
    r.reflected=visible.reflected;
#ifdef VORK_DENOISE
    r.diffuse=visible.diffuse;
#endif
    r.roughness=packed_roughness;
    return r;
}

Output pack_control_response(Varying v, ControlResponse r) {
    let payload=control_reflection_payload(r.reflected,r.roughness,v.object);
    Output o={};
#if defined(VORK_IMPLICIT_CONTROLS) || defined(VORK_SOFTWARE_RASTER)
    o.depth=v.position.z;
#endif
    // A device-depth slope over one pixel distinguishes continuous creases
    // from separated surfaces without a distance-dependent metre threshold.
    o.id=uint4(uint(objects[v.object].opacity.y),v.object,v.primitive,asuint(abs(ddx(v.position.z))+abs(ddy(v.position.z))));
    o.normal=float4(r.normal,surface_encode_visibility(0.,objects[v.object].metadata.y));
    o.ambient=float4(r.baseline_diffuse,payload.y);
    if (motion_required()) {
        let current_clip=mul(float4(v.world,1.),frame.vp);
        o.motion.xy=(current_clip.xy/current_clip.w-v.previous_clip.xy/v.previous_clip.w)*float2(.5,-.5);
        o.motion.zw=(v.next_clip.xy/v.next_clip.w-current_clip.xy/current_clip.w)*float2(.5,-.5);
    }
#ifdef VORK_DENOISE
    // Unlit reflected response, including diffuse and specular lobes. The
    // controls' normal is the matching nominal surface's shading normal.
    o.albedo=float4(clamp(r.diffuse+r.reflected,float3(0.),float3(1.)),1.);
#endif
    return o;
}

// A mixed surface (Blend programs) shades each further lobe on its own and sums
// the weighted terms before packing. Screen passes replace the reflection of the
// lobe that reflects most, as for coat and base. Every lobe runs at every pixel,
// keeping derivatives in uniform control flow.
ControlResponse control_lobes<V:IVariant, P:IProgram>(Varying v, bool front, Surface first) {
    ControlResponse sum={};var best=0.;
    // The first evaluated surface also supplies controls for an empty Blend.
    for (uint i=0u;i<max(first.lobes,1u);i++) {
        var s=first;
        if (i>0u) {s=surface<V,P>(v,front,i);}
        var r=control_terms<V>(v,s);
        r.baseline_diffuse*=s.weight;
        r.reflected*=s.weight;
#ifdef VORK_DENOISE
        r.diffuse*=s.weight;
#endif
        let strength=control_reflects(r);
        if (i==0u) {sum=r;best=strength;}
        else {
            sum.baseline_diffuse+=r.baseline_diffuse;
            sum.reflected+=r.reflected;
#ifdef VORK_DENOISE
            sum.diffuse+=r.diffuse;
#endif
            if (strength>best) {best=strength;sum.roughness=r.roughness;sum.normal=r.normal;}
        }
    }
    return sum;
}

Output surface_controls<V:IVariant, P:IProgram>(Varying v, bool front, Surface s) {
    ControlResponse r;
    if (V.has_lobes && P.lobes) {r=control_lobes<V,P>(v,front,s);}
    else {r=control_terms<V>(v,s);}
    // The same payloads as the forward pass's lit result, without lighting it.
    if (V.has_lit && P.lit && P.lit_material(v)) {
        r.baseline_diffuse=float3(0.);
        r.reflected=float3(0.);
#ifdef VORK_DENOISE
        r.diffuse=float3(0.);
#endif
    }
    var output=pack_control_response(v,r);
#ifdef VORK_DENOISE
    output.albedo.a=1.;
#endif
    return output;
}

// Opaque controls share the forward surface response and depth-equal coverage.
Output controls<V:IVariant, P:IProgram>(Varying v, bool front) {
#ifdef VORK_IMPLICIT_CONTROLS
    Surface accepted;
    if(implicit_control_point<V,P>(v,front,false,accepted)) return surface_controls<V,P>(v,front,accepted);
#endif
    let s=surface<V,P>(v,front);
    let o=surface_controls<V,P>(v,front,s);
    if (s.discarded) {discard;}
    return o;
}

// Controls describe the closest nonzero-opacity surface, including transmissive glass.
Output transparent_controls<V:IVariant, P:IProgram>(Varying v, bool front) {
#ifdef VORK_IMPLICIT_CONTROLS
    Surface accepted;
    if(implicit_control_point<V,P>(v,front,true,accepted)) return surface_controls<V,P>(v,front,accepted);
#endif
    var s=surface<V,P>(v,front);
    if (!V.has_mask) {s=raster_coverage(v,s,uint(frame.temporal.x),uint(frame.temporal.y)); }
    let o=surface_controls<V,P>(v,front,s);
    if (s.discarded || s.closure.geometry_opacity*objects[v.object].opacity.x<=0.) {discard;}
    return o;
}
