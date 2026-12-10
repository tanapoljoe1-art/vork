// Directional material albedo and layer response shared by surface_lighting,
// staged_hit guides, and standalone raster controls.
import vork_constants;
import openpbr_core;
import frame;
import closure;
import variant;
import bsdf;

// The shared runtime stages also serve colour views. Clay-specific stages can
// discard the unused BRDF and environment lighting before driver compilation.
bool object_grey_lighting() {
#ifdef VORK_OBJECT_GREY
    return true;
#else
    return (frame.integrator.w & REG_INTEGRATOR_OBJECT_GREY)!=0u;
#endif
}
bool base_color_lighting() {
    return object_grey_lighting() || (frame.integrator.w & REG_INTEGRATOR_BASE_COLOR_EMISSION)!=0u;
}

// Directional material response is shared by lighting and first-hit guides.
struct SurfaceAlbedo { float3 diffuse; float3 reflected; };
SurfaceAlbedo base_albedo<V:IVariant>(Closure c,Layers l,float3 view,SpecularResponse specular,float3 diffuse_albedo,float reflection_scale,float3 prepared_diffuse=float3(-1.)) {
    let roughness=specular_roughness(l.base.specular_roughness);
    let moments=brdf_moments(float2(max(dot(c.geometry_normal,view),.0001),roughness));
    let diffuse=prepared_diffuse.x>=0. ? prepared_diffuse : direct_diffuse<false>(l.base,view,diffuse_albedo,reflection_scale);
    return SurfaceAlbedo(diffuse*REG_PI,
        reflection_scale*specular_reflectance(specular,moments,directional_dielectric_response<V>(l.base)));
}
float coat_moment_albedo(Closure c,Layers l,float3 view) {
    let moments=brdf_moments(float2(max(dot(c.geometry_coat_normal,view),.0001),specular_roughness(c.coat_roughness))).rg;
    return l.throughput*c.coat_weight*(l.coat_f0*moments.x+moments.y);
}
struct LayerAlbedo {
    bool active, coat, anisotropic;
    float coat_moment, coat_reflected;
    float3 base_scale, fuzz;

    SurfaceAlbedo apply(SurfaceAlbedo base) {
        if(!active) return base;
        return SurfaceAlbedo(base_scale*base.diffuse+fuzz,base_scale*base.reflected+float3(coat_reflected));
    }
};
LayerAlbedo material_layers<V:IVariant>(Closure c,Layers l,float3 view,bool glossy_ambient,bool integrate_glossy) {
    LayerAlbedo result={};
    result.active=V.layered && (c.coat_weight>0. || c.fuzz_weight>0.);
    if(result.active) {
        result.base_scale=l.throughput*l.scale;
        result.fuzz=c.fuzz_weight*c.fuzz_color*l.fuzz_albedo;
        result.coat=V.has_coat && c.coat_weight>0. && glossy_ambient;
        if(result.coat) {
            result.coat_moment=coat_moment_albedo(c,l,view);
            result.anisotropic=V.has_coat_anisotropy && c.coat_roughness_anisotropy>0. && integrate_glossy;
            result.coat_reflected=result.anisotropic ? l.throughput*c.coat_weight*coat_directional_albedo<V>(c,view) : result.coat_moment;
        }
    }
    return result;
}
SurfaceAlbedo visible_albedo(SurfaceAlbedo response,float visibility) {
    return SurfaceAlbedo(response.diffuse*visibility,response.reflected*visibility);
}
