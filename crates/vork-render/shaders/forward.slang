#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
#ifdef VORK_FIBRE
import fibre_transport;
#endif
__exported import surface_lighting;
// Raster shadow policy consumed by decoupled camera shading and refraction.
import vork_constants;
import frame;
import closure;
import surface;
import shadows;
import light_connection;
import rays;
import vork_shadow_visibility;
import subsurface_transport;
import variant;
#ifdef VORK_PROBES
import probes;
#endif
struct RasterShadows<V:IVariant> : IShadows {
#ifdef VORK_NATIVE_CURVES
    static float3 curve_origin(uint object,uint strand,float3 world,float3 error,float3 outward,float3 direction) {
#ifdef VORK_RAY_BINDINGS
        return curve_raster_strand_origin(ray_scene,ReceiverGeometry(ray_alpha,ray_hit_buffers),object,strand,world,error,outward,direction);
#else
        return surface_ray_origin(world,error,outward,direction);
#endif
    }
#endif
    static const bool probe_rays=true;
    static bool probe_visible(float3 world,float3 normal,float3 position_error,float3 probe) {
#if defined(VORK_PROBES) && defined(VORK_RAY_BINDINGS)
        return ray_probe_visible(ray_scene,ReceiverGeometry(ray_alpha,ray_hit_buffers),world,normal,position_error,probe);
#else
        return true;
#endif
    }
    static const bool subsurface=V.subsurface;
    static uint integration_count(uint index,out float3 normalization) {let count=index==0xffffffffu ? sample_count() : 1u;normalization=float3(float(count));return count;}
    static float3 integration_sample(uint tap,inout uint index,inout float3 world) {if(index==0xffffffffu) {index=tap;}return float3(1.);}
    static uint sample_count() {return uint(frame.temporal.y)*max(frame.sampling.w,1u);}
    static float3 visibility_direction(float3 world,float3 normal,LightValues record,uint light,float3 direction,float distance,float3 position_error,uint index,uint count,bool fibre=false) {
        return visibility_by_lobe(world,normal,record,light,direction,distance,position_error,index,count,fibre).diffuse;
    }
    override static RasterShadowVisibility visibility_by_lobe(float3 world,float3 normal,LightValues record,uint light,float3 direction,float distance,float3 position_error,uint index,uint count,bool fibre=false) {
#ifdef VORK_RAY_BINDINGS
        if(V.ray_shadows && V.has_shadow_rays) {return ray_visibility_direction(ray_scene,ReceiverGeometry(ray_alpha,ray_hit_buffers),world,normal,light,direction,distance,position_error,index,count,fibre);}
#endif
        return RasterShadowVisibility(float3(1.));
    }
    static float thickness(uint object,float3 world,float3 direction) {
        if (V.subsurface) {return ray_subsurface_exit(ray_scene,object,world,direction);}
        return -1.;
    }
};
