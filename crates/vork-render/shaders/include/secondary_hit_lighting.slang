import light_connection;

struct SecondaryHitWorld<P:IProgram> : IHitWorld {
    float2 sample;
    float2 footprint;
    __init(float2 sample,float2 footprint) {
        this.sample=sample;
        this.footprint=footprint;
    }
    float2 glossy_footprint() {return footprint;}
    float3 color(HitSurface hit,Response response,float exposure) {
        return traced_hit_world_color<P,RayGeometry>(RayGeometry(ray_alpha,ray_hit_buffers),ray_scene,ray_alpha,hit,response,exposure,sample,footprint);
    }
};
struct SecondaryShadowScene : IHitShadowScene {
    static RaytracingAccelerationStructure scene() {return ray_scene;}
    static RayGeometry geometry() {return RayGeometry(ray_alpha,ray_hit_buffers);}
    static uint sample_count() {return secondary_sample_count();}
    static const bool subsurface=true;
};
typealias SecondaryShadows<V:IVariant,P:IProgram> = HitShadows<V,P,SecondaryShadowScene,true,false,true>;
