#ifdef VORK_NATIVE_CURVES
import dielectric_scene;
#endif
// Hit kernels own their query globals; imported raster helpers are eliminated.
#ifdef VORK_HIT_KERNEL
#define RASTER_REGISTER(slot)
#else
#define RASTER_REGISTER(slot) : register(slot)
#endif
// Masked visibility owns fragment storage in group 2. Its query-only
// specialization binds these same retained ray tables in group 4 instead.
#ifndef VORK_RAY_BINDING_GROUP
#define VORK_RAY_BINDING_GROUP 2
#endif
#ifndef VORK_RAY_SCENE_REGISTER
#define VORK_RAY_SCENE_REGISTER t12
#define VORK_RAY_ALPHA_REGISTER t13
#ifdef VORK_METAL
#define VORK_RAY_HITS_REGISTER b14
#else
#define VORK_RAY_HITS_REGISTER t14
#endif
#endif
import vork_constants;
import light_connection;
#ifdef VORK_CAMERA_SPLIT
[[vk::binding(13,4)]] public StructuredBuffer<float> receiver_emitter_weights : register(t29);
#endif
import vork_sampling;
import frame;
import vork_material_table;
import vork_ray_sampling;
import vork_ray_alpha;
#ifdef VORK_RAY_BINDINGS
[[vk::binding(1,VORK_RAY_BINDING_GROUP)]] public RaytracingAccelerationStructure ray_scene RASTER_REGISTER(VORK_RAY_SCENE_REGISTER);
[[vk::binding(2,VORK_RAY_BINDING_GROUP)]] public StructuredBuffer<uint> ray_alpha RASTER_REGISTER(VORK_RAY_ALPHA_REGISTER);
#else
[[vk::binding(1,VORK_RAY_BINDING_GROUP)]] public RaytracingAccelerationStructure ray_scene;
[[vk::binding(2,VORK_RAY_BINDING_GROUP)]] public StructuredBuffer<uint> ray_alpha;
#endif
import vork_shadow_ray;
import hit;
import surface;
#ifdef VORK_PROGRAM_COVERAGE
import scene_programs;
#endif
// Like the TLAS: a fixed raster register only where the shadow group binds it
// (ray shadows), so a kernel without it numbers its own resources unshifted.
#if defined(VORK_METAL) && defined(VORK_RAY_BINDINGS)
[[vk::binding(3,VORK_RAY_BINDING_GROUP)]] public ParameterBlock<RayHitBuffersTable> ray_hit_buffers RASTER_REGISTER(VORK_RAY_HITS_REGISTER);
#elif defined(VORK_METAL)
[[vk::binding(3,VORK_RAY_BINDING_GROUP)]] public ParameterBlock<RayHitBuffersTable> ray_hit_buffers;
#elif defined(VORK_RAY_BINDINGS)
[[vk::binding(3,VORK_RAY_BINDING_GROUP)]] public StructuredBuffer<uint> ray_hit_buffers[REG_RAY_HIT_BUFFERS] RASTER_REGISTER(VORK_RAY_HITS_REGISTER);
#else
[[vk::binding(3,VORK_RAY_BINDING_GROUP)]] public StructuredBuffer<uint> ray_hit_buffers[REG_RAY_HIT_BUFFERS];
#endif

public typedef RayGeometry ReceiverGeometry;
// Use the exact connection selected by the BSDF/source estimator.
public RasterShadowVisibility ray_visibility_direction(RaytracingAccelerationStructure scene,RayGeometry geometry,float3 world,float3 normal,uint light,float3 direction,float distance,float3 error,uint index,uint count,out float blocker,bool fibre=false) {
#ifdef VORK_PROGRAM_COVERAGE
    return shadow_light_transmittance<ScenePrograms,ReceiverGeometry>(geometry,scene,geometry.words,light,world,normal,error,direction,distance,index,count,frame.lens.zw,blocker,fibre);
#else
    return shadow_light_transmittance<NoPrograms,ReceiverGeometry>(geometry,scene,geometry.words,light,world,normal,error,direction,distance,index,count,frame.lens.zw,blocker,fibre);
#endif
}
public RasterShadowVisibility ray_visibility_direction(RaytracingAccelerationStructure scene,RayGeometry geometry,float3 world,float3 normal,uint light,float3 direction,float distance,float3 error,uint index,uint count,bool fibre=false) {
#ifdef VORK_PROGRAM_COVERAGE
    return shadow_light_transmittance<ScenePrograms,ReceiverGeometry>(geometry,scene,geometry.words,light,world,normal,error,direction,distance,index,count,frame.lens.zw,fibre);
#else
    return shadow_light_transmittance<NoPrograms,ReceiverGeometry>(geometry,scene,geometry.words,light,world,normal,error,direction,distance,index,count,frame.lens.zw,fibre);
#endif
}

#if defined(VORK_PROGRAM_TRACE) && !defined(VORK_HIT_KERNEL)
import geometric_trace;
export TraceHit native_geometric_trace(float3 origin,float3 direction,float minimum,float maximum,uint mask,uint object) {
    return geometric_trace<ReceiverGeometry>(ReceiverGeometry(ray_alpha,ray_hit_buffers),ray_scene,origin,direction,minimum,maximum,mask,object);
}
#endif

import subsurface_transport;
public float ray_subsurface_exit(RaytracingAccelerationStructure scene,uint object,float3 world,float3 direction) {return subsurface_exit(scene,object,world,direction);}

#ifdef VORK_PROBES
import ray_coverage;
public bool ray_probe_visible(RaytracingAccelerationStructure scene,RayGeometry geometry,float3 world,float3 normal,float3 position_error,float3 probe) {
#ifdef VORK_PROGRAM_COVERAGE
    return probe_connection_visible<ScenePrograms,ReceiverGeometry>(geometry,scene,geometry.words,world,normal,position_error,probe);
#else
    return probe_connection_visible<NoPrograms,ReceiverGeometry>(geometry,scene,geometry.words,world,normal,position_error,probe);
#endif
}
#endif
