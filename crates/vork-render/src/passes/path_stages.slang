import loop_bound;
import vork_medium_point;
#if defined(VORK_PATH_MEDIA) && VORK_PATH_HETEROGENEOUS
import volume_emission;
import vork_medium_domain;
import path_medium_scene;
#endif
import surface_lighting;
import emitter_mesh_proposal;
#ifdef VORK_MEDIUM_WORK_LIMIT
import path_medium_work;
#endif

import subsurface_transport;
// The queue header contains the indirect dispatch width, height and depth.
// Each column following a header has one word per slot in the camera band.
import staged_transport;
#ifdef VORK_STAGED_PROPAGATION
static const bool has_authored_flight=true;
#else
static const bool has_authored_flight=false;
#endif
import catcher;
import camera_dispatch;
import propagation_call;
import vork_spectrum;
import path_moment;
import gaussian_geometry;
import point_sphere;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#ifdef VORK_METAL_CURVES
import curve_query;
#endif
#endif
import vork_shadow_coverage;
import path_sampler;
import hair_lighting;
import frame;
import vork_constants;
import stream;
import vork_sampling;
import sample_clamp;
import output_diagnostics;
import vork_material_table;
import material_layout;

#if defined(VORK_METAL) && defined(VORK_HIT_ATTRIBUTE_TABLE)
import hit_geometry;
#define path_hit_buffers staged_hit_buffers
#endif

// The camera boundary queue borrows the blocker prefix before any lighting
// connections publish blockers. The photon map occupies a separate suffix.
[[vk::binding(29,0)]] RWStructuredBuffer<uint> path_blockers : register(u19);

[[vk::binding(31,0)]] RWStructuredBuffer<uint> film_pixels : register(u21);

#include "path_uniform_flags.slang"
#include "camera_crossing_layout.slang"

bool tracks_optics() { return (path_settings.sampling.z&PATH_TRACK_OPTICS)!=0u; }
bool nominal_controls() { return frame.integrator.x!=0u; }
bool has_procedural_hits() { return (path_settings.sampling.w&PATH_PROCEDURAL_HITS)!=0u; }
bool catcher_pass() { return (path_settings.sampling.w&PATH_CATCHER_PASS)!=0u; }
bool has_catcher_film() { return (path_settings.sampling.w&PATH_CATCHER_FILM)!=0u; }

#include "path_work.slang"

// Allocate film flag bit positions here so new entries cannot alias existing flags.
enum FilmBit : uint { Covered, Invalid, Stalled, MediumStall, ScatteredCamera, PendingCameraData, MediumEscape, ReceiverSegment, CameraNull, PendingLitArrival, Holdout, AnalyticEmitter, GeometryEndpoint, PaneEntry, PaneExit }
static const uint film_covered=1u<<uint(FilmBit.Covered), film_invalid=1u<<uint(FilmBit.Invalid);
static const uint film_medium_stall=1u<<uint(FilmBit.MediumStall), film_medium_escape=1u<<uint(FilmBit.MediumEscape);
static const uint film_scattered_camera=1u<<uint(FilmBit.ScatteredCamera), film_pending_camera_data=1u<<uint(FilmBit.PendingCameraData);
static const uint film_receiver_segment=1u<<uint(FilmBit.ReceiverSegment), film_camera_null=1u<<uint(FilmBit.CameraNull);
static const uint film_stalled=1u<<uint(FilmBit.Stalled);
static const uint film_analytic_emitter=1u<<uint(FilmBit.AnalyticEmitter);
#define film_pending_ray_event_shift 24u

// The staged medium pass reads this tag after field crossings have been merged.
enum EndpointKind : uint { Open = 0, Analytic = film_analytic_emitter, Geometry = 1u<<uint(FilmBit.GeometryEndpoint) }

// Each round owns its indirect arguments until the exposure is complete.
bool builtin_surface_grid() { return (asuint(path_settings.adaptive.w) & PATH_BUILTIN_GRID) != 0u; }
#define round_words ((has_media() ? PATH_MEDIUM_ROUND_WORDS : PATH_BASE_ROUND_WORDS) + PATH_COMPUTE_ROUND_WORDS * uint(builtin_surface_grid()))
bool reflecting_lit_enabled() { return (asuint(path_settings.adaptive.w)&PATH_REFLECTING_LIT)!=0u; }
uint round_count() { return (path_settings.bounces.x + path_settings.limits.z + 2u)*(reflecting_lit_enabled()?2u:1u); }
bool has_volume_sources() { return (path_settings.propagation.x & PATH_VOLUME_SOURCES)!=0u; }
bool has_media() { return (path_settings.propagation.x & PATH_HAS_MEDIA)!=0u; }
float2 scene_clamp_limits() { return path_settings.clamp.xy * frame.params.z; }
uint header(uint word) { return asuint(path_settings.clamp.w) + word; }
uint queue_lane_offset() {
#ifdef VORK_METAL
    return WavePrefixSum(1u);
#else
    return WavePrefixCountBits(true);
#endif
}
bool uniform_queue_address(uint address) {
#ifdef VORK_METAL
    return WaveActiveAllTrue(address == WaveReadLaneFirst(address));
#else
    return WaveActiveAllEqual(address);
#endif
}
void reserve_queue(uint word, uint count, out uint first) {
    InterlockedAdd(path_pixels[header(word)], count, first);
    if (builtin_surface_grid() && (word == PATH_QUEUE_SURFACE || word == PATH_QUEUE_WALK_EXIT || word == round_words + PATH_QUEUE_SURFACE)) {
        // Publish one compute group when this reservation contains its first lane.
        uint boundary = (first + (PATH_BUILTIN_SURFACE_WIDTH - 1u)) & ~(PATH_BUILTIN_SURFACE_WIDTH - 1u);
        if (boundary < first + count) {
            uint grid = word == PATH_QUEUE_WALK_EXIT ? round_words - PATH_COMPUTE_WALK_EXIT_BACK : word - PATH_QUEUE_SURFACE + round_words - PATH_COMPUTE_SURFACE_BACK;
            InterlockedAdd(path_pixels[header(grid)], 1u);
        }
    }
}
void publish_regions(uint word, uint last) {
    InterlockedMax(path_pixels[header(word)], last);
}
uint column_address(PathColumn column, uint slot) {
    if (uint(column)>=uint(PathColumn.FirstAccepted)) {
        uint end=path_settings.queue_layout.w;
        uint medium_planes=(MediumColumn.Count+uint((frame.medium.w&2u)!=0u))*uint(has_media());
        uint film_end=has_catcher_film() ? uint(PathColumn.End) : uint(PathColumn.CatcherSlots);
        return end-(medium_planes+film_end-uint(column))*path_settings.propagation.y+slot;
    }
    return work_column(column,path_settings.propagation.y,slot);
}
// The low byte is the traversal mask. A null crossing changes this mask but
// keeps the preceding proposal's event in the high byte for environment MIS.
#define ray_event_shift 8u
#define ray_permission_mask 255u
uint ray_permissions(uint slot) {
    return path_pixels[column_address(PathColumn.RayEvent,slot)] & ray_permission_mask;
}
uint last_scatter_event(uint events) {
    return events>ray_permission_mask ? events>>ray_event_shift : events;
}
// Bit 16 marks a continuation whose closest hit replays lamp hits for MIS.
// Surface sets it at launch. closest_hit consumes and clears it before any
// other stage reads the event word.
static const uint lamp_replay_event=0x10000u;
// Optional columns grow back from the first round header. Stock spectral
// paths retain their wavelength and precomputed color factors. Authored optics retain the observer,
// and a sensor retains the quantities it receives for each arrival.
enum CameraPlane : uint { PATH_CAMERA_COLUMNS }
uint survival_word(uint slot) {
    return path_settings.queue_layout.z-path_settings.propagation.y+slot;
}
bool early_surface_gate() {
    return !has_media() && !has_catcher_film() && !arrival_sensor();
}
float2 contribution_limits(uint slot) {
    // Clamp physical throughput, then compensate the surviving sample.
    return scene_clamp_limits() * asfloat(path_pixels[survival_word(slot)]);
}
uint optional_word(uint slot, uint plane) {
    return path_settings.queue_layout.z - (plane+2u)*path_settings.propagation.y + slot;
}
// The first seven optional planes hold this sample's guide until Finish accepts it.
uint camera_word(uint slot,uint plane) {
    return optional_word(slot,plane+PATH_GUIDE_PLANES*uint(path_settings.environment.w!=0u));
}
void store_sample_guides(uint slot,float4 albedo,float3 normal) {
    for(uint k=0u;k<4u;++k) path_pixels[optional_word(slot,k)]=asuint(albedo[k]);
    for(uint k=0u;k<3u;++k) path_pixels[optional_word(slot,PATH_GUIDE_ALBEDO_PLANES+k)]=asuint(normal[k]);
}
bool authored_camera() { return (frame.camera_program.z & 8u) != 0u; }
bool arrival_sensor() { return (frame.camera_program.z & 4u) != 0u; }
float camera_value(uint slot,uint plane) { return asfloat(path_pixels[camera_word(slot,plane)]); }
void store_camera_value(uint slot,uint plane,float value) { path_pixels[camera_word(slot,plane)]=asuint(value); }
float3 camera_vector(uint slot,uint plane) {
    return float3(camera_value(slot,plane),camera_value(slot,plane+1),camera_value(slot,plane+2));
}
void write_camera_depth(uint slot,float3 world) {
    if ((path_settings.sampling.w&PATH_OUTPUT_DEPTH)!=0u) {
        let clip=camera_world_clip(world,frame);
        float depth=clip.z/clip.w;
        if((frame.camera_program.z&2u)!=0u) {
            let distance=length(world-camera_vector(slot,CameraPlane.Observer));
            depth=distance/(1.+distance);
        }
        path_pixels[column_address(PathColumn.SampleDepth,slot)]=asuint(depth);
    }
}
void store_camera_vector(uint slot,uint plane,float3 value) {
    for(uint i=0;i<3;++i) store_camera_value(slot,plane+i,value[i]);
}
uint spectral_planes() { return arrival_sensor() ? uint(CameraPlane.SegmentSampledLightLength)+1u : (authored_camera() ? PATH_AUTHORED_CAMERA_PLANES : 1u); }
bool spectral_camera() { return (frame.camera_program.z & 1u) != 0u; }
bool weighted_camera() { return (frame.camera_program.z & 16u) != 0u; }
uint weight_plane() { return spectral_planes()+7u*uint(spectral_camera()); }
void store_prefix_wavelength(uint slot,float nm) {
    store_camera_value(slot,spectral_planes()+wavelength_or_illuminant_offset,nm);
}
void store_illuminant(uint slot,float factor) {
    store_camera_value(slot,spectral_planes()+wavelength_or_illuminant_offset,factor);
}
void store_spectral_factors(uint slot) {
    uint at=spectral_planes();
    store_camera_vector(slot,at,spectral_basis(vork_path_wavelength));
    store_illuminant(slot,spectral_illuminant(vork_path_wavelength));
    store_camera_vector(slot,at+4u,spectral_response(path_sensor_context.wavelength));
}
void restore_wavelength(uint slot) {
    if (spectral_camera()) {
        float wavelength = camera_value(slot,CameraPlane.Wavelength);
        path_sensor_context.wavelength = wavelength;
        path_wavelength_scale = authored_camera() ? camera_value(slot,CameraPlane.Scale) : 1.;
        vork_path_wavelength = wavelength*path_wavelength_scale;
        path_basis_word=camera_word(slot,spectral_planes());
    }
}
// All stages reconstruct the same scramble throughout a nominal exposure.
uint exposure_seed() {
    let seed = path_settings.sampling.y;
    let flags = path_settings.sampling.z;
    let nominal_frame = asuint(frame.scene.y);
    return seed ^ pixel_hash((flags & PATH_ANIMATED_SEED) != 0u ? nominal_frame : 0u);
}
// The wavelength dimension belongs to the pixel/sample, independent of bounce.
float interface_wavelength(uint slot) {
    uint2 pixel;
    let sampler=slot_sampler(slot,pixel);
    return REG_SPECTRAL_MIN_NM+REG_SPECTRAL_SPAN_NM*path_wavelength_sample(sampler);
}
// Until a path accepts glass its film contributions stay RGB. The unused
// response plane carries the scalar weight of the same sampled continuation.
bool deferred_spectrum() {
#ifdef VORK_NO_DEFERRED_SPECTRUM
    return false;
#else
    return (frame.camera_program.z&32u)!=0u && vork_path_wavelength<=0.;
#endif
}
float prefix_wavelength(uint slot) { return camera_value(slot,spectral_planes()+wavelength_or_illuminant_offset); }
uint prefix_plane() { return spectral_planes()+4u; }
float3 prefix_weight(uint slot) { return camera_vector(slot,prefix_plane()); }
void scale_prefix(uint slot,float3 factor) {
    store_camera_vector(slot,prefix_plane(),prefix_weight(slot)*factor);
}
float spectral_prefix_color(uint slot,float3 rgb) {
    return reflectance_at(rgb,camera_vector(slot,spectral_planes()));
}
float3 attenuate_path_prefix(uint slot,PathBoundary boundary,float distance) {
    if(deferred_spectrum() && boundary.attenuation.depth>0. && distance<REG_FP32_MAX) {
        let tint=spectral_prefix_color(slot,boundary.attenuation.color);
        scale_prefix(slot,transmission_attenuation(float3(tint),boundary.attenuation.depth,distance).x);
    }
    return boundary_attenuation(boundary,distance);
}
void enter_dispersive_interface(uint slot) {
    if ((frame.camera_program.z&32u)==0u || vork_path_wavelength>0.) return;
    let prefix=prefix_weight(slot);
    store_camera_value(slot,CameraPlane.Wavelength,prefix_wavelength(slot));
    restore_wavelength(slot);
    store_spectral_factors(slot);
    store_vector(PathColumn.ThroughputR,slot,prefix);
}
float3 film_response() { return vork_path_wavelength>0. ? spectral_factors(4u) : float3(1.); }
void restore_sensor(uint slot) {
    if (arrival_sensor()) {
        path_sensor_context.uv=float2(camera_value(slot,CameraPlane.FilmU),camera_value(slot,CameraPlane.FilmV));
        path_sensor_context.time=camera_value(slot,CameraPlane.Time);
    }
}
float3 arrival(uint slot,float distance) {
    if (!spectral_camera() && !arrival_sensor()) return float3(1.);
    restore_sensor(slot);
    return path_arrival(distance);
}
void advance_optics(uint slot,float3 world,float ior) {
    let distance=length(world-camera_vector(slot,CameraPlane.PhysicalOrigin));
    store_camera_value(slot,CameraPlane.OpticalLength,camera_value(slot,CameraPlane.OpticalLength)+distance*ior);
    store_camera_vector(slot,CameraPlane.PhysicalOrigin,world);
}
void store_vector(PathColumn first, uint slot, float3 value) {
    store_work_vector(path_pixels, column_address(first, 0u), slot, value);
}

float3 load_vector(PathColumn first, uint slot) {
    return load_work_vector(path_pixels, column_address(first, 0u), slot);
}

enum PathQueue : uint { PATH_PRIMARY_QUEUES }
void enqueue(PathQueue queue, PathColumn slots, uint slot) {
    uint base = 0u;
    uint count = WaveActiveCountBits(true);
    uint word = PATH_DISPATCH_WORDS * uint(queue);
    uint stage = path_settings.propagation.z;
    if (queue == PathQueue.Closest && stage != PATH_MARKER_ADMIT_CAMERA && stage != PATH_MARKER_CAMERA_BOUNDARY && stage != PATH_MARKER_ADMIT_CATCHER) word += round_words * ((asuint(path_settings.adaptive.w)&PATH_REFLECTING_LIT_PHASES)==PATH_REFLECTING_LIT ? 2u : 1u);
    if (WaveIsFirstLane()) reserve_queue(word, count, base);
    uint offset = WaveReadLaneFirst(base) + queue_lane_offset();
    path_pixels[column_address(slots, offset)] = slot;
}

// Admission borrows the finish slot list before any camera ray exists.
void adaptive_admission(uint3 dispatch_id) {
    uint2 local = dispatch_id.xy;
    uint2 size = path_image_size();
    uint2 pixel = tile_pixel(local);
    PathMoment moment;
    if (!nominal_controls() && !begin_path_sample(true, pixel, size.x, size.y, uint(frame.temporal.x), exposure_seed(), moment)) return;
    append_boundary(path_settings.pool.w * round_words + PATH_QUEUE_SURFACE, PathColumn.FinishSlots, local.y * size.x + local.x);
}

// Straight crossings keep the bounce count. Surface and phase continuations increment it.
bool camera_segment(uint slot) {
    return path_progress(slot)==0u;
}
RayDesc path_segment_ray(uint slot) {
    RayDesc ray;
    ray.Origin=load_vector(PathColumn.OriginX,slot);
    ray.Direction=load_vector(PathColumn.DirectionX,slot);
    ray.TMin=0.;
    ray.TMax=asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]);
    return ray;
}
// A reference is launched only for a full path that reached the receiver.
// Revisit its straight-through surfaces so both arms draw free-flight distances
// over the same camera intervals. Volume and light traversal keep their filters.
bool replay_camera_nulls(uint slot) {
    return catcher_pass() && has_media() &&
        (path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_camera_null)!=0u && camera_segment(slot);
}
// A launch covers columns from tile.x of every tile.w-th row from tile.y. A
// nonzero tile.z passes over every tile.z-th of those rows, from the first.
uint2 tile_pixel(uint2 local) {
    uint step = local.y;
    if (path_settings.tile.z > 1u) step += step / (path_settings.tile.z - 1u) + 1u;
    return uint2(path_settings.tile.x + local.x, path_settings.tile.y + step * path_settings.tile.w);
}
// Slots keep their initial pixel and sample plane until the batch drains.
uint4 path_depths(uint slot) {
    return load_work_depths(path_pixels,path_settings.propagation.y,slot);
}
uint path_progress(uint slot) {
    return path_depths(slot).x;
}
void store_scatter_depths(uint slot,uint4 depths,uint event) {
    depths+=uint4(1u,uint(event==REG_RAY_DIFFUSE),uint(event==REG_RAY_SPECULAR),uint(event==REG_RAY_TRANSMISSION));
    store_work_depths(path_pixels,path_settings.propagation.y,slot,depths);
}
uint sample_plane(uint slot) { return path_settings.pool.y > 1u ? path_settings.boundaries.z + slot / path_settings.pool.x : 0u; }
uint slot_sample(uint slot) {
    return uint(frame.temporal.x) + sample_plane(slot);
}
uint2 slot_pixel(uint slot) {
    uint width = path_image_size().x;
    uint local = path_settings.pool.y > 1u ? slot % path_settings.pool.x : slot;
    return tile_pixel(uint2(local % width, local / width));
}
PathSampler slot_sampler(uint slot,out uint2 pixel) {
    pixel=slot_pixel(slot);
    return path_sampler(pixel,uint(frame.temporal.x)+sample_plane(slot),uint(frame.temporal.y),exposure_seed());
}
void mark_invalid_pixel(uint address) {
    InterlockedOr(film_pixels[path_settings.matte.y+address/32u],1u<<(address%32u));
}
void record_light_drops(uint slot,uint dropped) {
    if(dropped!=0u && !nominal_controls()) {
        let pixel=slot_pixel(slot);
        let address=pixel.y*path_image_size().x+pixel.x;
        if(path_settings.pool.y>1u && (asuint(path_settings.adaptive.w)&PATH_ADAPTIVE)!=0u) {
            // The exposure can still skip this speculative sample.
            path_pixels[output_address(sample_plane(slot),address,1u+path_settings.environment.z)]+=dropped;
        } else {
            record_dropped_light_samples(shader_errors,dropped);
            mark_invalid_pixel(address);
        }
    }
}
void invalidate_continuation(uint slot) {
    path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_invalid;
    route_after_surface(slot,false,false);
}
// Sample planes outlive their slots until the frame graph consumes them
// in exposure order. They start immediately beyond the final round header.
void store_output(uint at, float4 value) {
    for (uint k=0u;k<4u;++k) path_pixels[at+k]=asuint(value[k]);
}
float4 load_output(uint at) {
    return asfloat(uint4(path_pixels[at],path_pixels[at+1],path_pixels[at+2],path_pixels[at+3]));
}
void publish_sample(uint3 dispatch_id) {
    uint2 pixel = dispatch_id.xy;
    uint2 size = path_image_size();
    uint slot = pixel.y * size.x + pixel.x;
    bool adaptive = (asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) != 0u;
    uint sample = uint(frame.temporal.x) % path_settings.pool.y;
    uint at = output_address(sample,slot,0u);
    float4 value = load_output(at);
    uint index=uint(frame.temporal.x);
    PathMoment moment={};
    if(adaptive && !begin_path_sample(true,pixel,size.x,size.y,index,exposure_seed(),moment)) return;
    uint flags=asuint(value.w);
    value.w=float(flags&film_covered);
    for (uint a=0u;a<path_settings.environment.z;++a)
        path_aovs[slot*path_settings.environment.z+a]=load_output(at+4u*(a+1u));
    commit_film_sample(slot+sample*size.x*size.y,pixel,value,(flags&film_invalid)!=0u,has_authored_flight && (flags&film_stalled)!=0u);
    if(adaptive) {
        uint dropped=path_pixels[at+4u*(1u+path_settings.environment.z)];
        if(dropped!=0u) {
            record_dropped_light_samples(shader_errors,dropped);
            mark_invalid_pixel(slot);
        }
        value=finish_path_sample(slot,index,value,moment,exposure_seed());
    }
    path_output[pixel]=value;
}

// A fixed camera batch with no containment stage has a contiguous closest
// queue. Its first traversal can use the slot index directly.
bool dense_camera_queue() {
    return (asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) == 0u && path_settings.propagation.x == 0u && !catcher_pass();
}
// The caller clears the indirect width and sets height and depth to one.
enum FlightPlane : uint { PATH_FLIGHT_COLUMNS }
uint flight_word(uint slot,FlightPlane plane) {
    return path_settings.authored_flight.z+uint(plane)*path_settings.propagation.y+slot;
}
float3 flight_vector(uint slot,FlightPlane plane) {
    let base=flight_word(slot,plane);
    let stride=path_settings.propagation.y;
    return asfloat(uint3(path_pixels[base],path_pixels[base+stride],path_pixels[base+2u*stride]));
}
void store_flight_vector(uint slot,FlightPlane plane,float3 value) {
    for(uint i=0;i<3;i++) path_pixels[flight_word(slot,plane)+i*path_settings.propagation.y]=asuint(value[i]);
}
PathWorkAdmission work_admission() {
    let features=uint(has_procedural_hits()) | (uint(tracks_optics())<<work_has_solids_shift) |
        (uint(has_media())<<work_has_medium_shift) | (uint((frame.medium.w&2u)!=0u)<<work_has_interior_shift);
    PathWorkAdmission admission={path_settings.propagation.y,header(PATH_QUEUE_CLOSEST),path_settings.queue_layout.z,path_settings.queue_layout.w,features};
    return admission;
}

void start_camera(uint3 launch, bool reference) {
    uint2 size = path_image_size();
    uint2 pixel = tile_pixel(launch.xy);
    uint slot = launch.x + size.x * launch.y + launch.z * path_settings.pool.x;
#ifdef VORK_PHOTON_CAUSTICS
    let camera_pass = !photon_pass();
#else
    const bool camera_pass = true;
#endif
    bool adaptive = (asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) != 0u;
    uint plane = path_settings.boundaries.z + launch.z;
    if (!reference && adaptive && path_settings.pool.y == 1u) {
        slot = path_pixels[column_address(PathColumn.FinishSlots,launch.x)];
        pixel = slot_pixel(slot);
    }
    uint index = uint(frame.temporal.x) + plane;
    if (dense_camera_queue() && all(launch == uint3(0u))) {
        uint first = uint(frame.temporal.x) + path_settings.boundaries.z;
        // Publish only the slots this launch initializes: its own planes
        // (sampling.x), within the batch and the frame's remaining samples.
        uint planes = min(path_settings.sampling.x, path_settings.pool.y - min(path_settings.boundaries.z, path_settings.pool.y));
        uint live = min(planes, uint(frame.temporal.y) - min(first,uint(frame.temporal.y)));
#ifdef VORK_PHOTON_CAUSTICS
        if(photon_pass()) publish_regions(PATH_QUEUE_CLOSEST,photon_count()*live);
        else
#endif
        publish_regions(PATH_QUEUE_CLOSEST,path_settings.pool.x * live);
    }
#ifdef VORK_PHOTON_CAUSTICS
    if(photon_pass() && slot>=photon_count()) return;
#endif
    if (plane >= path_settings.pool.y || index >= uint(frame.temporal.y)) return;
    if (camera_pass && path_settings.pool.y > 1u) {
        uint at = output_address(plane,pixel.y*size.x+pixel.x,0u);
        if(adaptive) path_pixels[at+4u*(1u+path_settings.environment.z)]=0u;
        for (uint a=0u;a<path_settings.environment.z;++a) store_output(at+4u*(a+1u),float4(0.));
    }
    if (path_settings.pool.y > 1u && adaptive && frame.temporal.x > 0.) {
        let m = path_moments[pixel.y*size.x+pixel.x];
        let cap = uint(frame.temporal.y);
        // Publication can reallocate at a doubling inside this batch. Trace
        // those speculative planes even when the previous budget is exhausted.
        uint next = path_pilot_count(cap);
        let doublings=next<cap ? uint(firstbithigh((cap-1u)/next))+1u : 0u;
        for(uint step=0u;;step++) {
            if(next>uint(frame.temporal.x) || next>=cap) break;
            if(loop_exhausted(step,doublings,REG_LOOP_SITE_PILOT_DOUBLING)) return;
            next+=min(next,cap-next);
        }
        if (index < next && !path_selected(pixel, index, m, cap, exposure_seed())) return;
    }
    // Requested but unwritten AOVs still return zero even when no hit evaluation is needed.
    if(camera_pass && !nominal_controls() && !catcher_pass() && path_settings.pool.y==1u) for(uint a=0u;a<path_settings.environment.z;++a)
        path_aovs[(pixel.y*size.x+pixel.x)*path_settings.environment.z+a]=0.;
    if (camera_pass && first_outputs_requested() && !catcher_pass()) {
        path_pixels[column_address(PathColumn.FirstAccepted,slot)]=0u;
        if ((path_settings.sampling.w&PATH_OUTPUT_DEPTH)!=0u) path_pixels[column_address(PathColumn.SampleDepth,slot)]=asuint(1.);
        if ((path_settings.sampling.w&PATH_OUTPUT_IDS)!=0u) field_ids[pixel]=0u;
        if ((path_settings.sampling.w&PATH_OUTPUT_NORMALS)!=0u) field_normals[pixel]=float4(0.);
        if (!nominal_controls() && path_settings.environment.w!=0u)
            store_sample_guides(slot,float4(0.,0.,0.,float(spectral_camera())),float3(0.));
    }
    let seed = exposure_seed();
    let sampler = path_sampler(pixel, index, uint(frame.temporal.y), seed);
    PathCameraSampleRay ray;
    float3 initial_weight=float3(1.);
#ifdef VORK_PHOTON_CAUSTICS
    if(photon_pass()) {
        ray={};
        if (!photon_source(slot,ray.origin,ray.direction,initial_weight)) {
            path_pixels[column_address(PathColumn.RayEvent,slot)] = 0u;
            return;
        }
        ray.observer=ray.origin;ray.maximum=REG_FP32_MAX;ray.weight=float3(1.);
    } else
#endif
    if(reference) {
        ray.origin=load_vector(PathColumn.CameraOriginX,slot);
        ray.direction=load_vector(PathColumn.CameraDirectionX,slot);
        ray.observer=load_vector(PathColumn.ObserverX,slot);
        ray.minimum=asfloat(path_pixels[column_address(PathColumn.CameraMin,slot)]);
        ray.maximum=asfloat(path_pixels[column_address(PathColumn.CameraMax,slot)]);
        restore_wavelength(slot);
    } else if (!path_camera_ray(pixel, sampler, ray,has_media())) {path_pixels[column_address(PathColumn.RayEvent,slot)]=0u; return;}
    let textured_camera=camera_pass && path_settings.matte.z==PATH_CAMERA_ENVIRONMENT_SAMPLE;
    let reference_plate=camera_pass && reference && has_authored_flight && path_settings.matte.z==PATH_CAMERA_ENVIRONMENT_PROPAGATED && frame.flags.z==0. && frame.environment.w!=0.;
    float3 raw_environment=0.;
    if ((!reference && textured_camera) || reference_plate) {
        PathCameraRay environment={};
        environment.origin=ray.observer;
        environment.direction=ray.direction;

#ifdef VORK_METAL
        environment=metal_path_call(path_settings.sampling.w>>PATH_CAMERA_ENVIRONMENT_SLOT_SHIFT,environment,vork_table_args);
#else
        CallShader(path_settings.sampling.w>>PATH_CAMERA_ENVIRONMENT_SLOT_SHIFT,environment);
#endif
        raw_environment=environment.weight;
        if(reference_plate) escaped_environment=raw_environment;
        else if(path_settings.pool.y>1u)
            store_output(output_address(plane,pixel.y*size.x+pixel.x,0u),float4(raw_environment,0.));
        else path_output[pixel]=float4(raw_environment,0.);
    }
    if (has_catcher_film()) {
        if(reference) {
            if(textured_camera) raw_environment=load_vector(PathColumn.RawEnvironmentR,slot);
        } else {
            store_vector(PathColumn.CameraOriginX,slot,ray.origin);
            store_vector(PathColumn.CameraDirectionX,slot,ray.direction);
            store_vector(PathColumn.ObserverX,slot,ray.observer);
            path_pixels[column_address(PathColumn.CameraMin,slot)]=asuint(ray.minimum);
            path_pixels[column_address(PathColumn.CameraMax,slot)]=asuint(ray.maximum);
            if(textured_camera) store_vector(PathColumn.RawEnvironmentR,slot,raw_environment);
            path_pixels[column_address(PathColumn.ForegroundCoverage,slot)]=0u;
        }
    }
    if (reference && (frame.camera_program.z&32u)!=0u) store_camera_value(slot,CameraPlane.Wavelength,0.);
    if (!reference && spectral_camera()) {
        store_camera_value(slot,CameraPlane.Wavelength,path_sensor_context.wavelength);
        if (vork_path_wavelength>0.) store_spectral_factors(slot);
    }
    if (!reference && authored_camera()) {
        store_camera_value(slot,CameraPlane.Scale,path_wavelength_scale);
        store_camera_vector(slot,CameraPlane.Observer,ray.observer);
        if (arrival_sensor()) {
            store_camera_value(slot,CameraPlane.FilmU,path_sensor_context.uv.x);
            store_camera_value(slot,CameraPlane.FilmV,path_sensor_context.uv.y);
            store_camera_value(slot,CameraPlane.Time,path_sensor_context.time);
            store_camera_value(slot,CameraPlane.OpticalLength,0.);
            store_camera_vector(slot,CameraPlane.PhysicalOrigin,ray.observer);
        }
    }
    if(reference && arrival_sensor()) {
        store_camera_value(slot,CameraPlane.OpticalLength,0.);
        store_camera_vector(slot,CameraPlane.PhysicalOrigin,ray.observer);
    }
    if(has_authored_flight) {
        store_flight_vector(slot,FlightPlane.Observer,ray.observer);
        path_pixels[flight_word(slot,FlightPlane.NearClip)]=asuint(ray.minimum);
        path_pixels[flight_word(slot,FlightPlane.FarClip)]=asuint(ray.maximum);
        path_pixels[flight_word(slot,FlightPlane.Bounce)]=~0u;
        ray.origin=ray.observer;
        ray.minimum=0.;
    }
    if (!reference && weighted_camera()) store_camera_vector(slot,weight_plane(),ray.weight);
    if((frame.camera_program.z&32u)!=0u) {
        var wavelength=interface_wavelength(slot);
#ifdef VORK_PHOTON_CAUSTICS
        // Sample the same strata in the eye and light queues, independently
        // selecting a stratum for each camera path.
        let stratum=photon_pass() ? photon_slot_stratum(slot,uint(frame.temporal.x),seed) :
            min(photon_wavelength_strata-1u,uint(path_wavelength_sample(sampler)*float(photon_wavelength_strata)));
        wavelength=photon_wavelength(stratum);
#endif
        store_prefix_wavelength(slot,wavelength);
        let nm=wavelength*(authored_camera() ? camera_value(slot,CameraPlane.Scale) : 1.);
        store_camera_vector(slot,spectral_planes(),spectral_basis(nm));
        let spectral_weight=
#ifdef VORK_PHOTON_CAUSTICS
            photon_pass() ? spectral_value(initial_weight,nm,true) :
#endif
            float3(1.);
        store_camera_vector(slot,prefix_plane(),spectral_weight);
    }
    uint launch_event = REG_RAY_CAMERA;
#ifdef VORK_PHOTON_CAUSTICS
    // A caster hidden from the camera still receives light from the emitter.
    if (photon_pass()) {
        launch_event = REG_RAY_TRANSMISSION;
    }
#endif
    PathWorkItem work = {slot, ray.origin, ray.direction, max(0., ray.maximum - ray.minimum),
        initial_weight, screen_ray_hash(pixel, index, seed), launch_event, 0u, 0u, uint3(0u)};
    let replay=reference && has_media() ? path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_camera_null : 0u;
    let admission=work_admission();
    admission.initialize(path_pixels,work,film_covered|replay,
        frame.flags.z>0.,ray.film_measure,!reference);
    if(reference && frame.flags.z==0.) {
        restore_wavelength(slot);
        path_camera_pixel=pixel;
        let sky=frame.environment.w==0. ? path_spectrum(frame.background.rgb,true)
            : path_spectrum(path_environment_rgb(ray.direction,REG_RAY_CAMERA,0u,ray.observer,false,textured_camera,raw_environment),true);
        uint dropped=0u;
        let term=clamp_sample(sky*arrival(slot,REG_FP32_MAX),emitter_hit_limit(0u,scene_clamp_limits()),dropped);
        store_vector(PathColumn.CatcherBackgroundR,slot,film_radiance(slot,term));
    }
    // Subsequent transport stages still need the raw camera sample on escape.
    if(reference && textured_camera) path_output[pixel]=float4(raw_environment,0.);
    if (!dense_camera_queue()) admission.enqueue(path_pixels,slot,(path_settings.propagation.x&PATH_CAMERA_CONTAINMENT)!=0u);
}

void admit_camera(uint3 dispatch_id) {
    start_camera(dispatch_id,false);
}
void admit_catcher_reference(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.CatcherSlots,dispatch_id.x)];
    let width=path_image_size().x;
    start_camera(uint3(slot%width,slot/width,0u),true);
}



// Frames with participating media reserve these side columns.
uint medium_word_at(uint column,uint slot) {
    // The additional owner words sit between the optical and light records.
    let owners = uint((frame.medium.w&2u)!=0u && column<MediumColumn.LightPoints);
    return path_settings.queue_layout.w-(MediumColumn.Count+owners-column)*path_settings.propagation.y+slot;
}
// Resolve visits each slot once, including vertices with both kinds of light.
static const uint medium_segment_bit=1u<<31u;
static const uint medium_scatter_bit=1u<<30u;
static const uint medium_direct_bit=1u<<29u;
static const uint medium_rgb_bit=1u<<28u;
static const uint medium_slot_mask=~(medium_rgb_bit|medium_segment_bit|medium_scatter_bit|medium_direct_bit);
void queue_medium(uint word,uint column,uint slot) {
    uint base=0u;
    let n=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(word,n,base);
    path_pixels[medium_word_at(column,WaveReadLaneFirst(base)+queue_lane_offset())]=slot;
}
bool has_world_medium() {
    return (frame.medium.w&1u)!=0u && material_words[frame.medium.x+2u]!=~0u;
}
// Bounds are in carrier-local space and widened at installation. The transformed
// direction is left unnormalized so that the endpoint remains in world metres.
bool crosses_medium(float3 origin,float3 direction,float maximum,out uint candidates) {
    candidates=~0u;
    if(!has_media() || maximum<=0.) return false;
    uint base=frame.medium.x;
    let world=has_world_medium();
    let count=material_words[base+1u];
    // Reuse conservative segment misses when exact traversal advances to the next
    // interval. Surface-owned volumes use the optical stack for membership.
    let collect=count<=32u && (frame.medium.w&2u)==0u;
    // World haze always admits the ray, but a local carrier missed by this
    // segment can still be skipped on every subsequent interval.
    if(world && (count==0u || !collect)) return true;
    if(collect) candidates=0u;
    for(uint i=0u;i<count;++i) {
        let desc=base+material_words[base]+i*REG_MEDIUM_BOUND_WORDS;
        let root=base+material_words[desc+1u];
        let inverse=transpose(object_normal(material_words[desc]));
        let o=mul(float4(origin,1.),inverse).xyz;
        let d=mul(float4(direction,0.),inverse).xyz;
        float near=0.,far=maximum;
        for(uint axis=0u;axis<3u;++axis) {
            let lo=asfloat(material_words[root+axis]);
            let hi=asfloat(material_words[root+4u+axis]);
            if(d[axis]==0.) {
                if(o[axis]<lo || o[axis]>hi) {far=-1.;break;}
            } else {
                let a=(lo-o[axis])/d[axis]; let b=(hi-o[axis])/d[axis];
                near=max(near,min(a,b)*(1.-4.*REG_FP32_EPSILON));
                far=min(far,max(a,b)*(1.+4.*REG_FP32_EPSILON));
            }
        }
        if(far>=near) {
            if(!collect) return true;
            candidates|=1u<<i;
        }
    }
    return world || (collect && candidates!=0u);
}
uint closest_slot(uint3 dispatch_id) {
    uint id=dispatch_id.x;
    if(path_settings.matte.w==0u && dense_camera_queue()) return id;
    return path_pixels[column_address(PathColumn.ClosestSlots,id)];
}
// A negative result requests the material evaluator with a point footprint.
float fixed_triangle_coverage(PathGeometry g,RayIntersection hit,uint r) {
    let record=material_records[r];
    if(material_blocks_connection(r) || (record.tag.x!=0u && record.extra.y>0. && material_words[record.tag.w-2u]==~0u)) return 1.;
    if(record.extra.y<=0. || (record.tag.x==0u && !material_alpha_attribute(r))) return ray_candidate_opacity<PathGeometry>(g,path_words,hit,r);
    return -1.;
}
#ifdef VORK_FILTERED_TRIANGLE_CLOSEST
StructuredBuffer<uint> coverage_table : register(t29);
float2x4 filtered_triangle_endpoint(RaytracingAccelerationStructure scene,float3 o,float3 d,float lo,float hi,uint mask,float2 pixel,float wavelength,StructuredBuffer<uint> table) {
    __intrinsic_asm "vork_filtered_intersect($0,$1,$2,$3,$4,$5,$6,$7,$8)";
}
#elif defined(VORK_NATIVE_TRIANGLE_CLOSEST)
// Closest writes a queue record. Shading reconstructs its transform from the object.
float2x4 native_triangle_endpoint(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask){ raytracing::intersector<raytracing::instancing,raytracing::triangle_data> intersector; intersector.assume_geometry_type(raytracing::geometry_type::triangle); intersector.set_triangle_cull_mode(raytracing::triangle_cull_mode::back); intersector.force_opacity(raytracing::forced_opacity::opaque); auto hit=intersector.intersect(raytracing::ray(origin,direction,minimum,maximum),scene,mask); if(hit.type==raytracing::intersection_type::none) return float2x4(float4(-1,0,0,0),float4(0)); return float2x4(float4(hit.distance,as_type<float>(hit.instance_id),as_type<float>(hit.user_instance_id),as_type<float>(hit.primitive_id)),float4(hit.triangle_barycentric_coord,0,0)); }($0,$1,$2,$3,$4,$5))";
}
#endif
// A camera path's point capture: its sample seed column and launch source.
struct ColumnPointSeed : IPointSeed {
    uint slot; uint2 source;
    __init(uint slot,uint2 source) {this.slot=slot;this.source=source;}
    uint seed(out uint2 launch) {launch=source;return path_pixels[column_address(PathColumn.SampleSeed,slot)];}
};
DielectricHit staged_closest_hit<P:IProgram,let fields:bool=false>(uint slot,uint event,RayDesc ray,uint2 source,float field_start=0.) {
    CandidateQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> query;
    query.TraceRayInline(path_scene, RAY_FLAG_CULL_BACK_FACING_TRIANGLES | (catcher_pass() ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE), event, ray);
    let g=PathGeometry(path_words,path_hit_buffers);
    let distance=ray.TMax-field_start;
    let field_origin=ray.Origin+field_start*ray.Direction;
    FieldRootCursor cursor={};
    DielectricHit closest={};
    float committed_distance=-1.;
    var crossings=procedural_crossings();
    let seeds=ColumnPointSeed(slot,source);
    bool querying=true;
    let visit_limit=REG_RAY_QUERY_CROSSING_ALLOWANCE+2u+field_visit_limit(g,path_settings.implicit.xy);
    for(uint trips=0u;;trips++) {
        if(loop_exhausted(trips,visit_limit,REG_LOOP_SITE_STAGED_CLOSEST)) {closest.t=-1.;return closest;}
        DielectricHit candidate={};
        bool triangle=false;
        if(querying) {
            if(crossings.pending<0. && !query.Proceed()) {
                committed_hit(query,g,ray.Origin,ray.Direction,crossings,closest);
                committed_distance=closest.t;
                if(!fields || path_settings.implicit.y==0u || distance<=0.) return closest;
                if(closest.t>=0.) closest.t-=field_start;
                querying=false;
                continue;
            }
            if(query.CandidateType()!=CANDIDATE_PROCEDURAL_PRIMITIVE) {
                if (query.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
                if (!catcher_keeps(query.CandidateInstanceID())) continue;
                let hit=RayIntersection(query.CandidateInstanceIndex(),query.CandidateInstanceID(),query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics());
                if(has_media() && (material_records[material_record(hit.instance_custom_data)].tag.z&REG_FLAG_MEDIUM_BOUNDARY)!=0u) continue;
                let owner=instance_has_solid_owner<PathGeometry>(g,hit.instance_index,path_settings.boundaries.xw);
#if (defined(VORK_PATH_MEDIA) || defined(VORK_MEDIUM_CAMERA_COVERAGE)) && !defined(VORK_PROGRAM_TRACE)
                if(fields) {
                    if(!candidate_covers_side(hit.instance_custom_data,query.CandidateTriangleFrontFace(),owner)) continue;
                    let coverage=fixed_triangle_coverage(g,hit,material_record(hit.instance_custom_data));
                    if(coverage>=0.) {
                        if(coverage>0.) query.CommitNonOpaqueTriangleHit();
                        continue;
                    }
                    triangle=true;
                    candidate.object=hit.instance_custom_data;
                    candidate.instance=hit.instance_index;
                    candidate.primitive=hit.primitive_index;
                    candidate.barycentrics=hit.barycentrics;
                    candidate.world_to_object=query.CandidateWorldToObject3x4();
                } else
#endif
                {
                    if(candidate_accepts<P,PathGeometry>(g,path_words,hit,query.CandidateTriangleFrontFace(),
                            query.CandidateWorldToObject3x4(),ray.Direction,float2(2.)/float2(path_image_size()),owner))
                        query.CommitNonOpaqueTriangleHit();
                    continue;
                }
            } else {
#ifdef VORK_TRIANGLE_GUIDES
                continue;
#else
                candidate.object=query.CandidateInstanceID();
                candidate.instance=query.CandidateInstanceIndex();
                candidate.primitive=query.CandidatePrimitiveIndex();
                candidate.world_to_object=query.CandidateWorldToObject3x4();
                if(!catcher_keeps(candidate.object)) continue;
                RayDesc clipped=ray;
                if(query.CommittedStatus()!=COMMITTED_NOTHING) clipped.TMax=query.CommittedRayT();
                if(!procedural_candidate(query,g,clipped,ray.Origin,ray.Direction,seeds,crossings,candidate)) continue;
#endif
            }
        } else if(!next_field_root<PathGeometry>(g,closest,path_settings.implicit.xy,field_origin,ray.Direction,distance,event,~0u,cursor,candidate)) {
            if(closest.field) closest.t+=field_start;
            else closest.t=committed_distance;
            return closest;
        }
        let scale=material_texture_scale;
        if(triangle) material_texture_scale=0.;
        let h=dielectric_surface<Unspecialized,P,PathGeometry>(g,candidate,ray.Direction,triangle ? 2./float2(path_image_size()) : float2(0.),Lobe(0u,0.));
        material_texture_scale=scale;
        let alpha=h.s.closure.geometry_opacity;
        if(querying) {
            if((triangle || !h.s.discarded) && candidate_scalar_opacity(material_record(candidate.object),alpha)>0.)
                commit_candidate(query,triangle,candidate,crossings);
        } else {
            let accepted=!h.s.discarded && alpha>0.;
            finish_field_root(cursor,candidate.t,closest.t>=0. ? closest.t : distance,accepted);
            if(accepted) closest=candidate;
        }
    }
}
void advance_flight(uint unit,float3 origin,float3 direction,inout PropagationCall flight) {
#ifdef VORK_INLINE_FLIGHT
    flight.direction=direction;
    flight.status=authored_segment(path_settings.authored_flight.x,frame.scene.x,origin,flight.direction,
        flight.escaped,flight.previous_distance,flight.distance,flight.radiance);
#else
    flight.position=origin;
    flight.direction=direction;
    flight.time=frame.scene.x;
    flight.base=path_settings.authored_flight.x;
#ifdef VORK_METAL
    flight=metal_path_call(unit,flight,vork_table_args);
#else
    CallShader(unit,flight);
#endif
#endif
}
void remember_hit_segment(uint slot,PropagationCall flight,float3 origin,float distance) {
    path_pixels[flight_word(slot,FlightPlane.Bounce)]=path_progress(slot);
    path_pixels[flight_word(slot,FlightPlane.PreviousDistance)]=asuint(flight.previous_distance);
    path_pixels[flight_word(slot,FlightPlane.Escaped)]=uint(flight.escaped);
    path_pixels[flight_word(slot,FlightPlane.Pending)]=asuint(max(0.,flight.distance-distance));
    store_flight_vector(slot,FlightPlane.HitPoint,origin+flight.direction*distance);
}
void store_field_hit(uint slot,DielectricHit hit) {
    path_pixels[column_address(PathColumn.HitInstance,slot)]=hit.instance;
    path_pixels[column_address(PathColumn.HitObject,slot)]=hit.object;
    path_pixels[column_address(PathColumn.HitPrimitive,slot)]=~0u;
    path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(hit.t);
    path_pixels[column_address(PathColumn.HitU,slot)]=0u;
    path_pixels[column_address(PathColumn.HitV,slot)]=0u;
    uint at=field_record(slot);
    write_walk_vector(PATH_FIELD_HIT_LOCAL(at),hit.field_hit.local);
    write_walk_vector(at+PATH_FIELD_HIT_NORMAL,hit.field_hit.normal);
    write_walk_vector(at+PATH_FIELD_HIT_SHADING_NORMAL,hit.field_hit.shading_normal);
}
#ifdef VORK_INLINE_FLIGHT
// Most segments of a curved flight cross empty space. An opaque query with no
// candidate handling proves that cheaply; the material-aware traversal then runs
// only for a segment that meets geometry. It is conservative: any triangle, either
// face, any procedural box or any implicit field sends the segment to that traversal.
bool flight_segment_empty(RayDesc ray,uint event) {
    if(path_settings.implicit.y!=0u) return false;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> probe;
    probe.TraceRayInline(path_scene,RAY_FLAG_NONE,event,ray);
    return !probe.Proceed() && probe.CommittedStatus()==COMMITTED_NOTHING;
}
#endif
#ifdef VORK_TRIANGLE_FLIGHT
// The installed acceleration structure contains only triangles. Keep the
// query local to the segment, including its side and coverage decisions.
DielectricHit flight_triangle_hit<P:IProgram>(RayDesc ray,uint event,bool force_candidates) {
    RayQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> query;
    query.TraceRayInline(path_scene,force_candidates ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE,event,ray);
    let g=PathGeometry(path_words,path_hit_buffers);
    for(uint trips=0u;query.Proceed();trips++) {
        if(loop_exhausted(trips,REG_RAY_QUERY_CANDIDATE_ALLOWANCE,REG_LOOP_SITE_FLIGHT_TRIANGLE)) {DielectricHit miss={};miss.t=-1.;return miss;}
        let object=query.CandidateInstanceID();
        if(!catcher_keeps(object)) continue;
        let instance=query.CandidateInstanceIndex();
        let owner=instance_has_solid_owner<PathGeometry>(g,instance,path_settings.boundaries.xw);
        if(!candidate_covers_side(object,query.CandidateTriangleFrontFace(),owner)) continue;
#ifndef VORK_FULL_FLIGHT_COVERAGE
        let candidate=RayIntersection(instance,object,query.CandidatePrimitiveIndex(),query.CandidateTriangleBarycentrics());
        if(!(candidate_coverage<P,PathGeometry>(g,path_words,candidate,query.CandidateWorldToObject3x4(),ray.Direction,2./float2(path_image_size()))>0.)) continue;
#endif
        query.CommitNonOpaqueTriangleHit();
    }
    DielectricHit hit={};
    hit.t=-1.;
    if(query.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
        hit.t=query.CommittedRayT();
        hit.instance=query.CommittedInstanceIndex();
        hit.object=query.CommittedInstanceID();
        hit.primitive=query.CommittedPrimitiveIndex();
        hit.barycentrics=query.CommittedTriangleBarycentrics();
        hit.world_to_object=query.CommittedWorldToObject3x4();
    }
    return hit;
}
#endif
uint clip_to_camera_emitter(bool camera,inout RayDesc ray) {
    uint source=~0u;
    if(frame.shadow_links.w!=0u && camera) {
        let light=camera_local_emitter(ray.Origin,ray.Direction,ray.TMin,ray.TMax,source);
        ray.TMax=light.distance;
    }
    return source;
}
bool shared_lamp_hits() {
#ifdef VORK_SHARED_LAMP_HITS
    return true;
#else
    return false;
#endif
}
bool continuation_lamp(uint i,LightValues lamp) {
    let record=lights[i];
    let required=REG_LIGHT_RAY_SHADOWED|REG_LIGHT_RAY_SHADOWED_BY_ALL;
    return lamp.position.w>0. && !emitter_delta(lamp)
        && (record.shadow_offsets[REG_LIGHT_RAY_WORD]&required)==required
        && (record.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&REG_LIGHT_LINK_ALL)!=0u;
}
// The analytic tree is stored in preorder. A binary subtree with n leaves
// occupies 2*n-1 records, so missing its bounds skips it without a stack.
bool lamp_bounds_hit(float3 origin,float3 inverse,bool3 parallel,float3 lower,float3 upper,float maximum) {
    if(any(parallel & ((origin<lower) | (origin>upper)))) return false;
    let a=(lower-origin)*inverse;
    let b=(upper-origin)*inverse;
    let near=select(parallel,float3(0.),min(a,b));
    let far=select(parallel,float3(maximum),max(a,b));
    return max(max(near.x,near.y),max(near.z,0.))<=min(min(far.x,far.y),min(far.z,maximum));
}
void collect_lamp_hits(uint slot,uint event,RayDesc ray,float blocker) {
    let world=load_vector(PathColumn.LastWorldX,slot);
    let maximum=blocker<0. ? ray.TMax : blocker+dot(ray.Origin-world,ray.Direction);
    let parallel=ray.Direction==float3(0.);
    let inverse=1./select(parallel,float3(1.),ray.Direction);
    let count=path_light_nodes[0].links.w;
    // Each lamp reached by this ray is clamped like any emitter a BSDF ray
    // reaches: on its own, at the limit after this continuation's roulette.
    // NEE clamps its one selected lamp the same way, so overlapping lamps
    // keep their separate contributions under either strategy.
    let limit=emitter_hit_limit(path_progress(slot)&255u,contribution_limits(slot));
    float3 light=0., throughput=0.;
    bool hit=false;
    uint dropped=0u;
    let nodes=2u*count-1u;
    uint index=0u;
    uint rng=0u;
    bool drawn=false;
    for(uint visits=0u;;visits++) {
        if(index>=nodes) break;
        if(loop_exhausted(visits,nodes,REG_LOOP_SITE_LAMP_HITS)) return;
        let node=path_light_nodes[index];
        if(!lamp_bounds_hit(world,inverse,parallel,node.lower_power.xyz,node.upper_infinite.xyz,maximum)) {
            index+=2u*node.links.w-1u;
            continue;
        }
        ++index;
        if(node.links.w!=1u) continue;
        var i=node.source.y;
        uint leaf=index-1u;
        // The members of a finite score run share their bounds and form one
        // subtree that this walk enters at the run's first lamp (lights/tree.rs).
        // One drawn member stands for the run, so coincident lamps cost one
        // evaluation instead of one each.
        float chosen=1.;
        let run_end=uint(lights[i].params.x);
        if(lights[i].position.w>0. && run_end>i+1u) {
            let members=run_end-i;
            uint root=index-1u;
            for(uint depth=0u;path_light_nodes[root].links.w<members;depth++) {
                if(loop_exhausted(depth,REG_LIGHT_TREE_MAX_DEPTH,REG_LOOP_SITE_LAMP_RUN_ROOT)
                    || loop_invalid_index(path_light_nodes[root].links.z,nodes,REG_LOOP_SITE_LAMP_RUN_ROOT)) return;
                root=path_light_nodes[root].links.z;
            }
            if(path_light_nodes[root].links.w!=members) {loop_report(REG_LOOP_SITE_LAMP_RUN_ROOT);return;}
            index=root+2u*members-1u;
            if(!drawn) rng=pixel_hash(path_pixels[column_address(PathColumn.Rng,slot)]^REG_SAMPLING_STREAM_LAMP_RUN);
            drawn=true;
            // A uniform rank from its own 32-bit word. The f32 power prefix can
            // give a weak member after a bright one no interval of its own, so
            // a draw by power would leave it no support. Words below
            // 2^32 mod members are redrawn: every residue then keeps exactly
            // 2^32 div members words, and every member probability 1/members
            // (lamp_run_rank in lights/distribution.rs mirrors this).
            let rejected=(0u-members)%members;
            for(uint draws=0u;;draws++) {
                if(loop_exhausted(draws,REG_LAMP_RUN_RANK_DRAWS,REG_LOOP_SITE_LAMP_RUN_RANK)) return;
                rng=pixel_hash(rng+REG_PIXEL_HASH_STREAM_STEP);
                if(rng>=rejected) break;
            }
            let offset=rng%members;
            i+=offset;
            // The run has consecutive active ranks. Replay the selected lamp's
            // tree probability independently of the cursor that skipped the run.
            if(surface_lamp_tree(count)) leaf=path_light_nodes[node.source.z+offset].source.w;
            chosen=1./float(members);
        }
        if((lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&event)==0u) continue;
        let lamp=light_values<Unspecialized>(i);
        if(!continuation_lamp(i,lamp)) continue;
        let end=emitter_eval_li<Unspecialized>(lamp,world,ray.Direction);
        if(end.pdf<=0. || end.distance>=maximum || !any(end.radiance>0.)) continue;
        // Most diffuse rays miss every lamp. Only accepted hits need the
        // scatter record and the competing sampling densities.
        // Linked selection never replays, so every active lamp is eligible.
        LampMixture mixture={asfloat(path_pixels[lamp_replay_word(slot,LampReplayPlane.Total)]),count};
        let normal=asfloat(uint3(path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalX)],
            path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalY)],path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalZ)]));
        let pdf=asfloat(path_pixels[column_address(PathColumn.PreviousPdf,slot)]);
        let proposal=emitter_proposal(lamp,world,limit<=0.);
        let density=emitter_proposal_pdf(end.pdf,proposal);
        let guide=SurfaceLightTreeGuide(world,float4(normal,0.));
        let mass=surface_lamp_tree(count) ? light_tree_probability<SurfaceLightTreeGuide>(path_light_nodes,leaf,guide,.01)
            : mixture.member_mass(i,world,guide.receiver,replay_lamp_lobes(slot));
        let value=path_spectrum(end.radiance,true)*(pdf>0. ? mis_power(pdf,mass*density) : 1.);
        if(!hit) throughput=load_vector(PathColumn.ThroughputR,slot);
        hit=true;
        // Each member keeps its own clamp; the draw divides the clamped value.
        light+=clamp_sample(throughput*value,limit,dropped)/chosen;
    }
    if(hit) {
        store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+light);
        record_light_drops(slot,dropped);
    }
}
void closest_hit<P:IProgram,let propagated:bool>(uint3 dispatch_id) {
    uint slot=closest_slot(dispatch_id);
    if(replay_camera_nulls(slot)) catcher_without_cg=false;
    uint event = ray_permissions(slot);
    if (event == 0u) return;
    let camera=camera_segment(slot);
    let film_flags=column_address(PathColumn.FilmFlags,slot);
    if(frame.shadow_links.w!=0u || has_media())
        path_pixels[film_flags]&=~(film_analytic_emitter|uint(EndpointKind.Geometry));
    restore_wavelength(slot);
    var ray=path_segment_ray(slot);
    PropagationCall flight={};
    PropagationCycle cycle={};
    var maximum=ray.TMax;
    float pending=0.;
    float travelled=0.;
    if(propagated && path_pixels[flight_word(slot,FlightPlane.Bounce)]==path_progress(slot)) {
        flight.previous_distance=asfloat(path_pixels[flight_word(slot,FlightPlane.PreviousDistance)]);
        flight.escaped=path_pixels[flight_word(slot,FlightPlane.Escaped)]!=0u;
        travelled=length(ray.Origin-flight_vector(slot,FlightPlane.HitPoint));
        pending=max(0.,asfloat(path_pixels[flight_word(slot,FlightPlane.Pending)])-travelled);
    }
    float near_clip=0.;
    // A null transmission changes the geometry mask while the camera still owns the ray.
    if(propagated && camera) {
        near_clip=asfloat(path_pixels[flight_word(slot,FlightPlane.NearClip)]);
        maximum=asfloat(path_pixels[flight_word(slot,FlightPlane.FarClip)]);
    }
#ifdef VORK_PATH_MEDIA
    SegmentLights visits={};
    visits.rng=pixel_hash(path_pixels[column_address(PathColumn.Rng,slot)]^0x72fe009du);
#endif
#ifdef VORK_INLINE_FLIGHT
    float3 weight=load_vector(PathColumn.ThroughputR,slot);
    let flight_rng=path_pixels[column_address(PathColumn.Rng,slot)];
#endif
    for(uint steps=0u;;steps++) {
        if(loop_exhausted(steps,REG_FLIGHT_DISPATCH_STEPS,REG_LOOP_SITE_CLOSEST_FLIGHT)) {route_after_surface(slot,false,false);return;}
    bool visible=true;
    if(propagated) {
#ifndef VORK_INLINE_FLIGHT
        let weight=load_vector(PathColumn.ThroughputR,slot);
        let flight_rng=path_pixels[column_address(PathColumn.Rng,slot)];
#endif
        if(pending>0.) {
            flight.distance=pending;
            flight.direction=ray.Direction;
            flight.radiance=float3(1.);
            pending=0.;
        } else if(!flight.escaped && cycle.repeats(ray.Origin,ray.Direction,flight.previous_distance,0.,weight,flight_rng)) flight.status=2u;
        else {
            advance_flight(path_settings.authored_flight.y,ray.Origin,ray.Direction,flight);
        }
        if(flight.status!=0u) {
#ifdef VORK_INLINE_FLIGHT
            store_vector(PathColumn.ThroughputR,slot,weight);
#endif
            if(flight.status==3u) path_boundary_error(REG_PATH_PROPAGATION_ERROR,1u);
            if(flight.status==2u) path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_stalled;
#ifdef VORK_PATH_MEDIA
            flush_segment_light(slot,visits);
#endif
            route_after_surface(slot,false,false);
            return;
        }
        if(deferred_spectrum()) scale_prefix(slot,flight.radiance);
#ifdef VORK_INLINE_FLIGHT
        weight*=flight.radiance;
#else
        store_vector(PathColumn.ThroughputR,slot,weight*flight.radiance);
#endif
        ray.Direction=flight.direction;
        ray.TMax=flight.distance;
        if(camera) {
            let far=min(ray.TMax,maximum-travelled);
            let near=max(0.,near_clip-travelled);
            visible=near<=far;
            ray.TMax=max(0.,far);
            // Keep the segment's existing medium/optical start when visibility is empty.
            ray.TMin=min(ray.TMax,near);
        }
#ifndef VORK_INLINE_FLIGHT
        store_vector(PathColumn.OriginX,slot,ray.Origin);
        store_vector(PathColumn.DirectionX,slot,ray.Direction);
#endif
    }
#ifdef VORK_PATH_MEDIA
    let medium_ray=ray;
#endif
    if(propagated && visible && ray.TMax<REG_FP32_MAX) ray.TMax=asfloat(asuint(ray.TMax)+1u);
    var light_source=~0u;
    if(visible) light_source=clip_to_camera_emitter(camera,ray);
#if defined(VORK_INLINE_FLIGHT) && !defined(VORK_PATH_MEDIA) && !defined(VORK_TRIANGLE_FLIGHT)
    // Without tracked optics, the miss branch below only moves a finite segment's
    // origin. Do that here for a proven-empty segment that meets no camera-visible
    // emitter; the full loop body costs about as much as the traversal it would skip.
    if(light_source==~0u && flight.distance<REG_FP32_MAX && !tracks_optics() && !arrival_sensor() && (!visible || flight_segment_empty(ray,event))) {
        travelled+=flight.distance;
        ray.Origin+=ray.Direction*flight.distance;
        continue;
    }
#endif
    DielectricHit hit={};
    hit.t=-1.;
    if(visible) {
#if defined(VORK_NATIVE_TRIANGLE_CLOSEST)
#ifdef VORK_FILTERED_TRIANGLE_CLOSEST
    let endpoint=filtered_triangle_endpoint(path_scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,event,2./float2(path_image_size()),vork_path_wavelength,coverage_table);
#else
    let endpoint=native_triangle_endpoint(path_scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,event);
#endif
    hit.t=endpoint[0].x;
    hit.instance=asuint(endpoint[0].y);
    hit.object=asuint(endpoint[0].z);
    hit.primitive=asuint(endpoint[0].w);
    hit.barycentrics=endpoint[1].xy;
#elif defined(VORK_TRIANGLE_FLIGHT)
    // The installed scene has only triangles. One traversal supplies both
    // the empty-segment test and the endpoint, without a field-root cursor.
    hit=flight_triangle_hit<P>(ray,event,catcher_pass());
#else
    hit=staged_closest_hit<P,propagated>(slot,event,ray,has_procedural_hits() ? gaussian_source(slot) : uint2(~0u),ray.TMin);
#endif
    }
    if(!propagated && shared_lamp_hits() && (path_pixels[column_address(PathColumn.RayEvent,slot)]&lamp_replay_event)!=0u) {
        collect_lamp_hits(slot,event,ray,hit.t);
        path_pixels[column_address(PathColumn.RayEvent,slot)]=event;
    }
#ifdef VORK_INLINE_FLIGHT
    if(hit.t>=0. || hit.field || light_source!=~0u || flight.distance==REG_FP32_MAX) {
        store_vector(PathColumn.ThroughputR,slot,weight);
        store_vector(PathColumn.OriginX,slot,ray.Origin);
        store_vector(PathColumn.DirectionX,slot,ray.Direction);
    }
#endif
    if(tracks_optics()) path_pixels[column_address(PathColumn.Interface,slot)]=0u;
    let field_distance=hit.field ? hit.t : -1.;
    if(hit.field) store_field_hit(slot,hit);
    else if(hit.t>=0.) {
        path_pixels[column_address(PathColumn.HitInstance,slot)]=hit.instance;
        path_pixels[column_address(PathColumn.HitObject,slot)]=hit.object;
        path_pixels[column_address(PathColumn.HitPrimitive,slot)]=hit.primitive;
        path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(hit.t);
        if(hit.barycentrics.x<0.) store_vector(PathColumn.PointWorldX,slot,hit.gaussian_point);
        path_pixels[column_address(PathColumn.HitU,slot)]=asuint(hit.barycentrics.x);
        path_pixels[column_address(PathColumn.HitV,slot)]=asuint(hit.barycentrics.y);
    }
    let kind=hit.field || hit.t>=0. ? EndpointKind.Geometry : light_source!=~0u ? EndpointKind.Analytic : EndpointKind.Open;
    if(kind==EndpointKind.Analytic) {
        path_pixels[film_flags]|=film_analytic_emitter;
        path_pixels[column_address(PathColumn.HitPrimitive,slot)]=light_source;
        path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(ray.TMax);
    } else if(!propagated && has_media() && kind==EndpointKind.Geometry)
        path_pixels[film_flags]|=uint(EndpointKind.Geometry);
#ifdef VORK_PATH_MEDIA
    if(propagated) {
        let endpoint=kind==EndpointKind.Geometry ? hit.t : kind==EndpointKind.Analytic ? ray.TMax : flight.distance;
        if(chord_medium_leg<P>(slot,dispatch_id.x,medium_ray,endpoint,kind,visits)) {
            flush_segment_light(slot,visits);
            return;
        }
        if(kind!=EndpointKind.Open || flight.distance==REG_FP32_MAX) {
            flush_segment_light(slot,visits);
        }
    }
#endif
    if(propagated && camera && hit.t>=0.) {
        // Null continuations resume with the unused part of each clip distance.
        path_pixels[flight_word(slot,FlightPlane.NearClip)]=asuint(max(0.,near_clip-(travelled+hit.t)));
        path_pixels[flight_word(slot,FlightPlane.FarClip)]=asuint(max(0.,maximum-(travelled+hit.t)));
    }
    if(field_distance>=0.) {
        remember_hit_segment(slot,flight,ray.Origin,field_distance);
        route_medium_endpoint(slot,path_pixels[column_address(PathColumn.HitInstance,slot)],path_pixels[column_address(PathColumn.HitObject,slot)]);
        return;
    }
    if (hit.t<0.) {
        if(kind==EndpointKind.Analytic) {
            if(propagated || (path_settings.implicit.y==0u && !has_media()))
                enqueue(PathQueue.Miss, PathColumn.MissSlots, slot);
            return;
        }
        if(propagated && flight.distance<REG_FP32_MAX) {
            let next=ray.Origin+ray.Direction*flight.distance;
            float ior=1.;
            if(tracks_optics()) {
                let state=occupancy(slot);
                if(!has_media() || asfloat(path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)])>=0.)
#ifdef VORK_INLINE_FLIGHT
                    weight*=attenuate_path_prefix(slot,state.current(),max(0.,flight.distance-ray.TMin));
#else
                    store_vector(PathColumn.ThroughputR,slot,load_vector(PathColumn.ThroughputR,slot)*attenuate_path_prefix(slot,state.current(),max(0.,flight.distance-ray.TMin)));
#endif
                ior=state.ior();
            }
            if(arrival_sensor()) advance_optics(slot,next,ior);
            travelled+=flight.distance;
            ray.Origin=next;
            continue;
        }
        if(!propagated && (path_settings.implicit.y!=0u || has_media())) path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(-1.);
        else enqueue(PathQueue.Miss, PathColumn.MissSlots, slot);
        return;
    }
    if(propagated) remember_hit_segment(slot,flight,ray.Origin,hit.t);
    if(!propagated && path_settings.implicit.y!=0u) return;
    if(propagated || !has_media()) route_medium_endpoint(slot,hit.instance,hit.object);
    return;
    }
}
void merge_field_crossings<P:IProgram>(uint3 dispatch_id) {
    uint slot=closest_slot(dispatch_id);
    if(path_pixels[column_address(PathColumn.RayEvent,slot)]==0u) return;
    restore_wavelength(slot);
    DielectricHit hit={};
    hit.t=asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
    let film_flags=column_address(PathColumn.FilmFlags,slot);
    let emitter=(path_pixels[film_flags]&film_analytic_emitter)!=0u;
    let maximum=emitter ? hit.t : asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]);
    if(emitter) hit.t=-1.;
    if (hit.t>=0.) {
        hit.instance=path_pixels[column_address(PathColumn.HitInstance,slot)];
        hit.object=path_pixels[column_address(PathColumn.HitObject,slot)];
    }
    let g=PathGeometry(path_words,path_hit_buffers);
    if(replay_camera_nulls(slot)) catcher_without_cg=false;
    hit=merge_field_hits<P,PathGeometry>(g,hit,path_settings.implicit.xy,load_vector(PathColumn.OriginX,slot),
        load_vector(PathColumn.DirectionX,slot),maximum,
        ray_permissions(slot));
    if(hit.field) {
        path_pixels[film_flags]=(path_pixels[film_flags]&~film_analytic_emitter)|uint(EndpointKind.Geometry);
        store_field_hit(slot,hit);
    }
    if(has_media()) return;
    if(hit.t<0.) enqueue(PathQueue.Miss,PathColumn.MissSlots,slot);
    else route_medium_endpoint(slot,hit.instance,hit.object);
}
void route_medium_endpoint(uint slot,uint instance,uint object) {
    let g=PathGeometry(path_words,path_hit_buffers);
    if(has_procedural_hits()) {
        uint2 source=uint2(~0u);
        if(asfloat(path_pixels[column_address(PathColumn.HitU,slot)])<0.) {
            source=gaussian_launch_source(g,instance,path_pixels[column_address(PathColumn.HitPrimitive,slot)],object);
        }
        set_gaussian_source(slot,source);
    }
    // Camera boundary admission consumes its list before the first intersection.
    // Reuse those slots for opaque endpoints until this round's shading completes.
    uint flags=material_records[material_record(object)].tag.z;
    if ((flags&(REG_FLAG_NO_SURFACE_SCATTER|REG_FLAG_VERTEX_ALPHA))==REG_FLAG_NO_SURFACE_SCATTER
        && !tracks_optics() && !arrival_sensor() && !spectral_camera() && !has_catcher_film()
        && (objects[object].metadata.y&REG_OBJECT_HOLDOUT)==0u) {
        append_boundary(PATH_QUEUE_OPAQUE_ENDPOINT,PathColumn.CameraBoundarySlots,slot);
        return;
    }
    if (tracks_optics() && (path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u ||
        (instance_solid<PathGeometry>(g,instance,path_settings.boundaries.xw)!=0xffffffffu &&
         (material_records[material_record(object)].tag.z&REG_FLAG_NO_SOLID_BOUNDARY)==0u)))
        append_boundary(PATH_QUEUE_BOUNDARY,PathColumn.BoundarySlots,slot);
    else publish_surface(slot,object);
}
uint surface_bucket(uint object) {
    let record=material_records[material_record(object)];
    return asuint(record.extra.w) >> REG_MATERIAL_SURFACE_BUCKET_SHIFT;
}
void publish_surface(uint slot,uint object) {
    uint buckets=uint(path_settings.clamp.z);
    uint region=slot/max(PATH_REGION_BUCKET_MIN_SIZE,PATH_REGION_TABLES*buckets);
    uint bucket=surface_bucket(object);
    uint address=region_counts()+PATH_REGION_TABLES*region*buckets+bucket;
    uint count=WaveActiveCountBits(true);
    if (uniform_queue_address(address)) {
        if (WaveIsFirstLane()) InterlockedAdd(path_pixels[address], count);
    } else InterlockedAdd(path_pixels[address],1u);
    uint last=WaveActiveMax(region)+1u;
    if (WaveIsFirstLane()) publish_regions(PATH_QUEUE_REGION_PREFIX, last);
    enqueue(PathQueue.Surface, PathColumn.UnsortedSlots, slot);
}

void weight_miss_arrivals(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.MissSlots,dispatch_id.x)];
    restore_wavelength(slot);
    var distance=REG_FP32_MAX;
    if(arrival_sensor() && (path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_analytic_emitter)!=0u) {
        let origin=load_vector(PathColumn.OriginX,slot);
        let direction=load_vector(PathColumn.DirectionX,slot);
        let endpoint=origin+direction*asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
        distance=camera_value(slot,CameraPlane.OpticalLength)+length(endpoint-camera_vector(slot,CameraPlane.PhysicalOrigin))*occupancy(slot).ior();
    }
    store_vector(PathColumn.ThroughputR,slot,load_vector(PathColumn.ThroughputR,slot)*arrival(slot,distance));
}
void shade_miss(uint3 dispatch_id) {
    uint slot = path_pixels[column_address(PathColumn.MissSlots, dispatch_id.x)];
    restore_wavelength(slot);
    let events=path_pixels[column_address(PathColumn.RayEvent,slot)];
    uint event=events & ray_permission_mask;
    uint groups = path_pixels[column_address(PathColumn.LightGroups, slot)];
    float3 direction = load_vector(PathColumn.DirectionX, slot);
    uint width=path_image_size().x;
    path_camera_pixel=slot_pixel(slot);
    if (path_settings.pool.y>1u) path_environment_plane = sample_plane(slot);
    // Opacity cutouts preserve the incoming event. Straight glass owns the film
    // sample too, but reaches the World with transmission visibility.
    bool primary = event == REG_RAY_CAMERA;
    let emitter=(path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_analytic_emitter)!=0u;
    float alpha = primary && frame.flags.z > 0. && !emitter ? 0. : 1.;
    float3 sky = float3(0.);
    bool volume = last_scatter_event(events) == REG_RAY_VOLUME && has_media();
    var throughput=load_vector(PathColumn.ThroughputR,slot);
    if(emitter) {
        let source=path_pixels[column_address(PathColumn.HitPrimitive,slot)];
        let origin=load_vector(PathColumn.OriginX,slot);
        if(first_outputs_requested() && !catcher_pass() && path_pixels[column_address(PathColumn.FirstAccepted,slot)]==0u
            && (path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_scattered_camera)==0u)
            write_camera_depth(slot,origin+direction*asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]));
        sky=path_spectrum(emitter_eval_li<Unspecialized>(specialized_light<Unspecialized>(lights[source]),origin,direction).radiance,true);
        if(!has_media() && tracks_optics())
            throughput*=occupancy(slot).attenuation(asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]));
    } else if (alpha > 0.) {
        if(has_authored_flight && primary && path_settings.matte.z==PATH_CAMERA_ENVIRONMENT_PROPAGATED) {
            PathCameraRay environment={};
            environment.origin=flight_vector(slot,FlightPlane.Observer);
            environment.direction=direction;
#ifdef VORK_METAL
            environment=metal_path_call(0u,environment,vork_table_args);
#else
            CallShader(0u,environment);
#endif
            escaped_environment=environment.weight;
        }
        // After a medium scatter the stored environment weight holds each component's links.
        sky = primary && frame.environment.w == 0. ? path_spectrum(frame.background.rgb, true)
            : path_environment(direction, event, groups, authored_camera() ? camera_vector(slot,CameraPlane.Observer) : frame.eye.xyz, volume);
    }
    float pdf = abs(asfloat(path_pixels[column_address(PathColumn.PreviousPdf, slot)]));
    if (volume) {
        for (uint i=0u;i<3u;++i) sky[i]*=asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+i,slot)]);
    }
    float mis = pdf>0. && has_authored_flight ? mis_power(pdf,1./(4.*REG_PI)) : ((environment_strategy() || volume) && pdf>0. ? mis_power(pdf,environment_density(direction)) : 1.);
    float limit = emitter_hit_limit(path_progress(slot) & 255u,contribution_limits(slot));
    uint dropped = 0u;

    float3 term = clamp_sample(throughput * sky * mis, limit, dropped);
    record_light_drops(slot,dropped);
    store_vector(PathColumn.RadianceR, slot, load_vector(PathColumn.RadianceR, slot) + term);
    if(alpha==0.) {
        uint at=column_address(PathColumn.FilmFlags,slot);
        path_pixels[at]=(path_pixels[at]&~film_covered) | (has_media() ? film_medium_escape : 0u);
    }
    route_after_surface(slot,false,false);
}

float film_measure(uint slot) {
    return has_media() ? asfloat(path_pixels[medium_word_at(MediumColumn.FilmMeasure,slot)]) : 1.;
}
float3 film_radiance(uint slot,float3 light) {
    let weight=weighted_camera() ? camera_vector(slot,weight_plane()) : float3(1.);
    return light*weight*frame.radiance.w*film_measure(slot);
}

// Commit this camera sample once, after its last contributing path finishes.
bool commit_film_sample(uint slot,uint2 pixel,inout float4 value,bool invalid,bool stalled) {
    uint address=pixel.y*path_image_size().x+pixel.x;
    if(path_settings.pool.y==1u && first_outputs_requested()) {
        if((path_pixels[column_address(PathColumn.FilmFlags,slot)]&(1u<<uint(FilmBit.Holdout)))!=0u)
            value=float4(0.,0.,0.,float(frame.flags.z==0.));
        if((path_settings.sampling.w&PATH_OUTPUT_DEPTH)!=0u)
            field_depth[pixel]=float2(asfloat(path_pixels[column_address(PathColumn.SampleDepth,slot)]));
    }
    if(nominal_controls()) return true;
    bool guides=path_settings.environment.w!=0u;
    float measure=film_measure(slot);
    if (path_settings.pool.y>1u) value.rgb*=frame.radiance.w;
    else value.rgb=film_radiance(slot,value.rgb);
    if(frame.flags.z>0.) value.w*=measure;
    float4 albedo=0.,normal=0.;
    if(guides) {
        for(uint k=0u;k<4u;++k) albedo[k]=asfloat(path_pixels[optional_word(slot,k)]);
        for(uint k=0u;k<3u;++k) normal[k]=asfloat(path_pixels[optional_word(slot,PATH_GUIDE_ALBEDO_PLANES+k)]);
        albedo*=measure; normal*=measure;
        invalid=invalid || !all(isfinite(albedo)) || !all(isfinite(normal));
    }
#ifdef VORK_TEST_POISON_PATH_SAMPLE
    // Publication sees the absolute sample index, including in batched frames.
    poison_path_sample(address, uint(frame.temporal.x), value);
#endif
    invalid=invalid || !all(isfinite(value));
    uint channels=path_settings.environment.z;
    for(uint a=0u;a<channels;++a) {
        if(has_media()) path_aovs[address*channels+a]*=measure;
        invalid=invalid || !all(isfinite(path_aovs[address*channels+a]));
    }
    if(invalid || (has_authored_flight && stalled)) {
#ifdef VORK_STAGED_PROPAGATION
        if(stalled) {
            record_medium_discarded_radiance(value.rgb);
            add_counter64(shader_errors,REG_TERMINATED_MEDIUM_PATHS_WORD,1u);
        }
#endif
        value=0.; albedo=0.; normal=0.;
        for(uint a=0u;a<channels;++a) path_aovs[address*channels+a]=0.;
#ifdef VORK_STAGED_PROPAGATION
        if(invalid)
#endif
        add_counter64(shader_errors,REG_DROPPED_PATH_SAMPLES_WORD,1u);
        mark_invalid_pixel(address);
    }
    if(guides) {
        if(uint(frame.temporal.x)>0u) {
            let index=uint(frame.temporal.x);
            if ((asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) != 0u) {
                let weight=path_sample_weight(pixel,index,path_moments[address],uint(frame.temporal.y),exposure_seed());
                let correction=float(index+1u)*weight-1.;
                albedo+=(albedo-path_guides[2u*address]/float(index))*correction;
                normal.xyz+=(normal.xyz-path_guides[2u*address+1u].xyz/float(index))*correction;
            }
            albedo+=path_guides[2u*address];
            normal+=path_guides[2u*address+1u];
        }
        path_guides[2u*address]=albedo;
        path_guides[2u*address+1u]=normal;
    }
    return !invalid && (!has_authored_flight || !stalled);
}

float4 update_adaptive_film(uint2 pixel, uint width, float4 value) {
    uint address = pixel.y * width + pixel.x;
    uint index = uint(frame.temporal.x);
    PathMoment moment = {};
    if (index > 0u) moment = path_moments[address];
    return finish_path_sample(address, index, value, moment, exposure_seed());
}

void publish_camera_result(uint slot) {
    uint width = path_image_size().x;
    uint2 pixel = slot_pixel(slot);
    if(nominal_controls()) {
        float4 unused=0.;
        commit_film_sample(slot,pixel,unused,false,false);
        return;
    }
    restore_wavelength(slot);
    let radiance=load_vector(PathColumn.RadianceR,slot);
    let flags=path_pixels[column_address(PathColumn.FilmFlags,slot)];
    float coverage=float(flags&film_covered);
    if(has_media()) {
        if((flags&film_medium_escape)!=0u) {
            float3 transmitted;
            for(uint k=0u;k<3u;k++) transmitted[k]=asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]);
            coverage=1.-dot(transmitted,float3(1./3.));
        }
    }
    float4 value=float4(radiance,coverage);
    if (path_settings.pool.y>1u) {
        // A later spatial tile reuses the slot before exposure-order publication.
        if (weighted_camera()) value.rgb*=camera_vector(slot,weight_plane());
        // Publication decodes the film flags after adaptive admission.
        value.w=asfloat(flags);
        store_output(output_address(sample_plane(slot),pixel.y*width+pixel.x,0u),value);
    } else {
        if (!has_catcher_film()) {
            commit_film_sample(slot,pixel,value,(flags&film_invalid)!=0u,has_authored_flight && (flags&film_stalled)!=0u);
            if ((asuint(path_settings.adaptive.w) & PATH_ADAPTIVE) != 0u)
                value = update_adaptive_film(pixel, width, value);
        }
        path_output[pixel]=value;
    }
}

void finish_opaque(uint3 dispatch_id) {
    uint slot = path_pixels[column_address(PathColumn.FinishSlots, dispatch_id.x)];
    var state=occupancy(slot);
    if(state.count!=0u) {
        state.clear();
        store_occupancy(slot,state);
    }
#ifdef VORK_PHOTON_CAUSTICS
    if(photon_pass()) return;
#endif
    publish_camera_result(slot);
}

void adaptive_moments(uint3 dispatch_id) {
    uint slot = path_pixels[column_address(PathColumn.FinishSlots, dispatch_id.x)];
    uint width = path_image_size().x;
    uint2 pixel=slot_pixel(slot);
    path_output[pixel] = update_adaptive_film(pixel, width, path_output[pixel]);
}
// A connection owns its result until its parent resumes after visibility.
// Pane scenes have neither authored flight nor participating media. Their ray
// records start directly after the optional tail, before the first round header.
uint pane_record(uint slot) { return path_settings.queue_layout.w+PATH_PANE_WORDS*slot; }
uint connection_term_count() { return path_settings.propagation.w; }
uint segment_light_term() { return connection_term_count()-REG_PATH_ANALYTIC_TERMS; }
uint connection_mask(uint first,uint count) { return ((1u<<count)-1u)<<first; }
#define connection_first_vertex_shift 31u
#define connection_first_vertex 0x80000000u
#define connection_secondary_shift 16u
#define connection_secondary_mask 15u
static const uint surface_connection_mask=(1u<<REG_PATH_SURFACE_TERMS)-1u;
static const uint surface_flight_bit_offset=REG_PATH_SURFACE_TERMS+1u;
// Physical flight is shared by timing and Beer attenuation. Visibility owns
// its displaced ray endpoints independently.
struct OutgoingSegment {
    uint owner;
    float distance;
    DielectricSegment medium() { return owner!=0u ? read_segment(owner) : path_segment(path_air()); }
    float arrival_length(float prefix) {
        return distance<REG_FP32_MAX ? prefix+distance*medium().ior : REG_FP32_MAX;
    }
};
// Thickness measurement borrows the random-walk record until Surface.
#define slab_thickness(base) base
#define slab_chord 1u
#define slab_light_axis 2u
#define slab_exit_distance 5u
#define slab_response 6u
#define slab_exit_point 9u
#define slab_light 12u
#define slab_probability 13u
struct OpaqueConnection {
    float3 origin;
    float3 direction;
    float maximum;
    uint mask;
    uint caster_groups;
    float3 value;
    OutgoingSegment segment;
};
bool first_outputs_requested() { return (path_settings.sampling.z&PATH_FIRST_OUTPUTS)!=0u; }
uint connection_base() {
    return work_column(PathColumn.FinishSlots,path_settings.propagation.y,0u)+(1u+PATH_PROCEDURAL_PLANES*uint(has_procedural_hits()))*path_settings.propagation.y;
}
// All surface terms of one result group leave the same vertex. This pair is
// published once with that group and retired with its RGB results.
uint result_gaussian_source(uint slot) {
    return connection_base()-PATH_GAUSSIAN_SOURCE_PLANES*path_settings.propagation.y+PATH_GAUSSIAN_SOURCE_PLANES*slot;
}
void set_gaussian_source(uint slot,uint2 source) {
    let at=result_gaussian_source(slot);
    path_pixels[at]=source.x;
    path_pixels[at+1u]=source.y;
}
uint2 gaussian_source(uint slot) {
    let at=result_gaussian_source(slot);
    return uint2(path_pixels[at],path_pixels[at+1u]);
}
static const uint volume_connection_mask=1u<<30u;
uint2 connection_gaussian_source(uint slot,uint kind) {
    return (kind&volume_connection_mask)!=0u ? uint2(~0u) : gaussian_source(slot);
}
// A negative length marks a term whose flight evaluated the sensor at the emitter.
static const float detected_flight_length=-1.;
static const uint detected_emission_bit=1u<<30u;
uint medium_length_plane(uint term) {
    if(term>=segment_light_term()) return uint(CameraPlane.SegmentLightLength)+term-segment_light_term();
    if(term<REG_PATH_ENVIRONMENT_BASE) return uint(CameraPlane.LightLength)+term-REG_PATH_ANALYTIC_BASE;
    return term==REG_PATH_MEDIUM_MESH_TERM ? uint(CameraPlane.MeshLength) : uint(CameraPlane.FieldLength);
}
// A connection stores its physical RGB row. Group neighbouring slots so
// Resolve finds the terms for the same wave close together.
uint result_id(uint slot,uint term) {
    uint first=slot&~31u;
    uint width=min(32u,path_settings.propagation.y-first);
    return first*connection_term_count()+term*width+(slot-first);
}
uint result_block(uint id) {
    uint terms=connection_term_count();
    return terms==8u ? (id>>8u)*32u : (id/(32u*terms))*32u;
}
uint result_slot(uint id) {
    uint first=result_block(id);
    uint width=min(32u,path_settings.propagation.y-first);
    return first+(width==32u ? (id&31u) : (id-first*connection_term_count())%width);
}
uint result_address(uint slot,uint term) { return connection_base()+result_id(slot,term)*PATH_RESULT_WORDS; }
void save_term(uint id, float3 value) {
    uint destination=connection_base()+id*PATH_RESULT_WORDS;
    for (uint i = 0u; i < 3u; ++i) path_pixels[destination + i] = asuint(value[i]);
}
// Each field spans the compact connection queue.
uint connection_record(uint id) {
    return connection_base()+path_settings.queue_layout.x*PATH_RESULT_WORDS+id;
}
uint connection_word(uint record,uint field) {
    return record+field*path_settings.queue_layout.x;
}
static const uint connection_origin_word=PATH_CONNECTION_ORIGIN;
static const uint connection_direction_word=PATH_CONNECTION_DIRECTION;
static const uint connection_value_word=PATH_CONNECTION_VALUE;
static const uint connection_distance_word=PATH_CONNECTION_DISTANCE;
static const uint connection_flags_word=PATH_CONNECTION_FLAGS;
float3 connection_vector(uint record,uint field) {
    return asfloat(uint3(path_pixels[connection_word(record,field)],path_pixels[connection_word(record,field+1u)],path_pixels[connection_word(record,field+2u)]));
}
void store_connection_vector(uint record,uint field,float3 value) {
    for(uint i=0u;i<3u;++i) path_pixels[connection_word(record,field+i)]=asuint(value[i]);
}
float connection_distance(uint record) {
    return asfloat(path_pixels[connection_word(record,connection_distance_word)]);
}
uint connection_flags(uint record) {
    return path_pixels[connection_word(record,connection_flags_word)];
}
#define blocker_more_shift 31u
#define blocker_more_bit 0x80000000u
#define blocker_opacity_mask 0x7fffffffu
static const uint flight_emission=0x100u,flight_light=0x200u;
static const uint linked_casters_bit=1u<<29u;
// A deferred path can enter glass while its earlier RGB visibility ray is pending.
static const uint rgb_connection_bit=1u<<28u;
void restore_incident_wavelength(uint slot,bool rgb) {
    restore_wavelength(slot);
    if(rgb) {
        vork_path_wavelength=0.;
        path_sensor_context.wavelength=0.;
    }
}
void restore_connection_wavelength(uint record,uint slot) {
    restore_incident_wavelength(slot,(connection_flags(record)&rgb_connection_bit)!=0u);
}
// An analytic light's connection, shadowed or not: the rays visible_shadow governs.
bool light_shadow_connection(uint record) {
    let kind=connection_flags(record)&(ray_permission_mask|flight_light|flight_emission);
    return kind==REG_RAY_SHADOW || kind==0u;
}
uint connection_groups(uint record) {
    if((connection_flags(record)&linked_casters_bit)==0u) return ~0u;
    return path_pixels[connection_word(record,PATH_CONNECTION_CASTER_GROUPS_OR_SOURCE)];
}
uint shadow_seed(uint vertex_seed,uint term) {
    return pixel_hash(vertex_seed ^ pixel_hash(term) ^ REG_SAMPLING_STREAM_SHADOW_ALPHA);
}
uint queue_connection(uint slot, uint term, OpaqueConnection c, bool receiver=false) {
    uint count = WaveActiveCountBits(true);
    uint first = 0u;
    if (WaveIsFirstLane()) reserve_queue(PATH_QUEUE_CONNECTION, count, first);
    uint index = WaveReadLaneFirst(first) + queue_lane_offset();
    uint record = connection_record(index);
    for (uint i = 0; i < 3; ++i) {
        path_pixels[connection_word(record,connection_origin_word+i)] = asuint(c.origin[i]);
        path_pixels[connection_word(record,connection_direction_word+i)] = asuint(c.direction[i]);
        path_pixels[connection_word(record,connection_value_word+i)] = asuint(c.value[i]);
    }
    path_pixels[connection_word(record,connection_distance_word)] = asuint(c.maximum);
    bool linked=(c.mask&ray_permission_mask)==REG_RAY_SHADOW && c.caster_groups!=~0u;
    path_pixels[connection_word(record,connection_flags_word)] = c.mask | (linked ? linked_casters_bit : 0u);
    if(linked || has_authored_flight) path_pixels[connection_word(record,PATH_CONNECTION_CASTER_GROUPS_OR_SOURCE)] = c.caster_groups;
    uint owner=result_id(slot,term);
    path_pixels[connection_word(record,PATH_CONNECTION_RESULT)] = owner;
    // Fork a stream from the path identity at this vertex. A later
    // continuation can change both RNG and transparent depth.
    bool can_shade=has_authored_flight || (c.mask&ray_permission_mask)!=0u && ((path_settings.sampling.z&PATH_SHADE_BLOCKERS)!=0u || path_settings.implicit.y!=0u);
    if(can_shade || has_media()) {
        uint seed=path_pixels[column_address(PathColumn.Rng,slot)];
        path_pixels[connection_word(record,PATH_CONNECTION_SEED)] = ((c.mask>>connection_secondary_shift)&connection_secondary_mask)!=0u ? seed : shadow_seed(seed,term);
    }
    if(can_shade) path_blockers[index * PATH_BLOCKER_WORDS+PATH_BLOCKER_TRANSPARENT_DEPTH] = receiver ? 0u : path_pixels[column_address(PathColumn.TransparentCount,slot)];
    if(can_shade || (frame.medium.w&2u)!=0u || c.segment.owner!=0u) path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)]=c.segment.owner;
    if(c.segment.owner!=0u && (!has_authored_flight || (c.mask&(flight_emission|flight_light))==0u)) {
        path_blockers[PATH_BLOCKER_DISTANCE(index*PATH_BLOCKER_WORDS)]=asuint(c.segment.distance); // Free until Shadow Trace.
        uint n=WaveActiveCountBits(true), base=0u;
        if(WaveIsFirstLane()) reserve_queue(PATH_QUEUE_ATTENUATE, n, base);
        path_pixels[shadow_slots()+WaveReadLaneFirst(base)+queue_lane_offset()]=index;
    }
    return record;
}
// Compact the connections with unresolved blockers for shadow shading.
uint shadow_slots() {
    uint buckets=uint(path_settings.clamp.z);
    uint size=max(PATH_REGION_BUCKET_MIN_SIZE,PATH_REGION_TABLES*buckets);
    return region_counts()+PATH_REGION_TABLES*buckets*((path_settings.propagation.y+size-1u)/size);
}
void load_connection_ray(uint record,out RayDesc ray,out float3 value) {
    ray.Origin=connection_vector(record,connection_origin_word);
    ray.Direction=connection_vector(record,connection_direction_word);
    value=connection_vector(record,connection_value_word);
    ray.TMin=0.; ray.TMax=connection_distance(record);
}

struct ShadowBlocker {
    float distance;
    RayIntersection hit;
    float opacity;
};
bool blocker_before(ShadowBlocker a,ShadowBlocker b) {
    if(a.distance!=b.distance) return a.distance<b.distance;
    if(a.hit.instance_index!=b.hit.instance_index) return a.hit.instance_index<b.hit.instance_index;
    return a.hit.primitive_index<b.hit.primitive_index;
}

// The first batch may contain just the cached hit. Each later nonfinal
// batch consumes four ordered blockers. Divide before adding the installed
// field visits and AS allowance so even a full u32 field budget fits.
uint shadow_batch_limit() {
    let fields=field_visit_limit(PathGeometry(path_words,path_hit_buffers),path_settings.implicit.xy);
    return 2u+fields/4u+REG_RAY_QUERY_CROSSING_ALLOWANCE/4u;
}

void retain_blocker<let N:int>(ShadowBlocker blocker,inout ShadowBlocker batch[N],inout uint count,inout bool more) {
    uint at=count;
    if(count==N) {
        more=true;
        if(!blocker_before(blocker,batch[N-1])) return;
        at=N-1;
    } else ++count;
    for(uint moves=0u;;moves++) {
        if(at==0u) break;
        if(loop_exhausted(moves,uint(N),REG_LOOP_SITE_BLOCKER_INSERT)) return;
        if(!blocker_before(blocker,batch[at-1u])) break;
        batch[at]=batch[at-1u];
        --at;
    }
    batch[at]=blocker;
}

bool collect_field_blockers<P:IProgram,let N:int,let defer_procedural:bool=false>(RayDesc ray,uint mask,uint groups,
    bool resuming,ShadowBlocker cursor,inout ShadowBlocker batch[N],inout uint count,inout bool more) {
    let g=PathGeometry(path_words,path_hit_buffers);
    for(uint i=0u;i<path_settings.implicit.y;i++) {
        let at=path_settings.implicit.x+3u*i;
        uint object=g.word(at+1u), descriptor=g.word(at+2u);
        if(!catcher_keeps(object) || collapsed_endpoint(objects[object].model) ||
           (objects[object].metadata.y&mask)==0u ||
           (mask==REG_RAY_SHADOW && groups!=~0u && !links_intersect(objects[object].metadata.x,groups))) continue;
        float minimum=ray.TMin;
        let limit=field_root_limit(g,descriptor);
        for(uint crossing=0u;;crossing++) {
            if(minimum>=ray.TMax) break;
            let root=field_intersection<PathGeometry>(g,descriptor,object,ray.Origin,ray.Direction,minimum,ray.TMax);
            if(!root.found) break;
            if(loop_exhausted(crossing,limit,REG_LOOP_SITE_BLOCKER_FIELD)) return false;
            let hit=RayIntersection(g.word(at),object,~0u,float2(asfloat(descriptor),minimum));
            ShadowBlocker blocker={root.t,hit,0.};
            minimum=root.t+REG_FP32_GAMMA7*max(1.,abs(root.t));
            if(resuming && !blocker_before(cursor,blocker)) continue;
            if(defer_procedural) {
                blocker.opacity=-1.;
                retain_blocker<N>(blocker,batch,count,more);
                continue;
            }
            let surface=field_surface<Unspecialized,P>(object,root,ray.Direction,float2(0.),Lobe(0u,0.));
            if(surface.s.discarded) continue;
            blocker.opacity=saturate(surface.s.closure.geometry_opacity);
            // Main counts every admitted field crossing on analytic connections.
            if(blocker.opacity<=0. && mask!=REG_RAY_SHADOW) continue;
            if(blocker.opacity>=1. && (material_records[material_record(object)].tag.z&REG_FLAG_NULL_CONNECTION)==0u) return false;
            retain_blocker<N>(blocker,batch,count,more);
        }
    }
    return true;
}

// Keep the nearest N unresolved hits after the cursor. Reusing the original
// origin and including the cursor distance preserves coincident triangles.
#ifdef VORK_METAL
// An arbitrary triangle suffices to prove occlusion. A filtered hit is
// inconclusive: restart the full collector over the original interval.
uint3 shadow_probe(RaytracingAccelerationStructure scene,float3 origin,float3 direction,float minimum,float maximum,uint mask) {
    __intrinsic_asm "([](raytracing::instance_acceleration_structure s,float3 o,float3 d,float lo,float hi,uint m) { raytracing::intersector<raytracing::instancing,raytracing::triangle_data> i; i.assume_geometry_type(raytracing::geometry_type::triangle); i.force_opacity(raytracing::forced_opacity::opaque); i.accept_any_intersection(true); auto h=i.intersect(raytracing::ray(o,d,lo,hi),s,m); if(h.type==raytracing::intersection_type::none) return uint3(~0u); auto uv=h.triangle_barycentric_coord; bool interior=uv.x!=0.0f && uv.y!=0.0f && (1.0f-uv.x-uv.y)!=0.0f; return uint3(h.user_instance_id,h.instance_id,uint(h.triangle_front_facing)|(uint(interior)<<1)); }($0,$1,$2,$3,$4,$5))";
}
bool probe_blocks_connection(uint3 probe,uint mask,uint groups) {
    if(probe.x==~0u) return false;
    let material=material_record(probe.x);
    if(!material_blocks_connection(material) || (material_records[material].tag.z&REG_FLAG_MEDIUM_BOUNDARY)!=0u ||
        !catcher_keeps(probe.x)) return false;
    if(mask==REG_RAY_SHADOW) {
        // The general collector owns the half-open edge test.
        return (probe.z&2u)!=0u && (groups==~0u || links_intersect(objects[probe.x].metadata.x,groups));
    }
    let g=PathGeometry(path_words,path_hit_buffers);
    return candidate_covers_side(probe.x,(probe.z&1u)!=0u,
        instance_has_solid_owner<PathGeometry>(g,probe.y,path_settings.boundaries.xw));
}
#endif

// A connection's point capture: its result slot's seed and Gaussian source.
struct ConnectionPointSeed : IPointSeed {
    uint record;
    __init(uint record) {this.record=record;}
    uint seed(out uint2 source) {
        let slot=result_slot(path_pixels[connection_word(record,PATH_CONNECTION_RESULT)]);
        source=connection_gaussian_source(slot,connection_flags(record));
        return path_pixels[column_address(PathColumn.SampleSeed,slot)];
    }
};
bool collect_blockers<P:IProgram,let N:int,let defer_procedural:bool=false>(RayDesc ray,uint mask,uint groups,uint record,
    bool resuming,ShadowBlocker cursor,inout ShadowBlocker batch[N],inout uint count,inout bool more,inout float3 value) {
    let g=PathGeometry(path_words,path_hit_buffers);
#if defined(VORK_METAL) && !defined(VORK_AUDIT_COVERAGE)
    if(!resuming && !has_procedural_hits()) {
        let probe=shadow_probe(path_scene,ray.Origin,ray.Direction,ray.TMin,ray.TMax,mask);
        if(probe.x==~0u) return true;
        if(probe_blocks_connection(probe,mask,groups)) return false;
    }
#endif
    CandidateQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(path_scene,RAY_FLAG_FORCE_NON_OPAQUE,mask,ray);
    var crossings=procedural_crossings();
    let seeds=ConnectionPointSeed(record);
    for(uint trips=0u;crossings.pending>=0. || q.Proceed();trips++) {
        if(loop_exhausted(trips,REG_RAY_QUERY_CROSSING_ALLOWANCE,REG_LOOP_SITE_PATH_BLOCKERS)) return false;
        bool point=q.CandidateType()==CANDIDATE_PROCEDURAL_PRIMITIVE;
        DielectricHit c={};
        c.instance=q.CandidateInstanceIndex();c.object=q.CandidateInstanceID();c.primitive=q.CandidatePrimitiveIndex();
        if(point) {
            if(!procedural_candidate(q,g,ray,ray.Origin,ray.Direction,seeds,crossings,c)) continue;
        } else {
            c.barycentrics=q.CandidateTriangleBarycentrics();
            c.t=q.CandidateTriangleRayT();
        }
#ifdef VORK_NATIVE_CURVES
        let curve=point && c.barycentrics.x==-2.;
#endif
        let t=c.t;
        let primitive=c.primitive;
        let hit=RayIntersection(c.instance,c.object,primitive,c.barycentrics);
        ShadowBlocker blocker={t,hit,0.};
        if (resuming && !blocker_before(cursor,blocker)) continue;
        uint object=hit.instance_custom_data;
        if (!catcher_keeps(object)) continue;
        if (mask==REG_RAY_SHADOW) {
            if (groups!=~0u && !links_intersect(objects[object].metadata.x,groups)) continue;
            if (!point && !connection_owns_hit<PathGeometry>(g,hit,q.CandidateWorldToObject3x4(),ray.Direction)) continue;
        } else {
            let owner=instance_has_solid_owner<PathGeometry>(g,hit.instance_index,path_settings.boundaries.xw);
            if (!point && !candidate_covers_side(object,q.CandidateTriangleFrontFace(),owner)) continue;
        }
        let material=material_record(object);
        let mat=material_records[material];
        if((mat.tag.z&REG_FLAG_MEDIUM_BOUNDARY)!=0u) continue;
        if (material_blocks_connection(material)) return false;
        // Analytic coverage with no null response has no ordered shading
        // work. It neither draws from the connection stream nor spends a crossing.
        bool coverage_only=mask==REG_RAY_SHADOW && (mat.tag.z&REG_FLAG_NULL_CONNECTION)==0u;
        if(defer_procedural && point) {
            blocker.opacity=-1.;
            retain_blocker<N>(blocker,batch,count,more);
            continue;
        }
        if(resuming && coverage_only) continue;
        float opacity;
        if(!defer_procedural && point) {
            let inverse=q.CandidateWorldToObject3x4();
            let world=ray.Origin+t*ray.Direction;
            HitTriangle triangle;
            float2 bary=float2(0.);
#ifdef VORK_NATIVE_CURVES
            if(curve) {
                let local=mul(inverse,float4(world,1.));
                triangle=curve_surface_plane<PathGeometry>(g,hit.instance_index,object,primitive,c.barycentrics.y,local,ray.Direction,inverse,bary);
            } else
#endif
            triangle=gaussian_triangle<PathGeometry>(g,hit.instance_index,primitive,object,inverse,world);
            // Gather geometry first so both procedural shapes use one material dispatch.
            let h=triangle_surface<Unspecialized,P>(triangle,primitive,bary,ray.Direction,float2(0.),Lobe(0u,0.));
            opacity=h.s.discarded ? 0. : saturate(h.s.closure.geometry_opacity);
        } else opacity=candidate_coverage<P,PathGeometry>(g,path_words,hit,q.CandidateWorldToObject3x4(),ray.Direction,float2(2.)/float2(path_image_size()));
        if (opacity<=0.) continue;
        if (opacity>=1. && (mat.tag.z&REG_FLAG_NULL_CONNECTION)==0u) return false;
        if(coverage_only) {
            value*=1.-opacity;
            continue;
        }
        blocker.opacity=opacity;
        retain_blocker<N>(blocker,batch,count,more);
    }
    return true;
}
void store_first_blocker(uint id,ShadowBlocker blocker,bool more) {
    let hit=blocker.hit;
    uint node=id*PATH_BLOCKER_WORDS;
    path_blockers[PATH_BLOCKER_DISTANCE(node)]=asuint(blocker.distance);
    path_blockers[node+PATH_BLOCKER_INSTANCE]=hit.instance_index;
    path_blockers[node+PATH_BLOCKER_OBJECT]=hit.instance_custom_data;
    path_blockers[node+PATH_BLOCKER_PRIMITIVE]=hit.primitive_index;
    path_blockers[node+PATH_BLOCKER_BARYCENTRICS]=asuint(hit.barycentrics.x);
    path_blockers[node+PATH_BLOCKER_BARYCENTRICS_1]=asuint(hit.barycentrics.y);
    // Coverage is nonnegative. Its sign bit carries the continuation flag.
    path_blockers[node+PATH_BLOCKER_OPACITY_AND_MORE]=asuint(blocker.opacity)|(more ? blocker_more_bit : 0u);
}

ShadowBlocker first_blocker(uint node,uint flags) {
    let hit=RayIntersection(path_blockers[node+PATH_BLOCKER_INSTANCE],path_blockers[node+PATH_BLOCKER_OBJECT],path_blockers[node+PATH_BLOCKER_PRIMITIVE],
        asfloat(uint2(path_blockers[node+PATH_BLOCKER_BARYCENTRICS],path_blockers[node+PATH_BLOCKER_BARYCENTRICS_1])));
    ShadowBlocker blocker={asfloat(path_blockers[PATH_BLOCKER_DISTANCE(node)]),hit,asfloat(flags&blocker_opacity_mask)};
    return blocker;
}

void trace_field_blockers<P:IProgram>(uint3 dispatch_id) {
    uint id=dispatch_id.x, record=connection_record(id);
    uint node=id*PATH_BLOCKER_WORDS, mask=connection_flags(record)&ray_permission_mask;
    path_blockers[node+PATH_BLOCKER_INSTANCE]=~0u;
    RayDesc ray; float3 value;
    load_connection_ray(record,ray,value);
    if(mask==0u || !any(value!=float3(0.))) return;
    if(spectral_camera()) restore_connection_wavelength(record,result_slot(path_pixels[connection_word(record,PATH_CONNECTION_RESULT)]));
    ShadowBlocker first[1]; uint count=0u; bool more=false;
    if(!collect_field_blockers<P,1>(ray,mask,connection_groups(record),false,ShadowBlocker(),first,count,more)) {
        store_connection_vector(record,connection_value_word,float3(0.));
        return;
    }
    if(count!=0u) store_first_blocker(id,first[0],more);
}

void shadow_trace<P:IProgram>(uint3 dispatch_id) {

    uint id=dispatch_id.x, record=connection_record(id);
    RayDesc ray; float3 value;
    if(spectral_camera()) restore_connection_wavelength(record,result_slot(path_pixels[connection_word(record,PATH_CONNECTION_RESULT)]));
    load_connection_ray(record,ray,value);
    uint destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    if(!any(value!=float3(0.))) { save_term(destination,float3(0.)); return; }
    uint mask=connection_flags(record)&ray_permission_mask;
    uint count=0u; bool more=false;
    ShadowBlocker first[1];
    if(path_settings.implicit.y!=0u) {
        let flags=path_blockers[id*PATH_BLOCKER_WORDS+PATH_BLOCKER_OPACITY_AND_MORE];
        if(path_blockers[id*PATH_BLOCKER_WORDS+PATH_BLOCKER_INSTANCE]!=~0u) { first[0]=first_blocker(id*PATH_BLOCKER_WORDS,flags); count=1u; more=(flags>>blocker_more_shift)!=0u; }
    }
    let initial_value=value;
    bool visible=mask==0u || collect_blockers<P,1>(ray,mask,connection_groups(record),record,false,ShadowBlocker(),first,count,more,value);
    // Only unresolved blockers need the zero fallback while Shadow Shade runs.
    save_term(destination,visible && count==0u ? value : float3(0.));
    if(!visible || count==0u) return;
    if(any(value!=initial_value)) store_connection_vector(record,connection_value_word,value);
    store_first_blocker(id,first[0],more);
    uint base=0u,live=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(PATH_QUEUE_SHADOW_SHADE,live,base);
    path_pixels[shadow_slots()+WaveReadLaneFirst(base)+queue_lane_offset()]=id;
}

bool apply_blocker<P:IProgram,let defer_procedural:bool=false>(ShadowBlocker blocker,uint record,uint mask,float3 dir,
    inout uint rng,inout uint transparent,inout float3 value) {
    let g=PathGeometry(path_words,path_hit_buffers);
    let hit=blocker.hit;
    uint object=hit.instance_custom_data;
    float opacity=blocker.opacity;
    float3 sheet=float3(0.);
    let null_connection=(material_records[material_record(object)].tag.z&REG_FLAG_NULL_CONNECTION)!=0u;
    bool coverage=defer_procedural && opacity<0.;
    if (coverage || null_connection) {
        bool analytic_field=hit.primitive_index==~0u && mask==REG_RAY_SHADOW;
        HitSurface h;
#ifndef VORK_NO_IMPLICIT
        if(hit.primitive_index==~0u) {
            let root=field_intersection<PathGeometry>(g,asuint(hit.barycentrics.x),object,connection_vector(record,connection_origin_word),dir,
                hit.barycentrics.y,connection_distance(record));
            h=field_point(object,root,dir,float2(0.),P.gradient_material(object));
        } else
#endif
        {
            let inverse=(float3x4)object_normal(object);
            HitTriangle triangle;
            var bary=hit.barycentrics;
            var pixel=float2(2.)/float2(path_image_size());
#ifdef VORK_NATIVE_CURVES
            if(bary.x == -2.) {
                let world=connection_vector(record,connection_origin_word)+dir*blocker.distance;
                let local=mul(inverse,float4(world,1.));
                triangle=curve_surface_plane<PathGeometry>(g,hit.instance_index,object,hit.primitive_index,bary.y,local,dir,inverse,bary);
                pixel=float2(0.);
            } else
#endif
            if(gaussian_geometry<PathGeometry>(g,hit.instance_index)) {
                let world=connection_vector(record,connection_origin_word)+dir*blocker.distance;
                triangle=gaussian_triangle<PathGeometry>(g,hit.instance_index,hit.primitive_index,object,inverse,world);
                bary=float2(0.);
                pixel=float2(0.);
            } else {
                triangle=hit_triangle<PathGeometry>(g,hit.instance_index,hit.primitive_index,object,inverse);
            }
            h=triangle_point(triangle,hit.primitive_index,bary,dir,pixel,P.gradient_material(triangle.object));
            h.k.material_filter=float3(0.);
        }
        if(!h.entering) h.face=-h.face;
        for(uint phase=0u;;phase++) {
            if(loop_exhausted(phase,REG_PATH_TWO_PHASE_STEPS,REG_LOOP_SITE_BLOCKER_PHASE)) return false;
            Lobe lobe=Lobe(0u,0.);
            if(!coverage && !analytic_field) lobe=Lobe(LOBE_PICK,path_random(rng));
            h.s=surface_at<Unspecialized,P>(h.v,h.entering,-dir,h.k,lobe);
#ifdef VORK_NO_FILM
            h.s.closure.thin_film_weight=0.;
#endif
            if(!coverage) break;
            if(h.s.discarded) return true;
            opacity=saturate(h.s.closure.geometry_opacity);
            if(opacity<=0. && !analytic_field) return true;
            if(!null_connection) {
                if(mask==REG_RAY_SHADOW && !analytic_field) {value*=1.-opacity;return any(value>float3(0.));}
                break;
            }
            coverage=false;
            if(analytic_field) break;
        }
        if(null_connection) {
            bool fibre=(connection_flags(record)&0x80000000u)!=0u;
            if(fibre && !h.s.closure.geometry_thin_walled && h.s.closure.transmission_weight>0.) return false;
            sheet=fibre || h.s.is_hair ? float3(0.) : transport_null_transmittance<Unspecialized>(h.s.closure,-dir,OutgoingSegment(path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)],0.).medium(),h.s.geometric,h.face,objects[h.v.object].material_index)*h.s.weight;
        }
    }
    sheet=path_spectrum(sheet);
    if (mask==REG_RAY_SHADOW) {
        value*=1.-opacity+opacity*sheet;
        if ((hit.primitive_index==~0u || any(sheet>float3(0.))) && transparent++>=path_settings.limits.z) return false;
    } else {
        if (opacity>=1. || path_random(rng)<opacity) value*=sheet;
        if (transparent++>=path_settings.limits.z) return false;
    }
    if (!any(value>float3(0.))) return false;
    return true;
}
#ifdef VORK_STAGED_FLIGHT
// An emission connection needs the same material bank for candidate coverage,
// its sampled endpoint, and indexed emission lobes. Select the request before
// evaluation so gathering another root or lobe adds no driver resume program.
enum EmissionStep { Segment, Hardware, Fields, Endpoint, Lobe, Arrival }
float3 staged_emission<P:IProgram>(float3 origin,float3 direction,uint event,uint groups,uint transparent,
    DielectricSegment optical,float optical_length,inout uint rng,uint2 launch_point) {
    let g=PathGeometry(path_words,path_hit_buffers);
    let footprint=2./float2(path_image_size());
    var step=EmissionStep.Segment;
    PropagationCycle cycle={};
    bool escaped=false;
    float previous_distance=0.,pending=0.;
    var crossings=procedural_crossings();
    float3 throughput=float3(1.),radiance=float3(0.);
    CandidateQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> query;
    DielectricHit hit={};
    FieldRootCursor cursor={};
    uint lobe_index=0u,lobe_count=0u;
    float3 emitted=float3(0.),arrival_weight=float3(0.);
    float3 next_origin=float3(0.);
    float next_pending=0.;
    for(uint steps=0u;;steps++) {
        if(loop_exhausted(steps,REG_FLIGHT_EMISSION_WORK,REG_LOOP_SITE_EMISSION_FLIGHT)) return float3(0.);
        if(step==EmissionStep.Segment) {
            if(pending<=0.) {
                if(!escaped && flight_repeats(cycle,origin,direction,previous_distance,float(transparent),throughput,rng)) return radiance;
                float3 transfer;
                if(!propagation_segment(origin,direction,escaped,previous_distance,pending,transfer)) return radiance;
                throughput*=transfer;
            }
            let ray=path_ray(origin,direction,pending);
#ifdef VORK_INLINE_FLIGHT
            // The Endpoint step's miss, in place for a proven-empty finite segment.
            if(pending<REG_FP32_MAX && flight_segment_empty(ray,event)) {
                throughput*=straight_participating_transmittance(origin,direction,pending,rng,optical.object)*segment_attenuation(optical,pending);
                if(!any(throughput>float3(0.))) return radiance;
                origin+=direction*pending;optical_length+=pending*optical.ior;
                pending=0.;
                continue;
            }
#endif
            uint flags=catcher_enabled ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE;
#ifdef VORK_PATH_MEDIA
            flags|=RAY_FLAG_FORCE_NON_OPAQUE;
#endif
            query.TraceRayInline(path_scene,flags | RAY_FLAG_CULL_BACK_FACING_TRIANGLES,event,ray);
            crossings.pending=-1.;
            cursor.index=0u;cursor.minimum=0.;
            hit={};hit.t=-1.;
            step=EmissionStep.Hardware;
        }
        DielectricHit request=hit;
        Lobe lobe=Lobe(0u,0.);
        float2 pixel=float2(0.);
        bool triangle=false;
        if(step==EmissionStep.Hardware) {
            if(crossings.pending<0. && !query.Proceed()) {
                committed_hit(query,g,origin,direction,crossings,hit);
#ifdef VORK_TRIANGLE_FLIGHT
                step=EmissionStep.Endpoint;
#else
                step=EmissionStep.Fields;
#endif
                continue;
            }
            request.object=query.CandidateInstanceID();
            if(!catcher_keeps(request.object)) continue;
            request.instance=query.CandidateInstanceIndex();request.primitive=query.CandidatePrimitiveIndex();
            request.world_to_object=query.CandidateWorldToObject3x4();
            if(query.CandidateType()==CANDIDATE_PROCEDURAL_PRIMITIVE) {
#ifdef VORK_TRIANGLE_FLIGHT
                continue;
#else
                RayDesc clipped=path_ray(origin,direction,pending);
                if(query.CommittedStatus()!=COMMITTED_NOTHING) clipped.TMax=query.CommittedRayT();
                let seeds=FixedPointSeed(gaussian_sample_identity,launch_point);
                if(!procedural_candidate(query,g,clipped,origin,direction,seeds,crossings,request)) continue;
#endif
            } else {
                if(query.CandidateType()!=CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
                triangle=true;
                let owner=instance_has_solid_owner<PathGeometry>(g,request.instance,path_settings.boundaries.xw);
                if(!candidate_covers_side(request.object,query.CandidateTriangleFrontFace(),owner)) continue;
                let r=material_record(request.object);
                let record=material_records[r];
#ifdef VORK_PATH_MEDIA
                if((record.tag.z&REG_FLAG_MEDIUM_BOUNDARY)!=0u) continue;
#endif
                request.barycentrics=query.CandidateTriangleBarycentrics();
                let coverage=fixed_triangle_coverage(g,RayIntersection(request.instance,request.object,request.primitive,request.barycentrics),r);
                if(coverage>=0.) {
                    if(coverage>0.) query.CommitNonOpaqueTriangleHit();
                    continue;
                }
                pixel=footprint;
            }
        }
#ifndef VORK_TRIANGLE_FLIGHT
        else if(step==EmissionStep.Fields) {
            if(!next_field_root<PathGeometry>(g,hit,path_settings.implicit.xy,origin,direction,pending,event,~0u,cursor,request)) {
                step=EmissionStep.Endpoint;continue;
            }
        }
#endif
        else if(step==EmissionStep.Endpoint) {
            let stop=hit.t<0. ? pending : hit.t;
            throughput*=straight_participating_transmittance(origin,direction,stop,rng,optical.object)*segment_attenuation(optical,stop);
            if(!any(throughput>float3(0.))) return radiance;
            if(hit.t<0.) {
                if(pending==REG_FP32_MAX) {
                    arrival_weight=throughput;emitted=path_environment(direction,event,groups);
                    optical_length=REG_FP32_MAX;step=EmissionStep.Arrival;
                } else {
                    origin+=direction*pending;optical_length+=pending*optical.ior;
                    pending=0.;step=EmissionStep.Segment;
                }
                continue;
            }
            optical_length+=hit.t*optical.ior;
            lobe=Lobe(LOBE_PICK,path_random(rng));pixel=footprint;
        } else if(step==EmissionStep.Lobe) {
            lobe=Lobe(lobe_index,0.);pixel=footprint;
        } else {
            radiance+=arrival_weight*emitted*path_arrival(optical_length);
            if(hit.t<0. || !any(throughput>float3(0.)) || transparent++>=path_settings.limits.z) return radiance;
            origin=next_origin;pending=next_pending;step=EmissionStep.Segment;
            continue;
        }
        let previous_scale=material_texture_scale;
        if(triangle) material_texture_scale=0.;
#ifdef VORK_TRIANGLE_FLIGHT
        let h=hit_surface<Unspecialized,P,PathGeometry>(g,request.instance,request.primitive,request.object,
            request.world_to_object,request.barycentrics,direction,pixel,lobe);
#else
        let h=dielectric_surface<Unspecialized,P,PathGeometry>(g,request,direction,pixel,lobe);
#endif
        material_texture_scale=previous_scale;
        if(step==EmissionStep.Hardware) {
            if((triangle || !h.s.discarded) && candidate_scalar_opacity(material_record(request.object),h.s.closure.geometry_opacity)>0.)
                commit_candidate(query,triangle,request,crossings);
        }
#ifndef VORK_TRIANGLE_FLIGHT
        else if(step==EmissionStep.Fields) {
            let accepted=!h.s.discarded && h.s.closure.geometry_opacity>0.;
            finish_field_root(cursor,request.t,hit.t>=0. ? hit.t : pending,accepted);
            if(accepted) hit=request;
        }
#endif
        else if(step==EmissionStep.Endpoint) {
            let c=prepare_for_wavelength(RgbClosure(h.s.closure)).value;
            launch_point=!hit.field && hit.barycentrics.x<0.
                ? gaussian_launch_source(g,hit.instance,hit.primitive,hit.object) : uint2(~0u);
            next_origin=origin_offset(hit.object,h.v.world,h.face,direction);
            next_pending=max(0.,pending-hit.t-length(next_origin-h.v.world));
            if(c.geometry_opacity<1. && path_random(rng)>=c.geometry_opacity) {
                if(transparent++>=path_settings.limits.z) return radiance;
                origin=next_origin;pending=next_pending;step=EmissionStep.Segment;
                continue;
            }
            arrival_weight=throughput;
            throughput*=h.s.is_hair ? float3(0.) : transport_null_transmittance<Unspecialized>(c,-direction,optical,h.s.geometric,h.face,objects[h.v.object].material_index)*h.s.weight;
            let record=material_records[material_record(hit.object)];
            emitted=float3(0.);lobe_index=0u;
            let dark=(record.tag.z&REG_FLAG_GLTF_UNLIT)==0u && ((record.tag.z&REG_FLAG_NO_PROGRAM_EMISSION)!=0u ||
                (record.tag.x!=0u && material_words[record.tag.w-1u]==~0u));
            step=!dark && material_covers_side<Unspecialized>(h.v,h.entering) ? EmissionStep.Lobe : EmissionStep.Arrival;
        } else {
            if(lobe_index==0u) lobe_count=h.s.discarded || h.s.is_hair ? 0u : h.s.lobes;
            if(lobe_count!=0u)
                emitted+=surface_emission(h.s.closure,layers<Unspecialized>(h.s.closure,h.s.view))*h.s.weight;
            if(++lobe_index>=lobe_count) {emitted=path_spectrum(emitted,true);step=EmissionStep.Arrival;}
        }
    }
}
#endif
void propagated_light<P:IProgram,let analytic:bool>(uint3 dispatch_id) {
    uint id=dispatch_id.x;
#ifdef VORK_PATH_MEDIA
    medium_dispatch_index=id;
#endif
    uint record=connection_record(id);
    uint destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    uint slot=result_slot(destination);
    restore_connection_wavelength(record,slot);
    RayDesc ray;
    float3 value;
    load_connection_ray(record,ray,value);
#ifdef VORK_STAGED_FLIGHT
    let kind=connection_flags(record);
    if((kind&(analytic ? flight_light : flight_emission))==0u) return;
    let source=path_pixels[connection_word(record,PATH_CONNECTION_CASTER_GROUPS_OR_SOURCE)];
    let at=path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)];
    let optical=OutgoingSegment(at,0.).medium();
    let transparent=path_blockers[id*PATH_BLOCKER_WORDS+PATH_BLOCKER_TRANSPARENT_DEPTH];
    var rng=path_pixels[connection_word(record,PATH_CONNECTION_SEED)];
    float optical_length=0.;
    if(arrival_sensor()) {
        path_sensor_context.uv=float2(camera_value(slot,CameraPlane.FilmU),camera_value(slot,CameraPlane.FilmV));
        path_sensor_context.time=camera_value(slot,CameraPlane.Time);
        optical_length=(kind&volume_connection_mask)!=0u && destination>=result_id(slot,segment_light_term())
            ? camera_value(slot,CameraPlane.SegmentProposalLength) : camera_value(slot,CameraPlane.OpticalLength);
    }
    uint2 point=uint2(~0u);
    if(has_procedural_hits()) {
        gaussian_sample_identity=path_pixels[column_address(PathColumn.SampleSeed,slot)];
        point=connection_gaussian_source(slot,kind);
    }
    float3 emitted;
    if(analytic) emitted=segment_analytic<Unspecialized,P>(ray.Origin,ray.Direction,source,transparent,optical,optical_length,rng,point);
    else emitted=staged_emission<P>(ray.Origin,ray.Direction,kind&ray_permission_mask,source,transparent,optical,optical_length,rng,point);
    if(transport_stalled) InterlockedOr(path_pixels[column_address(PathColumn.FilmFlags,slot)],film_stalled);
    save_term(destination,value*emitted);
#endif
}
void propagated_shadow<P:IProgram>(uint3 dispatch_id) {
    uint id=dispatch_id.x;
#ifdef VORK_PATH_MEDIA
    medium_dispatch_index=id;
#endif
    uint record=connection_record(id);
    uint destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    uint slot=result_slot(destination);
    restore_connection_wavelength(record,slot);
    RayDesc ray;
    float3 value;
    load_connection_ray(record,ray,value);
    if((connection_flags(record)&(flight_light|flight_emission))!=0u) return;
    let launch_direction=ray.Direction;
    let distance=ray.TMax;
    let endpoint=ray.Origin+distance*ray.Direction;
    let mask=connection_flags(record)&ray_permission_mask;
    let groups=connection_groups(record);
    uint rng=path_pixels[connection_word(record,PATH_CONNECTION_SEED)];
    float remaining=distance;
    float3 gain=float3(1.);
    PropagationCall flight={};
    PropagationCycle cycle={};
    save_term(destination,float3(0.));
    for(uint steps=0u;;steps++) {
        if(loop_exhausted(steps,REG_FLIGHT_DISPATCH_STEPS,REG_LOOP_SITE_PROPAGATED_SHADOW)) return;
        if(!flight.escaped && cycle.repeats(ray.Origin,ray.Direction,flight.previous_distance,remaining,gain,0u)) flight.status=2u;
        else advance_flight(path_settings.authored_flight.y,ray.Origin,ray.Direction,flight);
        if(flight.status!=0u) {
            if(flight.status==3u) path_boundary_error(REG_PATH_PROPAGATION_ERROR,1u);
            if(flight.status==2u) InterlockedOr(path_pixels[column_address(PathColumn.FilmFlags,slot)],film_stalled);
            return;
        }
        ray.Direction=flight.direction;
        ray.TMax=min(flight.distance,remaining);
        gain*=flight.radiance;
#ifdef VORK_PATH_MEDIA
        gain*=straight_participating_transmittance(ray.Origin,ray.Direction,ray.TMax,rng,OutgoingSegment(path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)],0.).medium().object,light_shadow_connection(record));
#endif
        if(mask!=0u) {
            store_connection_vector(record,connection_origin_word,ray.Origin);
            store_connection_vector(record,connection_direction_word,ray.Direction);
            path_pixels[connection_word(record,connection_distance_word)]=asuint(ray.TMax);
            ShadowBlocker cursor={};
            bool resuming=false;
            uint transparent=path_blockers[id*PATH_BLOCKER_WORDS+PATH_BLOCKER_TRANSPARENT_DEPTH];
            let batch_limit=shadow_batch_limit();
            for(uint batches=0u;;batches++) {
                if(loop_exhausted(batches,batch_limit,REG_LOOP_SITE_FLIGHT_BLOCKER_BATCH)) return;
                ShadowBlocker batch[4];
                uint count=0u;
                bool more=false;
                if(!collect_field_blockers<P,4,true>(ray,mask,groups,resuming,cursor,batch,count,more)) return;
                if(!collect_blockers<P,4,true>(ray,mask,groups,record,resuming,cursor,batch,count,more,gain)) return;
                for(uint k=0u;k<count;k++) {
                    cursor=batch[k];
                    if(!apply_blocker<P,true>(cursor,record,mask,ray.Direction,rng,transparent,gain)) return;
                }
                if(!more) break;
                resuming=true;
            }
        }
        if(!any(gain>float3(0.))) return;
        ray.Origin+=ray.Direction*ray.TMax;
        remaining-=ray.TMax;
        if(remaining<=0. || ray.TMax==REG_FP32_MAX) {
            let reached=distance==REG_FP32_MAX ? length(ray.Direction-launch_direction)<=REG_FP32_GAMMA7
                : length(ray.Origin-endpoint)<=REG_FP32_GAMMA7*max(1.,distance);
            if(reached) save_term(destination,value*gain);
            return;
        }
    }
}
float3 shade_blocker_chain<P:IProgram>(uint node,uint record,RayDesc ray,uint mask,uint2 rng,float3 primary,float3 secondary,bool grouped) {
    uint2 transparent=uint2(path_blockers[node+PATH_BLOCKER_TRANSPARENT_DEPTH]);
    uint flags=path_blockers[node+PATH_BLOCKER_OPACITY_AND_MORE];
    ShadowBlocker cursor=first_blocker(node,flags);
    float3 values[2]={primary,secondary};
    uint active=grouped ? 3u : 1u;
    bool more=(flags>>blocker_more_shift)!=0u;
    ShadowBlocker batch[4];
    batch[0]=cursor;
    uint count=1u;
    let batch_limit=shadow_batch_limit();
    for(uint batches=0u;;batches++) {
        if(loop_exhausted(batches,batch_limit,REG_LOOP_SITE_SHADE_BLOCKER_BATCH)) return float3(0.);
        for(uint i=0u;i<count;++i) {
            cursor=batch[i];
            // Share the ordered traversal. Each surviving lobe keeps its own
            // material pick, coverage draws and crossing budget at this hit.
            uint remaining=active;
            while(remaining!=0u) {
                uint k=uint(firstbitlow(remaining));
                remaining&=remaining-1u;
                if(!apply_blocker<P>(cursor,record,mask,ray.Direction,rng[k],transparent[k],values[k])) {
                    values[k]=float3(0.);
                    active&=~(1u<<k);
                }
            }
            if(active==0u) return float3(0.);
        }
        if(!more) break;
        // Keep the original interval and advance only the ordered hit key.
        count=0u; more=false;
#ifndef VORK_NO_IMPLICIT
        if(!collect_field_blockers<P,4>(ray,mask,connection_groups(record),true,cursor,batch,count,more)) return float3(0.);
#endif
        if(!collect_blockers<P,4>(ray,mask,connection_groups(record),record,true,cursor,batch,count,more,values[0])) return float3(0.);
    }
    return values[0]+values[1];
}
void shade_shadow<P:IProgram>(uint3 dispatch_id) {
    uint id=path_pixels[shadow_slots()+dispatch_id.x];
    uint record=connection_record(id);
    uint destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    uint slot=result_slot(destination);
    if(spectral_camera()) restore_connection_wavelength(record,slot);
    RayDesc ray; float3 value;
    load_connection_ray(record,ray,value);
    uint flags=connection_flags(record);
    uint secondary=(flags>>connection_secondary_shift)&connection_secondary_mask;
    uint seed=path_pixels[connection_word(record,PATH_CONNECTION_SEED)];
    // Only a connection with unresolved fractional visibility needs to recover
    // both lobes. The unpublished result row holds the secondary RGB fraction.
    float3 secondary_value=0.;
    if(secondary!=0u) {
        uint at=result_address(slot,secondary);
        secondary_value=value*asfloat(uint3(path_pixels[at],path_pixels[at+1u],path_pixels[at+2u]));
        value-=secondary_value;
    }
    uint primary=secondary<5u ? 2u : (secondary<8u ? 5u : 8u);
    uint2 rng=uint2(seed,0u);
    if(secondary!=0u) rng=uint2(shadow_seed(seed,primary),shadow_seed(seed,secondary));
    save_term(destination,shade_blocker_chain<P>(id*PATH_BLOCKER_WORDS,record,ray,flags&ray_permission_mask,rng,value,secondary_value,secondary!=0u));
}

import surface;
import variant;
import dielectric_scene;
import hit;
import ray_coverage;
import implicit_scene;
import catcher;
import vork_ray_alpha;
import light_connection;
import light_tree;
import dielectric_interface;
import vork_shadow_visibility;
import bsdf;
import openpbr_core;
import emitter;
import emitter_mesh;
import environment_proposal;
import material;
import closure;

uint region_counts() { return connection_base() + path_settings.queue_layout.x * PATH_RESULT_AND_CONNECTION_WORDS; }
// Keep the original receiver stride when no installed lit hook reads direction.
uint lit_contribution_terms() { return ((path_settings.sampling.z>>PATH_LIT_TERMS_SHIFT)&1u)!=0u ? connection_term_count() : 0u; }
uint open_lighting_address(uint slot) { return path_settings.queue_layout.z+(lit_receiver_words+3u*lit_contribution_terms())*slot; }
uint strided_reset_count(uint first,uint end,uint width) {
    return first<end ? 1u+(end-1u-first)/width : 0u;
}

void reset_all(uint3 dispatch_id,uint dispatch_width) {
    uint id=dispatch_id.x;
#ifdef VORK_PHOTON_CAUSTICS
    if(photon_pass()) {
        if(id==0u) photon_build_sources();
        let trips=strided_reset_count(id,photon_buckets,dispatch_width);
        for(uint step=0u;step<trips;++step) path_blockers[photon_base()+id+step*dispatch_width]=0u;
    }
#endif
    if (id==0u) {
        // Compare the two ends of the layout using the same addressing
        // functions as the producers. Camera storage spans the whole install.
        uint slots=path_settings.propagation.y;
        uint camera_planes=(path_settings.sampling.z>>PATH_CAMERA_PLANES_SHIFT)&255u;
        uint hair=(path_settings.sampling.z>>PATH_PHYSICAL_HAIR_SHIFT)&1u;
        uint guides=PATH_GUIDE_PLANES*uint(path_settings.environment.w!=0u);
        uint current_camera=weighted_camera() ? weight_plane()+3u
            : spectral_camera() ? spectral_planes()+7u
            : arrival_sensor() ? uint(CameraPlane.SegmentSampledLightLength)+1u
            : authored_camera() ? uint(CameraPlane.ObserverZ)+1u : 0u;
        uint optional_start=camera_planes+guides==0u ? survival_word(0u)
            : optional_word(0u,camera_planes+guides-1u);
        uint tail_start=first_outputs_requested() ? column_address(PathColumn.FirstAccepted,0u)
            : has_catcher_film() ? column_address(PathColumn.CatcherSlots,0u)
            : has_media() ? medium_word_at(0u,0u) : path_settings.queue_layout.w;
        uint forward=fibre_record(hair*slots);
        uint carriers=has_media() ? material_words[frame.medium.x+1u] : 0u;
        uint overflow_words=carriers==0u ? 0u : (carriers-1u)>>5u;
        uint phase_planes=4u*(max(carriers,1u)-1u);
        uint header_end=header((round_count()+1u)*round_words);
        uint used=header_end;
        if(path_settings.pool.y>1u) {
            uint2 size=path_image_size();
            used=output_address(path_settings.pool.y-1u,size.x*size.y-1u,path_settings.environment.z)
                +4u+(asuint(path_settings.adaptive.w)&PATH_ADAPTIVE);
        }
        if(current_camera>camera_planes || forward!=optional_start || tail_start!=open_lighting_address(((path_settings.sampling.z>>PATH_OPEN_LIGHTING_SHIFT)&1u)*slots)
            || path_settings.queue_layout.w+(has_authored_flight ? (PATH_FLIGHT_PLANES+PATH_FLIGHT_MEDIUM_EXTRA*uint(has_media()))*slots : (path_settings.sampling.z&PATH_PANE_RECORDS)!=0u ? PATH_PANE_WORDS*slots : 0u)+overflow_words*path_settings.queue_layout.x+(3u*((carriers+31u)>>5u)+phase_planes)*slots!=header(PATH_QUEUE_CLOSEST)
            || result_id(slots-1u,connection_term_count()-1u)+1u!=path_settings.queue_layout.x
            || header_end!=path_settings.pool.z || used!=path_settings.queue_layout.y)
            InterlockedMax(shader_errors[0],REG_PATH_LAYOUT_INVALID);
        path_pixels[41]=0u;
        if(has_catcher_film() && !catcher_pass()) {
            path_pixels[PATH_CATCHER_DISPATCH]=0u; path_pixels[PATH_CATCHER_DISPATCH_Y]=1u; path_pixels[PATH_CATCHER_DISPATCH_Z]=1u;
        }
    }
    let rounds=strided_reset_count(id,path_settings.pool.w+1u,dispatch_width);
    for (uint step=0u;step<rounds;++step) {
        uint r=id+step*dispatch_width;
        uint base = header(r * round_words);
        for (uint w=0u; w<round_words; ++w) {
            bool dimension=PATH_ROUND_DIMENSION(w);
            path_pixels[base+w]=dimension ? 1u : 0u;
        }
    }
    uint buckets=uint(path_settings.clamp.z);
    uint size=max(PATH_REGION_BUCKET_MIN_SIZE,PATH_REGION_TABLES*buckets);
    uint regions=(path_settings.propagation.y+size-1u)/size;
    // Scatter reads offsets only for occupied buckets, after prefix_regions wrote them.
    let counts=strided_reset_count(id,buckets*regions,dispatch_width);
    for (uint step=0u;step<counts;++step) {
        uint n=id+step*dispatch_width;
        path_pixels[region_counts()+n+(n/buckets)*PATH_REGION_SCATTER_TABLE*buckets]=0u;
    }
}
void prefix_regions(uint3 dispatch_id) {
    uint buckets=uint(path_settings.clamp.z);
    uint base=region_counts()+dispatch_id.x*PATH_REGION_TABLES*buckets;
    uint total=0u;
    for (uint k=0u;k<buckets;++k) total+=path_pixels[base+k];
    if (total==0u) return;
    uint start;
    InterlockedAdd(path_pixels[header(PATH_QUEUE_REGION_SCATTER_COUNT)],total,start);
    for (uint k=0u;k<buckets;++k) {
        uint count=path_pixels[base+k];
        if(count==0u) continue;
        path_pixels[base+PATH_REGION_SCATTER_TABLE*buckets+k]=start;
        start+=count;
        path_pixels[base+k]=0u;
    }
}
void scatter_material_ids(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.UnsortedSlots,dispatch_id.x)];
    uint buckets=uint(path_settings.clamp.z);
    uint region=slot/max(PATH_REGION_BUCKET_MIN_SIZE,PATH_REGION_TABLES*buckets);
    uint object=path_pixels[column_address(PathColumn.HitObject,slot)];
    uint bucket=surface_bucket(object);
    uint address=region_counts()+(PATH_REGION_TABLES*region+PATH_REGION_SCATTER_TABLE)*buckets+bucket;
    uint offset=0u;
    uint live=WaveActiveCountBits(true);
    if (uniform_queue_address(address)) {
        if (WaveIsFirstLane()) InterlockedAdd(path_pixels[address],live,offset);
        offset=WaveReadLaneFirst(offset)+queue_lane_offset();
    } else InterlockedAdd(path_pixels[address],1u,offset);
    path_pixels[column_address(PathColumn.SurfaceSlots,offset)]=slot;
}
uint proposal(uint slot, uint term, HitSurface h, float3 error, float3 direction,
              float distance, uint mask, uint groups, float3 value, bool shadowed, bool through_slab=false) {
    if (!any(value != float3(0.))) return 0u;
    let segment=outgoing_segment(slot,h.s.geometric,direction,distance);
    if (arrival_sensor() && term<REG_PATH_ENVIRONMENT_BASE) {
        let length=segment.arrival_length(camera_value(slot,CameraPlane.OpticalLength));
        store_camera_value(slot,uint(CameraPlane.LightLength)+term-REG_PATH_ANALYTIC_BASE,length);
    }
    if (!has_authored_flight && !has_media() && !shadowed && segment.owner==0u) { save_term(result_id(slot, term), value); return 1u<<term; }
    OpaqueConnection connection;
    connection.origin = through_slab
        ? walk_vector(walk_record(slot)+slab_exit_point)
        : path_origin(h,h.v.world,error,direction);
    float4 ray = surface_ray_connection(connection.origin, h.v.world, direction, distance);
    connection.direction = ray.xyz;
    connection.maximum = ray.w;
    connection.mask = shadowed ? (h.s.is_hair && mask!=REG_RAY_SHADOW ? mask|0x80000000u : mask) : 0u;
    connection.segment=segment;
    connection.caster_groups = groups;
    connection.value = value;
    queue_connection(slot, term, connection);
    return 1u<<term;
}

uint queue_light_flight(uint slot,uint term,HitSurface h,float3 error,float3 direction,uint kind,uint source,float3 value) {
    if(!any(value>float3(0.))) return 0u;
    OpaqueConnection c={path_origin(h,h.v.world,error,direction),direction,REG_FP32_MAX,kind,source,value,outgoing_segment(slot,h.s.geometric,direction,REG_FP32_MAX)};
    queue_connection(slot,term,c);
    // These terms evaluate sensor response at the reached source.
    return (1u|(1u<<surface_flight_bit_offset))<<term;
}
float3 constant_radiance(uint material) {
    return path_spectrum(material_constant_color(material,MATERIAL_EMISSION_COLOR_WORD)
        *material_value(material,MATERIAL_EMISSION_LUMINANCE_WORD),true);
}

// One request per sampled source. All receiver events share its radiance and coverage.
uint source_record(uint id) {
    return walk_record(path_settings.propagation.y)+PATH_SAMPLED_SOURCE_WORDS*id;
}
uint field_record(uint slot) { return source_record(path_settings.propagation.y) + PATH_FIELD_HIT_WORDS*slot; }
void shade_sampled_source<P:IProgram>(uint3 dispatch_id) {
    // Counter 20 is available because exit sorting has no separate item counter.
    uint at=source_record(dispatch_id.x);
    if (spectral_camera()) {
        uint record = max(path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS],max(path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS_1],path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS_2]));
        uint destination = path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
        restore_connection_wavelength(record,result_slot(destination));
    }
    DielectricHit hit={};
    hit.instance=path_pixels[PATH_SAMPLED_SOURCE_INSTANCE(at)]; hit.object=path_pixels[at+PATH_SAMPLED_SOURCE_OBJECT]; hit.primitive=path_pixels[at+PATH_SAMPLED_SOURCE_PRIMITIVE];
    hit.barycentrics=asfloat(uint2(path_pixels[at+PATH_SAMPLED_SOURCE_BARYCENTRICS],path_pixels[at+PATH_SAMPLED_SOURCE_BARYCENTRICS_1]));
    hit.world_to_object=(float3x4)object_normal(hit.object);
    let axis=walk_vector(at+PATH_SAMPLED_SOURCE_AXIS);
    let point=hit_emitter<PathGeometry>(PathGeometry(path_words,path_hit_buffers),hit.instance,
        hit.primitive,hit.object,hit.world_to_object,hit.barycentrics);
    set_material_texture_sample_count(PathShadows<Unspecialized,P>.sample_count());
    float3 emitted,face=point.face;
    float4 answer;
    uint tag=material_records[material_record(hit.object)].tag.x;
    var coords=float3(hit.barycentrics,0.);
    var source_instance=hit.instance;
#ifndef VORK_NO_PROCEDURAL_HITS
    let geometry=PathGeometry(path_words,path_hit_buffers);
    let point_kind=hit_geometry_kind(geometry,instance_hit_record(geometry,hit.instance));
    if(point_surface_kind(point_kind)) {
        coords=mul(hit.world_to_object,float4(point.point,1.));
        source_instance=callable_instance(hit.instance,point_kind);
        hit.barycentrics=float2(-1.,0.);
        hit.gaussian_point=point.point;
    }
#endif
    bool callable=P.mesh_request(tag,source_instance,hit.primitive,hit.object,coords,axis,float2(0.),
            (float3x3)hit.world_to_object,true,answer);
    if (callable) emitted=path_spectrum(answer.xyz,true)*answer.w;
    else if (!sampled_mesh_emission<Unspecialized,NoPrograms>(hit,axis,point.face,face,emitted)) emitted=float3(0.);
    for(uint k=0u;k<3u;++k) {
        uint record=path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS+k];
        if(record==0u) continue;
        if (!callable && any(emitted>float3(0.))) {
            let delta=origin_offset(hit.object,point.point,face,-axis)-connection_vector(record,connection_origin_word);
            bool fibre_connection=(connection_flags(record)&0x80000000u)!=0u;
            float maximum=fibre_connection ? dot(delta,axis) : length(delta);
            if (maximum>0.) {
                store_connection_vector(record,connection_direction_word,fibre_connection ? axis : delta/maximum);
                path_pixels[connection_word(record,connection_distance_word)]=asuint(maximum);
            } else emitted=float3(0.);
        }
        store_connection_vector(record,connection_value_word,connection_vector(record,connection_value_word)*emitted);
    }
}
#ifdef VORK_NO_LOCAL_SURFACE_SOURCES
// With no lamp, emitting mesh, field or authored flight only the separate
// environment draw remains. This compile-time class keeps the local-source
// proposals out of Surface's register budget.
static const uint first_surface_family=4u;
#else
static const uint first_surface_family=0u;
#endif
bool surface_lamp_tree(uint count) {
#ifdef VORK_FLAT_SURFACE_LAMPS
    return false;
#else
    return count>PATH_FLAT_LAMP_CAPACITY_UINT;
#endif
}
// Transmissive interfaces admit incident light on either side of the face.
float lamp_incidence(float4 receiver,float3 direction) {
    if(all(receiver.xyz==float3(0.))) return 1.;
    let cosine=dot(receiver.xyz,direction);
    return max(.1,receiver.w>0. ? abs(cosine) : cosine);
}
float lamp_score(uint i,float3 world,float power,float4 receiver,FamilyLobes lobes) {
    let l=lights[i];
    // The lamp center approximates its extent. Keep grazing and straddling
    // emitters in the guided proposal. A zero normal disables projection.

    let directional=any(lobes.weights.yz>0.);
    if(l.position.w==0.) {
        let axis=normalize(-l.direction.xyz);
        return power*lamp_incidence(receiver,axis)*(directional ? lobes.response(axis,0.) : 1.);
    }
    let delta=world-l.position.xyz;
    let squared=max(dot(delta,delta),1e-12);
    let direction=delta*rsqrt(squared);
    if(l.position.w==3.) {
        let facing=dot(l.direction.xyz,delta);
        let area=l.direction.w;
        if(facing<=0. || area<=0.) return 0.;
#ifndef VORK_NO_AREA_SPREAD
        if(l.emitter_v.w!=0.) {
            if(!spread_reaches(spread_frame(specialized_light<Unspecialized>(l),world))) return 0.;
        }
#endif
        if(directional) power*=lobes.response(-direction,area/(REG_PI*squared));
        // Each quadrant lies in the emitter plane, so the numerator of
        // its emission cosine is the same signed distance for all four.
        // For a distant emitter its angular radius bounds the variation.
        if(squared>64.*l.params.y*l.params.y)
            return power*lamp_incidence(receiver,-direction)*facing*rsqrt(squared)/(REG_PI*squared);
        float sum=0.;
        [unroll] for(uint quadrant=0u;quadrant<4u;++quadrant) {
            let offset=((quadrant&1u)!=0u ? .25 : -.25)*l.emitter_u.xyz
                +((quadrant&2u)!=0u ? .25 : -.25)*l.emitter_v.xyz;
            let ray=delta-offset;
            let d2=max(dot(ray,ray),1e-12);
            let inv=rsqrt(d2);
            sum+=lamp_incidence(receiver,-ray*inv)*inv/max(d2,area/(8.*REG_PI));
        }
        return (power*facing/(4.*REG_PI))*sum;
    }
    power*=lamp_incidence(receiver,-direction);
    if(directional) power*=lobes.response(-direction,l.params.y*l.params.y/squared);
    let cone=l.position.w==2. ? float(dot(direction,l.direction.xyz)>=l.direction.w) : 1.;
    return power*cone/(4.*REG_PI*max(squared,l.params.y*l.params.y));
}
// Each child supplies a near and a far estimate. Normalize each pair
// independently so that an overlapping near bound cannot erase the far guide.
struct SurfaceLightTreeGuide : ILightTreeImportance {
    float3 world;
    float4 receiver;
    __init(float3 world,float4 receiver) { this.world=world;this.receiver=receiver; }
    float2 bounds(LightTreeNode node) {
        let power=node.lower_power.w;
        if(node.links.w==1u) return float2(lamp_score(node.source.y,world,power,receiver,(FamilyLobes)0));
        if(light_tree_infinite(node)) return float2(power);
        let lo=node.lower_power.xyz-world;let hi=node.upper_infinite.xyz-world;
        let near=max(max(lo,-hi),float3(0.));
        let far=max(abs(lo),abs(hi));
        let distances=max(float2(dot(near,near),dot(far,far)),float2(REG_LIGHT_TREE_MIN_DISTANCE_SQUARED));
        let projected_lo=dot(min(receiver.xyz*lo,receiver.xyz*hi),float3(1.));
        let projected_hi=dot(max(receiver.xyz*lo,receiver.xyz*hi),float3(1.));
        let projected=receiver.w>0. ? float2(max(-projected_lo,projected_hi),max(projected_lo,-projected_hi))
            : float2(projected_hi,projected_lo);
        let incidence=any(receiver.xyz!=0.) ? clamp(projected*rsqrt(distances),.1,1.) : float2(1.);
        // A spotlight subtree stores the axis of its enclosing cone. Test the
        // whole receiver-facing box against it before assigning upper mass.
        if(node.source.x!=0u) {
            let axis=lights[node.source.x-1u].direction.xyz;
            let cosine=asfloat(node.source.y);
            let center=.5*(lo+hi);
            let radius=length(.5*(hi-lo));
            let axial=dot(-center,axis);
            let radial=length(center+axial*axis);
            if(radial*cosine-axial*sqrt(max(0.,1.-cosine*cosine))>radius) return float2(0.);
        }
        return (power/(4.*REG_PI))*incidence/distances;
    }
    float branch(LightTreeNode a, LightTreeNode b) {
        let x=bounds(a);let y=bounds(b);
        let sum=x+y;
        let fallback=float(a.links.w)/float(a.links.w+b.links.w);
        let high=sum.x>0. && isfinite(sum.x) ? x.x/sum.x : fallback;
        let low=sum.y>0. && isfinite(sum.y) ? x.y/sum.y : high;
        return .5*(high+low);
    }
};
float lamp_power(uint i) { return max(dot(lights[i].radiance.rgb,float3(.2126,.7152,.0722)),0.); }
// A run's guided score. A lone lamp uses its own power, so its run score is
// exactly the score LampMixture.member_mass evaluates for it.
float run_score(uint i,uint members,float3 world,float4 receiver,FamilyLobes lobes) {
    return lamp_score(i,world,members>1u ? lights[i].params.w : lamp_power(i),receiver,lobes);
}
// The receiver's lamp choice mixes a uniform floor over the eligible lamps
// with a 99% share guided by receiver score. Lamp sampling and lamp-hit replay
// both take a chosen lamp's selection mass from member_mass, so the two MIS
// strategies weigh each lamp with the same density.
struct LampMixture {
    float total; // summed run scores, zero for a uniform choice
    uint eligible;
    float uniform_mass() { return (total>0. ? .01 : 1.)/float(eligible); }
    float guided_mass(float score) { return total>0. ? .99*(score/total) : 0.; }
    float member_mass(uint i,float3 world,float4 receiver,FamilyLobes lobes) {
        return uniform_mass()+guided_mass(lamp_score(i,world,lamp_power(i),receiver,lobes));
    }
};
// Only the nonlinear clamp needs an unrestricted-tree reference. Without
// clamping, weight the connection and its roulette by the actual draw.
float lamp_connection_probability(uint slot,uint leaf,float3 world,float sampled,bool clamped) {
    float probability=sampled;
    if(clamped) probability=light_tree_probability(path_light_nodes,leaf,world);
    path_pixels[column_address(PathColumn.LampLikelihood,slot)]=asuint(clamped ? probability/sampled : 1.);
    return probability;
}
uint receiver_lamp(uint slot,float2 u,float3 world,float4 receiver,FamilyLobes lobes,bool guided,uint groups,out float probability,out float sampled_probability,bool replay,bool clamped) {
    let count=path_light_nodes[0].links.w;
    sampled_probability=0.;
    bool linked=count>1u && path_light_nodes[0].source.z!=0u;
    if((!guided && !linked) || count<=1u) {
        path_pixels[column_address(PathColumn.LampLikelihood,slot)]=asuint(1.);
        return pick_light(u,world,probability);
    }
    if(guided && !linked && surface_lamp_tree(count)) {
        let guide=SurfaceLightTreeGuide(world,receiver);
        let pick=light_tree_pick<SurfaceLightTreeGuide>(path_light_nodes,2u*count-1u,guide,u,.01);
        if(pick.leaf==~0u) { probability=0.;return 0u; }
        sampled_probability=pick.probability;
        probability=lamp_connection_probability(slot,pick.leaf,world,pick.probability,clamped);
        if(replay) {
            path_pixels[lamp_replay_word(slot,LampReplayPlane.Total)]=0u;
            path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalX)]=asuint(receiver.x);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalY)]=asuint(receiver.y);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalZ)]=asuint(receiver.z);
        }
        return pick.identity;
    }
    uint installed=uint(frame_light_count(frame));
    // The lamp class is a runtime choice, uniform across the dispatch, so it
    // never multiplies the Surface recipes. A plan of at most sixteen installed
    // lamps keeps a flat CDF; a larger one scans equal-geometry runs, or
    // walks the tree above when more than sixteen are active and unlinked.
#ifdef VORK_FLAT_SURFACE_LAMPS
    // A scene's background direct Surface knows its plan fits the flat CDF.
    let flat=true;
#else
    bool flat=installed<=PATH_FLAT_LAMP_CAPACITY_UINT;
#endif
    uint eligible=0u;
    float total=0.;
    // A flat plan fits in sixteen entries even when animated lights are dark.
    // Keep the CDF in installed order. The active mask maps a lamp to its
    // leaf rank; the eligible mask also removes links rejected by this receiver.
    float prefix[PATH_FLAT_LAMP_CAPACITY];
    uint active_mask=0u,eligible_mask=0u;
    if(flat) {
        for(uint i=0u;i<PATH_FLAT_LAMP_CAPACITY_UINT;++i) {
            if(i>=installed) break;
            let lamp=lights[i];
            if(any(lamp.radiance.rgb!=float3(0.))) {
                active_mask|=1u<<i;
                if(!linked || light_receives(lamp.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD],lamp.shadow_offsets[REG_LIGHT_LINK_WORD],groups)) {
                    eligible_mask|=1u<<i;
                    if(guided) total+=lamp_score(i,world,lamp_power(i),receiver,lobes);
                }
            }
            prefix[i]=total;
        }
        eligible=countbits(eligible_mask);
    } else {
        uint group_index=0u;
        for(uint visits=0u;;visits++) {
            if(group_index>=installed) break;
            let i=group_index;
            let next_group=uint(lights[i].params.x);
            if(loop_exhausted(visits,installed,REG_LOOP_SITE_LAMP_COUNT) ||
                ((next_group<=i || next_group>installed) && loop_exhausted(installed,installed,REG_LOOP_SITE_LAMP_COUNT))) {probability=0.;return 0u;}
            group_index=next_group;
            let group=lights[i];
            if(linked && (all(group.radiance.rgb==float3(0.)) || !light_receives(group.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD],group.shadow_offsets[REG_LIGHT_LINK_WORD],groups))) continue;
            eligible+=uint(group.params.x)-i;
            float score=guided ? run_score(i,next_group-i,world,receiver,lobes) : 0.;
            total+=score;
        }
        if(!linked) eligible=count;
    }
    if(eligible==0u) { probability=0.; return 0u; }
    LampMixture mixture={total>0. && isfinite(total) ? total : 0.,eligible};
    if(replay) {
        path_pixels[lamp_replay_word(slot,LampReplayPlane.SpecularWeight)]=asuint(lobes.weights.y);
        if(lobes.weights.y>0.) {
            path_pixels[lamp_replay_word(slot,LampReplayPlane.DiffuseWeight)]=asuint(lobes.weights.x);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.Roughness)]=asuint(lobes.roughness);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedX)]=asuint(lobes.reflected.x);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedY)]=asuint(lobes.reflected.y);
            path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedZ)]=asuint(lobes.reflected.z);
        }
        path_pixels[lamp_replay_word(slot,LampReplayPlane.Total)]=asuint(mixture.total);
        path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalX)]=asuint(receiver.x);
        path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalY)]=asuint(receiver.y);
        path_pixels[lamp_replay_word(slot,LampReplayPlane.NormalZ)]=asuint(receiver.z);
    }
    float uniform_mass=mixture.uniform_mass();
    if(flat) {
        uint picked=0u;
        [unroll] for(uint step=PATH_FLAT_LAMP_SEARCH_STEP;step>0u;step>>=1u) {
            uint end=picked+step;
            if(end<installed) {
                let eligible_before=countbits(eligible_mask&((1u<<end)-1u));
                let cumulative=mixture.guided_mass(prefix[end-1u])+float(eligible_before)*uniform_mass;
                if(u.x>=cumulative) picked=end;
            }
        }
        // At the top of the CDF the sum can round just below one.
        if((eligible_mask&(1u<<picked))==0u) picked=uint(firstbithigh(eligible_mask));
        let rank=countbits(active_mask&((1u<<picked)-1u));
        sampled_probability=mixture.member_mass(picked,world,receiver,lobes);
        probability=lamp_connection_probability(slot,path_light_nodes[rank].source.w,world,sampled_probability,clamped);
        return picked;
    }
    float roll=u.x;
    uint rank=0u;
    uint pick_index=0u;
    for(uint visits=0u;;visits++) {
        if(pick_index>=installed) break;
        let i=pick_index;
        let next_group=uint(lights[i].params.x);
        if(loop_exhausted(visits,installed,REG_LOOP_SITE_LAMP_PICK) ||
            ((next_group<=i || next_group>installed) && loop_exhausted(installed,installed,REG_LOOP_SITE_LAMP_PICK))) {probability=0.;return 0u;}
        pick_index=next_group;
        let group=lights[i];
        let end=next_group;
        if(all(group.radiance.rgb==float3(0.))) { continue; }
        uint members=end-i;
        if(linked && !light_receives(group.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD],group.shadow_offsets[REG_LIGHT_LINK_WORD],groups)) {
            rank+=members;
            continue;
        }
        eligible-=members;
        float score=run_score(i,members,world,receiver,lobes);
        float guided_mass=mixture.guided_mass(score);
        float sampled=guided_mass+float(members)*uniform_mass;
        if(roll<sampled || eligible==0u) {
            uint picked=i;
            if(members>1u) {
                // In a run the geometric factor cancels. The cumulative
                // power and member count give the original mixture CDF.
                uint hi=end-1u;
                for(uint comparisons=0u;;comparisons++) {
                    if(!(picked<hi)) break;
                    if(loop_exhausted(comparisons,REG_U32_SEARCH_STEPS,REG_LOOP_SITE_LAMP_SEARCH)) {probability=0.;return 0u;}
                    uint mid=picked+(hi-picked)/2u;
                    float fraction=group.params.w>0. ? lights[mid].params.z/group.params.w : 0.;
                    if(roll<guided_mass*fraction+float(mid-i+1u)*uniform_mass) hi=mid;
                    else picked=mid+1u;
                }
                // A run shares its score geometry, so this is the picked
                // member's interval of the CDF above.
                sampled=mixture.member_mass(picked,world,receiver,lobes);
            }
            // A lone lamp's interval already equals member_mass bit for bit.
            // The clamp reference is the lamp's probability in the unrestricted tree; a light link never changes it.
            let leaf=path_light_nodes[rank+(picked-i)].source.w;
            sampled_probability=sampled;
            probability=lamp_connection_probability(slot,leaf,world,sampled,clamped);
            return picked;
        }
        roll-=sampled;
        rank+=members;
    }
    probability=0.;
    return 0u;
}
uint receiver_lamp(uint slot,float2 u,float3 world,float3 normal,bool guided,uint groups,out float probability) {
    float sampled;
    return receiver_lamp(slot,u,world,float4(normal,0.),(FamilyLobes)0,guided,groups,probability,sampled,false,true);
}
struct MeshProposal {
    EmitterTriangle source;
    float3 axis, origin, endpoint, ray_direction, power;
    uint visible;
    float maximum, distance, density, likelihood, roulette;
    bool constant_source;
};
bool prepare_mesh_proposal(float3 world,PathSampler sampler,out MeshProposal mesh,uint bounce,bool guided=false) {
    mesh={};
    let base=mesh_emitters();
    if(path_words[base]==0u) return false;
    let geometry=PathGeometry(path_words,path_hit_buffers);
    if(path_emitter_weights[1]<=0.) return false;
    let u=path_triangle_sample(sampler);
    float2 square;
    var selected=mesh_select<PathGeometry>(geometry,base,u.xyz,path_point_primitive_bits(sampler),path_emitter_weights,guided,world,square);
    mesh.roulette=u.w;
    let probability=guided ? emitter_mesh_probability<PathGeometry>(geometry,base,selected.instance,selected.primitive,path_emitter_weights) : selected.probability;
    mesh.likelihood=guided ? probability/selected.probability : 1.;
    if (!catcher_keeps(selected.object)) return false;
    let inverse=(float3x4)object_normal(selected.object);
    let record=instance_hit_record(geometry,selected.instance);
    HitEmitterGeometry point;
    float omega=0.;
    if(point_surface_kind(hit_geometry_kind(geometry,record))) {
        selected.barycentrics=emitter_area_barycentrics(square);
        point=hit_emitter<PathGeometry>(geometry,selected.instance,selected.primitive,selected.object,inverse,selected.barycentrics);
    } else {
        let triangle=hit_triangle<PathGeometry>(geometry,selected.instance,selected.primitive,selected.object,inverse);
        // The contribution clamp is nonlinear in the inverse proposal PDF.
        // Preserve the area estimator on clamped vertices, including hit MIS.
        if((bounce==0u ? path_settings.clamp.x : path_settings.clamp.y)<=0.) {
            let shape=angular_triangle(triangle,world);
            omega=shape.omega;
            if(omega>0.) selected.barycentrics=angular_barycentrics(shape,square);
        }
        if(omega<=0.) selected.barycentrics=emitter_area_barycentrics(square);
        let b=selected.barycentrics;
        point=HitEmitterGeometry(hit_point(triangle,float3(1.-b.x-b.y,b)),hit_face(triangle),triangle_emitter_area(triangle));
    }
    let delta=point.point-world;
    float distance=length(delta);
    if (distance<=0.) return false;
    let axis=delta/distance;
    float pdf=omega>0. ? probability/omega : probability*emitter_mesh_pdf<PathGeometry>(geometry,base,selected.instance,point.area,world,point.point,point.face);
    if (pdf<=0.) return false;
    uint material=material_record(selected.object);
    uint flags=material_records[material].tag.z;
    bool constant_source=(flags & REG_FLAG_CONSTANT_PROGRAM_EMISSION)!=0u;
    bool front=dot(point.face,axis)<0.;
    if (!material_covers_side<Unspecialized>(selected.object,front)) return false;
    let offset_face=front ? point.face : -point.face;
    float3 emitted=constant_source ? constant_radiance(material)*material_constant_alpha(material) : float3(1.);
    if (!any(emitted>float3(0.))) return false;
    uint visible=objects[selected.object].metadata.y;
    let start=world;
    let end=origin_offset(selected.object,point.point,offset_face,-axis);
    float maximum=length(end-start);
    if (maximum<=0.) return false;
    mesh.source=selected;
    mesh.axis=axis; mesh.origin=start; mesh.endpoint=end; mesh.ray_direction=(end-start)/maximum;
    mesh.distance=distance; mesh.maximum=maximum; mesh.density=pdf; mesh.power=emitted; mesh.visible=visible;
    mesh.constant_source=constant_source;
    return true;
}
void publish_source(EmitterTriangle hit,float3 axis,uint3 records) {
    uint first=0u, count=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(PATH_QUEUE_SAMPLED_SOURCE, count, first);
    uint at=source_record(WaveReadLaneFirst(first)+queue_lane_offset());
    path_pixels[PATH_SAMPLED_SOURCE_INSTANCE(at)]=hit.instance; path_pixels[at+PATH_SAMPLED_SOURCE_OBJECT]=hit.object; path_pixels[at+PATH_SAMPLED_SOURCE_PRIMITIVE]=hit.primitive;
    path_pixels[at+PATH_SAMPLED_SOURCE_BARYCENTRICS]=asuint(hit.barycentrics.x); path_pixels[at+PATH_SAMPLED_SOURCE_BARYCENTRICS_1]=asuint(hit.barycentrics.y);
    write_walk_vector(at+PATH_SAMPLED_SOURCE_AXIS,axis);
    for(uint k=0u;k<3u;++k) path_pixels[at+PATH_SAMPLED_SOURCE_CONNECTIONS+k]=records[k];
}
float3 light_roulette(float3 value, inout uint rng) {
    float threshold=path_settings.adaptive.z*frame.params.z;
    let importance=max(value.x,max(value.y,value.z));
    if (threshold>0. && importance<threshold) {
        return analytic_light_roulette(value,importance,threshold,path_random(rng));
    }
    return value;
}
// Make one decision for the whole mesh proposal because Resolve clamps the
// sum of its visible events. Its likelihood is applied after that clamp.
float mesh_connection_keep(MeshProposal mesh, float3 importance) {
    let threshold=path_settings.adaptive.z*frame.params.z;
    // Keep nonfinite samples on the existing visibility and diagnostic path.
    if (!mesh.constant_source || !all(importance<threshold)) return 1.;
    let strength=max(importance.x,max(importance.y,importance.z));
    if (strength==0.) return 1.;

    // Round up to a probability represented exactly by the sampler's bins.
    // The floor also bounds the surviving samples' amplification.
    let keep=max(1.,ceil(strength/threshold*4096.))*(1./4096.);
    return mesh.roulette<keep ? keep : 0.;
}
uint sampled_field_record(uint slot) {
    return field_record(path_settings.implicit.y!=0u ? path_settings.propagation.y : 0u)+PATH_FIELD_SOURCE_WORDS*slot;
}
// Curves and fibres intersect their tessellated triangles. Procedural hits
// instead retain the accepted world point and derive their face from the splat.
float3 receiver_point(DielectricHit hit,float3 direction,out float3 face) {
    if(hit.field) {
        face=hit.field_hit.normal;
        return field_varying(hit.object,hit.field_hit).world;
    }
    let geometry=PathGeometry(path_words,path_hit_buffers);
#ifdef VORK_NATIVE_CURVES
    if(hit.barycentrics.x == -2.) {
        float2 weights;
        face=hit_face(dielectric_curve<PathGeometry>(geometry,hit,direction,weights));
        return hit.gaussian_point;
    }
#endif
    if(hit.barycentrics.x<0.) {
        let splat=gaussian_triangle<PathGeometry>(geometry,hit.instance,hit.primitive,hit.object,
            hit.world_to_object,hit.gaussian_point);
        face=hit_face(splat);
        return hit.gaussian_point;
    }
    let triangle=hit_triangle<PathGeometry>(geometry,hit.instance,hit.primitive,hit.object,hit.world_to_object);
    face=hit_face(triangle);
    return hit_point(triangle,float3(1.-hit.barycentrics.x-hit.barycentrics.y,hit.barycentrics));
}
// The field connection record carries either a surface endpoint or an
// interior volume point. A zero face identifies the latter. When both
// families exist, compensate their uniform selection independently of MIS.
#if defined(VORK_PATH_MEDIA) && VORK_PATH_HETEROGENEOUS
PathSourceSample volume_source(float3 world,PathSampler sampler,MediumInstance instance,
    VolumeEmissionProposal proposal,uint count,float family_weight) {
    PathSourceSample result={};
    let object=instance.object;
    let model=object_model(object);
    let u=path_sample_group(sampler,0xc0000001u+2u*sampler.vertex);
    float3 cells;
    let density=proposal.sample(u.x,u.yzw,emission_cell_volume(proposal.grid_cells,(float3x3)model),cells);
    if(density<=0.) return result;
    let local=2.*cells/float3(proposal.grid_cells)-1.;
    result.point=mul(float4(local,1.),model).xyz;
    let delta=result.point-world;
    result.distance=length(delta);
    if(result.distance<=0.) return result;
    result.direction=delta/result.distance;
    let chord=emission_chord(local,mul(float4(result.direction,0.),instance.context.inverse).xyz,result.distance);
    result.pdf=density*result.distance*result.distance*chord/float(count);
    if(result.pdf<=0.) return result;
    result.emitted=path_spectrum(path_medium_coefficients(instance.program,result.point,instance.context).emission,true)*chord*family_weight;
    result.found=true;
    result.object=object;
    return result;
}
#endif
PathSourceSample field_or_volume_source<P:IProgram>(float3 world,float3 error,float3 face,PathSampler sampler) {
    float field_weight=1.;
#if defined(VORK_PATH_MEDIA) && VORK_PATH_HETEROGENEOUS
    if(has_volume_sources()) {
        let count=volume_domain_count();
        let choose=path_sample_group(sampler,0xc0000000u+2u*sampler.vertex);
        let carrier=min(uint(choose.y*float(count)),count-1u);
        let header=emission_header(carrier);
        if(header!=0u && medium_word(header)!=0u) {
            let instance=volume_instance_binding(carrier,true);
            let object=instance.object;
            if(catcher_keeps(object) && (objects[object].metadata.y&REG_RAY_VOLUME)!=0u && !collapsed_endpoint(objects[object].model)) {
                let has_field=path_settings.implicit.w!=0u;
                if(!has_field || choose.x>=.5)
                    return volume_source(world,sampler,instance,volume_emission_proposal(header),count,has_field ? 2. : 1.);
                field_weight=2.;
            }
        }
    }
#endif
    // With no luminous mass in this generation, replay the original field
    // sample exactly. The family coin only applies to an eligible carrier.
    var result=implicit_source<Unspecialized,P>(world,error,face,sampler);
    result.emitted*=field_weight;
    return result;
}
// This fixed stage runs only for scenes with an emitting grid. It proposes
// one source for all receiver lobes, before Surface evaluates their responses.
void sample_field_source<P:IProgram>(uint3 dispatch_id) {
    let slots=path_settings.propagation.z==PATH_MARKER_WALK_EXIT_SOURCES ? PathColumn.WalkExitSlots : PathColumn.SurfaceSlots;
    uint slot=path_pixels[column_address(slots,dispatch_id.x)];
    restore_wavelength(slot);
    uint width=path_image_size().x;
    uint2 pixel=slot_pixel(slot);
    path_camera_pixel=pixel;
    set_material_texture_sample_count(PathShadows<Unspecialized,P>.sample_count());
    let hit=load_hit(slot);
    float3 face;
    let world=receiver_point(hit,load_vector(PathColumn.DirectionX,slot),face);
    if(dot(face,load_vector(PathColumn.DirectionX,slot))>=0.) face=-face;
    let source=field_or_volume_source<P>(world,surface_position_error(hit.object,world),face,work_surface_sampler(slot));
    uint at=sampled_field_record(slot);
    path_pixels[PATH_FIELD_SOURCE_OBJECT(at)]=source.found ? source.object : ~0u;
    if(!source.found) return;
    write_walk_vector(at+PATH_FIELD_SOURCE_DIRECTION,source.direction);
    write_walk_vector(at+PATH_FIELD_SOURCE_POINT,source.point);
    write_walk_vector(at+PATH_FIELD_SOURCE_FACE,source.face);
    write_walk_vector(at+PATH_FIELD_SOURCE_EMISSION,source.emitted);
    path_pixels[at+PATH_FIELD_SOURCE_PDF]=asuint(source.pdf);
}
void publish_first_outputs(uint slot,float3 direction,float lobe_sample) {
    if (!catcher_pass() && first_outputs_requested() && camera_segment(slot) && path_pixels[column_address(PathColumn.FirstAccepted,slot)]==0u) {
        path_pixels[column_address(PathColumn.FirstAccepted,slot)]=1u;
        store_vector(PathColumn.OutputDirX,slot,direction);
        path_pixels[column_address(PathColumn.OutputLobe,slot)]=asuint(lobe_sample);
        append_boundary(PATH_QUEUE_FIRST_OUTPUT,PathColumn.OutputSlots,slot);
    }
}
[[vk::binding(30,0)]] RWStructuredBuffer<SampledClosure> lit_closures : register(u20);
PathSampler surface_sampler(uint2 pixel,uint index_in_exposure) {
    let seed = exposure_seed();
    var sampler = path_sampler(pixel,index_in_exposure,uint(frame.temporal.y),seed);
    sampler.vertex = path_settings.matte.w;
    return sampler;
}
PathSampler work_surface_sampler(uint slot) {
    uint2 pixel;
    var sampler=slot_sampler(slot,pixel);
    sampler.vertex=path_settings.matte.w;
    return sampler;
}
float slab_exit(DielectricHit hit,float4 pose,float3 world,float3 direction) {
    if(hit.barycentrics.x<0.) {
        return point_sphere_exit(pose,mul(hit.world_to_object,float4(world,1.)),
            mul((float3x3)hit.world_to_object,direction),REG_FP32_MAX);
    }
    return subsurface_exit(path_scene,hit.object,world,direction);
}
bool slab_material(uint object) {
    return (asuint(material_records[material_record(object)].extra.w) & REG_MATERIAL_SUBSURFACE_BIT)!=0u;
}
// Thickness and random walks are mutually exclusive. Store the two geometric
// distances in the existing subsurface arena until Surface consumes them.
void measure_slab(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.SurfaceSlots,dispatch_id.x)];
    let object=path_pixels[column_address(PathColumn.HitObject,slot)];
    let at=walk_record(slot);
    if(!slab_material(object)) {
        // Surface consumes a negative thickness as a miss and clears its deferred exit.
        path_pixels[slab_thickness(at)]=asuint(-1.);
        return;
    }
    let hit=load_hit(slot);
    var pose=float4(0.);
    if(hit.field) {path_pixels[slab_thickness(at)]=asuint(-1.);return;}
    if(hit.barycentrics.x<0.) {
        let geometry=PathGeometry(path_words,path_hit_buffers);
        let record=instance_hit_record(geometry,hit.instance);
        if(hit_geometry_kind(geometry,record)!=REG_HIT_KIND_SPHERE) {
            path_pixels[slab_thickness(at)]=asuint(-1.);return;
        }
        pose=point_pose(geometry,record,hit.primitive);
    }
    let direction=load_vector(PathColumn.DirectionX,slot);
    float3 face;
    let world=receiver_point(hit,direction,face);
    let inward=dot(face,direction)<0. ? -face : face;
    let thickness=slab_exit(hit,pose,world,inward);
    float chord=-1.;
    float3 light_axis=float3(0.);
    if (thickness>=0. && path_light_nodes[0].links.w>0u) {
        let u=path_light(work_surface_sampler(slot));
        float probability;
        let light=receiver_lamp(slot,u.zw,world,float3(0.),false,objects[hit.object].metadata.x,probability);
        // Preserve the proposal that owns this chord, including a front-side miss.
        path_pixels[at+slab_light]=light;
        path_pixels[at+slab_probability]=asuint(probability);
        let visible=lights[light].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
        if (probability>0. && (visible&REG_RAY_DIFFUSE)!=0u) {
            float distance;
            let lamp=light_values<Unspecialized>(light);
            float3 axis;
#ifndef VORK_NO_AREA_SPREAD
            if(lamp.position.w==3. && lamp.emitter_v.w!=0.) {
                let source=emitter_sample_li<Unspecialized>(lamp,light,world,u.xy);
                axis=source.direction;
                distance=source.distance;
            } else
#endif
            { axis=emitter_direction(lamp,world,u.xy,distance); }
            if (dot(inward,axis)>0.) {
                let exit_distance=slab_exit(hit,pose,world,axis);
                if (exit_distance>=0. && exit_distance<distance) {
                    chord=exit_distance;
                    light_axis=axis;
                    write_walk_vector(walk_record(slot)+slab_exit_point,origin_offset(hit.object,world+axis*chord,axis,axis));
                }
            }
        }
    }
    path_pixels[slab_thickness(at)]=asuint(thickness);
    path_pixels[at+slab_chord]=asuint(chord);
    write_walk_vector(at+slab_light_axis,light_axis);
}
void measure_surface_optics(uint3 dispatch_id) {
    if(!arrival_sensor()) return;
    let slots=path_settings.propagation.z==PATH_MARKER_WALK_EXIT_OPTICS ? PathColumn.WalkExitSlots : PathColumn.SurfaceSlots;
    uint slot=path_pixels[column_address(slots,dispatch_id.x)];
    bool exit_surface=path_settings.propagation.z==PATH_MARKER_WALK_EXIT_OPTICS;
    if(!exit_surface) {
        path_pixels[camera_word(slot,CameraPlane.EmissionBounce)]=0u;
        if(tracks_optics() && path_pixels[column_address(PathColumn.Interface,slot)]!=0u) return;
    }
    let hit=load_hit(slot);
    float3 face;
    let world=receiver_point(hit,load_vector(PathColumn.DirectionX,slot),face);
    if(exit_surface) store_camera_vector(slot,CameraPlane.PhysicalOrigin,world);
    else advance_optics(slot,world,1.);
}
// Keep slab transport off the ordinary Surface register path.
[noinline]
float3 apply_measured_slab(uint slot, bool exit_surface, Closure c, Closure original, float3 geometric, float3 view, out bool measured_lamp) {
    let at=walk_record(slot);
    let thickness=asfloat(path_pixels[slab_thickness(at)]);
    var exit_distance=-1.;
    measured_lamp=!exit_surface && thickness>=0. && thickness_active(c);
    if (measured_lamp) {
        c.subsurface_color=subsurface_slab(c,thickness).reflection;
        exit_distance=asfloat(path_pixels[at+slab_chord]);
        if (exit_distance>=0.) {
            let axis=walk_vector(at+slab_light_axis);
            let coat=c.coat_weight>0. ? c.coat_weight*coat_directional_albedo<Unspecialized>(c,view) : 0.;
            let layer=layers<Unspecialized>(c,view,coat);
            let response=subsurface_transmission(original,geometric,view,axis,thickness)
                *(-dot(geometric,axis)/REG_PI)*layer.throughput*layer.crossing;
            write_walk_vector(at+slab_response,response);
        }
    }
    path_pixels[at+slab_exit_distance]=asuint(exit_distance);
    return c.subsurface_color;
}
float emitter_hit_mis(uint slot,DielectricHit hit,float3 world,float3 face) {
    // A negative PDF marks a fibre continuation. Hair proposes triangles
    // and the environment, so a field hit has no competing light proposal.
    let signed_pdf=asfloat(path_pixels[column_address(PathColumn.PreviousPdf,slot)]);
    let pdf=hit.field ? max(signed_pdf,0.) : abs(signed_pdf);
    let unclamped=emitter_hit_limit(path_progress(slot)&255u,path_settings.clamp.xy)<=0.;
    return pdf>0. ? mis_power(pdf,has_authored_flight ? 1./(4.*REG_PI) : mesh_pdf<Unspecialized>(hit,load_vector(PathColumn.LastWorldX,slot),world,face,unclamped)) : 1.;
}

// Opaque, single-lobe endpoints only emit. They need neither material sorting
// nor a BSDF sample, and use the same hit and emission definitions as Surface.
void shade_opaque_endpoint<P:IProgram>(uint3 dispatch_id) {
    let slot=path_pixels[column_address(PathColumn.CameraBoundarySlots,dispatch_id.x)];
    path_camera_pixel=slot_pixel(slot);
    set_material_texture_sample_count(PathShadows<Unspecialized,P>.sample_count());
    let hit=load_hit(slot);
    let direction=load_vector(PathColumn.DirectionX,slot);
    let h=path_hit<Unspecialized,P>(hit,direction,0.,0u);
    if(material_covers_side<Unspecialized>(h.v,h.entering) && !h.s.discarded) {
        let c=h.s.closure;
        let emitted=surface_emission(c,layers<Unspecialized>(c,h.s.view))*h.s.weight;
        let mis=emitter_hit_mis(slot,hit,h.v.world,h.face);
        let limit=emitter_hit_limit(path_progress(slot) & 255u,contribution_limits(slot));
        uint dropped=0u;
        let value=load_vector(PathColumn.ThroughputR,slot)*emitted*mis;
        store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+clamp_sample(value,limit,dropped));
        record_light_drops(slot,dropped);
    }
    publish_first_outputs(slot,direction,0.);
    enqueue(PathQueue.Finish,PathColumn.FinishSlots,slot);
}

uint group_surface_events(uint slot,uint first_term,inout float3 diffuse_value,float3 other_value,
                          uint other_event,out uint extra) {
    uint events=uint(any(diffuse_value!=0.)) | (uint(any(other_value!=0.))<<other_event);
    extra=0u;
    if((path_settings.sampling.z&PATH_SHARED_EVENTS)!=0u && events>1u && (events&1u)!=0u) {
        let total=diffuse_value+other_value;
        if((path_settings.sampling.z&PATH_SHADE_BLOCKERS)!=0u) {
            uint term=first_term+other_event;
            save_term(result_id(slot,term),other_value/select(total!=0.,total,float3(1.)));
            extra=term<<connection_secondary_shift;
        }
        diffuse_value=total;
        events=1u;
    }
    return events;
}

// Comparable family contributions are stratified. Only collapse the draws when
// one guide accounts for almost all of the predicted incident illumination.
[noinline]
uint surface_family_draw(uint enabled,SurfaceLightTreeGuide guide,FamilyLobes lobes,inout uint rng,out float probability) {
    probability=1.;
    if(countbits(enabled)<2u || (enabled&8u)!=0u) return enabled;
    float3 scores=0.;
    if(first_surface_family==0u && (enabled&1u)!=0u) {
        let root=path_light_nodes[0];
        let leaf=path_light_nodes[root.source.w];
        if(leaf.lower_power.w<=0.) return enabled;
        let scale=lamp_power(leaf.source.y)/leaf.lower_power.w;
        let bounds=guide.bounds(root);
        // When the receiver is inside a large cluster its near-distance
        // bound can be arbitrarily loose. Retain the independent draws.
        if(bounds.x>4.*bounds.y) return enabled;
        scores.x=scale*.5*(bounds.x+bounds.y)*lobes.analytic_response(root,guide.world);
    }
    if((enabled&2u)!=0u) scores.y=REG_PI*max(0.,dot(frame.environment_mean.rgb,REG_LUMINANCE));
    if((enabled&4u)!=0u) scores.z=mesh_family_score(PathGeometry(path_words,path_hit_buffers),mesh_emitters(),path_emitter_weights,guide.world,guide.receiver,lobes);
    let total=dot(scores,float3(1.));
    if(!isfinite(total) || total<=0. || max(scores.x,max(scores.y,scores.z))<.95*total) return enabled;
    // Bound the likelihood correction even for an inaccurate geometric guide.
    let uniform=.25/float(countbits(enabled));
    var roll=path_random(rng);
    for(uint family=0u;family<3u;family++) {
        let bit=1u<<family;
        if((enabled&bit)==0u) continue;
        enabled^=bit;
        probability=uniform+.75*(scores[family]/total);
        if(roll<probability || enabled==0u) return bit;
        roll-=probability;
    }
    return 0u;
}

// Evaluate each eligible event with a constant mask before publishing its direction.
uint surface_environment(uint slot, HitSurface h, float3 error, Closure c, float3 view,
                         float3 geometric, TransportPreparation prepared, PathSampler sampler,
                         uint groups, uint continuation, uint event_count) {
    let visible=frame.environment_links.x;
    if (!light_receives(visible,frame.environment_links.y,groups)) return 0u;
    float density;
    let axis=environment_direction(path_environment(sampler),density);
    if (density<=0.) return 0u;
    uint terms=0u;
    float3 diffuse_value=0.,other_value=0.;
    uint other_event=1u;
    bool sampled=false;
    float3 radiance=float3(0.);
    [ForceUnroll] for (uint k=0u;k<REG_PATH_EVENT_TERMS;++k) {
        uint event=k==0u ? REG_RAY_DIFFUSE : (k==1u ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION);
        if (k>=event_count || (visible&event)==0u ||
            !path_event_hemisphere(c,event,axis,geometric,prepared.smooth_normal)) continue;
        let response=transport_eval_mask(c,view,axis,event,prepared);
        if (!any(response!=float3(0.))) continue;
        float competing=(continuation&event)!=0u ? transport_pdf_mask(c,view,axis,event,prepared) : 0.;
        if (!sampled) {
            radiance=path_environment(axis,event,groups);
            sampled=true;
        }
        let value=radiance*response*mis_power(density,competing)/density;
        if(k==0u) diffuse_value=value;
        else { other_value=value; other_event=k; }
    }
    uint extra;
    uint events=group_surface_events(slot,REG_PATH_ENVIRONMENT_BASE,diffuse_value,other_value,other_event,extra);
    while(events!=0u) {
        uint k=uint(firstbitlow(events));
        events&=events-1u;
        uint event=(k==0u ? REG_RAY_DIFFUSE : (k==1u ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION))|extra;
        terms|=proposal(slot,REG_PATH_ENVIRONMENT_BASE+k,h,error,axis,REG_FP32_MAX,event,~0u,k==0u ? diffuse_value : other_value,true);
    }
    return terms;
}

// Each catcher pixel has one exposure in flight. The published ratio is
// reconstructed from its accumulated sums at the end of every exposure.
uint foreground_word(uint2 pixel,uint channel) {
    let size=path_image_size();
    return (path_settings.matte.x+channel)*size.x*size.y+pixel.y*size.x+pixel.x;
}
float3 catcher_foreground(uint2 pixel) {
    return asfloat(uint3(film_pixels[foreground_word(pixel,0u)],film_pixels[foreground_word(pixel,1u)],film_pixels[foreground_word(pixel,2u)]));
}
void store_catcher_foreground(uint2 pixel,float3 value) {
    for(uint c=0u;c<3u;++c) film_pixels[foreground_word(pixel,c)]=asuint(value[c]);
}

bool rejected_cutout(Closure c,PathSampler sampler) {
    return c.geometry_opacity<1. && path_opacity(sampler)>=c.geometry_opacity;
}
BsdfSample sample_surface_event(Closure c,float3 view,float3 random,float3 normal,float3 geometric,out TransportPreparation prepared) {
    let face=dot(normal,view)>0. ? normal : geometric;
    prepared=transport_prepare<Unspecialized>(c,view,true,normal,face);
    return transport_sample(c,view,random,prepared);
}
bool survive_surface_scatter(uint slot,uint bounce,float3 normal,float3 direction,PathSampler sampler,inout float3 weight) {
    // The outgoing weight is the incoming weight of the next vertex. Decide
    // before launching its ray. Null events bypass this function.
    bool early=early_surface_gate();
    if(bounce+uint(early)<REG_PATH_ROULETTE_START) return true;
    let segment=outgoing_segment(slot,normal,direction,0.);
    let ior=segment.medium().ior;
    let camera_ior=tracks_optics() ? asfloat(path_pixels[column_address(PathColumn.CameraIor,slot)]) : 1.;
    // The surface bounce budget bounds lossless chains. Give dimmer returns
    // square-root survival and allow unit-weight transmission to continue.
    let energy=path_survival_weight(deferred_spectrum() ? max(weight,prefix_weight(slot)) : weight,ior/camera_ior);
    let keep=clamp(sqrt(max(0.,energy)),REG_PATH_ROULETTE_MIN,1.);
    if(early) sampler.vertex=bounce;
    if(path_roulette(sampler)>keep) return false;
    if(early) {
        let word=survival_word(slot);
        path_pixels[word]=asuint(asfloat(path_pixels[word])/keep);
    }
    weight/=keep;
    if(deferred_spectrum()) scale_prefix(slot,1./keep);
    return true;
}
// Every transparent continuation keeps its incident direction, so it starts
// on the incident ray (pass_through_origin). `strand` crossings leave beyond
// the strand.
RayDesc transparent_ray(HitSurface h,float3 direction,float distance,float maximum,bool strand) {
    let world=h.v.world;
    let error=surface_position_error(h.v.object,world);
    RayDesc ray;
    ray.Origin=pass_through_origin(h,world,error,direction,strand);
    ray.Direction=direction;
    ray.TMin=0.;
    ray.TMax=max(0.,maximum-distance-dot(ray.Origin-world,direction));
    return ray;
}
// Evaluate the sampled surface once and decide whether it supplies camera outputs.
bool accepts_sampled_endpoint(Closure c,float incident_ior,uint incident_owner,uint material,float3 view,float3 random,float3 normal,float3 geometric,
    float3 throughput,out BsdfSample sample,out TransportPreparation prepared,out float3 next) {
#ifdef VORK_BASE_SURFACE
    c.coat_weight=0.; c.fuzz_weight=0.; c.thin_film_weight=0.;
    c.transmission_weight=0.; c.subsurface_weight=0.;
#elif defined(VORK_NO_FILM)
    // Share one sampler for plain dielectric and metallic hits, including
    // authored materials. Keep the rest of Surface and its callable bank shared.
    if (c.coat_weight==0. && c.fuzz_weight==0. && c.thin_film_weight==0.
            && c.transmission_weight==0. && c.subsurface_weight==0.) {
        c.coat_weight=0.; c.fuzz_weight=0.; c.thin_film_weight=0.;
        c.transmission_weight=0.; c.subsurface_weight=0.;
        sample=sample_surface_event(c,view,random,normal,geometric,prepared);
    } else
#endif
    sample=sample_surface_event(c,view,random,normal,geometric,prepared);
    next=throughput*sample.weight;
    return !transport_null_event(c,incident_ior,sample,material,incident_owner);
}
// Evaluate the sampled event under the spectral closure, keeping the PDF
// and discrete selection probabilities of the RGB proposal that generated it.
float spectral_surface_weight(uint slot,Closure c,float3 view,float3 normal,float3 face,
    BsdfSample sample) {
    if(sample.event==0u) return 0.;
    let monochrome=sampled_reflectance(c,camera_vector(slot,spectral_planes()));
    // Evaluate generated colours (including film interference) at the same
    // wavelength as the authored reflectances, under the original proposal.
    let previous=vork_path_wavelength;
    if(c.thin_film_weight>0.) vork_path_wavelength=prefix_wavelength(slot)*path_wavelength_scale;
    let prepared=transport_prepare<Unspecialized>(monochrome,view,true,normal,face);
    var response=float3(0.);
    if(sample.mass>0.) response=transport_delta_weight(monochrome,view,sample,prepared);
    else if(sample.pdf>0.)
        response=transport_eval_mask(monochrome,view,sample.direction,sample.event,prepared)/sample.pdf;
    vork_path_wavelength=previous;
    return response.x;
}
bool null_continues(float3 throughput,uint transparent) {
    return transparent<path_settings.limits.z && all(isfinite(throughput)) && any(throughput>float3(0.));
}
void scatter_surface(uint slot, DielectricHit hit, HitSurface h,
        float3 direction, float3 geometric, bool entering, float lobe_sample, Closure c,
        PathSampler sampler, uint index_in_exposure, uint bounce, uint flags, uint published,
        float incident_ior, uint incident_owner, float transmitted_ior, float connection_limit, float3 incoming,
        float3 throughput, bool camera_receiver, float3 prefix, float weight) {
    bool resumed_lit=path_settings.propagation.z==PATH_MARKER_RESUME_LIT;
    bool exit_surface=path_settings.propagation.z==PATH_MARKER_WALK_EXIT;
    let world=h.v.world;
    let error=surface_position_error(hit.object,world);
    let groups=objects[hit.object].metadata.x;
    uint rng=path_pixels[column_address(PathColumn.Rng,slot)];
    var view=-direction;
    if (exit_surface) {
        let exit_normal=h.s.closure.geometry_normal;
        c=Closure();c.base_color=float3(1.);c.base_weight=1.;c.specular_weight=0.;
        c.specular_ior=1.;c.specular_color=float3(1.);c.specular_roughness=.5;c.geometry_opacity=1.;c.coat_ior=1.5;
        c.geometry_normal=exit_normal;c.geometry_coat_normal=exit_normal;
        c.subsurface_weight=0.;c.transmission_weight=0.;c.fuzz_weight=0.;c.coat_weight=0.;
        h.s.closure=c;direction=-geometric;view=geometric;
    } else
        if ((asuint(path_settings.adaptive.w)&PATH_RANDOM_WALK)!=0u && entering && c.base_weight>0. && thickness_active(c) && !h.s.is_hair) {
            let amount=c.base_weight*c.subsurface_weight*(1.-c.base_metalness)*(1.-c.transmission_weight);
            let reflection=lerp(fresnel(max(dot(c.geometry_normal,-direction),0.),dielectric_ior(c))
                *max(dot(c.specular_color,REG_LUMINANCE),0.),c.specular_weight,c.base_metalness);
            let coat=c.coat_weight*fresnel(max(dot(c.geometry_coat_normal,-direction),0.),c.coat_ior);
            let local=c.base_weight*dot(c.base_color,REG_LUMINANCE)*(1.-c.subsurface_weight)*(1.-c.base_metalness)*(1.-c.transmission_weight)
                +reflection+coat+c.fuzz_weight+c.transmission_weight;
            let probability=amount/(amount+local);
            if (probability==1. || path_subsurface_entry(sampler)<probability) {
                path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
                let layer=layers<Unspecialized>(c,-direction);
                let reflected=c.specular_color*dielectric_albedo(max(dot(c.geometry_normal,-direction),0.),c.specular_roughness,dielectric_ior(c));
                let entry_weight=amount*layer.scale*layer.throughput*(float3(1.)-reflected)/probability;
                store_vector(PathColumn.TermR,slot,float3(0.));
                if(deferred_spectrum()) {
                    let entry=sampled_reflectance(c,camera_vector(slot,spectral_planes()));
                    let cover=layers<Unspecialized>(entry,-direction);
                    let albedo=dielectric_albedo(max(dot(entry.geometry_normal,-direction),0.),entry.specular_roughness,dielectric_ior(entry));
                    scale_prefix(slot,weight*amount*cover.scale*cover.throughput*(1.-entry.specular_color*albedo)/probability);
                }
                store_vector(PathColumn.ThroughputR,slot,throughput*entry_weight);
                publish_first_outputs(slot,direction,lobe_sample);
                if (arrival_sensor()) store_camera_value(slot,CameraPlane.PhysicalOrigin,
                    transmitted_ior);
                queue_walk(slot,world,geometric,c,transmitted_ior/incident_ior);
                return;
            }
            if(deferred_spectrum()) scale_prefix(slot,1./(1.-probability));
            throughput/=1.-probability;
            c.subsurface_color=float3(0.);
        }
    bool measured_lamp=false;
    if ((frame.integrator.w&REG_INTEGRATOR_SUBSURFACE_THICKNESS)!=0u)
        c.subsurface_color=apply_measured_slab(slot,exit_surface,c,h.s.closure,geometric,view,measured_lamp);
    TransportPreparation prepared;
    BsdfSample sample; float3 next;
    let null_event=!accepts_sampled_endpoint(c,incident_ior,incident_owner,material_record(h.v.object),view,path_scatter(sampler).xyz,h.s.geometric,geometric,throughput,sample,prepared,next);
    let depths=path_depths(slot);
    uint diffuse=depths.y, glossy=depths.z, transmission=depths.w;
#ifdef VORK_PHOTON_CAUSTICS
    let flags_at=column_address(PathColumn.FilmFlags,slot);
    let chain=path_pixels[flags_at]&(photon_receiver_chain|photon_glass_chain);
    uint index=tracks_optics() ? path_pixels[column_address(PathColumn.Interface,slot)] : 0u;
    let solid=index!=0u && path_pixels[interface_at(index)+13u]!=0u;
    uint ownership=0u;
    if(photon_matte(c) && (sample.event&photon_receiver_events(c))!=0u && dot(h.s.geometric,view)>0.) ownership=photon_receiver_chain;
    else if(chain!=0u && photon_dielectric(solid,c)
        && ((sample.event==REG_RAY_TRANSMISSION && sample.pdf==0.) || sample.event==REG_RAY_SPECULAR) && !null_event) ownership=photon_glass_chain;
    path_pixels[flags_at]=(path_pixels[flags_at]&~(photon_receiver_chain|photon_glass_chain))|ownership;
#endif
    uint mask = continuation_mask(bounce,diffuse,glossy,transmission);
    if(deferred_spectrum() && !(null_event && has_media() && has_catcher_film() && camera_segment(slot) &&
        catcher_pass() && (objects[hit.object].metadata.y&REG_OBJECT_CATCHER)==0u)) {
        let face=dot(h.s.geometric,view)>0. ? h.s.geometric : geometric;
        scale_prefix(slot,(exit_surface ? 1. : weight)*spectral_surface_weight(slot,c,view,h.s.geometric,face,sample));
    }
    // A pure null sheet has no finite-direction BSDF. Preserve the analytic
    // light pick and its roulette RNG step, which belong to this path.
    bool only_null=null_event && c.geometry_thin_walled && dielectric_ior(c)==1. && c.specular_roughness==0.
        && c.base_weight==0. && c.base_metalness==0. && c.specular_weight==0.
        && c.coat_weight==0. && c.fuzz_weight==0. && c.subsurface_weight==0. && c.thin_film_weight==0.;
    // Sample each enabled family once. The receiver evaluates the same event
    // response for each selected direction, independent of the source family.
    bool guided=resumed_lit || exit_surface || (flags&REG_FLAG_LIT_HOOK)==0u;
    bool forward_lamps=first_surface_family==0u && guided && mask!=0u && shared_lamp_hits() && !measured_lamp && !exit_surface && !resumed_lit
        && path_light_nodes[0].source.z==0u && !null_event && !h.s.is_hair && c.geometry_opacity==1. && c.transmission_weight==0.
        && c.subsurface_weight==0. && path_light_nodes[0].links.w>1u;
    // The diffuse term conditions both strategies on the selected lamp.
    // Specular continuations can find a bright reflection on any lamp.
    let forward_mask=mask&REG_RAY_SPECULAR;
    // Replay judges a lamp hit by the continuation's own blocker. An NEE
    // connection aims from its origin at the lamp point, so the two share a
    // visibility segment only where the origin leaves this point by rounding
    // alone. Directions with a smooth-surface offset keep the selected lamp's
    // connected continuation term and its matching NEE weight.
    let replay_lamps=forward_lamps && (forward_mask&sample.event)!=0u && path_origin_on_ray(h,sample.direction);
    uint families=(first_surface_family==0u && path_light_nodes[0].links.w>0u ? 1u : 0u)
        | (path_words[mesh_emitters()]>0u ? 4u : 0u) | (path_settings.implicit.w>0u || has_volume_sources() ? 8u : 0u);
    // Slab transmission is diffuse. Only a transmitting dielectric can
    // contribute the third (BTDF) event in the ordinary light response.
    uint event_count=c.transmission_weight>0. && c.base_metalness<1. ? REG_PATH_EVENT_TERMS : 2u;
    let propagated=has_authored_flight;
    if(propagated) families=(families&1u)|2u;
    if (only_null) families &= 1u;
#ifdef VORK_PANE_CONNECTION
    let pane_flags_at=column_address(PathColumn.FilmFlags,slot);
    let pane_entry=1u<<uint(FilmBit.PaneEntry);
    let pane_exit=1u<<uint(FilmBit.PaneExit);
    let pane_flags=path_pixels[pane_flags_at];
    let pane_crossed=sample.event==REG_RAY_TRANSMISSION && sample.pdf==0. && !null_event;
    let pane_owned=(pane_flags&pane_exit)!=0u && pane_crossed && !entering;
    path_pixels[pane_flags_at]=(pane_flags&~(pane_entry|pane_exit)) |
        ((pane_flags&pane_entry)!=0u && pane_crossed && entering ? pane_exit : 0u);
    // A connection spends a receiver event and two dielectric transmissions.
    uint pane_events=mask&(REG_RAY_DIFFUSE|REG_RAY_SPECULAR);
    if((path_settings.limits.w&PATH_REFRACTIVE_CAUSTICS)==0u) {
        pane_events&=~REG_RAY_DIFFUSE;
        if(diffuse>0u) pane_events=0u;
    }
#ifdef VORK_PHOTON_CAUSTICS
    // The pane estimator retains the events outside the photon partition.
    if(photon_matte(c) && dot(h.s.geometric,view)>0.) pane_events&=~photon_receiver_events(c);
#endif
    let pane_receiver=pane_events!=0u && bounce+3u<=path_settings.bounces.x &&
        transmission+2u<=path_settings.bounces.w && tracks_optics() && !measured_lamp && !arrival_sensor() && !has_catcher_film() &&
        !exit_surface && !resumed_lit && !h.s.is_hair && c.transmission_weight==0. &&
        path_pixels[column_address(PathColumn.OpticalCount,slot)]==0u;
    // Replay the BSDF direction independently of which lamp NEE picked.
    // An overlapping area emitter keeps its ordinary continuation contribution.
    if(pane_receiver && (pane_events&sample.event)!=0u &&
       sample.pdf>0. && path_event_hemisphere(c,sample.event,sample.direction,geometric,prepared.smooth_normal) &&
       pane_disk_hit(world,sample.direction)) {
        let at=pane_record(slot);
        write_walk_vector(at,path_origin(h,world,error,sample.direction));
        write_walk_vector(at+3u,sample.direction);
        path_pixels[at+17u]|=1u;
    }
#endif
    bool environment_enabled=!propagated && !only_null && environment_strategy();
    float family_probability=1.;
    // A broad diffuse lobe gives both families stable per-draw contributions.
    // Dropping either stratum introduces between-family variance even when
    // its mean is much smaller. Collapse only directional-dominated receivers.
    FamilyLobes lobes={};
    // An environment-only receiver has no proposal to score. The BSDF has
    // already normalized the diffuse, reflective and transmissive energies.
    if(first_surface_family!=4u && families!=0u && prepared.probabilities.y+prepared.probabilities.z>prepared.probabilities.x) {
        let mixed_families=countbits(families)+uint(environment_enabled)>1u;
        let combine=mixed_families && c.transmission_weight==0. && !propagated && !only_null
            && !forward_lamps && guided && !measured_lamp && !exit_surface && !resumed_lit
            && !arrival_sensor() && !has_catcher_film() && (published&surface_connection_mask)==0u;
        let root=path_light_nodes[0];
        let score_runs=first_surface_family==0u && root.links.w>1u && (!surface_lamp_tree(root.links.w) || root.source.z!=0u);
        if(combine || score_runs) {
            let normal=prepared.interface_normal;
            let transmitted=prepared.probabilities.z==0. ? float3(0.) : (c.geometry_thin_walled ? -view
                : refract(-view,normal,incident_ior/max(transmitted_ior,1e-6)));
            FamilyLobes computed={reflect(-view,normal),transmitted,c.specular_roughness,prepared.probabilities};
            lobes=computed;
        }
        if(combine) {
            let face=dot(h.s.geometric,view)>0. ? h.s.geometric : geometric;
            let guide=SurfaceLightTreeGuide(world,float4(face,0.));
            let enabled=families|(environment_enabled ? 2u : 0u);
            let selected=surface_family_draw(enabled,guide,lobes,rng,family_probability);
            environment_enabled=(selected&2u)!=0u;
            families=selected&~2u;
        }
    }
#ifdef VORK_SURFACE_FAMILY_COUNT
    // Keep the small base receiver specialized even when its shared library
    // includes field proposals. Its loop-carried state spills on triangle scenes.
    [ForceUnroll] for(uint family=first_surface_family;family<VORK_SURFACE_FAMILY_COUNT;++family) {
        if((families&(1u<<family))==0u) continue;
#else
    // Share the receiver code across all four proposals in the general library.
    while(families!=0u) {
        uint family=uint(firstbitlow(families));
        families &= families-1u;
#endif
        MeshProposal mesh={};
        float3 axis,power=float3(1.);
        uint visible=~0u,casters=~0u,light_index=0u;
        float density,distance=REG_FP32_MAX,probability=1.;
        EmitterProposal analytic_proposal={};
        float forward_mass=0.;
        bool forward_light=false;
        bool shadowed=true;
        if (family==0u) {
            let u=path_light(sampler);
            if (measured_lamp) {
                // receiver_lamp stored the likelihood when it drew the chord lamp.
                let at=walk_record(slot);
                light_index=path_pixels[at+slab_light];
                probability=asfloat(path_pixels[at+slab_probability]);
            } else {
                let face=dot(h.s.geometric,view)>0. ? h.s.geometric : geometric;
                let normal=float4(face,float(c.transmission_weight>0.));
                light_index=receiver_lamp(slot,u.zw,world,normal,lobes,guided,groups,probability,forward_mass,replay_lamps,connection_limit>0. || propagated || arrival_sensor());
            }
            visible=lights[light_index].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
            if(probability<=0. || !light_receives(visible,lights[light_index].shadow_offsets[REG_LIGHT_LINK_WORD],groups)) continue;
            let lamp=light_values<Unspecialized>(light_index);
            if(!forward_lamps || !continuation_lamp(light_index,lamp)) forward_mass=0.;
            // Changing proposals changes the expectation of a clamped contribution.
            // Chord and flight proposals also have their own directional replay.
            analytic_proposal=emitter_proposal(lamp,world,connection_limit<=0. && !measured_lamp && !propagated);
            let source=emitter_sample_li<Unspecialized>(lamp,light_index,world,u.xy,index_in_exposure,analytic_proposal);
            if(propagated && !source.delta) {
                let light=light_values<Unspecialized>(light_index);
                if(!null_event && any(sample.weight>float3(0.)) && (visible&sample.event)!=0u &&
                    path_event_hemisphere(c,sample.event,sample.direction,geometric,h.s.geometric)) {
                    let mis=sample.pdf>0. ? mis_power(sample.pdf,segment_light_pdf<Unspecialized>(light,world,sample.direction)) : 1.;
                    published|=queue_light_flight(slot,REG_PATH_ANALYTIC_CONTINUATION_TERM,h,error,sample.direction,flight_light,light_index,sample.weight*(mis/probability));
                }
                float launch_pdf;
                let launch=segment_light_direction<Unspecialized>(light,world,source.direction,source.pdf,rng,launch_pdf);
                if(launch_pdf>0.) {
                    let response=analytic_mis_response(c,view,launch,geometric,visible,launch_pdf,prepared);
                    published|=queue_light_flight(slot,REG_PATH_ANALYTIC_SOURCE_TERM,h,error,launch,flight_light,light_index,response/(probability*launch_pdf));
                }
                continue;
            }
            axis=source.direction;distance=source.distance;density=source.pdf;
            forward_light=forward_mass>0. && path_origin_on_ray(h,axis);
            power=path_spectrum(source.delta ? source.radiance : (density>0. ? source.radiance/density : float3(0.)),true);
            let flags=lights[light_index].shadow_offsets[REG_LIGHT_RAY_WORD];
            casters=(flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u ? ~0u : lights[light_index].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
            shadowed=(flags&REG_LIGHT_RAY_SHADOWED)!=0u;
#ifdef VORK_PANE_CONNECTION
            if(pane_receiver && pane_sun(light_index)) {
                let response=analytic_mis_response(c,view,axis,geometric,pane_events,0.,prepared);
                if(any(response>0.)) {
                    let at=pane_record(slot);
                    write_walk_vector(at+6u,path_origin(h,world,error,axis));
                    write_walk_vector(at+9u,axis);
                    write_walk_vector(at+12u,throughput*response*power*film_response()/probability);
                    path_pixels[at+15u]=asuint(connection_limit);
                    let likelihood=asfloat(path_pixels[column_address(PathColumn.LampLikelihood,slot)]);
                    path_pixels[at+16u]=asuint(likelihood/family_probability);
                    path_pixels[at+17u]|=2u;
                }
            }
#endif
        } else if (family==1u) {
            axis=segment_direction(path_environment(sampler));
            density=1./(4.*REG_PI);
        } else if (family==3u) {
            uint at=sampled_field_record(slot);
            uint object=path_pixels[PATH_FIELD_SOURCE_OBJECT(at)];
            if(object==~0u) continue;
            axis=walk_vector(at+PATH_FIELD_SOURCE_DIRECTION);
            power=walk_vector(at+PATH_FIELD_SOURCE_EMISSION);
            density=asfloat(path_pixels[at+PATH_FIELD_SOURCE_PDF]);
            let source_face=walk_vector(at+PATH_FIELD_SOURCE_FACE);
            let interior=all(source_face==float3(0.));
            visible=interior ? ~0u : objects[object].metadata.y;
            mesh.origin=path_surface_origin(h,world,error,axis);
            mesh.endpoint=walk_vector(at+PATH_FIELD_SOURCE_POINT);
            mesh.distance=length(mesh.endpoint-world);
            let delta=(interior ? mesh.endpoint : origin_offset(object,mesh.endpoint,source_face,-axis))-mesh.origin;
            mesh.maximum=length(delta);
            if(mesh.maximum<=0.) continue;
            mesh.ray_direction=delta/mesh.maximum;
        } else {
            if(!prepare_mesh_proposal(world,sampler,mesh,bounce,guided)) continue;
            let end=mesh.endpoint;
            mesh.origin=path_surface_origin(h,world,error,mesh.axis);
            let ray=end-mesh.origin;
            mesh.maximum=length(ray);
            if(mesh.maximum<=0.) continue;
            mesh.ray_direction=ray/mesh.maximum;
            axis=mesh.axis; density=mesh.density; visible=mesh.visible; power=mesh.power;
        }
        let segment=outgoing_segment(slot,h.s.geometric,axis,mesh.distance);
        if(arrival_sensor() && family>=2u) {
            store_camera_value(slot,family==2u ? CameraPlane.MeshLength : CameraPlane.FieldLength,
                segment.arrival_length(camera_value(slot,CameraPlane.OpticalLength)));
        }
        float3 analytic=float3(0.);
        uint3 records=uint3(0u);
        float3 diffuse_value=0.,other_value=0.;
        uint other_event=1u;
        // A constant event mask lets each response discard the other events' BSDF work.
        if(!only_null)
        [ForceUnroll] for(uint k=0u;k<REG_PATH_EVENT_TERMS;++k) {
            uint event=k==0u ? REG_RAY_DIFFUSE : (k==1u ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION);
            if(k>=event_count || (visible&event)==0u) continue;
            if(propagated && family==1u) {
                if(!segment_event_hemisphere(c,event,axis,geometric)) continue;
            } else if(!path_event_hemisphere(c,event,axis,geometric,prepared.smooth_normal)) continue;
            let response=transport_eval_mask(c,view,axis,event,prepared);
            if(!any(response!=float3(0.))) continue;
            float p=(family==0u || (mask&event)!=0u) && density>0. ? transport_pdf_mask(c,view,axis,event,prepared) : 0.;
            bool forward_event=forward_light && (forward_mask&event)!=0u;
            float mis=density>0. ? mis_power(forward_event ? forward_mass*density : density,p) : 1.;
            if(family==0u) analytic+=response*mis;
            else if(family==1u && propagated) published|=queue_light_flight(slot,REG_PATH_ENVIRONMENT_BASE+k,h,error,axis,flight_emission|event,groups,response*mis/density);
            else {
                if(!any(response>float3(0.))) continue;
                let value=power*response*mis/density;
                if(k==0u) diffuse_value=value;
                // Reflection and transmission occupy opposite smooth hemispheres.
                else { other_value=value; other_event=k; }
            }
        }
        if(family>=2u) {
            if (family==2u) {
                let keep=mesh_connection_keep(mesh,abs(diffuse_value)+abs(other_value));
                if (keep==0.) continue;
                path_pixels[column_address(PathColumn.MeshLikelihood,slot)]=asuint(mesh.likelihood/keep);
            }
            uint first_term=family==2u ? REG_PATH_MESH_BASE : REG_PATH_FIELD_BASE;
            uint extra;
            uint events=group_surface_events(slot,first_term,diffuse_value,other_value,other_event,extra);
            while(events!=0u) {
                uint k=uint(firstbitlow(events));
                events&=events-1u;
                uint event=(k==0u ? REG_RAY_DIFFUSE : (k==1u ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION))|extra;
                let value=k==0u ? diffuse_value : other_value;
                uint term=first_term+k;
                OpaqueConnection connection={mesh.origin,mesh.ray_direction,mesh.maximum,event,~0u,value,segment};
                published|=1u<<term;
                records[k]=queue_connection(slot,term,connection);
            }
        }
        if(family==0u) {
            float exit_distance=-1.;
            if ((frame.integrator.w&REG_INTEGRATOR_SUBSURFACE_THICKNESS)!=0u) {
                let at=walk_record(slot);
                exit_distance=asfloat(path_pixels[at+slab_exit_distance]);
                if (exit_distance>=0.) analytic+=walk_vector(at+slab_response);
            }
            published|=proposal(slot,REG_PATH_ANALYTIC_SOURCE_TERM,h,error,axis,distance,REG_RAY_SHADOW,casters,light_roulette(analytic*power/probability,rng),shadowed,exit_distance>=0.);
            if((forward_mass==0. || !replay_lamps) && !propagated && !null_event && (visible&sample.event)!=0u && path_event_hemisphere(c,sample.event,sample.direction,geometric,h.s.geometric)) {
                let end=emitter_eval_proposal_li<Unspecialized>(light_values<Unspecialized>(light_index),world,sample.direction,analytic_proposal);
                bool merged_light=false;
#ifdef VORK_PHOTON_CAUSTICS
                merged_light=ownership==photon_glass_chain && sample.event==REG_RAY_TRANSMISSION && photon_lamp(light_index);
#endif
                if(end.pdf>0. && any(end.radiance>0.) && !merged_light) {
#ifdef VORK_PANE_CONNECTION
                    if(pane_owned && pane_sun(light_index)) continue;
#endif
                    float w=sample.pdf>0. ? mis_power(sample.pdf,end.pdf) : 1.;
                    published|=proposal(slot,REG_PATH_ANALYTIC_CONTINUATION_TERM,h,error,sample.direction,end.distance,REG_RAY_SHADOW,casters,light_roulette(sample.weight*path_spectrum(end.radiance,true)*w/probability,rng),shadowed);
                }
            }
        } else if(family==2u && !mesh.constant_source && any(records!=uint3(0u))) publish_source(mesh.source,axis,records);
    }
    if (environment_enabled)
        published|=surface_environment(slot,h,error,c,view,geometric,prepared,sampler,groups,mask,event_count);
    if ((published&surface_connection_mask)!=0u || arrival_sensor())
        store_vector(PathColumn.TermR,slot,throughput/family_probability);
    if(family_probability!=1.)
        path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]=asuint(connection_limit/family_probability);
    path_pixels[column_address(PathColumn.Rng,slot)]=rng;
    path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
    if(!all(isfinite(sample.weight)) || !all(isfinite(sample.direction)) || !isfinite(sample.pdf)) {
        invalidate_continuation(slot); return;
    }
    bool crossed=sample.event==REG_RAY_TRANSMISSION &&
        (null_event||path_event_hemisphere(c,sample.event,sample.direction,geometric,h.s.geometric));
    if (null_event) {
        // Null transmission continues through this surface without publishing it.
        if(has_media() && has_catcher_film() && camera_segment(slot) &&
            (objects[hit.object].metadata.y&REG_OBJECT_CATCHER)==0u) {
            if(catcher_pass()) next=incoming; // Replay the cut in the ray without the CG sheet's attenuation.
            else path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_camera_null;
        }
        if(camera_receiver) {
            store_vector(PathColumn.RadianceR,slot,prefix+load_vector(PathColumn.RadianceR,slot));
            path_pixels[column_address(PathColumn.FilmFlags,slot)]&=~film_receiver_segment;
        }
        clear_fibre_pdf(slot);
        uint transparent=path_pixels[column_address(PathColumn.TransparentCount,slot)];
        if(transparent<path_settings.limits.z && !all(isfinite(next))) { invalidate_continuation(slot); return; }
        bool live=null_continues(next,transparent) || (deferred_spectrum() && transparent<path_settings.limits.z && any(prefix_weight(slot)>float3(0.)));
        path_pixels[column_address(PathColumn.TransparentCount,slot)]=transparent+1u;
        store_vector(PathColumn.ThroughputR,slot,next);
        let ray=transparent_ray(h,direction,hit.t,asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]),true);
        store_vector(PathColumn.OriginX,slot,ray.Origin);
        path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(ray.TMax);
        let at=column_address(PathColumn.RayEvent,slot);
        path_pixels[at]=sample.event | (last_scatter_event(path_pixels[at])<<ray_event_shift);
        route_after_surface(slot,live,true);
        return;
    }
    if (!exit_surface) {
        publish_first_outputs(slot,direction,lobe_sample);
    }
    bool live=bounce<path_settings.bounces.x && (mask&sample.event)!=0u &&
        path_event_hemisphere(c,sample.event,sample.direction,geometric,h.s.geometric);
    if(live && !all(isfinite(next))) { invalidate_continuation(slot); return; }
    live=live && (any(next>float3(0.)) || (deferred_spectrum() && any(prefix_weight(slot)>float3(0.))));
    if(live) live=survive_surface_scatter(slot,bounce,h.s.geometric,sample.direction,sampler,next);
    if (!live) { route_after_surface(slot,false,false); return; }
    store_scatter_depths(slot,depths,sample.event);
    path_pixels[column_address(PathColumn.LightGroups,slot)]=groups;
    path_pixels[column_address(PathColumn.PreviousPdf,slot)]=asuint(sample.pdf);
    path_pixels[column_address(PathColumn.RayEvent,slot)]=sample.event | (replay_lamps ? lamp_replay_event : 0u);
    path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(REG_FP32_MAX);
    store_vector(PathColumn.LastWorldX,slot,world);
    store_vector(PathColumn.ThroughputR,slot,next);
    store_vector(PathColumn.DirectionX,slot,sample.direction);
    store_vector(PathColumn.OriginX,slot,path_origin(h,world,error,sample.direction));
    route_after_surface(slot,true,crossed);
}

void shade_opaque<P:IProgram>(uint3 dispatch_id) {
    bool resumed_lit=path_settings.propagation.z==PATH_MARKER_RESUME_LIT;
    bool exit_surface=path_settings.propagation.z==PATH_MARKER_WALK_EXIT;
    let slots=path_settings.propagation.z==PATH_MARKER_WALK_EXIT ? PathColumn.WalkExitSlots : PathColumn.SurfaceSlots;
    uint slot=path_pixels[column_address(slots,dispatch_id.x)];
#ifdef VORK_PANE_CONNECTION
    path_pixels[pane_record(slot)+17u]=0u;
#endif
    restore_wavelength(slot);

    uint2 pixel;
    var sampler=slot_sampler(slot,pixel);
    sampler.vertex=path_settings.matte.w;
    path_camera_pixel = pixel;
    if (path_settings.pool.y>1u) path_environment_plane = sample_plane(slot);
    set_material_texture_sample_count(PathShadows<Unspecialized,P>.sample_count());
    let hit=load_hit(slot);
    float3 geometric; bool entering; float weight; HitSurface h;
    var direction = load_vector(PathColumn.DirectionX,slot);
    // A spatial exit reconstructs the outward normal from the first lobe.
    // A local walk keeps the lobe chosen at this same entry point.
    float lobe_sample=exit_surface && path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]==0u ? 0. :
        path_scatter(sampler).w;
    let rgb = path_closure<Unspecialized,P,true>(hit,direction,lobe_sample,0u,geometric,entering,weight,h);
    let index_in_exposure=sampler.index;
    uint bounce=path_progress(slot);
    uint published=bounce==0u ? connection_first_vertex : 0u;
    if (!resumed_lit && !exit_surface && rejected_cutout(rgb.value,sampler)) {
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        store_vector(PathColumn.TermR,slot,float3(0.));
        uint transparent=path_pixels[column_address(PathColumn.TransparentCount,slot)];
        if (transparent>=path_settings.limits.z) { route_after_surface(slot,false,false); return; }
        path_pixels[column_address(PathColumn.TransparentCount,slot)]=transparent+1u;
        if(has_media() && has_catcher_film() && !catcher_pass() && camera_segment(slot) &&
            (objects[hit.object].metadata.y&REG_OBJECT_CATCHER)==0u)
            path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_camera_null;
        if (!rgb.value.geometry_thin_walled && rgb.value.transmission_weight>0.) clear_fibre_pdf(slot);
        let ray=transparent_ray(h,direction,hit.t,asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]),false);
        store_vector(PathColumn.OriginX,slot,ray.Origin);
        path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(ray.TMax);
        route_after_surface(slot,true,false); return;
    }
    uint index=tracks_optics() ? path_pixels[column_address(PathColumn.Interface,slot)] : 0u;
    let at=index!=0u ? interface_at(index) : 0u;
    let decision=BoundaryDecision.read(index);
    if (decision.samples_wavelength ||
        (rgb.value.transmission_weight>0. && rgb.value.transmission_dispersion_scale>0.))
        enter_dispersive_interface(slot);
    let sampled=resumed_lit ? lit_closures[slot] : prepare_for_wavelength(rgb);
    if(resumed_lit) {
        h.s.closure=sampled.value;
        weight=1.;
    }
    var c=final_path_closure<Unspecialized>(sampled.value);
    // Camera samples already integrate the varying normals of a solid interface.
    // Broadening only its entry scatters rays into internal angles from which
    // the authored exit cannot transmit. Keep both sides on the same BSDF.
    let solid_transmission = !c.geometry_thin_walled && c.base_metalness < 1. && c.transmission_weight > 0.;
    let straight_sheet = c.geometry_thin_walled && c.transmission_weight > 0. && c.specular_roughness == 0.;
    if ((path_settings.sampling.z & PATH_SPECULAR_AA) != 0u && bounce == 0u && !exit_surface && !h.s.is_hair &&
#ifdef VORK_PHOTON_CAUSTICS
        !photon_pass() &&
#endif
        !solid_transmission && !straight_sheet) {
        // A three-quarter-pixel box scales unit-box normal variance by 0.75².
        // Use a floor so camera supersampling alone integrates
        // resolved lobes. Preserve straight-through transmission.
        let variance = (dot(h.k.normal_dx,h.k.normal_dx) + dot(h.k.normal_dy,h.k.normal_dy)) * (0.75 * 0.75 / 12.);
        let alpha = specular_alpha(c.specular_roughness);
        if (variance > alpha*alpha)
            c.specular_roughness = sqrt(sqrt(min(variance, 1.)));
    }
#ifdef VORK_NO_FILM
    c.thin_film_weight=0.;
#endif
#ifdef VORK_BASE_SURFACE
    c.coat_weight=0.; c.fuzz_weight=0.; c.transmission_weight=0.; c.subsurface_weight=0.;
#endif
    let incident=OutgoingSegment(at,0.).medium();
    let incident_ior=incident.ior;
    let solid=decision.change!=PreparedBoundary.None;
    let transmitted_ior=solid ? read_segment(at+segment_words()).ior : dielectric_material_ior(c,incident,vork_path_wavelength);
    c=dielectric_interface(c,incident_ior,solid ? asfloat(path_pixels[at+2u*segment_words()]) : c.specular_ior,transmitted_ior/incident_ior);
    let world = h.v.world;
    if (!exit_surface && (path_settings.sampling.w&PATH_OUTPUT_HOLDOUT)!=0u &&
        (objects[hit.object].metadata.y&REG_OBJECT_HOLDOUT)!=0u) {
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        if(!catcher_pass() && camera_segment(slot)) path_pixels[column_address(PathColumn.FilmFlags,slot)]|=1u<<uint(FilmBit.Holdout);
        publish_first_outputs(slot,direction,lobe_sample);
        store_vector(PathColumn.TermR,slot,float3(0.));
        route_after_surface(slot,false,false);
        return;
    }
    let camera_receiver=has_media() && has_catcher_film() && !resumed_lit && !exit_surface &&
        camera_segment(slot) &&
        (objects[hit.object].metadata.y&(REG_OBJECT_CATCHER|REG_OBJECT_HOLDOUT))==REG_OBJECT_CATCHER;
    float3 prefix=0.;
    if(camera_receiver) {
        if(!catcher_pass() && frame.flags.z>0.) {
            float3 transmitted;
            for(uint k=0u;k<3u;++k) transmitted[k]=asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]);
            path_pixels[column_address(PathColumn.ForegroundCoverage,slot)]=asuint(1.-dot(transmitted,float3(1./3.)));
        }
        prefix=load_vector(PathColumn.RadianceR,slot);
        if(!catcher_pass()) store_catcher_foreground(pixel,prefix);
        store_vector(PathColumn.RadianceR,slot,float3(0.));
        path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_receiver_segment;
    }
    let incoming = load_vector(PathColumn.ThroughputR,slot);
    var throughput = exit_surface ? incoming : incoming * weight;


    uint dropped = 0u;
    let limits=scene_clamp_limits();
    let base_limit=bounce==0u ? limits.x : limits.y;
    let limit=base_limit>0. ? base_limit*asfloat(path_pixels[survival_word(slot)]) : base_limit;
    float connection_limit=limit;
    if (!exit_surface && !resumed_lit && h.s.lobes>1u && h.s.picked_leaf>=0 && h.s.picked_weight>0. && limit>0.)
        connection_limit=limit*h.s.weight/h.s.picked_weight; // compensated / physical = 1/p
    path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]=asuint(connection_limit);
    float3 emitted=float3(0.);
    uint material=material_record(hit.object);
    uint flags=material_records[material].tag.z;
    if (!resumed_lit && !exit_surface && (flags & REG_FLAG_DARK_SOURCE)==0u && material_covers_side<Unspecialized>(h.v,h.entering)) {
        uint tag=material_records[material_record(hit.object)].tag.x;
        float4 emission;
        if ((flags & REG_FLAG_CONSTANT_PROGRAM_EMISSION)!=0u) emitted=constant_radiance(material);
#if defined(VORK_PROGRAM_TRACE) || defined(VORK_NATIVE_CURVES)
        else if(
#ifdef VORK_PROGRAM_TRACE
            hit.field || (hit.barycentrics.x<0. && h.s.lobes>1u)
#else
            hit.barycentrics.x == -2. && h.s.lobes>1u
#endif
        )
            emitted=path_spectrum(emitter_mesh_radiance<Unspecialized,P>(h),true);
#endif
        // Reuse the closure at the original shading point for single-lobe meshes.
        // Procedural fields use the indexed-lobe emission callable.
        else if (!hit.field && h.s.lobes<=1u)
            emitted=path_spectrum(emitter_mesh_first_lobe<Unspecialized>(h),true);
        else if (P.mesh_request(tag,hit.field ? ~0u : h.k.triangle_id.x,
                hit.field ? field_record(slot) : hit.primitive,hit.object,
                #ifndef VORK_NO_PROCEDURAL_HITS
                hit.barycentrics.x==-1. ? mul(hit.world_to_object,float4(hit.gaussian_point,1.)) :
#endif
                hit.barycentrics.x<0. ? h.v.rest : float3(hit.barycentrics,0.),direction,
                float2(2.)/float2(path_image_size()),(float3x3)hit.world_to_object,true,emission))
            emitted=path_spectrum(emission.xyz,true);
        else emitted=path_spectrum(emitter_mesh_radiance<Unspecialized,NoPrograms>(h),true);
    }
#ifdef VORK_PHOTON_CAUSTICS
    let view=-direction;
    let flags_at=column_address(PathColumn.FilmFlags,slot);
    let chain=path_pixels[flags_at]&(photon_receiver_chain|photon_glass_chain);
    if(!photon_pass() && chain==photon_glass_chain && path_pixels[column_address(PathColumn.RayEvent,slot)]==REG_RAY_TRANSMISSION && !hit.field && (flags&REG_FLAG_CONSTANT_PROGRAM_EMISSION)!=0u
        && path_words[mesh_emitters()]>0u && path_words[mesh_emitters()+3u+hit.instance]!=~0u && path_emitter_weights[1]>0.) emitted=0.;
    if(photon_pass()) {
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        store_vector(PathColumn.TermR,slot,float3(0.));
        if(photon_matte(c) && bounce>0u && dot(h.s.geometric,view)>0.) {
            let deferred=deferred_spectrum();
            let wavelength=deferred ? -prefix_wavelength(slot) : vork_path_wavelength;
            let spectral_flux=deferred ? prefix_weight(slot).x*weight : throughput.x;
            photon_deposit(slot,hit.object,world,throughput,view,
                path_depths(slot).w,path_depths(slot).z,wavelength,spectral_flux);
        }
        // Only solid, smooth transmission is owned by this first partition.
        // Keep the original lobe draw and its reciprocal selection probability.
        bool dielectric=photon_dielectric(solid,c);
        TransportPreparation light_prepared;
        let light_sampler=surface_sampler(uint2(slot,0x34a19u),index_in_exposure);
        let scatter=sample_surface_event(c,view,path_scatter(light_sampler).xyz,h.s.geometric,geometric,light_prepared);
        // Straight-through visibility already accounts for a null interface.
        // The eye partition also drops ownership on encountering one.
        // Smooth base reflection uses the shared GGX sampler, including at total
        // internal reflection. Its density is finite even at authored roughness zero.
        let transmitted=scatter.event==REG_RAY_TRANSMISSION && scatter.pdf==0.;
        let internally_reflected=bounce>0u && scatter.event==REG_RAY_SPECULAR;
        if(!dielectric || transport_null_event(c,incident_ior,scatter,material,incident.object) ||
            (!transmitted && !internally_reflected) || !any(scatter.weight>0.) || bounce>=path_settings.bounces.x) {
            route_after_surface(slot,false,false);return;
        }

        let wo=scatter.direction;
        let shade=light_prepared.interface_normal;
        let geom=dot(geometric,view)>=0. ? geometric : -geometric;
        let wi_geom=dot(view,geom);
        let wo_geom=dot(wo,geom);
        let wi_shade=dot(view,shade);
        let wo_shade=dot(wo,shade);
        if(wi_geom*wi_shade<=0. || wo_geom*wo_shade<=0.) {route_after_surface(slot,false,false);return;}
        let eta=scatter.event==REG_RAY_TRANSMISSION ? transmitted_ior/incident_ior : 1.;
        let adjoint=eta*eta*abs((wi_shade*wo_geom)/(wo_shade*wi_geom));
        let next=throughput*scatter.weight*adjoint;
        if(deferred_spectrum()) {
            let face=dot(h.s.geometric,view)>0. ? h.s.geometric : geometric;
            scale_prefix(slot,weight*adjoint*spectral_surface_weight(slot,c,view,h.s.geometric,face,scatter));
        }
        store_vector(PathColumn.ThroughputR,slot,next);
        store_vector(PathColumn.DirectionX,slot,wo);
        store_vector(PathColumn.OriginX,slot,path_origin(h,world,surface_position_error(hit.object,world),wo));
        path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(REG_FP32_MAX);
        path_pixels[column_address(PathColumn.RayEvent,slot)]=scatter.event;
        store_scatter_depths(slot,path_depths(slot),scatter.event);
        route_after_surface(slot,any(next>0.) || (deferred_spectrum() && any(prefix_weight(slot)>0.)),
            scatter.event==REG_RAY_TRANSMISSION);
        return;
    }
    if(photon_matte(c) && dot(h.s.geometric,view)>0.) {
        // The normalized density estimate represents a population of light paths.
        let value=photon_gather(slot,hit.object,world,geometric,c,view,h.s.geometric,throughput,weight);
        store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+value);
    }
#endif
    if(any(emitted!=float3(0.))) {
        let mis=emitter_hit_mis(slot,hit,world,geometric);
        let contribution=incoming*emitted*mis;
        if (arrival_sensor()) {
            store_camera_vector(slot,CameraPlane.Emission,contribution);
            store_camera_value(slot,CameraPlane.EmissionLength,camera_value(slot,CameraPlane.OpticalLength));
            path_pixels[camera_word(slot,CameraPlane.EmissionBounce)]=1u+bounce;
        } else {
            let response=vork_path_wavelength>0. ? spectral_factors(4u) : float3(1.);
            store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+clamp_sample(contribution*response,emitter_hit_limit(bounce,contribution_limits(slot)),dropped));
        }
    }
    record_light_drops(slot,dropped);
    // Opacity and emission are resolved. A closure proved unable to scatter
    // has no light connections or continuation, irrespective of its inputs.
    if (!exit_surface && (flags&REG_FLAG_NO_SURFACE_SCATTER)!=0u) {
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        store_vector(PathColumn.TermR,slot,throughput);
        publish_first_outputs(slot,direction,lobe_sample);
        route_after_surface(slot,false,false);
        return;
    }
    if (!resumed_lit && !exit_surface && (flags&REG_FLAG_LIT_HOOK)!=0u) {
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        publish_first_outputs(slot,direction,lobe_sample);
        // Keep the incoming ray until the hook consumes the shadow answers.
        // Its direct terms belong to the receiver, not the accumulated picture.
        store_vector(PathColumn.TermR,slot,float3(0.));
        if(arrival_sensor()) path_pixels[column_address(PathColumn.FilmFlags,slot)]|=1u<<uint(FilmBit.PendingLitArrival);
        append_boundary(PATH_QUEUE_LIT_RECEIVER,PathColumn.BoundarySlots,slot);
        return;
    }
    if (!exit_surface && h.s.is_hair) {
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
        store_vector(PathColumn.TermR,slot,throughput);
        publish_first_outputs(slot,direction,lobe_sample);
        RgbFibre rgb={h.s.hair0,h.s.hair1};
        if(deferred_spectrum()) scale_prefix(slot,weight);
        queue_hair(slot,h,prepare_for_wavelength(rgb));
        return;
    }
    // Hair already has its own queue, and a subsurface exit scatters as diffuse.
    // Keep the strand-exit ray query out of every Surface scatter variant.
    h.s.is_hair=false;
    scatter_surface(slot,hit,h,direction,geometric,entering,lobe_sample,c,
        sampler,index_in_exposure,bounce,flags,published,incident_ior,incident.object,transmitted_ior,
        connection_limit,incoming,throughput,camera_receiver,prefix,weight);
}

void write_camera_surface<P:IProgram>(uint slot,HitSurface h,float3 direction,float weight,bool holdout,bool catcher) {
#ifndef VORK_TRIANGLE_GUIDES
    write_camera_depth(slot,h.v.world);
    if ((path_settings.sampling.w&PATH_OUTPUT_IDS)!=0u) field_ids[path_camera_pixel]=uint(objects[h.v.object].opacity.y);
    if ((path_settings.sampling.w&PATH_OUTPUT_NORMALS)!=0u) field_normals[path_camera_pixel]=float4(h.s.closure.geometry_normal,0.);
#endif
    if (!nominal_controls() && path_settings.environment.w!=0u && !holdout) {
        float4 albedo=0.,normal=0.;
        if(!catcher) first_hit_guides<Unspecialized,P>(h,direction,weight,albedo,normal);
        albedo.w=max(albedo.w,asfloat(path_pixels[optional_word(slot,PATH_GUIDE_COVERAGE)]));
        store_sample_guides(slot,albedo,normal.xyz);
    }
}

// Drain before a walk or another closest-hit stage can replace the hit columns.
void first_hit_outputs<P:IProgram,Coverage:IProgram,let medium:bool>(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.OutputSlots,dispatch_id.x)];
    uint width=path_image_size().x;
    restore_wavelength(slot);
    uint2 xy=slot_pixel(slot);
    uint address=xy.y*width+xy.x;
    path_camera_pixel=uint2(address%width,address/width);
    set_material_texture_sample_count(PathShadows<Unspecialized,P>.sample_count());
    let direction=load_vector(PathColumn.OutputDirX,slot);
    let output_offset=path_settings.pool.y>1u ? (PATH_BATCH_AOV_OFFSET | output_address(sample_plane(slot),address,1u)) : 1u+address*path_settings.environment.z;
    let film=path_pixels[column_address(PathColumn.FilmFlags,slot)];
    let pending=medium && (film&film_pending_camera_data)!=0u;
#ifdef VORK_OPAQUE_FIRST_OUTPUTS
    let walk_coverage=false;
#else
    let walk_coverage=true;
#endif
    var hit=load_hit(slot);
    var lobe=asfloat(path_pixels[column_address(PathColumn.OutputLobe,slot)]);
    var sampler=work_surface_sampler(slot);
    var remaining=lobe;
    float3 origin=float3(0.), throughput=float3(1.);
    uint event=film>>film_pending_ray_event_shift,transparent=0u;
    PathOccupancy<sparse_path_boundaries> state={};
    if(pending) {
        path_pixels[column_address(PathColumn.FilmFlags,slot)]&=~(film_pending_camera_data|0xff000000u);
    }
#ifdef VORK_TRIANGLE_GUIDES
    static const bool camera_fields=false;
    let camera_aovs=false;
#else
    static const bool camera_fields=true;
    let camera_aovs=path_settings.environment.z!=0u;
#endif
    let camera_optics=tracks_optics();
    if(pending && walk_coverage) {
        if(camera_optics) {
            state.spill=interior_first_node(slot+path_settings.propagation.y);
            state.limit=interior_row();
            let source_state=occupancy(slot);
            for(uint i=0u;i<source_state.count;i++) {
                let entry=source_state.entry(i);
                if(!state.append(entry)) { boundary_overflow(state,entry.boundary.object); state.clear(); return; }
            }
            origin=read_term(slot,REG_PATH_MEDIUM_CAMERA_ORIGIN_TERM);
        }
        throughput=read_term(slot,REG_PATH_MEDIUM_CAMERA_WEIGHT_TERM);
        transparent=path_pixels[column_address(PathColumn.TransparentCount,slot)];
    }
    let g=PathGeometry(path_words,path_hit_buffers);
    bool output=!pending || !walk_coverage;
    bool prepared=false;
    PathBoundary incident=path_air(),transmitted=incident;
    var change=PreparedBoundary.None;
    // A transparent leg can evaluate once for contact and once prepared.
    // The terminal leg may additionally revisit its hit to write AOVs.
    let depth=path_settings.limits.z-min(transparent,path_settings.limits.z);
    let phases=depth>(0xffffffffu-3u)/2u ? 0xffffffffu : 2u*depth+3u;
    // This loop holds every callable site of the stage, so its counter
    // advances at its test, not in the continue block (loop_bound.slang).
    uint visits=0u;
    while((!pending || hit.t>=0.) && !loop_exhausted(visits,phases,REG_LOOP_SITE_PENDING_CAMERA)) {
        visits++;
        let flags=objects[hit.object].metadata.y;
        let holdout=(flags&REG_OBJECT_HOLDOUT)!=0u;
        let catcher=(flags&REG_OBJECT_CATCHER)!=0u && !holdout && (pending || !has_media() || (film&film_receiver_segment)!=0u);
        bool aovs=!nominal_controls() && !holdout && camera_aovs && (pending || (film&film_scattered_camera)==0u);
        let scatter=path_scatter(sampler);
        if(pending) lobe=scatter.w;
        material_output_offset=output && aovs ? output_offset : 0u;
        float3 geometric; bool entering; float weight; HitSurface h;
        let rgb=path_closure<Unspecialized,P>(hit,direction,lobe,0u,geometric,entering,weight,h);
        if(!output) {
            bool straight=false;
            RayDesc ray;
            bool needs_boundary=camera_optics && !prepared;
            if(needs_boundary) {
                // Compute the submerged continuation before the contact walk. The
                // full material result need not survive a contact material call.
                ray=transparent_ray(h,direction,hit.t,remaining,true);
                let crossing=prepare_evaluated_crossing<Coverage,true>(g,hit,origin,direction,event,Lobe(LOBE_PICK,lobe),state,incident,transmitted,change,h);
                if(crossing==CrossingResult.Exhausted) break;
                throughput*=boundary_attenuation(incident,hit.t);
                if(crossing==CrossingResult.Surface) {prepared=true;continue;}
                if(crossing==CrossingResult.Matched)
                    ray=transparent_ray(h,direction,hit.t,remaining,false);
            } else {
                let incident_ior=boundary_ior(incident);
                let incident_owner=boundary_medium_owner(incident);
                var c=prepare_for_wavelength(rgb).value;
                c=boundary_closure(final_path_closure<Unspecialized>(c),incident,transmitted,change!=PreparedBoundary.None);
                let cutout=rejected_cutout(c,sampler);
                if(!cutout && !h.s.is_hair && (material_records[material_record(hit.object)].tag.z&REG_FLAG_LIT_HOOK)==0u
                    && ((path_settings.sampling.w&PATH_OUTPUT_HOLDOUT)==0u || (objects[hit.object].metadata.y&REG_OBJECT_HOLDOUT)==0u)
                    && transport_null_boundary(c,incident_ior,material_record(h.v.object),incident_owner)) {
                    let view=-direction;
                    let face=dot(h.s.geometric,view)>0. ? h.s.geometric : geometric;
                    let proposal=transport_prepare<Unspecialized>(c,view,true,h.s.geometric,face);
                    bool continuous;
                    let sample=transport_sample<true>(c,view,scatter.xyz,proposal,continuous);
                    straight=sample.event==REG_RAY_TRANSMISSION;
                    if(straight) {
                        throughput=(throughput*weight)*sample.weight;
                        if(!null_continues(throughput,transparent)) break;
                    }
                }
                if(!cutout && !straight) {
                    output=true;
                    if(aovs) continue;
                } else {
                    finish_crossing(state,change,straight);
                    ray=transparent_ray(h,direction,hit.t,remaining,straight);
                }
            }
            if(!output) {
                prepared=false;
                origin=ray.Origin;
                remaining=ray.TMax;
                if(transparent++>=path_settings.limits.z || remaining<=0.) break;
                if(straight) event=REG_RAY_TRANSMISSION;
                sampler.vertex++;
                uint2 source=uint2(~0u);
                if(!hit.field && hit.barycentrics.x<0.) {
                    source=gaussian_launch_source(g,hit.instance,hit.primitive,hit.object);
                }
                let light_source=clip_to_camera_emitter(true,ray);
                hit=staged_closest_hit<Coverage,camera_fields>(slot,event,ray,source);
                if(light_source!=~0u && hit.t<0. && !hit.field) {
                    write_camera_depth(slot,ray.Origin+ray.Direction*ray.TMax);
                    break;
                }
                continue;
            }
        }
        if(!pending && has_catcher_film()) {
            path_pixels[column_address(PathColumn.FirstAccepted,slot)]=holdout ? 3u : (catcher ? 2u : 1u);
            if(catcher) {
                uint offset=0u,count=WaveActiveCountBits(true);
                if(WaveIsFirstLane()) InterlockedAdd(path_pixels[PATH_CATCHER_DISPATCH],count,offset);
                path_pixels[column_address(PathColumn.CatcherSlots,WaveReadLaneFirst(offset)+queue_lane_offset())]=slot;
            }
        }
        if(pending || (film&film_scattered_camera)==0u)
            write_camera_surface<P>(slot,h,direction,weight,holdout,catcher);
        break;
    }
    state.clear();
}

// Fold the full-scene sample and its catcher-only reference into separate sums.
void resolve_catcher_film(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.FinishSlots,dispatch_id.x)];
    uint2 size=path_image_size();
    uint2 position=slot_pixel(slot);
    uint pixel=position.y*size.x+position.x;
    uint2 xy=uint2(pixel%size.x,pixel/size.x);
    uint first=path_pixels[column_address(PathColumn.FirstAccepted,slot)];
    bool reference=catcher_pass();
    let flags=path_pixels[column_address(PathColumn.FilmFlags,slot)];
    bool invalid=(flags&film_invalid)!=0u;
    bool stalled=has_authored_flight && (flags&film_stalled)!=0u;
    float4 value=path_output[xy];
    if(first==2u && !reference) {
        // These first-hit inputs are dead after the full path. Keep its result
        // until the reference finishes so either half can invalidate the pair.
        store_vector(PathColumn.OutputDirX,slot,value.rgb);
        path_pixels[column_address(PathColumn.OutputLobe,slot)]=uint(invalid || !all(isfinite(value)))|(uint(stalled)<<1u);
        path_output[xy]=0.;
        return;
    }
    float4 lit=0., baseline=0., background=float4(0.,0.,0.,1.);
    if(reference) {
        let prior=path_pixels[column_address(PathColumn.OutputLobe,slot)];
        invalid=invalid || (has_authored_flight ? (prior&1u)!=0u : prior!=0u) || !all(isfinite(value));
        if(has_authored_flight) stalled=stalled || (prior&2u)!=0u;
        lit=float4(film_radiance(slot,load_vector(PathColumn.OutputDirX,slot)),1.);
        baseline=float4(film_radiance(slot,value.rgb),1.);
        if(frame.flags.z==0.) background.rgb=load_vector(PathColumn.CatcherBackgroundR,slot);
        invalid=invalid || !all(isfinite(background)) || !all(isfinite(lit)) || !all(isfinite(baseline));
        value=float4(0.,0.,0.,float(frame.flags.z==0.));
        if(has_media()) {
            if(frame.flags.z>0.) value.w=asfloat(path_pixels[column_address(PathColumn.ForegroundCoverage,slot)]);
            value.rgb=catcher_foreground(xy);
        }
    } else if(first!=1u && (path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_scattered_camera)==0u) baseline.w=1.;
    if(!commit_film_sample(slot,xy,value,invalid,stalled)) {lit=0.;baseline=0.;background=0.;}
    path_output[xy]=value;
    if(uint(frame.temporal.x)>0u) {
        lit+=path_catcher[3u*pixel];
        baseline+=path_catcher[3u*pixel+1u];
        background+=path_catcher[3u*pixel+2u];
    }
    path_catcher[3u*pixel]=lit;
    path_catcher[3u*pixel+1u]=baseline;
    path_catcher[3u*pixel+2u]=background;
    float3 ratio=select(baseline.rgb!=float3(0.),lit.rgb/select(baseline.rgb!=float3(0.),baseline.rgb,float3(1.)),float3(1.));
    float3 result=lerp(float3(1.),ratio,lit.w/max(baseline.w,1.));
    for(uint c=0u;c<3u;++c) film_pixels[(path_settings.matte.x+c)*size.x*size.y+pixel]=asuint(result[c]);
}

float3 read_term(uint slot,uint term) {
    uint base=result_address(slot,term);
    return asfloat(uint3(path_pixels[base],path_pixels[base+1u],path_pixels[base+2u]));
}
// Keep visibility and the unattenuated response separate so shadow traversal
// sees the same unit input for every receiver, including dark lobes.
static uint lit_slot;
static uint lit_visibility_index;
static bool lit_queued;
void save_receiver_lighting(uint slot,SurfaceLighting input) {
    let at=open_lighting_address(slot);
    write_walk_vector(at+lit_receiver_color,input.color);
    write_walk_vector(at+lit_receiver_direct,input.direct);
    path_pixels[at+lit_receiver_visibility_count]=lit_visibility_index;
#ifdef VORK_PATH_LIT_DIRECTION
    write_walk_vector(at+lit_receiver_direction,input.direct_direction);
#endif
}
void resolve_receiver_lighting(uint slot,inout SurfaceLighting input) {
    let at=open_lighting_address(slot);
    float3 direct=0.;
    for(uint i=0u;i<path_pixels[at+lit_receiver_visibility_count];i++)
        direct+=walk_vector(at+lit_receiver_words+3u*i)*read_term(slot,i);
    input.color=walk_vector(at+lit_receiver_color)+direct;
    input.direct=walk_vector(at+lit_receiver_direct)+direct;
#ifdef VORK_PATH_LIT_DIRECTION
    input.direct_direction=walk_vector(at+lit_receiver_direction);
#endif
}
static float3 lit_geometric;
struct LitVisibility : IShadows {
#ifdef VORK_NATIVE_CURVES
    static float3 curve_origin(uint object,uint strand,float3 world,float3 error,float3 outward,float3 direction) {
        return curve_strand_origin(path_scene,PathGeometry(path_words,path_hit_buffers),object,strand,world,error,outward,direction);
    }
#endif
    static const bool probe_rays=true;
    static bool probe_visible(float3 world,float3 normal,float3 error,float3 probe) {return true;}
    static const bool subsurface=true;
    static float thickness(uint object,float3 world,float3 direction) {return subsurface_exit(path_scene,object,world,direction);}
    static uint sample_count() {return uint(frame.temporal.y);}
    static uint integration_count(uint index,out float3 normalization) {normalization=float3(1.);return 1u;}
    static float3 integration_sample(uint tap,inout uint index,inout float3 world) {return float3(1.);}
    override static void record_direct(float3 contribution) {
        if(lit_queued) write_walk_vector(open_lighting_address(lit_slot)+lit_receiver_words+3u*(lit_visibility_index-1u),contribution);
    }
    static float3 visibility_direction(float3 world,float3 normal,LightValues record,uint light,float3 direction,float distance,float3 error,uint index,uint count,bool fibre=false) {
        let flags=lights[light].shadow_offsets[REG_LIGHT_RAY_WORD];
        bool shadowed=(flags&REG_LIGHT_RAY_SHADOWED)!=0u;
        let segment=outgoing_segment(lit_slot,lit_geometric,direction,distance);
        lit_queued=false;
        if (!shadowed && !has_media() && segment.owner==0u && !has_authored_flight) return float3(1.);
        uint term=lit_visibility_index++;
        lit_queued=true;
        save_term(result_id(lit_slot,term),float3(0.));
        let origin=surface_ray_origin(world,error,normal,direction);
        let ray=surface_ray_connection(origin,world,direction,distance);
        let groups=(flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u ? ~0u : lights[light].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
        OpaqueConnection connection={origin,ray.xyz,ray.w,shadowed ? REG_RAY_SHADOW : 0u,groups,float3(1.),segment};
        queue_connection(lit_slot,term,connection,true);
        return float3(0.);
    }
};
// The mesh lit callable takes a hit identity plus the vertex values which
// its caller overrides. Ray, triangle and field records already survive Shadow.
void save_lit_point(uint slot,HitSurface h) {
    let at=open_lighting_address(slot);
    write_walk_vector(at+lit_receiver_normal,h.s.normal);
    path_pixels[at+lit_receiver_opacity]=asuint(h.s.closure.geometry_opacity);
    path_pixels[at+lit_receiver_front_facing]=uint(h.s.front_facing);
    write_walk_vector(at+lit_receiver_world,h.v.world);
    write_walk_vector(at+lit_receiver_rest,h.v.rest);
    write_walk_vector(at+lit_receiver_tangent,h.v.TANGENT.xyz);
}
HitSurface receiver_point<P:IProgram>(uint slot,DielectricHit hit,float3 direction,float2 pixel) {
    let at=open_lighting_address(slot);
    HitSurface h={};
#ifdef VORK_MESH_SURFACE_CALLS
    if(P.mesh_lit_call()) {
        h.v.object=hit.object;
        h.v.world=walk_vector(at+lit_receiver_world);
        h.v.rest=walk_vector(at+lit_receiver_rest);
        h.v.TANGENT.xyz=walk_vector(at+lit_receiver_tangent);
        h.k.incoming=-direction;
        h.k.triangle_id=hit.field ? uint2(~0u) : uint2(hit.instance,hit.primitive);
        h.k.bary_pixel=float4(hit.field ? float2(0.) : hit.barycentrics,pixel);
        if(!hit.field && hit.barycentrics.x<0.) {
            let geometry=PathGeometry(path_words,path_hit_buffers);
            let kind=hit_geometry_kind(geometry,instance_hit_record(geometry,hit.instance));
            h.k.triangle_id.x=callable_instance(hit.instance,kind);
            h.k.bary_pixel.xy=kind==REG_HIT_KIND_CURVE ? float2(hit.barycentrics.y,0.) : float2(0.);
        }
        h.k.normal_matrix=hit.field ? float3x3(hit.field_hit.local,hit.field_hit.normal,hit.field_hit.shading_normal) : (float3x3)hit.world_to_object;
    } else
#endif
    {
        h=dielectric_point<P,PathGeometry>(PathGeometry(path_words,path_hit_buffers),hit,direction,pixel);
        h.s.geometric=surface_geometric(h.v,h.entering);
    }
    h.s.normal=walk_vector(at+lit_receiver_normal);
    h.s.closure.geometry_opacity=asfloat(path_pixels[at+lit_receiver_opacity]);
    h.s.front_facing=path_pixels[at+lit_receiver_front_facing]!=0u;
    return h;
}
// Lighting production: the one place a lit receiver's closure and lighting
// are evaluated. It records visibility requests for Shadow Trace and stores
// the receiver point and its unshadowed lighting for resolve_lit.
void record_lit<P:IProgram>(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.BoundarySlots,dispatch_id.x)];
    restore_wavelength(slot);
    path_camera_pixel=slot_pixel(slot);
    let object=path_pixels[column_address(PathColumn.HitObject,slot)];
    let flags=material_records[material_record(object)].tag.z;
    lit_slot=slot;
    lit_visibility_index=0u;
    let direction=load_vector(PathColumn.DirectionX,slot);
    set_material_texture_sample_count(PathShadows<Unspecialized,P>.sample_count());
    let hit=load_hit(slot);
    let pixel=2./float2(path_image_size());
    let h=dielectric_surface<Unspecialized,P,PathGeometry,false>(PathGeometry(path_words,path_hit_buffers),hit,direction,pixel,Lobe(0u,0.));
    save_lit_point(slot,h);
    // A hook that ignores RGB reads only the stored point.
    if((flags&REG_FLAG_LIT_IGNORES_RGB)!=0u) return;
    Surface first=h.s;
    let seed=pixel_hash(path_pixels[column_address(PathColumn.Rng,slot)]+path_settings.matte.w);
    let site=hit_site(h.v,h.k,h.face,uint2(seed,pixel_hash(seed)),slot_sample(slot),true);
    lit_geometric=h.s.geometric;
    save_receiver_lighting(slot,lit_input<Unspecialized,LitVisibility,P,true,false>(h.v,h.entering,h.k,h.s,site,first));
}
// The authored hook resolve reads only what record_lit stored and Shadow
// Trace resolved; it evaluates no closure or lighting of its own.
void resolve_lit<P:IProgram>(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.BoundarySlots,dispatch_id.x)];
    restore_wavelength(slot);
    path_camera_pixel=slot_pixel(slot);
    let object=path_pixels[column_address(PathColumn.HitObject,slot)];
    let flags=material_records[material_record(object)].tag.z;
    let direction=load_vector(PathColumn.DirectionX,slot);
    set_material_texture_sample_count(PathShadows<Unspecialized,P>.sample_count());
    let h=receiver_point<P>(slot,load_hit(slot),direction,2./float2(path_image_size()));
    Surface first=h.s;
    first.closure.emission_luminance=0.;
#ifdef VORK_LIT_DIRECTION
    SurfaceLighting input=SurfaceLighting(float3(0.),first.closure.geometry_opacity,float3(0.),float3(0.));
#else
    SurfaceLighting input=SurfaceLighting(float3(0.),first.closure.geometry_opacity,float3(0.));
#endif
    if((flags&REG_FLAG_LIT_IGNORES_RGB)==0u) resolve_receiver_lighting(slot,input);
    let result=P.apply_lit(h.v,first,h.k,input);
    RgbClosure rgb={surface_response<Unspecialized>(result).closure};
    // Both lit dispatch ABIs clear transmission. Lighting uses the wavelength at arrival.
    let sampled=prepare_for_wavelength(rgb);
    let response=sampled.value.emission_color*sampled.value.emission_luminance;
    let sensor=arrival_sensor() ? load_vector(PathColumn.TermR,slot) : (vork_path_wavelength>0. ? spectral_factors(4u) : float3(1.));
    uint dropped=0u;
    uint published=path_pixels[column_address(PathColumn.ConnectionMask,slot)];
    let limits=contribution_limits(slot);
    let limit=(published>>connection_first_vertex_shift)!=0u ? limits.x : limits.y;
    store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+
        clamp_sample(load_vector(PathColumn.ThroughputR,slot)*response*sensor,limit,dropped));
    record_light_drops(slot,dropped);
    if((flags&REG_FLAG_TERMINAL_LIT)==0u) {
        lit_closures[slot]=sampled;
        append_boundary(round_words+PATH_QUEUE_SURFACE,PathColumn.SurfaceSlots,slot);
    } else route_after_surface(slot,false,false);
}
float3 published_term(uint slot,uint term,uint mask) {
    if((mask&(1u<<term))==0u) return float3(0.);
    return read_term(slot,term);
}
float3 published_family<let First:uint,let Count:uint>(uint slot,uint published) {
    float3 value=published_term(slot,First,published);
    [ForceUnroll] for(uint k=1u;k<Count;++k) value+=published_term(slot,First+k,published);
    return value;
}
void weight_vertex_arrivals(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.SurfaceSlots,dispatch_id.x)];
    uint dropped=0u;
    uint published=path_pixels[column_address(PathColumn.ConnectionMask,slot)];
    let limit=(published>>connection_first_vertex_shift)!=0u ? scene_clamp_limits().x : scene_clamp_limits().y;
    if((published&surface_connection_mask)==0u && !arrival_sensor()) return;
    if (spectral_camera()) restore_wavelength(slot);
    if (arrival_sensor()) {
        uint saved=path_pixels[camera_word(slot,CameraPlane.EmissionBounce)];
        if (saved!=0u) {
            let emitted=camera_vector(slot,CameraPlane.Emission)*arrival(slot,camera_value(slot,CameraPlane.EmissionLength));
            let term=clamp_sample(emitted,emitter_hit_limit(saved-1u,scene_clamp_limits()),dropped);
            store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+term);
        }
        // Lit publishes no surface terms. Retain its sensor response in their
        // weight column until the material stage consumes the hook output.
        uint film=column_address(PathColumn.FilmFlags,slot);
        const uint pending=1u<<uint(FilmBit.PendingLitArrival);
        if((path_pixels[film]&pending)!=0u) {
            store_vector(PathColumn.TermR,slot,arrival(slot,camera_value(slot,CameraPlane.OpticalLength)));
            path_pixels[film]&=~pending;
        }
        uint terms=published&surface_connection_mask;
        while(terms!=0u) {
            uint term=uint(firstbitlow(terms));
            terms&=terms-1u;
            if(has_authored_flight && (published&(1u<<(term+surface_flight_bit_offset)))!=0u) continue;
            let v=read_term(slot,term);
            if (any(v!=float3(0.))) {
                let distance=term<REG_PATH_ENVIRONMENT_BASE ? camera_value(slot,uint(CameraPlane.LightLength)+term-REG_PATH_ANALYTIC_BASE)
                    : (term<REG_PATH_MESH_BASE ? REG_FP32_MAX : camera_value(slot,term<REG_PATH_FIELD_BASE ? CameraPlane.MeshLength : CameraPlane.FieldLength));
                save_term(result_id(slot,term),v*arrival(slot,distance));
            }
        }
    } else store_vector(PathColumn.TermR,slot,load_vector(PathColumn.TermR,slot)*film_response());
    record_light_drops(slot,dropped);
}
void resolve_vertex(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.SurfaceSlots,dispatch_id.x)];
    uint dropped=0u;
#ifdef VORK_PANE_CONNECTION
    let at=pane_record(slot);
    let requests=path_pixels[at+17u];
    if(requests!=0u) restore_wavelength(slot);
    if((requests&1u)!=0u && any(pane_transmittance(walk_vector(at),walk_vector(at+3u))>0.))
        path_pixels[column_address(PathColumn.FilmFlags,slot)]|=1u<<uint(FilmBit.PaneEntry);
    if((requests&2u)!=0u) {
        let value=walk_vector(at+12u)*pane_transmittance(walk_vector(at+6u),walk_vector(at+9u));
        let contribution=clamp_sample(value,asfloat(path_pixels[at+15u]),dropped)*asfloat(path_pixels[at+16u]);
        store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+contribution);
        record_light_drops(slot,dropped);
        dropped=0u;
    }
#endif
    uint published=path_pixels[column_address(PathColumn.ConnectionMask,slot)];
    if((published&surface_connection_mask)==0u && !arrival_sensor()) return;
    let limit=asfloat(path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]);
    var weight=load_vector(PathColumn.TermR,slot);
    float3 value=load_vector(PathColumn.RadianceR,slot);
    if ((published&connection_mask(REG_PATH_ANALYTIC_BASE,REG_PATH_ANALYTIC_TERMS))!=0u)
        value+=clamp_sample(weight*published_family<REG_PATH_ANALYTIC_BASE,REG_PATH_ANALYTIC_TERMS>(slot,published),limit,dropped)
            *asfloat(path_pixels[column_address(PathColumn.LampLikelihood,slot)]);
    if ((published&connection_mask(REG_PATH_ENVIRONMENT_BASE,REG_PATH_EVENT_TERMS))!=0u)
        value+=clamp_sample(weight*published_family<REG_PATH_ENVIRONMENT_BASE,REG_PATH_EVENT_TERMS>(slot,published),limit,dropped);
    if ((published&connection_mask(REG_PATH_MESH_BASE,REG_PATH_EVENT_TERMS))!=0u)
        value+=clamp_sample(weight*published_family<REG_PATH_MESH_BASE,REG_PATH_EVENT_TERMS>(slot,published),limit,dropped)
            *asfloat(path_pixels[column_address(PathColumn.MeshLikelihood,slot)]);
    if ((published&connection_mask(REG_PATH_FIELD_BASE,REG_PATH_EVENT_TERMS))!=0u)
        value+=clamp_sample(weight*published_family<REG_PATH_FIELD_BASE,REG_PATH_EVENT_TERMS>(slot,published),limit,dropped);
    store_vector(PathColumn.RadianceR,slot,value);
    record_light_drops(slot,dropped);
}
DielectricHit load_hit(uint slot) {
    DielectricHit hit = {};
    hit.instance = path_pixels[column_address(PathColumn.HitInstance,slot)];
    hit.object = path_pixels[column_address(PathColumn.HitObject,slot)];
    hit.primitive = path_pixels[column_address(PathColumn.HitPrimitive,slot)];
    hit.t = asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
    hit.barycentrics = asfloat(uint2(path_pixels[column_address(PathColumn.HitU,slot)],path_pixels[column_address(PathColumn.HitV,slot)]));
    if(hit.primitive!=~0u && hit.barycentrics.x<0.) hit.gaussian_point=load_vector(PathColumn.PointWorldX,slot);
    hit.world_to_object = (float3x4)object_normal(hit.object);
    if (hit.primitive == ~0u) {
        uint at=field_record(slot);
        hit.field=true;
        hit.field_hit.found=true;
        hit.field_hit.t=hit.t;
        hit.field_hit.local=walk_vector(PATH_FIELD_HIT_LOCAL(at));
        hit.field_hit.normal=walk_vector(at+PATH_FIELD_HIT_NORMAL);
        hit.field_hit.shading_normal=walk_vector(at+PATH_FIELD_HIT_SHADING_NORMAL);
    }
    return hit;
}
import path_boundary;

// Prepare boundary publishes one immutable pair per compact boundary-queue
// index, never per mutable path slot. Surface and its connections retain the
// pair until the round drains. Continuation edits the separate occupancy list.
uint interface_base() { return shadow_slots()+connection_term_count()*path_settings.propagation.y; }
uint segment_words() { return REG_PATH_SEGMENT_WORDS+uint((frame.medium.w&2u)!=0u); }
uint interface_at(uint index) { return interface_base()+(index-1u)*(2u*segment_words()+2u); }
// The interface record has two exclusive owners (REG_PATH_INTERFACE_WORDS).
// Without boundary queues, lamp replay keeps its receiver state in the
// record's first REG_PATH_LAMP_REPLAY_PLANES planes, indexed by path slot,
// from Surface to the continuation's closest hit. LampReplayPlane is
// generated from the registry's LAMP_REPLAY_PLANES, the list the host sizes.
uint lamp_replay_word(uint slot,LampReplayPlane plane) {
    return interface_base()+uint(plane)*path_settings.propagation.y+slot;
}
// Shared lamp hits apply only to opaque reflection, so a refracted direction
// has no weight in the replayed proposal.
FamilyLobes replay_lamp_lobes(uint slot) {
    FamilyLobes lobes={};
    lobes.weights.y=asfloat(path_pixels[lamp_replay_word(slot,LampReplayPlane.SpecularWeight)]);
    if(lobes.weights.y>0.) {
        lobes.weights.x=asfloat(path_pixels[lamp_replay_word(slot,LampReplayPlane.DiffuseWeight)]);
        lobes.roughness=asfloat(path_pixels[lamp_replay_word(slot,LampReplayPlane.Roughness)]);
        lobes.reflected=asfloat(uint3(path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedX)],
            path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedY)],path_pixels[lamp_replay_word(slot,LampReplayPlane.ReflectedZ)]));
    }
    return lobes;
}
void write_segment(uint base,DielectricSegment s) {
    for(uint i=0;i<3;++i) path_pixels[base+i]=asuint(s.color[i]);
    path_pixels[base+3]=asuint(s.depth);
    path_pixels[base+4]=asuint(s.ior);
    path_pixels[base+5]=asuint(s.reference_ior);
    if((frame.medium.w&2u)!=0u) path_pixels[base+6]=s.object;
}
DielectricSegment read_segment(uint base) {
    return DielectricSegment(asfloat(uint3(path_pixels[base],path_pixels[base+1],path_pixels[base+2])),
        asfloat(path_pixels[base+3]),asfloat(path_pixels[base+4]),asfloat(path_pixels[base+5]),(frame.medium.w&2u)!=0u ? path_pixels[base+6] : ~0u);
}
void append_boundary(uint word,PathColumn column,uint slot) {
    uint first=0u, count=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(word, count, first);
    path_pixels[column_address(column,WaveReadLaneFirst(first)+queue_lane_offset())]=slot;
}
// The host admits only slots whose complete interior rows fit the binding.
// It passes the same row length it divided the binding by.
uint interior_row() {return path_settings.interiors.x;}
uint interior_first_node(uint slot) {return 1u+slot*interior_row();}
void store_occupancy(uint slot,PathOccupancy<sparse_path_boundaries> state) {
    path_pixels[column_address(PathColumn.OpticalCount,slot)]=state.count;
}
PathOccupancy<sparse_path_boundaries> occupancy(uint slot) {
    PathOccupancy<sparse_path_boundaries> state={};
    if(!tracks_optics()) return state;
    state.count=path_pixels[column_address(PathColumn.OpticalCount,slot)];
    state.spill=interior_first_node(slot);
    state.limit=interior_row();
    return state;
}
void camera_boundary<P:IProgram>(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.CameraBoundarySlots,dispatch_id.x)];
    restore_wavelength(slot);
    let g=PathGeometry(path_words,path_hit_buffers);
    uint2 pixel=slot_pixel(slot);
    let lobe=Lobe(LOBE_PICK,path_scatter(work_surface_sampler(slot)).w);
    let solid_count=g.word(path_settings.boundaries.w-1u);
    let stride=min(solid_count,REG_CAMERA_SOLID_BATCH)*PATH_CAMERA_CROSSING_WORDS;
    let crossings=CameraBufferedCrossings(path_blockers,dispatch_id.x*stride);
    let state=camera_occupancy<Unspecialized,P,PathGeometry,sparse_path_boundaries,CameraBufferedCrossings>(g,path_scene,
        load_vector(PathColumn.OriginX,slot),float3(1.,0.,0.),path_settings.boundaries.xw,float2(2.)/float2(path_image_size()),path_settings.implicit.x,path_settings.implicit.y,solid_count,crossings,lobe,interior_first_node(slot),interior_row());
    if (state.current().dispersion_scale>0.) enter_dispersive_interface(slot);
    store_occupancy(slot,state);
    path_pixels[column_address(PathColumn.CameraIor,slot)]=asuint(state.ior());
    enqueue(PathQueue.Closest,PathColumn.ClosestSlots,slot);
}
// Stored in the existing solid-interface word. A lone contact can change
// the optical owner only by adding or removing the last priority entry.
static const uint boundary_samples_wavelength=1u<<31u;
enum PreparedBoundary : uint { None, Contacts, EnterOwner, ExitOwner }
struct BoundaryDecision {
    PreparedBoundary change;
    bool samples_wavelength;

    static BoundaryDecision read(uint index) {
        let bits=index!=0u ? path_pixels[interface_at(index)+2u*segment_words()+1u] : 0u;
        return BoundaryDecision(PreparedBoundary(bits&~boundary_samples_wavelength),
                                (bits&boundary_samples_wavelength)!=0u);
    }
    void store(uint at) {
        path_pixels[at+2u*segment_words()+1u]=uint(change)|(samples_wavelength ? boundary_samples_wavelength : 0u);
    }
};
void route_after_surface(uint slot,bool live,bool crossed) {
    if(live && tracks_optics() && (path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u ||
        path_pixels[column_address(PathColumn.Interface,slot)]!=0u)) {
        path_pixels[column_address(PathColumn.Crossing,slot)]=uint(crossed);
        append_boundary(PATH_QUEUE_COMMIT,PathColumn.CommitSlots,slot);
    } else if(live) enqueue(PathQueue.Closest,PathColumn.ClosestSlots,slot);
    else enqueue(PathQueue.Finish,PathColumn.FinishSlots,slot);
}
void finish_crossing(inout PathOccupancy<sparse_path_boundaries> state,PreparedBoundary change,bool crossed) {
    if((change==PreparedBoundary.EnterOwner && !crossed) || (change==PreparedBoundary.ExitOwner && crossed)) state.pop();
    else if(change==PreparedBoundary.Contacts) {
        BoundaryEvent<sparse_path_boundaries> changes={};
        changes.finish(state,crossed);
    }
}
void commit_boundary(uint3 dispatch_id) {
    uint slot=path_pixels[column_address(PathColumn.CommitSlots,dispatch_id.x)];
    uint flags=path_pixels[column_address(PathColumn.Crossing,slot)];
    let index=path_pixels[column_address(PathColumn.Interface,slot)];
    if(index!=0u) {
        let change=BoundaryDecision.read(index).change;
        let crossed=(flags&1u)!=0u;
        var state=occupancy(slot);
        finish_crossing(state,change,crossed);
        store_occupancy(slot,state);
    }
    enqueue(PathQueue.Closest,PathColumn.ClosestSlots,slot);
}
// Single-lobe material with proven optical fields. Geometry and side are
// reconstructed with the same operations used by triangle_surface.
bool optical_crossing(DielectricHit hit) {
    return !hit.field && hit.barycentrics.x>=0. && (material_records[material_record(hit.object)].tag.z&REG_FLAG_CONSTANT_BOUNDARY)!=0u;
}
// An exterior crossing needs just its optical words. Contact coverage and
// matched interior surfaces require the full closure at the hit footprint.
HitSurface crossing_surface<P:IProgram>(PathGeometry g,DielectricHit hit,float3 direction,float2 pixel,Lobe lobe,bool full_material) {
    let record=material_records[material_record(hit.object)];
    if(full_material || !optical_crossing(hit))
        return dielectric_surface<Unspecialized,P,PathGeometry>(g,hit,direction,pixel,lobe);
    let tri=hit_triangle<PathGeometry>(g,hit.instance,hit.primitive,hit.object,hit.world_to_object);
    // Proven optical words need the hit and shadow offset, with no texture footprint.
    var h=triangle_point(tri,hit.primitive,hit.barycentrics,direction,float2(0.));
    h.s.geometric=surface_geometric(h.v,h.entering);
    if(!h.entering) h.face=-h.face;
    // Optical words followed by the two callable slots.
    let at=record.tag.w-2u-OPTICAL_WORDS;
#ifndef VORK_NO_GLTF_TINT
    h.s.closure.gltf_flags=record.tag.z&REG_FLAG_GLTF_DIELECTRIC_SPECULAR;
#endif
    h.s.closure.specular_ior=asfloat(material_words[at+OPTICAL_IOR]);
    h.s.closure.specular_weight=asfloat(material_words[at+OPTICAL_SPECULAR_WEIGHT]);
    h.s.closure.transmission_dispersion_scale=asfloat(material_words[at+OPTICAL_DISPERSION_SCALE]);
    h.s.closure.transmission_dispersion_abbe_number=asfloat(material_words[at+OPTICAL_DISPERSION_ABBE]);
    h.s.closure.transmission_color=asfloat(uint3(material_words[at+OPTICAL_TRANSMISSION_COLOR],material_words[at+OPTICAL_TRANSMISSION_COLOR+1u],material_words[at+OPTICAL_TRANSMISSION_COLOR+2u]));
    h.s.closure.transmission_depth=asfloat(material_words[at+OPTICAL_TRANSMISSION_DEPTH]);
    h.s.closure.geometry_thin_walled=false;
    h.s.closure.transmission_weight=1.; // Only the solid predicate consumes this field here.
    return h;
}
// With one contact, unchanged ownership transmits immediately. A changed
// owner is the top entry: hold it untagged until the BSDF accepts or pops it.
bool prepare_single_boundary(inout PathOccupancy<sparse_path_boundaries> state,
    PathBoundary boundary,bool entering,PathBoundary incident,out PathBoundary transmitted) {
    transmitted=incident;
    if(!entering && incident.object==boundary.object) {
        transmitted=state.count>1u ? state.at(state.count-2u) : path_air();
        return true;
    }
    let slot=state.find(boundary.object);
    if(entering && slot==state.count) {
        let inserted=state.insert_boundary<MaterialBoundaryPriority>(boundary);
        if(inserted==state.count) {boundary_overflow(state,boundary.object);return false;}
        if(inserted+1u==state.count) transmitted=state.current();
    } else if(!entering && slot<state.count) state.remove(slot);
    return true;
}
enum CrossingResult { Surface, Submerged, Matched, Exhausted }

bool matched_interior(uint object,HitSurface h,PathBoundary incident,PathBoundary transmitted) {
    // Both sides must have the same optical properties at every wavelength.
    // Keep the occupancy transaction even when the surface itself is invisible.
    if(incident.object==~0u || transmitted.object==~0u ||
        incident.ior!=transmitted.ior || incident.dispersion_scale!=transmitted.dispersion_scale ||
        (incident.dispersion_scale>0. && incident.dispersion_abbe!=transmitted.dispersion_abbe) ||
        incident.attenuation.depth!=transmitted.attenuation.depth ||
        (incident.attenuation.depth>0. && any(incident.attenuation.color!=transmitted.attenuation.color)) ||
        boundary_medium_owner(incident)!=~0u || boundary_medium_owner(transmitted)!=~0u) return false;
    let flags=material_records[material_record(object)].tag.z;
    if((flags&(REG_FLAG_DARK_SOURCE|REG_FLAG_LIT_HOOK))!=REG_FLAG_DARK_SOURCE ||
        (objects[object].metadata.y&(REG_OBJECT_CATCHER|REG_OBJECT_HOLDOUT))!=0u) return false;
    let c=h.s.closure;
    return !h.s.discarded && h.s.lobes<=1u && h.s.weight==1. && c.geometry_opacity==1. &&
        c.transmission_weight==1. && c.base_metalness==0. &&
        c.coat_weight==0. && c.fuzz_weight==0. && c.thin_film_weight==0. &&
        all(surface_transmission_tint(c)==float3(1.));
}
CrossingResult prepare_crossing<P:IProgram>(PathGeometry g,DielectricHit hit,float3 origin,float3 dir,uint event,Lobe lobe,
    inout PathOccupancy<sparse_path_boundaries> state,out PathBoundary incident,out PathBoundary transmitted,
    out PreparedBoundary change,out HitSurface h) {
    h={};
    return prepare_evaluated_crossing<P,false>(g,hit,origin,dir,event,lobe,state,incident,transmitted,change,h);
}
CrossingResult prepare_evaluated_crossing<P:IProgram,let full_surface:bool>(PathGeometry g,DielectricHit hit,float3 origin,float3 dir,uint event,Lobe lobe,
    inout PathOccupancy<sparse_path_boundaries> state,out PathBoundary incident,out PathBoundary transmitted,
    out PreparedBoundary change,inout HitSurface h) {
    let tables=path_settings.boundaries.xw;
    let pixel=float2(2.)/float2(path_image_size());
    uint identity=instance_solid<PathGeometry>(g,hit.instance,tables);
    change=PreparedBoundary.None;
    if(identity==0xffffffffu) {
        if(state.count>0u && g.word(path_settings.boundaries.w-2u)!=0u) {
            float3 face;
            reconcile_occupancy<PathGeometry,sparse_path_boundaries>(g,state,receiver_point(hit,dir,face),identity,tables);
        }
        incident=state.current();transmitted=incident;
        return CrossingResult.Surface;
    }
    if(!full_surface) h=crossing_surface<P>(g,hit,dir,pixel,lobe,state.count!=0u);
    if(state.count>0u && g.word(path_settings.boundaries.w-2u)!=0u)
        reconcile_occupancy<PathGeometry,sparse_path_boundaries>(g,state,h.v.world,identity,tables);
    incident=state.current();transmitted=incident;
    if(h.s.closure.geometry_thin_walled || h.s.closure.transmission_weight<=0.) return CrossingResult.Surface;
    let boundary=boundary_descriptor<Unspecialized,P,PathGeometry,true>(g,hit,dir,h,tables,pixel,true);
    let error=surface_position_error(hit.object,h.v.world);
    let changes=boundary_event<Unspecialized,P,PathGeometry,sparse_path_boundaries,true>(g,path_scene,origin,dir,hit,h.v.world,
        error,h.face,boundary,h.entering,state,tables,pixel,event,lobe);
    let single=changes.count==0u;
    if(changes.exhausted || (single && !prepare_single_boundary(state,boundary,h.entering,incident,transmitted))) {
        return CrossingResult.Exhausted;
    }
    change=single ? (h.entering ? PreparedBoundary.EnterOwner : PreparedBoundary.ExitOwner) : PreparedBoundary.Contacts;
    if(!single) transmitted=changes.owner(state);
    if(incident.object==transmitted.object && incident.medium==transmitted.medium) {
        if(!single) changes.finish(state,true);
        return CrossingResult.Submerged;
    }
    if(matched_interior(hit.object,h,incident,transmitted)) {
        finish_crossing(state,change,true);
        return CrossingResult.Matched;
    }
    return CrossingResult.Surface;
}
void prepare_boundary<P:IProgram>(uint3 dispatch_id) {
    uint id=dispatch_id.x;
    uint slot=path_pixels[column_address(PathColumn.BoundarySlots,id)];
    restore_wavelength(slot);
    uint width=path_image_size().x;
    uint2 pixel=slot_pixel(slot);
    path_camera_pixel=pixel;
    if (path_settings.pool.y>1u) path_environment_plane = sample_plane(slot);
    set_material_texture_sample_count(PathShadows<Unspecialized,P>.sample_count());
    let g=PathGeometry(path_words,path_hit_buffers);
    let hit=load_hit(slot);
    let origin=load_vector(PathColumn.OriginX,slot);
    let dir=load_vector(PathColumn.DirectionX,slot);
    var state=occupancy(slot);
    if(arrival_sensor()) advance_optics(slot,origin+dir*hit.t,state.ior());
    let lobe=Lobe(LOBE_PICK,path_scatter(work_surface_sampler(slot)).w);
    PathBoundary incident,transmitted; PreparedBoundary change; HitSurface h;
    let crossing=prepare_crossing<P>(g,hit,origin,dir,ray_permissions(slot),lobe,state,incident,transmitted,change,h);
    if(!has_media() || asfloat(path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)])>=0.)
        store_vector(PathColumn.ThroughputR,slot,load_vector(PathColumn.ThroughputR,slot)*attenuate_path_prefix(slot,incident,hit.t));
    if(crossing!=CrossingResult.Surface) {
        store_occupancy(slot,state);
        if(crossing==CrossingResult.Exhausted) { invalidate_continuation(slot); return; }
        uint transparent=path_pixels[column_address(PathColumn.TransparentCount,slot)];
        path_pixels[column_address(PathColumn.TransparentCount,slot)]=transparent+1u;
        let matched=crossing==CrossingResult.Matched;
        if(!matched) clear_fibre_pdf(slot);
        // A matched boundary follows the incoming ray across the actual facet.
        let ray=transparent_ray(h,dir,hit.t,asfloat(path_pixels[column_address(PathColumn.Maximum,slot)]),!matched);
        store_vector(PathColumn.OriginX,slot,ray.Origin);
        path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(ray.TMax);
        route_after_surface(slot,transparent<path_settings.limits.z,false);
        return;
    }
    store_occupancy(slot,state);
    // Prepare the optical segments at the eventual wavelength. Coverage in
    // surface shading decides whether the path actually enters spectral transport.
    let deferred=(frame.camera_program.z&32u)!=0u && vork_path_wavelength<=0. &&
        change!=PreparedBoundary.None && (incident.dispersion_scale>0. || transmitted.dispersion_scale>0.);
    if(deferred) vork_path_wavelength=prefix_wavelength(slot)*path_wavelength_scale;
    uint index=id+1u, at=interface_at(index);
    write_segment(at,path_segment(incident));
    write_segment(at+segment_words(),path_segment(transmitted));
    path_pixels[at+2u*segment_words()]=asuint(transmitted.reference_ior);
    BoundaryDecision(change,deferred).store(at);
    path_pixels[column_address(PathColumn.Interface,slot)]=index;
    publish_surface(slot,hit.object);
}

// Attenuate drains its indices before Shadow Trace fills the same list for Shadow Shade.
OutgoingSegment outgoing_segment(uint slot,float3 normal,float3 direction,float distance) {
    uint index=tracks_optics() ? path_pixels[column_address(PathColumn.Interface,slot)] : 0u;
    return OutgoingSegment(index==0u ? 0u : interface_at(index)+(dot(normal,direction)<0. ? segment_words() : 0u),distance);
}
void attenuate_connection(uint3 dispatch_id) {
    let index=path_pixels[shadow_slots()+dispatch_id.x];
    let record=connection_record(index);
    let segment=OutgoingSegment(path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)],asfloat(path_blockers[PATH_BLOCKER_DISTANCE(index*PATH_BLOCKER_WORDS)]));
    let attenuation=segment_attenuation(segment.medium(),segment.distance);
    for(uint i=0u;i<3u;++i) path_pixels[connection_word(record,connection_value_word+i)]=asuint(asfloat(path_pixels[connection_word(record,connection_value_word+i)])*attenuation[i]);
}

import path_subsurface;
[[vk::binding(1,3)]] RaytracingAccelerationStructure walk_scene : register(t28);
import subsurface_transport;

uint walk_record(uint id) { return interface_base()+(2u*segment_words()+2u)*path_settings.propagation.y+PATH_WALK_WORDS*id; }
void write_walk_vector(uint at,float3 value) {
    for(uint i=0u;i<3u;++i) path_pixels[at+i]=asuint(value[i]);
}
float3 walk_vector(uint at) { return asfloat(uint3(path_pixels[at],path_pixels[at+1u],path_pixels[at+2u])); }
void queue_walk(uint slot,float3 world,float3 normal,Closure c,float entry_ratio) {
    uint start=0u, count=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(PATH_QUEUE_WALK, count, start);
    uint at=walk_record(WaveReadLaneFirst(start)+queue_lane_offset());
    path_pixels[PATH_WALK_SLOT(at)]=slot;
    write_walk_vector(at+PATH_WALK_WORLD,world); write_walk_vector(at+PATH_WALK_FACE,normal);
    write_walk_vector(at+PATH_WALK_ALBEDO,c.subsurface_color); write_walk_vector(at+PATH_WALK_RADIUS,c.subsurface_radius*c.subsurface_radius_scale);
    path_pixels[at+PATH_WALK_ANISOTROPY]=asuint(c.subsurface_scatter_anisotropy);
    write_walk_vector(at+PATH_WALK_GEOMETRIC,c.geometry_normal);
    path_pixels[at+PATH_WALK_ROUGHNESS]=asuint(c.specular_roughness);
    path_pixels[at+PATH_WALK_ENTRY_RATIO]=asuint(entry_ratio);
}
static uint subsurface_flight_slot;
struct StagedSubsurfaceSegments : ISubsurfaceSegments {
    static const bool propagated=true;
    static bool segment(float3 p,inout float3 d,inout bool escaped,inout float previous_distance,out float limit,out float3 transfer) {
        PropagationCall flight={};
        flight.previous_distance=previous_distance;
        flight.escaped=escaped;
        advance_flight(0u,p,d,flight);
        d=flight.direction;
        previous_distance=flight.previous_distance;
        escaped=flight.escaped;
        limit=flight.distance;
        transfer=flight.radiance;
        if(flight.status==2u) path_pixels[column_address(PathColumn.FilmFlags,subsurface_flight_slot)]|=film_stalled;
        if(flight.status==3u) path_boundary_error(REG_PATH_PROPAGATION_ERROR,1u);
        return flight.status==0u;
    }
};
// The first sorted list remains the parent list for resolving both passes.
void walk_subsurface<S:ISubsurfaceSegments>(uint3 dispatch_id) {
    // The queue contains one entry per walk, including local and absorbed walks.
    if(dispatch_id.x==0u) add_counter64(shader_errors,REG_SUBSURFACE_WALKS_WORD,path_pixels[header(PATH_QUEUE_WALK)]);
    uint at=walk_record(dispatch_id.x);
    uint slot=path_pixels[PATH_WALK_SLOT(at)], instance=path_pixels[column_address(PathColumn.HitInstance,slot)];
    uint rng=path_pixels[column_address(PathColumn.Rng,slot)];
    var c=Closure(); c.subsurface_color=walk_vector(at+PATH_WALK_ALBEDO);
    c.subsurface_radius=1.;c.subsurface_radius_scale=walk_vector(at+PATH_WALK_RADIUS);
    c.subsurface_scatter_anisotropy=asfloat(path_pixels[at+PATH_WALK_ANISOTROPY]);
    subsurface_flight_slot=slot;
    c.geometry_normal=walk_vector(at+PATH_WALK_GEOMETRIC);
    c.specular_roughness=asfloat(path_pixels[at+PATH_WALK_ROUGHNESS]);
    restore_wavelength(slot);
    let deferred=deferred_spectrum();
    let basis=deferred ? camera_vector(slot,spectral_planes()) : float3(0.);
    let local_query = (path_settings.propagation.x & PATH_LOCAL_WALK_QUERY) != 0u;
    let identities = path_settings.boundaries.y;
    let owner = path_words[identities+instance];
    let mask = local_query ? (1u << (owner % 8u)) : 0xffu;
    let walk=subsurface_walk<S,PathGeometry>(PathGeometry(path_words,path_hit_buffers),local_query ? path_words[identities-2u] : ~0u,walk_scene,path_words,local_query ? path_words[identities-1u] : identities,
        owner,walk_vector(at+PATH_WALK_WORLD),walk_vector(at+PATH_WALK_FACE),c,
        load_vector(PathColumn.DirectionX,slot),asfloat(path_pixels[at+PATH_WALK_ENTRY_RATIO]),arrival_sensor(),basis,work_surface_sampler(slot),rng,mask);
    if(walk.consequential_cap) add_counter64(shader_errors,REG_SUBSURFACE_CAPPED_WORD,1u);
    path_pixels[column_address(PathColumn.Rng,slot)]=rng;
    if (arrival_sensor()) store_camera_value(slot,CameraPlane.OpticalLength,camera_value(slot,CameraPlane.OpticalLength)
        +walk.length*camera_value(slot,CameraPlane.PhysicalOrigin));
    if(deferred) scale_prefix(slot,walk.spectral_weight);
    if(!any(walk.weight>float3(0.)) && !(deferred && any(prefix_weight(slot)>float3(0.)))) { route_after_surface(slot,false,false);return; }
    store_vector(PathColumn.ThroughputR,slot,load_vector(PathColumn.ThroughputR,slot)*walk.weight);
    path_pixels[column_address(PathColumn.WalkExitOrBlendLimit,slot)]=uint(walk.local);
    if(!walk.local) {
        path_pixels[column_address(PathColumn.HitInstance,slot)]=local_query ? path_words[path_words[identities-2u]+walk.boundary.instance] : walk.boundary.instance;
        path_pixels[column_address(PathColumn.HitObject,slot)]=walk.boundary.object;
        path_pixels[column_address(PathColumn.HitPrimitive,slot)]=walk.boundary.primitive;
        path_pixels[column_address(PathColumn.HitDistance,slot)]=asuint(walk.boundary.t);
        path_pixels[column_address(PathColumn.HitU,slot)]=asuint(walk.boundary.barycentrics.x);
        path_pixels[column_address(PathColumn.HitV,slot)]=asuint(walk.boundary.barycentrics.y);
        if(walk.boundary.barycentrics.x<0.) store_vector(PathColumn.PointWorldX,slot,walk.boundary.world);
        store_vector(PathColumn.DirectionX,slot,-walk.direction);
    }
    // Resolve still needs the parent list. Compact surviving walks directly into the exit list.
    append_boundary(PATH_QUEUE_WALK_EXIT,PathColumn.WalkExitSlots,slot);
}

#define fibre_pdf_sign 0x80000000u
void clear_fibre_pdf(uint slot) {
    uint at=column_address(PathColumn.PreviousPdf,slot);
    if ((path_pixels[at]&fibre_pdf_sign)!=0u) path_pixels[at]=asuint(-0.);
}

// Hair pairs light samples by the strand's transmission lobe.
struct StrandPairDensity : IPairDensity {
    HitSurface h;float3 view;
    float density(float3 direction) {
        return strand_tt_density(h.s.hair0,h.s.hair1,h.s.strand,h.s.geometric,view,direction);
    }
};

uint fibre_record(uint i) { return source_record(path_settings.propagation.y)+(PATH_FIELD_HIT_WORDS*uint(path_settings.implicit.y!=0u)+PATH_FIELD_SOURCE_WORDS*uint(path_settings.implicit.w!=0u || has_volume_sources()))*path_settings.propagation.y+PATH_FIBRE_WORDS*i; }
void queue_hair(uint slot,HitSurface h,SampledFibre fibre) {
    uint first=0u,count=WaveActiveCountBits(true);
    if(WaveIsFirstLane()) reserve_queue(PATH_QUEUE_FIBRE,count,first);
    uint at=fibre_record(WaveReadLaneFirst(first)+queue_lane_offset());
    path_pixels[PATH_FIBRE_SLOT(at)]=slot;
    for(uint k=0;k<4;++k) {
        path_pixels[at+PATH_FIBRE_ABSORPTION_ROUGHNESS+k]=asuint(fibre.absorption_roughness[k]);
        path_pixels[at+PATH_FIBRE_PARAMETERS+k]=asuint(fibre.parameters[k]);
    }
    write_walk_vector(at+PATH_FIBRE_STRAND,h.s.strand);
    write_walk_vector(at+PATH_FIBRE_GEOMETRIC,h.s.geometric);
    write_walk_vector(at+PATH_FIBRE_WORLD,h.v.world);
    write_walk_vector(at+PATH_FIBRE_FACE,h.face);
    path_pixels[at+PATH_FIBRE_ENTERING]=uint(h.entering);
    path_pixels[at+PATH_FIBRE_TANGENT_SIGN]=asuint(h.v.tangent_metadata.y);
}

SampledFibre read_fibre(uint at) {
    SampledFibre fibre;
    for(uint k=0;k<4;++k) {
        fibre.absorption_roughness[k]=asfloat(path_pixels[at+PATH_FIBRE_ABSORPTION_ROUGHNESS+k]);
        fibre.parameters[k]=asfloat(path_pixels[at+PATH_FIBRE_PARAMETERS+k]);
    }
    return fibre;
}
void hair_response(uint3 dispatch_id) {
    uint at=fibre_record(dispatch_id.x), slot=path_pixels[PATH_FIBRE_SLOT(at)];
    restore_wavelength(slot);
    uint published=path_pixels[column_address(PathColumn.ConnectionMask,slot)];
    HitSurface h={};
    h.s.is_hair=true;
    let fibre=read_fibre(at);
    h.s.hair0=fibre.absorption_roughness;
    h.s.hair1=fibre.parameters;
    h.s.strand=walk_vector(at+PATH_FIBRE_STRAND); h.s.geometric=walk_vector(at+PATH_FIBRE_GEOMETRIC);
    h.v.world=walk_vector(at+PATH_FIBRE_WORLD); h.face=walk_vector(at+PATH_FIBRE_FACE);
    h.entering=path_pixels[at+PATH_FIBRE_ENTERING]!=0; h.v.tangent_metadata.y=asfloat(path_pixels[at+PATH_FIBRE_TANGENT_SIGN]);
    h.v.object=path_pixels[column_address(PathColumn.HitObject,slot)];
    let world=h.v.world;
    let error=surface_position_error(h.v.object,world);
    let view=-load_vector(PathColumn.DirectionX,slot);
    uint width=path_image_size().x;
    uint2 pixel=slot_pixel(slot);
    path_camera_pixel=pixel;
    var sampler=work_surface_sampler(slot);
    uint rng=path_pixels[column_address(PathColumn.Rng,slot)];
    let bounce=path_progress(slot);
    let depths=path_depths(slot);
    uint diffuse=depths.y, glossy=depths.z, transmission=depths.w;
    let mask=continuation_mask(bounce,diffuse,glossy,transmission);
    let groups=objects[h.v.object].metadata.x;
    float3 direction; bool reflected; float pdf;
    let weight=strand_sample(h.s.hair0,h.s.hair1,h.s.strand,h.s.geometric,view,path_scatter(sampler).xyz,direction,reflected,pdf);
    uint event=reflected ? REG_RAY_SPECULAR : REG_RAY_TRANSMISSION;
    if(!all(isfinite(weight)) || !all(isfinite(direction)) || !isfinite(pdf)) {
        invalidate_continuation(slot); return;
    }
    let propagated=has_authored_flight;
    if(path_light_nodes[0].links.w>0u) {
        let u=path_light(sampler); float probability;
        uint i=receiver_lamp(slot,u.zw,world,float3(0.),true,groups,probability);
        let visible=lights[i].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
        if(probability>0. && light_receives(visible,lights[i].shadow_offsets[REG_LIGHT_LINK_WORD],groups)) {
            let light=light_values<Unspecialized>(i);
            var source=emitter_sample_li<Unspecialized>(light,i,world,u.xy,slot_sample(slot));
            if(propagated && !source.delta) {
                if((visible&event)!=0u) {
                    let mis=pdf>0. ? mis_power(pdf,segment_light_pdf<Unspecialized>(light,world,direction)) : 1.;
                    published|=queue_light_flight(slot,REG_PATH_ANALYTIC_CONTINUATION_TERM,h,error,direction,flight_light,i,weight*(mis/probability));
                }
                float launch_pdf;
                let launch=segment_light_direction<Unspecialized>(light,world,source.direction,source.pdf,rng,launch_pdf);
                if(launch_pdf>0. && (visible&REG_RAY_SPECULAR)!=0u) {
                    float fibre_pdf;
                    let response=strand_direct(h.s.hair0,h.s.hair1,h.s.strand,h.s.geometric,view,launch,fibre_pdf);
                    published|=queue_light_flight(slot,REG_PATH_ANALYTIC_SOURCE_TERM,h,error,launch,flight_light,i,response*(mis_power(launch_pdf,fibre_pdf)/(probability*launch_pdf)));
                }
            } else if((visible&REG_RAY_SPECULAR)!=0u) {
            bool paired=(light.position.w==3. && light.emitter_u.w==0.) || (light.position.w==0. && !source.delta);
            StrandPairDensity strand;strand.h=h;strand.view=view;
            if(paired && source.pdf>0.) source=emitter_pair_sample<Unspecialized>(strand,light,world,source,path_random(rng));
            float fibre_pdf;
            let response=strand_direct(h.s.hair0,h.s.hair1,h.s.strand,h.s.geometric,view,source.direction,fibre_pdf);
            let flags=lights[i].shadow_offsets[REG_LIGHT_RAY_WORD];
            let casters=(flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u ? ~0u : lights[i].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
            bool shadowed=(flags&REG_LIGHT_RAY_SHADOWED)!=0u;
            let factor=source.delta ? 1. : (source.pdf>0. ? mis_power(source.pdf,fibre_pdf)/source.pdf : 0.);
            published|=proposal(slot,REG_PATH_ANALYTIC_SOURCE_TERM,h,error,source.direction,source.distance,REG_RAY_SHADOW,casters,
                light_roulette(response*path_spectrum(source.radiance,true)*(factor/probability),rng),shadowed);
            var end=emitter_eval_li<Unspecialized>(light,world,direction);
            if(end.pdf>0. && any(end.radiance>0.)) {
                if(paired) end.pdf=emitter_pair_pdf(strand,light,world,direction,end.distance,end.pdf);
                published|=proposal(slot,REG_PATH_ANALYTIC_CONTINUATION_TERM,h,error,direction,end.distance,REG_RAY_SHADOW,casters,
                    light_roulette(weight*path_spectrum(end.radiance,true)*(mis_power(pdf,end.pdf)/probability),rng),shadowed);
            }
            }
        }
    }
    if(!propagated && environment_strategy() && light_receives(frame.environment_links.x,frame.environment_links.y,groups)) {
        float density; let axis=environment_direction(path_environment(sampler),density);
        if(density>0.) {
            let light=hair_light_sample(h,view,axis,density,mask&frame.environment_links.x,rng);
            if(light.event!=0u) published|=proposal(slot,REG_PATH_ENVIRONMENT_BASE,h,error,axis,REG_FP32_MAX,light.event,~0u,
                path_environment(axis,light.event,groups)*light.response,true);
        }
    }
    MeshProposal mesh;
    if(!propagated && prepare_mesh_proposal(world,sampler,mesh,bounce,true)) {
        let light=hair_light_sample(h,view,mesh.axis,mesh.density,mask&mesh.visible,rng);
        if(light.event!=0u) {
            let start=path_origin(h,world,error,mesh.axis);
            let maximum=dot(mesh.origin+mesh.maximum*mesh.ray_direction-start,mesh.axis);
            let value=mesh.power*light.response;
            let keep=mesh_connection_keep(mesh,abs(value));
            if(maximum>0. && keep!=0.) {
                path_pixels[column_address(PathColumn.MeshLikelihood,slot)]=asuint(mesh.likelihood/keep);
                let segment=outgoing_segment(slot,h.s.geometric,mesh.axis,mesh.distance);
                OpaqueConnection connection={start,mesh.axis,maximum,light.event,~0u,value,segment};
                connection.mask|=0x80000000u;
                if(arrival_sensor()) {
                    store_camera_value(slot,CameraPlane.MeshLength,segment.arrival_length(camera_value(slot,CameraPlane.OpticalLength)));
                }
                published|=1u<<REG_PATH_MESH_BASE;
                uint record=queue_connection(slot,REG_PATH_MESH_BASE,connection);
                if(!mesh.constant_source) publish_source(mesh.source,mesh.axis,uint3(record,0u,0u));
            }
        }
    }
    path_pixels[column_address(PathColumn.Rng,slot)]=rng;
    path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
    if(deferred_spectrum()) {
        let absorption=spectral_prefix_color(slot,h.s.hair0.xyz);
        float unused_pdf;
        let response=strand_direct(float4(float3(absorption),h.s.hair0.w),h.s.hair1,h.s.strand,
            h.s.geometric,view,direction,unused_pdf);
        scale_prefix(slot,response.x/max(pdf,1e-20));
    }
    var next=load_vector(PathColumn.TermR,slot)*weight;
    bool live=(mask&event)!=0u && bounce<path_settings.bounces.x;
    if(live && !all(isfinite(next))) { invalidate_continuation(slot); return; }
    live=live && (any(next>float3(0.)) || (deferred_spectrum() && any(prefix_weight(slot)>float3(0.))));
    if(live) live=survive_surface_scatter(slot,bounce,h.s.geometric,direction,sampler,next);
    if(live) {
        store_scatter_depths(slot,depths,event);
        path_pixels[column_address(PathColumn.LightGroups,slot)]=groups;
        path_pixels[column_address(PathColumn.PreviousPdf,slot)]=asuint(propagated ? 0. : pdf)|fibre_pdf_sign;
        path_pixels[column_address(PathColumn.RayEvent,slot)]=event;
        path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(REG_FP32_MAX);
        store_vector(PathColumn.LastWorldX,slot,world);
        store_vector(PathColumn.ThroughputR,slot,next);
        store_vector(PathColumn.DirectionX,slot,direction);
        store_vector(PathColumn.OriginX,slot,path_origin(h,world,error,direction));
    }
    route_after_surface(slot,live,false);
}

#ifdef VORK_PATH_MEDIA
// Several connections can encounter the same stalled interval. Invalidate the
// owning sample once, without enqueueing it from a connection stage.
void record_medium_stall(uint slot) {
    uint previous;
    InterlockedOr(path_pixels[column_address(PathColumn.FilmFlags,slot)],film_invalid | film_medium_stall,previous);
    if ((previous & film_medium_stall)!=0u) return;
    add_counter64(shader_errors,REG_TERMINATED_MEDIUM_PATHS_WORD,1u);
    record_medium_discarded_radiance(load_vector(PathColumn.RadianceR,slot));
}
PathSampler medium_sampler(uint slot) {
    let pixel=slot_pixel(slot);
    path_camera_pixel=pixel;
    return work_surface_sampler(slot);
}
// Across adjacent legs one sampled lighting point represents all visited intervals.
struct SegmentProposal { uint source; float3 world; float3 weight; float optical_length; float log_scale; uint count; };
struct SegmentLights { SegmentProposal selected; float3 direction; uint rng; bool scatter; };
// The propagated chord loop's medium leg. A ray-tracing driver builds a
// raygen with one resume shader per callable site, each holding the rest of
// its loop, so the leg's coefficient, sensor and material calls would each
// copy the whole chord loop. As an engine callable (VORK_MEDIUM_LEG_CALLABLE)
// the loop has one site for it, and the leg is compiled once. The record
// carries the invocation state the leg reads and writes, in both directions,
// so caller and callee behave as one invocation.
static const uint medium_leg_ended=1u;
static const uint medium_leg_capped=2u;
static const uint medium_leg_stalled=4u;
static const uint medium_leg_nonfinite=8u;
static const uint medium_leg_catcher_without_cg=16u;
static const uint medium_leg_catcher=32u;
static const uint medium_leg_phase_cache=64u;
struct MediumLegCall {
    float3 origin; float tmin; float3 direction; float tmax;
    float endpoint; uint kind; uint record; uint slot;
    SegmentLights visits;
    PathSensorContext sensor; float wavelength; float wavelength_scale; uint basis_word; uint camera_callable_base;
    uint boundary_steps; uint work_steps; uint flags; uint dispatch_index; uint path_slot;
    float emission_pdf; float3 emission_origin;
};
void save_medium_leg_state(inout MediumLegCall call) {
    call.flags=(call.flags&medium_leg_ended)
        |(transport_stalled ? medium_leg_stalled : 0u)|(path_sample_nonfinite ? medium_leg_nonfinite : 0u)
        |(catcher_without_cg ? medium_leg_catcher_without_cg : 0u)|(catcher_enabled ? medium_leg_catcher : 0u)
        |(cache_phase_samples ? medium_leg_phase_cache : 0u);
    call.sensor=path_sensor_context;
    call.wavelength=vork_path_wavelength;
    call.wavelength_scale=path_wavelength_scale;
    call.basis_word=path_basis_word;
    call.camera_callable_base=path_camera_callable_base;
#ifdef VORK_MEDIUM_WORK_LIMIT
    call.work_steps=invocation_medium_steps;
#ifdef VORK_PATH_MEDIA
    call.boundary_steps=medium_boundary_steps;
    if(medium_boundary_capped) call.flags|=medium_leg_capped;
#endif
#endif
    call.dispatch_index=medium_dispatch_index;
    call.path_slot=medium_path_slot;
    call.emission_pdf=continuation_emission_pdf;
    call.emission_origin=continuation_emission_origin;
}
void load_medium_leg_state(MediumLegCall call) {
    path_sensor_context=call.sensor;
    vork_path_wavelength=call.wavelength;
    path_wavelength_scale=call.wavelength_scale;
    path_basis_word=call.basis_word;
    path_camera_callable_base=call.camera_callable_base;
#ifdef VORK_MEDIUM_WORK_LIMIT
    invocation_medium_steps=call.work_steps;
#ifdef VORK_PATH_MEDIA
    medium_boundary_steps=call.boundary_steps;
    medium_boundary_capped=(call.flags&medium_leg_capped)!=0u;
#endif
#endif
    medium_dispatch_index=call.dispatch_index;
    medium_path_slot=call.path_slot;
    continuation_emission_pdf=call.emission_pdf;
    continuation_emission_origin=call.emission_origin;
    transport_stalled=(call.flags&medium_leg_stalled)!=0u;
    path_sample_nonfinite=(call.flags&medium_leg_nonfinite)!=0u;
    catcher_without_cg=(call.flags&medium_leg_catcher_without_cg)!=0u;
    catcher_enabled=(call.flags&medium_leg_catcher)!=0u;
    cache_phase_samples=(call.flags&medium_leg_phase_cache)!=0u;
}
bool chord_medium_leg<P:IProgram>(uint slot,uint record,RayDesc ray,float endpoint,EndpointKind kind,inout SegmentLights visits) {
#ifdef VORK_MEDIUM_LEG_CALLABLE
    MediumLegCall call={};
    call.origin=ray.Origin; call.tmin=ray.TMin; call.direction=ray.Direction; call.tmax=ray.TMax;
    call.endpoint=endpoint; call.kind=uint(kind); call.record=record; call.slot=slot;
    call.visits=visits;
    save_medium_leg_state(call);
    CallShader(path_settings.authored_flight.w,call);
    load_medium_leg_state(call);
    visits=call.visits;
    return (call.flags&medium_leg_ended)!=0u;
#else
    return medium_leg<P>(slot,record,ray,endpoint,kind,visits);
#endif
}
// The engine callable's body; the host wraps it in the callable entry.
void medium_leg_unit<P:IProgram>(inout MediumLegCall call) {
    load_medium_leg_state(call);
    RayDesc ray;
    ray.Origin=call.origin; ray.TMin=call.tmin; ray.Direction=call.direction; ray.TMax=call.tmax;
    let ended=medium_leg<P>(call.slot,call.record,ray,call.endpoint,EndpointKind(call.kind),call.visits);
    call.flags=ended ? medium_leg_ended : 0u;
    save_medium_leg_state(call);
}
void flush_segment_light(uint slot,SegmentLights visits) {
    uint kinds=(visits.scatter ? medium_scatter_bit : 0u)|(visits.selected.count!=0u ? medium_segment_bit : 0u);
    if(kinds!=0u) {
        if(path_progress(slot)==0u) kinds|=medium_direct_bit;
        if(deferred_spectrum()) kinds|=medium_rgb_bit;
        queue_medium(PATH_QUEUE_MEDIUM_SOURCE,MediumColumn.SourceSlots,slot|kinds);
    }
    if(visits.selected.count==0u) return;
    let at=medium_word_at(MediumColumn.LightPoints,0u)+MediumColumn.LightPointsWidth*slot;
    if(arrival_sensor()) store_camera_value(slot,CameraPlane.SegmentProposalLength,visits.selected.optical_length);
    write_walk_vector(PATH_SEGMENT_LIGHT_WORLD(at),visits.selected.world);
    write_walk_vector(at+PATH_SEGMENT_LIGHT_WEIGHT,visits.selected.weight*float(visits.selected.count));
    path_pixels[at+PATH_SEGMENT_LIGHT_SOURCE]=visits.selected.source;
    path_pixels[at+PATH_SEGMENT_LIGHT_LOG_SCALE]=asuint(visits.selected.log_scale);
    if(has_authored_flight) store_flight_vector(slot,FlightPlane.SegmentDirection,visits.direction);
}
bool medium_leg<P:IProgram>(uint slot,uint record,RayDesc ray,float endpoint,EndpointKind kind,inout SegmentLights lights_seen) {
    medium_dispatch_index=record;
    medium_path_slot=slot;
    let origin=ray.Origin+ray.TMin*ray.Direction;
    let direction=ray.Direction;
    let primary=camera_segment(slot);
    let bounded_end=primary ? min(ray.TMax,endpoint) : endpoint;
    let bounded_limit=max(0.,bounded_end-ray.TMin);
    // An open flight carries world fog through to its endpoint, including infinity.
    let limit=has_world_medium() ? max(0.,endpoint-ray.TMin) : bounded_limit;
    uint candidates;
    if(!crosses_medium(origin,direction,limit,candidates)) {
        path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)]=0u;
        return false;
    }
    restore_wavelength(slot);
    let incoming=load_vector(PathColumn.ThroughputR,slot);
    var weight=incoming;
    var light=load_vector(PathColumn.RadianceR,slot);
    var rng=path_pixels[column_address(PathColumn.Rng,slot)];
    let sampler=medium_sampler(slot);
    let optical=occupancy(slot).current();
    float distance,analytic;
    PathMediumInterval vertex;
    MediumLightPoint light_point;
    var camera_transmittance=float3(1.);
    if(primary && frame.flags.z>0.) for(uint k=0u;k<3u;k++)
        camera_transmittance[k]=asfloat(path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]);
    if(path_has_arrival_sensor()) restore_sensor(slot);
    let prefix=path_has_arrival_sensor() ? camera_value(slot,CameraPlane.OpticalLength)
        +dot(origin-camera_vector(slot,CameraPlane.PhysicalOrigin),direction)*boundary_ior(optical) : 0.;
    bool noisy_medium=false;
    PrefixMediumWeight medium_prefix={};
    if(deferred_spectrum()) {
        medium_prefix.enabled=any(prefix_weight(slot)>float3(0.));
        medium_prefix.weight=1.;
        medium_prefix.basis=camera_vector(slot,spectral_planes());
        medium_prefix.request_owner(optical,interface_wavelength(slot)*path_wavelength_scale);
    }
    continuation_emission_pdf=has_volume_sources() && !primary ? max(0.,asfloat(path_pixels[column_address(PathColumn.PreviousPdf,slot)])) : 0.;
    continuation_emission_origin=load_vector(PathColumn.LastWorldX,slot);
    float probability;
    let source=medium_segment_source<Unspecialized>(origin,direction,limit,rng,probability);
    let scatter=advance_medium<Unspecialized,P>(sampler,!has_authored_flight,
        source,analytic,origin,direction,limit,candidates,
        path_medium_bounds()==0u ? limit : bounded_limit,optical,primary,prefix,medium_prefix,weight,camera_transmittance,light,rng,distance,vertex,light_point,noisy_medium);
    if(medium_prefix.enabled) scale_prefix(slot,medium_prefix.weight);
    if(primary && frame.flags.z>0. && !scatter) for(uint k=0u;k<3u;k++)
        path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+k,slot)]=asuint(camera_transmittance[k]);
    if (transport_stalled) { record_medium_stall(slot); route_after_surface(slot,false,false); return true; }
    if(primary && path_settings.environment.w!=0u && !nominal_controls() && (noisy_medium || scatter
        || any(weight!=load_vector(PathColumn.ThroughputR,slot)) || any(light!=load_vector(PathColumn.RadianceR,slot))))
        path_pixels[optional_word(slot,PATH_GUIDE_COVERAGE)]=asuint(1.);
    if(path_sample_nonfinite) { invalidate_continuation(slot); return true; }
    if((light_point.count!=0u || scatter) && tracks_optics()) {
        // The integration queue owns this record until all its phase and
        // interval connections drain. Capture once even when both need it.
        uint segment=0u;
        if(path_pixels[column_address(PathColumn.OpticalCount,slot)]!=0u) {
            segment=medium_word_at(MediumColumn.OpticalRecords,0u)+segment_words()*record;
            write_segment(segment,path_segment(optical));
        }
        path_pixels[medium_word_at(MediumColumn.OpticalRecord,slot)]=segment;
    }
    if(light_point.count!=0u) {
        uint total=lights_seen.selected.count+light_point.count;
        if(lights_seen.selected.count==0u || path_random(lights_seen.rng)*float(total)<float(light_point.count)) {
            let words=(path_medium_bounds()+31u)>>5u;
            for(uint word=0u;word<words;word++) {
                path_pixels[membership_address(slot,light_membership,word)]=path_pixels[membership_address(slot,leg_membership,word)];
            }
            lights_seen.selected.world=light_point.world;
            lights_seen.selected.source=source;
            lights_seen.selected.weight=light_point.weight/probability;
            lights_seen.selected.log_scale=light_point.log_scale;
            lights_seen.selected.optical_length=light_point.optical_length;
            lights_seen.direction=direction;
        }
        lights_seen.selected.count=total;
    }
    path_pixels[column_address(PathColumn.Rng,slot)]=rng;
    store_vector(PathColumn.RadianceR,slot,light);
    store_vector(PathColumn.ThroughputR,slot,weight);
    path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)]=asuint(-1.); // Endpoint attenuation has already been applied.
    if(scatter) {
        if(has_catcher_film() && primary) path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_scattered_camera;
        if(primary && !catcher_pass() && first_outputs_requested() &&
            ((path_settings.sampling.w&PATH_OUTPUT_CONTROLS)!=0u || (!nominal_controls() && (path_settings.environment.z!=0u || path_settings.environment.w!=0u))) &&
            path_pixels[column_address(PathColumn.FirstAccepted,slot)]==0u) {
            path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_scattered_camera;
            if(kind==EndpointKind.Analytic) {
                write_camera_depth(slot,origin+direction*limit);
            } else if(kind==EndpointKind.Geometry) {
                path_pixels[column_address(PathColumn.FilmFlags,slot)]|=film_pending_camera_data|(ray_permissions(slot)<<film_pending_ray_event_shift);
                // Surface terms are idle until the camera output queue drains.
                save_term(result_id(slot,REG_PATH_MEDIUM_CAMERA_ORIGIN_TERM),load_vector(PathColumn.OriginX,slot));
                save_term(result_id(slot,REG_PATH_MEDIUM_CAMERA_WEIGHT_TERM),incoming);
                store_vector(PathColumn.OutputDirX,slot,direction);
                path_pixels[column_address(PathColumn.OutputLobe,slot)]=path_pixels[column_address(PathColumn.Maximum,slot)];
                append_boundary(PATH_QUEUE_FIRST_OUTPUT,PathColumn.OutputSlots,slot);
            }
        }
        if(has_procedural_hits()) set_gaussian_source(slot,uint2(~0u));
        // The scatter source reads these coefficients using idle surface rows.
        save_membership(slot,scatter_membership,vertex.occupied_mask);
        if(path_medium_bounds()==0u) {
            save_term(result_id(slot,REG_PATH_MEDIUM_SCATTERING_TERM),vertex.components[0].scattering);
            // In a homogeneous world, a connection to infinity has zero
            // transmittance if every spectral channel has positive extinction.
            let opaque_world=!vertex.varying && all(vertex.extinction>float3(0.));
            save_term(result_id(slot,REG_PATH_MEDIUM_PHASE_TERM),float3(vertex.components[0].anisotropy,vertex.scattering_power,float(opaque_world)));
        } else {
            save_term(result_id(slot,REG_PATH_MEDIUM_SCATTERING_TERM),float3(vertex.log_scale,0.,0.));
        }
        store_vector(PathColumn.OriginX,slot,origin+direction*distance);
        path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)]=asuint(analytic/probability);
        path_pixels[medium_word_at(MediumColumn.ScatterSource,slot)]=source;
        lights_seen.scatter=true;
    }
    // Vertex and proposal state is published before evaluating the detector.
    if(path_has_arrival_sensor() && any(light_point.emission>0.)) {
        float3 detected=0.;
        for(uint k=0u;k<3u;k++) if(light_point.emission[k]>0.)
            detected[k]=light_point.emission[k]*arrival(slot,light_point.arrival_length[k])[k];
        store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+detected);
    }
    return scatter;
}
void integrate_medium<P:IProgram>(uint3 dispatch_id) {
    let slot=closest_slot(dispatch_id);
    if(has_catcher_film()) path_pixels[column_address(PathColumn.FilmFlags,slot)]&=~film_receiver_segment;
    if(path_pixels[column_address(PathColumn.RayEvent,slot)]==0u) return;
    let ray=path_segment_ray(slot);
    let kind=EndpointKind(path_pixels[column_address(PathColumn.FilmFlags,slot)]&(film_analytic_emitter|uint(EndpointKind.Geometry)));
    let endpoint=kind==EndpointKind.Open ? REG_FP32_MAX : asfloat(path_pixels[column_address(PathColumn.HitDistance,slot)]);
    SegmentLights visits={};
    bool ended=medium_leg<P>(slot,dispatch_id.x,ray,endpoint,kind,visits);
    flush_segment_light(slot,visits);
    if(ended) return;
    if(kind!=EndpointKind.Geometry)
        enqueue(PathQueue.Miss,PathColumn.MissSlots,slot);
    else route_medium_endpoint(slot,path_pixels[column_address(PathColumn.HitInstance,slot)],path_pixels[column_address(PathColumn.HitObject,slot)]);

}
uint queue_medium_light(uint slot,uint term,OpaqueConnection c) {
    if(deferred_spectrum()) c.mask|=rgb_connection_bit;
    if(arrival_sensor() && term!=REG_PATH_MEDIUM_ENVIRONMENT_TERM) {
        if((c.mask&flight_light)!=0u) {
            store_camera_value(slot,medium_length_plane(term),detected_flight_length);
            return queue_connection(slot,term,c);
        }
        let ior=c.segment.medium().ior;
        let prefix=term>=segment_light_term() ? camera_value(slot,CameraPlane.SegmentProposalLength)
            : camera_value(slot,CameraPlane.OpticalLength)+length(c.origin-camera_vector(slot,CameraPlane.PhysicalOrigin))*ior;
        store_camera_value(slot,medium_length_plane(term),c.segment.arrival_length(prefix));
    }
    return queue_connection(slot,term,c);
}
uint medium_analytic_proposals(uint slot,uint first,uint index,float3 world,float3 incident,PathMediumInterval medium,PathSampler sampler,float3 weight,uint optical,float3 throughput) {
    uint published=0u;
    if(index!=~0u) {
        let u=path_light(sampler);
        let contribution=lights[index].shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD];
        if((contribution&REG_RAY_VOLUME)!=0u) {
            let light=light_values<Unspecialized>(index);
            let groups=lights[index].shadow_offsets[REG_LIGHT_LINK_WORD];
            let flags=lights[index].shadow_offsets[REG_LIGHT_RAY_WORD];
            let mask=(flags&REG_LIGHT_RAY_SHADOWED)!=0u ? REG_RAY_SHADOW : 0u;
            let casters=(flags&REG_LIGHT_RAY_SHADOWED_BY_ALL)!=0u ? ~0u : lights[index].shadow_offsets[REG_LIGHT_RAY_LINK_WORD];
            let scale=weight;
            let source=emitter_sample_li<Unspecialized>(light,index,world,u.xy,sampler.index);
            if(has_authored_flight && !source.delta) {
                let phase=phase_direction(medium,incident,path_scatter(sampler).xyz);
                var rng=pixel_hash(path_pixels[column_address(PathColumn.Rng,slot)]^first);
                float pdf;
                let axis=segment_light_direction<Unspecialized>(light,world,source.direction,source.pdf,rng,pdf);
                if(pdf>0.) {
                    let cosine=dot(incident,axis);
                    let value=scale*medium.linked_phase(cosine,contribution,groups)*(mis_power(pdf,medium.pdf(cosine))/pdf);
                    OpaqueConnection c={world,axis,REG_FP32_MAX,flight_light|volume_connection_mask,index,throughput*value,OutgoingSegment(optical,REG_FP32_MAX)};
                    if(any(value>0.)) { queue_medium_light(slot,first+REG_PATH_SOURCE_SAMPLE,c); published|=1u<<REG_PATH_SOURCE_SAMPLE; }
                }
                if(phase.measure>0.) {
                    let mis=phase.pdf>0. ? mis_power(phase.pdf,segment_light_pdf<Unspecialized>(light,world,phase.direction)) : 1.;
                    let value=scale*medium.linked_phase(phase.cosine,contribution,groups,phase.pdf==0.)*(mis/phase.measure);
                    OpaqueConnection c={world,phase.direction,REG_FP32_MAX,flight_light|volume_connection_mask,index,throughput*value,OutgoingSegment(optical,REG_FP32_MAX)};
                    if(any(value>0.)) { queue_medium_light(slot,first+REG_PATH_CONTINUATION_SAMPLE,c); published|=1u<<REG_PATH_CONTINUATION_SAMPLE; }
                }
                return published;
            }
            if(source.delta || source.pdf>0.) {
                let cosine=dot(incident,source.direction);
                let mis=source.delta ? 1. : mis_power(source.pdf,medium.pdf(cosine))/source.pdf;
                let value=scale*mis*medium.linked_phase(cosine,contribution,groups)*path_spectrum(source.radiance,true);
                OpaqueConnection c={world,source.direction,source.distance,mask|volume_connection_mask,casters,throughput*value,OutgoingSegment(optical,source.distance)};
                if(any(value>0.)) {
                    queue_medium_light(slot,first+REG_PATH_SOURCE_SAMPLE,c);
                    published|=1u<<REG_PATH_SOURCE_SAMPLE;
                }
            }
            if(source.delta) return published;
            let phase=phase_direction(medium,incident,path_scatter(sampler).xyz);
            let end=emitter_eval_li<Unspecialized>(light,world,phase.direction);
            if(end.pdf>0. && any(end.radiance>0.) && phase.measure>0.) {
                let mis=phase.pdf>0. ? mis_power(phase.pdf,end.pdf) : 1.;
                let value=scale*mis/phase.measure*medium.linked_phase(phase.cosine,contribution,groups,phase.pdf==0.)*path_spectrum(end.radiance,true);
                OpaqueConnection c={world,phase.direction,end.distance,mask|volume_connection_mask,casters,throughput*value,OutgoingSegment(optical,end.distance)};
                if(any(value>0.)) {
                    queue_medium_light(slot,first+REG_PATH_CONTINUATION_SAMPLE,c);
                    published|=1u<<REG_PATH_CONTINUATION_SAMPLE;
                }
            }
        }
    }
    return published;
}
PathMediumInterval world_scattering_medium(uint slot,out bool opaque_world) {
    PathMediumInterval vertex={};
    vertex.components[0].scattering=read_term(slot,REG_PATH_MEDIUM_SCATTERING_TERM);
    let phase=read_term(slot,REG_PATH_MEDIUM_PHASE_TERM);
    vertex.components[0].anisotropy=phase.x;
    vertex.component_groups[0]=world_medium_groups();
    vertex.scattering_power=phase.y;
    opaque_world=phase.z!=0.;
    return vertex;
}
void finish_medium_sources<P:IProgram>(uint entry,float3 world,float3 incident,PathMediumInterval medium,
    bool opaque_world,PathSampler sampler,float3 weight,uint optical,uint published) {
    let slot=entry&medium_slot_mask;
    let bounce=path_progress(slot);
    let volume=path_pixels[medium_word_at(MediumColumn.VolumeDepth,slot)];
    let continuation=bounce<path_settings.bounces.x && volume<path_settings.limits.x;
    if(has_authored_flight) {
        let axis=segment_direction(path_environment(sampler));
        let cosine=dot(incident,axis);
        let pdf=1./(4.*REG_PI);
        // One shadow record represents a uniformly selected nonzero component.
        var rng=pixel_hash(path_pixels[column_address(PathColumn.Rng,slot)]^REG_SAMPLING_STREAM_SHADOW_ALPHA);
        uint count=0u,groups=0u;
        float3 response=float3(0.);
        let components=medium.component_count();
        for(uint i=0u;i<components;++i) {
            uint receiver;
            let m=medium.component(i,receiver);
            let value=m.scattering*medium_phase(m.anisotropy,cosine);
            if(any(value>0.)) {
                ++count;
                if(count==1u || path_random(rng)*float(count)<1.) {
                    response=value;
                    groups=receiver;
                }
            }
        }
        let value=response*(float(count)*mis_power(pdf,continuation ? medium.pdf(cosine) : 0.)/pdf);
        OpaqueConnection c={world,axis,REG_FP32_MAX,flight_emission|REG_RAY_VOLUME,groups,weight*value,OutgoingSegment(optical,REG_FP32_MAX)};
        if(count!=0u) {
            queue_connection(slot,REG_PATH_MEDIUM_ENVIRONMENT_TERM,c);
            published|=(1u<<REG_PATH_MEDIUM_ENVIRONMENT_TERM)|detected_emission_bit;
        }

    }
    else {
        if(!opaque_world && (frame.environment_links.x&REG_RAY_VOLUME)!=0u) {
            float pdf;
            let axis=environment_direction(path_environment(sampler),pdf);
            if(pdf>0.) {
                let cosine=dot(incident,axis);
                let response=medium.linked_phase(cosine,frame.environment_links.x,frame.environment_links.y);
                let value=response*path_environment(axis,REG_RAY_VOLUME,0u,float3(0.),true)*(mis_power(pdf,continuation ? medium.pdf(cosine) : 0.)/pdf);
                OpaqueConnection c={world,axis,REG_FP32_MAX,REG_RAY_VOLUME|volume_connection_mask,~0u,weight*value,OutgoingSegment(optical,REG_FP32_MAX)};
                if(any(value>0.)) {
                    queue_medium_light(slot,REG_PATH_MEDIUM_ENVIRONMENT_TERM,c);
                    published|=1u<<REG_PATH_MEDIUM_ENVIRONMENT_TERM;
                }
            }
        }
        if(path_settings.implicit.w!=0u || has_volume_sources()) {
            let source=field_or_volume_source<P>(world,float3(0.),float3(0.),sampler);
            if(source.found && (objects[source.object].metadata.y&REG_RAY_VOLUME)!=0u && any(source.emitted>float3(0.))) {
                let connection=(all(source.face==float3(0.)) ? source.point : origin_offset(source.object,source.point,source.face,-source.direction))-world;
                let distance=length(connection);
                if(distance>0.) {
                    let cosine=dot(incident,source.direction);
                    let value=medium.phase(cosine)*source.emitted*(mis_power(source.pdf,continuation ? medium.pdf(cosine) : 0.)/source.pdf);
                    OpaqueConnection c={world,connection/distance,distance,REG_RAY_VOLUME|volume_connection_mask,~0u,weight*value,OutgoingSegment(optical,length(source.point-world))};
                    if(any(value>0.)) {
                        queue_medium_light(slot,REG_PATH_MEDIUM_FIELD_TERM,c);
                        published|=1u<<REG_PATH_MEDIUM_FIELD_TERM;
                    }
                }
            }
        }
        MeshProposal mesh;
        if(prepare_mesh_proposal(world,sampler,mesh,bounce) && (mesh.visible&REG_RAY_VOLUME)!=0u) {
            let cosine=dot(incident,mesh.axis);
            let value=medium.phase(cosine)*mesh.power*(mis_power(mesh.density,continuation ? medium.pdf(cosine) : 0.)/mesh.density);
            OpaqueConnection c={world,mesh.ray_direction,mesh.maximum,REG_RAY_VOLUME|volume_connection_mask,~0u,weight*value,OutgoingSegment(optical,mesh.distance)};
            if(any(value>0.)) {
                let record=queue_medium_light(slot,REG_PATH_MEDIUM_MESH_TERM,c);
                published|=1u<<REG_PATH_MEDIUM_MESH_TERM;
                if(!mesh.constant_source) publish_source(mesh.source,mesh.axis,uint3(record,0u,0u));
            }
        }
    }
    if(published!=0u)
        path_pixels[column_address(PathColumn.ConnectionMask,slot)]=published;
    if(published!=0u || (entry&medium_segment_bit)!=0u)
        queue_medium(PATH_QUEUE_MEDIUM_RESOLVE,MediumColumn.ResolveSlots,(entry&~medium_scatter_bit)|(published!=0u ? medium_scatter_bit : 0u));
    var rng=path_pixels[column_address(PathColumn.Rng,slot)];
    if(arrival_sensor()) advance_optics(slot,world,boundary_ior(occupancy(slot).current()));
    if(continuation) {
        var phase=phase_direction(medium,incident,path_scatter(sampler).xyz);
        if(path_settings.clamp.y<=0.) phase=medium_guided_continuation<Unspecialized>(medium,phase,incident,world,rng);
        if(deferred_spectrum()) scale_prefix(slot,spectral_prefix_color(slot,phase.weight));
        weight*=phase.weight;
        if(!all(isfinite(weight))) { invalidate_continuation(slot); return; }
        if(bounce>=REG_PATH_ROULETTE_START) {
            let keep=path_survival(weight,boundary_ior(occupancy(slot).current())/(tracks_optics() ? asfloat(path_pixels[column_address(PathColumn.CameraIor,slot)]) : 1.));
            let survives=path_roulette(sampler)<=keep;
            if(deferred_spectrum()) scale_prefix(slot,survives ? 1./keep : 0.);
            weight=survives ? weight/keep : float3(0.);
        }
        if(any(weight>0.) || (deferred_spectrum() && any(prefix_weight(slot)>float3(0.)))) {
            store_vector(PathColumn.ThroughputR,slot,weight);
            let full_phase=phase.pdf>0. ? medium.phase(phase.cosine) : phase.weight*phase.measure;
            let linked=medium.linked_phase(phase.cosine,frame.environment_links.x,frame.environment_links.y,phase.pdf==0.);
            let environment_weight=linked/select(full_phase>float3(0.),full_phase,float3(1.));
            for (uint i=0u;i<3u;++i) path_pixels[medium_word_at(MediumColumn.EnvironmentWeight+i,slot)]=asuint(environment_weight[i]);
            store_vector(PathColumn.DirectionX,slot,phase.direction);
            store_vector(PathColumn.LastWorldX,slot,world);
            path_pixels[column_address(PathColumn.PreviousPdf,slot)]=asuint(phase.pdf);
            path_pixels[column_address(PathColumn.Maximum,slot)]=asuint(REG_FP32_MAX);
            path_pixels[column_address(PathColumn.RayEvent,slot)]=REG_RAY_VOLUME;
            path_pixels[column_address(PathColumn.LightGroups,slot)]=0u;
            uint4 depths=path_depths(slot);
            depths.x++;
            store_work_depths(path_pixels,path_settings.propagation.y,slot,depths);
            path_pixels[medium_word_at(MediumColumn.VolumeDepth,slot)]=volume+1u;
            path_pixels[column_address(PathColumn.Rng,slot)]=rng;
            enqueue(PathQueue.Closest,PathColumn.ClosestSlots,slot);
            return;
        }
    }
    enqueue(PathQueue.Finish,PathColumn.FinishSlots,slot);
}
void medium_light_sources<P:IProgram>(uint3 dispatch_id) {
    medium_dispatch_index=dispatch_id.x;
    let entry=path_pixels[medium_word_at(MediumColumn.SourceSlots,dispatch_id.x)];
    let slot=entry&medium_slot_mask;
    medium_path_slot=slot;
    cache_phase_samples=true;
    var segment=(entry&medium_segment_bit)!=0u;
    for(uint phase=0u;;phase++) {
        if(loop_exhausted(phase,REG_PATH_TWO_PHASE_STEPS,REG_LOOP_SITE_MEDIUM_SOURCE_PHASE)) return;
        let at=medium_word_at(MediumColumn.LightPoints,0u)+MediumColumn.LightPointsWidth*slot;
        let world=segment ? walk_vector(PATH_SEGMENT_LIGHT_WORLD(at)) : load_vector(PathColumn.OriginX,slot);
        let incident=segment && has_authored_flight ? flight_vector(slot,FlightPlane.SegmentDirection) : load_vector(PathColumn.DirectionX,slot);
        restore_wavelength(slot);
        bool opaque_world=false;
        PathMediumInterval medium;
        if(segment || path_medium_bounds()!=0u) {
            let log_scale=segment ? asfloat(path_pixels[at+PATH_SEGMENT_LIGHT_LOG_SCALE]) : read_term(slot,REG_PATH_MEDIUM_SCATTERING_TERM).x;
            medium=medium_interval(world,float3(0.),0.,REG_FP32_MAX,false,segment ? light_membership : scatter_membership,false,log_scale);
        } else medium=world_scattering_medium(slot,opaque_world);
        if(transport_stalled) {
            record_medium_stall(slot);
            if(!segment) {
                if((entry&medium_segment_bit)!=0u) queue_medium(PATH_QUEUE_MEDIUM_RESOLVE,MediumColumn.ResolveSlots,entry&~medium_scatter_bit);
                route_after_surface(slot,false,false);
                return;
            }
            transport_stalled=false;
        }
        let first=segment ? segment_light_term() : REG_PATH_ANALYTIC_BASE;
        if(segment) {
            save_term(result_id(slot,first+REG_PATH_SOURCE_SAMPLE),float3(0.));
            save_term(result_id(slot,first+REG_PATH_CONTINUATION_SAMPLE),float3(0.));
        }
        let sampler=medium_sampler(slot);
        let weight=segment ? float3(1.) : load_vector(PathColumn.ThroughputR,slot);
        let proposal_weight=segment ? walk_vector(at+PATH_SEGMENT_LIGHT_WEIGHT) : float3(asfloat(path_pixels[medium_word_at(MediumColumn.EndpointWeight,slot)]));
        let optical=tracks_optics() ? path_pixels[medium_word_at(MediumColumn.OpticalRecord,slot)] : 0u;
        let source=segment ? path_pixels[at+PATH_SEGMENT_LIGHT_SOURCE] : path_pixels[medium_word_at(MediumColumn.ScatterSource,slot)];
        let published=medium_analytic_proposals(slot,first,source,world,incident,medium,sampler,proposal_weight,optical,weight);
        if(!segment) {
            finish_medium_sources<P>(entry,world,incident,medium,opaque_world,sampler,weight,optical,published);
            return;
        }
        if((entry&medium_scatter_bit)==0u) {
            queue_medium(PATH_QUEUE_MEDIUM_RESOLVE,MediumColumn.ResolveSlots,entry);
            return;
        }
        segment=false;
    }
}
void medium_connection(uint3 dispatch_id) {
    medium_dispatch_index=dispatch_id.x;
    let record=connection_record(dispatch_id.x);
    // Shadow Trace and Shadow Shade publish the straight connection's final
    // visibility before volume tracking. A blocked connection has zero weight.
    let destination=path_pixels[connection_word(record,PATH_CONNECTION_RESULT)];
    let at=connection_base()+3u*destination;
    let value=walk_vector(at);
    if(!any(value!=0.)) return;
    let origin=connection_vector(record,connection_origin_word);
    let direction=connection_vector(record,connection_direction_word);
    let distance=connection_distance(record);
    uint candidates;
    if(!crosses_medium(origin,direction,distance,candidates)) return;
    if(spectral_camera()) restore_connection_wavelength(record,result_slot(path_pixels[connection_word(record,PATH_CONNECTION_RESULT)]));
    uint rng=pixel_hash(path_pixels[connection_word(record,PATH_CONNECTION_SEED)]^REG_SAMPLING_STREAM_VOLUME_RESIDUAL);
    let shadow=light_shadow_connection(record);
    // Publish each interval before the next density callable. Keeping the running
    // RGB in raygen locals across those calls corrupted shadow transmission on 595.
    float cursor=0.;
    let shadow_intervals_limit=medium_interval_limit();
    for(uint trips=0u;;trips++) {
        if(!(cursor<distance)) break;
        if(loop_exhausted(trips,shadow_intervals_limit,REG_LOOP_SITE_SHADOW_INTERVALS)) {return;}
        let segment=medium_interval(origin,direction,cursor,distance,false,~0u,false,0.,(frame.medium.w&2u)!=0u ? OutgoingSegment(path_pixels[connection_word(record,PATH_CONNECTION_SEGMENT_OWNER)],0.).medium().object : ~0u,candidates,REG_FP32_MAX,shadow);
        let tr=interval_transmittance(segment,origin,direction,cursor,segment.end,float3(1.),rng);
        let remaining=walk_vector(at)*tr;
        save_term(destination,remaining);
        if(transport_stalled) { record_medium_stall(result_slot(path_pixels[connection_word(record,PATH_CONNECTION_RESULT)])); return; }
        if(!any(remaining!=0.)) return;
        cursor=segment.end;
    }
}
#endif
float3 medium_detector_term(uint slot,uint term) {
    let value=read_term(slot,term);
    if(!arrival_sensor() || !any(value!=0.)) return value;
    let distance=term==REG_PATH_MEDIUM_ENVIRONMENT_TERM ? REG_FP32_MAX : camera_value(slot,medium_length_plane(term));
    if(distance==detected_flight_length) return value;
    return value*arrival(slot,distance);
}
void resolve_segment_light(uint3 dispatch_id) {
    let entry=path_pixels[medium_word_at(MediumColumn.ResolveSlots,dispatch_id.x)];
    let slot=entry&medium_slot_mask;
    restore_incident_wavelength(slot,(entry&medium_rgb_bit)!=0u);
    let response=vork_path_wavelength>0. && !arrival_sensor() ? spectral_factors(4u) : float3(1.);
    var analytic=float3(0.);
    var light=float3(0.);
    let limit=(entry&medium_direct_bit)!=0u ? scene_clamp_limits().x : scene_clamp_limits().y;
    uint dropped=0u;
    if((entry&medium_segment_bit)!=0u) {
        let first=segment_light_term();
        let segment=medium_detector_term(slot,first+REG_PATH_SOURCE_SAMPLE)+medium_detector_term(slot,first+REG_PATH_CONTINUATION_SAMPLE);
        if(has_catcher_film() && (path_pixels[column_address(PathColumn.FilmFlags,slot)]&film_receiver_segment)!=0u) {
            if(!catcher_pass()) {
                let pixel=slot_pixel(slot);
                store_catcher_foreground(pixel,catcher_foreground(pixel)+clamp_sample(segment*response,limit,dropped));
            }
        } else analytic+=segment;
    }
    if((entry&medium_scatter_bit)!=0u) {
        let published=path_pixels[column_address(PathColumn.ConnectionMask,slot)];
        uint terms=published&surface_connection_mask;
        while(terms!=0u) {
            let term=uint(firstbitlow(terms));
            terms&=terms-1u;
            let value=term==REG_PATH_MEDIUM_ENVIRONMENT_TERM && (published&detected_emission_bit)!=0u
                ? read_term(slot,term) : medium_detector_term(slot,term);
            if(term<REG_PATH_ENVIRONMENT_BASE) analytic+=value;
            else light+=clamp_sample(value*response,limit,dropped);
        }
    }
    // The equiangular and collision samples estimate the same analytic lamps.
    // Apply the profile clamp once to their MIS sum, including on escaped legs.
    light+=clamp_sample(analytic*response,limit,dropped);
    store_vector(PathColumn.RadianceR,slot,load_vector(PathColumn.RadianceR,slot)+light);
    record_light_drops(slot,dropped);
}
