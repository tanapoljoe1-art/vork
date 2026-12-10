import loop_bound;
import vork_material_table;
import material_layout;
import point_sphere;
import vork_ray_alpha;
import curve_candidate;
import catcher;
// Scene boundary services; callers supply the shared ray table and hit geometry.
import vork_constants;
import frame;
import material;
import openpbr_inputs;
import hit;
import implicit_scene;
import hit_geometry;
#ifdef VORK_NATIVE_CURVES
import curve_geometry;
#endif
#ifndef VORK_NO_PROCEDURAL_HITS
import gaussian_geometry;
#endif
import variant;
import surface;
import stream;
import closure;
import path_boundary;
#include "path_work_arguments.slang"
#include "camera_crossing_layout.slang"
struct DielectricHit { float t; uint instance; uint primitive; uint object; float2 barycentrics; float3x4 world_to_object; bool field; FieldHit field_hit;
#if !defined(VORK_NO_PROCEDURAL_HITS) || defined(VORK_NATIVE_CURVES)
    float3 gaussian_point;
#endif
};
// Enumerate roots in descriptor order. An accepted root finishes that
// descriptor. A rejected root advances its distance before the next request.
struct FieldRootCursor { uint index; float minimum; };
bool next_field_root<G:IHitGeometry>(G g,DielectricHit closest,uint2 fields,float3 origin,float3 direction,float distance,uint mask,uint only_object,
    inout FieldRootCursor cursor,out DielectricHit candidate,bool gi_occluders=false) {
    candidate={};
    let maximum=closest.t>=0. ? closest.t : distance;
    for(uint trips=0u;;trips++) {
        if(cursor.index>=fields.y) break;
        if(loop_exhausted(trips,fields.y,REG_LOOP_SITE_FIELD_DESCRIPTOR)) return false;
        let at=fields.x+cursor.index*3u;
        let object=g.word(at+1u);let descriptor=g.word(at+2u);
        if((only_object==~0u || only_object==object) && catcher_keeps(object) && (objects[object].metadata.y&mask)!=0u && !collapsed_endpoint(objects[object].model)
            && (!gi_occluders || field_gi_occluder(g,descriptor))) {
            let root=field_intersection<G>(g,descriptor,object,origin,direction,cursor.minimum,maximum);
            bool nearer=root.found;
            if(nearer && closest.t>=0. && !closest.field) {
                let field_error=surface_position_error(object,origin+direction*root.t);
                let triangle_error=surface_position_error(closest.object,origin+direction*closest.t);
                nearer=closest.t-root.t>length(field_error)+length(triangle_error);
            }
            if(nearer) {
                candidate.field=true;candidate.field_hit=root;candidate.t=root.t;
                candidate.instance=g.word(at);candidate.object=object;
                candidate.world_to_object=(float3x4)object_normal(object);
                return true;
            }
        }
        cursor.index++;
        cursor.minimum=0.;
    }
    return false;
}
void finish_field_root(inout FieldRootCursor cursor,float t,float maximum,bool accepted) {
    cursor.minimum=t+REG_FP32_GAMMA7*max(1.,abs(t));
    if(accepted || cursor.minimum>=maximum) {cursor.index++;cursor.minimum=0.;}
}
// A candidate needs sidedness and scalar opacity. Only an authored response
// can override these. Its callable receives the same point as a surface hit.
void path_candidate_coverage<P:IProgram>(HitSurface point,float3 direction,out float alpha,out bool discarded) {
    if(material_records[material_record(point.v.object)].tag.x==0u) {
        alpha=table_hit_opacity(point.v,point.k);
        discarded=!material_covers_side<Unspecialized>(point.v,point.entering);
    } else {
#ifdef VORK_QUEUED_PATH
        let s=surface_at<Unspecialized,P,false>(point.v,point.entering,-direction,point.k,Lobe(0u,0.));
#else
        let s=surface_at<Unspecialized,P>(point.v,point.entering,-direction,point.k,Lobe(0u,0.));
#endif
        alpha=s.closure.geometry_opacity;
        discarded=s.discarded;
    }
}
#ifdef VORK_FIELD_OUTLINE
[noinline]
#endif
DielectricHit merge_field_hits<P:IProgram,G:IHitGeometry>(G g,DielectricHit h,uint2 fields,float3 origin,float3 direction,float distance,uint mask,uint only_object=0xffffffffu,bool gi_occluders=false) {
    FieldRootCursor cursor={};
    DielectricHit candidate;
    let limit=field_visit_limit(g,fields);
    for(uint trips=0u;next_field_root<G>(g,h,fields,origin,direction,distance,mask,only_object,cursor,candidate,gi_occluders);trips++) {
        if(loop_exhausted(trips,limit,REG_LOOP_SITE_MERGE_FIELD)) return h;
#ifdef VORK_QUEUED_PATH
        let point=field_point(candidate.object,candidate.field_hit,direction,float2(0.),P.gradient_material(candidate.object));
        float alpha; bool discarded;
        path_candidate_coverage<P>(point,direction,alpha,discarded);
        let accepted=!discarded && alpha>0.;
#else
        let surface=field_surface<Unspecialized,P>(candidate.object,candidate.field_hit,direction,float2(0.),Lobe(0u,0.));
        let accepted=!surface.s.discarded && surface.s.closure.geometry_opacity>0.;
#endif
        finish_field_root(cursor,candidate.t,h.t>=0. ? h.t : distance,accepted);
        if(accepted) h=candidate;
    }
    return h;
}
#ifndef VORK_NO_PROCEDURAL_HITS
bool dielectric_gaussian<G:IHitGeometry>(G g,DielectricHit h) {
#ifdef VORK_HIT_ATTRIBUTE_TABLE
    return h.barycentrics.x<0.;
#else
    return gaussian_geometry<G>(g,h.instance);
#endif
}
#endif
#ifdef VORK_NATIVE_CURVES
HitTriangle dielectric_curve<G:IHitGeometry>(G g,DielectricHit h,float3 direction,out float2 bary) {
    let local=mul(h.world_to_object,float4(h.gaussian_point,1.));
    return curve_surface_plane<G>(g,h.instance,h.object,h.primitive,h.barycentrics.y,local,direction,h.world_to_object,bary);
}
#endif
// Gather the shading coordinates before evaluating a queued hit's material.
#ifdef VORK_PATH_SURFACE_SLANG_OUTLINE
[noinline]
#endif
HitSurface dielectric_point<P:IProgram,G:IHitGeometry,let need_shadow_offset:bool=true,let load_attributes:bool=true>(G g,DielectricHit h,float3 direction,float2 pixel) {
    let gradient=P.gradient_material(h.object);
    if(h.field) return field_point(h.object,h.field_hit,direction,pixel,gradient);
    HitTriangle triangle;
#ifdef VORK_NATIVE_CURVES
    if(h.barycentrics.x == -2.) {
        float2 weights;
        triangle=dielectric_curve<G>(g,h,direction,weights);
        h.barycentrics=weights;
    } else
#endif
#ifndef VORK_NO_PROCEDURAL_HITS
    if(dielectric_gaussian<G>(g,h)) {
        triangle=gaussian_triangle<G>(g,h.instance,h.primitive,h.object,h.world_to_object,h.gaussian_point);
        h.barycentrics=float2(0.);
    } else
#endif
    {
        triangle=hit_triangle<G,need_shadow_offset,load_attributes>(g,h.instance,h.primitive,h.object,h.world_to_object);
    }
    var point=triangle_point<need_shadow_offset,load_attributes>(triangle,h.primitive,h.barycentrics,direction,pixel,gradient);
    point.k.material_filter=float3(0.);
    return point;
}
// Compact boundary hit: carries only world position, geometric face, optical
// boundary descriptor, and minimal hair/curve exit metadata without keeping a
// full HitSurface/Closure/Varying live across contact traversal or attenuation.
struct BoundaryHit {
    float3 world;
    float3 face;
    uint object;
    bool entering;
    bool covers_side;
    bool is_hair;
    float tangent_sign;
    PathBoundary boundary;
};
float3x3 boundary_triangle_positions<G:IHitGeometry>(G g, uint instance, uint primitive) {
    let r = g.word(instance * REG_RAY_SLOT_WORDS + 2u);
    let tr = hit_triangle_record<G>(g, r);
    float3 p[3];
#ifndef VORK_NO_POINTS
    if (hit_point_row<G>(g, r) || hit_points<G>(g, r) != REG_HIT_TRIANGLE_POINTS_NONE) {
        [ForceUnroll] for (uint corner = 0u; corner < 3u; corner++) {
            let ca = hit_compact_point_address<G>(g, r, tr, primitive, corner);
            p[corner] = hit_compact_point_corner<G>(g, tr, ca).position;
        }
        return float3x3(p[0], p[1], p[2]);
    }
#endif
    [ForceUnroll] for (uint corner = 0u; corner < 3u; corner++) {
        let ca = hit_ordinary_corner_address<G>(g, r, tr, primitive, corner);
        p[corner] = hit_ordinary_position<G>(g, tr, ca);
    }
    return float3x3(p[0], p[1], p[2]);
}
// Fast geometry-only reconstruction for triangle hits with proven optical words
// (REG_FLAG_CONSTANT_BOUNDARY). Avoids loading UVs, tangents, normals, colors,
// shadow-terminator offsets, and full HitSurface/Closure storage.
BoundaryHit optical_boundary_hit<G:IHitGeometry>(G g, DielectricHit hit, float3 direction, uint2 tables) {
    BoundaryHit h = {};
    let p = boundary_triangle_positions<G>(g, hit.instance, hit.primitive);
    let b = finite_barycentrics(hit.barycentrics);
    let world = finite_triangle_world(p[0], p[1], p[2], b, object_model(hit.object));
    let raw_face = cross(p[1] - p[0], p[2] - p[0]);
    var obj_face = finite_unit_normal(raw_face, float3(0.));
    if (dot(obj_face, obj_face) == 0.) {
        let r_tri = g.word(hit.instance * REG_RAY_SLOT_WORDS + 2u);
#ifndef VORK_NO_POINTS
        if (hit_points<G>(g, r_tri) != REG_HIT_TRIANGLE_POINTS_NONE) {
            obj_face = float3(0., 0., 1.);
        } else
#endif
        {
            let tr = hit_triangle_record<G>(g, r_tri);
            let ca = hit_ordinary_corner_address<G>(g, r_tri, tr, hit.primitive, 0u);
            obj_face = hit_ordinary_normal<G>(g, tr, ca);
        }
    }
    let world_face = finite_unit_normal(mul(obj_face, (float3x3)hit.world_to_object), float3(0., 0., 1.));
    h.world = world;
    h.object = hit.object;
    h.entering = dot(world_face, direction) < 0.;
    h.face = h.entering ? world_face : -world_face;
    h.covers_side = material_covers_side<Unspecialized>(hit.object, h.entering);
    let r = material_record(hit.object);
    let record = material_records[r];
    let material = g.word(hit.instance * REG_RAY_SLOT_WORDS + 1u);
    let solid = instance_solid<G>(g, hit.instance, tables);
    float specular_ior, specular_weight, dispersion_scale, dispersion_abbe, transmission_depth;
    float3 transmission_color;
    if (record.tag.x == 0u) {
        specular_ior = material_value(r, MATERIAL_SPECULAR_IOR_WORD);
        specular_weight = material_value(r, MATERIAL_SPECULAR_WEIGHT_WORD);
        dispersion_scale = material_value(r, MATERIAL_TRANSMISSION_DISPERSION_SCALE_WORD);
        dispersion_abbe = material_value(r, MATERIAL_TRANSMISSION_DISPERSION_ABBE_NUMBER_WORD);
        transmission_color = material_constant_color(r, MATERIAL_TRANSMISSION_COLOR_WORD);
        transmission_depth = material_value(r, MATERIAL_TRANSMISSION_DEPTH_WORD);
    } else {
        let at = record.tag.w - 2u - OPTICAL_WORDS;
        specular_ior = asfloat(material_words[at + OPTICAL_IOR]);
        specular_weight = asfloat(material_words[at + OPTICAL_SPECULAR_WEIGHT]);
        dispersion_scale = asfloat(material_words[at + OPTICAL_DISPERSION_SCALE]);
        dispersion_abbe = asfloat(material_words[at + OPTICAL_DISPERSION_ABBE]);
        transmission_color = asfloat(uint3(
            material_words[at + OPTICAL_TRANSMISSION_COLOR],
            material_words[at + OPTICAL_TRANSMISSION_COLOR + 1u],
            material_words[at + OPTICAL_TRANSMISSION_COLOR + 2u]));
        transmission_depth = asfloat(material_words[at + OPTICAL_TRANSMISSION_DEPTH]);
    }
    var boundary = path_boundary_optical(solid, material, specular_ior, specular_weight,
        dispersion_scale, dispersion_abbe, transmission_color, transmission_depth,
        record.tag.z & REG_FLAG_GLTF_DIELECTRIC_SPECULAR);
    if (record.tag.x == 0u && material_has_interior_medium(material)) boundary.attenuation.depth = 0.;
    h.boundary = boundary;
    return h;
}
HitSurface dielectric_surface<V:IVariant,P:IProgram,G:IHitGeometry,let decode_table:bool=true>(G g,DielectricHit h,float3 direction,float2 pixel,Lobe lobe) {
    var point=dielectric_point<P,G>(g,h,direction,pixel);
    point.s=surface_at<V,P,decode_table>(point.v,point.entering,-direction,point.k,lobe);
    if(!point.entering) point.face=-point.face;
    return point;
}
#ifdef VORK_NATIVE_CURVES
DielectricHit merge_curve_hits<V:IVariant,P:IProgram,G:IHitGeometry>(G g,RaytracingAccelerationStructure scene,
        DielectricHit closest,RayDesc ray,uint mask,uint only_object,float2 footprint) {
    if(closest.t>=0.) ray.TMax=min(ray.TMax,closest.t);
    SurfaceQuery query;
    query.TraceRayInline(scene,RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_SKIP_TRIANGLES,mask,ray);
    var crossings=curve_crossing_state();
    let crossing_limit=ray_query_crossing_allowance();
    var progress=ray_query_progress(crossing_limit);
    for(uint trips=0u;crossings.pending>=0. || query.Proceed();trips++) {
        if(ray_query_exhausted(trips,crossing_limit,REG_LOOP_SITE_DIELECTRIC_CURVE,progress)) return closest;
        ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
        if(query.CandidateType()!=CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
        DielectricHit h={};
        h.object=query.CandidateInstanceID();
        if((only_object!=~0u && h.object!=only_object) || !catcher_keeps(h.object)) continue;
        h.instance=query.CandidateInstanceIndex();
        uint record;
        if(!curve_geometry_record<G>(g,h.instance,record)) continue;
        if(!decode_curve_candidate(g,record,query,ray,crossings,h.primitive,h.barycentrics,h.t)) continue;
        h.gaussian_point=ray.Origin+h.t*ray.Direction;
        h.world_to_object=query.CandidateWorldToObject3x4();
        let point=dielectric_surface<V,P,G>(g,h,ray.Direction,footprint,Lobe(0u,0.));
        if(point.s.discarded || point.s.closure.geometry_opacity<=0.) continue;
        closest=h;ray.TMax=h.t;crossings.pending=-1.;
    }
    return closest;
}
#endif
void path_boundary_error(uint code, uint object) {
    InterlockedMax(shader_errors[0],code);InterlockedMin(shader_errors[1],object);
}
void boundary_overflow<let N:uint>(PathOccupancy<N> state,uint object) {
    path_boundary_error(REG_PATH_BOUNDARY_OVERFLOW,object);
    InterlockedMin(shader_errors[16],object);
    if(state.count>0u) InterlockedMin(shader_errors[17],state.at(state.count-1u).object);
    if(state.count>1u) InterlockedMin(shader_errors[18],state.at(state.count-2u).object);
    InterlockedAdd(shader_errors[19],1u);
}
void path_cross<let N:uint>(inout PathOccupancy<N> state, PathBoundary boundary, bool entering) {
    if (!state.cross(boundary,entering)) {boundary_overflow(state,boundary.object);}
}
// The solid a ray instance bounds, or 0xffffffff.
uint instance_solid<G:IHitGeometry>(G g,uint instance,uint2 tables) {
    let identity=g.word(tables.x+instance);
    return identity==REG_RAY_OPAQUE_SOLID_OWNER ? 0xffffffffu : identity;
}
// Side admission retains every patch of an installed possible solid, even if
// its evaluated transmission is zero. Occupancy still uses boundary IDs above.
bool instance_has_solid_owner<G:IHitGeometry>(G g,uint instance,uint2 tables) {return g.word(tables.x+instance)!=0xffffffffu;}
// A solid's words (REG_PATH_SOLID_WORDS): object-space lo.xyz, hi.xyz, then
// the object row whose transform (the TLAS instance's) places them.
uint solid_words(uint solid,uint2 tables) {return tables.y+solid*REG_PATH_SOLID_WORDS;}
float3 solid_lo<G:IHitGeometry>(G g,uint at) {return asfloat(uint3(g.word(at),g.word(at+1u),g.word(at+2u)));}
float3 solid_hi<G:IHitGeometry>(G g,uint at) {return asfloat(uint3(g.word(at+3u),g.word(at+4u),g.word(at+5u)));}
float3x4 solid_world_to_object<G:IHitGeometry>(G g,uint at) {return (float3x4)object_normal(g.word(at+6u));}
// Whether a solid's bounds, placed by world_to_object (camera containment has
// it from the ray query), can hold world, with the f32 error of that affine
// transform. passes::path::placed_bounds (and its test's copy of this margin)
// pads install bounds to hold every point this lets in. Unbounded solids
// (±inf) hold every point; a placement without an inverse (NaN) is no
// evidence against holding it.
bool solid_bounds_hold<G:IHitGeometry>(G g,uint solid, float3x4 world_to_object, float3 world,uint2 tables) {
    let at=solid_words(solid,tables);
    return local_bounds_hold(world_to_object,solid_lo<G>(g,at),solid_hi<G>(g,at),world);
}
// The tracked set can hold a solid the path left without crossing its
// boundary, where rounding loses an exit hit. A path is never inside a solid
// beyond its bounds, so at each hit, before its segment is attenuated or its
// interface resolved, drop the tracked solids whose bounds cannot hold the hit
// point (a hit on a solid's own surface is within them). The set keeps its
// order, so the owner among the others is unchanged. This is a conservative
// rejection only; actual membership is established by geometric crossings.
void reconcile_occupancy<G:IHitGeometry,let N:uint>(G g,inout PathOccupancy<N> state, float3 world, uint hit_solid,uint2 tables) {
    for (var slot=state.count;slot>0u;slot--) {
        let solid=state.object_at(slot-1u);
        if (solid!=hit_solid && !solid_bounds_hold<G>(g,solid,solid_world_to_object<G>(g,solid_words(solid,tables)),world,tables)) {state.remove(slot-1u);}
    }
}
// Occupancy describes the volume, independently of the stochastic surface lobe.
// A heterogeneous interface mixture with conflicting volumes is ambiguous;
// reject it instead of making camera-inside state depend on the selected lobe.
void validate_boundary<V:IVariant,P:IProgram,let first_known:bool=false>(Varying v,bool entering,Coordinates k,Surface s) {
    let c=s.closure;
    if (P.lobes && s.lobes>1u) {
        for (var i=0u;i<s.lobes;i++) {
            // Preserve the diagnostic even for a non-reflexive (NaN) field.
            var other=c;
#ifndef VORK_PROGRAM_TRACE
            if(!first_known || i!=0u)
#endif
            {other=surface_at<V,P>(v,entering,s.view,k,Lobe(i,0.)).closure;}
            if (other.geometry_thin_walled!=c.geometry_thin_walled || other.specular_ior!=c.specular_ior || optical_ior_weight(other)!=optical_ior_weight(c) || other.transmission_dispersion_scale!=c.transmission_dispersion_scale || other.transmission_dispersion_abbe_number!=c.transmission_dispersion_abbe_number || any(other.transmission_color!=c.transmission_color) || other.transmission_depth!=c.transmission_depth) {path_boundary_error(REG_PATH_BOUNDARY_AMBIGUOUS,v.object);}
        }
    }
}
PathBoundary boundary_descriptor<V:IVariant,P:IProgram,G:IHitGeometry,let first_known:bool=false>(G g,DielectricHit hit, float3 direction, HitSurface h,uint2 tables,float2 pixel,bool sampled=false) {
    if (!sampled) validate_boundary<V,P,first_known>(h.v,h.entering,h.k,h.s);
    let material = g.word(hit.instance*REG_RAY_SLOT_WORDS+1u);
    var boundary = path_boundary(instance_solid<G>(g,hit.instance,tables),h.s.closure,material);
    if(material_records[material].tag.x==0u && material_has_interior_medium(material)) boundary.attenuation.depth=0.;
    return boundary;
}
// A transaction in the existing set: retain exited descriptors until the BSDF
// decides, and provisionally insert entries. Only interiors and contacts at
// this point need storage; scene-wide candidate counts never size this set.
// Transaction tags live beside the existing descriptors, including spills.
// 0: untouched, 1: exit, 2: provisional entry, 3: absent exit, 4: unchanged.
// The absent-exit marker deduplicates open-surface contacts without making that
// solid an optical owner. It is removed on both transmission and reflection.
struct BoundaryEvent<let N:uint> {
    uint count;
    bool has_absent_exit;
    bool exhausted;
    float3 contact_error;
    uint change(PathOccupancy<N> state,uint object) {
        let slot=state.find(object);return slot<state.count ? state.tag(slot)&3u : 0u;
    }
    bool contains(PathOccupancy<N> state,uint object) {
        let slot=state.find(object);return slot<state.count && state.tag(slot)!=0u;
    }
    [mutating] void add(inout PathOccupancy<N> state,PathBoundary b,bool entering) {
        var slot=state.find(b.object);
        let existed=slot<state.count;
        if(!existed) slot=state.insert_boundary<MaterialBoundaryPriority>(b);
        if(slot==state.count) {
            exhausted=true;
            boundary_overflow(state,b.object);
            return;
        }
        has_absent_exit=has_absent_exit || (!entering && !existed);
        state.set_tag(slot,entering ? (existed ? 4u : 2u) : (existed ? 1u : 3u));count++;
    }
    void order_entries(inout PathOccupancy<N> state) {
        // Absent exits were retained only for candidate deduplication. Remove
        // them before ordering entries so they cannot split an equal-priority
        // run and change the deterministic last-entered owner.
        if(has_absent_exit) {
            for(var slot=state.count;slot>0u;slot--) {if(state.tag(slot-1u)==3u) state.remove(slot-1u);}
        }
        if(count<=1u) return;
        for(uint i=1u;i<state.count;i++) {
            let e=state.entry(i);if(e.tag!=2u) continue;
            var slot=i;
            while(slot>0u) {
                let previous=state.entry(slot-1u);
                if(boundary_priority(previous.boundary)!=boundary_priority(e.boundary) || previous.boundary.object<e.boundary.object || previous.tag!=2u) break;
                state.set_entry(slot,previous);slot--;
            }
            state.set_entry(slot,e);
        }
        state.resolve_iors();
    }
    PathBoundary owner(PathOccupancy<N> state) {
        for(var slot=state.count;slot>0u;slot--) {
            let e=state.entry(slot-1u);if(e.tag!=1u && e.tag!=3u) return e.boundary;
        }
        return path_air();
    }
    void finish(inout PathOccupancy<N> state,bool transmitted) {
        if(N==sparse_path_boundaries) {state.finish_sparse(transmitted);return;}
        for(var slot=state.count;slot>0u;slot--) {
            let kind=state.tag(slot-1u);
            if(kind==3u || kind==(transmitted ? 1u : 2u)) state.remove(slot-1u);
            else state.set_tag(slot-1u,0u);
        }
    }
};
// Resume within the existing hit-position uncertainty, excluding processed
// primitives. Native intersections of a shared face can differ by many t ULPs
// (large triangles, oblique rays); never offset through that interval.
// Every gathered solid must hold the same hit point under the existing bounds
// test, rejecting separated boxes without inferring geometric containment.
// Deduplicate solids and order simultaneous entries
// by solid identity so last-entered ties do not depend on hardware traversal.
float boundary_distance_error(float3 error,float3 face,float3 direction) {
    return dot(abs(face),error)/max(abs(dot(face,direction)),REG_FP32_GAMMA7);
}
// Conservative upper bound on any contacting neighbor's surface position error
// at `world`. Disjoint solids carry 0 so `boundary_contact_possible` skips them
// in O(1) without enlarging their search interval.
float3 boundary_search_error<G:IHitGeometry>(G g,uint solid,float3 world,float3 error,uint2 tables) {
    let count=g.word(tables.y-1u);
    if(count<=1u) return error;
    let extra=asfloat(g.word(tables.y+count*(REG_PATH_SOLID_WORDS+1u)+solid));
    if(extra<=0.) return error;
    return error+float3(extra)+(4.*REG_FP32_GAMMA7)*abs(world);
}
// Only reject traversal outside conservative static surface bounds. Closure
// uncertainty can make a medium unbounded without making its surface infinite.
// Each solid carries a conservative Chebyshev clearance to all other solids so
// disjoint scenes skip the contact ray query in O(1) even past eight solids.
bool boundary_contact_possible<G:IHitGeometry>(G g,uint solid,float3 world,float3 interval,uint2 tables) {
    let count=g.word(tables.y-1u);
    if(count<=1u) return false;
    let clearance=asfloat(g.word(tables.y+count*REG_PATH_SOLID_WORDS+solid));
    if(max(interval.x,max(interval.y,interval.z))<clearance) return false;
    if(count>8u) return true;
    for(uint i=0u;i<count;i++) {
        if(i==solid) continue;
        let at=tables.y+count*(REG_PATH_SOLID_WORDS+2u)+i*6u;
        if(!any(world+interval<solid_lo<G>(g,at)) && !any(world-interval>solid_hi<G>(g,at))) return true;
    }
    return false;
}
// Containment and coincident contacts resolve the first geometric boundary
// in the interval. Point discs and Gaussian captures have no solid interior.
bool dielectric_candidate<G:IHitGeometry>(G g,RaytracingAccelerationStructure scene,inout SurfaceQuery query,
        uint mask,RayDesc ray,out RayIntersection candidate,out float distance) {
#if !defined(VORK_NO_PROCEDURAL_HITS) && !defined(VORK_CONSTANT_BOUNDARY_ONLY)
    if(query.CandidateType()==CANDIDATE_PROCEDURAL_PRIMITIVE) {
        let instance=query.CandidateInstanceIndex();
        let record=instance_hit_record<G>(g,instance);
        if(hit_geometry_kind<G>(g,record)==REG_HIT_KIND_SPHERE) {
            let primitive=query.CandidatePrimitiveIndex();
            candidate=RayIntersection(instance,query.CandidateInstanceID(),primitive,float2(-1.,0.));
            let pose=point_pose<G>(g,record,primitive);
            return intersect_point_sphere(pose.xyz,pose.w,query.CandidateObjectRayOrigin(),query.CandidateObjectRayDirection(),
                ray.TMin,ray.TMax,distance);
        }
    }
#endif
    return decode_surface_candidate(g,query,ray,candidate,distance);
}
bool boundary_contact_candidate<V:IVariant,P:IProgram,G:IHitGeometry>(G g, DielectricHit hit, float3 direction,
    uint2 tables, float2 pixel, Lobe contact_lobe, out PathBoundary b, out bool entering) {
    let cand_flags = material_records[material_record(hit.object)].tag.z;
    if (!hit.field && hit.barycentrics.x >= 0.
        && (cand_flags & (REG_FLAG_CONSTANT_BOUNDARY | REG_FLAG_FULL_COVERAGE))
            == (REG_FLAG_CONSTANT_BOUNDARY | REG_FLAG_FULL_COVERAGE)) {
        let bh = optical_boundary_hit<G>(g, hit, direction, tables);
        if (!bh.covers_side) { b = {}; entering = false; return false; }
        b = bh.boundary;
        entering = bh.entering;
        return true;
    }
#ifdef VORK_CONSTANT_BOUNDARY_ONLY
    b = {}; entering = false;
    return false;
#else
    var h = dielectric_point<P, G, false, true>(g, hit, direction, pixel);
    let r = material_record(hit.object);
    let record = material_records[r];
    if (record.tag.x != 0u) {
        h.s = surface_at<V, P, false>(h.v, h.entering, -direction, h.k, contact_lobe);
    } else {
        let context = surface_material_context(h.v, h.k);
        var c = material_boundary_inputs<V>(r, context);
        c.geometry_opacity = material_opacity<V>(h.v, context);
#ifndef VORK_NO_GLTF_TINT
        c.gltf_flags = record.tag.z & (REG_FLAG_VERTEX_COLOR | REG_FLAG_GLTF_DIELECTRIC_SPECULAR);
#endif
        h.s.closure = c;
        h.s.discarded = !material_covers_side<V>(h.v, h.entering);
        h.s.lobes = 1u;
        h.s.weight = 1.;
    }
    if (!h.entering) h.face = -h.face;
    if (h.s.discarded || !(h.s.closure.geometry_opacity > 0.) || h.s.closure.geometry_thin_walled || !(h.s.closure.transmission_weight > 0.)) {
        b = {}; entering = false;
        return false;
    }
    b = boundary_descriptor<V, P, G, true>(g, hit, direction, h, tables, pixel, contact_lobe.index == LOBE_PICK);
    entering = h.entering;
    return true;
#endif
}
BoundaryEvent<N> boundary_event<V:IVariant,P:IProgram,G:IHitGeometry,let N:uint,let defer_single:bool=false>(G g,
    RaytracingAccelerationStructure scene,float3 origin,float3 direction,DielectricHit first,float3 world,float3 error,float3 face,
    PathBoundary boundary,bool entering,inout PathOccupancy<N> state,uint2 tables,float2 pixel,uint mask VORK_WORK_PARAMETER, Lobe contact_lobe=Lobe(0u,0.)) {
    BoundaryEvent<N> event={};
    if(N==0u) {path_cross(state,boundary,entering);return event;}
    if(!defer_single) event.add(state,boundary,entering);
#ifdef VORK_NO_BOUNDARY_CONTACTS
    return event;
#else
    if(event.exhausted || N<=1u || first.t<0.) return event;
    let search_error=boundary_search_error<G>(g,boundary.object,world,error,tables);
    let distance_error=boundary_distance_error(search_error,face,direction);
    if(!boundary_contact_possible<G>(g,boundary.object,world,search_error+abs(direction)*distance_error,tables)) return event;
    let maximum=min(REG_FP32_MAX,first.t+distance_error);
    RayDesc ray;
    ray.Origin=origin;ray.Direction=direction;ray.TMin=max(0.,first.t-distance_error);
    ray.TMax=asfloat(min(asuint(REG_FP32_MAX),asuint(maximum)+1u));
    SurfaceQuery query;
    query.TraceRayInline(scene,RAY_FLAG_FORCE_NON_OPAQUE,mask,ray);
    let candidate_limit=ray_query_candidate_allowance();
    var progress=ray_query_progress(candidate_limit);
    let first_w2o=solid_world_to_object<G>(g,solid_words(boundary.object,tables));
    for(uint trips=0u;query.Proceed();trips++) {
        if(ray_query_exhausted(trips,candidate_limit,REG_LOOP_SITE_DIELECTRIC_CONTACT,progress)) {event.exhausted=true;return event;}
        ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
#ifdef VORK_MEDIUM_WORK_LIMIT
        if(!medium_work_step(medium_work)) break;
#endif
        RayIntersection candidate;
        float distance;
        if(!dielectric_candidate(g,scene,query,mask,ray,candidate,distance) || distance>maximum) continue;
        let instance=candidate.instance_index;let primitive=candidate.primitive_index;
        if(instance==first.instance && primitive==first.primitive) continue;
        let identity=instance_solid<G>(g,instance,tables);
        let cand_object=query.CandidateInstanceID();
        if(identity==0xffffffffu || !catcher_keeps(cand_object)) continue;
        if(identity==boundary.object || (event.count!=0u && event.contains(state,identity))) continue;
        let cand_error=surface_position_error(cand_object,world);
        let pair_distance_error=boundary_distance_error(error+cand_error,face,direction);
        if(abs(distance-first.t)>pair_distance_error) continue;
        let cand_w2o=query.CandidateWorldToObject3x4();
        let cand_world=origin+ray.Direction*distance;
        if(!solid_bounds_hold<G>(g,identity,cand_w2o,world,tables)
            && !solid_bounds_hold<G>(g,boundary.object,first_w2o,cand_world,tables)) continue;
        DielectricHit hit={};
        hit.t=first.t;hit.instance=instance;hit.primitive=primitive;hit.object=cand_object;
        hit.barycentrics=candidate.barycentrics;hit.world_to_object=cand_w2o;
#if !defined(VORK_NO_PROCEDURAL_HITS) || defined(VORK_NATIVE_CURVES)
        hit.gaussian_point=cand_world;
#endif
#ifdef VORK_MEDIUM_WORK_LIMIT
        if(!medium_work_step(medium_work)) break;
#endif
        PathBoundary b;
        bool cand_entering;
        if(!boundary_contact_candidate<V,P,G>(g,hit,direction,tables,pixel,contact_lobe,b,cand_entering)) continue;
        // A staged lone crossing needs no tagged transaction. Start one only
        // once a second distinct solid passes the normal contact tests.
        if(defer_single && event.count==0u) {
            event.add(state,boundary,entering);
            if(event.exhausted) return event;
        }
        event.add(state,b,cand_entering);
        event.contact_error=max(event.contact_error,cand_error);
        if(event.exhausted) return event;
    }
    event.order_entries(state);
    return event;
#endif
}
// Retain only proven interiors, in deterministic priority/exit order.
void camera_interior<let N:uint>(inout PathOccupancy<N> state,PathBoundary b,float distance) {
    BoundaryEntry e={};e.boundary=b;e.exit_distance=distance;
    if(!state.append(e)) {boundary_overflow(state,b.object);return;}
    var slot=state.count-1u;
    while(slot>0u) {
        let previous=state.entry(slot-1u);let p=previous.boundary;
        if(boundary_priority(p)<boundary_priority(b) ||
           (boundary_priority(p)==boundary_priority(b) &&
            (previous.exit_distance>distance || (previous.exit_distance==distance && p.object<b.object)))) break;
        state.set_entry(slot,previous);slot--;
    }
    state.set_entry(slot,e);
    state.resolve_iors();
}
// Nearest crossing of one solid identity on the containment ray.
struct CameraCrossing {uint identity;float t;uint instance;uint object;uint primitive;float2 barycentrics;};
interface ICameraCrossings {
    CameraCrossing read(uint i);
    [mutating] void write(uint i, CameraCrossing c);
}
// Raster evaluates its authored programs inline.
struct CameraLocalCrossings : ICameraCrossings {
    CameraCrossing records[REG_CAMERA_SOLID_BATCH];
    CameraCrossing read(uint i) { return records[i]; }
    [mutating] void write(uint i, CameraCrossing c) { records[i]=c; }
}
// The path material caller keeps pending crossings in its queue's scratch.
struct CameraBufferedCrossings : ICameraCrossings {
    RWStructuredBuffer<uint> words;
    uint base;
    __init(RWStructuredBuffer<uint> words, uint base) {
        this.words=words;
        this.base=base;
    }
    CameraCrossing read(uint i) {
        let at=base+i*PATH_CAMERA_CROSSING_WORDS;
        return CameraCrossing(words[PATH_CAMERA_CROSSING_IDENTITY(at)],
            asfloat(words[PATH_CAMERA_CROSSING_DISTANCE(at)]),words[PATH_CAMERA_CROSSING_INSTANCE(at)],
            words[PATH_CAMERA_CROSSING_OBJECT(at)],words[PATH_CAMERA_CROSSING_PRIMITIVE(at)],
            asfloat(uint2(words[PATH_CAMERA_CROSSING_BARYCENTRIC_X(at)],words[PATH_CAMERA_CROSSING_BARYCENTRIC_Y(at)])));
    }
    [mutating] void write(uint i, CameraCrossing c) {
        let at=base+i*PATH_CAMERA_CROSSING_WORDS;
        words[PATH_CAMERA_CROSSING_IDENTITY(at)]=c.identity;
        words[PATH_CAMERA_CROSSING_DISTANCE(at)]=asuint(c.t);
        words[PATH_CAMERA_CROSSING_INSTANCE(at)]=c.instance;
        words[PATH_CAMERA_CROSSING_OBJECT(at)]=c.object;
        words[PATH_CAMERA_CROSSING_PRIMITIVE(at)]=c.primitive;
        words[PATH_CAMERA_CROSSING_BARYCENTRIC_X(at)]=asuint(c.barycentrics.x);
        words[PATH_CAMERA_CROSSING_BARYCENTRIC_Y(at)]=asuint(c.barycentrics.y);
    }
}
// One containment traversal: the nearest crossing of each of the smallest
// batch of identities at or above `first` whose bounds hold the origin.
struct CameraBatch<S:ICameraCrossings> {
    S nearest;
    uint kept;
    bool deferred;
    bool exhausted;
    [mutating] void walk<G:IHitGeometry>(G g,RaytracingAccelerationStructure scene,float3 origin,float3 direction,uint2 tables,uint first VORK_WORK_PARAMETER) {
        kept=0u;deferred=false;exhausted=false;
        RayDesc ray;ray.Origin=origin;ray.Direction=direction;ray.TMin=0.;ray.TMax=REG_FP32_MAX;
        SurfaceQuery query;
        query.TraceRayInline(scene,RAY_FLAG_FORCE_NON_OPAQUE,255u,ray);
        let candidate_limit=ray_query_candidate_allowance();
        var progress=ray_query_progress(candidate_limit);
        for(uint trips=0u;query.Proceed();trips++) {
            // The probe runs to infinity and reports every primitive it crosses,
            // solid or not; advancing budget exhaustion retries with a larger budget.
            if(ray_query_exhausted(trips,candidate_limit,REG_LOOP_SITE_DIELECTRIC_INTERIOR,progress)) {exhausted=true;return;}
            ray_query_observe(progress,trips,query.CandidateInstanceIndex(),query.CandidatePrimitiveIndex());
#ifdef VORK_MEDIUM_WORK_LIMIT
            if(!medium_work_step(medium_work)) break;
#endif
            if(!catcher_keeps(query.CandidateInstanceID())) continue;
            let instance=query.CandidateInstanceIndex();
            let identity=instance_solid<G>(g,instance,tables);
            if(identity==0xffffffffu || identity<first) continue;
            if(!solid_bounds_hold<G>(g,identity,query.CandidateWorldToObject3x4(),origin,tables)) continue;
            // A full batch holds its smallest identities; larger ones wait.
            if(kept==REG_CAMERA_SOLID_BATCH) {
                if(identity>nearest.read(kept-1u).identity) {deferred=true;continue;}
            }
            RayIntersection candidate;
            float distance;
            if(!dielectric_candidate(g,scene,query,255u,ray,candidate,distance)) continue;
            // Kept in identity order: find this identity or where it goes.
            var slot=kept;
            bool replace=false;
            for(uint i=0u;i<kept;i++) {
                let previous=nearest.read(i);
                if(previous.identity<identity) continue;
                slot=i;
                replace=previous.identity==identity;
                if(replace && distance>=previous.t) slot=~0u;
                break;
            }
            if(slot==~0u) continue;
            if(!replace) {
                // A full batch gives up its largest identity to a later walk.
                if(kept==REG_CAMERA_SOLID_BATCH) deferred=true; else kept++;
                for(uint i=kept-1u;i>slot;i--) nearest.write(i,nearest.read(i-1u));
            }
            CameraCrossing c;c.identity=identity;c.t=distance;c.instance=instance;c.object=query.CandidateInstanceID();
            c.primitive=candidate.primitive_index;c.barycentrics=candidate.barycentrics;
            nearest.write(slot,c);
        }
    }
};
// Retain a crossing's solid if the origin lies inside it: its nearest boundary
// on the ray is an exit of a transmissive, not thin-walled surface. Each
// sample evaluates the surface with its own lobe.
void camera_crossing<V:IVariant,P:IProgram,G:IHitGeometry,let N:uint>(inout PathOccupancy<N> state,G g,CameraCrossing c,float3 origin,float3 direction,uint2 tables,float2 pixel,Lobe contact_lobe) {
    DielectricHit hit={};hit.t=c.t;hit.instance=c.instance;hit.object=c.object;
    hit.primitive=c.primitive;hit.barycentrics=c.barycentrics;
#if !defined(VORK_NO_PROCEDURAL_HITS) || defined(VORK_NATIVE_CURVES)
    hit.gaussian_point=origin+direction*c.t;
#endif
    hit.world_to_object=(float3x4)object_normal(c.object);
    let h=dielectric_surface<V,P,G>(g,hit,direction,pixel,contact_lobe);
    if(h.entering || h.s.closure.geometry_thin_walled || h.s.closure.transmission_weight<=0.) return;
    camera_interior(state,boundary_descriptor<V,P,G,true>(g,hit,direction,h,tables,pixel,contact_lobe.index==LOBE_PICK),hit.t);
}
// Walk the containment ray in batches until a walk meets no identity beyond
// its batch: m crossed solids cost ceil(m/REG_CAMERA_SOLID_BATCH) traversals.
void camera_walks<V:IVariant,P:IProgram,G:IHitGeometry,let N:uint,S:ICameraCrossings>(inout PathOccupancy<N> state,G g,RaytracingAccelerationStructure scene,float3 origin,float3 direction,uint2 tables,float2 pixel,uint solid_count,S storage VORK_WORK_PARAMETER,Lobe contact_lobe) {
    var first=0u;
    for(uint walks=0u;;walks++) {
        CameraBatch<S> batch;
        batch.nearest=storage;
        batch.walk<G>(g,scene,origin,direction,tables,first VORK_WORK_ARGUMENT);
        if(batch.exhausted) return;
        if(batch.deferred) first=batch.nearest.read(REG_CAMERA_SOLID_BATCH-1u).identity+1u;
        for(uint i=0u;i<batch.kept;i++) {
#ifdef VORK_MEDIUM_WORK_LIMIT
            if(!medium_work_step(medium_work)) return;
#endif
            camera_crossing<V,P,G,N>(state,g,batch.nearest.read(i),origin,direction,tables,pixel,contact_lobe);
        }
        if(!batch.deferred) return;
        // A deferring walk resolved a full batch, so at most solid_count/batch of them.
        if(loop_exhausted(walks,solid_count,REG_LOOP_SITE_SOLID_IDENTITY)) return;
    }
}
PathOccupancy<N> camera_occupancy<V:IVariant,P:IProgram,G:IHitGeometry,let N:uint,S:ICameraCrossings>(G g,RaytracingAccelerationStructure scene,float3 origin, float3 direction,uint2 tables,float2 pixel,uint field_offset,uint field_count,uint solid_count,S crossings VORK_WORK_PARAMETER, Lobe contact_lobe=Lobe(0u,0.),uint first_node=0u,uint row=0u,uint stride=0u,uint path_slot=0u) {
    PathOccupancy<N> state={};
    state.spill=first_node;state.limit=row;
#ifdef VORK_QUEUED_PATH
    state.stride=stride;
    state.path_slot=path_slot;
#endif
    if(N==0u) return state;
    // Bounds reject impossible interiors; they never establish containment.
    // Resolve each solid's nearest actual boundary before retaining a descriptor.
    // In particular, arbitrarily many separated deforming/open solids may have
    // infinite conservative bounds without consuming any interior-list slots.
    // Only identities the containment ray meets are enumerated, in batches:
    // a ray outside all finite bounds completes in one query, regardless of
    // the scene's solid count, and no scene-sized candidate set is retained.
    camera_walks<V,P,G,N,S>(state,g,scene,origin,direction,tables,pixel,solid_count,crossings VORK_WORK_ARGUMENT,contact_lobe);
    for(uint i=0u;i<field_count;i++) {
        let at=field_offset+i*3u;let instance=g.word(at);let object=g.word(at+1u);
        let identity=instance_solid<G>(g,instance,tables);
        if(!catcher_keeps(object) || (objects[object].metadata.y&~REG_OBJECT_IMPLICIT)==0u || collapsed_endpoint(objects[object].model) || identity==0xffffffffu || !solid_bounds_hold<G>(g,identity,(float3x4)object_normal(object),origin,tables)) continue;
        if(state.find(identity)<state.count) continue;
        let root=field_intersection<G>(g,g.word(at+2u),object,origin,direction,0.,REG_FP32_MAX);
        if(!root.found) continue;
        let h=field_surface<V,P>(object,root,direction,pixel,contact_lobe);
        if(h.entering || h.s.closure.geometry_thin_walled || h.s.closure.transmission_weight<=0.) continue;
        DielectricHit boundary_hit={};boundary_hit.instance=instance;boundary_hit.object=object;
        camera_interior(state,boundary_descriptor<V,P,G,true>(g,boundary_hit,direction,h,tables,pixel,contact_lobe.index==LOBE_PICK),root.t);
    }
    return state;
}
