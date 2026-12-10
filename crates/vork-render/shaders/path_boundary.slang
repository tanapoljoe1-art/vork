import loop_bound;
// Priority-ordered active interiors: a small inline list and reusable device spills.
import vork_constants;
import frame;
import closure;
import vork_material_table;
import vork_spectrum;
import vork_prelude;
__exported import dielectric_interface;
struct RgbMedium { float3 color; float depth; };
struct SampledMedium { float3 color; float depth; };
SampledMedium prepare_for_wavelength(RgbMedium rgb) {
    SampledMedium sampled={rgb.color,rgb.depth};
    sampled.color=spectral_reflectance(rgb.color,vork_path_wavelength);
    return sampled;
}
struct PathBoundary {
    uint object;
    uint medium; // Shared material-record handle; participating coefficients reuse it.
    float ior;
#ifndef VORK_UNIT_BOUNDARY_IOR
    float reference_ior;
    float specular_weight;
#endif
    float dispersion_scale;
    float dispersion_abbe;
    RgbMedium attenuation;
};
PathBoundary path_air() {PathBoundary air={};air.object=0xffffffffu;air.medium=0xffffffffu;air.ior=1.;
#ifndef VORK_UNIT_BOUNDARY_IOR
    air.reference_ior=1.;air.specular_weight=1.;
#endif
    air.attenuation.color=float3(1.);return air;}
PathBoundary path_boundary_optical(uint object, uint medium, float specular_ior, float specular_weight,
    float dispersion_scale, float dispersion_abbe, float3 transmission_color, float transmission_depth, uint gltf_flags) {
    PathBoundary b;b.object=object;b.medium=medium;
#ifdef VORK_UNIT_BOUNDARY_IOR
    b.ior=specular_ior;
#else
#if !defined(VORK_NO_GLTF_TINT) && !defined(VORK_OPENPBR_SPECULAR)
    let weight=(gltf_flags&REG_FLAG_GLTF_DIELECTRIC_SPECULAR)!=0u ? 1. : specular_weight;
#else
    let weight=specular_weight;
#endif
    b.specular_weight=weight;
    b.reference_ior=specular_ior;b.ior=dielectric_bulk_ior(b.reference_ior,b.specular_weight,1.);
#endif
    b.dispersion_scale=dispersion_scale;b.dispersion_abbe=dispersion_abbe;
    RgbMedium rgb={transmission_color,transmission_depth};
    b.attenuation=rgb;
    return b;
}
PathBoundary path_boundary(uint object, Closure c, uint medium=0xffffffffu) {
    PathBoundary b;b.object=object;b.medium=medium;
#ifdef VORK_UNIT_BOUNDARY_IOR
    b.ior=c.specular_ior;
#else
    b.specular_weight=optical_ior_weight(c);
    b.reference_ior=c.specular_ior;b.ior=dielectric_bulk_ior(b.reference_ior,b.specular_weight,1.);
#endif
    b.dispersion_scale=c.transmission_dispersion_scale;b.dispersion_abbe=c.transmission_dispersion_abbe_number;
    RgbMedium rgb={c.transmission_color,c.transmission_depth};
    b.attenuation=rgb;
    return b;
}
float boundary_ior(PathBoundary b) {return spectral_ior(b.ior,vork_path_wavelength,b.dispersion_scale,b.dispersion_abbe);}
float boundary_material_ior(Closure c,PathBoundary incident) {
    return dielectric_material_ior(c,path_segment(incident),vork_path_wavelength);
}
Closure boundary_closure(Closure c,PathBoundary incident,PathBoundary transmitted,bool solid) {
    let optical_incident=boundary_ior(incident);
    let optical_transmitted=solid ? boundary_ior(transmitted) : boundary_material_ior(c,incident);
#ifdef VORK_UNIT_BOUNDARY_IOR
    let reference=transmitted.ior;
#else
    let reference=transmitted.reference_ior;
#endif
    return dielectric_interface(c,optical_incident,solid ? reference : c.specular_ior,optical_transmitted/optical_incident);
}
// A nonparticipating solid still competes for priority. Its winning segment
// carries no volume owner, so it also displaces lower-priority interiors.
uint boundary_medium_owner(PathBoundary b) {
    return (frame.medium.w&2u)!=0u && material_has_interior_medium(b.medium) ? b.object : ~0u;
}
DielectricSegment path_segment(PathBoundary b) {DielectricSegment s;s.color=prepare_for_wavelength(b.attenuation).color;s.depth=b.attenuation.depth;s.ior=boundary_ior(b);s.reference_ior=b.ior;s.object=boundary_medium_owner(b);return s;}
float3 boundary_attenuation(PathBoundary b,float distance) {return segment_attenuation(path_segment(b),distance);}
// Priority is a material fact, addressed by the handle already in each medium;
// do not grow every live descriptor for a value used only at crossings.
interface IBoundaryPriority {static int priority(uint medium);}
struct MaterialBoundaryPriority : IBoundaryPriority {
    static int priority(uint medium) {
        if(medium==0xffffffffu) return 0;
        return asint(material_records[medium].extra.x);
    }
}
struct EqualBoundaryPriority : IBoundaryPriority {static int priority(uint medium) {return 0;}}
int boundary_priority(PathBoundary b) {return MaterialBoundaryPriority.priority(b.medium);}
// The inline list is small and independent of scene size. Additional active
// interiors use device storage, allocated only when a ray actually needs them.
// Bitmap allocation permits immediate reuse without a lock or ABA-prone free
// list. A slot belongs to exactly one invocation until that invocation frees it.
static const uint boundary_node_words=REG_PATH_BOUNDARY_NODE_WORDS;
void boundary_memory_fence() {
#ifdef VORK_METAL
    // Slang's DeviceMemoryBarrier lowers to a threadgroup execution barrier on
    // Metal. Allocation is divergent: order device accesses without waiting
    // for other invocations (Metal 3.2+, already required by supported Macs).
    __intrinsic_asm "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)";
#else
    DeviceMemoryBarrier();
#endif
}
uint boundary_heap_groups() {return shader_errors[REG_SHADER_DIAGNOSTICS_WORDS];}
uint boundary_node_at(uint node) {return REG_PATH_BOUNDARY_HEADER_WORDS+boundary_heap_groups()+(node-1u)*boundary_node_words;}
#ifdef VORK_QUEUED_PATH
// Staged path stores sparse per-path interior stacks in SoA layout across live
// slots so consecutive threads coalesce 4-byte reads/writes into 128-byte lines
// instead of striding by `interior_row * boundary_node_words` (up to 448+ bytes).
// 13 planes <= REG_PATH_BOUNDARY_NODE_WORDS (14), so every allocation fits in
// the existing interior arena with no extra memory.
static const uint sparse_entry_words = 13u;
uint sparse_boundary_base(uint copy, uint row, uint stride) {
    return REG_SHADER_DIAGNOSTICS_WORDS + REG_PATH_BOUNDARY_HEADER_WORDS + boundary_heap_groups()
        + copy * row * sparse_entry_words * stride;
}
#endif
// Raster interior lists claim individual bitmap bits.
uint boundary_allocate() {
    let groups=boundary_heap_groups();if(groups==0u) return 0u;
    uint first;InterlockedAdd(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+1],1u,first);first%=groups;
    for(uint i=0u;i<groups;i++) {
        let group=(first+i)%groups;uint used;
        InterlockedOr(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+REG_PATH_BOUNDARY_HEADER_WORDS+group],0u,used);
        uint available=~used;
        for(uint candidate=0u;;candidate++) {
            if(available==0u) break;
            if(loop_exhausted(candidate,REG_PATH_BOUNDARY_GROUP_NODES,REG_LOOP_SITE_BOUNDARY_BITMAP)) return 0u;
            let bit=firstbitlow(available);
            available &= available-1u;
            let mask=1u<<bit;
            uint previous;
            InterlockedOr(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+REG_PATH_BOUNDARY_HEADER_WORDS+group],mask,previous);
            if((previous&mask)==0u) {boundary_memory_fence();return group*REG_PATH_BOUNDARY_GROUP_NODES+bit+1u;}
        }
    }
    return 0u;
}
void boundary_free(uint node) {
    // Finish all accesses before another invocation can claim this slot.
    boundary_memory_fence();
    let slot=node-1u;
    InterlockedAnd(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+REG_PATH_BOUNDARY_HEADER_WORDS+slot/REG_PATH_BOUNDARY_GROUP_NODES],~(1u<<(slot%REG_PATH_BOUNDARY_GROUP_NODES)));
}
struct BoundaryEntry {PathBoundary boundary;uint tag;float exit_distance;};
// Each queued path has a contiguous row of `limit` descriptors in the arena.
// Its slot determines the base address, so only the count survives between
// launches. The host sizes rows by the most solids one point can hold
// (passes::path::Occupancy::interior_rows). Where unbounded solids make that
// bound unaffordable, a full row reports its width and collection redoes the
// frame with wider rows and fewer simultaneous paths.
static const uint sparse_path_boundaries = 0xffffffffu;
struct PathOccupancy<let overlap:uint> {
    static const bool can_spill=overlap>REG_PATH_BOUNDED_BOUNDARIES;
    static const uint capacity=overlap==sparse_path_boundaries ? overlap : (can_spill ? REG_PATH_REGISTER_BOUNDARIES : overlap);
    static const uint inline_count = capacity == sparse_path_boundaries ? 0u : capacity;
#ifndef VORK_QUEUED_PATH
    BoundaryEntry active[inline_count>0u ? inline_count : 1u];
#endif
    uint count;uint spill;uint limit;
#ifdef VORK_QUEUED_PATH
    uint stride;
    uint path_slot;
    uint sparse_row(uint index) { return spill + index * sparse_entry_words * stride; }
    BoundaryEntry entry(uint index) {
        let row = sparse_row(index);
        let m = row + path_slot * 2u;
        let p = row + 3u * stride + path_slot * 10u;
        BoundaryEntry e;
        e.boundary.object = shader_errors[m];
        e.boundary.medium = shader_errors[m + 1u];
        e.boundary.ior = asfloat(shader_errors[p]);
        e.boundary.dispersion_scale = asfloat(shader_errors[p + 1u]);
        e.boundary.dispersion_abbe = asfloat(shader_errors[p + 2u]);
        e.boundary.attenuation.color = asfloat(uint3(
            shader_errors[p + 3u],
            shader_errors[p + 4u],
            shader_errors[p + 5u]));
        e.boundary.attenuation.depth = asfloat(shader_errors[p + 6u]);
        e.tag = shader_errors[row + 2u * stride + path_slot];
        e.exit_distance = asfloat(shader_errors[p + 7u]);
#ifndef VORK_UNIT_BOUNDARY_IOR
        e.boundary.reference_ior = asfloat(shader_errors[p + 8u]);
        e.boundary.specular_weight = asfloat(shader_errors[p + 9u]);
#endif
        return e;
    }
    [mutating] void set_entry(uint index, BoundaryEntry e) {
        let row = sparse_row(index);
        let m = row + path_slot * 2u;
        let p = row + 3u * stride + path_slot * 10u;
        shader_errors[m] = e.boundary.object;
        shader_errors[m + 1u] = e.boundary.medium;
        shader_errors[row + 2u * stride + path_slot] = e.tag;
        shader_errors[p] = asuint(e.boundary.ior);
        shader_errors[p + 1u] = asuint(e.boundary.dispersion_scale);
        shader_errors[p + 2u] = asuint(e.boundary.dispersion_abbe);
        shader_errors[p + 3u] = asuint(e.boundary.attenuation.color.x);
        shader_errors[p + 4u] = asuint(e.boundary.attenuation.color.y);
        shader_errors[p + 5u] = asuint(e.boundary.attenuation.color.z);
        shader_errors[p + 6u] = asuint(e.boundary.attenuation.depth);
        shader_errors[p + 7u] = asuint(e.exit_distance);
#ifndef VORK_UNIT_BOUNDARY_IOR
        shader_errors[p + 8u] = asuint(e.boundary.reference_ior);
        shader_errors[p + 9u] = asuint(e.boundary.specular_weight);
#endif
    }
    PathBoundary at(uint index) {
        let row = sparse_row(index);
        let m = row + path_slot * 2u;
        let p = row + 3u * stride + path_slot * 10u;
        PathBoundary b;
        b.object = shader_errors[m];
        b.medium = shader_errors[m + 1u];
        b.ior = asfloat(shader_errors[p]);
        b.dispersion_scale = asfloat(shader_errors[p + 1u]);
        b.dispersion_abbe = asfloat(shader_errors[p + 2u]);
        b.attenuation.color = asfloat(uint3(
            shader_errors[p + 3u],
            shader_errors[p + 4u],
            shader_errors[p + 5u]));
        b.attenuation.depth = asfloat(shader_errors[p + 6u]);
#ifndef VORK_UNIT_BOUNDARY_IOR
        b.reference_ior = asfloat(shader_errors[p + 8u]);
        b.specular_weight = asfloat(shader_errors[p + 9u]);
#endif
        return b;
    }
    uint object_at(uint index) { return shader_errors[sparse_row(index) + path_slot * 2u]; }
    uint medium_at(uint index) { return shader_errors[sparse_row(index) + path_slot * 2u + 1u]; }
    [mutating] void set(uint index, PathBoundary b) { var e = entry(index); e.boundary = b; set_entry(index, e); }
    uint tag(uint index) { return shader_errors[sparse_row(index) + 2u * stride + path_slot]; }
    [mutating] void set_tag(uint index, uint value) {
        let address = sparse_row(index) + 2u * stride + path_slot;
        let previous = shader_errors[address];
        shader_errors[address] = value;
        let was_owner = previous != 1u && previous != 3u;
        let is_owner = value != 1u && value != 3u;
        if (was_owner != is_owner) resolve_iors_from(index);
    }
#else
    uint node(uint index) {
        if(capacity==sparse_path_boundaries) return spill+index;
        var result=spill;
        for(uint i=count-1u;i>index;i--) result=shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+boundary_node_at(result)];
        return result;
    }
    BoundaryEntry entry(uint index) {
        if(!can_spill || index<inline_count) {
            BoundaryEntry result={};
            [unroll] for(uint i=0u;i<inline_count;i++) {if(i==index) result=active[i];}
            return result;
        }
        let at=boundary_node_at(node(index));BoundaryEntry e;
        e.boundary.object=shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+1u];e.boundary.medium=shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+2u];
        e.boundary.ior=asfloat(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+3u]);
        e.boundary.dispersion_scale=asfloat(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+4u]);e.boundary.dispersion_abbe=asfloat(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+5u]);
        e.boundary.attenuation.color=asfloat(uint3(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+6u],shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+7u],shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+8u]));
        e.boundary.attenuation.depth=asfloat(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+9u]);e.tag=shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+10u];e.exit_distance=asfloat(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+11u]);
#ifndef VORK_UNIT_BOUNDARY_IOR
        e.boundary.reference_ior=asfloat(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+12u]);e.boundary.specular_weight=asfloat(shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+13u]);
#endif
        return e;
    }
    [mutating] void set_entry(uint index,BoundaryEntry e) {
        if(!can_spill || index<inline_count) {
            [unroll] for(uint i=0u;i<inline_count;i++) {if(i==index) active[i]=e;}
            return;
        }
        let at=boundary_node_at(node(index));
        shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+1u]=e.boundary.object;shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+2u]=e.boundary.medium;shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+3u]=asuint(e.boundary.ior);
        shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+4u]=asuint(e.boundary.dispersion_scale);shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+5u]=asuint(e.boundary.dispersion_abbe);
        shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+6u]=asuint(e.boundary.attenuation.color.x);shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+7u]=asuint(e.boundary.attenuation.color.y);shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+8u]=asuint(e.boundary.attenuation.color.z);
        shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+9u]=asuint(e.boundary.attenuation.depth);shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+10u]=e.tag;shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+11u]=asuint(e.exit_distance);
#ifndef VORK_UNIT_BOUNDARY_IOR
        shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+12u]=asuint(e.boundary.reference_ior);shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+at+13u]=asuint(e.boundary.specular_weight);
#endif
    }
    PathBoundary at(uint index) {return entry(index).boundary;}
    uint object_at(uint index) {
        if(capacity==sparse_path_boundaries) return shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+boundary_node_at(node(index))+1u];
        return at(index).object;
    }
    uint medium_at(uint index) {
        if(capacity==sparse_path_boundaries) return shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+boundary_node_at(node(index))+2u];
        return at(index).medium;
    }
    [mutating] void set(uint index,PathBoundary b) {var e=entry(index);e.boundary=b;set_entry(index,e);}
    uint tag(uint index) {
        if(capacity==sparse_path_boundaries) return shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+boundary_node_at(node(index))+10u];
        return entry(index).tag;
    }
    [mutating] void set_tag(uint index,uint value) {
        uint previous;
        if(capacity==sparse_path_boundaries) {
            let address=REG_SHADER_DIAGNOSTICS_WORDS+boundary_node_at(node(index))+10u;
            previous=shader_errors[address];
            shader_errors[address]=value;
        } else {
            var e=entry(index);
            previous=e.tag;
            e.tag=value;
            set_entry(index,e);
        }
        let was_owner=previous!=1u && previous!=3u;
        let is_owner=value!=1u && value!=3u;
        if(was_owner!=is_owner) resolve_iors_from(index);
    }
#endif
    // Existing priority/entry order is authoritative. Cache each bulk d-line
    // index before dispersion; provisional exits cannot surround the next owner.
    [mutating] void resolve_iors() {resolve_iors_from(0u);}
    [mutating] void resolve_iors_from(uint first) {
#ifndef VORK_UNIT_BOUNDARY_IOR
        var surrounding=path_air();
        if(first>=count) return;
        for(uint i=first;i>0u;i--) {
            let e=entry(i-1u);
            if(e.tag!=1u && e.tag!=3u) {surrounding=e.boundary;break;}
        }
        for(uint i=first;i<count;i++) {
            var e=entry(i);if(e.tag==1u || e.tag==3u) continue;
            e.boundary.ior=dielectric_bulk_ior(e.boundary.reference_ior,e.boundary.specular_weight,surrounding.ior);
            if(e.boundary.specular_weight==0.) {
                e.boundary.dispersion_scale=surrounding.dispersion_scale;
                e.boundary.dispersion_abbe=surrounding.dispersion_abbe;
            }
            surrounding=e.boundary;
#ifdef VORK_QUEUED_PATH
            let p = sparse_row(i) + 3u * stride + path_slot * 10u;
            shader_errors[p] = asuint(e.boundary.ior);
            if(e.boundary.specular_weight==0.) {
                shader_errors[p + 1u] = asuint(e.boundary.dispersion_scale);
                shader_errors[p + 2u] = asuint(e.boundary.dispersion_abbe);
            }
#else
            if(capacity==sparse_path_boundaries) {
                let address=REG_SHADER_DIAGNOSTICS_WORDS+boundary_node_at(node(i));
                shader_errors[address+3u]=asuint(e.boundary.ior);
                if(e.boundary.specular_weight==0.) {
                    shader_errors[address+4u]=asuint(e.boundary.dispersion_scale);
                    shader_errors[address+5u]=asuint(e.boundary.dispersion_abbe);
                }
            } else set_entry(i,e);
#endif
        }
#endif
    }
    // Reserve before shifting entries: every set() addresses owned storage.
    [mutating] bool append(BoundaryEntry e) {
        if(capacity==sparse_path_boundaries && count>=limit) {
            // The host widens rows that are not proven (frame.rs interior_growth).
            InterlockedMax(shader_errors[REG_PATH_INTERIOR_ROW_FULL_WORD],limit);
            return false;
        }
#ifndef VORK_QUEUED_PATH
        if(capacity!=sparse_path_boundaries && count>=inline_count) {
            if(!can_spill) return false;
            let allocated=boundary_allocate();if(allocated==0u) return false;
            shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+boundary_node_at(allocated)]=spill;spill=allocated;
        }
#endif
        count++;set_entry(count-1u,e);return true;
    }
    uint find(uint object) {
        for(uint i=0u;i<count;i++) {if(object_at(i)==object) return i;}
        return count;
    }
    PathBoundary current() {if(count>0u) return at(count-1u);return path_air();}
    PathBoundary plain_transmitted(PathBoundary b,bool entering,out bool neutral) {
        neutral=true;
        if(entering && find(b.object)==count) {
            neutral=false;
#ifndef VORK_UNIT_BOUNDARY_IOR
            let surrounding=current();b.ior=dielectric_bulk_ior(b.reference_ior,b.specular_weight,surrounding.ior);
            if(b.specular_weight==0.) {b.dispersion_scale=surrounding.dispersion_scale;b.dispersion_abbe=surrounding.dispersion_abbe;}
#endif
            return b;
        }
        if(!entering && count>0u && at(count-1u).object==b.object) {
            neutral=false;if(count>1u) return at(count-2u);return path_air();
        }
        return current();
    }
    float ior() {return boundary_ior(current());}
    float3 attenuation(float distance) {return boundary_attenuation(current(),distance);}
    [mutating] bool cross(PathBoundary b,bool entering) {return cross<MaterialBoundaryPriority>(b,entering);}
    [mutating] bool cross<P:IBoundaryPriority>(PathBoundary b,bool entering) {
        let slot=find(b.object);
        if(entering) {
            if(slot<count) return true;
            let inserted=insert_boundary<P>(b);
            return inserted<count;
        } else if(slot<count) remove(slot);
        return true;
    }
    // The caller has already established that this solid is absent.
    [mutating] uint insert_boundary<P:IBoundaryPriority>(inout PathBoundary b) {
        BoundaryEntry e={};e.boundary=b;
        if(!append(e)) return count;
        var insert=count-1u;
        let priority=P.priority(b.medium);
        for(uint moves=0u;;moves++) {
            if(insert==0u) break;
            if(loop_exhausted(moves,count-1u,REG_LOOP_SITE_BOUNDARY_INSERT)) return count;
            if(P.priority(medium_at(insert-1u))<=priority) break;
            let previous=entry(insert-1u);
            set_entry(insert,previous);insert--;
        }
        if(insert!=count-1u) set_entry(insert,e);
#ifndef VORK_UNIT_BOUNDARY_IOR
        // Appending a unit-weight solid at the top already has b.ior == b.reference_ior
        // and does not inherit surrounding dispersion.
        if(insert+1u<count || e.boundary.specular_weight!=1.) {
            resolve_iors_from(insert);
            if(insert+1u==count) b=at(insert);
        }
#endif
        return insert;
    }
    [mutating] void remove(uint slot) {
        erase(slot);
        resolve_iors_from(slot);
    }
    [mutating] void erase(uint slot) {
        for(uint i=slot+1u;i<count;i++) set_entry(i-1u,entry(i));
        pop();
    }
    [mutating] void pop() {
#ifndef VORK_QUEUED_PATH
        if(capacity!=sparse_path_boundaries && can_spill && count>inline_count) {
            let released=spill;spill=shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+boundary_node_at(released)];boundary_free(released);
        }
#endif
        count--;
    }
    // Prepared IORs describe the transmitted set. Committing only unlinks
    // exits. On reflection, recompute once after restoring the incident set.
    [mutating] void finish_sparse(bool transmitted) {
        bool restore=false;
        for(uint i=count;i>0u;i--) {
            let slot=i-1u;
#ifdef VORK_QUEUED_PATH
            let tag_at=sparse_row(slot)+2u*stride+path_slot;
            let kind=shader_errors[tag_at];
            if(kind==0u) continue;
            restore=restore || kind==1u || kind==2u;
            if(kind==3u || kind==(transmitted ? 1u : 2u)) erase(slot);
            else shader_errors[tag_at]=0u;
#else
            let at=REG_SHADER_DIAGNOSTICS_WORDS+boundary_node_at(node(slot));
            let kind=shader_errors[at+10u];
            if(kind==0u) continue;
            restore=restore || kind==1u || kind==2u;
            if(kind==3u || kind==(transmitted ? 1u : 2u)) erase(slot);
            else shader_errors[at+10u]=0u;
#endif
        }
        if(!transmitted && restore) resolve_iors();
    }
    [mutating] void clear() {
#ifndef VORK_QUEUED_PATH
        if(capacity!=sparse_path_boundaries && can_spill && spill!=0u) {
            let entries=count-min(count,inline_count);
            for(uint visits=0u;;visits++) {
                if(spill==0u) break;
                if(loop_exhausted(visits,entries,REG_LOOP_SITE_BOUNDARY_CLEAR)) break;
                let released=spill;
                spill=shader_errors[REG_SHADER_DIAGNOSTICS_WORDS+boundary_node_at(released)];
                boundary_free(released);
            }
        }
#endif
        count=0u;
    }
};
