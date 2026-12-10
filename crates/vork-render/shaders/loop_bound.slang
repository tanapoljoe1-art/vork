// Bounded kernel loops: one mechanism for every candidate, march or walk loop
// whose trip count the GPU compiler cannot prove. The loop keeps its unsigned
// induction variable in its own header and tests it first in its body:
//
//     for(uint trips=0u;query.Proceed();trips++) {
//         if(loop_exhausted(trips,REG_RAY_QUERY_CANDIDATE_ALLOWANCE,REG_LOOP_SITE_...)) break;
//
// `limit` iterations run in full; entering iteration limit+1 records
// REG_LOOP_EXHAUSTED and the site (vork-slang LOOP_SITES names it) and the caller
// takes its failure path. A normal exit touches no atomic, and the loop
// condition is evaluated once per iteration as before (Proceed is never called
// again to decide exhaustion). The host refuses the frame by the loop's name.
//
// A loop whose body makes callable calls tests the bound in its condition and
// advances the counter first thing in the body, so the back edge carries a
// value made at the top of the body:
//
//     uint visits=0u;
//     while(walking && !loop_exhausted(visits,limit,REG_LOOP_SITE_...)) {
//         visits++;
//
// RADV splits such a loop into a resume shader per call and compiles them as
// one ACO program. With the increment in the continue block that every
// `continue` joins, ACO's liveness analysis walks the whole loop one more time,
// and its scratch buffer has a hard 3.75 GiB cap (a 32-bit size that wraps).
// On the medium first-output stage that one increment cost 1.4 GiB of it.
//
// A bound is required even where the loop always finishes: Apple's M2 compiler
// (macOS 26) turned the unbounded GI candidate walks over a cutout program into
// a dispatch that ran ~40 minutes (the masked-cutout regression scene at std/final), and the
// bounded form finishes in milliseconds without ever reaching the bound.
import vork_constants;
#ifdef VORK_LOOP_ERROR_BINDING
[[vk::binding(VORK_LOOP_ERROR_BINDING,0)]] public RWStructuredBuffer<uint> loop_errors : register(VORK_LOOP_ERROR_REGISTER);
#elif defined(VORK_COMPUTE_TRACE_TABLES)
import compute_trace_tables;
#else
import material_bindings;
#endif

[ForceInline]
public bool loop_exhausted(uint trips,uint limit,uint site,RWStructuredBuffer<uint> errors,uint prior=0u) {
    if(REG_LOOP_CENSUS_ENABLED!=0u) {
        uint word=REG_LOOP_CENSUS_BASE+2u*site;
        // Count the attempted iteration. Encode minimum remaining headroom
        // as a maximum so all counters can start at zero.
        uint shared_trips=prior+trips;
        uint count=shared_trips+uint(shared_trips!=0xffffffffu);
        InterlockedMax(errors[word],count);
        InterlockedMax(errors[word+1u],trips>=limit ? 0xffffffffu : 0xfffffffeu-(limit-trips-1u));
    }
    if(trips<limit) return false;
    InterlockedMax(errors[0],REG_LOOP_EXHAUSTED);
    InterlockedMax(errors[REG_LOOP_SITE_WORD],site);
    return true;
}

[ForceInline]
public bool loop_exhausted(uint trips,uint limit,uint site,uint prior=0u) {
#ifdef VORK_LOOP_ERROR_BINDING
    return loop_exhausted(trips,limit,site,loop_errors,prior);
#else
    return loop_exhausted(trips,limit,site,shader_errors,prior);
#endif
}

// Diagnostic suffix tracker for bounded inline ray-query candidate walks.
// Zero extra work while trips < limit - 64: normal rays never touch the window.
// In the final 64 candidates before `limit`, records a 64-bit hash mask of
// visited (instance, primitive) pairs as diagnostic evidence only. Distinct
// identities in a suffix do not establish termination in either direction (finite
// procedural or spatial-split traversals may repeat primitives and distinct
// primitives may collide in the mask, while a small cycle can occupy four or
// more buckets), so every AS-phase exhaustion follows the bounded replay path
// up to the explicit replay ceiling and reports exhausted work budget there.
public struct RayQueryProgress {
    uint2 seen;
    uint watch;
};

[ForceInline]
public RayQueryProgress ray_query_progress(uint limit) {
    RayQueryProgress p;
    p.seen = uint2(0u, 0u);
    p.watch = limit > 64u ? limit - 64u : 0u;
    return p;
}

[ForceInline]
public void ray_query_observe(inout RayQueryProgress p, uint trips, uint instance, uint primitive) {
    if (trips < p.watch) return;
    uint h = (instance * 0x9e3779b1u) ^ (primitive * 0x85ebca77u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    uint bucket = h & 63u;
    if (bucket < 32u) p.seen.x |= 1u << bucket;
    else p.seen.y |= 1u << (bucket - 32u);
}

[ForceInline]
void ray_query_record_exhaustion(uint limit, uint site, RayQueryProgress progress, RWStructuredBuffer<uint> errors, bool as_phase) {
    if (as_phase) {
        InterlockedMax(errors[0], REG_RAY_QUERY_BUDGET_EXHAUSTED);
        InterlockedMax(errors[REG_RAY_QUERY_BUDGET_SITE_WORD], site);
        uint window = min(limit, 64u);
        uint distinct = countbits(progress.seen.x) + countbits(progress.seen.y);
        uint needed = window >= 16u ? 4u : max(2u, window / 4u);
        if (window >= 2u && distinct < needed) {
            InterlockedMax(errors[REG_RAY_QUERY_LOW_DIVERSITY_SITE_WORD], site);
        }
    } else {
        InterlockedMax(errors[0], REG_LOOP_EXHAUSTED);
        InterlockedMax(errors[REG_LOOP_SITE_WORD], site);
    }
}

[ForceInline]
public bool ray_query_exhausted(uint trips, uint limit, uint site, RayQueryProgress progress, RWStructuredBuffer<uint> errors, bool as_phase = true, uint prior = 0u) {
    if (REG_LOOP_CENSUS_ENABLED != 0u) {
        uint word = REG_LOOP_CENSUS_BASE + 2u * site;
        uint shared_trips = prior + trips;
        uint count = shared_trips + uint(shared_trips != 0xffffffffu);
        InterlockedMax(errors[word], count);
        InterlockedMax(errors[word + 1u], trips >= limit ? 0xffffffffu : 0xfffffffeu - (limit - trips - 1u));
    }
    bool ok = trips < limit;
    if (!ok) ray_query_record_exhaustion(limit, site, progress, errors, as_phase);
    return !ok;
}

[ForceInline]
public bool ray_query_exhausted(uint trips, uint limit, uint site, RayQueryProgress progress, bool as_phase = true, uint prior = 0u) {
#ifdef VORK_LOOP_ERROR_BINDING
    return ray_query_exhausted(trips, limit, site, progress, loop_errors, as_phase, prior);
#else
    return ray_query_exhausted(trips, limit, site, progress, shader_errors, as_phase, prior);
#endif
}

// The record alone, for a loop in a module without the diagnostics binding
// (implicit_grid.slang): the loop tests its limit in its header the same way,
// returns exhausted, and its caller reports the site here.
[ForceInline]
public void loop_report(uint site) {
    loop_exhausted(0u,0u,site);
}


// Some walks validate a fetched index before following it. A valid index
// says nothing about the number of iterations performed.
[ForceInline]
public bool loop_invalid_index(uint index,uint size,uint site) {
    if(index<size) return false;
    loop_report(site);
    return true;
}
