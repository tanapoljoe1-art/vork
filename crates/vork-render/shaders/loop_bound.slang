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
