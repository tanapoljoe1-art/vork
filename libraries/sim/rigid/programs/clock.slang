// One workgroup reduces per-component bounds. Cross-component rows use the
// retained full-tick trajectory envelopes, including previously completed
// bodies. Only complete connected trajectories can leave the transaction.
struct Inputs {
    uint operation; uint pair_capacity; uint lanes; uint sweep_cap;
};
static const uint NONE = 0xffffffff;
groupshared uint words[64], rows[64];
groupshared uint mergingA, mergingB;

void notice(uint word, uint tick, uint a, uint b) {
    if (ccd_status_load(word) == NONE) {
        ccd_status_store(word,tick); ccd_status_store(word+1,a); ccd_status_store(word+2,b);
    }
    ccd_status_store(word+3,ccd_status_load(word+3)+1);
}

// query_pairs accepted the padded swept slabs. Use their first common time
// as the merge key; ties use the stable, lexicographically sorted pair row.
float firstOverlap(uint a, uint b, float dt) {
    float3 va = tick_velocity_load(a), vb = tick_velocity_load(b);
    float3 loA = tube_lower_load(a), hiA = tube_upper_load(a);
    float3 loB = tube_lower_load(b), hiB = tube_upper_load(b);
    float3 pad = 16. * 1.1920929e-7 * max(1e-20, max(abs(loA),abs(hiA)) +
        max(abs(loB),abs(hiB)) + (abs(va)+abs(vb))*dt);
    float3 lo = loA-hiB-pad, hi=hiA-loB+pad, v=vb-va;
    float first = 0.;
    for (uint axis=0; axis<3; ++axis) {
        if (v[axis] != 0.) first=max(first,min(lo[axis]/v[axis],hi[axis]/v[axis]));
    }
    return min(dt,first);
}

void begin(ComputeContext ctx, Inputs inputs) {
    uint lane=ctx.id.x;
    bool admitted=ccd_status_load(RIGID_FAIL_TICK)==NONE;
    for (uint id=lane; id<tube_lower_count; id+=inputs.lanes) {
        tick_velocity_store(id,velocity_load(id));
        turn_store(id,float3(0));
        tick_changed_store(id,changed_load(id));
        parent_store(id,id);
        tube_lower_store(id,float3(3.4028234e38));
        tube_upper_store(id,float3(-3.4028234e38));
        local_left_store(id,admitted ? ctx.dt : 0.);
        local_step_store(id,0.); local_sweeps_store(id,0);
        local_active_store(id,admitted ? 1 : 0); local_reset_store(id,0);
        local_uncertified_store(id,0.); limit_a_store(id,NONE); limit_b_store(id,NONE);
    }
    // Every group initializes its rows. Only the first lane publishes the
    // tick-wide decision before the next pass.
    if (lane!=0) return;
    remaining_store(0,admitted ? ctx.dt : 0.);
    advance_store(0,0.);
    if (admitted) {
        work_counts_store(RIGID_SWEEPS,0); work_counts_store(RIGID_IMPACT_VISITS,0); work_counts_store(RIGID_MERGES,0); work_counts_store(RIGID_IMPACT_PAIRS,0);
    }
}

void compute(ComputeContext ctx, Inputs inputs) {
    uint lane=ctx.id.x, lanes=inputs.lanes;
    if (inputs.operation==0) { begin(ctx,inputs); return; }
    if (inputs.operation==2) {
        // Only the final accepted component trajectories contribute notices.
        // Each root keeps its limiting pair and uncertified interval.
        uint exhausted=0;
        for (uint id=0;id<tube_lower_count;++id) {
            if (local_uncertified_load(id)<=0. || inverse_mass_load(id)==0. || parent_load(id)!=id) continue;
            ++exhausted;
            if (ccd_status_load(RIGID_EXHAUSTED)==NONE) {
                ccd_status_store(RIGID_EXHAUSTED_ROOT,id);
                ccd_status_store(RIGID_UNCERTIFIED_SECONDS,asuint(local_uncertified_load(id)));
            }
            notice(RIGID_EXHAUSTED,ctx.frame,limit_a_load(id),limit_b_load(id));
        }
        work_counts_store(RIGID_EXHAUSTED_SWEEPS,exhausted);
        remaining_store(0,0.); advance_store(0,0.);
        return;
    }
    float left=remaining_load(0);
    if (left<=0.) { if (lane==0) advance_store(0,0.); return; }
    uint count=required_load(0);
    if (count>inputs.pair_capacity || ccd_status_load(RIGID_FAIL_TICK)!=NONE) {
        if (lane==0) {
            if (ccd_status_load(RIGID_FAIL_TICK)==NONE) {
                ccd_status_store(RIGID_FAIL_TICK,ctx.frame); ccd_status_store(RIGID_FAIL_BODY,NONE);
                ccd_status_store(RIGID_FAIL_CODE,0); ccd_status_store(RIGID_FAIL_REQUIRED,count);
            }
            remaining_store(0,0.); advance_store(0,0.);
        }
        return;
    }

    for (uint id=lane;id<tube_lower_count;id+=lanes) {
        local_step_store(id,0.); local_reset_store(id,0);
        local_bound_store(id,asuint(local_left_load(id)));
        local_witness_store(id,NONE);
    }
    DeviceMemoryBarrierWithGroupSync();

    uint mergeRow=NONE;
    float mergeTime=3.4028234e38;
    for (uint pair=lane;pair<count;pair+=lanes) {
        uint a=pair_a_load(pair), b=pair_b_load(pair);
        bool da=inverse_mass_load(a)>0., db=inverse_mass_load(b)>0.;
        uint ra=parent_load(a), rb=parent_load(b);
        if (da && db && ra!=rb) {
            float time=firstOverlap(a,b,ctx.dt);
            if (time<mergeTime) { mergeTime=time; mergeRow=pair; }
        } else {
            uint root=da ? ra : rb;
            if (local_active_load(root)!=0)
                local_bound_atomic_min(root,asuint(safe_interval_load(pair)));
        }
    }
    words[lane]=asuint(mergeTime); rows[lane]=mergeRow;
    AllMemoryBarrierWithGroupSync();
    if (lane==0) {
        for (uint i=1;i<lanes;++i) {
            float time=asfloat(words[i]);
            if (time<mergeTime || (time==mergeTime && rows[i]<mergeRow)) {
                mergeTime=time; mergeRow=rows[i];
            }
        }
        mergingA=NONE; mergingB=NONE;
        if (mergeRow!=NONE) {
            mergingA=parent_load(pair_a_load(mergeRow)); mergingB=parent_load(pair_b_load(mergeRow));
            graph_cache_store(1,0);
            work_counts_store(RIGID_MERGES,work_counts_load(RIGID_MERGES)+1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint pair=lane;pair<count;pair+=lanes) {
        uint a=pair_a_load(pair), b=pair_b_load(pair);
        uint root=parent_load(inverse_mass_load(a)>0. ? a : b);
        if (inverse_mass_load(a)>0. && inverse_mass_load(b)>0. && root!=parent_load(b)) continue;
        if (local_active_load(root)!=0 && asuint(safe_interval_load(pair))==local_bound_load(root) &&
            safe_interval_load(pair)<local_left_load(root)) local_witness_atomic_min(root,pair);
    }
    DeviceMemoryBarrierWithGroupSync();

    // Store each root's decision before broadcasting it to its members.
    // No allowance or released pair may advance a body past its certificate,
    // except the sweep that spends the budget (docs/design/sim-rigid.md#sweep-budget-exhaustion).
    uint peak=0;
    for (uint id=lane;id<tube_lower_count;id+=lanes) {
        if (parent_load(id)!=id || inverse_mass_load(id)==0. || local_active_load(id)==0) continue;
        if (id==mergingA || id==mergingB) continue;
        float step=asfloat(local_bound_load(id));
        float remainder=local_left_load(id)-step;
        uint sweeps=local_sweeps_load(id)+1;
        local_sweeps_store(id,sweeps); peak=max(peak,sweeps);
        if (remainder>0. && sweeps>=inputs.sweep_cap) {
            // The budget is spent. This sweep's solve gave every candidate
            // pair a row, so finish the tick on its velocities, uncertified.
            local_uncertified_store(id,remainder);
            uint pair=local_witness_load(id);
            limit_a_store(id,pair!=NONE ? pair_a_load(pair) : id);
            limit_b_store(id,pair!=NONE ? pair_b_load(pair) : NONE);
            step=local_left_load(id); remainder=0.;
        }
        local_step_store(id,step);
        local_left_store(id,remainder);
    }
    rows[lane]=peak;
    AllMemoryBarrierWithGroupSync();
    if (lane==0) {
        for (uint i=1;i<lanes;++i) peak=max(peak,rows[i]);
        uint sweeps=work_counts_load(RIGID_SWEEPS)+1; work_counts_store(RIGID_SWEEPS,sweeps);
        work_counts_store(RIGID_MAX_SWEEPS,max(work_counts_load(RIGID_MAX_SWEEPS),sweeps));
        work_counts_store(RIGID_MAX_PAIRS,max(work_counts_load(RIGID_MAX_PAIRS),count));
        work_counts_store(RIGID_MAX_COLOURS,max(work_counts_load(RIGID_MAX_COLOURS),colour_count_load(0)));
        work_counts_store(RIGID_MAX_LOCAL_SWEEPS,max(work_counts_load(RIGID_MAX_LOCAL_SWEEPS),peak));
    }
    GroupMemoryBarrierWithGroupSync();

    float maxLeft=0.;
    for (uint id=lane;id<tube_lower_count;id+=lanes) {
        if (inverse_mass_load(id)==0.) continue;
        uint root=parent_load(id);
        if (root==mergingA || root==mergingB) {
            parent_store(id,min(mergingA,mergingB)); local_left_store(id,ctx.dt);
            local_step_store(id,0.); local_uncertified_store(id,0.); local_sweeps_store(id,0);
            limit_a_store(id,NONE); limit_b_store(id,NONE); local_reset_store(id,1);
            maxLeft=ctx.dt;
        } else {
            float remainder=local_left_load(root);
            if (id!=root) {
                local_left_store(id,remainder); local_step_store(id,local_step_load(root));
                local_uncertified_store(id,local_uncertified_load(root));
            }
            maxLeft=max(maxLeft,remainder);
        }
    }
    words[lane]=asuint(maxLeft);
    AllMemoryBarrierWithGroupSync();
    if (lane==0) {
        for (uint i=1;i<lanes;++i) maxLeft=max(maxLeft,asfloat(words[i]));
        remaining_store(0,maxLeft);
        advance_store(0,1.);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint id=lane;id<tube_lower_count;id+=lanes) {
        float rem=local_left_load(id);
        bool active=rem>0.;
        local_active_store(id,active ? 1 : 0);
    }
}
