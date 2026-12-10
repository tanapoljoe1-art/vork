// Run after contact generation and before any impulses. Prior pairs and
// their slots are an immutable snapshot of the previous substep. The pair
// arrays use stable body IDs and canonical lexicographic order.
struct Inputs {
    uint pair_capacity; uint pair_lanes;
    float interval;
    float slop;
    float correction_fraction;
    float max_correction_speed;
    float restitution_threshold;
    float3 gravity;
    uint sweep_cap;
    uint sleep_skip = 0;
};

float3 rotateAnchor(float4 q, float3 v) {
    float3 t = 2 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// The previous_* bindings expose the tick-start generation throughout all
// submission cuts and every sweep of this attempt.
struct RestartPairRows : IPairRows {
    PairKey loadPair(uint row) {
#ifdef RIGID_COMPOUND
        return uint4(previous_cached_a_load(row), previous_cached_b_load(row),
                     previous_cached_shape_a_load(row), previous_cached_shape_b_load(row));
#else
        return uint2(previous_cached_a_load(row), previous_cached_b_load(row));
#endif
    }
}

uint contactHistoryPair(bool restart, uint hint, uint a, uint b, uint sa, uint sb) {
    if (restart) return findPair(RestartPairRows(), previous_cached_count_load(0), hint, makePairKey(a, b, sa, sb));
    return cachedPairKey(hint, a, b, sa, sb);
}

uint priorContacts(bool restart, uint i) {
    return restart ? previous_cached_contacts_load(i) : cached_contacts_load(i);
}
uint priorFeatureIn(bool restart, uint i) {
    return restart ? previous_cached_feature_in_load(i) : cached_feature_in_load(i);
}
uint priorFeatureOut(bool restart, uint i) {
    return restart ? previous_cached_feature_out_load(i) : cached_feature_out_load(i);
}
uint priorKind(bool restart, uint i) {
    return restart ? previous_cached_patch_kind_load(i) : cached_patch_kind_load(i);
}
float3 priorLocalA(bool restart, uint i) {
    return restart ? previous_cached_local_a_load(i) : cached_local_a_load(i);
}
float3 priorLocalB(bool restart, uint i) {
    return restart ? previous_cached_local_b_load(i) : cached_local_b_load(i);
}
float3 priorNormal(bool restart, uint i) {
    return restart ? previous_cached_patch_normal_load(i) : cached_patch_normal_load(i);
}
float priorNormalImpulse(bool restart, uint i) {
    return restart ? previous_cached_normal_impulse_load(i) : cached_normal_impulse_load(i);
}
float3 priorTangentImpulse(bool restart, uint i) {
    return restart ? previous_cached_tangent_impulse_load(i) : cached_tangent_impulse_load(i);
}

float3 pointVelocity(PairPose pose, uint body, float3 anchor) {
    return pairVelocity(pose,body) + cross(pairSpin(pose,body), anchor - pairCentre(pose, body));
}

// A friction impulse at a real surface changes tangential travel. A moving
// prescribed surface can also stop at the next tick boundary. Limit the
// speculative horizon when either effect could move a witness by one slop.
bool needsImpactHorizon(PairPose pose,uint a, uint b, float3 n, float3 relative, float closing, float horizon, float slop) {
    if (closing <= 0.) return false;
    float3 wa = pairSpin(pose,a), wb = pairSpin(pose,b);
    if ((inverse_mass_load(a) == 0. && (any(pairVelocity(pose,a) != 0.) || any(wa != 0.))) ||
        (inverse_mass_load(b) == 0. && (any(pairVelocity(pose,b) != 0.) || any(wb != 0.)))) return true;
    float friction = sqrt(friction_load(a)) * sqrt(friction_load(b));
    if (friction * closing * horizon <= slop) return false;
    float slip = length(relative - dot(relative, n) * n)
               + length(wa) * max(bound_radius_load(a), sphere_radius_load(a))
               + length(wb) * max(bound_radius_load(b), sphere_radius_load(b));
    return slip * horizon > slop;
}

void processPair(float tickDuration, uint tick, uint pair, Inputs inputs) {
    PairPose pose = samplePairPose(pair_a_load(pair), pair_b_load(pair), tickDuration);
    speculative_store(pair, 0);
    impact_onset_store(pair,0);
    uint a = pair_a_load(pair), b = pair_b_load(pair);
    uint sa = pairShapeA(pair), sb = pairShapeB(pair);
    uint body = inverse_mass_load(a)>0. ? a : b;
    bool restart = local_reset_load(body)==1;
    uint old = contactHistoryPair(restart,pair,a,b,sa,sb);
    uint latched=0;
    if (old!=missingPair) latched=restart ? previous_cached_latch_load(old) : cached_latch_load(old);
    if (latched!=0 && local_active_load(body)!=0 && separation_load(pair)>2.*inputs.slop) {
        recordRigidEvent(a,b,2,tickDuration-local_left_load(body),float3(0.),float3(0.),
                         float3(0.),float3(0.),b,0.);
        latched=0;
    }
    impact_latch_store(pair,latched);
    // Swept envelopes expand monotonically during a tick. Preserve the fact
    // that this pair has taken the restitution path across row moves and replay.
    uint seen = 0;
    if (work_counts_load(RIGID_SWEEPS)!=0) {
        uint prior = cachedPairKey(pair, a, b, sa, sb);
        if (prior != missingPair) seen = cached_deferred_load(prior);
    }
    deferred_store(pair,seen);
    if (work_counts_load(RIGID_SWEEPS)!=0 && inverse_mass_load(a)>0. && inverse_mass_load(b)>0. &&
        parent_load(a)!=parent_load(b)) {
        contact_count_store(pair,0);
        return;
    }
    if (local_active_load(body)==0) {
        // Pair rows may move when a trajectory envelope grows. Stage the
        // inactive patch in its new row before cache_contacts overwrites
        // the old stream; its anchors here are already in local space.
        uint old = contactHistoryPair(restart, pair, a, b, sa, sb);
        speculative_store(pair,2);
        uint points = old != missingPair ? priorContacts(restart,old) : 0;
        contact_count_store(pair,points);
        // Keep the old impulse basis with the old patch. Geometry passes
        // have already computed the separating plane at the current pose.
        if (points!=0) {
            patch_kind_store(pair,priorKind(restart,old));
            patch_normal_store(pair,priorNormal(restart,old));
        }
        for (uint k=0;k<points;++k) {
            uint src=4*old+k, dst=4*pair+k;
            anchor_a_store(dst,priorLocalA(restart,src)); anchor_b_store(dst,priorLocalB(restart,src));
            feature_in_store(dst,priorFeatureIn(restart,src)); feature_out_store(dst,priorFeatureOut(restart,src));
            normal_impulse_store(dst,priorNormalImpulse(restart,src));
            tangent_impulse_store(dst,priorTangentImpulse(restart,src));
        }
        return;
    }
    if (contact_count_load(pair)==0) return;
    float horizon=min(local_left_load(body),pose.horizon);
    uint root=parent_load(body);
    // A zero-time solve refines velocities which already include the preceding
    // impulses. Positional bias cannot repair a gap before time advances and
    // opposing biased rows can demand unbounded pressure in a wedged pile.
    bool refine = local_sweeps_load(root)>0 && local_reset_load(body)==0 &&
        inputs.interval + local_step_load(root) == inputs.interval;
    float3 n = normal_load(pair);
    float gap = separation_load(pair);
    float restitution = max(bounciness_load(a), bounciness_load(b));
    // Resting contacts along gravity see a gravity kick gn * dt per tick and
    // can settle across slop; horizontal impacts (e.g. billiards) have gn = 0
    // and retain restitution down to the quiet speed floor.
    float gn = max(
        inverse_mass_load(a) > 0. ? abs(dot(n, inputs.gravity + acceleration_load(a))) : 0.,
        inverse_mass_load(b) > 0. ? abs(dot(n, inputs.gravity + acceleration_load(b))) : 0.
    );
    float restitutionThreshold = max(
        inputs.restitution_threshold,
        max(2.0 * gn * inputs.interval, sqrt(2.0 * gn * inputs.slop))
    );
    float3 relative = pairVelocity(pose,b) - pairVelocity(pose,a);
    float angularClosing = length(cross(pairSpin(pose,a), n)) * bound_radius_load(a)
        + length(cross(pairSpin(pose,b), n)) * bound_radius_load(b);
    float closingBound = -dot(n, relative) + angularClosing;
    // Preserve incident velocity if rebound travel can exceed one solver slop.
    bool impact = closingBound > restitutionThreshold
               && restitution * closingBound * horizon > inputs.slop;
    // Rotation can change the supporting feature before the end of the
    // interval. Cast if its projected travel exceeds the contact tolerance.
    bool rotating = angularClosing * horizon > inputs.slop;
    // A newly closing pair beyond the contact shell that will reach the
    // surface during this sweep must advance to its time of impact so onset
    // events, friction and breakable joints see the full incident impulse.
    bool onset = latched == 0 && closingBound > 0. && closingBound * horizon > gap;
    // A refinement at the same instant must be ready to finish the tick
    // if the clock still cannot advance. Like the budget's last sweep, it
    // includes speculative rows for pairs outside the contact shell.
    bool terminal = refine || local_sweeps_load(root) + 1 >= inputs.sweep_cap;
    if (!terminal && (impact || rotating || onset) && gap > 2. * inputs.slop) {
        // Count pair visits deferred for impact time during this tick.
        if (impact || onset) {
            work_counts_atomic_add(RIGID_IMPACT_VISITS,1);
            if (seen==0) { deferred_store(pair,1); work_counts_atomic_add(RIGID_IMPACT_PAIRS,1); }
        }
        contact_count_store(pair, 0);
        return;
    }
    // Inside the contact shell a separated row is an ordinary contact: its
    // target closes the gap, and it keeps its warm start, friction and its
    // part in the support graph. A resting face pair sits at a gap of a few
    // ulps of either sign; treating the positive side as speculative dropped
    // the load it carried, so stacks rebuilt it every few ticks and jittered.
    // Impacts and rotations deeper than the shell returned above, except on
    // a terminal sweep: there nothing waits for its time of impact, so
    // every pair beyond the shell gets a speculative row that limits closing
    // to its gap.
    if (gap > 2. * inputs.slop) {
        bool shortHorizon = !terminal && needsImpactHorizon(pose, a, b, n, relative, closingBound, horizon, inputs.slop);
        speculative_store(pair, 1);
        // A speculative patch can only limit closing speed over this sweep.
        for (uint k = 0; k < contact_count_load(pair); ++k) {
            uint slot = 4 * pair + k;
            float witnessGap = max(gap, dot(n, anchor_b_load(slot) - anchor_a_load(slot)));
            float closingLimit = witnessGap / horizon;
            if (shortHorizon) closingLimit = max(closingLimit, closingBound);
            target_speed_store(slot, float2(-closingLimit));
            normal_impulse_store(slot, 0.);
            tangent_impulse_store(slot, float3(0));
        }
        return;
    }
    uint matches = 0;
    if (old != missingPair && priorKind(restart,old) == witness_kind_load(pair)
        && dot(priorNormal(restart,old), n) > 0.95)
        matches = priorContacts(restart,old);
    // Reuse a face patch while its material points remain in the contact
    // shell. Re-clipping nearly coincident faces changes edge identifiers
    // under tiny rotations and can discard the impulses carrying a stack.
    if (old != missingPair && (witness_kind_load(pair) < 2 || witness_kind_load(pair) == 6)
        && (priorKind(restart,old) < 2 || priorKind(restart,old) == 6)
        && dot(priorNormal(restart,old), n) > 0.999) {
        uint live = priorContacts(restart,old);
        float4 qa = pairRotation(pose, a), qb = pairRotation(pose, b);
        float3 centreA = pairCentre(pose, a), centreB = pairCentre(pose, b);
        bool retain = live >= 3 && live >= contact_count_load(pair);
        for (uint j = 0; j < live && retain; ++j) {
            uint slot = 4 * old + j;
            float3 delta = (centreB - centreA) + rotateAnchor(qb, priorLocalB(restart,slot))
                         - rotateAnchor(qa, priorLocalA(restart,slot));
            float gap = dot(n, delta);
            float3 slip = delta - n * gap;
            retain = gap <= 2 * inputs.slop && abs(gap - separation_load(pair)) <= 4 * inputs.slop
                  && dot(slip, slip) <= 16 * inputs.slop * inputs.slop;
        }
        if (retain) {
            matches = live;
            contact_count_store(pair, live);
            for (uint j = 0; j < live; ++j) {
                uint prior = 4 * old + j, slot = 4 * pair + j;
                anchor_a_store(slot, centreA + rotateAnchor(qa, priorLocalA(restart,prior)));
                anchor_b_store(slot, centreB + rotateAnchor(qb, priorLocalB(restart,prior)));
                feature_in_store(slot, priorFeatureIn(restart,prior));
                feature_out_store(slot, priorFeatureOut(restart,prior));
            }
        }
    }
    float friction = sqrt(friction_load(a)) * sqrt(friction_load(b));
    for (uint k = 0; k < contact_count_load(pair); ++k) {
        uint slot = 4 * pair + k;
        float3 pa = anchor_a_load(slot), pb = anchor_b_load(slot);
        float penetration = dot(n, pa - pb);
        // Static friction targets zero tangential velocity. A positional
        // restoring target here would be a velocity the solve keeps, so it
        // fed energy into resting stacks, more of it with more friction.
        float depth = max(0., penetration - inputs.slop);
        float closing = -dot(n, pointVelocity(pose, b, pb) - pointVelocity(pose, a, pa));
        float incident=closing;
        bool wasAsleep = inputs.sleep_skip != 0u && tick > 0 && previous_asleep_load(a) != 0u
            && (inverse_mass_load(b) == 0. || previous_asleep_load(b) != 0u);
        bool initialContact=(tick==0 && local_left_load(a)==tickDuration && local_sweeps_load(root)==0) || wasAsleep;
        if (initialContact) {
            // At the authored pose, support against the first gravity kick
            // is already touching. Only incoming motion can begin an impact.
            float3 va=previous_velocity_load(a)+cross(previous_angular_velocity_load(a),pa-pairCentre(pose,a));
            float3 vb=inverse_mass_load(b)==0. ? pointVelocity(pose,b,pb) :
                previous_velocity_load(b)+cross(previous_angular_velocity_load(b),pb-pairCentre(pose,b));
            incident=-dot(n,vb-va);
        }
        if (closing>0. && incident>0. && latched==0) impact_onset_store(pair,1);
        if (initialContact && incident<=0.) impact_latch_store(pair,1);
        // Continuous restitution ramp from zero at restitutionThreshold; remove
        // the symplectic-Euler gravity phase shift across the sub-tick horizon
        // so vertical bounces match authored bounciness without a cliff, dip,
        // or super-elastic overshoot.
        float bounce = 0.;
        if (restitution > 0. && closing > restitutionThreshold) {
            float ramp = saturate((closing - restitutionThreshold) / max(restitutionThreshold, 1e-6));
            float phaseShift = gn * (horizon - 0.5 * inputs.interval);
            float vApproach = max(0., closing - phaseShift);
            bounce = max(0., restitution * vApproach * ramp - phaseShift);
        }
        float correction = min(inputs.max_correction_speed, depth * inputs.correction_fraction / inputs.interval);
        // CCD can stop just outside the geometric surface. At impact
        // speed retain restitution inside that contact shell as well.
        float target = penetration < 0. ? penetration / inputs.interval : correction;
        if (bounce > 0.) target = max(bounce, target);
        float physical = penetration < 0. ? penetration / inputs.interval : 0.;
        if (bounce > 0.) physical = max(physical, bounce);
        float2 speeds = float2(physical, target);
        if (refine) speeds = min(float2(0.), speeds);
        impact_impulse_store(slot, float4(0.));
        target_speed_store(slot, speeds);
        // A prescribed body has infinite mass: its row always demands its full
        // surface speed (docs/design/sim-rigid.md#sweep-budget-exhaustion). Where it has overrun an
        // established contact, the stored impulse belongs to a push that
        // failed; recovery restarts from zero instead of warm starting it.
        bool overrun = gap < -2.*inputs.slop && old != missingPair && priorContacts(restart,old) != 0 &&
            (inverse_mass_load(a) == 0. ? dot(n,pointVelocity(pose, a, pa)) > 0. :
             inverse_mass_load(b) == 0. && dot(n,pointVelocity(pose, b, pb)) < 0.);
        float normalImpulse = 0;
        float3 tangent = 0;
        for (uint j = 0; !overrun && j < matches; ++j) {
            uint prior = 4 * old + j;
            if (priorFeatureIn(restart,prior) != feature_in_load(slot)
                || priorFeatureOut(restart,prior) != feature_out_load(slot)) continue;
            float3 impulse = priorNormal(restart,old) * priorNormalImpulse(restart,prior)
                           + priorTangentImpulse(restart,prior);
            normalImpulse = max(0., dot(impulse, n));
            tangent = impulse - n * dot(impulse, n);
            float maxTangent = friction * normalImpulse;
            float magnitude = length(tangent);
            if (magnitude > maxTangent) tangent *= maxTangent / magnitude;
            break;
        }
        normal_impulse_store(slot, normalImpulse);
        tangent_impulse_store(slot, tangent);
    }
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    // The first narrow phase reads the authored poses at t0. Record its
    // penetrating pairs once, before contact impulses or substep retries.
    if (ctx.id.x == 0 && ctx.frame == 0 && initial_overlap_load(0) == 0xffffffff) {
        uint overlaps = 0;
        for (uint pair = 0; pair < count; ++pair) {
            if (separation_load(pair) < -inputs.slop) {
                if (overlaps == 0) {
                    initial_overlap_store(1, pair_a_load(pair));
                    initial_overlap_store(2, pair_b_load(pair));
                }
                ++overlaps;
            }
        }
        initial_overlap_store(0, overlaps);
    }
    for (uint pair = ctx.id.x; pair < count; pair += inputs.pair_lanes)
        processPair(ctx.dt, ctx.frame, pair, inputs);
}
