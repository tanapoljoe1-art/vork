// One traversal per body, in increasing child order. Run once to count,
// then again after the exclusive scan to fill disjoint segments.
struct Inputs { uint body_count; uint emit_pairs; uint mesh_count; uint skip_if_unmodified = 0; uint active_count = 0; uint scratch_stride = 0; uint sleep_skip = 0; float contact_distance = 0.001; };

// CCD receipt fields and numeric failure codes, shared with compute_sim_status.rs.
static const uint invalid_bvh = 5;

float3 toLocal(float4 q, float3 v) {
    float3 t = 2 * cross(-q.xyz, v);
    return v + q.w*t + cross(-q.xyz, t);
}

// Intersect the three time intervals over which the angularly padded
// leaf boxes can meet. Overlap on each axis at a different instant does
// not connect two trajectories. A surviving interval still needs contact
// generation and an outgoing certificate after the solve.
bool overlapsInTime(uint b, float3 travelA, bool staticA, float3 lowerA, float3 upperA, float3 lowerB, float3 upperB, float interval) {
    float3 travelB = tick_velocity_load(b) * interval;
    if (staticA && all(travelB == 0.)) return true;
    float3 lower = (lowerA - min(travelA, 0.)) - (upperB - max(travelB, 0.));
    float3 upper = (upperA - max(travelA, 0.)) - (lowerB - min(travelB, 0.));
    float3 relative = travelB - travelA;
    float3 magnitude = max(abs(lowerA), abs(upperA)) + max(abs(lowerB), abs(upperB))
                     + abs(travelA) + abs(travelB);
    if (!all(isfinite(magnitude))) return true;
    // Allow for forming the swept leaves, undoing their translations,
    // subtracting their endpoints, and rounding the slab intersections.
    float3 pad = 16. * 1.1920929e-7 * max(magnitude, 1e-20);
    float first = 0., last = 1.;
    for (uint axis = 0; axis < 3; ++axis) {
        float lo = lower[axis] - pad[axis], hi = upper[axis] + pad[axis];
        float v = relative[axis];
        if (v == 0.) {
            if (lo > 0. || hi < 0.) return false;
        } else {
            float t0 = lo / v, t1 = hi / v;
            first = max(first, min(t0, t1));
            last = min(last, max(t0, t1));
        }
    }
    return first <= last;
}

// Time-slab intersection of a moving AABB [c0 - e0, c0 + e0] + t * travel
// (t in [0, 1]) against a static mesh BVH box [boxMin, boxMax].
bool overlapsMeshInTime(float3 c0, float3 e0, float3 travel, float3 boxMin, float3 boxMax) {
    float3 lower = (c0 - e0) - boxMax;
    float3 upper = (c0 + e0) - boxMin;
    float3 magnitude = abs(c0) + e0 + abs(travel) + max(abs(boxMin), abs(boxMax));
    if (!all(isfinite(magnitude))) return true;
    float3 pad = 16. * 1.1920929e-7 * max(magnitude, 1e-20);
    float first = 0., last = 1.;
    for (uint axis = 0u; axis < 3u; ++axis) {
        float lo = lower[axis] - pad[axis], hi = upper[axis] + pad[axis];
        float v = -travel[axis];
        if (v == 0.) {
            if (lo > 0. || hi < 0.) return false;
        } else {
            float t0 = lo / v, t1 = hi / v;
            first = max(first, min(t0, t1));
            last = min(last, max(t0, t1));
        }
    }
    return first <= last;
}

void invalidBvh(ComputeContext ctx) {
    ccd_status_atomic_min(RIGID_FAIL_BODY, ctx.id.x);
    ccd_status_atomic_exchange(RIGID_FAIL_CODE, invalid_bvh);
    ccd_status_atomic_exchange(RIGID_FAIL_REQUIRED, 0);
    ccd_status_atomic_compare_exchange(RIGID_FAIL_TICK, 0xffffffff, ctx.frame);
}

bool linked(uint body, uint other) {
#ifdef RIGID_JOINTS
    for (uint i=joint_offsets_load(body); i<joint_offsets_load(body+1); ++i) {
        uint j=joint_edges_load(i);
        if (joint_broken_load(j)==0 && (joint_flags_load(j) & 1u) != 0u &&
            (joint_endpoint_load(2*j)==other || joint_endpoint_load(2*j+1)==other))
            return true;
    }
#endif
    return false;
}

#ifdef RIGID_COMPOUND
float3 rotateQ(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float4 mulQ(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
                  a.w * b.w - dot(a.xyz, b.xyz));
}

void childSweptBounds(uint body, uint shape, float dt, float contactDist, out float3 lo, out float3 hi) {
    if (shape == body) {
        lo = swept_min_load(body);
        hi = swept_max_load(body);
        return;
    }
    float rem = remaining_load(0);
    bool dyn = inverse_mass_load(body) > 0.;
    // Fall back to the parent's conservative swept box if the body has already
    // advanced on a sub-tick replay or is a moving prescribed collider.
    if (dyn) {
        if (local_left_load(body) != rem) {
            lo = swept_min_load(body);
            hi = swept_max_load(body);
            return;
        }
    } else {
        if (motion_range_load(body).y != 0u
            || any(velocity_load(body) != 0.)
            || any(angular_velocity_load(body) != 0.)) {
            lo = swept_min_load(body);
            hi = swept_max_load(body);
            return;
        }
    }
    float4 qp = rotation_load(body);
    float3 cp = position_load(body);
    float3 off = part_offset_load(shape);
    float4 qc = normalize(mulQ(qp, part_rotation_load(shape)));
    float3 lmin = local_min_load(shape), lmax = local_max_load(shape);
    float3 halfSize = 0.5 * (lmax - lmin);
    float3 cc = cp + rotateQ(qp, off) + rotateQ(qc, 0.5 * (lmin + lmax));
    float3 extent = abs(rotateQ(qc, float3(halfSize.x, 0., 0.)))
                  + abs(rotateQ(qc, float3(0., halfSize.y, 0.)))
                  + abs(rotateQ(qc, float3(0., 0., halfSize.z)));
    float rMax = length(off) + length(max(abs(lmin), abs(lmax)));
    float interval = dyn ? rem : 0.;
    extent += contactDist + rMax * min(2.0, length(angular_velocity_load(body)) * interval);
    float3 travel = dyn ? velocity_load(body) * interval : float3(0.);
    float3 tickTravel = dyn ? tick_velocity_load(body) * dt : float3(0.);
    float3 roundoff = 16. * 1.1920929e-7 * (abs(cc) + abs(travel) + abs(tickTravel) + extent + 1e-4);
    extent += roundoff;
    float3 tmin = min(float3(0.), min(travel, tickTravel));
    float3 tmax = max(float3(0.), max(travel, tickTravel));
    lo = cc + tmin - extent;
    hi = cc + tmax + extent;
}
#endif

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    if (inputs.skip_if_unmodified != 0 && bounds_grew_load(0) == 0) return;
    uint activeLimit = inputs.active_count != 0u ? inputs.active_count : inputs.body_count;
    // Dormant-island wake phases (emit_pairs = 2 clear, 3 scan, 4 propagate).
    if (inputs.emit_pairs == 2u) {
        if (ctx.frame == 0) return;
        uint body = ctx.id.x;
        if (body < activeLimit) island_support_store(body, 0u);
        if (body == 0u) island_rest_store(0u, 0u);
        return;
    }
    if (inputs.emit_pairs == 4u) {
        if (ctx.frame == 0 || island_rest_load(0u) == 0u) return;
        uint body = ctx.id.x;
        if (body >= activeLimit) return;
        if (asleep_load(body) != 0u && island_support_load(sleep_root_load(body)) != 0u) {
            asleep_store(body, 0u);
            rest_store(body, 0u);
            changed_store(body, 1u);
        }
        return;
    }
    // Admission checks the body count and storage; this bound keeps every
    // traversal finite even so.
    uint leaves = heapLeaves(inputs.body_count, min(sorted_count, min(tree_min_count, tree_max_count) / 2));
    if (leaves == 0) {
        invalidBvh(ctx);
        return;
    }
    if (ctx.id.x >= inputs.body_count) return;
    uint body = inputs.active_count != 0u ? sorted_load(ctx.id.x) : ctx.id.x;
    if (inputs.emit_pairs == 3u) {
        if (ctx.frame == 0 || body >= inputs.body_count) return;
        if (body < activeLimit) {
            if (asleep_load(body) != 0u) {
                if (changed_load(body) == 0u) return;
                island_support_store(sleep_root_load(body), 1u);
                island_rest_store(0u, 1u);
            }
        } else if (changed_load(body) == 0u
                   && all(tick_velocity_load(body) == 0.)
                   && all(angular_velocity_load(body) == 0.)) {
            return;
        }
        float3 lower = swept_min_load(body);
        float3 upper = swept_max_load(body);
        float3 travelA = tick_velocity_load(body) * ctx.dt;
        bool staticA = all(travelA == 0.);
        uint node = 1;
        for (uint visited = 0; visited < 2 * leaves - 1; ++visited) {
            float3 nodeMin = tree_min_load(node);
            float3 nodeMax = tree_max_load(node);
            bool overlaps = all(nodeMin <= upper) && all(nodeMax >= lower);
            if (overlaps) {
                if (node < leaves) {
                    node *= 2;
                    continue;
                }
                uint other = sorted_load(node - leaves);
                if (other < activeLimit && other != body && asleep_load(other) != 0u
                    && !linked(body, other)
                    && overlapsInTime(other, travelA, staticA, lower, upper, nodeMin, nodeMax, ctx.dt)) {
                    island_support_store(sleep_root_load(other), 1u);
                    island_rest_store(0u, 1u);
                }
            }
            while ((node & 1) != 0) node >>= 1;
            if (node == 0) break;
            node++;
        }
        return;
    }
    if (body >= activeLimit) return;
    if (inputs.sleep_skip != 0u && ctx.frame > 0 && asleep_load(body) != 0u) {
        if (inputs.emit_pairs == 0u) counts_store(body, 0u);
        return;
    }
    uint offset = inputs.emit_pairs != 0 ? offsets_load(body) : 0;
    if (inputs.emit_pairs != 0) {
        uint n = counts_load(body);
        if (n == 0u) return;
        if (inputs.scratch_stride != 0u && n <= inputs.scratch_stride) {
            uint base = body * inputs.scratch_stride;
            for (uint i = 0u; i < n; ++i) {
                pair_a_store(offset + i, body);
                pair_b_store(offset + i, pair_scratch_load(base + i));
            }
            return;
        }
    }
    float3 lower = swept_min_load(body);
    float3 upper = swept_max_load(body);
    float3 travelA = tick_velocity_load(body) * ctx.dt;
    bool staticA = all(travelA == 0.);
    bool active = inverse_mass_load(body) > 0;
    uint count = 0;
    uint node = 1;
    // This implicit binary tree has at most 2 * leaves - 1 visited nodes.
    for (uint visited = 0; visited < 2 * leaves - 1; ++visited) {
        float3 nodeMin = tree_min_load(node);
        float3 nodeMax = tree_max_load(node);
        bool overlaps = all(nodeMin <= upper) && all(nodeMax >= lower);
        if (overlaps) {
            if (node < leaves) {
                node *= 2;
                continue;
            }
            uint other = sorted_load(node - leaves);
            if (other != 0xffffffff && other > body && (active || inverse_mass_load(other) > 0)
                && !linked(body, other) && overlapsInTime(other, travelA, staticA, lower, upper, nodeMin, nodeMax, ctx.dt)) {
#ifdef RIGID_COMPOUND
                uint ca = child_count_load(body), cb = child_count_load(other);
                uint sa0 = ca > 0u ? child_start_load(body) : body;
                uint sb0 = cb > 0u ? child_start_load(other) : other;
                uint na = max(ca, 1u), nb = max(cb, 1u);
                for (uint ia = 0u; ia < na; ++ia) {
                    uint sa = sa0 + ia;
                    float3 loA, hiA;
                    childSweptBounds(body, sa, ctx.dt, inputs.contact_distance, loA, hiA);
                    for (uint ib = 0u; ib < nb; ++ib) {
                        uint sb = sb0 + ib;
                        float3 loB, hiB;
                        childSweptBounds(other, sb, ctx.dt, inputs.contact_distance, loB, hiB);
                        if (all(loA <= hiB) && all(hiA >= loB)) {
                            if (inputs.emit_pairs != 0) {
                                pair_a_store(offset + count, body);
                                pair_b_store(offset + count, other);
                                shape_a_store(offset + count, sa);
                                shape_b_store(offset + count, sb);
                            }
                            count++;
                        }
                    }
                }
#else
                if (inputs.emit_pairs != 0) {
                    pair_a_store(offset + count, body);
                    pair_b_store(offset + count, other);
                } else if (inputs.scratch_stride != 0u && count < inputs.scratch_stride) {
                    pair_scratch_store(body * inputs.scratch_stride + count, other);
                }
                count++;
#endif
            }
        }
        // Skip this subtree. Ascend past right children to the next sibling.
        while ((node & 1) != 0) node >>= 1;
        if (node == 0) break;
        node++;
    }
    if (active) {
        uint meshCount = min(mesh_base_count, min(mesh_start_count, mesh_end_count));
        uint nodeCount = min(min(mesh_lower_count, mesh_upper_count), min(mesh_escape_count, mesh_leaf_count));
        if (inputs.mesh_count > meshCount) {
            invalidBvh(ctx);
            return;
        }
        float3 lo0World = lower - min(travelA, 0.);
        float3 hi0World = upper - max(travelA, 0.);
        float3 c0World = 0.5 * (lo0World + hi0World);
        float3 h0World = 0.5 * (hi0World - lo0World);
        for (uint mesh = 0; mesh < inputs.mesh_count; ++mesh) {
            uint base = mesh_base_load(mesh);
            if (linked(body,base)) continue;
            float4 q = rotation_load(base);
            float3 basePos = position_load(base);
            float3 c0 = toLocal(q, c0World - basePos);
            float3 e0 = abs(toLocal(q, float3(h0World.x, 0, 0)))
                      + abs(toLocal(q, float3(0, h0World.y, 0)))
                      + abs(toLocal(q, float3(0, 0, h0World.z)));
            float3 localTravel = staticA ? float3(0.) : toLocal(q, travelA);
            e0 += 16. * 1.1920929e-7 * (abs(c0) + abs(localTravel) + e0 + 1e-6);
            float3 sweptLo = c0 + min(localTravel, 0.) - e0;
            float3 sweptHi = c0 + max(localTravel, 0.) + e0;
            uint i = mesh_start_load(mesh), end = mesh_end_load(mesh);
            if (i > end || end > nodeCount) {
                invalidBvh(ctx);
                return;
            }
#ifdef RIGID_COMPOUND
            uint ca = child_count_load(body);
            uint sa0 = ca > 0u ? child_start_load(body) : body;
            uint na = max(ca, 1u);
            // Hoist child swept bounds in mesh local space once per mesh (not per triangle).
            float3 childLo[32], childHi[32];
            uint cachedChildren = ca > 0u ? min(ca, 32u) : 0u;
            for (uint ia = 0u; ia < cachedChildren; ++ia) {
                float3 loA, hiA;
                childSweptBounds(body, sa0 + ia, ctx.dt, inputs.contact_distance, loA, hiA);
                float3 cLoc = toLocal(q, 0.5 * (loA + hiA) - basePos);
                float3 hLoc = 0.5 * (hiA - loA);
                float3 eLoc = abs(toLocal(q, float3(hLoc.x, 0., 0.)))
                            + abs(toLocal(q, float3(0., hLoc.y, 0.)))
                            + abs(toLocal(q, float3(0., 0., hLoc.z)));
                childLo[ia] = cLoc - eLoc;
                childHi[ia] = cLoc + eLoc;
            }
#endif
            // The exclusive end is the legal escape from the root.
            uint nodeBudget = end - i;
            for (uint visited = 0; visited < nodeBudget && i < end; ++visited) {
                float3 nLo = mesh_lower_load(i), nHi = mesh_upper_load(i);
                if (any(nHi < sweptLo) || any(nLo > sweptHi)
                    || (!staticA && !overlapsMeshInTime(c0, e0, localTravel, nLo, nHi))) {
                    uint escape = mesh_escape_load(i);
                    if (escape <= i || escape > end) {
                        invalidBvh(ctx);
                        return;
                    }
                    i = escape;
                    continue;
                }
                uint leaf = mesh_leaf_load(i++);
                if (leaf == 0xffffffff) continue;
#ifdef RIGID_COMPOUND
                for (uint ia = 0u; ia < na; ++ia) {
                    uint sa = sa0 + ia;
                    if (ca > 0u) {
                        float3 cLo, cHi;
                        if (ia < cachedChildren) {
                            cLo = childLo[ia];
                            cHi = childHi[ia];
                        } else {
                            float3 loA, hiA;
                            childSweptBounds(body, sa, ctx.dt, inputs.contact_distance, loA, hiA);
                            float3 cLoc = toLocal(q, 0.5 * (loA + hiA) - basePos);
                            float3 hLoc = 0.5 * (hiA - loA);
                            float3 eLoc = abs(toLocal(q, float3(hLoc.x, 0., 0.)))
                                        + abs(toLocal(q, float3(0., hLoc.y, 0.)))
                                        + abs(toLocal(q, float3(0., 0., hLoc.z)));
                            cLo = cLoc - eLoc;
                            cHi = cLoc + eLoc;
                        }
                        if (any(nHi < cLo) || any(nLo > cHi)) continue;
                    }
                    if (inputs.emit_pairs != 0) {
                        pair_a_store(offset + count, body);
                        pair_b_store(offset + count, leaf);
                        shape_a_store(offset + count, sa);
                        shape_b_store(offset + count, leaf);
                    }
                    ++count;
                }
#else
                if (inputs.emit_pairs != 0) {
                    pair_a_store(offset+count,body);
                    pair_b_store(offset+count,leaf);
                } else if (inputs.scratch_stride != 0u && count < inputs.scratch_stride) {
                    pair_scratch_store(body * inputs.scratch_stride + count, leaf);
                }
                ++count;
#endif
            }
        }
    }
    if (inputs.emit_pairs == 0) counts_store(body, count);
}
