// Estimate missing warm-start impulses for a stationary load path. The
// ordinary coloured solve can reduce the estimate to zero, change its
// pressure distribution or add friction. No mass or pose is constrained.
// Resident islands run 1 WG per island; dense islands run multi-WG passes.
struct Inputs {
    uint pair_capacity; float3 gravity; float interval; uint lanes;
    uint max_rows = 0; uint phase = 0; uint body_count = 4;
};
groupshared uint missing[64];
groupshared uint endpoints[64], initialCount[64];

bool quiet(uint body, float3 gravity, float dt, float limit) {
    float3 incoming = velocity_load(body);
    if (inverse_mass_load(body) > 0. && asleep_load(body) == 0)
        incoming -= (gravity + acceleration_load(body)) * dt;
    return length(incoming) + length(angular_velocity_load(body)) * bound_radius_load(body) <= limit;
}

uint otherBody(uint pair, uint body) {
    uint a = pair_a_load(pair);
    return a == body ? pair_b_load(pair) : a;
}

bool supportedLower(uint body) {
    return inverse_mass_load(body) == 0. || support_count_load(body) != 0;
}

float2 coordinates(uint pair, uint k, uint body, float3 centre, float3 x, float3 y) {
    float3 anchor = pair_a_load(pair) == body ? anchor_a_load(4*pair+k) : anchor_b_load(4*pair+k);
    return float2(dot(anchor-centre,x), dot(anchor-centre,y));
}

groupshared uint pendingLower[64];
groupshared float pendingLoad[64];
groupshared float3 pendingMoment[64];
groupshared uint queueSize, batchEnd;

// The compact island queue and degree/level columns occupy 2 KiB. The
// remaining workgroup storage holds the per-lane pressure contributions.
static const uint localCapacity = 256;
groupshared uint localOrder[localCapacity], localDegree[localCapacity];

uint ordered(uint i, bool local, uint base) {
    if (local) return localOrder[i];
    return support_order_load(base+i);
}
void setOrder(uint i, uint value, bool local, uint base) {
    if (local) localOrder[i] = value;
    else support_order_store(base+i,value);
}
uint degree(uint id, bool local) {
    if (local) return localDegree[member_index_load(id)];
    return support_incoming_load(id);
}
void setDegree(uint id, uint value, bool local) {
    if (local) localDegree[member_index_load(id)] = value;
    else support_incoming_store(id,value);
}

void applyLoad(uint lower, float load, float3 moment) {
    if (inverse_mass_load(lower) == 0.) return;
    support_load_store(lower, support_load_load(lower) + load);
    support_moment_store(lower, support_moment_load(lower) + moment);
}

// Match the first moment of the modelled pressure to the load's moment.
void distribute(uint id, float3 x, float3 y, float3 up, uint lane, bool defer) {
    const uint end = 0xffffffff;
    float load = support_load_load(id);
    if (support_count_load(id) == 0 || load <= 0.) return;
    float3 centre = position_load(id);
    float2 mean = float2(0);
    float xx = 0., xy = 0., yy = 0.;
    uint samples = 0;
    for (uint p = support_head_load(id); p != end; p = support_next_load(p)) {
        if (!supportedLower(otherBody(p,id))) continue;
        for (uint k = 0; k < contact_count_load(p); ++k) {
            float2 r = coordinates(p, k, id, centre, x, y);
            mean += r;
            xx += r.x*r.x;
            xy += r.x*r.y;
            yy += r.y*r.y;
            ++samples;
        }
    }
    if (samples == 0) return;
    mean /= float(samples);
    xx = xx / float(samples) - mean.x*mean.x;
    xy = xy / float(samples) - mean.x*mean.y;
    yy = yy / float(samples) - mean.y*mean.y;
    float3 arm = support_moment_load(id) / load;
    float2 offset = float2(dot(arm,x), dot(arm,y)) - mean;
    float det = xx*yy - xy*xy, trace = xx+yy;
    float2 slope = float2(0);
    if (trace > 1e-10) {
        if (det > 1e-5 * trace*trace) {
            slope = float2(yy*offset.x - xy*offset.y, xx*offset.y - xy*offset.x) / det;
        } else {
            // A line patch can carry the moment along its one supported axis.
            slope = float2(xx*offset.x + xy*offset.y, xy*offset.x + yy*offset.y) / (trace*trace);
        }
    }
    if (any((asuint(slope) & 0x7f800000u) == 0x7f800000u)) slope = float2(0);
    float sum = 0.;
    for (uint p = support_head_load(id); p != end; p = support_next_load(p)) {
        if (!supportedLower(otherBody(p,id))) continue;
        for (uint k = 0; k < contact_count_load(p); ++k)
            sum += max(0., 1. + dot(coordinates(p,k,id,centre,x,y) - mean, slope));
    }
    bool validSum = sum > 0. && (asuint(sum) & 0x7f800000u) != 0x7f800000u;
    for (uint p = support_head_load(id); p != end; p = support_next_load(p)) {
        uint lower = otherBody(p,id);
        if (!supportedLower(lower)) continue;
        uint points = contact_count_load(p);
        float total = 0.;
        for (uint k = 0; k < points; ++k) total += normal_impulse_load(4*p+k);
        float transmitted = 0.;
        float3 moment = float3(0);
        for (uint k = 0; k < points; ++k) {
            float weight = validSum ? max(0., 1. + dot(coordinates(p,k,id,centre,x,y) - mean, slope)) : 1.;
            float share = load * weight / (validSum ? sum : float(samples));
            transmitted += share;
            float3 anchor = pair_a_load(p) == lower ? anchor_a_load(4*p+k) : anchor_b_load(4*p+k);
            moment += share * (anchor - position_load(lower));
            if (total == 0.)
                normal_impulse_store(4*p+k, share / abs(dot(normal_load(p),up)));
        }
        if (defer) {
            pendingLower[lane] = lower;
            pendingLoad[lane] = transmitted;
            pendingMoment[lane] = moment;
        } else {
            applyLoad(lower, transmitted, moment);
        }
    }
}

// Only a quiet, upward-facing support can receive a missing impulse.
uint supportUpper(uint pair, float3 up, float g, Inputs inputs) {
    float cosine = dot(normal_load(pair), up);
    if (abs(cosine) < 0.70710678) return 0xffffffff;
    uint a = pair_a_load(pair), b = pair_b_load(pair);
    uint upper = cosine > 0 ? b : a, lower = cosine > 0 ? a : b;
    if (inverse_mass_load(upper) == 0.) return 0xffffffff;
    if (inverse_mass_load(lower) > 0. && dot(position_load(upper)-position_load(lower),up) <= 0.) return 0xffffffff;
    // A gravity kick over one substep sets the velocity scale of a
    // resting contact. Impacts use the measured closing velocity alone.
    float limit = g * inputs.interval;
    if (!quiet(upper, inputs.gravity, inputs.interval, limit) ||
        !quiet(lower, inputs.gravity, inputs.interval, limit)) return 0xffffffff;
    return upper;
}

bool denseIslandActive(uint root, float dt) {
    return local_active_load(root) != 0 && !(local_sweeps_load(root) > 0 && local_reset_load(root) == 0 && dt + local_step_load(root) == dt);
}

void compute(ComputeContext tick, Inputs inputs) {
    if (remaining_load(0) <= 0.) return;
    uint pairCount = required_load(0);
    if (pairCount > inputs.pair_capacity) return;
    float g = length(inputs.gravity);
    if (g == 0.) return;
    float3 up = -inputs.gravity / g;
    const uint end = 0xffffffff;

    // Phase 5: reset dense-support scratch flags (1 thread).
    if (inputs.phase == 5) {
        if (tick.id.x == 0) {
            clock_scratch_store(0, 0);
            clock_scratch_store(1, 0);
        }
        return;
    }

    // Multi-WG dense-island support passes (phases 1..4).
    if (inputs.phase == 1) {
        uint stride = max(1u, inputs.lanes);
        for (uint i = tick.id.x; i < pairCount; i += stride) {
            if (contact_count_load(i) == 0) continue;
            uint a = pair_a_load(i), b = pair_b_load(i);
            uint root = parent_load(inverse_mass_load(a) > 0. ? a : b);
            if (island_size_load(root) <= inputs.max_rows || !denseIslandActive(root, tick.dt)) continue;
            uint entry = end, points = contact_count_load(i);
            if (speculative_load(i) == 0) {
                uint upper = supportUpper(i, up, g, inputs);
                if (upper != end) {
                    float total = 0.;
                    for (uint j = 0; j < points; ++j) total += normal_impulse_load(4 * i + j);
                    uint empty = total == 0. ? 1u : 0u;
                    entry = 2 * upper + empty;
                    if (empty != 0) clock_scratch_atomic_max(0, 1);
                }
            }
            support_next_store(i, entry);
        }
        return;
    }
    if (inputs.phase == 2) {
        if (clock_scratch_load(0) == 0) return;
        uint stride = max(1u, inputs.lanes);
        for (uint id = tick.id.x; id < inputs.body_count; id += stride) {
            uint root = parent_load(id);
            if (island_size_load(root) <= inputs.max_rows || !denseIslandActive(root, tick.dt)) continue;
            support_head_store(id, end);
            support_incoming_store(id, 0);
            support_count_store(id, 0);
            support_moment_store(id, float3(0));
            float im = inverse_mass_load(id);
            float vertical = -dot(inputs.gravity + acceleration_load(id), up);
            support_load_store(id, im > 0. ? max(0., vertical) * inputs.interval / im : 0.);
        }
        return;
    }
    if (inputs.phase == 3) {
        if (clock_scratch_load(0) == 0) return;
        uint stride = max(1u, inputs.lanes);
        for (uint i = tick.id.x; i < pairCount; i += stride) {
            if (contact_count_load(i) == 0) continue;
            uint a = pair_a_load(i), b = pair_b_load(i);
            uint root = parent_load(inverse_mass_load(a) > 0. ? a : b);
            if (island_size_load(root) <= inputs.max_rows || !denseIslandActive(root, tick.dt)) continue;
            uint entry = support_next_load(i);
            if (entry == end) continue;
            uint upper = entry / 2;
            uint prev = support_head_atomic_exchange(upper, i);
            support_next_store(i, prev);
            if ((entry & 1u) != 0) support_count_atomic_max(upper, 1);
            uint lower = otherBody(i, upper);
            if (inverse_mass_load(lower) > 0.) {
                support_incoming_atomic_add(lower, 1);
                clock_scratch_atomic_max(1, 1);
            }
        }
        return;
    }
    if (inputs.phase == 4) {
        if (clock_scratch_load(0) == 0 || clock_scratch_load(1) != 0) return;
        float3 x = normalize(cross(up, abs(up.x) < 0.8 ? float3(1, 0, 0) : float3(0, 1, 0)));
        float3 y = cross(up, x);
        uint stride = max(1u, inputs.lanes);
        for (uint id = tick.id.x; id < inputs.body_count; id += stride) {
            uint root = parent_load(id);
            if (island_size_load(root) <= inputs.max_rows || !denseIslandActive(root, tick.dt)) continue;
            if (support_count_load(id) != 0) distribute(id, x, y, up, 0, false);
        }
        return;
    }

    // Phase 0 (resident islands, plus fallback for stacked multi-level dense islands when needed).
    uint lanes = max(1u, inputs.lanes), root = tick.id.x / lanes, lane = tick.id.x % lanes;
    if (local_active_load(root)==0 || (local_sweeps_load(root)>0 && local_reset_load(root)==0 &&
        tick.dt + local_step_load(root) == tick.dt)) return;
    uint count = island_size_load(root);
    if (count == 0) return;
    bool dense = inputs.max_rows != 0 && count > inputs.max_rows;
    if (dense && (clock_scratch_load(0) == 0 || clock_scratch_load(1) == 0)) return;
    uint firstPair = island_first_load(root), base = member_first_load(root);
    uint members = member_size_load(root);
    uint needsEstimate = 0;
    // Cache the eligible endpoint and whether its patch needs pressure.
    // Pair storage bounds limit body IDs to less than half the u32 range.
    for (uint row = lane; row < count; row += lanes) {
        uint i = colour_pairs_load(firstPair+row);
        uint entry = end, points = contact_count_load(i);
        if (points != 0 && speculative_load(i) == 0) {
            uint upper = supportUpper(i, up, g, inputs);
            if (upper != end) {
                float total = 0.;
                for (uint j = 0; j < points; ++j) total += normal_impulse_load(4*i+j);
                uint empty = total == 0. ? 1u : 0u;
                entry = 2*upper + empty;
                needsEstimate |= empty;
            }
        }
        support_next_store(i,entry);
    }
    missing[lane] = needsEstimate;
    if (lanes > 1) GroupMemoryBarrierWithGroupSync();
    for (uint other = 0; other < lanes && needsEstimate == 0; ++other)
        needsEstimate |= missing[other];
    if (needsEstimate == 0) return;

    for (uint row = lane; row < members; row += lanes) {
        uint id = member_rows_load(base+row);
        support_head_store(id, end);
        support_incoming_store(id, 0);
        support_count_store(id, 0);
        support_moment_store(id, float3(0));
        float im = inverse_mass_load(id);
        float vertical = -dot(inputs.gravity + acceleration_load(id), up);
        support_load_store(id, im > 0. ? max(0., vertical) * inputs.interval / im : 0.);
    }
    // Insert in reverse canonical order so each adjacency list is sorted.
    // Strictly decreasing height among active bodies makes the graph acyclic.
    if (lanes > 1) DeviceMemoryBarrierWithGroupSync();
    for (uint high = count; high > 0;) {
        uint low = high - min(high, lanes), row = low+lane;
        uint pair = row < high ? colour_pairs_load(firstPair+row) : end;
        uint entry = row < high ? support_next_load(pair) : end;
        uint upper = entry == end ? end : entry / 2;
        endpoints[lane] = upper;
        if (lanes > 1) GroupMemoryBarrierWithGroupSync();
        bool anyUpper = false;
        for (uint i = 0; i < lanes; ++i) {
            if (endpoints[i] != end) { anyUpper = true; break; }
        }
        if (lanes > 1) GroupMemoryBarrierWithGroupSync();
        if (!anyUpper) { high = low; continue; }
        bool head = false;
        if (upper != end) {
            head = true;
            for (uint i = 0; i < lane; ++i) {
                if (endpoints[i] == upper) { head = false; break; }
            }
            uint next = support_head_load(upper);
            for (uint i = lane + 1; i < lanes; ++i) {
                if (endpoints[i] == upper) { next = colour_pairs_load(firstPair+low+i); break; }
            }
            support_next_store(pair,next);
            if ((entry & 1u) != 0) support_count_atomic_max(upper,1);
            uint lower = otherBody(pair,upper);
            if (inverse_mass_load(lower) > 0.) support_incoming_atomic_add(lower,1);
        }
        if (lanes > 1) DeviceMemoryBarrierWithGroupSync();
        if (head) support_head_store(upper,pair);
        if (lanes > 1) DeviceMemoryBarrierWithGroupSync();
        high = low;
    }
    uint block = (members + lanes - 1) / lanes;
    uint begin = min(lane * block, members);
    uint finish = min(begin + block, members);
    bool local = members <= localCapacity;
    if (local) for (uint i = begin; i < finish; ++i) localDegree[i] = support_incoming_load(member_rows_load(base+i));
    uint roots = 0;
    for (uint i = begin; i < finish; ++i)
        if (degree(member_rows_load(base+i),local) == 0) ++roots;
    initialCount[lane] = roots;
    if (lanes > 1) GroupMemoryBarrierWithGroupSync();
    uint offset = 0;
    for (uint i = 0; i < lane; ++i) offset += initialCount[i];
    for (uint i = begin; i < finish; ++i) {
        uint id = member_rows_load(base+i);
        if (degree(id,local) == 0) setOrder(offset++,id,local,base);
    }
    if (lanes > 1) AllMemoryBarrierWithGroupSync();
    if (lane == 0) {
        uint tail = 0;
        for (uint i = 0; i < lanes; ++i) tail += initialCount[i];
        uint level = 0, levelEnd = tail;
        for (uint head = 0; head < tail; ++head) {
            if (head == levelEnd) { ++level; levelEnd = tail; }
            uint id = ordered(head,local,base);
            setDegree(id,2*level,local);
            for (uint p = support_head_load(id); p != end; p = support_next_load(p)) {
                uint lower = otherBody(p,id);
                if (inverse_mass_load(lower) == 0.) continue;
                uint incoming = degree(lower,local)-1;
                setDegree(lower,incoming,local);
                if (incoming == 0) setOrder(tail++,lower,local,base);
            }
        }
        // Mark only paths terminating on fixed scenery, bottom to top.
        for (uint j = tail; j > 0; --j) {
            uint id = ordered(j-1,local,base), supports = 0;
            bool needed = support_count_load(id) != 0;
            for (uint p = support_head_load(id); p != end; p = support_next_load(p)) {
                uint lower = otherBody(p,id);
                if (inverse_mass_load(lower) == 0. || support_count_load(lower) != 0) {
                    ++supports;
                    if (inverse_mass_load(lower) > 0.) needed = needed || (degree(lower,local) & 1u) != 0;
                }
            }
            support_count_store(id,supports);
            if (needed && supports != 0) setDegree(id,degree(id,local) | 1u,local);
        }
        // Only ancestors of missing pressures can affect the result. Keep
        // their FIFO order, so every load and moment adds in the same order.
        uint active = 0;
        for (uint i = 0; i < tail; ++i) {
            uint id = ordered(i,local,base);
            if ((degree(id,local) & 1u) != 0) setOrder(active++,id,local,base);
        }
        queueSize = active;
    }
    if (lanes > 1) AllMemoryBarrierWithGroupSync();
    if (local) {
        for (uint i = begin; i < finish; ++i) {
            support_order_store(base+i,localOrder[i]);
            support_incoming_store(member_rows_load(base+i),localDegree[i]);
        }
    }
    float3 x = normalize(cross(up, abs(up.x) < 0.8 ? float3(1,0,0) : float3(0,1,0)));
    float3 y = cross(up, x);
    // FIFO order is topological. Bodies at the same level cannot transmit
    // to one another. Commit their loads in FIFO order to preserve rounding.
    for (uint first = 0; first < queueSize;) {
        if (lane == 0) {
            uint limit = min(first + lanes, queueSize);
            uint level = degree(ordered(first,local,base),local);
            uint next = first + 1;
            while (next < limit && degree(ordered(next,local,base),local) == level) ++next;
            batchEnd = next;
        }
        if (lanes > 1) GroupMemoryBarrierWithGroupSync();
        uint next = batchEnd;
        pendingLower[lane] = end;
        if (first + lane < next) {
            uint id = ordered(first + lane,local,base);
            if (support_count_load(id) == 1) distribute(id, x, y, up, lane, true);
        }
        if (lanes > 1) AllMemoryBarrierWithGroupSync();
        if (lane == 0) {
            for (uint j = first; j < next; ++j) {
                uint i = j - first, lower = pendingLower[i];
                if (lower != end) applyLoad(lower, pendingLoad[i], pendingMoment[i]);
                else {
                    uint id = ordered(j,local,base);
                    if (support_count_load(id) > 1) distribute(id, x, y, up, 0, false);
                }
            }
        }
        if (lanes > 1) AllMemoryBarrierWithGroupSync();
        first = next;
    }
}
