// Independent dynamic islands can choose their colours concurrently. Within
// each island process contacts in pair-ID order, including overflow batches.
struct Inputs {
    uint body_count; uint pair_capacity; uint lanes; uint active; uint colour_roots;
    uint phase = 0; uint shift = 0; uint groups = 1;
};
groupshared uint blockSizes[64];
groupshared uint roots[64];
groupshared uint positions[64];
groupshared uint tileScan[64];
groupshared uint tileBase;
groupshared uint tileUniformRoot;
groupshared uint tileMixed;

void colourIsland(uint first, uint size) {
    uint batch = 0, colours = 0;
    for (uint i = first; i < first + size; ++i) {
        uint pair = colour_pairs_load(i);
        uint a = pair_a_load(pair), b = pair_b_load(pair);
        bool activeA = inverse_mass_load(a) > 0, activeB = inverse_mass_load(b) > 0;
        uint usedA = activeA && batch_load(a) == batch ? mask_load(a) : 0;
        uint usedB = activeB && batch_load(b) == batch ? mask_load(b) : 0;
        uint c = chooseColour(batch, usedA, usedB);
        colour_store(pair, c);
        while (colours <= c) colour_sizes_store(first + colours++, 0);
        colour_sizes_store(first + c, colour_sizes_load(first + c) + 1);
        if (activeA) { mask_store(a, usedA); batch_store(a, batch); }
        if (activeB) { mask_store(b, usedB); batch_store(b, batch); }
    }
    colour_count_atomic_max(0, colours);
    uint offset = first;
    for (uint c = 0; c < colours; ++c) {
        uint n = colour_sizes_load(first + c);
        colour_offsets_store(first + c, offset);
        if (n > 0) colour_end_store(offset, offset + n);
        offset += n;
    }
    for (uint i = first; i < first + size; ++i) {
        uint pair = colour_pairs_load(i), c = first + colour_load(pair);
        uint index = colour_offsets_load(c);
        island_pairs_store(index, pair);
        colour_offsets_store(c, index + 1);
    }
}

// A workgroup owns a component's conflict masks and disjoint output slice.
// Keep the ordered greedy walk in workgroup memory when the component fits.
// Larger components take the identical colour rule with their arena columns.
static const uint residentRows = 256;
static const uint sharedMembers = 1024;
groupshared uint2 endpoints[residentRows];
groupshared uint2 masks[sharedMembers];
groupshared uint histogram[residentRows], cursor[residentRows];
groupshared uint coloursForPair[residentRows], order[residentRows];
groupshared uint sOff[16], sRunStart[16], sRunEnd[16];
groupshared uint usedColours;

void colourMediumIsland(uint root, uint first, uint count, uint members, uint lane) {
    for (uint i = lane; i < members; i += 64) masks[i] = uint2(0);
    for (uint c = lane; c < residentRows; c += 64) histogram[c] = 0;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        uint batch = 0, colours = 0;
        for (uint i = 0; i < count; ++i) {
            uint pair = colour_pairs_load(first + i);
            uint a = pair_a_load(pair), b = pair_b_load(pair);
            bool wa = inverse_mass_load(a) > 0., wb = inverse_mass_load(b) > 0.;
            uint ma = wa ? member_index_load(a) : sharedMembers;
            uint mb = wb ? member_index_load(b) : sharedMembers;
            uint usedA = 0, usedB = 0;
            if (ma < sharedMembers) { uint2 prev = masks[ma]; if (prev.y == batch) usedA = prev.x; }
            if (mb < sharedMembers) { uint2 prev = masks[mb]; if (prev.y == batch) usedB = prev.x; }
            uint c = chooseColour(batch, usedA, usedB);
            if (ma < sharedMembers) masks[ma] = uint2(usedA, batch);
            if (mb < sharedMembers) masks[mb] = uint2(usedB, batch);
            colour_store(pair, c);
            if (c < residentRows) {
                histogram[c]++;
            } else {
                while (colours <= c) {
                    if (colours >= residentRows) colour_sizes_store(first + colours, 0);
                    ++colours;
                }
                colour_sizes_store(first + c, colour_sizes_load(first + c) + 1);
            }
            colours = max(colours, c + 1);
        }
        uint offset = first;
        for (uint c = 0; c < colours; ++c) {
            uint n = c < residentRows ? histogram[c] : colour_sizes_load(first + c);
            if (c < residentRows) cursor[c] = offset;
            else colour_offsets_store(first + c, offset);
            if (n > 0) colour_end_store(offset, offset + n);
            offset += n;
        }
        for (uint i = 0; i < count; ++i) {
            uint pair = colour_pairs_load(first + i);
            uint c = colour_load(pair);
            uint dest;
            if (c < residentRows) {
                dest = cursor[c]++;
            } else {
                dest = colour_offsets_load(first + c);
                colour_offsets_store(first + c, dest + 1);
            }
            island_pairs_store(dest, pair);
        }
        usedColours = colours;
        colour_count_atomic_max(0, colours);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = lane; i < members; i += 64) {
        uint body = member_rows_load(member_first_load(root) + i);
        mask_store(body, masks[i].x);
        batch_store(body, masks[i].y);
    }
    uint localColours = min(usedColours, residentRows);
    for (uint c = lane; c < localColours; c += 64) {
        colour_sizes_store(first + c, histogram[c]);
        colour_offsets_store(first + c, cursor[c]);
    }
}

void colourRoot(uint root, uint lane) {
    uint count = island_size_load(root);
    if (count == 0) return;
    uint first = island_first_load(root), members = member_size_load(root);
    if (count > residentRows || members > residentRows) {
        if (members <= sharedMembers) {
            colourMediumIsland(root, first, count, members, lane);
            return;
        }
        if (lane == 0) colourIsland(first,count);
        return;
    }
    for (uint i=lane; i<members; i+=64) masks[i]=uint2(0);
    for (uint i=lane; i<count; i+=64) {
        uint pair = colour_pairs_load(first+i);
        uint a = pair_a_load(pair), b = pair_b_load(pair);
        endpoints[i]=uint2(inverse_mass_load(a)>0. ? member_index_load(a) : residentRows,
                           inverse_mass_load(b)>0. ? member_index_load(b) : residentRows);
        histogram[i]=0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane==0) {
        uint batch=0, colours=0;
        for (uint i=0; i<count; ++i) {
            uint2 ids=endpoints[i];
            uint a=ids.x, b=ids.y;
            uint usedA=0, usedB=0;
            if (a<residentRows) { uint2 previous=masks[a]; if (previous.y==batch) usedA=previous.x; }
            if (b<residentRows) { uint2 previous=masks[b]; if (previous.y==batch) usedB=previous.x; }
            uint c=chooseColour(batch,usedA,usedB);
            if (a<residentRows) masks[a]=uint2(usedA,batch);
            if (b<residentRows) masks[b]=uint2(usedB,batch);
            coloursForPair[i]=c;
            histogram[c]++;
            colours=max(colours,c+1);
        }
        uint offset=first;
        for (uint c=0; c<colours; ++c) {
            cursor[c]=offset;
            offset+=histogram[c];
        }
        for (uint i=0; i<count; ++i) order[i]=cursor[coloursForPair[i]]++;
        usedColours=colours;
        colour_count_atomic_max(0,colours);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i=lane; i<count; i+=64) {
        uint pair=colour_pairs_load(first+i);
        colour_store(pair,coloursForPair[i]);
        island_pairs_store(order[i],pair);
    }
    for (uint i=lane; i<members; i+=64) {
        uint body=member_rows_load(member_first_load(root)+i);
        mask_store(body,masks[i].x);
        batch_store(body,masks[i].y);
    }
    for (uint c=lane; c<usedColours; c+=64) {
        uint n=histogram[c], end=cursor[c];
        colour_sizes_store(first+c,n);
        colour_offsets_store(first+c,end);
        if (n!=0) colour_end_store(end-n,end);
    }
}

void partition(uint count, uint first, uint end, uint lane, uint lanes, bool members) {
    uint total = 0;
    for (uint id = first; id < end; ++id) total += members ? member_size_load(id) : island_size_load(id);
    blockSizes[lane] = total;
    if (lanes > 1) GroupMemoryBarrierWithGroupSync();
    uint offset = 0;
    for (uint i = 0; i < lane; ++i) offset += blockSizes[i];
    for (uint id = first; id < end; ++id) {
        if (members) {
            member_first_store(id,offset);
            offset += member_size_load(id);
            member_size_store(id,0);
        } else {
            island_first_store(id,offset);
            offset += island_size_load(id);
            island_size_store(id,0);
        }
    }
    if (lanes > 1) DeviceMemoryBarrierWithGroupSync();
    // Stable partition. Each island then owns its entire slice, including
    // colour histograms, output rows and all dynamic-body conflict masks.
    for (uint tile = 0; tile < count; tile += lanes) {
        uint pair = tile + lane;
        uint root = 0xffffffff;
        if (pair < count) root = members ? parent_load(pair) : colour_load(pair);
        roots[lane] = root;
        tileScan[lane] = root != 0xffffffff ? 1u : 0u;
        if (lane == 0) { tileUniformRoot = 0xffffffff; tileMixed = 0u; }
        if (lanes > 1) GroupMemoryBarrierWithGroupSync();
        if (lane == 0) {
            uint firstRoot = 0xffffffff;
            uint mixed = 0u;
            for (uint i = 0; i < lanes; ++i) {
                uint r = roots[i];
                if (r == 0xffffffff) continue;
                if (firstRoot == 0xffffffff) firstRoot = r;
                else if (r != firstRoot) { mixed = 1u; break; }
            }
            tileUniformRoot = firstRoot;
            tileMixed = mixed;
        }
        if (lanes > 1) GroupMemoryBarrierWithGroupSync();
        uint uRoot = tileUniformRoot;
        uint isMixed = tileMixed;
        if (lanes > 1) GroupMemoryBarrierWithGroupSync();
        if (uRoot == 0xffffffff) continue; // Entire tile is empty!
        if (isMixed == 0u) {
            // Fast path (99% of tiles in a giant pile): single distinct root in tile.
            // 6-step parallel inclusive prefix sum in groupshared memory.
            for (uint stride = 1u; stride < lanes; stride <<= 1u) {
                uint add = lane >= stride ? tileScan[lane - stride] : 0u;
                GroupMemoryBarrierWithGroupSync();
                tileScan[lane] += add;
                GroupMemoryBarrierWithGroupSync();
            }
            if (lane + 1u == lanes) {
                uint totalTile = tileScan[lane];
                if (members) {
                    uint n = member_size_load(uRoot);
                    tileBase = member_first_load(uRoot) + n;
                    member_size_store(uRoot, n + totalTile);
                } else {
                    uint n = island_size_load(uRoot);
                    tileBase = island_first_load(uRoot) + n;
                    island_size_store(uRoot, n + totalTile);
                }
            }
            if (lanes > 1) GroupMemoryBarrierWithGroupSync();
            if (root != 0xffffffff) {
                uint row = tileBase + tileScan[lane] - 1u;
                if (members) {
                    member_rows_store(row, pair);
                    member_index_store(pair, row - member_first_load(uRoot));
                } else colour_pairs_store(row, pair);
            }
            if (lanes > 1) GroupMemoryBarrierWithGroupSync();
            continue;
        }
        uint leader = lane, rank = 0;
        if (root != 0xffffffff) {
            for (uint i = 0; i < lane; ++i) {
                if (roots[i] == root) {
                    leader = min(leader, i);
                    ++rank;
                }
            }
            if (leader == lane) {
                uint size = 1;
                for (uint i = lane + 1; i < lanes; ++i)
                    if (roots[i] == root) ++size;
                if (members) {
                    uint n = member_size_load(root);
                    positions[lane] = member_first_load(root)+n;
                    member_size_store(root,n+size);
                } else {
                    uint n = island_size_load(root);
                    positions[lane] = island_first_load(root)+n;
                    island_size_store(root,n+size);
                }
            }
        }
        if (lanes > 1) GroupMemoryBarrierWithGroupSync();
        if (root != 0xffffffff) {
            uint row = positions[leader]+rank;
            if (members) {
                member_rows_store(row,pair);
                member_index_store(pair,row-member_first_load(root));
            } else colour_pairs_store(row,pair);
        }
        if (lanes > 1) GroupMemoryBarrierWithGroupSync();
    }
}

uint loadRadixKey(uint idx, uint srcIsB, uint isMembers) {
    if (isMembers != 0) return srcIsB != 0 ? support_incoming_load(idx) : member_index_load(idx);
    return srcIsB != 0 ? colour_end_load(idx) : colour_load(idx);
}

uint loadRadixVal(uint idx, uint srcIsB, uint isMembers) {
    if (isMembers != 0) return srcIsB != 0 ? support_order_load(idx) : member_rows_load(idx);
    return srcIsB != 0 ? island_pairs_load(idx) : colour_pairs_load(idx);
}

void storeRadixPair(uint idx, uint k, uint v, uint dstIsB, uint isMembers) {
    if (isMembers != 0) {
        if (dstIsB != 0) { support_incoming_store(idx, k); support_order_store(idx, v); }
        else { member_index_store(idx, k); member_rows_store(idx, v); }
    } else {
        if (dstIsB != 0) { colour_end_store(idx, k); island_pairs_store(idx, v); }
        else { colour_store(idx, k); colour_pairs_store(idx, v); }
    }
}

void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0) <= 0. || graph_cache_load(0) != 0) return;
    uint count = required_load(0);
    if (count > inputs.pair_capacity) return;
    if (inputs.colour_roots != 0) {
        if (inputs.colour_roots > 1 && island_size_load(ctx.id.x/64) > inputs.colour_roots) return;
        colourRoot(ctx.id.x/64, ctx.id.x%64);
        return;
    }

    uint gid = ctx.id.x;
    uint lane = gid % 64;
    uint wg = gid / 64;

    if (inputs.phase == 0) {
        uint lanes = max(1u, inputs.lanes);
        uint block = (inputs.body_count + lanes - 1) / lanes;
        uint first = min(gid * block, inputs.body_count);
        uint end = min(first + block, inputs.body_count);
        for (uint id = first; id < end; ++id) {
            island_size_store(id, 0);
            member_size_store(id, 0);
            mask_store(id, 0);
            batch_store(id, 0);
        }
        if (gid == 0) colour_count_store(0, 0);
        if (lanes > 1) DeviceMemoryBarrierWithGroupSync();
        for (uint id = gid; id < inputs.active; id += lanes) member_size_atomic_add(parent_load(id), 1);
        for (uint pair = gid; pair < count; pair += lanes) {
            uint root = 0xffffffff;
            if (contact_count_load(pair) != 0) {
                uint body = pair_a_load(pair);
                if (inverse_mass_load(body) == 0) body = pair_b_load(pair);
                root = parent_load(body);
                island_size_atomic_add(root, 1);
            }
            colour_store(pair, root);
        }
        if (lanes > 1) DeviceMemoryBarrierWithGroupSync();
        partition(count, first, end, gid, lanes, false);
        partition(inputs.active, first, end, gid, lanes, true);
        if (gid == 0) graph_cache_store(1, 1);
        return;
    }

    // Phase 1: zero per-body counters, masks, batches and colour_count.
    if (inputs.phase == 1) {
        for (uint id = gid; id < inputs.body_count; id += max(1u, inputs.lanes)) {
            island_size_store(id, 0);
            island_first_store(id, 0);
            member_size_store(id, 0);
            member_first_store(id, 0);
            mask_store(id, 0);
            batch_store(id, 0);
        }
        if (gid == 0) colour_count_store(0, 0);
        return;
    }

    // Phase 2: prepare (root, pair) or (parent, body) arrays for radix sort.
    if (inputs.phase == 2) {
        uint dstIsB = inputs.shift & 1u;
        uint isMembers = (inputs.shift >> 1) & 1u;
        uint stride = max(1u, inputs.lanes);
        if (isMembers != 0) {
            for (uint id = gid; id < inputs.active; id += stride) {
                storeRadixPair(id, parent_load(id), id, dstIsB, 1u);
            }
        } else {
            for (uint pair = gid; pair < count; pair += stride) {
                uint root = inputs.active;
                if (contact_count_load(pair) != 0) {
                    uint body = pair_a_load(pair);
                    if (inverse_mass_load(body) == 0) body = pair_b_load(pair);
                    root = parent_load(body);
                }
                storeRadixPair(pair, root, pair, dstIsB, 0u);
            }
        }
        return;
    }

    uint bitShift = inputs.shift & 31u;
    uint srcIsB = (inputs.shift >> 5) & 1u;
    uint isMembers = (inputs.shift >> 6) & 1u;
    uint n = isMembers != 0 ? inputs.active : count;
    uint G = max(1u, inputs.groups);

    // Phase 3: fixed-grid 4-bit register histogram per contiguous WG chunk.
    // Reuses masks[b * 64 + lane].x (1024 entries) so groupshared stays < 16 KiB.
    if (inputs.phase == 3) {
        if (wg >= G) return;
        uint chunk = (n + G - 1) / G;
        uint start = min(wg * chunk, n), end = min(start + chunk, n);
        uint h[16];
        for (uint b = 0; b < 16; ++b) h[b] = 0;
        for (uint i = start + lane; i < end; i += 64) {
            uint d = (loadRadixKey(i, srcIsB, isMembers) >> bitShift) & 15u;
            h[d] += 1;
        }
        for (uint b = 0; b < 16; ++b) masks[b * 64 + lane].x = h[b];
        GroupMemoryBarrierWithGroupSync();
        if (lane < 16) {
            uint sum = 0;
            for (uint l = 0; l < 64; ++l) sum += masks[lane * 64 + l].x;
            radix_hist_store(lane * G + wg, sum);
        }
        return;
    }

    // Phase 4: scan each digit row (16 WGs, 1 WG per digit, G <= 256).
    if (inputs.phase == 4) {
        if (wg >= 16) return;
        uint base = lane * 4;
        uint c0 = base + 0 < G ? radix_hist_load(wg * G + base + 0) : 0u;
        uint c1 = base + 1 < G ? radix_hist_load(wg * G + base + 1) : 0u;
        uint c2 = base + 2 < G ? radix_hist_load(wg * G + base + 2) : 0u;
        uint c3 = base + 3 < G ? radix_hist_load(wg * G + base + 3) : 0u;
        uint s0 = c0, s1 = s0 + c1, s2 = s1 + c2, s3 = s2 + c3;
        blockSizes[lane] = s3;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 1; step < 64; step <<= 1) {
            uint prev = lane >= step ? blockSizes[lane - step] : 0u;
            GroupMemoryBarrierWithGroupSync();
            blockSizes[lane] += prev;
            GroupMemoryBarrierWithGroupSync();
        }
        uint off = lane == 0 ? 0u : blockSizes[lane - 1];
        if (base + 0 < G) radix_hist_store(wg * G + base + 0, off);
        if (base + 1 < G) radix_hist_store(wg * G + base + 1, off + s0);
        if (base + 2 < G) radix_hist_store(wg * G + base + 2, off + s1);
        if (base + 3 < G) radix_hist_store(wg * G + base + 3, off + s2);
        if (lane == 63) radix_hist_store(16 * G + wg, blockSizes[63]);
        return;
    }

    // Phase 5: scan the 16 digit totals (1 WG).
    if (inputs.phase == 5) {
        if (wg != 0) return;
        if (lane == 0) {
            uint sum = 0;
            for (uint d = 0; d < 16; ++d) {
                uint v = radix_hist_load(16 * G + d);
                radix_hist_store(16 * G + d, sum);
                sum += v;
            }
        }
        return;
    }

    // Phase 6: stable 4-bit coalesced scatter over each WG's contiguous chunk.
    if (inputs.phase == 6) {
        if (wg >= G) return;
        uint dstIsB = 1u - srcIsB;
        if (lane < 16) sOff[lane] = radix_hist_load(16 * G + lane) + radix_hist_load(lane * G + wg);
        GroupMemoryBarrierWithGroupSync();
        uint chunk = (n + G - 1) / G;
        uint start = min(wg * chunk, n), end = min(start + chunk, n);
        for (uint tileStart = start; tileStart < end; tileStart += 256) {
            uint tileN = min(256u, end - tileStart);
            uint base = lane * 4;
            uint k0 = 0, k1 = 0, k2 = 0, k3 = 0;
            uint v0 = 0, v1 = 0, v2 = 0, v3 = 0;
            uint d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            uint r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            for (uint b = 0; b < 16; ++b) masks[b * 64 + lane].x = 0;
            if (base + 0 < tileN) {
                k0 = loadRadixKey(tileStart + base + 0, srcIsB, isMembers);
                v0 = loadRadixVal(tileStart + base + 0, srcIsB, isMembers);
                d0 = (k0 >> bitShift) & 15u;
                r0 = masks[d0 * 64 + lane].x++;
            }
            if (base + 1 < tileN) {
                k1 = loadRadixKey(tileStart + base + 1, srcIsB, isMembers);
                v1 = loadRadixVal(tileStart + base + 1, srcIsB, isMembers);
                d1 = (k1 >> bitShift) & 15u;
                r1 = masks[d1 * 64 + lane].x++;
            }
            if (base + 2 < tileN) {
                k2 = loadRadixKey(tileStart + base + 2, srcIsB, isMembers);
                v2 = loadRadixVal(tileStart + base + 2, srcIsB, isMembers);
                d2 = (k2 >> bitShift) & 15u;
                r2 = masks[d2 * 64 + lane].x++;
            }
            if (base + 3 < tileN) {
                k3 = loadRadixKey(tileStart + base + 3, srcIsB, isMembers);
                v3 = loadRadixVal(tileStart + base + 3, srcIsB, isMembers);
                d3 = (k3 >> bitShift) & 15u;
                r3 = masks[d3 * 64 + lane].x++;
            }
            GroupMemoryBarrierWithGroupSync();
            if (lane < 16) {
                uint sum = 0;
                for (uint l = 0; l < 64; ++l) {
                    uint c = masks[lane * 64 + l].x;
                    masks[lane * 64 + l].x = sum;
                    sum += c;
                }
                sRunEnd[lane] = sum;
            }
            GroupMemoryBarrierWithGroupSync();
            if (lane == 0) {
                uint sum = 0;
                for (uint b = 0; b < 16; ++b) {
                    uint c = sRunEnd[b];
                    sRunStart[b] = sum;
                    sum += c;
                    sRunEnd[b] = sum;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (base + 0 < tileN) { uint dst = sRunStart[d0] + masks[d0 * 64 + lane].x + r0; endpoints[dst] = uint2(k0, v0); }
            if (base + 1 < tileN) { uint dst = sRunStart[d1] + masks[d1 * 64 + lane].x + r1; endpoints[dst] = uint2(k1, v1); }
            if (base + 2 < tileN) { uint dst = sRunStart[d2] + masks[d2 * 64 + lane].x + r2; endpoints[dst] = uint2(k2, v2); }
            if (base + 3 < tileN) { uint dst = sRunStart[d3] + masks[d3 * 64 + lane].x + r3; endpoints[dst] = uint2(k3, v3); }
            GroupMemoryBarrierWithGroupSync();
            for (uint j = 0; j < 4; ++j) {
                uint idx = base + j;
                if (idx < tileN) {
                    uint2 kv = endpoints[idx];
                    uint d = (kv.x >> bitShift) & 15u;
                    uint gDst = sOff[d] + (idx - sRunStart[d]);
                    storeRadixPair(gDst, kv.x, kv.y, dstIsB, isMembers);
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (lane < 16) sOff[lane] += sRunEnd[lane] - sRunStart[lane];
            GroupMemoryBarrierWithGroupSync();
        }
        return;
    }

    // Phase 7: extract island_first / island_end from sorted pairs.
    if (inputs.phase == 7) {
        uint stride = max(1u, inputs.lanes);
        for (uint i = gid; i < count; i += stride) {
            uint r = colour_load(i);
            if (r >= inputs.active) continue;
            if (i == 0 || colour_load(i - 1) != r) island_first_store(r, i);
            if (i + 1 == count || colour_load(i + 1) != r) island_size_store(r, i + 1);
        }
        return;
    }

    // Phase 8: extract member_first / member_end from sorted members and convert island_end -> island_size.
    if (inputs.phase == 8) {
        uint stride = max(1u, inputs.lanes);
        for (uint i = gid; i < inputs.active; i += stride) {
            uint end = island_size_load(i);
            if (end > 0) island_size_store(i, end - island_first_load(i));
            uint r = member_index_load(i);
            if (i == 0 || member_index_load(i - 1) != r) member_first_store(r, i);
            if (i + 1 == inputs.active || member_index_load(i + 1) != r) member_size_store(r, i + 1);
        }
        return;
    }

    // Phase 9: finalize member_size, member_index, and mark graph_cache[1] = 1.
    if (inputs.phase == 9) {
        uint stride = max(1u, inputs.lanes);
        for (uint i = gid; i < inputs.active; i += stride) {
            uint end = member_size_load(i);
            if (end > 0) member_size_store(i, end - member_first_load(i));
            uint body = member_rows_load(i);
            uint r = parent_load(body);
            member_index_store(body, i - member_first_load(r));
        }
        if (gid == 0) graph_cache_store(1, 1);
        return;
    }
}
