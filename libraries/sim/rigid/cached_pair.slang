static const uint missingPair = 0xffffffff;

#ifdef RIGID_COMPOUND
typedef uint4 PairKey;
PairKey makePairKey(uint a, uint b, uint sa, uint sb) { return uint4(a, b, sa, sb); }
bool pairKeyLess(PairKey lhs, PairKey rhs) {
    if (lhs.x != rhs.x) return lhs.x < rhs.x;
    if (lhs.y != rhs.y) return lhs.y < rhs.y;
    if (lhs.z != rhs.z) return lhs.z < rhs.z;
    return lhs.w < rhs.w;
}
#else
typedef uint2 PairKey;
PairKey makePairKey(uint a, uint b, uint sa, uint sb) { return uint2(a, b); }
bool pairKeyLess(PairKey lhs, PairKey rhs) {
    return lhs.x < rhs.x || (lhs.x == rhs.x && lhs.y < rhs.y);
}
#endif

interface IPairRows {
    PairKey loadPair(uint row);
}

struct CachedPairRows : IPairRows {
    PairKey loadPair(uint row) {
#ifdef RIGID_COMPOUND
        return uint4(cached_a_load(row), cached_b_load(row), cached_shape_a_load(row), cached_shape_b_load(row));
#else
        return uint2(cached_a_load(row), cached_b_load(row));
#endif
    }
}

// Pair streams use canonical lexicographic order. Try the row hint first
// because the broad phase usually keeps a surviving pair in the same row.
uint findPair<Rows : IPairRows>(Rows rows, uint count, uint hint, PairKey key) {
    if (hint < count && all(rows.loadPair(hint) == key)) return hint;
    uint lo = 0, hi = count;
    while (lo < hi) {
        uint mid = lo + (hi - lo) / 2;
        PairKey candidate = rows.loadPair(mid);
        if (pairKeyLess(candidate, key)) lo = mid + 1;
        else hi = mid;
    }
    return lo < count && all(rows.loadPair(lo) == key) ? lo : missingPair;
}

uint cachedPairKey(uint hint, uint a, uint b, uint sa, uint sb) {
    return findPair(CachedPairRows(), cached_count_load(0), hint, makePairKey(a, b, sa, sb));
}

bool sameCachedRow(uint row, uint a, uint b, uint sa, uint sb) {
    if (row >= cached_count_load(0)) return false;
#ifdef RIGID_COMPOUND
    return cached_a_load(row) == a && cached_b_load(row) == b
        && cached_shape_a_load(row) == sa && cached_shape_b_load(row) == sb;
#else
    return cached_a_load(row) == a && cached_b_load(row) == b;
#endif
}

#ifndef RIGID_COMPOUND
uint cachedPair(uint hint, uint a, uint b) {
    return findPair(CachedPairRows(), cached_count_load(0), hint, uint2(a, b));
}
#endif
