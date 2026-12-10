// The heap is derived, never authored: the least power of two holding every
// body. Zero when it does not fit the bound storage. Shared by sort_bounds,
// build_bounds and query_pairs via bounds_heap.slang.
uint heapLeaves(uint bodies, uint capacity) {
    uint leaves = bodies <= 1 ? 1 : 2u << uint(firstbithigh(bodies - 1));
    return leaves != 0 && leaves <= capacity ? leaves : 0;
}
