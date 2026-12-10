// Offsets already group pairs by their smaller ID. Sort each disjoint segment
// by the larger ID before assigning constraints to colors.
struct Inputs { uint capacity; uint skip_if_unmodified = 0; };

#ifdef RIGID_COMPOUND
uint3 loadKey(uint row) { return uint3(pair_b_load(row), shape_a_load(row), shape_b_load(row)); }
void storeKey(uint row, uint3 k) { pair_b_store(row, k.x); shape_a_store(row, k.y); shape_b_store(row, k.z); }
bool keyGreater(uint3 a, uint3 b) {
    if (a.x != b.x) return a.x > b.x;
    if (a.y != b.y) return a.y > b.y;
    return a.z > b.z;
}
bool keyGreaterEq(uint3 a, uint3 b) { return !keyGreater(b, a); }

void sift(uint base, uint root, uint size) {
    while (root < size / 2) {
        uint child = root * 2 + 1;
        uint3 largest = loadKey(base + child);
        if (child + 1 < size) {
            uint3 right = loadKey(base + child + 1);
            if (keyGreater(right, largest)) {
                child++;
                largest = right;
            }
        }
        uint3 parent = loadKey(base + root);
        if (keyGreaterEq(parent, largest)) return;
        storeKey(base + child, parent);
        storeKey(base + root, largest);
        root = child;
    }
}
#else
void sift(uint base, uint root, uint size) {
    while (root < size / 2) {
        uint child = root * 2 + 1;
        uint largest = pair_b_load(base + child);
        if (child + 1 < size && pair_b_load(base + child + 1) > largest) {
            child++;
            largest = pair_b_load(base + child);
        }
        uint parent = pair_b_load(base + root);
        if (parent >= largest) return;
        pair_b_store(base + child, parent);
        pair_b_store(base + root, largest);
        root = child;
    }
}
#endif

void compute(ComputeContext ctx, Inputs inputs) {
    if (ccd_status_load(RIGID_FAIL_TICK) != 0xffffffff) {
        // A pass of this tick, the emit traversal included, recorded a
        // failure: its pairs may be partial. Stop every pair reader and
        // the clock before they consume them.
        if (ctx.id.x == 0) remaining_store(0, 0.);
        return;
    }
    if (remaining_load(0) <= 0.) return;
    if (inputs.skip_if_unmodified != 0 && bounds_grew_load(0) == 0) return;
    if (ctx.id.x == 0) sat_queue_count_store(0, 0u);
    if (required_load(0) > inputs.capacity) return;
    uint size = counts_load(ctx.id.x);
    uint base = offsets_load(ctx.id.x);
    for (uint i = size / 2; i > 0; i--) sift(base, i - 1, size);
    while (size > 1) {
        size--;
#ifdef RIGID_COMPOUND
        uint3 largest = loadKey(base);
        storeKey(base, loadKey(base + size));
        storeKey(base + size, largest);
#else
        uint largest = pair_b_load(base);
        pair_b_store(base, pair_b_load(base + size));
        pair_b_store(base + size, largest);
#endif
        sift(base, 0, size);
    }
}
