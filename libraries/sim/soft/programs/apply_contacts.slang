struct Inputs {};
void compute(ComputeContext ctx, Inputs inputs) {
    uint i = ctx.id.x;
    if (contact_count_load(i) > 0u) {
        p_store(i, p_load(i) + snapshot_load(i));
    }
}
