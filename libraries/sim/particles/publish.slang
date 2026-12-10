struct Inputs {  };
void compute(ComputeContext ctx, Inputs inputs) {
    uint slot = ctx.id.x;
    uint rank = page_load(slot);
    if (rank == 0xffffffffu) return;
    uint row = blocks_load(slot / 256u) + rank;
    centres_store(row, position_load(slot));
#ifdef PARTICLE_INSTANCES
    scale_store(row, float3(size_load(slot)));
#else
    widths_store(row, 2. * size_load(slot));
#endif
    ids_store(row, id_load(slot));
    tint_store(row, color_load(slot));
    radiance_store(row, emission_load(slot));
    ages_store(row, age_load(slot));
    temperatures_store(row, temperature_load(slot));
    velocities_store(row, velocity_load(slot));
}
