// A pair that left the swept candidate set certifies separation too. Read
// both ordered streams before cache_contacts installs the new generation.
struct Inputs { uint pair_lanes = 64; uint sleep_skip = 0; };
void compute(ComputeContext ctx, Inputs inputs) {
    if (remaining_load(0)<=0.) return;
    uint before=cached_count_load(0), after=required_load(0);
    uint stride = max(inputs.pair_lanes, 1u);
    for (uint i=ctx.id.x;i<before;i+=stride) {
        if (cached_latch_load(i)==0) continue;
        uint a=cached_a_load(i), b=cached_b_load(i);
        if (local_active_load(a)==0 || local_reset_load(a)==1) continue;
        if (inputs.sleep_skip != 0u
            && (inverse_mass_load(a) == 0. || asleep_load(a) != 0u)
            && (inverse_mass_load(b) == 0. || asleep_load(b) != 0u)) continue;
        uint lo=0,hi=after;
        while (lo<hi) {
            uint mid=lo+(hi-lo)/2;
            uint ma=pair_a_load(mid), mb=pair_b_load(mid);
            if (ma<a || (ma==a && mb<b)) lo=mid+1;
            else hi=mid;
        }
        if (lo==after || pair_a_load(lo)!=a || pair_b_load(lo)!=b)
            recordRigidEvent(a,b,2,ctx.dt-local_left_load(a),float3(0.),float3(0.),float3(0.),float3(0.),b,0.);
    }
}
