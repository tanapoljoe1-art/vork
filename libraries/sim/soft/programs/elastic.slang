struct Inputs {uint first; uint count; uint reverseFirst; uint reverseCount; float dampingTime;};
#include "sim/soft/rate.slang"
#include "sim/soft/volume.slang"
void compute(ComputeContext ctx,Inputs inputs){
    float h = ctx.dt * step_fraction_load(0);
    if (h == 0) return;
    bool reverse = (iteration_load(0) & 1u) != 0;
    if (ctx.id.x >= (reverse ? inputs.reverseCount : inputs.count)) return;
    uint k=elastic_order_load((reverse ? inputs.reverseFirst : inputs.first)+ctx.id.x);
    soft_project_tet(k,h,inputs.dampingTime,true);soft_project_tet(k,h,inputs.dampingTime,false);
}
