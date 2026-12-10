// Each module declares its supported entry points in FluidPass.
#ifndef FLUID_PASS
#error "define FLUID_PASS to the named fluid pass before including the module"
#else
static const FluidPass fluid_selected_pass = FluidPass.FLUID_PASS;
void compute(ComputeContext ctx, Inputs inputs) { FLUID_PASS(ctx); }
#endif
