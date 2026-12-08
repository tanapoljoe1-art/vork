struct Inputs {float detection; float separation;};
#define CLOTH_IMPORTED
#define CLOTH_VERTICES p_count
#define CLOTH_FACES (triangles_count / 3u)
#define SELF_LEAVES (self_lo_count / 2u)
#define CLOTH_SKIP_REFIT
#define CLOTH_SKIP_SOLVE
#include "sim/soft/closest.slang"
#include "sim/soft/self.slang"
void compute(ComputeContext ctx, Inputs inputs) {
    cloth_self_generate(ctx.id.x,inputs.detection,inputs.separation);
}
