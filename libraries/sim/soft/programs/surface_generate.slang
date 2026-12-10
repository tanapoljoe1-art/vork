struct Inputs {
    float detection;
    float separation;
    float thickness;
    float selfMargin;
    float staticFriction;
    float dynamicFriction;
    uint componentCount;
    uint bodyOnly;
};
#define CLOTH_IMPORTED
#define CLOTH_BODY_ROWS
#define CLOTH_VERTICES p_count
#define CLOTH_FACES (triangles_count / 3u)
#define SELF_LEAVES (self_lo_count / 2u)
#define CLOTH_SKIP_REFIT
#define CLOTH_SKIP_SOLVE
#include "sim/soft/closest.slang"
#include "sim/soft/body_contacts.slang"
#include "sim/soft/self.slang"
void compute(ComputeContext ctx, Inputs inputs) {
    uint i = ctx.id.x;
#ifndef CLOTH_COUNT_ONLY
    if (contact_count_load(i) == 0u) {
        contact_coupled_store(i, 0u);
        return;
    }
#endif
    cloth_self_generate(i, inputs.detection, inputs.separation, inputs.thickness, inputs.selfMargin, max(inputs.staticFriction, inputs.dynamicFriction), inputs.componentCount, inputs.bodyOnly == 0u);
}
