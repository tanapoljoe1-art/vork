struct Inputs {
    float thickness;
    float staticFriction;
    float dynamicFriction;
};
#define CLOTH_IMPORTED
#define CLOTH_BODY_ROWS
#define CLOTH_VERTICES p_count
#define CLOTH_SKIP_REFIT
#define CLOTH_SKIP_GENERATE
#define CLOTH_SKIP_BODY_GENERATE
#include "sim/soft/closest.slang"
#include "sim/soft/body_contacts.slang"
#include "sim/soft/self.slang"
void compute(ComputeContext ctx, Inputs inputs) {
    cloth_contacts_jacobi(ctx.id.x, inputs.thickness, inputs.staticFriction, inputs.dynamicFriction);
}
