struct Inputs { float staticFriction; float dynamicFriction; };
#include "sim/soft/closest.slang"
void compute(ComputeContext ctx,Inputs inputs) {
    uint i=ctx.id.x, count=contact_count_load(i);
    if (count==0) return;
    float3 total=0;
    for (uint j=0;j<count;++j) {
        uint row=contact_start_load(i)+j;
        uint4 id=contact_ids_load(row);
        float4 w=contact_weights_load(row),plane=contact_plane_load(row);
        float3 separation=0, before=0;
        float den=0, own=0;
        uint multiplicity=1;
        for(uint k=0;k<4;++k) {
            separation+=w[k]*snapshot_load(id[k]);
            before+=w[k]*old_load(id[k]);
            float m=mass_load(id[k]);
            den+=m*w[k]*w[k];
            if(w[k]!=0 && m>0) multiplicity=max(multiplicity,contact_count_load(id[k]));
            if(id[k]==i) own+=w[k];
        }
        if(den==0) continue;
        float lambda=contact_lambda_load(row);
        float gap=dot(separation,plane.xyz)-plane.w;
        // All incidences use the same snapshot and relaxation, so their
        // impulses sum to zero even for unequal vertex contact counts.
        float change=max(-lambda,-gap/den)/float(multiplicity);
        float next=lambda+change;
        contact_lambda_store(row,next);
        float3 impulse=change*plane.xyz;
        // Coulomb friction on the relative tangential travel of the contact
        // coordinate this tick. Weights sum to zero, so opposite layers
        // receive equal and opposite tangential impulses.
        float3 prev_t=contact_tangent_lambda_load(row);
        float3 travel=separation-before;
        travel-=dot(travel,plane.xyz)*plane.xyz;
        float3 target=prev_t-travel/(den*float(multiplicity));
        float magnitude=cloth_vec_length(target);
        if(magnitude>0.) {
            if(next<=0.) {
                target=float3(0);
            } else {
                float ratio=magnitude/next;
                if(ratio>inputs.staticFriction) {
                    target*=min(1.,inputs.dynamicFriction/ratio);
                }
            }
        }
        contact_tangent_lambda_store(row,target);
        impulse+=target-prev_t;
        total+=own*impulse;
    }
    p_store(i,snapshot_load(i)+mass_load(i)*total);
}
