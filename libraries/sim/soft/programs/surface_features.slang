struct Inputs { Geometry collider; uint first; float restOffset; float staticFriction; float dynamicFriction; };
#include "sim/soft/closest.slang"
#define SOFT_FEATURE_ROW
#include "sim/soft/contact_constraint.slang"


#include "sim/soft/triangle_pair.slang"
void compute(ComputeContext ctx,Inputs inputs) {
    uint3 ids=membrane_load(surface_features_order_load(inputs.first+ctx.id.x));
    float3 old[3];
    float3 lo=3.402823e38,hi=-lo;
    for(uint k=0;k<3;k++) {
        old[k]=old_load(ids[k]);
        float3 x=p_load(ids[k]);
        lo=min(lo,min(old[k],x)); hi=max(hi,max(old[k],x));
    }
    lo-=max(0.0,inputs.restOffset); hi+=max(0.0,inputs.restOffset);
    uint faces=geometry_triangle_count(inputs.collider);
    uint chunk=faces==0?0:(faces-1)/64+1;
    uint node=1;
    while(node!=0) {
        uint begin=0,end=faces;
        if(faces>8) {
            bool overlap=all(lo<=collider_hi_load(node))&&all(collider_lo_load(node)<=hi);
            if(overlap && node<64){node*=2;continue;}
            begin=node>=64?(node-64)*chunk:0;
            end=overlap?min(faces,begin+chunk):begin;
            while((node&1)!=0)node>>=1;
            node=node==0?0:node+1;
        } else node=0;
        for(uint f=begin;f<end;f++) {
            uint3 tri=geometry_triangle_load(inputs.collider,f);
            float3 prev[3],cur[3];
            for(uint k=0;k<3;k++) {
                prev[k]=previous_collider_position_load(tri[k]);
                cur[k]=collider_position_load(tri[k]);
            }
            separate_triangle(ids,old,cur,prev,inputs);
        }
    }
}
