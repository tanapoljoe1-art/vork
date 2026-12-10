// One workgroup solves one colour of an 8^3 tile. All stencil reads come
// from the opposite colour, which is immutable for this dispatch.
struct Inputs { float3 cell; float3 origin; int colour=0; float relaxation=1.5; };
groupshared float stencil[1000]; // tile plus one cell on each side

uint colour_slot(uint pair,uint colour) {
    uint base=pair*2u;
    return base|((colour^(base>>3)^(base>>6))&1u);
}
uint3 local_cell(uint index) { return uint3(index,index>>3,index>>6)&7u; }
uint stencil_slot(int3 p) { return uint(p.x+1+10*(p.y+1+10*(p.z+1))); }

void compute(ComputeContext ctx,Inputs inputs) {
    uint lane=ctx.id.x&63u;
    uint count=min(required_load(0),keys_count);
    uint colour=uint(inputs.colour);
    for (uint row=ctx.id.x>>6;row<count;row+=PRESSURE_GROUPS) {
        uint oppositeBase=row*512u+((colour^1u)<<8);
        for (uint pair=lane;pair<256u;pair+=64u) {
            uint offset=colour_slot(pair,colour^1u);
            stencil[stencil_slot(int3(local_cell(offset)))]=pressure_load(oppositeBase+pair);
        }
        for (int axis=0;axis<3;++axis) for (int side=0;side<2;++side) {
            int3 p;
            p[axis]=side==0?7:0;
            p[(axis+1)%3]=int(lane&7u);
            p[(axis+2)%3]=int(lane>>3);
            if (((uint(p.x+p.y+p.z)^colour)&1u)!=0u) {
                uint other=neighbours_load(row*6u+uint(2*axis+side));
                uint offset=uint(p.x+8*(p.y+8*p.z));
                p[axis]=side==0?-1:8;
                stencil[stencil_slot(p)]=other==0xffffffffu?0.:pressure_load(other*512u+((colour^1u)<<8)+(offset>>1));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        uint key=keys_load(row);
        uint3 n=page_dims;
        uint3 origin=8u*uint3(key%n.x,(key/n.x)%n.y,key/(n.x*n.y));
        uint3 dims=shape_load(0);
        for (uint pair=lane;pair<256u;pair+=64u) {
            uint offset=colour_slot(pair,colour);
            uint3 local=local_cell(offset);
            uint3 p=origin+local;
            uint index=stencil_slot(int3(local));
            float sum=0.,diagonal=0.;
            for (uint axis=0;axis<3u;++axis) {
                uint stride=axis==0u?1u:axis==1u?10u:100u;
                float w=1./(inputs.cell[axis]*inputs.cell[axis]);
                uint closed=(CLOSED_FACES>>(2u*axis))&3u;
                if (p[axis]==0 && (closed&1u)==0u) diagonal+=2.*w;
                if (p[axis]+1u==dims[axis] && (closed&2u)==0u) diagonal+=2.*w;
                if (p[axis]>0u) diagonal+=w;
                if (p[axis]+1u<dims[axis]) diagonal+=w;
                sum+=w*stencil[index-stride];
                sum+=w*stencil[index+stride];
            }
            uint id=row*512u+(colour<<8)+pair;
            if (diagonal>0.) pressure_store(id,lerp(pressure_load(id),(sum-rhs_load(id))/diagonal,inputs.relaxation));
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
