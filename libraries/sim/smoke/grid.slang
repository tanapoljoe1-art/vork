// Inclusion template: SMOKE_DIMS (int3), SMOKE_CELL (float3 metres),
// SMOKE_ORIGIN (domain minimum, metres). X is contiguous. All grids share dims.
#ifndef SMOKE_GRID_INCLUDED
#define SMOKE_GRID_INCLUDED
#ifdef SPARSE_FIELD_VIEW
SparseField<float3> smoke_field(float3 centering) {
    SparseField<float3> field = {page_dims,SMOKE_ORIGIN,SMOKE_CELL,centering,float3(0.)};
    return field;
}
#endif
#ifdef SMOKE_PACKED_PRESSURE
#include "sim/sparse/grid.slang"
#endif
// A tiled SOR dispatch visits only one colour. Place its 256 values
// consecutively, preserving the spatial order of pairs within the colour.
uint smoke_pressure_slot(uint id) {
#ifdef SMOKE_PACKED_PRESSURE
    return sparse_packed_colour_slot(id);
#else
    return id;
#endif
}
uint smoke_index(int3 p) {
    p=clamp(p,int3(0),SMOKE_DIMS-1);
#ifdef SMOKE_SPARSE
#ifdef SPARSE_FIELD_VIEW
    let field = smoke_field(float3(.5));
    uint key = field.key(uint3(p));
#else
    uint key = sparse_tile_key(uint3(p),page_dims);
#endif
    uint row = page_load(key);
#ifdef SPARSE_FIELD_VIEW
    return field.address(row,uint3(p));
#else
    return row == 0xffffffffu ? row : row*512u + sparse_tile_offset(uint3(p));
#endif
#else
    return uint(p.x+SMOKE_DIMS.x*(p.y+SMOKE_DIMS.y*p.z));
#endif
}
int3 smoke_cell(uint id) {
#ifdef SMOKE_SPARSE
    uint key = keys_load(id >> 9);
    return int3(sparse_cell_coord(key,id & 511u,page_dims));
#else
    return int3(id%uint(SMOKE_DIMS.x),(id/uint(SMOKE_DIMS.x))%uint(SMOKE_DIMS.y),id/uint(SMOKE_DIMS.x*SMOKE_DIMS.y));
#endif
}
float3 smoke_position(float3 p) {
#ifdef SPARSE_FIELD_VIEW
    return smoke_field(float3(.5)).position(p);
#else
    return SMOKE_ORIGIN+(p+.5)*SMOKE_CELL;
#endif
}
// Cell p owns its negative normal face on each axis.
#ifdef SMOKE_OPEN
#include "sim/sparse/grid.slang"
// Exterior normal velocities use one scalar per high-side face. The last
// interior cell on a line writes its high face. Low faces use the MAC column.
uint smoke_high_slot(int3 p, int axis) {
    return sparse_exterior_slot(uint3(clamp(p,int3(0),SMOKE_DIMS-1)),uint3(SMOKE_DIMS),axis);
}
#endif
uint smoke_flags(int3 p) {
#ifdef SMOKE_COLLIDERS
    if(any(p<0) || any(p>=SMOKE_DIMS)) return 0u;
    uint row=solid_page_load(sparse_tile_key(uint3(p),page_dims));
    if(row!=0xffffffffu) return solid_load(row*512u+sparse_tile_offset(uint3(p)));
#endif
    return 0u;
}
float smoke_aperture(int3 p,int a,bool exterior) {
#ifdef SMOKE_CUT_FACES
    uint row=solid_page_load(sparse_tile_key(uint3(p),page_dims));
    if(row==0xffffffffu) return 1.;
    uint id=row*512u+sparse_tile_offset(uint3(p));
#ifdef SMOKE_OPEN
    if(exterior) return 1.-covered_high_load(id)[a];
#endif
    return 1.-covered_load(id)[a];
#else
    return 1.;
#endif
}
#ifdef SMOKE_OPEN
bool smoke_ambient_cell(int3 p) {
#ifdef SMOKE_CLOSED_FACES
    for (int a=0;a<3;++a) {
        uint flags=SMOKE_CLOSED_FACES >> (2u*uint(a));
        if ((p[a]<0 && (flags&1u)==0u) || (p[a]>=SMOKE_DIMS[a] && (flags&2u)==0u)) return true;
    }
    return false;
#else
    return any(p<0) || any(p>=SMOKE_DIMS);
#endif
}
#endif
bool smoke_wall(int3 p,int a) {
#ifdef SMOKE_CLOSED_FACES
    uint flags=SMOKE_CLOSED_FACES >> (2u*uint(a));
    if ((p[a]<=0 && (flags&1u)!=0u) || (p[a]>=SMOKE_DIMS[a] && (flags&2u)!=0u)) return true;
#endif
#ifndef SMOKE_OPEN
    if (p[a]<=0 || p[a]>=SMOKE_DIMS[a]) return true;
#endif
#if defined(SMOKE_SPARSE) && !defined(SMOKE_AMBIENT_EDGE)
    int3 e=int3(0); e[a]=1;
    return smoke_index(p)==0xffffffffu || smoke_index(p-e)==0xffffffffu;
#else
    return false;
#endif
}
#endif
