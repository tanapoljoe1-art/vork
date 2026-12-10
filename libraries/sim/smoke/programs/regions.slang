// Parent zero denotes ambient air. Fluid cell IDs are offset by one.
struct Inputs { uint join; };
uint region_root(uint node) {
    while (node != 0u) {
        uint parent = region_load(node-1u);
        if (parent == node) break;
        node = parent;
    }
    return node;
}
void connect_region(uint a, uint b) {
    while (true) {
        a = region_root(a);
        b = region_root(b);
        if (a == b) return;
        uint hi = max(a,b), lo = min(a,b);
        uint old = region_atomic_compare_exchange(hi-1u,hi,lo);
        if (old == hi) return;
        a = old;
        b = lo;
    }
}
void compute(ComputeContext tick, Inputs i) {
    uint id = tick.id.x, flags = solid_load(id);
    uint3 cell = sparse_cell_coord(keys_load(id>>9),id&511u,page_dims);
    uint3 dims = shape_load(0);
    if (i.join == 0u) {
        bool exterior = false;
#ifdef SMOKE_OPEN
#ifndef SMOKE_CLOSED_FACES
#define SMOKE_CLOSED_FACES 0u
#endif
        for (uint axis=0;axis<3;++axis) {
            uint walls = SMOKE_CLOSED_FACES >> (2u*axis);
            exterior = exterior || ((walls&1u)==0u && cell[axis]==0u && (flags&(1u<<axis))==0u)
                || ((walls&2u)==0u && cell[axis]+1u==dims[axis] && (flags&(16u<<axis))==0u);
        }
#endif
        region_store(id,exterior ? 0u : id+1u);
    } else if ((flags&8u)==0u) {
        for (uint axis=0;axis<3;++axis) {
            if (cell[axis]==0u || (flags&(1u<<axis))!=0u) continue;
            uint3 other=cell;
            other[axis]-=1u;
            uint row=page_load(sparse_tile_key(other,page_dims));
            if (row==0xffffffffu) continue;
            uint neighbour=row*512u+sparse_tile_offset(other);
            if ((solid_load(neighbour)&8u)==0u) connect_region(id+1u,neighbour+1u);
        }
    }
}
