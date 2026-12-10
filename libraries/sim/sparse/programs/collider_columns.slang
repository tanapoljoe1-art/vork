// The triangle pass bins signed-ray crossings at the first affected tile
// centre. One lane owns the full z prefix of this x/y column.
struct Inputs {};
void compute(ComputeContext c,Inputs i) {
    uint stride=mask_dims.x*mask_dims.y,incoming=0u,end=0u;
    for(uint z=0u;z<mask_dims.z;++z) {
        uint tile=c.id.x+z*stride;
        uint flags=mask_load(tile);
        incoming+=incoming_crossings_load(tile);
        end+=end_crossings_load(tile);
        uint occupied=(flags!=0u || incoming!=0u || end!=0u) ? 1u : 0u;
        mask_store(tile,occupied);
        if(occupied!=0u) {
            support_atomic_or(tile,1u);
#ifdef SMOKE_FIXED
            fixed_mask_atomic_or(tile,1u);
#endif
        }
    }
}
