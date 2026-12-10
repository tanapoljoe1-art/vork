// Internal view of a uniform sparse field. The bound page table supplies the
// row for key(site). Each field can bind a different table or share one.
#define SPARSE_FIELD_VIEW
struct SparseField<T> {
    uint3 tileDims;
    float3 origin;
    float3 cellSize;
    // Sample position within a cell in units of its edge lengths.
    float3 centering;
    T background;
    uint key(uint3 site) { return sparse_tile_key(site,tileDims); }
    uint address(uint row,uint3 site) {
        return row == 0xffffffffu ? row : row*512u + sparse_tile_offset(site);
    }
    float3 position(float3 site) { return origin + (site+centering)*cellSize; }
};
