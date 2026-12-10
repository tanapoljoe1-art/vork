// Coarse keys and solver payloads both use x-contiguous order. Callers test
// cell bounds first because the last tile can extend past the logical domain.
#ifndef VORK_SIM_SPARSE_GRID
#define VORK_SIM_SPARSE_GRID
uint sparse_tile_key(uint3 cell, uint3 tile_dims) {
    uint3 tile = cell >> 3;
    return tile.x + tile_dims.x * (tile.y + tile_dims.y * tile.z);
}

uint3 sparse_tile_coord(uint key, uint3 tile_dims) {
    return uint3(key % tile_dims.x, (key / tile_dims.x) % tile_dims.y,
                 key / (tile_dims.x * tile_dims.y));
}

uint sparse_tile_offset(uint3 cell) {
    uint3 local = cell & 7u;
    return local.x + 8u * (local.y + 8u * local.z);
}

uint3 sparse_cell_coord(uint key, uint offset, uint3 tile_dims) {
    uint3 local = uint3(offset & 7u, (offset >> 3) & 7u, offset >> 6);
    return 8u * sparse_tile_coord(key, tile_dims) + local;
}
// Offset of the adjacent cell within this row, or the neighbouring row at
// a tile face. The caller checks the logical domain on clipped edge tiles.
uint sparse_face_index(uint id, uint axis, bool high, uint neighbour) {
    uint stride = 1u << (3u * axis);
    uint local = (id / stride) & 7u;
    if (high ? local != 7u : local != 0u) return high ? id + stride : id - stride;
    if (neighbour == 0xffffffffu) return neighbour;
    return neighbour * 512u + ((id & 511u) ^ (7u * stride));
}
// Three 8x8 face planes per row. A site on the positive tile boundary
// owns the normal face when the adjacent tile has no resident row.
uint sparse_tile_face_slot(uint row, uint3 cell, int axis) {
    uint3 local = cell & 7u;
    uint uv = axis == 0 ? local.y + 8u*local.z :
              axis == 1 ? local.x + 8u*local.z : local.x + 8u*local.y;
    return row*192u + uint(axis)*64u + uv;
}
// The last cell on each line owns its exterior positive face.
uint sparse_exterior_slot(uint3 c, uint3 n, int axis) {
    if (axis == 0) return c.y + n.y * c.z;
    if (axis == 1) return n.y * n.z + c.x + n.x * c.z;
    return (n.y + n.x) * n.z + c.x + n.x * c.y;
}
// Pack an 8^3 tile's two checkerboard colours into consecutive 256-cell halves,
// preserving spatial pair order within each colour.
uint sparse_packed_colour_slot(uint id) {
    uint colour = (id ^ (id >> 3) ^ (id >> 6)) & 1u;
    return (id & ~511u) | (colour << 8) | ((id & 511u) >> 1);
}
#endif
