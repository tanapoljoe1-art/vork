module sim;

public struct Cell {
    public float3 position;
    public float3 velocity;
    public float time;
    public float dt;
    public float density;
    public float temperature;
    public float fuel;
    public float3 origin;
    public float3 cell_size;
    public uint3 dims;
}

public struct SmokeRate {
    public float density;
    public float temperature;
    public float fuel;
}

public struct SmokeValues {
    public float density;
    public float temperature;
    public float fuel;
}

public struct Point {
    public float3 position;
    public float3 velocity;
    public uint id;
    public float time;
    public float dt;
}

public struct ParticleBirth {
    public bool active;
    public float3 position;
    public float3 velocity;
    public float size = .01;
    public float3 color = float3(1.);
    public float temperature;
    public float emission;
}

// World-space trilinear stencil for cell-centred fields. Page-table values
// are compact 8^3 tile rows, with 0xffffffff for an absent tile.
public struct FieldStencil {
    public int3 base;
    public float3 fraction;
    public uint3 dims;

    public int3 cell(uint corner) {
        return base + int3(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
    }
    public bool contains(int3 cell) {
        return all(cell >= 0) && all(uint3(cell) < dims);
    }
    public float weight(uint corner) {
        float3 w = lerp(1. - fraction, fraction, float3(corner & 1u,(corner >> 1u) & 1u,corner >> 2u));
        return w.x*w.y*w.z;
    }
    public uint tile(int3 cell) {
        uint3 p = uint3(cell) >> 3u;
        uint3 n = (dims + 7u) >> 3u;
        return p.x + n.x*(p.y+n.y*p.z);
    }
    public uint index(int3 cell, uint tile_row) {
        uint3 p = uint3(cell) & 7u;
        return 512u*tile_row + p.x + 8u*(p.y + 8u*p.z);
    }
}
public FieldStencil field_stencil(float3 position, float3 origin, float3 spacing, uint3 dims) {
    float3 loc = (position-origin)/spacing - .5;
    FieldStencil stencil = {int3(floor(loc)), frac(loc), dims};
    return stencil;
}
