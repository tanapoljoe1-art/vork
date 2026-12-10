// Straight light-segment contract. Traversal consumes a sampled source;
// it never constructs another emitter. RGB transmittance includes coverage,
// null sheets and medium intervals. Final approximates solid transmission; path
// connections reserve solid boundaries for refracted transport.
public struct LightConnection {
    public uint identity;
    public uint sample_index;
    public bool delta;
    public float3 direction;
    public float3 endpoint;
    public float3 radiance;
    public float pdf;
    public float distance;
};
public struct Receiver {
    public float3 world;
    public float3 normal;
    public float3 position_error;
    public uint kind;
    public uint sample_index;
    public uint sample_count;
    public uint represented_mass;
};
public struct ConnectionPolicy {
    public uint groups;
    public bool all_casters;
    public uint ray_mask;
    public bool proven_opaque;
};

// Rough sheets scatter transmitted light into a range of directions. Raster
// can approximate the diffuse illumination with a straight connection, but
// only its direction-preserving part can carry a sharp source image.
public struct RasterShadowVisibility {
    public float3 diffuse;
    public float3 glossy;
    public __init(float3 transmission) {
        diffuse=transmission;
        glossy=transmission;
    }
    public __init(float3 diffuse,float3 glossy) {
        this.diffuse=diffuse;
        this.glossy=glossy;
    }
    [mutating] public void attenuate(RasterShadowVisibility crossing) {
        diffuse*=crossing.diffuse;
        glossy*=crossing.glossy;
    }
};
