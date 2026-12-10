import vork_constants;

// Packed extra.w layout produced by vork_slang::registry::pack_surface_bucket.
public uint decode_surface_bucket(float extra_w) {
    return asuint(extra_w) >> REG_MATERIAL_SURFACE_BUCKET_SHIFT;
}

public bool decode_slab_material(float extra_w) {
    return (asuint(extra_w) & REG_MATERIAL_SUBSURFACE_BIT) != 0u;
}
