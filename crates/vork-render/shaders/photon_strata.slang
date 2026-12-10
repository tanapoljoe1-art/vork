import vork_sampling;

public static const uint photon_wavelength_strata=16u;
public static const uint photon_spectral_bundle_shift=2u;
public static const uint photon_spectral_bundle_size=1u<<photon_spectral_bundle_shift;
public static const uint photon_bucket_keep=128u;
public uint photon_slot_stratum(uint slot,uint pass_index,uint seed) {
    // Rotate the partial group as a unit so every stratum gets its share over
    // many passes, even if this tile launches fewer photons than strata.
    let offset=screen_sample_hash(pass_index,seed ^ 0x2bd14ce7u)%photon_wavelength_strata;
    return (slot+offset)%photon_wavelength_strata;
}
// Correlated 4-wavelength hero bundle spanning the visible spectrum across
// 4 interleaved quarters of the 16 strata. Deterministically rotating phase
// with pass_index covers all 16 strata across every 4 progressive passes while
// doubling spatial bundle density and avoiding adjacent-wavelength clumping
// when dispersion separates wavelengths beyond the gather disk.
public uint photon_bundle_stratum(uint slot,uint pass_index,uint seed) {
    let bundle=slot>>photon_spectral_bundle_shift;
    let lane=slot&(photon_spectral_bundle_size-1u);
    let seed_offset=screen_sample_hash(0u,seed ^ 0x2bd14ce7u);
    let phase=(bundle+pass_index+seed_offset)&3u;
    return (lane<<2u)+phase;
}
// Deterministic per-bucket thinning weight for a bucket containing `total`
// deposited photons. Returns 0 when dropped, 1 when unthinned, or the exact
// reciprocal keep probability when thinned. Depends only on the photon identity
// and final bucket total, never on atomic arrival order.
public float photon_thin_scale(uint slot,uint bucket,uint total,uint pass_index,uint seed) {
    if(total<=photon_bucket_keep) return 1.;
    let denom=1u<<24u;
    let keep=max(1u,((photon_bucket_keep<<24u)+(total>>1u))/total);
    let keep_rng=pixel_hash(slot ^ 0x6c8e9cf5u ^ seed ^ pixel_hash(pass_index+31u) ^ pixel_hash(bucket));
    if((keep_rng>>8u)>=keep) return 0.;
    return float(denom)/float(keep);
}
