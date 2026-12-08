import vork_sampling;

public static const uint photon_wavelength_strata=16u;
public uint photon_slot_stratum(uint slot,uint pass_index,uint seed) {
    // Rotate the partial group as a unit so every stratum gets its share over
    // many passes, even if this tile launches fewer photons than strata.
    let offset=screen_sample_hash(pass_index,seed ^ 0x2bd14ce7u)%photon_wavelength_strata;
    return (slot+offset)%photon_wavelength_strata;
}
