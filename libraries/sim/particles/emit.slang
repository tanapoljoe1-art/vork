// One lane advances the emitter. Integer phase keeps fractional births across ticks.
struct Inputs { uint numerator; uint denominator; uint capacity; };
void compute(ComputeContext tick, Inputs inputs) {
    uint phase = emitter_load(0) + inputs.numerator;
    uint n = phase / inputs.denominator;
    uint slot = emitter_load(1);
    uint serial = emitter_load(2);
    emitter_store(0, phase % inputs.denominator);
    emitter_store(1, (slot + n) % inputs.capacity);
    emitter_store(2, serial + n);
    emitter_store(3, slot);
    emitter_store(4, serial);
    emitter_store(5, n);
}
