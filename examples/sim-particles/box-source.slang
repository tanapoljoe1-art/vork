import sim;
public struct Inputs {};
float hash01(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x & 0x00ffffffu) / 16777216.0;
}
public ParticleBirth source(Point p, Inputs i) {
    float3 u = float3(hash01(3u*p.id), hash01(3u*p.id+1u), hash01(3u*p.id+2u));
    ParticleBirth b = {};
    b.active = true;
    b.velocity = p.velocity;
    b.position = (u-.5)*float3(4.,2.,1.);
    b.size = .001;
    b.emission = 1.;
    return b;
}
