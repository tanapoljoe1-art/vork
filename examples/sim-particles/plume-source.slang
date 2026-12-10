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
    float3 position = float3(0.,.14,0.) + (u-.5)*float3(.5,.22,.4);
    FieldStencil s = field_stencil(position, domain_load(0), domain_load(1), shape_load(0));
    float hot = 0.;
    for (uint k = 0; k < 8; ++k) {
        int3 c = s.cell(k);
        if (!s.contains(c)) continue;
        uint row = pages_load(s.tile(c));
        if (row != 0xffffffffu) hot += s.weight(k)*flame_load(s.index(c,row));
    }
    ParticleBirth b = {};
    b.active = hot > 0.01;
    b.position = position;
    b.velocity = p.velocity;
    float tint = hash01(p.id);
    b.temperature = 1050. + 250.*tint;
    b.color = lerp(float3(1.,.14,.01), float3(1.,.36,.03), tint);
    b.size = lerp(.0012, .0022, tint);
    b.emission = lerp(160., 420., tint);
    return b;
}
