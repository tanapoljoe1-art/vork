import sim;
public struct Inputs {};
public float3 force(Point p, Inputs i) {
    FieldStencil s = field_stencil(p.position, domain_load(0), domain_load(1), shape_load(0));
    float3 wind = 0.;
    for (uint k = 0; k < 8; ++k) {
        int3 c = s.cell(k);
        if (!s.contains(c)) continue;
        uint row = pages_load(s.tile(c));
        if (row != 0xffffffffu) wind += s.weight(k)*flow_load(s.index(c,row));
    }
    return 6.*(wind-p.velocity);
}
