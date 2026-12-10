// One 64-thread group transforms one row and one displacement component.
// Keeping the row in group memory requires one global exchange per axis.
groupshared float2 row[512];
static const float tau = 6.28318530718;
float2 multiply(float2 a, float2 b) {
    return float2(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}
float2 rotation(float phase) {
    return float2(cos(phase), sin(phase));
}
void transform(uint lane, uint n) {
    GroupMemoryBarrierWithGroupSync();
    for (uint span=2; span<=n; span*=2) {
        uint halfSpan=span/2;
        for (uint pair=lane; pair<n/2; pair+=64) {
            uint j=pair%halfSpan;
            uint first=(pair/halfSpan)*span+j;
            float2 a=row[first];
            float2 b=multiply(row[first+halfSpan],rotation(tau*float(j)/float(span)));
            row[first]=a+b;
            row[first+halfSpan]=a-b;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
uint reversed(uint i, uint n) {
    return reversebits(i) >> (32-firstbithigh(n));
}
