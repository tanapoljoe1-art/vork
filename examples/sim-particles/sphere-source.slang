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
    float z = 2.*u.y-1.;
    float r = sqrt(max(0.,1.-z*z));
    float phi = 6.2831853*u.x;
    b.position = float3(-.8,.8,0.) + .04*pow(u.z,1./3.)*float3(r*cos(phi),z,r*sin(phi));
    b.size = .009;
    b.color = float3(1.,.2,.03);
    b.emission = 80.;
    return b;
}
