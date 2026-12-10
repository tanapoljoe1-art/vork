// Four vec3 records per source: center, (radius, field, operation),
// value, and (blend_rate, region, 0) where region 0 is volume and 1 is surface.
// The same compact kernel serves scalar and volume MAC sites.
float sphere_value(float incoming, float3 position, uint field, uint axis, float dt, uint count, float pitch) {
    for (uint i=0; i<count; ++i) {
        uint row=4u*i;
        float3 spec=spheres_load(row+1u);
        if (uint(spec.y)!=field) continue;
        float3 extra=spheres_load(row+3u);
        float w;
#ifdef SMOKE_SURFACE_REGION
        if (extra.y!=0.) {
            float distance=abs(length(position-spheres_load(row))-spec.x);
            if (distance>=pitch) continue;
            w=saturate(1.-distance/pitch);
        } else
#endif
        {
            float r=length((position-spheres_load(row))/spec.x);
            if (r>=1.) continue;
            w=1.-smoothstep(0.,1.,r);
        }
        float target=spheres_load(row+2u)[axis];
        if (spec.z==0.) incoming+=dt*w*target;
        else if (spec.z==1.) incoming=max(incoming,w*target);
        else incoming=lerp(incoming,target,1.-exp(-extra.x*w*dt));
    }
    return incoming;
}
