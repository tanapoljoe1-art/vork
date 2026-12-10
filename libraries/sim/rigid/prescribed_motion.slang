// Four vec4s per interval: world centres and offsets, then xyzw endpoint rotations.
// At a STEP boundary choose the incoming pose of the next interval.
struct MotionSample {
    float3 centre;
    float4 rotation;
    float3 velocity;
    float3 spin;
    float left;
};

MotionSample motionAt(uint2 span,float dt,float remaining) {
    uint lo=span.x,hi=span.x+span.y;
    while (lo+1<hi) {
        uint mid=lo+(hi-lo)/2;
        if (remaining<=dt-motion_keys_load(4*mid).w) lo=mid;
        else hi=mid;
    }
    uint i=4*lo;
    float4 a=motion_keys_load(i), b=motion_keys_load(i+1);
    float4 qa=motion_keys_load(i+2), qb=motion_keys_load(i+3);
    if (dot(qa,qb)<0.) qb=-qb;
    float h=b.w-a.w, s=clamp((dt-a.w)-remaining,0.,h);
    float3 axis=qa.w*qb.xyz-qb.w*qa.xyz+cross(qa.xyz,qb.xyz);
    float sine=length(axis), angle=2.*atan2(sine,max(0.,dot(qa,qb)));
    float fraction=h>0. ? s/h : 0.;
    float halfAngle=0.5*fraction*angle;
    float3 v=sine>1e-7 ? axis*(sin(halfAngle)/sine) : fraction*axis;
    MotionSample sample;
    sample.centre=lerp(a.xyz,b.xyz,fraction);
    sample.rotation=normalize(float4(cos(halfAngle)*qa.xyz+qa.w*v+cross(v,qa.xyz),
                                      cos(halfAngle)*qa.w-dot(v,qa.xyz)));
    sample.velocity=h>0. ? (b.xyz-a.xyz)/h : float3(0.);
    sample.spin=h>0. ? axis*((sine>1e-7 ? angle/sine : 2.)/h) : float3(0.);
    sample.left=max(0.,remaining-(dt-b.w));
    return sample;
}
