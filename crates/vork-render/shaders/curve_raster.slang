import curve_frame;

// A virtual ring mesh. Vertex ID selects a face and corner, so rasterization
// and camera shading can reconstruct the same triangle without a mesh buffer.
public struct CurveRasterVertex {
    public float3 position, normal, tangent;
    public float2 uv;
    public float t;
};
public float curve_raster_t(uint triangle, uint corner) {
    let side = triangle < 128u;
    let cap = triangle >= 136u;
    let upper = side && ((triangle & 1u) == 0u ? corner == 2u : corner != 0u);
    return side ? float(triangle / 16u + uint(upper)) / 8. : float(cap);
}
public CurveRasterVertex curve_raster_vertex(float4 a,float4 b,float4 c,float4 d,
        float3 preceding,float3 following,uint left,float inverse_count,uint triangle,uint corner) {
    // Eight angular lanes, eight longitudinal steps and two eight-triangle disks.
    let side=triangle<128u;
    let cap=triangle>=136u;
    let lane=side ? (triangle/2u)%8u : triangle%8u;
    let right=side ? ((triangle&1u)==0u ? corner==1u : corner!=2u) : (cap ? corner==2u : corner==1u);
    let t=curve_raster_t(triangle,corner);
    let q=lerp(b,c,t);
    let u=lerp(lerp(a,b,t),q,t);
    let v=lerp(q,lerp(c,d,t),t);
    let center=lerp(u,v,t);
    let end=float(left+1u)*inverse_count>=0.99999994;
    var tangent=curve_span_tangent(v.xyz-u.xyz,d.xyz-a.xyz);
    // Both sides of a joint use the same ordered pair of handle directions.
    if (t==0. || t==1.) {
        let chord=d.xyz-a.xyz;
        let incoming=t==0. ? a.xyz-preceding : (all(c.xyz==d.xyz) ? chord : d.xyz-c.xyz);
        let outgoing=t==0. ? (all(b.xyz==a.xyz) ? chord : b.xyz-a.xyz) : following-d.xyz;
        let joint=t==0. ? left>0u : !end;
        tangent=curve_joint_tangent(incoming,outgoing,tangent,joint);
    }
    let axis=curve_frame(tangent).axis;
    let angle=float(lane+uint(right))/8.;
    let phi=(lane+uint(right))%8u*0.7853981633974483;
    let radial=axis*cos(phi)+cross(tangent,axis)*sin(phi);
    let disk=(cap && end) || (!cap && left==0u);
    let radius=side || (disk && corner!=0u) ? center.w : 0.;
    CurveRasterVertex outv;
    outv.position=center.xyz+radius*radial;
    outv.normal=side ? radial : (cap ? tangent : -tangent);
    outv.tangent=tangent;
    outv.uv=float2(angle,(float(left)+t)*inverse_count);
    outv.t=t;
    return outv;
}
