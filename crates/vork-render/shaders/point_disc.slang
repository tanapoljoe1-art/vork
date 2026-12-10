// The one definition of a `point_shape: disc` row: an open circular sheet
// through its centre, front +normal, diameter `widths`. Path candidates,
// shadow rays, light sampling, hit shading and raster vertex placement all
// call these functions. points::disc_frame mirrors point_disc_frame on the host.

import orthonormal_basis;

// A right-handed orthonormal in-plane basis (u, v, normal) for a unit normal
// (Duff et al. 2017, "Building an Orthonormal Basis, Revisited"). -0 counts as +.
public void point_disc_frame(float3 n,out float3 u,out float3 v) {
    let basis=orthonormal_basis(n);
    u=basis[0];
    v=basis[1];
}

// One plane crossing in the ray's own parameterization (the object-space
// direction may be unnormalized), then the circle test. Parallel rays and
// crossings outside [minimum, maximum] miss.
public bool point_disc_hit(float3 center,float radius,float3 normal,float3 origin,float3 direction,
    float minimum,float maximum,out float t) {
    t=-1.;
    let speed=dot(direction,normal);
    if(!(radius>0.) || speed==0.) return false;
    t=dot(center-origin,normal)/speed;
    if(!(t>=minimum && t<=maximum)) return false;
    let offset=origin+t*direction-center;
    return dot(offset,offset)<=radius*radius;
}

// Local disc coordinates span [-1, 1]² along (u, v); UVs are glTF-oriented,
// so the front shows an image upright with v pointing up.
public float2 point_disc_uv(float2 local) {
    return float2(.5+.5*local.x,.5-.5*local.y);
}
public float2 point_disc_local(float3 offset,float radius,float3 u,float3 v) {
    return float2(dot(offset,u),dot(offset,v))/radius;
}

// Compact raster rows: a sphere row carries a zero orientation and places the
// unit sphere vector directly; a disc row carries its unit normal and turns
// the template's local (x, y, 0) offset into its frame.
public float3 point_shape_offset(float3 row_normal,float3 shape) {
    if(all(row_normal==0.)) return shape;
    float3 u,v;
    point_disc_frame(row_normal,u,v);
    return shape.x*u+shape.y*v+shape.z*row_normal;
}
public float3 point_shape_normal(float3 row_normal,float3 shape) {
    return all(row_normal==0.) ? shape : row_normal;
}
