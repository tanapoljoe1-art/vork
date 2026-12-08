bool cloth_body_cross(float3 p,float3 q,float3 a,float3 b,float3 c,out float t,out float3 weights) {
 float3 d=q-p,e=b-a,f=c-a,h=cross(d,f);float det=dot(e,h);t=0;weights=0;
 if(abs(det)<=1e-6*length(d)*length(e)*length(f))return false;
 float3 s=p-a;float u=dot(s,h)/det;if(u<0||u>1)return false;
 float3 k=cross(s,e);float v=dot(d,k)/det;if(v<0||u+v>1)return false;
 t=dot(f,k)/det;weights=float3(1-u-v,u,v);return t>=0&&t<=1;
}
// Whether any moving-plane crossing of the triangle on [0,1] lies within one
// margin of the interpolated finite triangle (inside the face or its rounded
// rim). Shares moving-plane root bracketing with sim_plane_crossings and tests
// rounded-rim distance across each [lo,hi] bracket.
bool cloth_crossed_face_margin(float3 p0,float3 p1,float3 a0,float3 b0,float3 c0,float3 a,float3 b,float3 c,float thickness) {
 float4 roots[3];
 uint count=sim_plane_crossings(p0,p1,a0,b0,c0,a,b,c,true,roots);
 for(uint idx=0;idx<count;++idx) {
  float lo=roots[idx].x,hi=roots[idx].y;
  float3 r_lo=lerp(p0,p1,lo),r_hi=lerp(p0,p1,hi),cw;
  float3 near_lo=cloth_closest(r_lo,lerp(a0,a,lo),lerp(b0,b,lo),lerp(c0,c,lo),cw);
  float3 near_hi=cloth_closest(r_hi,lerp(a0,a,hi),lerp(b0,b,hi),lerp(c0,c,hi),cw);
  float3 d_lo=(r_lo-near_lo)/thickness,d_hi=(r_hi-near_hi)/thickness;
  float3 dd=d_hi-d_lo;
  float dd2=dot(dd,dd);
  float u=dd2>0?saturate(-dot(d_lo,dd)/dd2):0;
  float3 near_u=d_lo+u*dd;
  if(dot(near_u,near_u)<1.) return true;
 }
 return false;
}
// Rotate a start-of-tick separation vector d_old from the old triangle's
// orthonormal frame into the current triangle's frame so both normal and
// in-plane reversal checks are invariant under arbitrary rigid rotation.
float3 cloth_rotate_old_separation(float3 d_old,float3 oa,float3 ob,float3 f_old,float3 a,float3 b,float3 f) {
 float3 t_old=cloth_unit(ob-oa),t_cur=cloth_unit(b-a);
 float3 b_old=cloth_unit(cross(f_old,t_old)),b_cur=cloth_unit(cross(f,t_cur));
 return dot(d_old,t_old)*t_cur+dot(d_old,b_old)*b_cur+dot(d_old,f_old)*f;
}
// Normal of a collider edge or vertex proximity: the radial direction of the
// closest-point separation d, so the cloth keeps the margin from the edge or
// vertex itself. The caller supplies d_old already rotated into the current
// triangle's frame (cloth_rotate_old_separation), so rigid rotation past 90
// degrees about any axis (out-of-plane or in-plane) never inverts the entry
// side. When separation crosses the triangle's plane inside the finite triangle
// or its rounded rim (crossed_margin), keep the entry side projected onto the
// margin capsule at d's in-plane offset (rejecting points outside the margin
// cylinder |d_t|>=T) rather than testing 3D dot(d,d_old)<0 or normalizing
// unprojected d_old. Crossings beyond the rounded rim (e.g. around an open rim
// or over a convex ridge neighbour) do not flip and keep the radial separation
// normal. When separation stays on the same side of the plane and its swept
// segment passes through an interior closest approach within one margin, use
// the swept closest-approach direction (normal to the relative trajectory,
// falling back to d_old for a head-on crossing through the feature) so grazing
// passes of any length lift away from the feature without backward drag or
// missed contacts. A sheet is free on every side, so its rows
// are its rounded thickening, including all round an open rim. On a solid, each
// edge or vertex, one per triangle that has it, makes a row only for a side in
// front of that triangle's plane (face normal f). At a convex edge or corner
// the copies together cover exactly the outside, and at a flat edge (a face
// diagonal) either copy does. Behind every copy's plane the cloth is inside,
// where face and crossing rows recover it. Vertex normals cannot decide this:
// averaged over a box corner they accept points inside the box, and a split
// vertex carries one face's normal. A collapsed separation takes the entry
// side along f, falling back to d_old or f.
bool cloth_proximity_normal(float3 d,float3 d_old,float3 f,bool solid,bool crossed_margin,float thickness,out float3 n) {
 float h=dot(d,f),h_old=dot(d_old,f);
 float eps=1e-6*thickness;
 float l=length(d);
 if(l<=eps) {
  if(abs(h_old)>eps) {
   if(solid&&h_old<0){n=0;return false;}
   n=h_old>0?f:-f;return true;
  }
  float l_old=length(d_old);
  if(l_old<=eps){n=f;return true;}
  n=d_old/l_old;
  return !solid||h_old>0;
 }
 if((h_old>0&&h<=0)||(h_old<0&&h>=0)) {
  if(solid&&h_old<0){n=0;return false;}
  if(crossed_margin) {
   float3 u_t=(d-h*f)/thickness;
   float ut2=dot(u_t,u_t);
   if(ut2>=1.){n=0;return false;}
   float s_old=h_old>0?1.:-1.;
   n=normalize(u_t+s_old*sqrt(1.-ut2)*f);
   return true;
  }
 } else {
  float3 d_u=d/thickness,d_old_u=d_old/thickness;
  float3 travel_u=d_u-d_old_u;
  float a_dot=dot(d_old_u,travel_u),b_dot=dot(d_u,travel_u);
  if(a_dot<0&&b_dot>0) {
   float travel2=dot(travel_u,travel_u);
   float t=travel2>0?saturate(-a_dot/travel2):0;
   float3 near_u=d_old_u+t*travel_u;
   float near2=dot(near_u,near_u);
   if(near2<=1.) {
    if(solid&&(h<=0||h_old<0)){n=0;return false;}
    float eps_near=1e-6*max(1.,sqrt(travel2));
    if(near2>eps_near*eps_near) {
     n=near_u/sqrt(near2);
    } else {
     float l_old=length(d_old);
     n=(l_old<=eps||(solid&&h_old<=0))?f:d_old/l_old;
    }
    return true;
   }
  }
 }
 n=d/l;
 return !solid||h>0;
}
