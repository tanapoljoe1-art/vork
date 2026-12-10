#ifndef CLOTH_SELF_GEOMETRY_INCLUDED
#define CLOTH_SELF_GEOMETRY_INCLUDED
float3 cloth_self_normal(float3 delta,float3 old_delta,float3 face_normal,bool interior,float margin,out float distance) {
 distance=length(delta);float nl=length(face_normal);
 float3 n=distance>1e-6*(margin/6)?delta/distance:cloth_unit(old_delta);
 // A plane crossing is a face contact only in the face interior. Beside
 // an edge, crossing the infinite supporting plane is not penetration.
 if(interior&&nl>0) {
  float3 fn=face_normal/nl;
  if(dot(old_delta,fn)*dot(delta,fn)<0){n=dot(old_delta,fn)>0?fn:-fn;distance=dot(delta,n);}
 }
 return n;
}
void cloth_segments(float3 p,float3 q,float3 a,float3 b,float margin,out float s,out float t) {
 float3 u=q-p,v=b-a,r=p-a;float x=dot(u,u),y=dot(v,v),uv=dot(u,v),ur=dot(u,r),vr=dot(v,r);
 float edge_epsilon2=1e-12*(margin/6)*(margin/6);
 if(x<=edge_epsilon2){s=0;t=y>edge_epsilon2?saturate(vr/y):0;return;}
 if(y<=edge_epsilon2){t=0;s=saturate(-ur/x);return;}
 float den=x*y-uv*uv;s=den>1e-6*x*y?saturate((uv*vr-ur*y)/den):0;t=(uv*s+vr)/y;
 if(t<0){t=0;s=saturate(-ur/x);}else if(t>1){t=1;s=saturate((uv-ur)/x);}
}
#endif
