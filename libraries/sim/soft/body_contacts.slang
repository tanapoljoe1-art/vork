void cloth_segments(float3 p,float3 q,float3 a,float3 b,float margin,out float s,out float t);
// A refitted native triangle BVH; positions and world frames come from Geometry.
float cloth_box_distance(float3 p,float3 lo,float3 hi) {float3 d=max(max(lo-p,p-hi),float3(0));return dot(d,d);}
#ifdef CLOTH_IMPORTED
#ifndef BODY_TRIANGLES
#define BODY_TRIANGLES collider_triangles_count
#endif
#ifndef BODY_LEAVES
#define BODY_LEAVES body_a_count
#endif
uint3 cloth_body_indices(uint f){return collider_triangles_load(f).xyz;}
uint cloth_body_component(uint f){return collider_triangles_load(f).w;}
#else
uint3 cloth_body_indices(uint f){return uint3(collider_triangles_load(f).xyz);}
// The closed component of collider triangle f, or 0 for a sheet: a triangle
// of no watertight, consistently oriented component. The builder orients every
// closed component outward, so a solid's free side is its winding normal. A
// sheet has two free sides, and the cloth keeps the one it is on.
uint cloth_body_component(uint f) {
 #ifdef CLOTH_COMPONENT_WORDS
 return uint(collider_triangles_load(f).w);
 #else
 return 0;
 #endif
}
#endif
#ifndef CLOTH_BODY_ROWS
#define CLOTH_BODY_ROWS
#endif
#ifndef CLOTH_SKIP_BODY_GENERATE
static const uint CLOTH_FALLBACK_PROMO_SLOTS=4u;
uint cloth_register(uint i,uint kind,uint4 key,uint4 ids,float4 weights,float4 plane,float3 motion);
#include "sim/soft/body_memberships.slang"
#include "sim/soft/body_contact_geometry.slang"
#else
static const uint CLOTH_FALLBACK_PROMO_SLOTS=4u;
#endif
// The earliest crossing of this tick's path from old to proposed through a
// moving face decides the entry side (for a solid, only entries from outside).
// BVH boxes hold previous and current corners, so no travel can skip it.
#ifndef CLOTH_SKIP_BODY_GENERATE
uint cloth_first_body_crossing(float3 old,float3 proposed,float thickness,out float3 crossing,out float side) {
 uint stack[32];uint top=1;stack[0]=1;
 float3 lo=min(proposed,old)-thickness,hi=max(proposed,old)+thickness;
 float first=2;uint crossed=BODY_TRIANGLES;
 crossing=0;side=1;
 while(top>0) {
  uint node=stack[--top];if(any(body_hi_load(node)<lo)||any(body_lo_load(node)>hi))continue;
  if(node<BODY_LEAVES){stack[top++]=2*node;stack[top++]=2*node+1;continue;}
  uint f=node-BODY_LEAVES;if(f>=BODY_TRIANGLES)continue;
  float t,s;float3 w,n;
  if(sim_face_crossing(old,proposed,body_old_a_load(f),body_old_b_load(f),body_old_c_load(f),body_a_load(f),body_b_load(f),body_c_load(f),cloth_body_component(f)==0,t,w,n,s)
     &&(t<first||(t==first&&f<crossed))){first=t;crossed=f;crossing=w;side=s;}
 }
 return crossed;
}
#endif
// Two supporting planes represent the same flat collider surface when their
// unit normals and offsets agree within floating-point rounding.
bool cloth_same_support_plane(float4 a,float4 b,float thickness) {
 float tol=max(1e-4*thickness,32.*1.1920929e-7*max(abs(a.w),abs(b.w)));
 return dot(a.xyz,b.xyz)>=1.-1e-5&&abs(a.w-b.w)<=tol;
}
[noinline]
bool cloth_moving_face_crossing(float3 p0,float3 p1,float3 a0,float3 b0,float3 c0,float3 a,float3 b,float3 c,bool sheet,
                                out float t,out float3 w,out float3 n,out float s) {
 return sim_face_crossing(p0,p1,a0,b0,c0,a,b,c,sheet,t,w,n,s);
}
// Static-triangle segment crossing for an in-iteration move p -> delta against
// end-of-tick triangle (a, b, c). Avoids invoking the moving-triangle cubic
// solver when the triangle corners are identical at both endpoints.
bool cloth_static_face_crossing(float3 p0,float3 p1,float3 a,float3 b,float3 c,bool sheet,float thickness,
                                out float t,out float3 w,out float3 n,out float s) {
 t=0.;w=float3(0);n=cloth_unit(cross(b-a,c-a));s=1.;
 float d0=dot(p0-a,n),d1=dot(p1-a,n);
 if(d0>=0.&&d1<0.){s=1.;}
 else if(sheet&&d0<=0.&&d1>0.){s=-1.;}
 else return false;
 float denom=d0-d1;
 if(abs(denom)<=1e-30)return false;
 t=saturate(d0/denom);
 float3 hit=lerp(p0,p1,t);
 float3 closest=cloth_closest(hit,a,b,c,w);
 return cloth_face_region(w,hit,closest,thickness);
}
// Whether finite triangle f supports delta on plane's front side: either delta
// projects onto f on the front side, or the vertex crossed f from plane's front
// side during the tick or this iteration.
[noinline]
bool cloth_body_face_supports(float3 before,float3 p,float3 delta,uint f,float4 plane,float thickness) {
 float face_epsilon=2.5e-5*thickness;
 float3 a=body_a_load(f),b=body_b_load(f),c=body_c_load(f);
 float sd=dot(delta-a,plane.xyz);
 if(sd>=-face_epsilon) {
  float3 projected=delta-sd*plane.xyz,w;
  float3 closest=cloth_closest(projected,a,b,c,w);
  return cloth_face_region(w,projected,closest,thickness);
 }
 float3 oa=body_old_a_load(f),ob=body_old_b_load(f),oc=body_old_c_load(f);
 float3 tri_lo=min(min(a,min(b,c)),min(oa,min(ob,oc)));
 float3 tri_hi=max(max(a,max(b,c)),max(oa,max(ob,oc)));
 float3 seg_lo=min(before,min(p,delta)),seg_hi=max(before,max(p,delta));
 if(any(tri_hi<seg_lo)||any(tri_lo>seg_hi))return false;
 bool sheet=cloth_body_component(f)==0;
 float t,s;float3 cw,cn;
 if(cloth_moving_face_crossing(before,delta,oa,ob,oc,a,b,c,sheet,t,cw,cn,s)&&dot(s*cn,plane.xyz)>0)return true;
 if(dot(p-a,plane.xyz)>=-face_epsilon&&cloth_static_face_crossing(p,delta,a,b,c,sheet,thickness,t,cw,cn,s)&&dot(s*cn,plane.xyz)>0)return true;
 return false;
}
// Exclude the convex hull of all six moving triangle corners from the expanded
// sweep box [lo, hi] using any strictly separating axis, tightening [safe_lo,
// safe_hi] in vertex coordinates so any sweep inside it stays separated.
bool cloth_separate_axis(float3 axis,float3 lo,float3 hi,float3 a,float3 b,float3 c,
                         float3 oa,float3 ob,float3 oc,float thickness,inout float3 safe_lo,inout float3 safe_hi) {
 float3 size=abs(axis);
 float maximum=max(size.x,max(size.y,size.z));
 if(maximum==0||!isfinite(maximum))return false;
 axis/=maximum;size=abs(axis);
 float min_tri=min(min(dot(axis,a),dot(axis,b)),min(dot(axis,c),min(dot(axis,oa),min(dot(axis,ob),dot(axis,oc)))));
 float max_tri=max(max(dot(axis,a),dot(axis,b)),max(dot(axis,c),max(dot(axis,oa),max(dot(axis,ob),dot(axis,oc)))));
 float near=dot(axis,select(axis>=float3(0),lo,hi));
 float far=dot(axis,select(axis>=float3(0),hi,lo));
 float gap=max(min_tri-far,near-max_tri);
 float mag=max(max(abs(min_tri),abs(max_tri)),max(abs(near),abs(far)));
 if(gap<=max(0.,32.*1.1920929e-7*mag))return false;
 if(near-max_tri>min_tri-far)axis=-axis;
 float nz=float(uint(size.x>0)+uint(size.y>0)+uint(size.z>0));
 float share=gap/(2.*nz);
 for(uint k=0;k<3;k++) {
  if(axis[k]>0)safe_hi[k]=min(safe_hi[k],hi[k]-thickness+share/size[k]);
  if(axis[k]<0)safe_lo[k]=max(safe_lo[k],lo[k]+thickness-share/size[k]);
 }
 return true;
}
// Complete 3D SAT check between expanded sweep box [lo, hi] and moving triangle.
[noinline]
bool cloth_separate_triangle_box(float3 lo,float3 hi,float3 a,float3 b,float3 c,
                                 float3 oa,float3 ob,float3 oc,float thickness,inout float3 safe_lo,inout float3 safe_hi) {
 if(cloth_separate_axis(cross(b-a,c-a),lo,hi,a,b,c,oa,ob,oc,thickness,safe_lo,safe_hi))return true;
 if(cloth_separate_axis(cross(ob-oa,oc-oa),lo,hi,a,b,c,oa,ob,oc,thickness,safe_lo,safe_hi))return true;
 float3 edges[3]={b-a,c-b,a-c};
 for(uint k=0;k<3;k++) {
  for(uint dim=0;dim<3;dim++) {
   float3 unit=float3(0);unit[dim]=1.;
   if(cloth_separate_axis(cross(edges[k],unit),lo,hi,a,b,c,oa,ob,oc,thickness,safe_lo,safe_hi))return true;
  }
 }
 return false;
}
// Build a speculative face row's supporting plane and motion for triangle f
// during Jacobi fallback caching (no moving-plane root scan needed).
bool cloth_body_cached_plane(uint f,float3 o,float3 p,float thickness,out float4 plane,out float3 motion) {
 float face_epsilon=2.5e-5*thickness;
 float3 a=body_a_load(f),b=body_b_load(f),c=body_c_load(f);
 float3 oa=body_old_a_load(f),ob=body_old_b_load(f),oc=body_old_c_load(f);
 float3 normal=cloth_unit(cross(b-a,c-a));
 if(cloth_body_component(f)==0) {
  float old_sd=dot(o-oa,cloth_unit(cross(ob-oa,oc-oa)));
  float signed_distance=dot(p-a,normal);
  float ref_sd=abs(signed_distance)>face_epsilon?signed_distance:old_sd;
  if(ref_sd<0.)normal=-normal;
 }
 float3 bary;
 float3 near=cloth_closest(p,a,b,c,bary);
 float3 previous=bary.x*oa+bary.y*ob+bary.z*oc;
 plane=float4(normal,dot(a,normal)+thickness);
 motion=near-previous;
 return true;
}
#ifndef CLOTH_SKIP_BODY_GENERATE
// Build a speculative face row's supporting plane and motion for triangle f.
bool cloth_body_speculative_plane(uint f,float3 o,float3 p,bool crossed_any,bool allow_back_solid,float thickness,
                                  out float4 plane,out float3 motion) {
 float face_epsilon=2.5e-5*thickness;
 float3 a=body_a_load(f),b=body_b_load(f),c=body_c_load(f);
 float3 oa=body_old_a_load(f),ob=body_old_b_load(f),oc=body_old_c_load(f);
 float3 normal=cloth_unit(cross(b-a,c-a));
 float3 old_normal=cloth_unit(cross(ob-oa,oc-oa));
 bool sheet=cloth_body_component(f)==0;
 float old_sd=dot(o-oa,old_normal);
 float signed_distance=dot(p-a,normal);
 if(sheet) {
  // Keep entry side when crossing through the finite triangle or its rounded rim;
  // otherwise keep p's current side (falling back to tick-start side if on plane).
  bool use_old=((old_sd>0&&signed_distance<=0)||(old_sd<0&&signed_distance>=0))
    &&cloth_crossed_face_margin(o,p,oa,ob,oc,a,b,c,thickness);
  float ref_sd=use_old?old_sd:(abs(signed_distance)>face_epsilon?signed_distance:old_sd);
  float side=ref_sd>=0.?1.:-1.;
  normal*=side;
 } else if(!allow_back_solid&&old_sd<-face_epsilon&&(crossed_any||signed_distance<-face_epsilon)) {
  plane=float4(0);motion=float3(0);return false;
 }
 float3 bary;
 float3 near=cloth_closest(p,a,b,c,bary);
 float3 previous=bary.x*oa+bary.y*ob+bary.z*oc;
 plane=float4(normal,dot(a,normal)+thickness);
 motion=near-previous;
 return true;
}
// Bound the displacement a coupled contact row can impart to vertex i,
// including Coulomb friction and partner tick travel that can transfer across
// iterations. Using the same-side mass denominator avoids under-estimating i's
// motion when the opposing side is pinned against a collider.
void cloth_expand_coupled_reach(uint i,uint4 ids,float4 w,float4 plane,float max_mu,
                                inout float3 push_lo,inout float3 push_hi,
                                inout float max_partner_step,inout bool has_coupled) {
 float own=(i==ids.x?w.x:0)+(i==ids.y?w.y:0)+(i==ids.z?w.z:0)+(i==ids.w?w.w:0);
 if(abs(own)<1e-6)return;
 has_coupled=true;
 float m_i=mass_load(i);
 if(m_i<=0)return;
 float3 delta=float3(0);
 float den_same=0;
 for(uint k=0;k<4;k++) {
  if(abs(w[k])<=1e-6)continue;
  uint id=ids[k];
  float3 pk=snapshot_load(id);
  delta+=w[k]*pk;
  if(w[k]*own>0)den_same+=mass_load(id)*w[k]*w[k];
  if(id!=i)max_partner_step=max(max_partner_step,length(pk-old_load(id)));
 }
 if(den_same<=0)return;
 float C=dot(delta,plane.xyz)-plane.w;
 float dn=m_i*own*max(0.,-C)/den_same;
 float3 step=dn*plane.xyz;
 float friction_pad=max_mu*abs(dn);
 push_lo+=min(step,float3(0))-float3(friction_pad);
 push_hi+=max(step,float3(0))+float3(friction_pad);
}
// Gather candidate finite-triangle collider faces overlapping the vertex's
// reachable box [qlo, qhi] so coupled corrections cannot push i across a
// nearby face. Retains distinct finite triangles on coplanar seams as support
// witnesses while the solver deduplicates active plane impulses. Also reserves
// one dedicated certificate slot (key.y == BODY_TRIANGLES) holding [qlo, qhi]
// plus CLOTH_FALLBACK_PROMO_SLOTS promotion slots so multi-hop coupled pushes
// escaping [qlo, qhi] can promote multiple faces without losing the box.
uint cloth_body_speculative_faces(uint i,float3 qlo,float3 qhi,bool crossed_any,uint skip_face,float thickness) {
 uint attempted=0;
 float3 p=snapshot_load(i),o=old_load(i);
 float3 box_lo=qlo-thickness,box_hi=qhi+thickness;
 uint stack[32];uint top=1;stack[0]=1;
 while(top>0) {
  uint node=stack[--top];
  if(any(body_hi_load(node)<box_lo)||any(body_lo_load(node)>box_hi))continue;
  if(node<BODY_LEAVES){stack[top++]=2*node;stack[top++]=2*node+1;continue;}
  uint f=node-BODY_LEAVES;if(f>=BODY_TRIANGLES||f==skip_face)continue;
  float3 a=body_a_load(f),b=body_b_load(f),c=body_c_load(f);
  float3 oa=body_old_a_load(f),ob=body_old_b_load(f),oc=body_old_c_load(f);
  if(any(max(max(a,max(b,c)),max(oa,max(ob,oc)))<box_lo)||any(min(min(a,min(b,c)),min(oa,min(ob,oc)))>box_hi))continue;
  float4 plane;float3 motion;
  if(!cloth_body_speculative_plane(f,o,p,crossed_any,false,thickness,plane,motion))continue;
  float3 min_corner=select(plane.xyz>=float3(0),qlo,qhi);
  if(dot(min_corner-a,plane.xyz)>=thickness)continue;
  attempted+=cloth_register(i,6,uint4(i,f,0,0),uint4(i,0,0,0),float4(1,0,0,0),plane,motion);
 }
 attempted+=cloth_register(i,6,uint4(i,BODY_TRIANGLES,0,0),uint4(i,0,0,0),float4(1,0,0,0),float4(qlo,crossed_any?1.:0.),qhi);
 for(uint s=0;s<CLOTH_FALLBACK_PROMO_SLOTS;s++) {
  attempted+=cloth_register(i,6,uint4(i,BODY_TRIANGLES+1u,s,1u),uint4(i,0,0,0),float4(1,0,0,0),float4(0),float3(0));
 }
 return attempted;
}
#ifndef CLOTH_IMPORTED
void cloth_expand_coupled_reach(uint i,uint4 ids,float4 w,float4 plane,
                                inout float3 push_lo,inout float3 push_hi,
                                inout float max_partner_step,inout bool has_coupled) {
 cloth_expand_coupled_reach(i,ids,w,plane,0.6,push_lo,push_hi,max_partner_step,has_coupled);
}
uint cloth_body_speculative_faces(uint i,float3 qlo,float3 qhi,bool crossed_any,uint skip_face) {
 return cloth_body_speculative_faces(i,qlo,qhi,crossed_any,skip_face,THICKNESS);
}
uint cloth_body_speculative_faces(uint i,float3 qlo,float3 qhi,bool crossed_any) {
 return cloth_body_speculative_faces(i,qlo,qhi,crossed_any,BODY_TRIANGLES,THICKNESS);
}
#endif
uint cloth_gather_body_rows(uint i,float thickness,float self_margin,float max_mu,uint component_count,
                            out bool allow_speculative,out bool crossed_any,out uint initial_face,
                            out float3 push_lo,out float3 push_hi,out float max_partner_step,out bool has_coupled) {
 uint attempted=0;
 push_lo=float3(0);push_hi=float3(0);max_partner_step=0.;has_coupled=false;
 initial_face=BODY_TRIANGLES;
 float3 p=snapshot_load(i),o=old_load(i),crossing,lo,hi;float side;
 uint crossed=cloth_first_body_crossing(o,p,thickness,crossing,side);
 uint stack[32];uint top;
 bool inside=false;
 if(crossed<BODY_TRIANGLES) {
  float3 a=body_a_load(crossed),b=body_b_load(crossed),c=body_c_load(crossed),w=crossing;
  float3 normal=side*cloth_unit(cross(b-a,c-a));
  float3 near=w.x*a+w.y*b+w.z*c,previous=w.x*body_old_a_load(crossed)+w.y*body_old_b_load(crossed)+w.z*body_old_c_load(crossed);
  attempted+=cloth_register(i,2,uint4(i,crossed,0,0),uint4(i,0,0,0),float4(1,0,0,0),float4(normal,dot(a,normal)+thickness),near-previous);
  initial_face=crossed;
 } else {
  // Without a crossing, the nearest face within one margin of p makes the
  // row, or for p inside a solid the nearest face of that solid: its exit.
  float reach2=thickness*thickness,best=1e30;uint nearest_face=BODY_TRIANGLES;
  #ifdef CLOTH_IMPORTED
  bool in_bounds=component_count>0u && all(p>=body_lo_load(1)) && all(p<=body_hi_load(1));
  uint membership[4]={0u,0u,0u,0u};
  uint extra_membership[4]={0u,0u,0u,0u};
  uint extra_base=0u;
  if(in_bounds){
   cloth_body_memberships_chunk(p,0u,membership);
   for(uint word=0u;word<4u;word++){
    if(membership[word]!=0u){reach2=best;inside=true;}
   }
   if(!inside&&component_count>128u){
    for(uint base=128u;base<component_count;base+=128u){
     cloth_body_memberships_chunk(p,base,extra_membership);
     bool any_hit=false;
     for(uint word=0u;word<4u;word++){
      if(extra_membership[word]!=0u)any_hit=true;
     }
     if(any_hit){extra_base=base;reach2=best;inside=true;break;}
    }
   }
  }
  #elif defined(CLOTH_COMPONENT_WORDS)
  bool in_bounds=all(p>=body_lo_load(1)) && all(p<=body_hi_load(1));
  uint membership[CLOTH_COMPONENT_WORDS];
  if(in_bounds){
   cloth_body_memberships(p,membership);
   for(uint word=0;word<CLOTH_COMPONENT_WORDS;word++){
    if(membership[word]!=0){reach2=best;inside=true;}
   }
  }
  #endif
  top=1;stack[0]=1;
  while(top>0) {
   uint node=stack[--top];float cutoff=min(best,reach2);
   if(cloth_box_distance(p,body_lo_load(node),body_hi_load(node))>cutoff)continue;
   if(node<BODY_LEAVES){
    uint left=2*node,right=left+1;
    float dl=cloth_box_distance(p,body_lo_load(left),body_hi_load(left));
    float dr=cloth_box_distance(p,body_lo_load(right),body_hi_load(right));
    if(dl<dr){if(dr<=cutoff)stack[top++]=right;if(dl<=cutoff)stack[top++]=left;}
    else {if(dl<=cutoff)stack[top++]=left;if(dr<=cutoff)stack[top++]=right;}
    continue;
   }
   uint f=node-BODY_LEAVES;if(f>=BODY_TRIANGLES)continue;
   float3 a=body_a_load(f),b=body_b_load(f),c=body_c_load(f),w;float3 q=cloth_closest(p,a,b,c,w);float d=dot(p-q,p-q);
   if(d>thickness*thickness) {
    #ifdef CLOTH_IMPORTED
    uint component=cloth_body_component(f);
    if(!in_bounds||component==0u)continue;
    bool member=false;
    if(component<=128u){
     uint bit=component-1u;
     member=(membership[bit/32u]&(1u<<(bit%32u)))!=0u;
    } else if(extra_base>0u&&component>extra_base&&component<=extra_base+128u){
     uint bit=component-extra_base-1u;
     member=(extra_membership[bit/32u]&(1u<<(bit%32u)))!=0u;
    } else {
     member=cloth_point_in_component(p,component);
    }
    if(!member)continue;
    #elif defined(CLOTH_COMPONENT_WORDS)
    uint component=cloth_body_component(f);
    if(!in_bounds||component==0)continue;
    uint bit=component-1;
    if((membership[bit/32]&(1u<<(bit%32)))==0)continue;
    #else
    continue;
    #endif
   }
   if(d<best||(d==best&&f<nearest_face)){best=d;nearest_face=f;}
  }
  // A supporting plane is a face contact only within that face's Voronoi
  // region. In particular, an open rim must not extend to an infinite wall.
  // Use the geometric face normal: split/interpolated vertex normals do not
  // define either the projection region or the signed face distance.
  if(nearest_face<BODY_TRIANGLES){
   float3 a=body_a_load(nearest_face),b=body_b_load(nearest_face),c=body_c_load(nearest_face);
   float3 normal=cloth_unit(cross(b-a,c-a));
   float signed_distance=dot(p-a,normal);
   float3 projected=p-signed_distance*normal,w;
   float3 closest=cloth_closest(projected,a,b,c,w);
   if(cloth_face_region(w,projected,closest,thickness)) {
    // A sheet supports the cloth on its entry side only when the path crossed
    // through the finite triangle or its rounded rim; points arriving around an
    // open rim or convex ridge keep p's side instead of pulling through.
    if(cloth_body_component(nearest_face)==0) {
     float3 oa=body_old_a_load(nearest_face),ob=body_old_b_load(nearest_face),oc=body_old_c_load(nearest_face);
     float old_signed=dot(o-oa,cloth_unit(cross(ob-oa,oc-oa)));
     bool use_old=((old_signed>0&&signed_distance<=0)||(old_signed<0&&signed_distance>=0))
       &&cloth_crossed_face_margin(o,p,oa,ob,oc,a,b,c,thickness);
     if((use_old?old_signed:signed_distance)<0){normal=-normal;signed_distance=-signed_distance;}
    }
    float offset=dot(a,normal)+thickness;
    if(signed_distance<thickness) {
     float3 near=closest,bary=w;
     float3 previous=bary.x*body_old_a_load(nearest_face)+bary.y*body_old_b_load(nearest_face)+bary.z*body_old_c_load(nearest_face);
     attempted+=cloth_register(i,2,uint4(i,nearest_face,0,0),uint4(i,0,0,0),float4(1,0,0,0),float4(normal,offset),near-previous);
     initial_face=nearest_face;
    }
   }
  }
 }
 allow_speculative=!inside;
 crossed_any=crossed<BODY_TRIANGLES;
 // Traverse the swept one-ring for reciprocal body-vertex / cloth-face contacts.
 lo=min(p,o);hi=max(p,o);
 for(uint j=neighbour_offsets_load(i);j<neighbour_offsets_load(i+1);j++) {
  uint v=neighbours_load(j);lo=min(lo,min(snapshot_load(v),old_load(v)));hi=max(hi,max(snapshot_load(v),old_load(v)));
 }
 lo-=2*thickness;hi+=2*thickness;top=1;stack[0]=1;
 while(top>0) {
  uint node=stack[--top];if(any(body_hi_load(node)<lo)||any(body_lo_load(node)>hi))continue;
  if(node<BODY_LEAVES){stack[top++]=2*node;stack[top++]=2*node+1;continue;}
  uint g=node-BODY_LEAVES;if(g>=BODY_TRIANGLES)continue;
  float3 ba=body_a_load(g),bb=body_b_load(g),bc=body_c_load(g);uint3 body_ids=cloth_body_indices(g);bool solid=cloth_body_component(g)!=0;
  float3 oa=body_old_a_load(g),ob=body_old_b_load(g),oc=body_old_c_load(g);
  float3 face=cloth_unit(cross(bb-ba,bc-ba)),old_face=cloth_unit(cross(ob-oa,oc-oa));
  for(uint j=neighbour_offsets_load(i);j<neighbour_offsets_load(i+1);j++) {
   uint other=neighbours_load(j),u=min(i,other),v=max(i,other);float3 x=snapshot_load(u),y=snapshot_load(v),weights;
   float t;
   // A cloth edge through a solid's face recovers outward through that
   // face, if that point of the edge was outside the face at the start of
   // the tick, or the edge already crossed it then. An edge through a thin
   // solid also crosses the far face, which its points never reached from
   // outside; recovering through it would pull the edge through the solid.
   // Through a sheet an edge needs a vertex crossing, which the face rows
   // prevent, or a rim between its vertices, which the edge rows below
   // clear radially.
   if(solid&&cloth_body_cross(x,y,ba,bb,bc,t,weights)) {
    float3 ox=old_load(u),oy=old_load(v),old_weights;float old_t;
    if(dot(lerp(ox,oy,t)-oa,cross(ob-oa,oc-oa))>0||cloth_body_cross(ox,oy,oa,ob,oc,old_t,old_weights)) {
     float3 q=weights.x*ba+weights.y*bb+weights.z*bc,n=face;
     float3 previous=weights.x*oa+weights.y*ob+weights.z*oc;
     float4 plane=float4(n,dot(q,n)+thickness);
     uint4 rids=uint4(u,v,0,0);float4 rw=float4(1-t,t,0,0);
     attempted+=cloth_register(i,5,uint4(u,v,g,0),rids,rw,plane,q-previous);
     cloth_expand_coupled_reach(i,rids,rw,plane,max_mu,push_lo,push_hi,max_partner_step,has_coupled);
    }
   }
   for(uint k=0;k<3;k++) {
    uint e0=body_ids[k],e1=body_ids[(k+1)%3];
    uint a_id=min(e0,e1),b_id=max(e0,e1);
    float3 a=collider_current_load(a_id),b=collider_current_load(b_id);
    if(any(max(x,y)+2*thickness<min(a,b))||any(max(a,b)+2*thickness<min(x,y)))continue;
    float s,r;cloth_segments(x,y,a,b,2*self_margin,s,r);float3 p_edge=lerp(x,y,s),q=lerp(a,b,r),d=p_edge-q;
    float l=length(d);if(l>=2*thickness)continue;
    float3 p_old=lerp(old_load(u),old_load(v),s),previous=lerp(collider_previous_load(a_id),collider_previous_load(b_id),r);
    float3 n,d_old=cloth_rotate_old_separation(p_old-previous,oa,ob,old_face,ba,bb,face);
    if(r>0&&r<1) {
     float3 e_dir=cloth_unit(b-a);
     d_old-=dot(d_old,e_dir)*e_dir;
    }
    float h=dot(d,face),h_old=dot(d_old,face);
    bool crossed_margin=((h_old>0&&h<=0)||(h_old<0&&h>=0))&&(!solid||h_old>0)
      &&cloth_crossed_face_margin(p_old,p_edge,oa,ob,oc,ba,bb,bc,thickness);
    if(!cloth_proximity_normal(d,d_old,face,solid,crossed_margin,thickness,n)||dot(d,n)>=thickness)continue;
    float4 plane=float4(n,dot(q,n)+thickness);
    uint4 rids=uint4(u,v,0,0);float4 rw=float4(1-s,s,0,0);
    attempted+=cloth_register(i,4,uint4(u,v,a_id,b_id),rids,rw,plane,q-previous);
    cloth_expand_coupled_reach(i,rids,rw,plane,max_mu,push_lo,push_hi,max_partner_step,has_coupled);
   }
  }
  for(uint j=incident_offsets_load(i);j<incident_offsets_load(i+1);j++) {
   uint f=incidents_load(j);uint3 ids=uint3(triangles_load(3*f),triangles_load(3*f+1),triangles_load(3*f+2));
   float3 a=snapshot_load(ids.x),b=snapshot_load(ids.y),c=snapshot_load(ids.z);
   float3 old_a=old_load(ids.x),old_b=old_load(ids.y),old_c=old_load(ids.z);
   float3 flo=min(min(a,min(b,c)),min(old_a,min(old_b,old_c)))-2*thickness;
   float3 fhi=max(max(a,max(b,c)),max(old_a,max(old_b,old_c)))+2*thickness;
   if(any(max(max(ba,max(bb,bc)),max(oa,max(ob,oc)))<flo)||any(min(min(ba,min(bb,bc)),min(oa,min(ob,oc)))>fhi))continue;
   for(uint k=0;k<3;k++) {
    uint body_vertex=body_ids[k];float3 q=collider_current_load(body_vertex),previous=collider_previous_load(body_vertex);
    float ct,cs;float3 cw,cfn;
    if(sim_face_crossing(previous,q,old_a,old_b,old_c,a,b,c,true,ct,cw,cfn,cs)) {
     float3 at=lerp(oa,ba,ct),bt=lerp(ob,bb,ct),ct_tri=lerp(oc,bc,ct);
     if(!solid||dot(-cs*cfn,cross(bt-at,ct_tri-at))>0) {
      float3 n=-cs*cloth_unit(cross(b-a,c-a));
      float3 r=cw.x*a+cw.y*b+cw.z*c;
      if(dot(r-q,n)<thickness) {
       float4 plane=float4(n,dot(q,n)+thickness);
       uint4 rids=uint4(ids,0);float4 rw=float4(cw,0);
       attempted+=cloth_register(i,3,uint4(f,body_vertex,0,0),rids,rw,plane,q-previous);
       cloth_expand_coupled_reach(i,rids,rw,plane,max_mu,push_lo,push_hi,max_partner_step,has_coupled);
      }
     }
     continue;
    }
    float3 n,weights;float3 r=cloth_closest(q,a,b,c,weights),d=r-q;
    float3 r_old=weights.x*old_a+weights.y*old_b+weights.z*old_c;
    float3 d_old=cloth_rotate_old_separation(r_old-previous,oa,ob,old_face,ba,bb,face);
    float h=dot(d,face),h_old=dot(d_old,face);
    bool crossed_margin=((h_old>0&&h<=0)||(h_old<0&&h>=0))&&(!solid||h_old>0)
      &&cloth_crossed_face_margin(r_old,r,oa,ob,oc,ba,bb,bc,thickness);
    if(cloth_proximity_normal(d,d_old,face,solid,crossed_margin,thickness,n)&&dot(d,n)<thickness) {
     float4 plane=float4(n,dot(q,n)+thickness);
     uint4 rids=uint4(ids,0);float4 rw=float4(weights,0);
     attempted+=cloth_register(i,3,uint4(f,body_vertex,0,0),rids,rw,plane,q-previous);
     cloth_expand_coupled_reach(i,rids,rw,plane,max_mu,push_lo,push_hi,max_partner_step,has_coupled);
    }
   }
  }
 }
 return attempted;
}
#ifndef CLOTH_IMPORTED
uint cloth_body_generate(uint i) {
 bool allow_speculative,crossed_any,has_coupled;uint initial_face;
 float3 push_lo,push_hi;float max_partner_step;
 return cloth_gather_body_rows(i,THICKNESS,SELF_MARGIN,0.6,0u,allow_speculative,crossed_any,initial_face,push_lo,push_hi,max_partner_step,has_coupled);
}
#endif
#endif
