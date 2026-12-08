void cloth_segments(float3 p,float3 q,float3 a,float3 b,float margin,out float s,out float t);
// A refitted native triangle BVH; positions and world frames come from Geometry.
float cloth_box_distance(float3 p,float3 lo,float3 hi) {float3 d=max(max(lo-p,p-hi),float3(0));return dot(d,d);}
uint3 cloth_body_indices(uint f){return uint3(collider_triangles_load(f).xyz);}
// The closed component of collider triangle f, or 0 for a sheet: a triangle
// of no watertight, consistently oriented component. attach orients every
// closed component outward, so a solid's free side is its winding normal. A
// sheet has two free sides, and the cloth keeps the one it is on.
uint cloth_body_component(uint f) {
 #ifdef CLOTH_COMPONENT_WORDS
 return uint(collider_triangles_load(f).w);
 #else
 return 0;
 #endif
}
#define CLOTH_BODY_ROWS
uint cloth_register(uint i,uint kind,uint4 key,uint4 ids,float4 weights,float4 plane,float3 motion);
#include "sim/soft/body_memberships.slang"
#include "sim/soft/body_contact_geometry.slang"
uint cloth_body_generate(uint i) {
 uint attempted=0;
 float3 p=snapshot_load(i),o=old_load(i);uint stack[32];uint top=1;stack[0]=1;
 // The earliest crossing of this tick's path from old to p through a moving
 // face decides the face row: that face's plane, on the side the path came
 // from (for a solid, only entries from outside). A face the path crosses
 // overlaps the path's box, and BVH boxes hold previous and current corners,
 // so no travel can skip it.
 float3 lo=min(p,o)-THICKNESS,hi=max(p,o)+THICKNESS;
 float first=2,side=1;uint crossed=BODY_TRIANGLES;float3 crossing=0;
 while(top>0) {
  uint node=stack[--top];if(any(body_hi_load(node)<lo)||any(body_lo_load(node)>hi))continue;
  if(node<BODY_LEAVES){stack[top++]=2*node;stack[top++]=2*node+1;continue;}
  uint f=node-BODY_LEAVES;if(f>=BODY_TRIANGLES)continue;
  float t,s;float3 w,n;
  if(sim_face_crossing(o,p,body_old_a_load(f),body_old_b_load(f),body_old_c_load(f),body_a_load(f),body_b_load(f),body_c_load(f),cloth_body_component(f)==0,t,w,n,s)
     &&(t<first||(t==first&&f<crossed))){first=t;crossed=f;crossing=w;side=s;}
 }
 if(crossed<BODY_TRIANGLES) {
  float3 a=body_a_load(crossed),b=body_b_load(crossed),c=body_c_load(crossed),w=crossing;
  float3 normal=side*cloth_unit(cross(b-a,c-a));
  float3 near=w.x*a+w.y*b+w.z*c,previous=w.x*body_old_a_load(crossed)+w.y*body_old_b_load(crossed)+w.z*body_old_c_load(crossed);
  attempted+=cloth_register(i,2,uint4(i,crossed,0,0),uint4(i,0,0,0),float4(1,0,0,0),float4(normal,dot(a,normal)+THICKNESS),near-previous);
 } else {
  // Without a crossing, the nearest face within one margin of p makes the
  // row, or for p inside a solid the nearest face of that solid: its exit.
  float reach2=THICKNESS*THICKNESS,best=1e30;uint nearest_face=BODY_TRIANGLES;
  #ifdef CLOTH_COMPONENT_WORDS
  bool in_bounds=all(p>=body_lo_load(1)) && all(p<=body_hi_load(1));
  uint membership[CLOTH_COMPONENT_WORDS];
  if(in_bounds){
   cloth_body_memberships(p,membership);
   for(uint word=0;word<CLOTH_COMPONENT_WORDS;word++){
    if(membership[word]!=0)reach2=best;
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
   if(d>THICKNESS*THICKNESS) {
    #ifdef CLOTH_COMPONENT_WORDS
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
   if(cloth_face_region(w,projected,closest,THICKNESS)) {
    // A sheet supports the cloth on its entry side only when the path crossed
    // through the finite triangle or its rounded rim; points arriving around an
    // open rim or convex ridge keep p's side instead of pulling through.
    if(cloth_body_component(nearest_face)==0) {
     float3 oa=body_old_a_load(nearest_face),ob=body_old_b_load(nearest_face),oc=body_old_c_load(nearest_face);
     float old_signed=dot(o-oa,cloth_unit(cross(ob-oa,oc-oa)));
     bool use_old=((old_signed>0&&signed_distance<=0)||(old_signed<0&&signed_distance>=0))
       &&cloth_crossed_face_margin(o,p,oa,ob,oc,a,b,c,THICKNESS);
     if((use_old?old_signed:signed_distance)<0){normal=-normal;signed_distance=-signed_distance;}
    }
    float offset=dot(a,normal)+THICKNESS;
    if(signed_distance<THICKNESS) {
     float3 near=closest,bary=w;
     float3 previous=bary.x*body_old_a_load(nearest_face)+bary.y*body_old_b_load(nearest_face)+bary.z*body_old_c_load(nearest_face);
     attempted+=cloth_register(i,2,uint4(i,nearest_face,0,0),uint4(i,0,0,0),float4(1,0,0,0),float4(normal,offset),near-previous);
    }
   }
  }
 }
 // Traverse the swept one-ring for reciprocal body-vertex / cloth-face contacts.
 lo=min(p,o);hi=max(p,o);
 for(uint j=neighbour_offsets_load(i);j<neighbour_offsets_load(i+1);j++) {
  uint v=neighbours_load(j);lo=min(lo,min(snapshot_load(v),old_load(v)));hi=max(hi,max(snapshot_load(v),old_load(v)));
 }
 lo-=2*THICKNESS;hi+=2*THICKNESS;top=1;stack[0]=1;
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
     attempted+=cloth_register(i,5,uint4(u,v,g,0),uint4(u,v,0,0),float4(1-t,t,0,0),float4(n,dot(q,n)+THICKNESS),q-previous);
    }
   }
   for(uint k=0;k<3;k++) {
    uint e0=body_ids[k],e1=body_ids[(k+1)%3];
    uint a_id=min(e0,e1),b_id=max(e0,e1);
    float3 a=collider_current_load(a_id),b=collider_current_load(b_id);
    if(any(max(x,y)+2*THICKNESS<min(a,b))||any(max(a,b)+2*THICKNESS<min(x,y)))continue;
    float s,r;cloth_segments(x,y,a,b,2*SELF_MARGIN,s,r);float3 p_edge=lerp(x,y,s),q=lerp(a,b,r),d=p_edge-q;
    float l=length(d);if(l>=2*THICKNESS)continue;
    float3 p_old=lerp(old_load(u),old_load(v),s),previous=lerp(collider_previous_load(a_id),collider_previous_load(b_id),r);
    float3 n,d_old=cloth_rotate_old_separation(p_old-previous,oa,ob,old_face,ba,bb,face);
    if(r>0&&r<1) {
     float3 e_dir=cloth_unit(b-a);
     d_old-=dot(d_old,e_dir)*e_dir;
    }
    float h=dot(d,face),h_old=dot(d_old,face);
    bool crossed_margin=((h_old>0&&h<=0)||(h_old<0&&h>=0))&&(!solid||h_old>0)
      &&cloth_crossed_face_margin(p_old,p_edge,oa,ob,oc,ba,bb,bc,THICKNESS);
    if(!cloth_proximity_normal(d,d_old,face,solid,crossed_margin,THICKNESS,n)||dot(d,n)>=THICKNESS)continue;
    attempted+=cloth_register(i,4,uint4(u,v,a_id,b_id),uint4(u,v,0,0),float4(1-s,s,0,0),float4(n,dot(q,n)+THICKNESS),q-previous);
   }
  }
  for(uint j=incident_offsets_load(i);j<incident_offsets_load(i+1);j++) {
   uint f=incidents_load(j);uint3 ids=uint3(triangles_load(3*f),triangles_load(3*f+1),triangles_load(3*f+2));
   float3 a=snapshot_load(ids.x),b=snapshot_load(ids.y),c=snapshot_load(ids.z);
   float3 old_a=old_load(ids.x),old_b=old_load(ids.y),old_c=old_load(ids.z);
   float3 flo=min(min(a,min(b,c)),min(old_a,min(old_b,old_c)))-2*THICKNESS;
   float3 fhi=max(max(a,max(b,c)),max(old_a,max(old_b,old_c)))+2*THICKNESS;
   if(any(max(max(ba,max(bb,bc)),max(oa,max(ob,oc)))<flo)||any(min(min(ba,min(bb,bc)),min(oa,min(ob,oc)))>fhi))continue;
   for(uint k=0;k<3;k++) {
    uint body_vertex=body_ids[k];float3 q=collider_current_load(body_vertex),previous=collider_previous_load(body_vertex);
    float ct,cs;float3 cw,cfn;
    if(sim_face_crossing(previous,q,old_a,old_b,old_c,a,b,c,true,ct,cw,cfn,cs)) {
     float3 at=lerp(oa,ba,ct),bt=lerp(ob,bb,ct),ct_tri=lerp(oc,bc,ct);
     if(!solid||dot(-cs*cfn,cross(bt-at,ct_tri-at))>0) {
      float3 n=-cs*cloth_unit(cross(b-a,c-a));
      float3 r=cw.x*a+cw.y*b+cw.z*c;
      if(dot(r-q,n)<THICKNESS) {
       attempted+=cloth_register(i,3,uint4(f,body_vertex,0,0),uint4(ids,0),float4(cw,0),float4(n,dot(q,n)+THICKNESS),q-previous);
      }
     }
     continue;
    }
    float3 n,weights;float3 r=cloth_closest(q,a,b,c,weights),d=r-q;
    float3 r_old=weights.x*old_a+weights.y*old_b+weights.z*old_c;
    float3 d_old=cloth_rotate_old_separation(r_old-previous,oa,ob,old_face,ba,bb,face);
    float h=dot(d,face),h_old=dot(d_old,face);
    bool crossed_margin=((h_old>0&&h<=0)||(h_old<0&&h>=0))&&(!solid||h_old>0)
      &&cloth_crossed_face_margin(r_old,r,oa,ob,oc,ba,bb,bc,THICKNESS);
    if(cloth_proximity_normal(d,d_old,face,solid,crossed_margin,THICKNESS,n)&&dot(d,n)<THICKNESS) {
     attempted+=cloth_register(i,3,uint4(f,body_vertex,0,0),uint4(ids,0),float4(weights,0),float4(n,dot(q,n)+THICKNESS),q-previous);
    }
   }
  }
 }
 return attempted;
}
