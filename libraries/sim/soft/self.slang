static const float CLOTH_REST_SLACK = 1.08;
#ifndef CLOTH_SKIP_REFIT
// Convert a 3x3 rotation matrix (columns c0, c1, c2) to a unit quaternion.
float4 cloth_mat_to_quat(float3 c0,float3 c1,float3 c2) {
 float tr=c0.x+c1.y+c2.z;
 float4 q;
 if(tr>0.) {
  float s=sqrt(max(1e-24,tr+1.))*2.;
  q=float4((c1.z-c2.y)/s,(c2.x-c0.z)/s,(c0.y-c1.x)/s,0.25*s);
 } else if(c0.x>c1.y&&c0.x>c2.z) {
  float s=sqrt(max(1e-24,1.+c0.x-c1.y-c2.z))*2.;
  q=float4(0.25*s,(c0.y+c1.x)/s,(c2.x+c0.z)/s,(c1.z-c2.y)/s);
 } else if(c1.y>c2.z) {
  float s=sqrt(max(1e-24,1.+c1.y-c0.x-c2.z))*2.;
  q=float4((c0.y+c1.x)/s,0.25*s,(c1.z+c2.y)/s,(c2.x-c0.z)/s);
 } else {
  float s=sqrt(max(1e-24,1.+c2.z-c0.x-c1.y))*2.;
  q=float4((c2.x+c0.z)/s,(c1.z+c2.y)/s,0.25*s,(c0.y-c1.x)/s);
 }
 return normalize(q);
}
// Exact geodesic cone merge on S^3 for 3D polar-rotation cones.
// half_angle < 0 marks an empty padding leaf; >= pi/4 marks a wide/invalid cone.
void cloth_merge_cone(float4 q0,float a0,float4 q1,float a1,out float4 q,out float a) {
 if(a0<0.){q=q1;a=a1;return;}
 if(a1<0.){q=q0;a=a0;return;}
 if(a0>=0.785398||a1>=0.785398){q=float4(0,0,0,1);a=4.;return;}
 float d=dot(q0,q1);
 if(d<0.){q1=-q1;d=-d;}
 float beta=acos(clamp(d,0.,1.));
 if(beta+a1<=a0){q=q0;a=a0;return;}
 if(beta+a0<=a1){q=q1;a=a1;return;}
 a=0.5*(beta+a0+a1)+1e-5;
 if(a>=0.785398){q=float4(0,0,0,1);a=4.;return;}
 float shift=0.5*(beta+a1-a0);
 float sin_b=sin(beta);
 if(sin_b<=1e-6) {
  q=normalize(q0+q1);
 } else {
  q=normalize((sin(beta-shift)*q0+sin(shift)*q1)/sin_b);
 }
}
// Exact 2D-to-3D triangle polar decomposition: extracts unit rotation quaternion
// mapping the rest frame to the current frame and the two singular values.
bool cloth_face_polar(float3 ra,float3 rb,float3 rc,float3 pa,float3 pb,float3 pc,
                      out float4 q,out float smin,out float smax) {
 float3 u0=rb-ra,v0=rc-ra;
 float lu0=length(u0);
 float3 n0_raw=cross(u0,v0);
 float ln0=length(n0_raw);
 if(!(lu0>1e-12&&ln0>1e-24)){q=float4(0,0,0,1);smin=0.;smax=1e30;return false;}
 float3 e1=u0/lu0,n0=n0_raw/ln0,e2=cross(n0,e1);
 float v0_1=dot(v0,e1),v0_2=dot(v0,e2);
 if(!(v0_2>1e-12)){q=float4(0,0,0,1);smin=0.;smax=1e30;return false;}
 float3 f1=(pb-pa)/lu0,f2=((pc-pa)-v0_1*f1)/v0_2;
 float m11=length(f1);
 float3 n1_raw=cross(f1,f2);
 float ln1=length(n1_raw);
 if(!(m11>1e-12&&ln1>1e-24)){q=float4(0,0,0,1);smin=0.;smax=1e30;return false;}
 float3 g1=f1/m11,n1=n1_raw/ln1,g2=cross(n1,g1);
 float m12=dot(f2,g1),m22=dot(f2,g2);
 if(!(m22>1e-12)){q=float4(0,0,0,1);smin=0.;smax=1e30;return false;}
 float p_len=sqrt((m11+m22)*(m11+m22)+m12*m12);
 float q_len=sqrt((m11-m22)*(m11-m22)+m12*m12);
 smin=0.5*(p_len-q_len);
 smax=0.5*(p_len+q_len);
 float c_psi=(m11+m22)/p_len,s_psi=-m12/p_len;
 float3 r1=c_psi*g1+s_psi*g2,r2=-s_psi*g1+c_psi*g2;
 float3 c0=r1*e1.x+r2*e2.x+n1*n0.x;
 float3 c1=r1*e1.y+r2*e2.y+n1*n0.y;
 float3 c2=r1*e1.z+r2*e2.z+n1*n0.z;
 q=cloth_mat_to_quat(c0,c1,c2);
 return true;
}
// Four consecutive ordered faces share one BVH leaf. Immutable rest bounds,
// feature ownership masks, rest detour bounds and vertex LCAs live in dedicated
// read-only buffers outside checkpointed state; refit only updates dynamic AABBs,
// rotation cones and strain/motion bounds.
void cloth_self_refit(uint lane) {
 uint leaves=max(1u,SELF_LEAVES);
 for(uint leaf=lane;leaf<leaves;leaf+=64) {
  float3 lo=float3(1e30),hi=float3(-1e30);
  float maxStep2=0.;
  float4 coneQ=float4(0,0,0,1);
  float coneA=-1.,smin=1e30,smax=0.;
  for(uint f=4*leaf;f<min(4*leaf+4,CLOTH_FACES);f++) {
   uint face=self_order_load(f);
   uint3 ids=uint3(triangles_load(3*face),triangles_load(3*face+1),triangles_load(3*face+2));
   float3 pa=snapshot_load(ids.x),pb=snapshot_load(ids.y),pc=snapshot_load(ids.z);
   float3 oa=old_load(ids.x),ob=old_load(ids.y),oc=old_load(ids.z);
   float3 ra=rest_position_load(ids.x),rb=rest_position_load(ids.y),rc=rest_position_load(ids.z);
   maxStep2=max(maxStep2,max(dot(pa-oa,pa-oa),max(dot(pb-ob,pb-ob),dot(pc-oc,pc-oc))));
   lo=min(lo,min(min(pa,oa),min(min(pb,ob),min(pc,oc))));
   hi=max(hi,max(max(pa,oa),max(max(pb,ob),max(pc,oc))));
   float4 fq;float fsmin,fsmax;
   if(cloth_face_polar(ra,rb,rc,pa,pb,pc,fq,fsmin,fsmax)) {
    cloth_merge_cone(coneQ,coneA,fq,0.,coneQ,coneA);
    smin=min(smin,fsmin);smax=max(smax,fsmax);
   } else {
    coneA=4.;smin=0.;smax=1e30;
   }
  }
  uint node=leaves+leaf;
  self_lo_store(node,lo);self_hi_store(node,hi);
  self_cone_store(node,coneQ);
  self_bounds_store(node,float4(maxStep2,coneA,coneA<0.?1e30:smin,smax));
 }
 DeviceMemoryBarrierWithGroupSync();
 for(uint first=leaves/2;first>0;first/=2) {
  for(uint node=first+lane;node<2*first;node+=64) {
   uint left=2*node,right=left+1;
   self_lo_store(node,min(self_lo_load(left),self_lo_load(right)));
   self_hi_store(node,max(self_hi_load(left),self_hi_load(right)));
   float4 bl=self_bounds_load(left),br=self_bounds_load(right);
   float4 q;float a;
   cloth_merge_cone(self_cone_load(left),bl.y,self_cone_load(right),br.y,q,a);
   self_cone_store(node,q);
   self_bounds_store(node,float4(max(bl.x,br.x),a,min(bl.z,br.z),max(bl.w,br.w)));
  }
  DeviceMemoryBarrierWithGroupSync();
 }
}
#endif
#ifndef CLOTH_SKIP_GENERATE
#include "sim/soft/self_geometry.slang"
uint cloth_register_row(uint i,uint kind,uint4 key,uint4 ids,float4 weights,float4 plane,float3 motion,bool unique) {
 float own=(i==ids.x?weights.x:0)+(i==ids.y?weights.y:0)+(i==ids.z?weights.z:0)+(i==ids.w?weights.w:0);
 if(abs(own)<1e-6)return 0;
 uint count=uint(contact_count_load(i));
#ifdef CLOTH_COUNT_ONLY
 contact_count_store(i,min(count,0xfffffffeu)+1u);
#else
 uint first=contact_start_load(i);
 if(!unique)for(uint k=0;k<count;k++) {
  uint slot=first+k;
  if(uint(contact_kind_load(slot))==kind&&all(uint4(contact_key_load(slot))==key))return 1;
 }
 uint slot=first+count;
 contact_key_store(slot,key);contact_ids_store(slot,ids);contact_weights_store(slot,weights);contact_plane_store(slot,plane);
 contact_kind_store(slot,kind);contact_lambda_store(slot,0);
 contact_tangent_lambda_store(slot,float3(0));
#if !defined(CLOTH_IMPORTED) || defined(CLOTH_BODY_ROWS)
 contact_motion_store(slot,motion);
 if(kind!=2u&&kind!=6u)contact_coupled_store(i,uint(contact_coupled_load(i))+1u);
#endif
 contact_count_store(i,count+1u);
#endif
 return 1;
}
uint cloth_register(uint i,uint kind,uint4 key,uint4 ids,float4 weights,float4 plane,float3 motion) {
 return cloth_register_row(i,kind,key,ids,weights,plane,motion,false);
}
#ifndef CLOTH_BODY_ONLY
void cloth_contact_add(uint i,uint kind,uint4 ids,float4 weights,float3 normal,float margin,bool unique) {
 cloth_register_row(i,kind,ids,ids,weights,float4(normal,margin),float3(0),unique);
}
// Rest-close primitives are part of the fabric, not collision partners.
// Test closest rest points (not current barycentrics) so filtering is invariant
// under deformation and agrees for every vertex that gathers the contact. A
// pair of corners within margin is rest-close outright: their distance bounds
// the closest distance from above, also where cloth_closest reduces a thin
// face to its longest edge or cloth_segments measures near-parallel edges from
// an endpoint. The traversal's corner skips (restClose) rely on exactly that.
bool cloth_rest_vertex_face(uint vertex,uint3 face,float margin) {
 float3 bary;
 float3 p=rest_position_load(vertex);
 float3 a=rest_position_load(face.x),b=rest_position_load(face.y),c=rest_position_load(face.z);
 if(any(p+margin<min(a,min(b,c)))||any(p-margin>max(a,max(b,c))))return false;
 if(min(length(p-a),min(length(p-b),length(p-c)))<margin)return true;
 return length(p-cloth_closest(p,a,b,c,bary))<margin;
}
bool cloth_rest_edges(uint4 pair,float margin) {
 float s,t;
 float3 a=rest_position_load(pair.x),b=rest_position_load(pair.y),c=rest_position_load(pair.z),d=rest_position_load(pair.w);
 if(any(max(a,b)+margin<min(c,d))||any(max(c,d)+margin<min(a,b)))return false;
 if(min(min(length(a-c),length(a-d)),min(length(b-c),length(b-d)))<margin)return true;
 cloth_segments(a,b,c,d,margin,s,t);
 return length(lerp(a,b,s)-lerp(c,d,t))<margin;
}
bool cloth_self_boxes(float3 lo,float3 hi,float3 other_lo,float3 other_hi,float margin) {return all(hi+margin>=other_lo)&&all(other_hi+margin>=lo);}
// Whether all of a rest box lies within margin of rest point p. Then every
// face in it is rest-close to p's vertex, and so is every edge of those faces
// to every edge at that vertex, and every vertex of them to every face at
// that vertex: no pair the traversal below could make.
bool cloth_rest_within(float3 p,float3 lo,float3 hi,float margin) {float3 far=max(abs(p-lo),abs(p-hi));return dot(far,far)<margin*margin;}
// Sound Volino-Provot rotation-cone + stretch + rest-detour certificate:
// when true, every pair (x, y) inside `node` with ||x0 - y0|| >= margin * CLOTH_REST_SLACK
// is guaranteed to satisfy ||x1 - y1|| >= margin with no swept plane crossing.
bool cloth_self_subtree_safe(uint node,float margin) {
 float detour=self_rest_detour_load(node);
 if(!(detour>=1.))return false;
 float4 b=self_bounds_load(node);
 if(!(b.x<margin*margin/16.))return false;
 if(!(b.y>=0.&&b.y<0.785398&&b.z>0.&&b.w<1e12))return false;
 float phi=2.*b.y;
 float c_phi=cos(phi);
 float s_min=min(1.,b.z),s_max=max(1.,b.w);
 float lam_sym=s_min-0.5*(s_min+s_max)*(1.-c_phi);
 float eps=2.*s_max*sin(b.y)+max(1.-s_min,s_max-1.);
 float factor=1.+detour*min(0.,lam_sym-1.)-sqrt(max(0.,2.*detour*(detour-1.)))*eps;
 return factor*CLOTH_REST_SLACK>=1.0001;
}
#endif
// Clear this vertex's rows and register its collider contacts. False for
// pinned or non-finite vertices, which take part in no contact.
bool cloth_body_contacts_base(uint i,float thickness,float self_margin,float max_mu,uint component_count,
                              out uint attempted,out bool allow_speculative,out bool crossed_any,
                              out uint initial_face,out float3 push_lo,out float3 push_hi,
                              out float max_partner_step,out bool has_coupled) {
 attempted=0;allow_speculative=false;crossed_any=false;initial_face=0xffffffffu;
 push_lo=float3(0);push_hi=float3(0);max_partner_step=0.;has_coupled=false;
 contact_count_store(i,0);
#if !defined(CLOTH_COUNT_ONLY) && (!defined(CLOTH_IMPORTED) || defined(CLOTH_BODY_ROWS))
 contact_coupled_store(i,0u);
#endif
 if(any((asuint(p_load(i))&uint3(0x7f800000u))==uint3(0x7f800000u)))return false;
 if(mass_load(i)==0)return false;
#ifdef CLOTH_BODY_ROWS
 attempted=cloth_gather_body_rows(i,thickness,self_margin,max_mu,component_count,allow_speculative,crossed_any,initial_face,push_lo,push_hi,max_partner_step,has_coupled);
#endif
 return true;
}
bool cloth_body_contacts(uint i,float thickness,float self_margin,float max_mu,uint component_count) {
 uint attempted,initial_face;bool allow_speculative,crossed_any,has_coupled;
 float3 push_lo,push_hi;float max_partner_step;
 if(!cloth_body_contacts_base(i,thickness,self_margin,max_mu,component_count,attempted,allow_speculative,crossed_any,initial_face,push_lo,push_hi,max_partner_step,has_coupled))return false;
#ifdef CLOTH_BODY_ROWS
 if(allow_speculative&&has_coupled) {
  float pad=max(thickness,max_partner_step);
  float3 p=snapshot_load(i),o=old_load(i);
  cloth_body_speculative_faces(i,min(p,o)+push_lo-float3(pad),max(p,o)+push_hi+float3(pad),crossed_any,initial_face,thickness);
 }
#endif
 return true;
}
#ifndef CLOTH_BODY_ONLY
void cloth_self_generate(uint i,float margin,float separation,float thickness,float self_margin,float max_mu,uint component_count,bool include_self) {
#ifndef CLOTH_COUNT_ONLY
 uint reserved=contact_count_load(i);
#endif
 uint attempted,initial_face;bool allow_speculative,crossed_any,has_coupled;
 float3 push_lo,push_hi;float max_partner_step;
 if(!cloth_body_contacts_base(i,thickness,self_margin,max_mu,component_count,attempted,allow_speculative,crossed_any,initial_face,push_lo,push_hi,max_partner_step,has_coupled))return;
 float3 p=snapshot_load(i);
 if(include_self) {
#ifndef CLOTH_COUNT_ONLY
  // Count includes repeated collider keys, whereas fill stores each once.
  if(reserved==attempted)return;
#endif
  uint leaves=max(1u,SELF_LEAVES);
  uint pruned=0u;
  for(uint u=self_vertex_lca_load(i);u>0u;u>>=1u) {
   if(cloth_self_subtree_safe(u,margin))pruned=u;
  }
  if(pruned!=1u) {
  float rest_margin=margin*CLOTH_REST_SLACK;
  float3 lo=min(p,old_load(i)),hi=max(p,old_load(i)),rest=rest_position_load(i);
  float3 step=p-old_load(i);float maxStep2=dot(step,step);
  for(uint j=neighbour_offsets_load(i);j<neighbour_offsets_load(i+1);j++) {
   uint k=neighbours_load(j);float3 q=snapshot_load(k),old=old_load(k);
   lo=min(lo,min(q,old));hi=max(hi,max(q,old));
   maxStep2=max(maxStep2,dot(q-old,q-old));
  }
  float3 sweptLo=lo,sweptHi=hi;
  lo-=margin;hi+=margin;
  uint stack[32];uint top=1;stack[0]=1;
  while(top>0) {
   uint node=stack[--top];
   if(node==pruned)continue;
   float3 nodeLo=self_lo_load(node),nodeHi=self_hi_load(node);
   if(any(nodeHi<lo)||any(nodeLo>hi))continue;
   // Every gathered edge and incident face lies in the one-ring box.
   // Interior plane crossings can register out to twice the detection radius.
   // Crossing that plane requires relative normal travel at least as large
   // as the current interior gap. Bound each interpolated step by its
   // largest endpoint step, leaving headroom for closest-point roundoff.
   float3 gap=max(float3(0),max(sweptLo-nodeHi,nodeLo-sweptHi));
   float3 scale=max(max(abs(sweptLo),abs(sweptHi)),max(abs(nodeLo),abs(nodeHi)));
   float radius=margin+32.*1.1920929e-7*max(scale.x,max(scale.y,scale.z));
   if(dot(gap,gap)>radius*radius &&
      max(maxStep2,self_bounds_load(node).x)<margin*margin/16.)continue;
   if(cloth_rest_within(rest,self_rest_lo_load(node),self_rest_hi_load(node),rest_margin))continue;
   if(node<leaves){stack[top++]=2*node;stack[top++]=2*node+1;continue;}
   uint first=4*(node-leaves);
   for(uint leaf=first;leaf<min(first+4,CLOTH_FACES);leaf++) {
   uint face=self_order_load(leaf);uint3 ids=uint3(triangles_load(3*face),triangles_load(3*face+1),triangles_load(3*face+2));
   uint mask=self_feature_mask_load(leaf);
   // Every gathered source primitive contains i. A target vertex inside
   // its rest ball cannot contact any incident face, and an edge touching
   // that vertex cannot contact any incident edge. One such vertex also
   // excludes the direct vertex-face pair by itself.
   bool3 restClose;
   for(uint k=0;k<3;k++)
    restClose[k]=length(rest-rest_position_load(ids[k]))<rest_margin;
   if(all(restClose))continue;
   float3 a=snapshot_load(ids.x),b=snapshot_load(ids.y),c=snapshot_load(ids.z),bary;
   float3 glo=min(a,min(b,c)),ghi=max(a,max(b,c));
   float3 oldA=old_load(ids.x),oldB=old_load(ids.y),oldC=old_load(ids.z);
   if(any(max(ghi,max(oldA,max(oldB,oldC)))<lo)||any(min(glo,min(oldA,min(oldB,oldC)))>hi))continue;
   if(!any(restClose)&&!any(ids==uint3(i))&&cloth_self_boxes(p,p,glo,ghi,2*margin)
       &&!cloth_rest_vertex_face(i,ids,rest_margin)) {
    float3 near=cloth_closest(p,a,b,c,bary),delta=p-near;float d;
    float3 old_delta=old_load(i)-bary.x*old_load(ids.x)-bary.y*old_load(ids.y)-bary.z*old_load(ids.z);
    float3 normal=cloth_self_normal(delta,old_delta,cross(b-a,c-a),all(bary>float3(0)),margin,d);
    if(d<margin&&length(delta)<2*margin) {
     uint4 rids=uint4(i,ids);float4 rw=float4(1,-bary);
     cloth_contact_add(i,0,rids,rw,normal,separation,true);
#ifdef CLOTH_BODY_ROWS
     cloth_expand_coupled_reach(i,rids,rw,float4(normal,separation),max_mu,push_lo,push_hi,max_partner_step,has_coupled);
#endif
    }
   }
   // A vertex inside the original swept query is reached through every
   // incident face. Outside it a plane-crossing row may only be visible
   // through one of those faces, so retain the original gather there.
   for(uint k=0;k<3;k++){
    float3 q=snapshot_load(ids[k]);
    if(any(q<lo)||any(q>hi))mask|=1u<<k;
    if(restClose[k])mask&=~((1u<<k)|(8u<<k)|(8u<<((k+2)%3)));
   }
   if((mask&7u)!=0)for(uint j=incident_offsets_load(i);j<incident_offsets_load(i+1);j++) {
    uint f=incidents_load(j);uint3 own=uint3(triangles_load(3*f),triangles_load(3*f+1),triangles_load(3*f+2));
    float3 x=snapshot_load(own.x),y=snapshot_load(own.y),z=snapshot_load(own.z),flo=min(x,min(y,z)),fhi=max(x,max(y,z));
    if(!cloth_self_boxes(flo,fhi,glo,ghi,2*margin))continue;
    for(uint k=0;k<3;k++) {
     uint v=ids[k];if((mask&(1u<<k))==0||any(own==uint3(v)))continue;float3 q=snapshot_load(v),weights;if(!cloth_self_boxes(q,q,flo,fhi,2*margin))continue;
     if(cloth_rest_vertex_face(v,own,rest_margin))continue;
     float3 r=cloth_closest(q,x,y,z,weights),diff=q-r;
     float3 old_diff=old_load(v)-weights.x*old_load(own.x)-weights.y*old_load(own.y)-weights.z*old_load(own.z);
     float distance;float3 normal=cloth_self_normal(diff,old_diff,cross(y-x,z-x),all(weights>float3(0)),margin,distance);
     if(distance<margin&&length(diff)<2*margin) {
      uint4 rids=uint4(v,own);float4 rw=float4(1,-weights);
      cloth_contact_add(i,0,rids,rw,normal,separation,all(q>=lo)&&all(q<=hi));
#ifdef CLOTH_BODY_ROWS
      cloth_expand_coupled_reach(i,rids,rw,float4(normal,separation),max_mu,push_lo,push_hi,max_partner_step,has_coupled);
#endif
     }
    }
   }
   if((mask&56u)!=0)for(uint j=neighbour_offsets_load(i);j<neighbour_offsets_load(i+1);j++) {
    uint other=neighbours_load(j);float3 q=snapshot_load(other);
    for(uint k=0;k<3;k++) {
     if((mask&(8u<<k))==0)continue;
     uint u=ids[k],v=ids[(k+1)%3];if(i==u||i==v||other==u||other==v)continue;
     if(!cloth_self_boxes(min(p,q),max(p,q),min(snapshot_load(u),snapshot_load(v)),max(snapshot_load(u),snapshot_load(v)),margin))continue;
     uint4 pair=uint4(min(i,other),max(i,other),min(u,v),max(u,v));
     if(pair.x>pair.z||(pair.x==pair.z&&pair.y>pair.w))pair=pair.zwxy;
     if(cloth_rest_edges(pair,rest_margin))continue;
     float s,t;cloth_segments(snapshot_load(pair.x),snapshot_load(pair.y),snapshot_load(pair.z),snapshot_load(pair.w),margin,s,t);
     float3 diff=lerp(snapshot_load(pair.x),snapshot_load(pair.y),s)-lerp(snapshot_load(pair.z),snapshot_load(pair.w),t);float distance=length(diff);
     if(distance>=margin)continue;
     float3 old_diff=lerp(old_load(pair.x),old_load(pair.y),s)-lerp(old_load(pair.z),old_load(pair.w),t);
     float3 n=distance>1e-6*(margin/6)?diff/distance:cloth_unit(old_diff);
     if(dot(diff,old_diff)<0){n=cloth_unit(old_diff);distance=dot(diff,n);}
     float4 rw=float4(1-s,s,-(1-t),-t);
     cloth_contact_add(i,1,pair,rw,n,separation,true);
#ifdef CLOTH_BODY_ROWS
     cloth_expand_coupled_reach(i,pair,rw,float4(n,separation),max_mu,push_lo,push_hi,max_partner_step,has_coupled);
#endif
    }
   }
   }
  }
 }
 }
#ifdef CLOTH_BODY_ROWS
 if(allow_speculative&&has_coupled) {
  float pad=max(thickness,max_partner_step);
  cloth_body_speculative_faces(i,min(p,old_load(i))+push_lo-float3(pad),max(p,old_load(i))+push_hi+float3(pad),crossed_any,initial_face,thickness);
 }
#endif
}
void cloth_self_generate(uint i,float margin,float separation,float thickness,float self_margin,float max_mu,uint component_count) {
 cloth_self_generate(i,margin,separation,thickness,self_margin,max_mu,component_count,true);
}
void cloth_self_generate(uint i,float margin,float separation) {
 cloth_self_generate(i,margin,separation,0.,0.,0.6,0u,true);
}
#endif
#ifndef CLOTH_IMPORTED
bool cloth_body_contacts(uint i) {
#ifdef CLOTH_BODY_ROWS
 return cloth_body_contacts(i,THICKNESS,SELF_MARGIN,0.6,0u);
#else
 return cloth_body_contacts(i,0.,0.,0.6,0u);
#endif
}
#ifndef CLOTH_BODY_ONLY
void cloth_self_generate(uint i) {
#ifdef CLOTH_BODY_ROWS
 cloth_self_generate(i,2*SELF_MARGIN,2*SELF_MARGIN,THICKNESS,SELF_MARGIN,0.6,0u);
#else
 cloth_self_generate(i,2*SELF_MARGIN,2*SELF_MARGIN,0.,SELF_MARGIN,0.6,0u);
#endif
}
#endif
#endif
#endif
#ifndef CLOTH_SKIP_SOLVE
static const uint CLOTH_MAX_ACTIVE_BODY=8u;
static const uint CLOTH_MAX_BODY_ROUNDS=32u;
bool cloth_plane_less(float4 a,float4 b) {
 if(a.x!=b.x)return a.x<b.x;
 if(a.y!=b.y)return a.y<b.y;
 if(a.z!=b.z)return a.z<b.z;
 return a.w<b.w;
}
uint cloth_find_body_slot(uint active_count,float3 delta,float4 active_planes[CLOTH_MAX_ACTIVE_BODY],
                          float active_lam[CLOTH_MAX_ACTIVE_BODY],float3 active_tlam[CLOTH_MAX_ACTIVE_BODY]) {
 if(active_count<CLOTH_MAX_ACTIVE_BODY)return active_count;
 uint dst=CLOTH_MAX_ACTIVE_BODY;
 float best_slack=-1e38;
 for(uint a=0;a<CLOTH_MAX_ACTIVE_BODY;a++) {
  if(active_lam[a]<=0.&&all(active_tlam[a]==float3(0))) {
   float slack=dot(delta,active_planes[a].xyz)-active_planes[a].w;
   if(dst==CLOTH_MAX_ACTIVE_BODY||slack>best_slack||
      (slack==best_slack&&cloth_plane_less(active_planes[a],active_planes[dst]))) {
    dst=a;best_slack=slack;
   }
  }
 }
 return dst;
}
void cloth_solve_normal_qp_2(float c,float r0,float r1,out float s0,out float s1) {
 if(r0<=0.&&r1<=0.){s0=0.;s1=0.;return;}
 if(r0>0.&&r1-c*r0<=0.){s0=r0;s1=0.;return;}
 if(r1>0.&&r0-c*r1<=0.){s0=0.;s1=r1;return;}
 float det=1.-c*c;
 if(det>1e-8){s0=max(0.,(r0-c*r1)/det);s1=max(0.,(r1-c*r0)/det);return;}
 if(c>=0.){if(r0>=r1){s0=max(0.,r0);s1=0.;}else{s0=0.;s1=max(0.,r1);}}
 else {if(r0>=r1){s0=max(0.,0.5*(r0-r1));s1=0.;}else{s0=0.;s1=max(0.,0.5*(r1-r0));}}
}
bool cloth_solve_normal_qp_3(float3 n0,float3 n1,float3 n2,float3 r,float tol,out float3 s) {
 s=float3(0);
 if(all(r<=float3(tol)))return true;
 float c01=dot(n0,n1),c02=dot(n0,n2),c12=dot(n1,n2);
 // 1-plane subsets
 if(r.x>0.&&r.y-c01*r.x<=tol&&r.z-c02*r.x<=tol){s=float3(r.x,0.,0.);return true;}
 if(r.y>0.&&r.x-c01*r.y<=tol&&r.z-c12*r.y<=tol){s=float3(0.,r.y,0.);return true;}
 if(r.z>0.&&r.x-c02*r.z<=tol&&r.y-c12*r.z<=tol){s=float3(0.,0.,r.z);return true;}
 // 2-plane subsets
 float3 c01v=cross(n0,n1);float d01=dot(c01v,c01v);
 if(d01>1e-8) {
  float a=(r.x-c01*r.y)/d01,b=(r.y-c01*r.x)/d01;
  if(a>=0.&&b>=0.&&r.z-(c02*a+c12*b)<=tol){s=float3(a,b,0.);return true;}
 }
 float3 c02v=cross(n0,n2);float d02=dot(c02v,c02v);
 if(d02>1e-8) {
  float a=(r.x-c02*r.z)/d02,b=(r.z-c02*r.x)/d02;
  if(a>=0.&&b>=0.&&r.y-(c01*a+c12*b)<=tol){s=float3(a,0.,b);return true;}
 }
 float3 c12v=cross(n1,n2);float d12=dot(c12v,c12v);
 if(d12>1e-8) {
  float a=(r.y-c12*r.z)/d12,b=(r.z-c12*r.y)/d12;
  if(a>=0.&&b>=0.&&r.x-(c01*a+c02*b)<=tol){s=float3(0.,a,b);return true;}
 }
 // 3-plane subset: solve N^T x = r and N s = x via cross products.
 float3 v0=c12v,v1=-c02v,v2=c01v;
 float det_n=dot(n0,v0);
 if(abs(det_n)>1e-5) {
  float3 x=(r.x*v0+r.y*v1+r.z*v2)/det_n;
  float3 cand=float3(dot(x,v0),dot(x,v1),dot(x,v2))/det_n;
  if(all(cand>=float3(-tol))) {
   s=max(float3(0),cand);
   float3 sum3=s.x*n0+s.y*n1+s.z*n2;
   if(all(r-float3(dot(n0,sum3),dot(n1,sum3),dot(n2,sum3))<=float3(tol)))return true;
  }
 }
 return false;
}
[noinline]
void cloth_solve_normal_qp(uint count,float3 normals[CLOTH_MAX_ACTIVE_BODY],float rhs[CLOTH_MAX_ACTIVE_BODY],
                           float tol,out float s[CLOTH_MAX_ACTIVE_BODY]) {
 for(uint k=0;k<CLOTH_MAX_ACTIVE_BODY;k++)s[k]=0.;
 if(count==0)return;
 if(count==1){s[0]=max(0.,rhs[0]);return;}
 // Active-set projection onto up to 3 linearly independent planes (one shot
 // for count == 2 or count == 3, with exact 3-of-4 exchanges for count > 3 so
 // every feasible working set finishes with <= 3 active planes), followed by
 // PGS fallback for infeasible/pinched configurations.
 uint ws[3]={0,1,2};uint wn=count<=3?count:0;
 float3 sum_s=float3(0);
 uint max_steps=count<=3?1u:24u;
 for(uint step=0;step<max_steps;step++) {
  if(count>3) {
   float worst=tol;uint pick=count;
   for(uint a=0;a<count;a++) {
    float viol=rhs[a]-dot(normals[a],sum_s);
    if(viol>worst){worst=viol;pick=a;}
   }
   if(pick==count)return;
   uint kept=0;bool present=false;
   for(uint j=0;j<wn;j++) {
    if(ws[j]==pick)present=true;
    if(s[ws[j]]>0.)ws[kept++]=ws[j];
   }
   wn=kept;
   if(present)break;
   if(wn==3) {
    bool found=false;
    float best_norm2=1e38;
    uint best_ws[3]={0,0,0};
    float3 best_s3=float3(0),best_sum=float3(0);
    for(uint t=0;t<3;t++) {
     uint i0=t==0?ws[1]:ws[0];
     uint i1=t==2?ws[1]:ws[2];
     uint omit=ws[t];
     float3 cand_s3;
     if(!cloth_solve_normal_qp_3(normals[i0],normals[i1],normals[pick],
                                 float3(rhs[i0],rhs[i1],rhs[pick]),tol,cand_s3))continue;
     float3 cand_sum=cand_s3.x*normals[i0]+cand_s3.y*normals[i1]+cand_s3.z*normals[pick];
     if(rhs[omit]-dot(normals[omit],cand_sum)>tol)continue;
     float n2=dot(cand_sum,cand_sum);
     if(!found||n2<best_norm2) {
      found=true;best_norm2=n2;
      best_ws[0]=i0;best_ws[1]=i1;best_ws[2]=pick;
      best_s3=cand_s3;best_sum=cand_sum;
     }
    }
    if(!found)break;
    for(uint a=0;a<count;a++)s[a]=0.;
    ws[0]=best_ws[0];ws[1]=best_ws[1];ws[2]=best_ws[2];
    s[ws[0]]=best_s3.x;s[ws[1]]=best_s3.y;s[ws[2]]=best_s3.z;
    sum_s=best_sum;
    continue;
   }
   ws[wn++]=pick;
  }
  for(uint a=0;a<count;a++)s[a]=0.;
  bool ok=true;
  if(wn==1) {
   s[ws[0]]=max(0.,rhs[ws[0]]);
  } else if(wn==2) {
   cloth_solve_normal_qp_2(dot(normals[ws[0]],normals[ws[1]]),rhs[ws[0]],rhs[ws[1]],s[ws[0]],s[ws[1]]);
   if(count>2) {
    float3 sum2=s[ws[0]]*normals[ws[0]]+s[ws[1]]*normals[ws[1]];
    if(rhs[ws[0]]-dot(normals[ws[0]],sum2)>tol||rhs[ws[1]]-dot(normals[ws[1]],sum2)>tol)ok=false;
   }
  } else {
   float3 s3;
   ok=cloth_solve_normal_qp_3(normals[ws[0]],normals[ws[1]],normals[ws[2]],
                              float3(rhs[ws[0]],rhs[ws[1]],rhs[ws[2]]),tol,s3);
   if(ok){s[ws[0]]=s3.x;s[ws[1]]=s3.y;s[ws[2]]=s3.z;}
  }
  if(ok&&count<=3)return;
  if(!ok)break;
  sum_s=float3(0);
  for(uint j=0;j<wn;j++)sum_s+=s[ws[j]]*normals[ws[j]];
 }
 sum_s=float3(0);
 for(uint a=0;a<count;a++)sum_s+=s[a]*normals[a];
 for(uint sweep=0;sweep<16;sweep++) {
  for(uint a=0;a<count;a++) {
   float viol=rhs[a]-dot(normals[a],sum_s);
   float ns=max(0.,s[a]+viol);
   if(ns!=s[a]){sum_s+=(ns-s[a])*normals[a];s[a]=ns;}
  }
  sum_s=float3(0);
  for(uint a=0;a<count;a++)sum_s+=s[a]*normals[a];
  float worst=0.;
  for(uint a=0;a<count;a++) {
   float viol=rhs[a]-dot(normals[a],sum_s);
   worst=max(worst,abs(max(-s[a],viol)));
  }
  if(worst<=tol)break;
 }
}
#ifdef CLOTH_BODY_ROWS
bool cloth_body_face_is_stored(uint start,uint body_first,uint body_last,uint f) {
 for(uint m=body_first;m<=body_last;m++) {
  uint slot=start+m;
  uint kind=uint(contact_kind_load(slot));
  if((kind==2u||kind==6u)&&uint(contact_key_load(slot).y)==f)return true;
 }
 return false;
}
// Single-traversal fallback BVH query used only when a multi-hop coupled
// correction moves delta outside the vertex's certified safe box. Skips faces
// already stored in vertex i's rows, certifies separating slabs for rejected
// subtrees and 3D SAT separation for non-overlapping leaves, and prefers the
// earliest before->delta crossing, then p->delta crossing, then nearest
// front-side finite face within THICKNESS of delta.
[noinline]
uint cloth_body_fallback_face(uint start,uint body_first,uint body_last,
                              float3 before,float3 p,float3 delta,float thickness,
                              out float4 plane,out float3 motion,
                              out float3 empty_lo,out float3 empty_hi,
                              out uint extra_faces[CLOTH_FALLBACK_PROMO_SLOTS],
                              out uint extra_count,out uint unaccounted) {
 empty_lo=float3(-3.402823e38);empty_hi=float3(3.402823e38);
 plane=float4(0);motion=float3(0);
 extra_count=0;unaccounted=0;
 for(uint e=0;e<CLOTH_FALLBACK_PROMO_SLOTS;e++)extra_faces[e]=BODY_TRIANGLES;
 float face_epsilon=2.5e-5*thickness;
 float3 lo=min(before,min(p,delta))-thickness,hi=max(before,max(p,delta))+thickness;
 float3 seg2_lo=min(p,delta)-thickness,seg2_hi=max(p,delta)+thickness;
 uint hit1=BODY_TRIANGLES,hit2=BODY_TRIANGLES,hit3=BODY_TRIANGLES;
 float t1=2.,t2=2.,d3=thickness*thickness;
 float side1=1.,side2=1.,side3=1.;
 float3 w1=float3(0),w2=float3(0),w3=float3(0);
 uint stack[32];uint top=1;stack[0]=1;
 while(top>0) {
  uint node=stack[--top];
  float3 nlo=body_lo_load(node),nhi=body_hi_load(node);
  float3 low_gap=lo-nhi,high_gap=nlo-hi,gap=max(low_gap,high_gap);
  uint axis=gap.x>=gap.y&&gap.x>=gap.z?0:(gap.y>=gap.z?1:2);
  if(gap[axis]>0) {
   if(low_gap[axis]>high_gap[axis])empty_lo[axis]=max(empty_lo[axis],nhi[axis]+thickness);
   else empty_hi[axis]=min(empty_hi[axis],nlo[axis]-thickness);
   continue;
  }
  if(node<BODY_LEAVES){stack[top++]=2*node;stack[top++]=2*node+1;continue;}
  uint f=node-BODY_LEAVES;if(f>=BODY_TRIANGLES)continue;
  if(cloth_body_face_is_stored(start,body_first,body_last,f))continue;
  float3 a=body_a_load(f),b=body_b_load(f),c=body_c_load(f);
  float3 oa=body_old_a_load(f),ob=body_old_b_load(f),oc=body_old_c_load(f);
  if(cloth_separate_triangle_box(lo,hi,a,b,c,oa,ob,oc,thickness,empty_lo,empty_hi))continue;
  unaccounted++;
  if(extra_count<CLOTH_FALLBACK_PROMO_SLOTS)extra_faces[extra_count++]=f;
  bool sheet=cloth_body_component(f)==0;
  float t,s;float3 w,n;
  if(cloth_moving_face_crossing(before,delta,oa,ob,oc,a,b,c,sheet,t,w,n,s)) {
   if(t<t1||(t==t1&&f<hit1)){t1=t;hit1=f;w1=w;side1=s;}
  } else if(hit1==BODY_TRIANGLES&&!any(nhi<seg2_lo)&&!any(nlo>seg2_hi)
            &&cloth_static_face_crossing(p,delta,a,b,c,sheet,thickness,t,w,n,s)) {
   if(t<t2||(t==t2&&f<hit2)){t2=t;hit2=f;w2=w;side2=s;}
  }
  if(hit1==BODY_TRIANGLES&&hit2==BODY_TRIANGLES&&cloth_box_distance(delta,nlo,nhi)<=d3) {
   float3 normal=cloth_unit(cross(b-a,c-a));
   float sd=dot(delta-a,normal),ss=1.;
   if(sheet) {
    float p_sd=dot(p-a,normal);
    float old_sd=dot(before-oa,cloth_unit(cross(ob-oa,oc-oa)));
    float ref_sd=abs(p_sd)>face_epsilon?p_sd:(abs(old_sd)>face_epsilon?old_sd:sd);
    ss=ref_sd>=0.?1.:-1.;
    normal*=ss;sd*=ss;
   }
   if(sd>=-face_epsilon&&sd<thickness) {
    float3 projected=delta-sd*normal,cw;
    float3 closest=cloth_closest(projected,a,b,c,cw);
    if(cloth_face_region(cw,projected,closest,thickness)) {
     float d2=sd*sd;
     if(d2<d3||(d2==d3&&f<hit3)){d3=d2;hit3=f;w3=cw;side3=ss;}
    }
   }
  }
 }
 uint hit=hit1<BODY_TRIANGLES?hit1:(hit2<BODY_TRIANGLES?hit2:hit3);
 if(hit<BODY_TRIANGLES) {
  float3 w=hit1<BODY_TRIANGLES?w1:(hit2<BODY_TRIANGLES?w2:w3);
  float side=hit1<BODY_TRIANGLES?side1:(hit2<BODY_TRIANGLES?side2:side3);
  float3 a=body_a_load(hit),b=body_b_load(hit),c=body_c_load(hit);
  float3 normal=side*cloth_unit(cross(b-a,c-a));
  if(dot(delta-a,normal)<thickness) {
   float3 near=w.x*a+w.y*b+w.z*c;
   float3 prev=w.x*body_old_a_load(hit)+w.y*body_old_b_load(hit)+w.z*body_old_c_load(hit);
   plane=float4(normal,dot(a,normal)+thickness);
   motion=near-prev;
   return hit;
  }
 }
 return BODY_TRIANGLES;
}
// Search for an unstored coplanar face supporting delta when sliding across a
// coplanar seam outside the certified safe box.
[noinline]
uint cloth_body_find_coplanar_witness(float3 before,float3 p,float3 delta,float4 plane,float thickness) {
 float3 lo=min(before,min(p,delta))-thickness,hi=max(before,max(p,delta))+thickness;
 uint stack[32];uint top=1;stack[0]=1;
 while(top>0) {
  uint node=stack[--top];
  if(any(body_hi_load(node)<lo)||any(body_lo_load(node)>hi))continue;
  if(node<BODY_LEAVES){stack[top++]=2*node;stack[top++]=2*node+1;continue;}
  uint f=node-BODY_LEAVES;if(f>=BODY_TRIANGLES)continue;
  float3 a=body_a_load(f),b=body_b_load(f),c=body_c_load(f);
  float3 normal=cloth_unit(cross(b-a,c-a));
  if(cloth_body_component(f)==0&&dot(normal,plane.xyz)<0)normal=-normal;
  float4 fp=float4(normal,dot(a,normal)+thickness);
  if(cloth_same_support_plane(fp,plane,thickness)&&cloth_body_face_supports(before,p,delta,f,plane,thickness))return f;
 }
 return BODY_TRIANGLES;
}
#endif
float3 cloth_coulomb_clamp(float3 target,float normal_impulse,float static_mu,float dynamic_mu) {
 float magnitude=cloth_vec_length(target);
 if(magnitude<=0.)return target;
 if(normal_impulse<=0.)return float3(0);
 float ratio=magnitude/normal_impulse;
 if(ratio>static_mu)target*=min(1.,dynamic_mu/ratio);
 return target;
}
void cloth_contacts_jacobi(uint i,float thickness,float static_mu,float dynamic_mu) {
  float3 correction=0;
  uint count=uint(contact_count_load(i));
  if(count==0)return;
  uint start=contact_start_load(i);
  uint own_coupled=uint(contact_coupled_load(i));
  uint body_first=own_coupled==0?0u:count,body_last=own_coupled==0?count-1u:0u;
  if(own_coupled>0) {
   bool has_body=own_coupled<count;
   for(uint k=0;k<count;k++) {
    uint slot=start+k;
    if(has_body) {
     uint kind=uint(contact_kind_load(slot));
     if(kind==2u||kind==6u){body_first=min(body_first,k);body_last=k;continue;}
    }
    uint4 ids=uint4(contact_ids_load(slot));float4 w=contact_weights_load(slot),plane=contact_plane_load(slot);
    float4 mass=float4(mass_load(ids.x),mass_load(ids.y),mass_load(ids.z),mass_load(ids.w));float den=dot(mass,w*w);if(den<=0)continue;
    float3 delta=w.x*p_load(ids.x)+w.y*p_load(ids.y)+w.z*p_load(ids.z)+w.w*p_load(ids.w);
    float C=dot(delta,plane.xyz)-plane.w,old=contact_lambda_load(slot),dl=max(-old,-C/den),next=old+dl;
    // Use one relaxation factor for all particles in the constraint so the
    // local lambda copies agree and equal-and-opposite impulses stay balanced.
    // Read each vertex's precomputed coupled degree in O(1) so single-vertex
    // body-face rows (kinds 2 and 6) cannot make coupled relaxation depend on
    // collider triangulation and Jacobi never rescans neighbor row lists.
    float degree=max(1.,float(own_coupled));
    for(uint j=0;j<4;j++)if(abs(w[j])>1e-6&&mass[j]>0&&ids[j]!=i) {
     degree=max(degree,float(contact_coupled_load(ids[j])));
    }
    dl/=degree;next=old+dl;
    contact_lambda_store(slot,next);float3 impulse=dl*plane.xyz;
    // Coulomb friction on the relative tangential travel of the contact
    // coordinate this tick, for collider and self rows alike. Self rows have
    // zero motion and weights summing to zero, so the impulse is equal and
    // opposite on the two layers. Without it stacked cloth never comes to rest.
    {
     float3 previous=contact_tangent_lambda_load(slot);
     float3 before=w.x*old_load(ids.x)+w.y*old_load(ids.y)+w.z*old_load(ids.z)+w.w*old_load(ids.w);
     float3 travel=delta-before-contact_motion_load(slot);travel-=dot(travel,plane.xyz)*plane.xyz;
     float3 target=cloth_coulomb_clamp(previous-travel/(den*degree),next,static_mu,dynamic_mu);
     contact_tangent_lambda_store(slot,target);impulse+=target-previous;
    }
    for(uint j=0;j<4;j++)if(ids[j]==i)correction+=mass[j]*w[j]*impulse;
   }
  }
  // Project single-vertex body-face rows (kinds 2 and 6) after coupled rows
  // with full weight so a coupled push cannot carry vertex i through a collider
  // face and Coulomb friction receives the full normal impulse. When multiple
  // non-coplanar body faces are active, solve them together so one plane's
  // normal or friction impulse cannot push vertex i through another.
  if(body_first<=body_last) {
   float mass=mass_load(i);
   if(mass>0) {
    float3 p=p_load(i),before=old_load(i),coupled_correction=correction;
    float3 x_base=p+coupled_correction;
    bool has_coupled_push=any(coupled_correction!=float3(0));
    uint cert_slot=0xffffffffu;
    uint active_slots[CLOTH_MAX_ACTIVE_BODY];
    float4 active_planes[CLOTH_MAX_ACTIVE_BODY];
    float3 active_motions[CLOTH_MAX_ACTIVE_BODY];
    float active_lam0[CLOTH_MAX_ACTIVE_BODY];
    float3 active_tlam0[CLOTH_MAX_ACTIVE_BODY];
    float active_lam[CLOTH_MAX_ACTIVE_BODY];
    float3 active_tlam[CLOTH_MAX_ACTIVE_BODY];
    uint active_faces[CLOTH_MAX_ACTIVE_BODY];
    uint active_count=0;
    float3 overflow_shift=float3(0);
    for(uint k=body_first;k<=body_last;k++) {
     uint slot=start+k;
     uint kind=uint(contact_kind_load(slot));
     if(kind!=2u&&kind!=6u)continue;
#ifdef CLOTH_BODY_ROWS
     uint f=uint(contact_key_load(slot).y);
     if(kind==6u) {
      if(f==BODY_TRIANGLES){cert_slot=slot;continue;}
      if(f>BODY_TRIANGLES)continue;
     }
#else
     uint f=0u;
#endif
     float old=contact_lambda_load(slot);
     float3 old_t=contact_tangent_lambda_load(slot);
     bool warm=old>0.||any(old_t!=float3(0));
     // Pre-load only warm-started rows when multiple candidates exist so unwarmed
     // rows cannot crowd out warm multipliers and always enter in worst-violation order.
     if(!warm&&(kind==6u||body_first<body_last))continue;
     float4 plane=contact_plane_load(slot);
     bool redundant=false;
#ifdef CLOTH_BODY_ROWS
     for(uint a=0;a<active_count;a++) {
      if(cloth_same_support_plane(active_planes[a],plane,thickness)){redundant=true;break;}
     }
#endif
     if(redundant) {
      if(warm){contact_lambda_store(slot,0.);contact_tangent_lambda_store(slot,float3(0));}
      continue;
     }
     if(active_count<CLOTH_MAX_ACTIVE_BODY) {
      active_slots[active_count]=slot;
      active_planes[active_count]=plane;
      active_motions[active_count]=contact_motion_load(slot);
      active_lam0[active_count]=old;
      active_tlam0[active_count]=old_t;
      active_lam[active_count]=old;
      active_tlam[active_count]=old_t;
      active_faces[active_count]=f;
      active_count++;
     } else if(warm) {
      contact_lambda_store(slot,0.);
      contact_tangent_lambda_store(slot,float3(0));
      bool supported=true;
#ifdef CLOTH_BODY_ROWS
      if(has_coupled_push)supported=cloth_body_face_supports(before,p,x_base,f,plane,thickness);
#endif
      if(supported)overflow_shift-=(mass*old)*plane.xyz+(mass*old_t);
     }
    }
#ifdef CLOTH_BODY_ROWS
    // Revalidate finite support for existing active rows when a coupled push
    // moved vertex i, preserving continuity across coplanar interior seams
    // (including across seams outside the certified safe box).
    if(has_coupled_push&&active_count>0) {
     float3 safe_lo=float3(1.),safe_hi=float3(-1.);
     if(cert_slot!=0xffffffffu) {
      safe_lo=contact_plane_load(cert_slot).xyz;
      safe_hi=contact_motion_load(cert_slot);
     }
     bool outside_safe=cert_slot!=0xffffffffu&&
       (any(min(before,min(p,x_base))<=safe_lo)||any(max(before,max(p,x_base))>=safe_hi));
     uint kept=0;
     for(uint a=0;a<active_count;a++) {
      uint f=active_faces[a];
      float4 plane=active_planes[a];
      bool supported=false;
      for(uint m=body_first;m<=body_last;m++) {
       uint other=start+m;
       uint okind=uint(contact_kind_load(other));
       if(okind!=2u&&okind!=6u)continue;
       uint tf=uint(contact_key_load(other).y);
       if(tf>=BODY_TRIANGLES)continue;
       if(other!=active_slots[a]&&!cloth_same_support_plane(contact_plane_load(other),plane,thickness))continue;
       if(cloth_body_face_supports(before,p,x_base,tf,plane,thickness)){supported=true;break;}
      }
      if(!supported&&outside_safe) {
       uint wf=cloth_body_find_coplanar_witness(before,p,x_base,plane,thickness);
       if(wf<BODY_TRIANGLES) {
        supported=true;
        // Cache the discovered coplanar witness if an unused promotion slot exists.
        if(!cloth_body_face_is_stored(start,body_first,body_last,wf)) {
         for(uint m=body_first;m<=body_last;m++) {
          uint pslot=start+m;
          if(uint(contact_kind_load(pslot))==6u&&uint(contact_key_load(pslot).y)>BODY_TRIANGLES) {
           float4 wp;float3 wm;
           if(cloth_body_cached_plane(wf,before,p,thickness,wp,wm)) {
#ifdef CLOTH_IMPORTED
            contact_key_store(pslot,uint4(i,wf,0u,1u));
#else
            contact_key_store(pslot,float4(i,wf,0,1));
#endif
            contact_plane_store(pslot,wp);
            contact_motion_store(pslot,wm);
            contact_lambda_store(pslot,0.);
            contact_tangent_lambda_store(pslot,float3(0));
           }
           break;
          }
         }
        }
       }
      }
      if(!supported) {
       contact_lambda_store(active_slots[a],0.);
       contact_tangent_lambda_store(active_slots[a],float3(0));
       continue;
      }
      if(kept!=a) {
       active_slots[kept]=active_slots[a];
       active_planes[kept]=active_planes[a];
       active_motions[kept]=active_motions[a];
       active_lam0[kept]=active_lam0[a];
       active_tlam0[kept]=active_tlam0[a];
       active_lam[kept]=active_lam[a];
       active_tlam[kept]=active_tlam[a];
       active_faces[kept]=active_faces[a];
      }
      kept++;
     }
     active_count=kept;
    }
#endif
    // Fix the unconstrained start-of-iteration body-contact baseline once after
    // revalidation so evicting an inactive row from the bounded working set
    // cleanly releases its prior impulse without double-subtracting on re-entry.
    float3 base_shift=overflow_shift;
    for(uint a=0;a<active_count;a++) {
     base_shift-=(mass*active_lam0[a])*active_planes[a].xyz+(mass*active_tlam0[a]);
    }
    float3 x_unconstrained=x_base+base_shift;
    for(uint round=0;round<CLOTH_MAX_BODY_ROUNDS;round++) {
     float solve_r_mag=0.;
     // Solve all currently active body-face planes together from the fixed
     // start-of-iteration baseline (x_unconstrained, active_tlam0).
     if(active_count==0) {
      correction=coupled_correction+base_shift;
     } else if(active_count==1) {
      float4 plane=active_planes[0];
      float rhs0=plane.w-dot(x_unconstrained,plane.xyz);
      float s_new=max(0.,rhs0);
      float3 x_n=x_unconstrained+s_new*plane.xyz;
      float3 travel=x_n-before-active_motions[0];travel-=dot(travel,plane.xyz)*plane.xyz;
      float3 u_new=cloth_coulomb_clamp(-travel,s_new,static_mu,dynamic_mu);
      active_lam[0]=s_new/mass;
      active_tlam[0]=u_new/mass;
      correction=coupled_correction+base_shift+s_new*plane.xyz+u_new;
      solve_r_mag=max(abs(plane.w),abs(rhs0));
     } else {
      // Canonicalize working-set order by plane geometry so normal QP +
      // Gauss-Seidel friction are invariant to candidate gather order.
      for(uint a=1;a<active_count;a++) {
       uint slot_k=active_slots[a];float4 plane_k=active_planes[a];float3 mot_k=active_motions[a];
       float3 tlam0_k=active_tlam0[a];float lam_k=active_lam[a];float3 tlam_k=active_tlam[a];uint face_k=active_faces[a];
       uint pos=a;
       while(pos>0&&cloth_plane_less(plane_k,active_planes[pos-1])) {
        active_slots[pos]=active_slots[pos-1];
        active_planes[pos]=active_planes[pos-1];
        active_motions[pos]=active_motions[pos-1];
        active_tlam0[pos]=active_tlam0[pos-1];
        active_lam[pos]=active_lam[pos-1];
        active_tlam[pos]=active_tlam[pos-1];
        active_faces[pos]=active_faces[pos-1];
        pos--;
       }
       if(pos!=a) {
        active_slots[pos]=slot_k;active_planes[pos]=plane_k;active_motions[pos]=mot_k;
        active_tlam0[pos]=tlam0_k;active_lam[pos]=lam_k;active_tlam[pos]=tlam_k;active_faces[pos]=face_k;
       }
      }
      float3 normals[CLOTH_MAX_ACTIVE_BODY];
      float s[CLOTH_MAX_ACTIVE_BODY],rhs[CLOTH_MAX_ACTIVE_BODY];
      float3 u[CLOTH_MAX_ACTIVE_BODY];
      float scale_mag=0.;
      for(uint a=0;a<active_count;a++) {
       normals[a]=active_planes[a].xyz;
       s[a]=0.;
       u[a]=mass*active_tlam0[a];
       scale_mag=max(scale_mag,abs(active_planes[a].w));
      }
      // Solve normal QP + Coulomb friction, then enforce joint non-penetration
      // and Coulomb cone feasibility in one compact loop.
      bool friction_done=false;
      for(uint step=0;step<8;step++) {
       float3 x_free=x_unconstrained;
       for(uint a=0;a<active_count;a++)x_free+=u[a];
       float r_mag=scale_mag;
       for(uint a=0;a<active_count;a++) {
        rhs[a]=active_planes[a].w-dot(normals[a],x_free);
        r_mag=max(r_mag,abs(rhs[a]));
       }
       solve_r_mag=r_mag;
#ifdef CLOTH_BODY_ROWS
       float tol=max(1e-5*thickness,32.*1.1920929e-7*r_mag);
#else
       float tol=32.*1.1920929e-7*max(r_mag,1e-30);
#endif
       cloth_solve_normal_qp(active_count,normals,rhs,tol,s);
       float3 x=x_free;
       for(uint a=0;a<active_count;a++)x+=s[a]*normals[a];
       if(!friction_done&&step<3) {
        float max_du=0.;
        for(uint a=0;a<active_count;a++) {
         float3 travel=x-before-active_motions[a];
         travel-=dot(travel,normals[a])*normals[a];
         float3 u_new=cloth_coulomb_clamp(u[a]-travel,s[a],static_mu,dynamic_mu);
         float3 du=u_new-u[a];
         max_du=max(max_du,cloth_vec_length(du));
         x+=du;u[a]=u_new;
        }
        // Only exit after friction if friction made no change; otherwise
        // re-solve the normal QP so complementarity (s * C == 0) always holds.
        if(max_du<=tol)break;
       } else {
        friction_done=true;
        if(step==7)break;
        bool clamped=false;
        float max_mu=max(static_mu,dynamic_mu);
        for(uint a=0;a<active_count;a++) {
         float limit=max_mu*s[a];
         float mag=cloth_vec_length(u[a]);
         if(s[a]<=0.) {
          if(any(u[a]!=float3(0))){u[a]=float3(0);clamped=true;}
         } else if(mag>limit+tol) {
          u[a]=u[a]*(dynamic_mu*s[a]/mag);
          clamped=true;
         }
        }
        if(clamped&&step==6) {
         for(uint a=0;a<active_count;a++)u[a]=float3(0);
        }
        if(!clamped)break;
       }
      }
      float3 delta_body=base_shift;
      for(uint a=0;a<active_count;a++) {
       active_lam[a]=s[a]/mass;
       active_tlam[a]=u[a]/mass;
       delta_body+=s[a]*normals[a]+u[a];
      }
      correction=coupled_correction+delta_body;
     }
     if(body_first==body_last&&cert_slot==0xffffffffu)break;
     float3 delta=p+correction;
     float resid_tol=0.;
     if(active_count>0) {
      float delta_mag=max(abs(delta.x),max(abs(delta.y),abs(delta.z)));
#ifdef CLOTH_BODY_ROWS
      resid_tol=max(1e-5*thickness,32.*1.1920929e-7*max(solve_r_mag,delta_mag));
#else
      resid_tol=32.*1.1920929e-7*max(max(solve_r_mag,delta_mag),1e-30);
#endif
     }
     bool activated=false;
     // Residual pass over all stored candidate body-face rows: pick the most
     // violated supported face (breaking exact ties by plane geometry) so the
     // admitted working set is independent of gather order.
     uint best_slot=0xffffffffu;
     float best_viol=resid_tol;
     float4 best_plane=float4(0);
     uint best_face=0u;
     for(uint k=body_first;k<=body_last;k++) {
      uint slot=start+k;
      uint kind=uint(contact_kind_load(slot));
      if(kind!=2u&&kind!=6u)continue;
#ifdef CLOTH_BODY_ROWS
      uint f=uint(contact_key_load(slot).y);
      if(kind==6u&&f>=BODY_TRIANGLES)continue;
#else
      uint f=0u;
#endif
      bool already_active=false;
      for(uint a=0;a<active_count;a++)if(active_slots[a]==slot){already_active=true;break;}
      if(already_active)continue;
      float4 plane=contact_plane_load(slot);
      float viol=plane.w-dot(delta,plane.xyz);
      if(viol<=resid_tol)continue;
      if(best_slot!=0xffffffffu&&
         (viol<best_viol||(viol==best_viol&&!cloth_plane_less(plane,best_plane))))continue;
#ifdef CLOTH_BODY_ROWS
      bool redundant=false;
      for(uint a=0;a<active_count;a++)if(cloth_same_support_plane(active_planes[a],plane,thickness)){redundant=true;break;}
      if(redundant)continue;
      if(!cloth_body_face_supports(before,p,delta,f,plane,thickness))continue;
#endif
      best_slot=slot;
      best_viol=viol;
      best_plane=plane;
      best_face=f;
     }
     if(best_slot!=0xffffffffu) {
      uint dst=cloth_find_body_slot(active_count,delta,active_planes,active_lam,active_tlam);
      if(dst<CLOTH_MAX_ACTIVE_BODY) {
       if(dst<active_count&&active_slots[dst]!=0xffffffffu) {
        contact_lambda_store(active_slots[dst],0.);
        contact_tangent_lambda_store(active_slots[dst],float3(0));
       }
       active_slots[dst]=best_slot;
       active_planes[dst]=best_plane;
       active_motions[dst]=contact_motion_load(best_slot);
       active_tlam0[dst]=float3(0);
       active_lam[dst]=0.;
       active_tlam[dst]=float3(0);
       active_faces[dst]=best_face;
       if(dst==active_count)active_count++;
       activated=true;
      }
     }
#ifdef CLOTH_BODY_ROWS
     // If no stored candidate face was violated and the sweep escapes the
     // certified safe box, search the BVH once for any unstored face.
     if(!activated&&best_slot==0xffffffffu&&cert_slot!=0xffffffffu) {
      float4 box_info=contact_plane_load(cert_slot);
      float3 qlo=box_info.xyz,qhi=contact_motion_load(cert_slot);
      if(any(min(before,min(p,delta))<=qlo)||any(max(before,max(p,delta))>=qhi)) {
       float4 hit_plane;float3 hit_motion,empty_lo,empty_hi;
       uint extra_faces[CLOTH_FALLBACK_PROMO_SLOTS];uint extra_count,unaccounted;
       uint hit_f=cloth_body_fallback_face(start,body_first,body_last,before,p,delta,thickness,
                                           hit_plane,hit_motion,empty_lo,empty_hi,
                                           extra_faces,extra_count,unaccounted);
       bool hit_stored=false,recycled=false;
       if(hit_f<BODY_TRIANGLES) {
        float viol=hit_plane.w-dot(delta,hit_plane.xyz);
        bool redundant=false;
        for(uint a=0;a<active_count;a++)if(cloth_same_support_plane(active_planes[a],hit_plane,thickness)){redundant=true;break;}
        if(!redundant&&viol>resid_tol) {
         uint dst=cloth_find_body_slot(active_count,delta,active_planes,active_lam,active_tlam);
         if(dst<active_count) {
          if(active_slots[dst]!=0xffffffffu) {
           contact_lambda_store(active_slots[dst],0.);
           contact_tangent_lambda_store(active_slots[dst],float3(0));
          }
          active_slots[dst]=0xffffffffu;
         }
         uint target_slot=0xffffffffu;
         for(uint m=body_first;m<=body_last;m++) {
          uint cand=start+m;
          if(uint(contact_kind_load(cand))==6u&&uint(contact_key_load(cand).y)>BODY_TRIANGLES) {
           target_slot=cand;break;
          }
         }
         if(target_slot==0xffffffffu) {
          for(uint m=body_first;m<=body_last;m++) {
           uint cand=start+m;
           uint4 ck=uint4(contact_key_load(cand));
           if(uint(contact_kind_load(cand))==6u&&ck.w==1u&&ck.y<BODY_TRIANGLES) {
            bool in_use=false;
            for(uint a=0;a<active_count;a++)if(active_slots[a]==cand){in_use=true;break;}
            if(!in_use&&contact_lambda_load(cand)<=0.){target_slot=cand;recycled=true;break;}
           }
          }
         }
         if(target_slot!=0xffffffffu) {
#ifdef CLOTH_IMPORTED
          contact_key_store(target_slot,uint4(i,hit_f,0u,1u));
#else
          contact_key_store(target_slot,float4(i,hit_f,0,1));
#endif
          contact_plane_store(target_slot,hit_plane);
          contact_motion_store(target_slot,hit_motion);
          contact_lambda_store(target_slot,0.);
          contact_tangent_lambda_store(target_slot,float3(0));
          hit_stored=true;
          if(!recycled&&unaccounted>0)unaccounted--;
         }
         if(dst<CLOTH_MAX_ACTIVE_BODY) {
          active_slots[dst]=target_slot;
          active_planes[dst]=hit_plane;
          active_motions[dst]=hit_motion;
          active_tlam0[dst]=float3(0);
          active_lam[dst]=0.;
          active_tlam[dst]=float3(0);
          active_faces[dst]=hit_f;
          if(dst==active_count)active_count++;
          activated=true;
         }
        }
       }
       // Cache any remaining unstored overlapping non-hit faces into genuinely
       // unused promotion slots so the safe box stays certified on later iters.
       if(!recycled&&unaccounted>0&&unaccounted<=CLOTH_FALLBACK_PROMO_SLOTS) {
        for(uint e=0;e<extra_count&&unaccounted>0;e++) {
         uint ef=extra_faces[e];
         if(ef>=BODY_TRIANGLES||(ef==hit_f&&hit_stored))continue;
         uint empty_slot=0xffffffffu;
         for(uint m=body_first;m<=body_last;m++) {
          uint cand=start+m;
          if(uint(contact_kind_load(cand))==6u&&uint(contact_key_load(cand).y)>BODY_TRIANGLES) {
           empty_slot=cand;break;
          }
         }
         if(empty_slot==0xffffffffu)break;
         float4 ep;float3 em;
         if(cloth_body_cached_plane(ef,before,p,thickness,ep,em)) {
#ifdef CLOTH_IMPORTED
          contact_key_store(empty_slot,uint4(i,ef,0u,1u));
#else
          contact_key_store(empty_slot,float4(i,ef,0,1));
#endif
          contact_plane_store(empty_slot,ep);
          contact_motion_store(empty_slot,em);
          contact_lambda_store(empty_slot,0.);
          contact_tangent_lambda_store(empty_slot,float3(0));
          unaccounted--;
         }
        }
       }
       if(recycled) {
        contact_plane_store(cert_slot,float4(1.,1.,1.,box_info.w));
        contact_motion_store(cert_slot,float3(-1.,-1.,-1.));
       } else if(unaccounted==0&&all(empty_lo<empty_hi)) {
        contact_plane_store(cert_slot,float4(empty_lo,box_info.w));
        contact_motion_store(cert_slot,empty_hi);
       }
      }
     }
#endif
     if(!activated)break;
    }
    for(uint a=0;a<active_count;a++) {
     if(active_slots[a]!=0xffffffffu) {
      contact_lambda_store(active_slots[a],active_lam[a]);
      contact_tangent_lambda_store(active_slots[a],active_tlam[a]);
     }
    }
   }
  }
  snapshot_store(i,correction);
}
#ifndef CLOTH_IMPORTED
void cloth_contacts_jacobi(uint i) {
#ifdef CLOTH_BODY_ROWS
 cloth_contacts_jacobi(i,THICKNESS,0.6,0.6);
#else
 cloth_contacts_jacobi(i,0.,0.6,0.6);
#endif
}
#endif

#endif
