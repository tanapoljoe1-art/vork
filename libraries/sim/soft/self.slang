#ifndef CLOTH_SKIP_REFIT
// Four consecutive faces share a leaf. The two box heaps and one immutable
// feature-ownership word per face fit in the existing 2*SELF_LEAVES buffers.
uint cloth_face_features(uint face,uint3 ids) {
 uint mask=0;
 for(uint k=0;k<3;k++) {
  uint a=ids[k],b=ids[(k+1)%3];
  uint first=incident_offsets_load(a),end=incident_offsets_load(a+1);
  if(incidents_load(first)==face)mask|=1u<<k;
  uint bFirst=incident_offsets_load(b),bEnd=incident_offsets_load(b+1);
  uint opposite=b;
  if(bEnd-bFirst<end-first){first=bFirst;end=bEnd;opposite=a;}
  bool owns=true;
  for(uint j=first;j<end;j++) {
   uint other=incidents_load(j);
   if(other>=face)continue;
   if(triangles_load(3*other)==opposite||triangles_load(3*other+1)==opposite||triangles_load(3*other+2)==opposite){owns=false;break;}
  }
  if(owns)mask|=8u<<k;
 }
 return mask;
}
void cloth_self_refit(uint lane) {
 uint leaves=max(1u,SELF_LEAVES/4);
 for(uint leaf=lane;leaf<leaves;leaf+=64) {
  float3 lo=float3(1e30),hi=float3(-1e30),restLo=lo,restHi=hi;
  float maxStep2=0;
  for(uint f=4*leaf;f<min(4*leaf+4,CLOTH_FACES);f++) {
   uint face=self_order_load(f);
   uint3 ids=uint3(triangles_load(3*face),triangles_load(3*face+1),triangles_load(3*face+2));
   if(SELF_LEAVES>=4 && self_hi_load(SELF_LEAVES+f).x==0)
    self_hi_store(SELF_LEAVES+f,float3(1u+cloth_face_features(face,ids),0,0));
   for(uint k=0;k<3;k++) {
    float3 p=snapshot_load(ids[k]),old=old_load(ids[k]),rest=rest_position_load(ids[k]);
    maxStep2=max(maxStep2,dot(p-old,p-old));
    lo=min(lo,min(p,old));hi=max(hi,max(p,old));
    restLo=min(restLo,rest);restHi=max(restHi,rest);
   }
  }
  uint node=leaves+leaf;
  if(SELF_LEAVES>=4)self_lo_store(SELF_LEAVES+node,float3(maxStep2));
  self_lo_store(node,lo);self_hi_store(node,hi);
  if(SELF_LEAVES>1){self_lo_store(2*leaves+node-1,restLo);self_hi_store(2*leaves+node-1,restHi);}
 }
 DeviceMemoryBarrierWithGroupSync();
 for(uint first=leaves/2;first>0;first/=2) {
  for(uint node=first+lane;node<2*first;node+=64) {
   uint left=2*node,rest=2*leaves+left-1;
   self_lo_store(SELF_LEAVES+node,max(self_lo_load(SELF_LEAVES+left),self_lo_load(SELF_LEAVES+left+1)));
   self_lo_store(node,min(self_lo_load(left),self_lo_load(left+1)));
   self_hi_store(node,max(self_hi_load(left),self_hi_load(left+1)));
   self_lo_store(2*leaves+node-1,min(self_lo_load(rest),self_lo_load(rest+1)));
   self_hi_store(2*leaves+node-1,max(self_hi_load(rest),self_hi_load(rest+1)));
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
#ifndef CLOTH_IMPORTED
 contact_motion_store(slot,motion);contact_tangent_lambda_store(slot,float3(0));
#endif
 contact_count_store(i,count+1u);
#endif
 return 1;
}
uint cloth_register(uint i,uint kind,uint4 key,uint4 ids,float4 weights,float4 plane,float3 motion) {
 return cloth_register_row(i,kind,key,ids,weights,plane,motion,false);
}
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
// Clear this vertex's rows and register its collider contacts. False for
// pinned or non-finite vertices, which take part in no contact.
bool cloth_body_contacts(uint i,out uint attempted) {
 attempted=0;
 contact_count_store(i,0);
 if(any((asuint(p_load(i))&uint3(0x7f800000u))==uint3(0x7f800000u)))return false;
 if(mass_load(i)==0)return false;
#ifdef CLOTH_BODY_ROWS
 attempted=cloth_body_generate(i);
#endif
 return true;
}
bool cloth_body_contacts(uint i) {uint attempted;return cloth_body_contacts(i,attempted);}
void cloth_self_generate(uint i,float margin,float separation) {
#ifndef CLOTH_COUNT_ONLY
 uint reserved=contact_count_load(i);
#endif
 uint attempted;
 if(!cloth_body_contacts(i,attempted))return;
#ifndef CLOTH_COUNT_ONLY
 // Count includes repeated collider keys, whereas fill stores each once.
 if(reserved==attempted)return;
#endif
 float3 p=snapshot_load(i),lo=min(p,old_load(i)),hi=max(p,old_load(i)),rest=rest_position_load(i);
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
  uint leaves=max(1u,SELF_LEAVES/4);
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
  if(SELF_LEAVES>=4 && dot(gap,gap)>radius*radius &&
     max(maxStep2,self_lo_load(SELF_LEAVES+node).x)<margin*margin/16.)continue;
  uint restNode=2*leaves+node-1;
  if(SELF_LEAVES>1&&cloth_rest_within(rest,self_lo_load(restNode),self_hi_load(restNode),margin))continue;
  if(node<leaves){stack[top++]=2*node;stack[top++]=2*node+1;continue;}
  uint first=4*(node-leaves);
  for(uint leaf=first;leaf<min(first+4,CLOTH_FACES);leaf++) {
  uint face=self_order_load(leaf);uint3 ids=uint3(triangles_load(3*face),triangles_load(3*face+1),triangles_load(3*face+2));
  uint mask=SELF_LEAVES>=4?uint(self_hi_load(SELF_LEAVES+leaf).x)-1u:63u;
  // Every gathered source primitive contains i. A target vertex inside
  // its rest ball cannot contact any incident face, and an edge touching
  // that vertex cannot contact any incident edge. One such vertex also
  // excludes the direct vertex-face pair by itself.
  bool3 restClose;
  for(uint k=0;k<3;k++)
   restClose[k]=length(rest-rest_position_load(ids[k]))<margin;
  if(all(restClose))continue;
  float3 a=snapshot_load(ids.x),b=snapshot_load(ids.y),c=snapshot_load(ids.z),bary;
  float3 glo=min(a,min(b,c)),ghi=max(a,max(b,c));
  float3 oldA=old_load(ids.x),oldB=old_load(ids.y),oldC=old_load(ids.z);
  if(any(max(ghi,max(oldA,max(oldB,oldC)))<lo)||any(min(glo,min(oldA,min(oldB,oldC)))>hi))continue;
  if(!any(restClose)&&!any(ids==uint3(i))&&cloth_self_boxes(p,p,glo,ghi,2*margin)
      &&!cloth_rest_vertex_face(i,ids,margin)) {
   float3 near=cloth_closest(p,a,b,c,bary),delta=p-near;float d;
   float3 old_delta=old_load(i)-bary.x*old_load(ids.x)-bary.y*old_load(ids.y)-bary.z*old_load(ids.z);
   float3 normal=cloth_self_normal(delta,old_delta,cross(b-a,c-a),all(bary>float3(0)),margin,d);
   if(d<margin&&length(delta)<2*margin)cloth_contact_add(i,0,uint4(i,ids),float4(1,-bary),normal,separation,true);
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
    if(cloth_rest_vertex_face(v,own,margin))continue;
    float3 r=cloth_closest(q,x,y,z,weights),diff=q-r;
    float3 old_diff=old_load(v)-weights.x*old_load(own.x)-weights.y*old_load(own.y)-weights.z*old_load(own.z);
    float distance;float3 normal=cloth_self_normal(diff,old_diff,cross(y-x,z-x),all(weights>float3(0)),margin,distance);
    if(distance<margin&&length(diff)<2*margin)cloth_contact_add(i,0,uint4(v,own),float4(1,-weights),normal,separation,SELF_LEAVES>=4&&all(q>=lo)&&all(q<=hi));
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
    if(cloth_rest_edges(pair,margin))continue;
    float s,t;cloth_segments(snapshot_load(pair.x),snapshot_load(pair.y),snapshot_load(pair.z),snapshot_load(pair.w),margin,s,t);
    float3 diff=lerp(snapshot_load(pair.x),snapshot_load(pair.y),s)-lerp(snapshot_load(pair.z),snapshot_load(pair.w),t);float distance=length(diff);
    if(distance>=margin)continue;
    float3 old_diff=lerp(old_load(pair.x),old_load(pair.y),s)-lerp(old_load(pair.z),old_load(pair.w),t);
    float3 n=distance>1e-6*(margin/6)?diff/distance:cloth_unit(old_diff);
    if(dot(diff,old_diff)<0){n=cloth_unit(old_diff);distance=dot(diff,n);}
    cloth_contact_add(i,1,pair,float4(1-s,s,-(1-t),-t),n,separation,SELF_LEAVES>=4);
   }
  }
  }
 }
}
#ifndef CLOTH_IMPORTED
void cloth_self_generate(uint i) { cloth_self_generate(i,2*SELF_MARGIN,2*SELF_MARGIN); }
#endif
#endif
#ifndef CLOTH_SKIP_SOLVE
void cloth_contacts_jacobi(uint i) {
  float3 correction=0;
  uint count=uint(contact_count_load(i));
  if(count==0)return;
  for(uint k=0;k<count;k++) {
   uint slot=contact_start_load(i)+k;
   uint4 ids=uint4(contact_ids_load(slot));float4 w=contact_weights_load(slot),plane=contact_plane_load(slot);
   float4 mass=float4(mass_load(ids.x),mass_load(ids.y),mass_load(ids.z),mass_load(ids.w));float den=dot(mass,w*w);if(den<=0)continue;
   float3 delta=w.x*p_load(ids.x)+w.y*p_load(ids.y)+w.z*p_load(ids.z)+w.w*p_load(ids.w);
   float C=dot(delta,plane.xyz)-plane.w,old=contact_lambda_load(slot),dl=max(-old,-C/den),next=old+dl;
   // Use one relaxation factor for all particles in the constraint so the
   // local lambda copies agree and equal-and-opposite impulses stay balanced.
   float degree=1;
   for(uint j=0;j<4;j++)if(abs(w[j])>1e-6&&mass[j]>0)degree=max(degree,float(contact_count_load(ids[j])));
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
    float3 target=previous-travel/(den*degree);float limit=.6*next;float magnitude=length(target);
    // Below 2^-51 the squared norm is under 2^-102: still a normal float, but
    // within 2^24 of the subnormal boundary (2^-126), where a square keeps
    // fewer than a float's digits before it reaches zero. Normalise by the
    // largest component first.
    if((magnitude<4.4408921e-16||!isfinite(magnitude))&&any(target!=float3(0))){float scale=max(abs(target.x),max(abs(target.y),abs(target.z)));magnitude=scale*length(target/scale);}
    if(magnitude>0)target*=min(1.,limit/magnitude);
    contact_tangent_lambda_store(slot,target);impulse+=target-previous;
   }
   for(uint j=0;j<4;j++)if(ids[j]==i)correction+=mass[j]*w[j]*impulse;
  }
  snapshot_store(i,correction);
}

#endif
