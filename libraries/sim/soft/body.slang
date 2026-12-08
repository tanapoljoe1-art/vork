#include "sim/soft/body_contacts.slang"
void cloth_collider_update(uint lane,Inputs inputs,bool initial) {
 for(uint v=lane;v<COLLIDER_VERTICES;v+=64) {
  float3 p=_vork_geometry_tick_end_position(inputs.body,v);
  collider_previous_store(v,initial?p:collider_current_load(v));collider_current_store(v,p);
 }
 DeviceMemoryBarrierWithGroupSync();
 float3 x=_vork_geometry_tick_end_direction(inputs.body,float3(1,0,0));
 float3 y=_vork_geometry_tick_end_direction(inputs.body,float3(0,1,0));
 float3 z=_vork_geometry_tick_end_direction(inputs.body,float3(0,0,1));
 bool reflected=dot(x,cross(y,z))<0;
 for(uint f=lane;f<BODY_LEAVES;f+=64) {
  float3 a=float3(1e30),b=a,c=a,oa=a,ob=a,oc=a;
  if(f<BODY_TRIANGLES) {
   uint3 ids=cloth_body_indices(f);
   if(reflected && cloth_body_component(f)!=0) ids=ids.xzy;
   a=collider_current_load(ids.x);b=collider_current_load(ids.y);c=collider_current_load(ids.z);
   oa=collider_previous_load(ids.x);ob=collider_previous_load(ids.y);oc=collider_previous_load(ids.z);
  }
  body_a_store(f,a);body_b_store(f,b);body_c_store(f,c);body_old_a_store(f,oa);body_old_b_store(f,ob);body_old_c_store(f,oc);
  body_lo_store(BODY_LEAVES+f,f<BODY_TRIANGLES?min(min(a,min(b,c)),min(oa,min(ob,oc))):float3(1e30));body_hi_store(BODY_LEAVES+f,f<BODY_TRIANGLES?max(max(a,max(b,c)),max(oa,max(ob,oc))):float3(-1e30));
 }
 DeviceMemoryBarrierWithGroupSync();
 for(uint first=BODY_LEAVES/2;first>0;first/=2) {
  for(uint node=first+lane;node<2*first;node+=64) {
   body_lo_store(node,min(body_lo_load(2*node),body_lo_load(2*node+1)));
   body_hi_store(node,max(body_hi_load(2*node),body_hi_load(2*node+1)));
  }
  DeviceMemoryBarrierWithGroupSync();
 }
}
