#ifdef CLOTH_IMPORTED
// Signed crossings of a +X ray for components in (base_comp, base_comp + 128].
// The half-open edge rule counts shared diagonals once, even for render meshes
// with split face vertices.
void cloth_body_memberships_chunk(float3 p, uint base_comp, out uint membership[4]) {
 for(uint i=0u;i<4u;i++)membership[i]=0u;
 uint stack[32];uint top=1u;stack[0]=1u;
 while(top>0u){
  uint node=stack[--top];float3 lo=body_lo_load(node),hi=body_hi_load(node);
  if(hi.x<p.x||any(p.yz<lo.yz)||any(p.yz>hi.yz))continue;
  if(node<BODY_LEAVES){stack[top++]=2u*node;stack[top++]=2u*node+1u;continue;}
  uint f=node-BODY_LEAVES;
  if(f>=BODY_TRIANGLES)continue;
  uint component=cloth_body_component(f);
  if(component<=base_comp||component>base_comp+128u)continue;
  float3 a=body_a_load(f)-p,b=body_b_load(f)-p,c=body_c_load(f)-p;
  float3 n=cross(b-a,c-a);
  if(n.x==0.||dot(n,a)/n.x<=0.)continue;
  int crossings=0;
  float3 v[3]={a,b,c};
  for(uint j=0u;j<3u;j++){
   float2 u=v[j].yz,w=v[(j+1u)%3u].yz;
   float side=u.x*w.y-w.x*u.y;
   if(u.y<=0.&&w.y>0.&&side>0.)crossings++;
   if(w.y<=0.&&u.y>0.&&side<0.)crossings--;
  }
  if(crossings!=0){
   uint bit=component-base_comp-1u;
   membership[bit/32u]^=1u<<(bit%32u);
  }
 }
}
// Exact single-component parity query used only when a collider has more than
// 128 closed components and p lies inside a higher-numbered solid.
bool cloth_point_in_component(float3 p, uint target_component) {
 uint parity=0u;
 uint stack[32];uint top=1u;stack[0]=1u;
 while(top>0u){
  uint node=stack[--top];float3 lo=body_lo_load(node),hi=body_hi_load(node);
  if(hi.x<p.x||any(p.yz<lo.yz)||any(p.yz>hi.yz))continue;
  if(node<BODY_LEAVES){stack[top++]=2u*node;stack[top++]=2u*node+1u;continue;}
  uint f=node-BODY_LEAVES;
  if(f>=BODY_TRIANGLES)continue;
  if(cloth_body_component(f)!=target_component)continue;
  float3 a=body_a_load(f)-p,b=body_b_load(f)-p,c=body_c_load(f)-p;
  float3 n=cross(b-a,c-a);
  if(n.x==0.||dot(n,a)/n.x<=0.)continue;
  int crossings=0;
  float3 v[3]={a,b,c};
  for(uint j=0u;j<3u;j++){
   float2 u=v[j].yz,w=v[(j+1u)%3u].yz;
   float side=u.x*w.y-w.x*u.y;
   if(u.y<=0.&&w.y>0.&&side>0.)crossings++;
   if(w.y<=0.&&u.y>0.&&side<0.)crossings--;
  }
  if(crossings!=0)parity^=1u;
 }
 return parity!=0u;
}
#elif defined(CLOTH_COMPONENT_WORDS)
// Signed crossings of a +X ray. The half-open edge rule counts shared
// diagonals once, even for render meshes with split face vertices.
void cloth_body_memberships(float3 p,out uint membership[CLOTH_COMPONENT_WORDS]) {
 for(uint i=0;i<CLOTH_COMPONENT_WORDS;i++)membership[i]=0;
 uint stack[32];uint top=1;stack[0]=1;
 while(top>0){
  uint node=stack[--top];float3 lo=body_lo_load(node),hi=body_hi_load(node);
  if(hi.x<p.x||any(p.yz<lo.yz)||any(p.yz>hi.yz))continue;
  if(node<BODY_LEAVES){stack[top++]=2*node;stack[top++]=2*node+1;continue;}
  uint f=node-BODY_LEAVES;
  if(f>=BODY_TRIANGLES)continue;
  uint component=uint(collider_triangles_load(f).w);
  if(component==0)continue;
  float3 a=body_a_load(f)-p,b=body_b_load(f)-p,c=body_c_load(f)-p;
  float3 n=cross(b-a,c-a);
  if(n.x==0||dot(n,a)/n.x<=0)continue;
  int crossings=0;
  float3 v[3]={a,b,c};
  for(uint j=0;j<3;j++){
   float2 u=v[j].yz,w=v[(j+1)%3].yz;
   float side=u.x*w.y-w.x*u.y;
   if(u.y<=0 && w.y>0 && side>0)crossings++;
   if(w.y<=0 && u.y>0 && side<0)crossings--;
  }
  if(crossings!=0){
   uint bit=component-1;
   membership[bit/32]^=1u<<(bit%32);
  }
 }
}
#endif
