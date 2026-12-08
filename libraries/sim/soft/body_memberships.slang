#ifdef CLOTH_COMPONENT_WORDS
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
