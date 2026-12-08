struct StretchConstraint {
 uint a,b;
 float wa,wb,alpha,rest,lambda;
};
StretchConstraint cloth_load_stretch(uint k,float h) {
 StretchConstraint c;
 c.a=edges_load(2*k);c.b=edges_load(2*k+1);
 c.wa=mass_load(c.a);c.wb=mass_load(c.b);
 c.alpha=stretch_compliance_load(k)/(h*h);c.rest=rest_load(k);c.lambda=lambda_load(k);
 return c;
}
void cloth_project_stretch(inout StretchConstraint c) {
 uint a=c.a,b=c.b;float3 d=p_load(b)-p_load(a);float l=length(d);
 if(l<=1e-6*c.rest||c.wa+c.wb==0)return;
 float dl=(-(l-c.rest)-c.alpha*c.lambda)/(c.wa+c.wb+c.alpha);
 c.lambda+=dl;float3 q=d*(dl/l);p_store(a,p_load(a)-c.wa*q);p_store(b,p_load(b)+c.wb*q);
}
void cloth_stretch(uint k,float h) {
 var constraint=cloth_load_stretch(k,h);
 cloth_project_stretch(constraint);
 lambda_store(k,constraint.lambda);
}
