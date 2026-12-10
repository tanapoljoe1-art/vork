__exported import orthonormal_basis;
// Shared anisotropic GGX frame, response and sampling. All vectors point
// away from the interface. Zero anisotropy retains the existing isotropic path.
import vork_constants;
import openpbr_core;
import closure;
float3x3 microfacet_frame_from(float3 n, float3 tangent) {
    var t=tangent-n*dot(n,tangent);
    if (dot(t,t)<1e-12) {t=cross(abs(n.y)<.99 ? float3(0.,1.,0.) : float3(1.,0.,0.),n);}
    t=normalize(t);
    return transpose(float3x3(t,cross(n,t),n));
}
float3x3 microfacet_frame(Closure c) {
    return microfacet_frame_from(c.geometry_normal,c.geometry_tangent);
}
// OpenPBR's constant RMS slope mapping, bounded away from a singular NDF.
float2 microfacet_alpha_from(float roughness, float anisotropy) {
    let a=specular_alpha(roughness);
    let ratio=1.-anisotropy;let ax=a*sqrt(2./(1.+ratio*ratio));
    return max(float2(ax,ratio*ax),float2(specular_alpha(0.)));
}
float2 microfacet_alpha(Closure c) {
    return microfacet_alpha_from(c.specular_roughness,c.specular_roughness_anisotropy);
}
float microfacet_lobe_distribution(float3 n, float roughness, float3 tangent, float anisotropy, float3 h) {
    if (anisotropy<=0.) {
        return distribution(n,h,specular_alpha(roughness));
    }
    let local=mul(h,microfacet_frame_from(n,tangent));let a=microfacet_alpha_from(roughness,anisotropy);
    let q=float3(local.xy/a,local.z);let d=dot(q,q);
    return 1./(REG_PI*a.x*a.y*d*d);
}
float microfacet_distribution(Closure c, float3 h) {
    return microfacet_lobe_distribution(c.geometry_normal,c.specular_roughness,c.geometry_tangent,c.specular_roughness_anisotropy,h);
}
float microfacet_visibility(Closure c, float3 view, float3 light) {
    let no=max(dot(c.geometry_normal,view),.0001);let ni=abs(dot(c.geometry_normal,light));
    if (c.specular_roughness_anisotropy<=0.) {return smith_visibility(no,ni,specular_alpha(c.specular_roughness),1e-20);}
    let frame_=microfacet_frame(c);let a=microfacet_alpha(c);
    let v=mul(view,frame_);let l=mul(light,frame_);
    let vo=length(float3(a*v.xy,no));let li=length(float3(a*l.xy,ni));
    return .5/max(ni*vo+no*li,1e-20);
}
float3 microfacet_sample(Closure c, float2 random) {
    let phi=REG_TAU*random.y;
    let slope=sqrt(random.x/max(1.-random.x,1e-20));let a=microfacet_alpha(c);
    return mul(normalize(float3(a*float2(cos(phi),sin(phi))*slope,1.)),transpose(microfacet_frame(c)));
}

// GGX visible-normal density and projected-disk sampler (Heitz, JCGT 2018).
// Keep the physical single-scattering response unchanged; only its proposal
// includes view-dependent masking, with matching reflection/refraction PDFs.
float microfacet_lobe_visible_scale(float3 n, float roughness, float3 tangent, float anisotropy, float3 view) {
    let nv=dot(n,view);
    if (anisotropy>0.) {
        let local=mul(view,microfacet_frame_from(n,tangent));let alpha=microfacet_alpha_from(roughness,anisotropy);
        return 2./(nv+length(float3(alpha*local.xy,nv)));
    }
    let a=specular_alpha(roughness);
    // G1(view)/cos(view), with the grazing cosine cancelled analytically.
    return 2./(nv+sqrt(a*a+(1.-a*a)*nv*nv));
}
float transport_visible_scale(Closure c,float3 view) {
    return microfacet_lobe_visible_scale(c.geometry_normal,c.specular_roughness,c.geometry_tangent,c.specular_roughness_anisotropy,view);
}
float3 microfacet_lobe_visible_normal(float3 n, float roughness, float3 tangent, float anisotropy, float3 view, float2 u) {
    if (anisotropy>0.) {
        let frame_=microfacet_frame_from(n,tangent);
        let x=mul(float3(1.,0.,0.),transpose(frame_));
        let y=mul(float3(0.,1.,0.),transpose(frame_));
        let a=microfacet_alpha_from(roughness,anisotropy);
        let local=float3(dot(view,x),dot(view,y),dot(view,n));
        let sampled=ggx_visible_normal(local,a,u);
        return sampled.x*x+sampled.y*y+sampled.z*n;
    }
    let x=basis_direction(n,float3(1.,0.,0.));
    let y=basis_direction(n,float3(0.,1.,0.));
    let a=float2(specular_alpha(roughness));
    let local=float3(dot(view,x),dot(view,y),dot(view,n));
    let sampled=ggx_visible_normal(local,a,u);
    return sampled.x*x+sampled.y*y+sampled.z*n;
}
float3 transport_visible_normal(Closure c,float3 view,float2 u) {
    return microfacet_lobe_visible_normal(c.geometry_normal,c.specular_roughness,c.geometry_tangent,c.specular_roughness_anisotropy,view,u);
}
