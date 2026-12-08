// Resource-free secondary-direction proposal, shared by production and numeric checks.
import vork_constants;
import vork_ray_sampling;
public struct GiProposal {
    public float3 axis[9];
    public float weight[9];
    public float total;
    public float cap_height;
};
// A cap with hemisphere-sized support provides little directional information.
public float gi_guide_mix(GiProposal guide) {
    // A measured cap occupying less than half the hemisphere gets three
    // cap strata per cosine stratum. Broader support splits them evenly.
    return guide.cap_height<.5 ? .75 : REG_GI_GUIDE_MIX;
}
float gi_cap_height(GiProposal guide) {
    return max(guide.cap_height,1.-REG_GI_GUIDE_COSINE);
}
// A generated sample belongs to its selected component by construction. Carry
// that identity so floating-point cap-boundary tests cannot omit its density.
public float gi_proposal_pdf(GiProposal guide,float3 normal,float3 direction,uint sampled_cap=0xffffffffu) {
    let cosine=max(dot(normal,direction),0.)/REG_PI;
    if(guide.total<=0.) return cosine;
    let height=gi_cap_height(guide);
    var density=0.;
    for(uint i=0u;i<9u;i++) {
        if(i==sampled_cap || dot(guide.axis[i],direction)>=1.-height)
            density+=guide.weight[i]/guide.total/(REG_TAU*height);
    }
    let mix=gi_guide_mix(guide);
    return (1.-mix)*cosine+mix*density;
}
public float3 gi_proposal_direction(GiProposal guide,float3 normal,float2 u,float2 strategy,out uint sampled_cap) {
    sampled_cap=0xffffffffu;
    if(guide.total<=0. || strategy.x>=gi_guide_mix(guide)) {
        let disk=ray_concentric_disk(u);
        return mul(float3(disk,sqrt(max(1.-dot(disk,disk),0.))),ray_basis(normal));
    }
    var target=strategy.y*guide.total;var selected=0u;
    for(uint i=0u;i<9u;i++) {
        if(guide.weight[i]<=0.) continue;
        selected=i;target-=guide.weight[i];if(target<0.) break;
    }
    sampled_cap=selected;
    let z=1.-u.x*gi_cap_height(guide);let radius=sqrt(max(0.,1.-z*z));
    let phi=2.*REG_PI*u.y;
    return mul(float3(radius*cos(phi),radius*sin(phi),z),ray_basis(guide.axis[selected]));
}

