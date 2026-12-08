import vork_constants;

// Integer source tickets keep every positive emitter reachable.
public static const uint photon_tickets=1u<<24u;
public interface IPhotonSourceWeights {
    static float weight(uint index, uint last);
}
public void photon_build_prefix<W:IPhotonSourceWeights>(RWStructuredBuffer<uint> prefix,uint start,uint count) {
    float total=0.;
    uint active=0u;
    for(uint i=0u;i<count;i++) {
        float weight=W.weight(i,count-1u);
        // Animated radiance can be nonpositive even when the authored light is valid.
        weight=weight>0. ? weight : 0.;
        total+=weight;
        active+=uint(weight>0.);
        prefix[start+i]=asuint(total);
        // Distinguish a positive source whose addition rounded away.
        if(weight>0.) prefix[start+i]|=0x80000000u;
    }
    if(active==0u) return;
    let floor_tickets=max(1u,(photon_tickets/64u)/active);
    let proportional=photon_tickets-active*floor_tickets;
    uint reserved=0u;
    for(uint i=0u;i<count;i++) {
        let word=prefix[start+i];
        reserved+=(word>>31u)*floor_tickets;
        let fraction=asfloat(word&0x7fffffffu)/total;
        prefix[start+i]=reserved+uint(fraction*float(proportional));
    }
}
public uint photon_select_ticket(RWStructuredBuffer<uint> prefix,uint start,uint last,uint rng,out float inverse_probability) {
    let ticket=rng>>8u;
    uint lo=0u,hi=last;
    for(uint step=0u;step<REG_U32_SEARCH_STEPS && lo<hi;++step) {
        let mid=lo+(hi-lo)/2u;
        if(prefix[start+mid]<=ticket) lo=mid+1u;
        else hi=mid;
    }
    let choice=lo;
    let previous=choice==0u ? 0u : prefix[start+choice-1u];
    inverse_probability=float(photon_tickets)/float(prefix[start+choice]-previous);
    return choice;
}
