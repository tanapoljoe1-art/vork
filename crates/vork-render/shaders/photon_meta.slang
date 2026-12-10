import vork_constants;

public uint photon_order_float(float v) {
    uint u=asuint(v);
    return (u&0x80000000u)!=0u ? ~u : (u|0x80000000u);
}
public float photon_unorder_float(uint u) {
    return asfloat((u&0x80000000u)!=0u ? (u&0x7fffffffu) : ~u);
}
public uint photon_meta_bloom_word(uint meta,uint object) {
    return meta+7u+((object>>5u)&31u);
}
public uint photon_meta_bloom_bit(uint object) {
    return 1u<<(object&31u);
}
public void photon_meta_reset(RWStructuredBuffer<uint> buf,uint meta,uint header_words,uint id,uint dispatch_width) {
    let trips=id<header_words ? 1u+(header_words-1u-id)/dispatch_width : 0u;
    for(uint step=0u;step<trips;++step) {
        let w=id+step*dispatch_width;
        buf[meta+w]=(w>=1u && w<4u) ? 0xffffffffu : 0u;
    }
}
public bool photon_meta_has_deposits_for(RWStructuredBuffer<uint> buf,uint meta,uint object) {
    if(buf[meta]==0u) return false;
    return (buf[photon_meta_bloom_word(meta,object)]&photon_meta_bloom_bit(object))!=0u;
}
public void photon_meta_bounds(RWStructuredBuffer<uint> buf,uint meta,out float3 aabb_min,out float3 aabb_max) {
    aabb_min=float3(
        photon_unorder_float(buf[meta+1u]),
        photon_unorder_float(buf[meta+2u]),
        photon_unorder_float(buf[meta+3u]));
    aabb_max=float3(
        photon_unorder_float(buf[meta+4u]),
        photon_unorder_float(buf[meta+5u]),
        photon_unorder_float(buf[meta+6u]));
}
// Accumulates retained photon bounds and object bloom bits across one invocation's
// strided loop, then merges them into the shared metadata header using only atomic
// updates reduced across active lanes in the wave.
public struct PhotonMetaAccumulator {
    public uint bword;
    public uint bmask;
    public uint3 min_o;
    public uint3 max_o;

    public static PhotonMetaAccumulator empty() {
        return { 0u, 0u, uint3(0xffffffffu,0xffffffffu,0xffffffffu), uint3(0u,0u,0u) };
    }

    [mutating]
    public void record(RWStructuredBuffer<uint> buf,uint meta,uint object,float3 position) {
        let word=photon_meta_bloom_word(meta,object);
        let bit=photon_meta_bloom_bit(object);
        if(bmask==0u) {
            bword=word;
            bmask=bit;
        } else if(bword==word) {
            bmask|=bit;
        } else {
            uint prev_mask;
            InterlockedOr(buf[bword],bmask,prev_mask);
            bword=word;
            bmask=bit;
        }
        let o=uint3(photon_order_float(position.x),photon_order_float(position.y),photon_order_float(position.z));
        min_o=min(min_o,o);
        max_o=max(max_o,o);
    }

    public void flush(RWStructuredBuffer<uint> buf,uint meta) {
        if(bmask==0u) return;
        let w_min=uint3(WaveActiveMin(min_o.x),WaveActiveMin(min_o.y),WaveActiveMin(min_o.z));
        let w_max=uint3(WaveActiveMax(max_o.x),WaveActiveMax(max_o.y),WaveActiveMax(max_o.z));
        if(WaveIsFirstLane()) {
            uint prev;
            InterlockedOr(buf[meta],1u,prev);
            InterlockedMin(buf[meta+1u],w_min.x,prev);
            InterlockedMin(buf[meta+2u],w_min.y,prev);
            InterlockedMin(buf[meta+3u],w_min.z,prev);
            InterlockedMax(buf[meta+4u],w_max.x,prev);
            InterlockedMax(buf[meta+5u],w_max.y,prev);
            InterlockedMax(buf[meta+6u],w_max.z,prev);
        }
#ifdef VORK_METAL
        let uniform_word=WaveActiveAllTrue(bword==WaveReadLaneFirst(bword));
#else
        let uniform_word=WaveActiveAllEqual(bword);
#endif
        if(uniform_word) {
            let w_mask=WaveActiveBitOr(bmask);
            if(WaveIsFirstLane()) {
                uint prev_mask;
                InterlockedOr(buf[bword],w_mask,prev_mask);
            }
        } else {
            uint prev_mask;
            InterlockedOr(buf[bword],bmask,prev_mask);
        }
    }
}
