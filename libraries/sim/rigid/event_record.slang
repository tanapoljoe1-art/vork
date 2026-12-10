// A provisional row is owned by the active endpoint's component incarnation.
// The take reader discards rows superseded by a merge and orders committed
// rows by local time and stable endpoints, independently of reservation order.
void recordRigidEvent(uint a, uint b, uint kind, float offset, float3 p,
                      float3 n, float3 impulse, float3 couple, uint feature, float peakNormalImpulse) {
    uint slot=event_count_atomic_add(0,1u);
    if (slot>=event_words_count/5) return;
    uint base=5*slot;
    event_words_store(base,uint4(a,b,event_epoch_load(a),kind));
    event_words_store(base+1,asuint(float4(p,offset)));
    event_words_store(base+2,asuint(float4(n,impulse.x)));
    event_words_store(base+3,asuint(float4(impulse.yz,couple.xy)));
    event_words_store(base+4,uint4(asuint(couple.z),feature,work_counts_load(RIGID_SWEEPS),asuint(peakNormalImpulse)));
}
