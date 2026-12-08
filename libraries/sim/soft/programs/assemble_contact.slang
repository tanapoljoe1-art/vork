struct Inputs {};
void compute(ComputeContext ctx, Inputs inputs) {
    if(step_fraction_load(0)==0) return;
    uint i=ctx.id.x;
    float3 shift=0,split=0;
    float count=0;
    for(uint j=corner_offsets_load(i);j<corner_offsets_load(i+1);++j) {
        uint corner=contact_corners_load(j);
        if(active_contact_count_load(corner/4)==0) continue;
        float4 proposal=patch_shift_load(corner);
        if(proposal.w==0) continue;
        shift+=proposal.xyz;
        split+=patch_split_load(corner);
        count+=proposal.w;
    }
    if(count>0) {
        uint node=contact_node_load(i);
        float3 position=p_load(node), oldSplit=split_shift_load(node);
        float3 corrected=position+shift/count, correctedSplit=oldSplit+split/count;
        if (any(corrected != position) || any(correctedSplit != oldSplit)) moving_atomic_max(0,1);
        p_store(node,corrected);
        split_shift_store(node,correctedSplit);
    }
}
