// Compact the surviving 10 ms of load history once per tick. Each joint
// walks its private list in reverse time order. Addresses can change on a
// storage retry; the arithmetic order along a joint never changes.
struct Inputs { uint operation; };
static const float responseWindow=0.010;
static const uint none=0xffffffff;

float3 jointRotate(float4 q,float3 v) {
    float3 t=2.*cross(q.xyz,v);
    return v+q.w*t+cross(q.xyz,t);
}
float4 jointCompose(float4 a,float4 b) {
    return float4(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz));
}
float age(uint frame,float offset,uint then,float end,float dt) {
    return float(frame-then)*dt+(offset-end);
}
void compactHistory(uint j, ComputeContext ctx) {
    uint head=none;
    if (ctx.frame!=0 && previous_joint_broken_load(j)==0) {
        uint old=previous_joint_history_load(j);
        // Zero is empty. All links encode their address plus one.
        uint tail=none;
        while (old!=0) {
            uint i=old-1;
            uint2 link=previous_load_link_load(i);
            float2 span=previous_load_span_load(i);
            if (age(ctx.frame,0.,link.y,span.y,ctx.dt)>=responseWindow) break;
            uint slot=load_count_atomic_add(0,1u);
            if (slot>=load_link_count) break;
            load_linear_store(slot,previous_load_linear_load(i));
            load_angular_store(slot,previous_load_angular_load(i));
            load_span_store(slot,span);
            load_link_store(slot,uint2(0,link.y));
            if (tail==none) head=slot;
            else {
                uint2 prior=load_link_load(tail);
                load_link_store(tail,uint2(slot+1,prior.y));
            }
            tail=slot;
            old=link.x;
        }
    }
    joint_history_store(j,head+1);
    joint_seed_store(j,head+1);
}

void compute(ComputeContext ctx,Inputs inputs) {
    uint j=ctx.id.x;
    if (inputs.operation==0) {
        if (j==0) load_count_store(0,0);
        return;
    }
    if (inputs.operation==3) {
        if (j!=0) return;
        uint records=event_count_load(0), loads=load_count_load(0);
        if (records<=event_words_count/5 && loads<=load_link_count) return;
        uint demand=max(required_load(0),max(records,loads));
        required_store(0,demand);
        remaining_store(0,0.); remaining_word_store(0,0);
        ccd_status_store(RIGID_FAIL_TICK,ctx.frame);
        ccd_status_store(RIGID_FAIL_CODE,0);
        ccd_status_store(RIGID_FAIL_REQUIRED,demand);
        return;
    }
    if (j>=joint_kind_count) return;
    if (inputs.operation==1) { compactHistory(j,ctx); return; }
    bool impact=inputs.operation==4;
    if (impact ? remaining_load(0)<=0. : advance_load(0)<=0.) return;
    uint a=joint_endpoint_load(2*j), b=joint_endpoint_load(2*j+1);
    if (!impact && local_reset_load(a)==1) {
        joint_broken_store(j,previous_joint_broken_load(j));
        joint_history_store(j,joint_seed_load(j));
        joint_angle_store(j,previous_joint_angle_load(j));
        return;
    }
    if (asleep_load(a)!=0 || (impact && local_active_load(a)==0)) return;
    float step=impact ? 0. : local_step_load(a);
    if ((!impact && step<=0.) || joint_broken_load(j)!=0) return;
    float end=ctx.dt-local_left_load(a);
    float start=max(0.,end-step);
    uint kind = joint_kind_load(j);
    uint flags = joint_flags_load(j);
    uint angMode = (flags >> 17u) & 7u;
    bool trackAngle = kind == 0u || kind == 6u || kind == 10u
        || ((kind == 7u || kind == 8u) && angMode >= 2u && angMode <= 4u);
    if (!impact && trackAngle) {
        float4 frameA=jointCompose(rotation_load(a),joint_rotation_load(2*j));
        float4 frameB=joint_rotation_load(2*j+1);
        float3 spinB=float3(0.);
        if (b!=none) {
            PairPose pose=samplePairPose(a,b,ctx.dt);
            frameB=jointCompose(pairRotation(pose,b),frameB);
            spinB=pairSpin(pose,b);
        }
        float4 relative=jointCompose(float4(-frameA.xyz,frameA.w),frameB);
        float comp = relative.x;
        float3 axis = kind == 10u ? jointRotate(frameB, float3(1,0,0)) : jointRotate(frameA, float3(1,0,0));
        if ((kind == 7u || kind == 8u) && angMode == 3u) {
            comp = relative.y;
            axis = jointRotate(frameA, float3(0,1,0));
        } else if ((kind == 7u || kind == 8u) && angMode == 4u) {
            comp = relative.z;
            axis = jointRotate(frameA, float3(0,0,1));
        }
        float principal=2.*atan2(comp,relative.w);
        float expected=joint_next_angle_load(j)+step*dot(spinB-angular_velocity_load(a),axis);
        joint_angle_store(j,principal+6.28318530718*round((expected-principal)/6.28318530718));
    }
    float4 limits=joint_limits_load(j);
    if (all(limits.zw>=3.4028234e38)) return;
    // Express reactions on B in A's moving attachment frame.
    float4 fa=jointCompose(rotation_load(a),joint_rotation_load(2*j));
    float4 inv=float4(-fa.xyz,fa.w);
    float3 lin=joint_support_linear_load(j), ang=joint_support_angular_load(j);
    float supportLinear=length(lin), supportAngular=length(ang);
    if (impact) {
        // Keep support in the frame of the solve before integrating the pose.
        joint_support_linear_store(j,jointRotate(inv,lin));
        joint_support_angular_store(j,jointRotate(inv,ang));
        lin=jointRotate(inv,joint_reaction_load(j)-lin);
        ang=jointRotate(inv,joint_couple_load(j)-ang);
    }
    // Glue compares only the reaction added when contact onset rows enter
    // the solve. Resting support and stabilization cannot fatigue the seam.
    bool glue=joint_kind_load(j)==5;
    if (glue && !impact) return;
    uint head=glue ? 0 : joint_history_load(j);
    if (!glue && (any(lin!=0.) || any(ang!=0.))) {
        uint slot=load_count_atomic_add(0,1u);
        if (slot>=load_link_count) return;
        load_linear_store(slot,lin); load_angular_store(slot,ang);
        load_link_store(slot,uint2(head,ctx.frame));
        load_span_store(slot,float2(start,end));
        head=slot+1; joint_history_store(j,head);
    }
    float3 F=float3(0.), M=float3(0.), expiringF=float3(0.), expiringM=float3(0.);
    if (glue) { F=lin; M=ang; }
    float left=local_left_load(a), next=left;
    // A sliding vector sum is affine between the history's shifted endpoints.
    // Its norm can peak at either side of an instantaneous impulse expiry.
    float precision=2.*1.1920929e-7*max(ctx.dt,responseWindow);
    for (uint entry=head;entry!=0;) {
        uint i=entry-1;
        uint2 link=load_link_load(i);
        float2 span=load_span_load(i);
        float timeSince=age(ctx.frame,end,link.y,span.y,ctx.dt);
        float expiry=responseWindow-timeSince;
        if (expiry < -precision) break;
        float duration=span.y-span.x;
        float3 linear=load_linear_load(i), angular=load_angular_load(i);
        float weight=duration>0. ? saturate(expiry/duration) : (expiry>precision ? 1. : 0.);
        if (duration==0. && abs(expiry)<=precision) { expiringF+=linear; expiringM+=angular; }
        F+=weight*linear; M+=weight*angular;
        if (impact) {
            supportLinear+=weight*length(linear); supportAngular+=weight*length(angular);
            if (expiry>precision) next=min(next,expiry);
            if (expiry-duration>precision) next=min(next,expiry-duration);
        }
        entry=link.x;
    }
    if (impact && next<left && (supportLinear/responseWindow>limits.z || supportAngular/responseWindow>limits.w))
        pin_horizon_atomic_min(parent_load(a),asuint(next));
    if (!impact && (length(F+expiringF)/responseWindow>limits.z || length(M+expiringM)/responseWindow>limits.w)) {
        F+=expiringF; M+=expiringM;
    } else if (length(F)/responseWindow<=limits.z && length(M)/responseWindow<=limits.w) return;
    joint_broken_store(j,1);
    float3 ca=position_load(a), pa=ca+jointRotate(rotation_load(a),joint_translation_load(2*j));
    float3 cb=joint_translation_load(2*j+1), pb=cb;
    if (b!=none) {
        PairPose pose=samplePairPose(a,b,ctx.dt);
        cb=pairCentre(pose,b); pb=cb+jointRotate(pairRotation(pose,b),joint_translation_load(2*j+1));
    }
    float3 d=cb-ca;
    float3 n=dot(d,d)>0. ? normalize(d) : jointRotate(fa,float3(1,0,0));
    recordRigidEvent(a,b,1,end,0.5*(pa+pb),n,jointRotate(fa,F),jointRotate(fa,M),j,0.);
}
