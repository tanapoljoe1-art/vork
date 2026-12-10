fn apply_pose(d:DrawRecord,i:u32,t:vec3<f32>,q:vec4<f32>)->Pose {
    let weight=bitcast<f32>(pose_upper[d.weight]);
    if(weight<=0.){return Pose(t,q,true);}
    if(d.receipt!=0xffffffffu){
        let r=d.receipt;
        if(pose_upper[r]==0u || pose_upper[r+1u]!=0u || pose_upper[r+2u]!=0xffffffffu){return Pose(t,q,true);}
    }
    let centre=vector3(d.centre,i,false,vec3(0.));
    let p=d.next_centre+i*3u;
    let next=bitcast<vec3<f32>>(vec3(pose_upper[p],pose_upper[p+1u],pose_upper[p+2u]));
    let r=d.turn+i*3u;
    let turn=bitcast<vec3<f32>>(vec3(pose_upper[r],pose_upper[r+1u],pose_upper[r+2u]));
    let q1=pose_turn(q,turn,weight);
    let pivot=pose_rotate(vec4(-q.xyz,q.w),centre-t);
    let origin=mix(centre,next,weight)-pose_rotate(q1,pivot);
    return Pose(origin,q1,finite3(centre)&&finite3(next)&&finite3(turn)&&finite3(origin)&&finite4(q1));
}
