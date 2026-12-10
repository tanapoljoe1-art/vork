// Draw descriptors and variable-length column spans share one read-only binding.
struct DrawRecord {
    work_start:u32, draw:u32, object_start:u32, rows:u32, capacity:u32,
    source_rows:u32, parents:u32, id_table:u32, id_slots:u32, map_ids_flag:u32,
    consecutive:u32, count:u32, ids:u32, translation:u32, rotation:u32, scale:u32,
    centre:u32, weight:u32, receipt:u32, next_centre:u32, turn:u32,
    velocity:u32, velocity_elapsed:u32
}
fn draw_at(parent:u32)->DrawRecord {
    let i=2u+parent*DRAW_WORDS;
    return DrawRecord(source_indices[i],source_indices[i+1u],source_indices[i+2u],
        source_indices[i+3u],source_indices[i+4u],source_indices[i+5u],
        source_indices[i+6u],source_indices[i+7u],source_indices[i+8u],
        source_indices[i+9u],source_indices[i+10u],source_indices[i+11u],
        source_indices[i+12u],source_indices[i+13u],source_indices[i+14u],
        source_indices[i+15u],source_indices[i+16u],source_indices[i+17u],
        source_indices[i+18u],source_indices[i+19u],source_indices[i+20u],
        source_indices[i+21u],source_indices[i+22u]);
}
fn draw_for(work:u32)->u32 {
    var lo=0u;
    var hi=source_indices[0];
    while(lo+1u<hi) {
        let mid=lo+(hi-lo)/2u;
        if(source_indices[2u+mid*DRAW_WORDS]<=work){lo=mid;}else{hi=mid;}
    }
    return lo;
}
fn read_column(column:u32,row:u32,width:u32,component:u32,previous:bool)->u32 {
    let count=source_indices[column];
    for(var i=0u;i<count;i++) {
        let p=column+1u+4u*i;
        let first=source_indices[p];
        if(row>=first && row-first<source_indices[p+1u]) {
            return load_page(source_indices[p+2u],source_indices[p+3u]+(row-first)*width+component,previous);
        }
    }
    return 0u;
}
fn live_rows(d:DrawRecord,previous:bool)->u32 {
    if(d.count==0u){return d.capacity;}
    return min(d.capacity,read_column(d.count,0u,1u,0u,previous));
}
fn vector3(column:u32,row:u32,previous:bool,absent:vec3<f32>)->vec3<f32>{
    if(column==0u){return absent;}
    return bitcast<vec3<f32>>(vec3(read_column(column,row,3u,0u,previous),
        read_column(column,row,3u,1u,previous),read_column(column,row,3u,2u,previous)));
}
fn rotation(column:u32,row:u32,previous:bool)->vec4<f32>{
    if(column==0u){return vec4(0.,0.,0.,1.);}
    return bitcast<vec4<f32>>(vec4(read_column(column,row,4u,0u,previous),
        read_column(column,row,4u,1u,previous),read_column(column,row,4u,2u,previous),
        read_column(column,row,4u,3u,previous)));
}
fn identity_matrix()->mat4x4<f32>{
    return mat4x4<f32>(vec4(1.,0.,0.,0.),vec4(0.,1.,0.,0.),vec4(0.,0.,1.,0.),vec4(0.,0.,0.,1.));
}
struct Pose {t:vec3<f32>, q:vec4<f32>, valid:bool}
fn matrix(d:DrawRecord,row:u32,previous:bool)->mat4x4<f32>{
    let t=vector3(d.translation,row,previous,vec3(0.));
    let raw=rotation(d.rotation,row,previous);
    let s=vector3(d.scale,row,previous,vec3(1.));
    let length2=dot(raw,raw);
    if(!finite3(t)||!finite3(s)||!finite4(raw)||!finite_f32(length2)||abs(length2-1.)>0.001){
        atomicOr(&placement_errors[0],2u);return identity_matrix();
    }
    var pose=Pose(t,normalize(raw),true);
    if(!previous && d.centre!=0u){pose=apply_pose(d,row,t,pose.q);}
    else if(d.velocity!=0u && d.velocity_elapsed!=0xffffffffu){pose=apply_velocity(d,row,previous,t,pose.q);}
    if(!pose.valid){atomicOr(&placement_errors[0],2u);return identity_matrix();}
    let x=pose.q.x;let y=pose.q.y;let z=pose.q.z;let w=pose.q.w;
    return mat4x4<f32>(
        vec4(vec3(1.-2.*(y*y+z*z),2.*(x*y+w*z),2.*(x*z-w*y))*s.x,0.),
        vec4(vec3(2.*(x*y-w*z),1.-2.*(x*x+z*z),2.*(y*z+w*x))*s.y,0.),
        vec4(vec3(2.*(x*z+w*y),2.*(y*z-w*x),1.-2.*(x*x+y*y))*s.z,0.),
        vec4(pose.t,1.));
}
@compute @workgroup_size(BRIDGE_WIDTH)
fn vork_entry(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let work=(group.y*grid.x+group.x)*BRIDGE_WIDTH+lane;
    if(work>=source_indices[1]){return;}
    let parent_id=draw_for(work);
    let d=draw_at(parent_id);
    let row=work-d.work_start;
    let live=live_rows(d,false);
    if(row==0u){
        if(d.count!=0u && read_column(d.count,0u,1u,0u,false)>d.capacity){atomicOr(&placement_errors[0],1u);}
        commands[d.draw].instances=select(d.rows,min(live,d.rows),d.consecutive!=0u);
    }
    if(row>=d.rows){return;}
    let at=d.source_rows+3u*row;
    let source=source_indices[at];
    let parent=parents[parent_id];
    var value:GpuObject;
    value.opacity=vec2(parent.opacity.x,f32(source_indices[at+1u]));
    value.material_index=parent.material_index.x;
    value.metadata=parent.metadata.xy;
    value.reserved=source_indices[at+2u];
    value.padding=vec2(parent.material_index.y,source);
    var model=parent.model;
    if(source<live){model=parent.model*matrix(d,source,false);}else{value.metadata.y=0u;}
    if(!finite4(model[0])||!finite4(model[1])||!finite4(model[2])||!finite4(model[3])){
        atomicOr(&placement_errors[0],2u);value.metadata.y=0u;model=identity_matrix();
    }
    value.model=affine_rows(model);
    value.next_model=value.model;
    if(d.ids==0u){value.previous_model=value.model;}
    if(source<live){
        let old_live=live_rows(d,true);
        let prior=prior_row(d,source,old_live);
        if(prior<old_live){
            var old_parent=parent_id;
            if(d.ids!=0u){old_parent=source_indices[d.parents+prior];}
            value.previous_model=affine_rows(parents[old_parent].previous_model*matrix(d,prior,true));
        }
    }
    let det=dot(model[0].xyz,cross(model[1].xyz,model[2].xyz));
    if(!finite_f32(det)){atomicOr(&placement_errors[0],2u);}
    if(det==0. || !finite_f32(det)){value.metadata.y=0u;}
    objects[d.object_start+row]=value;
}
@compute @workgroup_size(BRIDGE_WIDTH)
fn map_ids(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let work=(group.y*grid.x+group.x)*BRIDGE_WIDTH+lane;
    if(work>=source_indices[1]){return;}
    let d=draw_at(draw_for(work));
    if(d.map_ids_flag==0u){return;}
    let row=work-d.work_start;
    map_row(d,row,true);
    map_row(d,row,false);
}
