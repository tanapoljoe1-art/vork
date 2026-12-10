//! Table-driven instance placement. The shader depends only on the number of
//! bound pages. Each invocation handles one row of one geometry group.
use super::*;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct DrawRecord {
    work_start: u32,
    draw: u32,
    object_start: u32,
    rows: u32,
    capacity: u32,
    source_rows: u32,
    parents: u32,
    id_table: u32,
    id_slots: u32,
    map_ids: u32,
    consecutive: u32,
    count: u32,
    ids: u32,
    translation: u32,
    rotation: u32,
    scale: u32,
    centre: u32,
    weight: u32,
    receipt: u32,
    next_centre: u32,
    turn: u32,
    velocity: u32,
    velocity_elapsed: u32,
}
const WORDS: usize = std::mem::size_of::<DrawRecord>() / 4;

fn column(words: &mut Vec<u32>, binding: Option<&AttributeBinding>) -> Result<u32> {
    let Some(binding) = binding else { return Ok(0) };
    let at = u32::try_from(words.len())?;
    words.push(u32::try_from(binding.spans.len())?);
    for span in &binding.spans {
        words.extend([span.first, span.count, span.page, span.offset]);
    }
    Ok(at)
}

pub(super) fn records(
    instances: &[Instance],
    draws: &[install::Draw],
    objects: &[Object],
) -> Result<(Vec<u32>, u32, bool)> {
    let mut words = vec![0; 2 + instances.len() * WORDS];
    words[0] = u32::try_from(instances.len())?;
    let mut parents = BTreeMap::new();
    for (parent, i) in instances
        .iter()
        .enumerate()
        .filter(|(_, i)| i.ids.is_some())
    {
        let at = *parents.entry(i.node).or_insert_with(|| {
            let at = words.len();
            words.resize(at + i.capacity as usize, parent as u32);
            at
        });
        for &row in &i.indices {
            words[at + row as usize] = parent as u32;
        }
    }
    let mut tables = BTreeMap::new();
    let mut next_table = 2u64;
    let mut work = 0u32;
    for (parent, i) in instances.iter().enumerate() {
        let range = draws[i.draw].instances.clone();
        let rows = range.end - range.start;
        let source_rows = u32::try_from(words.len())?;
        for (&row, object) in i.indices.iter().zip(range.clone()) {
            let object = &objects[object as usize];
            words.extend([row, object.opacity[1] as u32, object.metadata[2]]);
        }
        let mut record = DrawRecord {
            work_start: work,
            draw: u32::try_from(i.draw)?,
            object_start: range.start,
            rows,
            capacity: i.capacity,
            source_rows,
            consecutive: u32::from(i.indices.iter().copied().eq(0..rows)),
            count: column(&mut words, i.count.as_ref())?,
            ids: column(&mut words, i.ids.as_ref())?,
            translation: column(&mut words, i.trs[0].as_ref())?,
            rotation: column(&mut words, i.trs[1].as_ref())?,
            scale: column(&mut words, i.trs[2].as_ref())?,
            receipt: u32::MAX,
            velocity: column(&mut words, i.velocity.as_ref())?,
            velocity_elapsed: i
                .velocity_elapsed
                .map(u32::try_from)
                .transpose()?
                .unwrap_or(u32::MAX),
            ..Default::default()
        };
        if i.ids.is_some() {
            record.parents = u32::try_from(parents[&i.node])?;
            let slots = 2 * u64::from(i.capacity).next_power_of_two();
            record.map_ids = u32::from(!tables.contains_key(&i.node));
            record.id_table = u32::try_from(*tables.entry(i.node).or_insert_with(|| {
                let at = next_table;
                next_table += 2 * (slots + 1);
                at
            }))?;
            record.id_slots = u32::try_from(slots)?;
        }
        if let Some(pose) = &i.shutter_pose {
            record.centre = column(&mut words, Some(&pose.centre))?;
            record.weight = pose.weight.try_into()?;
            record.receipt = pose
                .receipt
                .map(u32::try_from)
                .transpose()?
                .unwrap_or(u32::MAX);
            record.next_centre = pose.next_centre.try_into()?;
            record.turn = pose.turn.try_into()?;
        }
        work = work
            .checked_add(
                if record.map_ids != 0 {
                    rows.max(i.capacity)
                } else {
                    rows
                }
                .max(1),
            )
            .context("instance placement row limit")?;
        let start = 2 + parent * WORDS;
        words[start..start + WORDS]
            .copy_from_slice(bytemuck::cast_slice(std::slice::from_ref(&record)));
    }
    words[1] = work;
    Ok((
        words,
        work.div_ceil(constants::PROGRAM_WORKGROUP).max(1),
        !tables.is_empty(),
    ))
}

pub(super) fn shader(code: &mut String, pages: usize, shutter_pose: bool) -> Result<()> {
    writeln!(
        code,
        "const DRAW_WORDS:u32={WORDS}u; const BRIDGE_WIDTH:u32={}u;",
        constants::PROGRAM_WORKGROUP
    )?;
    code.push_str(crate::row_identity::HASH);
    code.push_str("fn load_page(page:u32, word:u32, previous:bool)->u32 { switch page {");
    for i in 0..pages {
        writeln!(
            code,
            "case {i}u: {{ if(previous) {{return previous_{i}[word];}} return current_{i}[word]; }}"
        )?;
    }
    code.push_str("default: {return 0u;} } }\n");
    code.push_str(include_str!("instance_bridge.wgsl"));
    if shutter_pose {
        code.push_str(include_str!("instance_bridge_pose.wgsl"));
        code.push_str("fn apply_velocity(d:DrawRecord,i:u32,previous:bool,t:vec3<f32>,q:vec4<f32>)->Pose {let sub_dt=bitcast<f32>(pose_upper[d.velocity_elapsed+select(0u,1u,previous)]);if(sub_dt!=0.){let v=vector3(d.velocity,i,previous,vec3(0.));if(finite3(v)){return Pose(t+v*sub_dt,q,true);}}return Pose(t,q,true);}\n");
    } else {
        code.push_str("fn apply_pose(d:DrawRecord,i:u32,t:vec3<f32>,q:vec4<f32>)->Pose {return Pose(t,q,true);}\n");
        code.push_str("fn apply_velocity(d:DrawRecord,i:u32,previous:bool,t:vec3<f32>,q:vec4<f32>)->Pose {return Pose(t,q,true);}\n");
    }
    let existing = "read_column(d.ids,entry-1u,1u,0u,previous)";
    let claim = crate::row_identity::claim_at(
        "placement_errors",
        "base",
        "d.id_slots",
        "live",
        existing,
        "atomicOr(&placement_errors[0],4u);",
    );
    writeln!(
        code,
        "fn map_row(d:DrawRecord,row:u32,previous:bool) {{let live=live_rows(d,previous); if(row>=live) {{return;}} let base=select(d.id_table+d.id_slots+1u,d.id_table,previous); let id=read_column(d.ids,row,1u,0u,previous); {claim} }}"
    )?;
    let lookup = crate::row_identity::lookup_at(
        "placement_errors",
        "d.id_table",
        "d.id_slots",
        "live",
        "read_column(d.ids,entry-1u,1u,0u,true)",
        "return entry-1u;",
    );
    writeln!(
        code,
        "fn prior_row(d:DrawRecord,row:u32,live:u32)->u32 {{if(d.ids==0u) {{return row;}} let id=read_column(d.ids,row,1u,0u,false); {lookup} return 0xffffffffu;}}"
    )?;
    Ok(())
}
