//! Subdivision cache streams decode directly from the verified mapping into
//! their retained arrays. Each variable-length stream carries its element count.
use super::*;
use crate::disk_cache::{StreamEncoder, StreamReader};
use std::io;
#[cfg(test)]
use std::io::Write;

fn encode_stream(result: &Baked, dst: &mut StreamEncoder<'_>) -> io::Result<()> {
    let r = &result.refinement;
    let p = &r.plan;
    dst.write_count(p.stencils.len())?;
    for row in &p.stencils {
        dst.write_count(row.len())?;
        for &(id, weight) in row {
            dst.write_u32(id)?;
            dst.write_f32(weight)?;
        }
    }
    dst.write_array(&p.indices)?;
    dst.write_array(&p.primitive_ids)?;
    dst.write_array(&p.normal_vertices)?;
    dst.write_array(&r.positions)?;
    dst.write_array(&r.input_indices)?;
    dst.write_u8(u8::from(r.input_faces.is_some()))?;
    if let Some(faces) = r.input_faces.as_ref() {
        dst.write_array(faces)?;
    }
    dst.write_array(&r.input_vertex_ids)?;
    dst.write_array(&r.uv)?;
    dst.write_array(&r.tangent_faces)?;
    let g = &result.geometry;
    dst.write_array(&g.vertices)?;
    dst.write_array(&g.vertex_ids)?;
    dst.write_array(&g.indices)?;
    dst.write_array(&g.primitive_ids)?;
    dst.write_bytes(bytemuck::bytes_of(&[
        g.bounds.0.to_array(),
        g.bounds.1.to_array(),
    ]))?;
    dst.write_u8(g.uv_sets)?;
    dst.write_count(g.attributes.len())?;
    for (name, rows) in &g.attributes {
        dst.write_array(name.as_bytes())?;
        dst.write_array(rows)?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn encode(result: &Baked, mut dst: impl Write) -> io::Result<()> {
    encode_stream(result, &mut StreamEncoder::writer(&mut dst, "subdivision cache"))
}

pub(super) fn write(path: &Path, baked: &Baked, budget: &Budget) -> Result<()> {
    disk_cache::write_stream(path, "subdivision cache publication", budget, |dst| {
        encode_stream(baked, dst)
    })
}

pub(super) fn decode<'a>(
    bytes: &[u8],
    room: &'a Budget,
    output: &mut Reservation<'a>,
) -> Result<Baked> {
    const STREAM: &str = "subdivision cache stream";
    let mut src = StreamReader::new(bytes, "subdivision cache");
    let mut owner = Phase::default().reserve(room, "subdivision cache result")?;
    let n = src.count()?;
    ensure!(n <= src.remaining() / 8, "short stencil table");
    let mut rows = room.buffer("subdivision cache stencil descriptors", n)?;
    for _ in 0..n {
        rows.push(src.stream(room, &mut owner, STREAM, 8, |b| {
            (
                u32::from_le_bytes(b[..4].try_into().unwrap()),
                f32::from_le_bytes(b[4..].try_into().unwrap()),
            )
        })?);
    }
    let plan = Plan {
        stencils: rows.retain(&mut owner),
        indices: src.retained_array(room, &mut owner, STREAM)?,
        primitive_ids: src.retained_array(room, &mut owner, STREAM)?,
        normal_vertices: src.retained_array(room, &mut owner, STREAM)?,
    };
    let positions = src.retained_array(room, &mut owner, STREAM)?;
    let input_indices = src.retained_array(room, &mut owner, STREAM)?;
    let input_faces = match src.take(1)?[0] {
        0 => None,
        1 => Some(src.retained_array(room, &mut owner, STREAM)?),
        _ => anyhow::bail!("invalid subdivision face tag"),
    };
    let refinement = Refinement {
        plan,
        positions,
        input_indices,
        input_faces,
        input_vertex_ids: src.retained_array(room, &mut owner, STREAM)?,
        uv: src.retained_array(room, &mut owner, STREAM)?,
        tangent_faces: src.retained_array(room, &mut owner, STREAM)?,
    };
    let vertices = src.retained_array(room, &mut owner, STREAM)?;
    let vertex_ids = src.retained_array(room, &mut owner, STREAM)?;
    let indices = src.retained_array(room, &mut owner, STREAM)?;
    let primitive_ids = src.retained_array(room, &mut owner, STREAM)?;
    let bounds: [[f32; 3]; 2] = bytemuck::pod_read_unaligned(src.take(24)?);
    let uv_sets = src.take(1)?[0];
    let n = src.count()?;
    ensure!(n <= src.remaining() / 16, "short subdivision attribute table");
    let mut entries = room.buffer("subdivision cache attribute descriptors", n)?;
    for _ in 0..n {
        let name = src.string(room, &mut owner, STREAM)?;
        entries.push((name, src.retained_array(room, &mut owner, STREAM)?));
    }
    ensure!(
        src.is_empty() && entries.windows(2).all(|p| p[0].0 < p[1].0),
        "invalid subdivision attribute table"
    );
    let geometry = crate::geometry::Geometry {
        point_centers: vec![],
        point_widths: vec![],
        point_normals: Vec::new(),
        shared_point_shape: false,
        adaptive_point_lod: false,
        refinement: None,
        vertices,
        vertex_ids,
        indices,
        primitive_ids,
        bounds: (bounds[0].into(), bounds[1].into()),
        uv_sets,
        attributes: vork_std::modelling::Named::from_unique_entries(entries.retain(&mut owner)),
    };
    refinement.validate_topology()?;
    let count = refinement.plan.stencils.len();
    ensure!(
        (refinement.plan.normal_vertices.is_empty()
            || refinement.plan.normal_vertices.len() == count)
            && refinement
                .plan
                .normal_vertices
                .iter()
                .all(|&i| (i as usize) < count),
        "invalid subdivision normal correspondence"
    );
    ensure!(
        (refinement.tangent_faces.is_empty() || refinement.tangent_faces.len() == count)
            && refinement.tangent_faces.iter().enumerate().all(|(row, &face)| {
                matches!(face, NO_AUTHORED_FRAME | TRANSPORT_WITH_NORMAL)
                    || refinement.plan.indices.chunks_exact(3).nth(face as usize)
                        .is_some_and(|corners| corners.contains(&(row as u32)))
            }),
        "invalid subdivision tangent correspondence"
    );
    ensure!(
        geometry.vertices.len() == count
            && refinement.uv.len() == count
            && geometry.attributes.values().all(|rows| rows.len() == count)
            && geometry.indices == refinement.plan.indices,
        "cached subdivision output violates its topology/domain contract"
    );
    owner.transfer(output);
    Ok(Baked {
        refinement,
        geometry,
    })
}
