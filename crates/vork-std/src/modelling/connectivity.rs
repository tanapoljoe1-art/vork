use super::*;
use vork_limits::host::{Array, Budget};
use vork_manifold::{Defect, Invalid};

struct Components<'a>(Array<'a, usize>);
impl Components<'_> {
    fn root(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }
    fn join(&mut self, a: usize, b: usize) {
        let x = self.root(a);
        let y = self.root(b);
        self.0[x.max(y)] = x.min(y);
    }
}

fn place(mesh: &Mesh, t: &[u32; 3]) -> String {
    let p = t.map(|v| mesh.positions[v as usize]);
    format!(
        "{:?}",
        std::array::from_fn::<f32, 3, _>(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.)
    )
}

/// Retained welded points and indexed triangles passed to the validator.
pub(super) fn destinations(phase: &mut vork_limits::host::Phase, points: usize, faces: usize) -> Result<(vork_limits::host::Entry<DVec3>, vork_limits::host::Entry<[usize; 3]>)> {
    Ok((phase.array(points)?, phase.array(faces)?))
}

pub(super) fn topology_in<'a>(
    mesh: &Mesh,
    room: &'a Budget,
) -> Result<(Array<'a, DVec3>, Array<'a, [usize; 3]>)> {
    let vertices = mesh.positions.len();
    ensure!(
        mesh.vertex_ids.is_empty() || mesh.vertex_ids.len() == vertices,
        "source vertex identity count differs from position count"
    );
    let mut groups = Components(room.array("mesh vertex components", vertices, |i| i)?);
    {
        let mut by_id = room.array("mesh source identities", mesh.vertex_ids.len(), |i| {
            (mesh.vertex_ids[i], i)
        })?;
        by_id.sort_unstable();
        for group in by_id.chunk_by(|a, b| a.0 == b.0) {
            let (id, first) = group[0];
            for &(_, i) in &group[1..] {
                ensure!(
                    mesh.positions[i] == mesh.positions[first],
                    "source vertex {id} has inconsistent split positions"
                );
                groups.join(i, first);
            }
        }
    }
    let key = |i: usize| mesh.positions[i].map(|x| if x == 0. { 0 } else { x.to_bits() });
    let mut uses = room.array("mesh referenced vertices", vertices, |_| false)?;
    let corners = mesh
        .faces
        .len()
        .checked_mul(3)
        .context("too many mesh sides")?;
    struct Side {
        endpoints: [[u32; 3]; 2],
        corner: usize,
        a: usize,
        b: usize,
    }
    let mut edges = room.buffer("mesh edge uses", corners)?;
    let mut soup = true;
    for (f, t) in mesh.faces.iter().enumerate() {
        ensure!(
            t.iter().all(|&v| (v as usize) < vertices),
            "triangle {f} has an out-of-range vertex"
        );
        for k in 0..3 {
            let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
            soup &= !std::mem::replace(&mut uses[groups.root(a)], true);
            let (p, q) = (key(a), key(b));
            if p == q {
                return Err(Invalid::new(
                    Defect::Degenerate,
                    format!("triangle at {} has a zero-length edge", place(mesh, t)),
                    "replace the degenerate face",
                    vec![f],
                )
                .into());
            }
            edges.push(Side {
                endpoints: [p.min(q), p.max(q)],
                corner: f * 3 + k,
                a,
                b,
            });
        }
    }
    drop(uses);
    // The corner ordinal preserves encounter order within each geometric edge.
    edges.sort_unstable_by_key(|s| (s.endpoints, s.corner));
    for users in edges.chunk_by(|a, b| a.endpoints == b.endpoints) {
        let (a, b) = (users[0].a, users[0].b);
        let forward = users.iter().filter(|s| key(s.a) == key(a)).count();
        if users.len() != 2 || forward != 1 {
            return Err(Invalid::new(
                Defect::Open,
                format!(
                    "edge from {:?} to {:?} has {forward} forward and {} reverse faces",
                    mesh.positions[a],
                    mesh.positions[b],
                    users.len() - forward
                ),
                "close the boundary and orient its two incident faces oppositely",
                vec![],
            )
            .into());
        }
        let (d, c) = (users[1].a, users[1].b);
        if soup
            || mesh
                .channels
                .values()
                .any(|ch| ch.values[a] != ch.values[c] || ch.values[b] != ch.values[d])
        {
            groups.join(a, c);
            groups.join(b, d);
        }
    }
    // Validate after all permitted joins. This reuses the sorted pairs.
    for pair in edges.chunks_exact(2) {
        let (a, b) = (pair[0].a, pair[0].b);
        let (d, c) = (pair[1].a, pair[1].b);
        ensure!(
            groups.root(a) == groups.root(c) && groups.root(b) == groups.root(d),
            "edge from {:?} to {:?} coincides with a disconnected indexed boundary; join the source topology explicitly",
            mesh.positions[a],
            mesh.positions[b]
        );
    }
    drop(edges);
    let mut ids = room.array("mesh component numbers", vertices, |_| usize::MAX)?;
    let mut count = 0;
    let mut phase = vork_limits::host::Phase::default();
    let (_, faces) = destinations(&mut phase, 0, mesh.faces.len())?;
    let triangles = phase.reserve(room, "mesh topology triangles")?.fill(faces, |f| {
        mesh.faces[f].map(|v| {
            let id = &mut ids[groups.root(v as usize)];
            if *id == usize::MAX {
                *id = count;
                count += 1;
            }
            *id
        })
    })?;
    // Preserve the position of the first corner encountered for each component.
    let mut phase = vork_limits::host::Phase::default();
    let (rows, _) = destinations(&mut phase, count, 0)?;
    let mut points = phase.reserve(room, "mesh topology points")?.fill(rows, |_| DVec3::ZERO)?;
    let mut written = 0;
    for (face, triangle) in mesh.faces.iter().zip(triangles.iter()) {
        for (&v, &id) in face.iter().zip(triangle) {
            if written == id {
                points[written] = DVec3::from_array(mesh.positions[v as usize].map(f64::from));
                written += 1;
            }
        }
    }
    Ok((points, triangles))
}
