//! The modelling cache carries lengths alongside each packed stream. An entry
//! is mapped and verified by the store. Decoding allocates only final arrays.
use super::*;
use crate::disk_cache::{StreamEncoder, StreamReader};
use vork_std::modelling::{Channels, MissingChannels};

fn encode(mesh: &Mesh, dst: &mut StreamEncoder<'_>) -> std::io::Result<()> {
    dst.write_u32(mesh.slot_count)?;
    dst.write_array(&mesh.positions)?;
    dst.write_array(&mesh.vertex_ids)?;
    dst.write_array(&mesh.faces)?;
    dst.write_array(&mesh.slots)?;
    dst.write_count(mesh.channels.len())?;
    for (name, channel) in mesh.channels.iter() {
        dst.write_array(name.as_bytes())?;
        dst.write_count(channel.width)?;
        dst.write_array(&channel.values)?;
    }
    dst.write_count(mesh.missing.len())?;
    for (name, slots) in mesh.missing.iter() {
        dst.write_array(name.as_bytes())?;
        dst.write_array(slots)?;
    }
    Ok(())
}

pub(super) fn write(path: &Path, mesh: &Mesh, budget: &Budget) -> Result<()> {
    disk_cache::write_stream(path, "modelling cache publication", budget, |dst| {
        encode(mesh, dst)
    })
}

fn decode<'a>(bytes: &[u8], budget: &'a Budget) -> Result<OwnedMesh<'a>> {
    const STREAM: &str = "cached modelling stream";
    const NAME: &str = "cached modelling channel name";
    let mut src = StreamReader::new(bytes, "modelling cache");
    let mut owner = Phase::default().reserve(budget, "cached modelling result")?;
    let slot_count = u32::from_le_bytes(src.take(4)?.try_into()?);
    let positions = src.retained_array(budget, &mut owner, STREAM)?;
    let vertex_ids = src.retained_array(budget, &mut owner, STREAM)?;
    let faces = src.retained_array(budget, &mut owner, STREAM)?;
    let slots = src.retained_array(budget, &mut owner, STREAM)?;
    ensure!(
        faces.len() == slots.len()
            && (vertex_ids.is_empty() || vertex_ids.len() == positions.len()),
        "invalid cached mesh domains"
    );
    let count = src.count()?;
    ensure!(count <= src.remaining() / 24, "short cached channel table");
    let mut channels = budget.buffer("cached modelling channel descriptors", count)?;
    for _ in 0..count {
        let name = src.string(budget, &mut owner, NAME)?;
        let width = src.count()?;
        ensure!((1..=4).contains(&width), "invalid cached channel width");
        let values = src.retained_array(budget, &mut owner, STREAM)?;
        ensure!(
            values.len() == positions.len(),
            "invalid cached channel length"
        );
        channels.push((name, Channel { width, values }));
    }
    let count = src.count()?;
    ensure!(count <= src.remaining() / 16, "short cached slot table");
    let mut missing = budget.buffer("cached modelling missing channels", count)?;
    for _ in 0..count {
        let name = src.string(budget, &mut owner, NAME)?;
        let slots = src.retained_array(budget, &mut owner, STREAM)?;
        missing.push((name, slots));
    }
    ensure!(src.is_empty(), "trailing cached mesh data");
    ensure!(
        channels.windows(2).all(|w| w[0].0 < w[1].0) && missing.windows(2).all(|w| w[0].0 < w[1].0),
        "unordered cached channel names"
    );
    let channels = Channels::from_unique_entries(channels.retain(&mut owner));
    let missing = MissingChannels::from_unique_entries(missing.retain(&mut owner));
    Ok((
        Mesh {
            positions,
            vertex_ids,
            faces,
            slots,
            slot_count,
            channels,
            missing,
        },
        owner,
    ))
}

pub(super) fn read<'a>(path: &Path, budget: &'a Budget) -> Result<Option<OwnedMesh<'a>>> {
    let Some(bytes) = disk_cache::read_mapped(path) else {
        return Ok(None);
    };
    match decode(&bytes, budget) {
        Ok(hit) => Ok(Some(hit)),
        Err(error) if error.is::<vork_limits::host::Error>() => Err(error),
        Err(_) => Ok(None),
    }
}

#[cfg(all(test, target_os = "linux", target_env = "gnu"))]
mod tests {
    use super::*;
    mod heap {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../vork-mesh/tests/support/host-allocation/measure.rs"
        ));
    }

    #[test]
    fn cached_mesh_restores_only_admitted_arrays() {
        heap::isolated(
            "modelling::cache::tests::cached_mesh_restores_only_admitted_arrays",
            |heap| {
                let mesh = Mesh {
                    positions: vec![[1., 2., 3.]; 8192],
                    vertex_ids: Vec::new(),
                    faces: vec![[0, 1, 2]],
                    slots: vec![0],
                    slot_count: 1,
                    channels: [(
                        "NORMAL".to_owned(),
                        Channel {
                            width: 3,
                            values: vec![[0., 0., 1., 0.]; 8192],
                        },
                    )]
                    .into(),
                    missing: Default::default(),
                };
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("mesh.entry");
                write(&path, &mesh, &Budget::new(usize::MAX)).unwrap();
                let limit = Budget::new(usize::MAX);
                let baseline = heap.baseline();
                let (cached, charge) = read(&path, &limit).unwrap().unwrap();
                let retained = heap.read().0 - baseline;
                assert_eq!(usize::MAX - limit.available(), retained);
                assert_eq!(cached.channels.get("NORMAL").unwrap().values.len(), 8192);
                drop((cached, charge));
                assert_eq!(heap.read().0, baseline);
                let fits = Budget::new(retained);
                drop(read(&path, &fits).unwrap().unwrap());
                let small = Budget::new(retained - 1);
                assert!(
                    read(&path, &small)
                        .err()
                        .unwrap()
                        .is::<vork_limits::host::Error>()
                );
                assert_eq!(small.available(), retained - 1);
                let tiny = Budget::new(4096);
                let baseline = heap.baseline();
                let error = read(&path, &tiny).err().unwrap();
                assert!(error.is::<vork_limits::host::Error>());
                assert!(heap.read().1 - baseline < 4096);
                drop(error);
                assert_eq!(heap.read().0, baseline);
            },
        );
    }
}
