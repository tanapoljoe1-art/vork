//! Native and interchange readers share exact hold semantics. Standard files
//! are addressed by ordinal; output names never form filesystem paths.
use super::*;
use std::{
    ffi::OsString,
    path::PathBuf,
    process::{Command, Stdio},
};

#[derive(Serialize, Deserialize)]
struct Entry {
    #[serde(with = "timestamp")]
    time: Time,
    topology: Topology,
    arrays: Vec<Array>,
    file: u64,
}
#[derive(Serialize, Deserialize)]
struct Manifest {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    clocks: BTreeMap<String, Clock>,
    version: u32,
    generation: String,
    outputs: BTreeMap<String, Vec<Entry>>,
}

fn executable() -> Result<OsString> {
    if let Some(path) = std::env::var_os("VORK_TAKE_IO") {
        return Ok(path);
    }
    let path = std::env::current_exe()?
        .canonicalize()?
        .with_file_name(format!("vork-take-io{}", std::env::consts::EXE_SUFFIX));
    ensure!(
        path.is_file(),
        "install the take I/O helper beside vork or set VORK_TAKE_IO"
    );
    Ok(path.into_os_string())
}

impl Entry {
    fn path(&self, directory: &Path) -> PathBuf {
        directory.join(format!("{:08}", self.file))
    }

    fn run(
        &self,
        directory: &Path,
        name: &str,
        input: Option<&[(Array, Vec<u8>)]>,
    ) -> Result<Vec<u8>> {
        let mode = if input.is_some() { "encode" } else { "decode" };
        let mut child = Command::new(executable()?)
            .arg(mode)
            .arg(self.path(directory))
            .stdin(Stdio::piped())
            .stdout(if input.is_some() {
                Stdio::null()
            } else {
                Stdio::piped()
            })
            .stderr(Stdio::inherit())
            .spawn()
            .context("start take I/O helper")?;
        let write = (|| -> Result<()> {
            let mut pipe = child.stdin.take().context("take helper input")?;
            serde_json::to_writer(
                &mut pipe,
                &serde_json::json!({"name":name,"seconds":self.time.as_f64(),
                "topology":self.topology,"arrays":self.arrays}),
            )?;
            pipe.write_all(b"\n")?;
            if let Some(columns) = input {
                for (_, data) in columns {
                    pipe.write_all(data)?;
                }
            }
            Ok(())
        })();
        let output = child.wait_with_output()?;
        ensure!(
            output.status.success(),
            "take I/O helper {mode} failed for {name} at {}: {}",
            self.time,
            output.status
        );
        write?;
        Ok(output.stdout)
    }
}

pub fn export(source: &Path, destination: &Path) -> Result<()> {
    let reader = Reader::open_archive(source)?;
    ensure!(
        !destination.try_exists()?,
        "take export destination already exists"
    );
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temporary = tempfile::tempdir_in(parent)?;
    let mut manifest = Manifest {
        clocks: reader.clocks().clone(),
        version: 1,
        generation: reader.generation().into(),
        outputs: Default::default(),
    };
    let mut file = 0u64;
    for name in reader.outputs().map(String::from).collect::<Vec<_>>() {
        let mut entries = Vec::new();
        let times = reader.sample_times(&name)?.collect::<Vec<_>>();
        for time in times {
            let sample = reader.read(&name, &Germ::point(time.exact()))?;
            ensure!(!matches!(sample.topology, Topology::Instances { .. } | Topology::InstanceRows | Topology::Curves { .. }),
                "take output {name} contains instance or curve rows; use the native .vtake archive");
            let entry = Entry {
                time,
                file,
                topology: sample.topology,
                arrays: sample.arrays.iter().map(|(a, _)| a.clone()).collect(),
            };
            entry.run(temporary.path(), &name, Some(&sample.arrays))?;
            entries.push(entry);
            file += 1;
        }
        manifest.outputs.insert(name, entries);
    }
    let index = File::create(temporary.path().join("index.json"))?;
    serde_json::to_writer(&index, &manifest)?;
    index.sync_all()?;
    // Windows cannot rename the staging directory while its index is open.
    drop(index);
    std::fs::rename(temporary.path(), destination)?;
    Ok(())
}

/// Files named by an interchange take, including the manifest itself.
pub fn input_paths(base: &Path) -> Result<Vec<PathBuf>> {
    let index_path = base.join("index.json");
    let index: Manifest = serde_json::from_reader(std::io::BufReader::new(File::open(&index_path)?))?;
    let mut files = vec![index_path];
    files.extend(index.outputs.values().flatten().map(|entry| entry.path(base)));
    Ok(files)
}

pub struct Interchange {
    base: PathBuf,
    index: Manifest,
}

impl Interchange {
    pub fn open(base: &Path, generation: &str) -> Result<Self> {
        // Buffered and streamed, so a malformed manifest is refused at its first
        // bad byte without reading the whole file.
        let index: Manifest =
            serde_json::from_reader(std::io::BufReader::new(File::open(base.join("index.json"))?))?;
        ensure!(
            index.version == 1 && !generation.is_empty() && index.generation == generation,
            "invalid take version or generation"
        );
        check_clocks(&index.clocks, &index.outputs)?;
        for samples in index.outputs.values() {
            ensure!(
                !samples.is_empty() && samples.windows(2).all(|p| p[0].time < p[1].time),
                "invalid interchange sample times"
            );
        }
        Ok(Self {
            base: base.into(),
            index,
        })
    }
    pub fn held_time(&self, name: &str, time: &Germ) -> Result<Time> {
        let samples = self
            .index
            .outputs
            .get(name)
            .context("unknown take output")?;
        Ok(samples[held_index(samples, time, |s| s.time)].time)
    }
    pub fn elapsed_in_interval(&self, name: &str, at: &Germ) -> Result<f32> {
        let samples = self
            .index
            .outputs
            .get(name)
            .context("unknown take output")?;
        crate::interval_elapsed(samples, self.index.clocks.get(name), at, |s| s.time)
    }
    pub fn hold(&self, name: &str, at: &Germ) -> Result<Hold> {
        let samples = self.index.outputs.get(name).context("unknown take output")?;
        Ok(hold(samples, self.index.clocks.get(name), at, |s| (s.time, &s.topology)))
    }
    pub fn read(&self, name: &str, time: &Germ) -> Result<Snapshot> {
        let samples = self
            .index
            .outputs
            .get(name)
            .context("unknown take output")?;
        let entry = &samples[held_index(samples, time, |s| s.time)];
        let bytes = entry.run(&self.base, name, None)?;
        let mut remaining = bytes.as_slice();
        let mut arrays = Vec::new();
        let mut columns = entry.arrays.clone();
        if matches!(entry.topology, Topology::SparseVolume { .. }) {
            for array in &mut columns {
                let (count, rest) = remaining.split_at_checked(8).context("truncated sparse channel header")?;
                array.count = u64::from_le_bytes(count.try_into()?);
                remaining = rest;
            }
        }
        for array in columns {
            let size = usize::try_from(array.bytes()?)?;
            ensure!(size <= remaining.len(), "truncated interchange column");
            arrays.push((array, remaining[..size].to_vec()));
            remaining = &remaining[size..];
        }
        ensure!(remaining.is_empty(), "unexpected interchange payload");
        Ok(Snapshot {
            time: entry.time,
            topology: entry.topology.clone(),
            arrays,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the host vork-take-io helper"]
    fn reopen_standard_files_at_sided_subframe() -> Result<()> {
        let temporary = tempfile::tempdir()?;
        let take = temporary.path().join("water.vtake");
        let export_dir = temporary.path().join("export");
        let mut writer = Writer::new(temporary.path(), "g".into())?;
        let last = Time::new(1, 96)?;
        let topology = Topology::Grid {
            dimensions: [3; 3],
            grid_to_world: [
                0.5, 0., 0., 0., 0., 0.25, 0., 0., 0., 0., 0.1, 0., 2., -3., 4., 1.,
            ],
        };
        let field = Array {
            scalar: Scalar::F32,
            components: 1,
            count: 27,
            semantic: "phi".into(),
        };
        let mut values: Vec<_> = (0..27).flat_map(|_| 0.4f32.to_le_bytes()).collect();
        for (time, distance) in [(Time::ZERO, -0.1f32), (last, -0.2)] {
            values[52..56].copy_from_slice(&distance.to_le_bytes());
            writer.append("water", time, topology.clone(), &[(field.clone(), &values)])?;
        }
        writer.publish(&take)?;
        export(&take, &export_dir)?;
        let mut reader = Playback::open(&export_dir, "g")?;
        for (at, held, distance) in [
            (Germ::point(last.exact()), last, -0.2f32),
            (Germ::left(last.exact()), Time::ZERO, -0.1),
        ] {
            assert_eq!(reader.held_time("water", &at)?, held);
            let snapshot = reader.read("water", &at)?;
            assert_eq!(snapshot.time, held);
            values[52..56].copy_from_slice(&distance.to_le_bytes());
            assert_eq!(snapshot.arrays[0].1, values);
        }
        Ok(())
    }

    #[test]
    fn export_refuses_instance_and_curve_outputs() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let id = Array { scalar: Scalar::U32, components: 1, count: 1, semantic: "ids".into() };
        let bytes = 0u32.to_le_bytes();
        for (name, topology) in [
            ("rigid_pieces_0", Topology::Instances { certified: true }),
            ("sparks_instances", Topology::InstanceRows),
            ("hair_guides", Topology::Curves { basis: CurveBasis::Centripetal }),
        ] {
            let take = dir.path().join(format!("{name}.vtake"));
            let out = dir.path().join(format!("{name}_export"));
            let mut writer = Writer::new(dir.path(), "g".into())?;
            writer.append(name, Time::ZERO, topology, &[(id.clone(), &bytes)])?;
            writer.publish(&take)?;
            let err = export(&take, &out).expect_err("instance and curve outputs must be refused");
            let message = format!("{err:#}");
            assert!(
                message.contains(name)
                    && message.contains("instance or curve rows")
                    && message.contains("native .vtake archive"),
                "{message}"
            );
            assert!(!out.exists(), "refused export must not create destination {out:?}");
        }
        Ok(())
    }
}
