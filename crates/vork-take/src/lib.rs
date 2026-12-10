//! Immutable take archives. Little-endian packed arrays precede a seekable footer index.
pub mod interchange;
mod rigid_delta;
mod rigid_intervals;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Seek, SeekFrom, Write},
    path::Path,
};
use tempfile::NamedTempFile;
use vork_time::{Time, exact::Germ};

const MAGIC: &[u8; 8] = b"VTAKE001";
const COMPACT_MAGIC: &[u8; 8] = b"VTAKE002";
const KEYFRAME_INTERVAL: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Scalar {
    F32,
    U32,
    I32,
}

// The index types below declare serialized fields in ascending key order so
// publication can stream the canonical JSON. Dynamic maps use BTreeMap or
// the shared sorted-value adapter.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Array {
    pub components: u8,
    pub count: u64,
    pub scalar: Scalar,
    pub semantic: String,
}
impl Array {
    fn bytes(&self) -> Result<u64> {
        ensure!(
            (1..=16).contains(&self.components),
            "invalid component count"
        );
        self.count
            .checked_mul(u64::from(self.components) * 4)
            .context("array length overflow")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurveBasis {
    Centripetal,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TopologyKind {
    Triangles,
    Points,
    Curves,
    Instances,
    InstanceRows,
    Grid,
    SparseVolume,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Topology {
    Triangles,
    Points,
    Curves { basis: CurveBasis },
    /// Instance rows with stable identities, a mesh origin, a rotation and a centre of mass.
    /// The interval receipt says whether the advance ending at this sample was certified.
    Instances { certified: bool },
    /// Each array is a complete NanoVDB grid, stored as little-endian u32 words.
    SparseVolume {
        ambient_kelvin: Option<f32>,
        dimensions: [u32;3],
        grid_to_world: [f64;16],
    },
    Grid {
        dimensions: [u32; 3],
        grid_to_world: [f64; 16],
    },
    /// Compute-driven instance rows (fixed-count or counted live prefix), with optional IDs.
    InstanceRows,
}

impl Topology {
    pub fn kind(&self) -> TopologyKind {
        match self {
            Self::Triangles => TopologyKind::Triangles,
            Self::Points => TopologyKind::Points,
            Self::Curves { .. } => TopologyKind::Curves,
            Self::Instances { .. } => TopologyKind::Instances,
            Self::InstanceRows => TopologyKind::InstanceRows,
            Self::Grid { .. } => TopologyKind::Grid,
            Self::SparseVolume { .. } => TopologyKind::SparseVolume,
        }
    }
}

/// Column statistics aggregated across all samples of one take output from the index alone.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnSummary {
    pub components: u8,
    pub max_count: u64,
    pub min_count: u64,
    pub samples_present: usize,
    pub scalar: Scalar,
}

/// Metadata summary for one output stream in a take archive, computed without reading payloads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputSummary {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clock: Option<Clock>,
    pub columns: BTreeMap<String, ColumnSummary>,
    #[serde(with = "timestamp")]
    pub first_time: Time,
    #[serde(with = "timestamp")]
    pub last_time: Time,
    pub samples: usize,
    pub topology: TopologyKind,
    /// True when any column's element count or presence changes across samples
    /// (for example remeshed triangles, dynamic curves, or counted particles).
    pub varying_counts: bool,
    /// True when sample topology kind or a column's scalar/component schema changes across samples.
    pub varying_schema: bool,
}

/// Metadata summary of a take archive derived strictly from its footer index (zero payload reads).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArchiveSummary {
    /// Committed non-empty event batches per source (index-only count, not individual event rows).
    pub event_batches: BTreeMap<String, usize>,
    pub generation: String,
    pub outputs: BTreeMap<String, OutputSummary>,
    pub rigid_uncertified: BTreeMap<String, UncertifiedSummary>,
    pub simulation_notices: usize,
}

/// A runtime simulation callback notice, with its authored context.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimulationNotice {
    pub code: String,
    #[serde(serialize_with = "serialize_notice_details")]
    pub details: serde_json::Value,
    pub message: String,
}

fn serialize_notice_details<S: serde::Serializer>(
    value: &serde_json::Value,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serde_json::SortedValue(value).serialize(serializer)
}

/// An interval whose two end poses do not certify interpolation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigidInterval {
    pub islands: Vec<RigidIsland>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<RigidNotice>,
    pub outputs: Vec<String>,
    pub solver: String,
    pub sweeps: u32,
    /// The committed tick at the end of this interval.
    pub tick: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigidIsland {
    pub bodies: Vec<u32>,
    /// The solver row of the island's root body.
    pub id: u32,
    /// The witness rows can include a prescribed collider.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub limiting_elements: Vec<u32>,
    pub sweeps: u32,
    /// Seconds the island advanced past its last certificate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uncertified_seconds: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum RigidNotice {
    RigidSweepsExhausted { island: u32 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Span {
    array: Array,
    offset: u64,
    /// Ordered (offset, length) patches against the dense column at offset.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    patches: Vec<(u64, u64)>,
}

struct PreviousColumn {
    bytes: Vec<u8>,
    span: Span,
    patch_bytes: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct Sample {
    columns: Vec<Span>,
    #[serde(with = "timestamp")]
    time: Time,
    topology: Topology,
}
mod timestamp {
    use super::Time;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(time: &Time, s: S) -> Result<S::Ok, S::Error> {
        [time.numerator(), time.denominator()].serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Time, D::Error> {
        let [num, den] = <[i64; 2]>::deserialize(d)?;
        Time::new(num, den).map_err(serde::de::Error::custom)
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct UncertifiedSummary {
    bodies: std::collections::BTreeSet<u32>,
    // Simultaneous uncertified tails end together. Count their union once per tick.
    seconds: f64,
    ticks: u64,
}

/// Body names and collider nodes retain their authored identity. Unnamed bodies
/// carry the instance ID from the solver’s piece receipt.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Endpoint {
    Named(String),
    Collider { node: String },
    Unnamed { id: u32 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventKind {
    Impact,
    Break {
        /// Zero-based index in the authored joint list.
        bond: u32,
        // Internally tagged enums buffer their fields. With JSON arbitrary
        // precision, buffered fractional numbers retain their lexical form.
        #[serde(deserialize_with = "read_angular_impulse")]
        angular_impulse: [f32; 3],
    },
}

fn read_angular_impulse<'de, D: serde::Deserializer<'de>>(input: D) -> std::result::Result<[f32; 3], D::Error> {
    serde_json::from_value(serde_json::Value::deserialize(input)?).map_err(serde::de::Error::custom)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigidEvent {
    #[serde(flatten)]
    pub kind: EventKind,
    pub tick: u32,
    pub offset: f32,
    pub time: f64,
    pub a: Endpoint,
    pub b: Endpoint,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub impulse: [f32; 3],
}

/// Byte range of one nonempty, committed batch in the payload.
#[derive(Debug, Serialize, Deserialize)]
struct EventBatch {
    bytes: u64,
    start: u64,
}

/// The solver clock for a recorded output. Rigid instances use it to interpolate
/// between consecutive ticks and to detect gaps in frame-sampled takes. Other
/// clocked outputs hold each recorded tick. Outputs without a clock are exact
/// only at their recorded times.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Clock {
    #[serde(with = "timestamp")]
    pub dt: Time,
    #[serde(with = "timestamp")]
    pub t0: Time,
}

impl Clock {
    fn check(&self) -> Result<()> {
        ensure!(self.dt > Time::ZERO, "take clock dt must be positive");
        Ok(())
    }
}

/// Whether a held sample is what the producer showed at the requested time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    Faithful,
    /// The request follows the output's coverage: the end of its last tick, or its
    /// last sample when it has no clock or playback interpolates toward the next tick.
    PastEnd { last: Time },
    /// Rigid playback lacks consecutive solver ticks for interpolation.
    MissingTicks { held: Time },
    /// An output without a clock is exact only at its recorded times.
    Unrecorded { held: Time },
}

/// Rigid instances interpolate toward the next tick, so their clock covers only
/// through the last sample. Outputs that hold their state cover one tick more.
fn hold<T>(samples: &[T], clock: Option<&Clock>, at: &Germ, sample: impl Fn(&T) -> (Time, &Topology)) -> Hold {
    let time = |s: &T| sample(s).0;
    let lower = held_index(samples, at, time);
    let held = time(&samples[lower]);
    let (last, topology) = sample(samples.last().expect("take outputs have samples"));
    let interpolates = matches!(topology, Topology::Instances { .. });
    if interpolates && let Some(clock) = clock && let Some(next) = samples.get(lower + 1)
        && at.compare_point(&held.exact()).is_gt() && time(next).exact() - held.exact() > clock.dt.exact()
    {
        return Hold::MissingTicks { held };
    }
    let past_end = match clock {
        Some(_) if interpolates => at.compare_point(&last.exact()).is_gt(),
        Some(clock) => {
            let (t0, dt) = (clock.t0.exact(), clock.dt.exact());
            let tick = ((last.exact() - &t0) / &dt).floor();
            let end = t0 + (tick + vork_time::exact::Rational::from_integer(1.into())) * dt;
            !at.compare_point(&end).is_lt()
        }
        None if at.compare_point(&held.exact()).is_eq() => return Hold::Faithful,
        None => at.compare_point(&last.exact()).is_gt(),
    };
    match (past_end, clock) {
        (true, _) => Hold::PastEnd { last },
        (false, Some(_)) => Hold::Faithful,
        (false, None) => Hold::Unrecorded { held },
    }
}

impl UncertifiedSummary {
    pub fn seconds(&self) -> f64 {
        self.seconds
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Index {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    clocks: BTreeMap<String, Clock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    #[serde(alias = "rigid_events")]
    events: BTreeMap<String, Vec<EventBatch>>,
    generation: String,
    outputs: BTreeMap<String, Vec<Sample>>,
    #[serde(default, skip_serializing_if = "Option::is_none", serialize_with = "serialize_restart")]
    restart: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    rigid_interval_batches: Vec<EventBatch>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    rigid_intervals: Vec<RigidInterval>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    rigid_uncertified: BTreeMap<String, UncertifiedSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    simulation_notices: Vec<SimulationNotice>,
}

fn serialize_restart<S: serde::Serializer>(
    value: &Option<serde_json::Value>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    value.as_ref().map(serde_json::SortedValue).serialize(serializer)
}

pub struct Writer {
    archive: NamedTempFile,
    index: Index,
    rollback_failed: bool,
    /// Last committed state per output column. Rollback invalidates this cache.
    keys: Option<BTreeMap<(String, String), PreviousColumn>>,
}

impl Writer {
    /// Refuse an occupied destination before evaluating a take. Publication
    /// still checks atomically in case the destination appears in the meantime.
    pub fn check_destination(path: &Path) -> Result<()> {
        match path.symlink_metadata() {
            Ok(_) => Err(occupied_destination(path)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error).with_context(|| format!("check take destination {}", path.display())),
        }
    }

    pub fn new(directory: &Path, generation: String) -> Result<Self> {
        ensure!(!generation.is_empty(), "missing take generation");
        let mut archive = NamedTempFile::new_in(directory)?;
        archive.write_all(MAGIC)?;
        Ok(Self {
            archive,
            index: Index {
                clocks: BTreeMap::new(),
                generation,
                outputs: BTreeMap::new(),
                events: BTreeMap::new(),
                rigid_interval_batches: Vec::new(),
                rigid_intervals: Vec::new(),
                rigid_uncertified: BTreeMap::new(),
                simulation_notices: Vec::new(),
                restart: None,
            },
            rollback_failed: false,
            keys: None,
        })
    }

    pub fn compact_instances(&mut self) {
        self.keys = Some(BTreeMap::new());
    }

    pub fn append(
        &mut self,
        name: &str,
        time: Time,
        topology: Topology,
        arrays: &[(Array, &[u8])],
    ) -> Result<()> {
        self.interval(time, |interval| interval.append(name, topology, arrays))?;
        Ok(())
    }

    fn write_sample(
        &mut self,
        name: &str,
        time: Time,
        topology: Topology,
        arrays: &[(Array, &[u8])],
    ) -> Result<Sample> {
        ensure!(
            !name.is_empty() && !arrays.is_empty(),
            "sample needs an output name and arrays"
        );
        if let Some(last) = self.index.outputs.get(name).and_then(|s| s.last()) {
            ensure!(last.time < time, "sample times must increase within an output");
        }
        let mut columns = Vec::with_capacity(arrays.len());
        for (array, data) in arrays {
            ensure!(
                array.bytes()? == data.len() as u64,
                "live count differs from payload"
            );
            let offset = self.archive.stream_position()?;
            let span = Span { array: array.clone(), patches: Vec::new(), offset };
            if matches!(topology, Topology::Instances { .. }) && let Some(keys) = &mut self.keys {
                let key = (name.to_owned(), array.semantic.clone());
                let frame = self.index.outputs.get(name).map_or(0, Vec::len);
                let stride = usize::from(array.components) * 4;
                if !frame.is_multiple_of(KEYFRAME_INTERVAL) && array.count <= u32::MAX.into()
                    && let Some(previous) = keys.get_mut(&key)
                    && previous.span.array.components == array.components
                    && previous.span.array.scalar == array.scalar
                    && previous.bytes.len() == data.len()
                {
                    let patch = rigid_delta::encode(&previous.bytes, data, stride);
                    // Bound the bytes a seek decodes, even for dense motion.
                    if patch.is_empty() || patch.len() < data.len() - previous.patch_bytes {
                        if !patch.is_empty() {
                            self.archive.write_all(&patch)?;
                            previous.span.patches.push((offset, patch.len() as u64));
                            previous.patch_bytes += patch.len();
                            previous.bytes.copy_from_slice(data);
                        }
                        columns.push(previous.span.clone());
                        continue;
                    }
                }
                keys.insert(key, PreviousColumn { bytes: data.to_vec(), span: span.clone(), patch_bytes: 0 });
            }
            self.archive.write_all(data)?;
            columns.push(span);
        }
        Ok(Sample { time, topology, columns })
    }

    /// Stream one timestamp into the temporary archive. Its index entries become
    /// visible together, after capture and validation of every output succeeds.
    /// Returns whether the interval wrote any samples.
    pub fn interval(
        &mut self,
        time: Time,
        capture: impl FnOnce(&mut Interval<'_>) -> Result<()>,
    ) -> Result<bool> {
        ensure!(!self.rollback_failed, "cannot write take after failed rollback");
        let start = self.archive.stream_position()?;
        let mut interval = Interval { writer: self, time, samples: BTreeMap::new(), events: BTreeMap::new() };
        match capture(&mut interval) {
            Ok(()) => {
                let Interval { samples, events, .. } = interval;
                let wrote_samples = !samples.is_empty();
                for (name, sample) in samples {
                    self.index.outputs.entry(name).or_default().push(sample);
                }
                for (solver, batches) in events {
                    self.index.events.entry(solver).or_default().extend(batches);
                }
                Ok(wrote_samples)
            }
            Err(error) => {
                // The previous index is still intact. Drop the rejected bytes
                // before writing the footer or starting another interval.
                if let Some(keys) = &mut self.keys { keys.clear(); }
                let rollback = self.archive.as_file().set_len(start)
                    .and_then(|()| self.archive.seek(SeekFrom::Start(start)));
                self.rollback_failed = rollback.is_err();
                rollback.with_context(|| format!("rollback rejected take interval: {error:#}"))?;
                Err(error)
            }
        }
    }

    pub fn record_diagnostics(
        &mut self,
        intervals: Vec<RigidInterval>,
        notices: Vec<SimulationNotice>,
    ) -> Result<()> {
        for interval in &intervals {
            let mut longest = 0.0_f32;
            for island in &interval.islands {
                if let Some(seconds) = island.uncertified_seconds {
                    let summary = self.index.rigid_uncertified.entry(interval.solver.clone()).or_default();
                    summary.bodies.extend(island.bodies.iter().copied());
                    longest = longest.max(seconds);
                }
            }
            if longest > 0. {
                let summary = self.index.rigid_uncertified.get_mut(&interval.solver).unwrap();
                summary.ticks += 1;
                summary.seconds += f64::from(longest);
            }
        }
        if !intervals.is_empty() {
            let encoded = rigid_intervals::encode(&intervals)?;
            let start = self.archive.stream_position()?;
            self.archive.write_all(&encoded)?;
            self.index.rigid_interval_batches.push(EventBatch {
                start,
                bytes: encoded.len() as u64,
            });
        }
        self.index.simulation_notices.extend(notices);
        Ok(())
    }

    pub fn rigid_uncertified(&self) -> &BTreeMap<String, UncertifiedSummary> {
        &self.index.rigid_uncertified
    }

    pub fn has_event_sources(&self) -> bool {
        !self.index.events.is_empty()
    }

    /// Declare the solver clock. Adjacent rigid samples more than one tick apart
    /// leave a gap where playback holds the lower pose.
    pub fn set_clock(&mut self, name: &str, clock: Clock) -> Result<()> {
        clock.check()?;
        self.index.clocks.insert(name.to_owned(), clock);
        Ok(())
    }

    pub fn output_count(&self) -> usize {
        self.index.outputs.len()
    }

    pub fn publish(mut self, path: &Path) -> Result<()> {
        ensure!(!self.rollback_failed, "cannot publish take after failed rollback");
        let outputs = &self.index.outputs;
        self.index.clocks.retain(|name, _| outputs.contains_key(name));
        let offset = self.archive.stream_position()?;
        {
            let mut index_writer = BufWriter::new(&mut self.archive);
            serde_json::to_writer_ordered(&mut index_writer, &self.index)?;
            index_writer.flush()?;
        }
        self.archive.write_all(&offset.to_le_bytes())?;
        let magic = if self.keys.is_some() { COMPACT_MAGIC } else { MAGIC };
        self.archive.write_all(magic)?;
        if self.keys.is_some() {
            self.archive.seek(SeekFrom::Start(0))?;
            self.archive.write_all(magic)?;
        }
        self.archive.as_file().sync_all()?;
        self.archive.persist_noclobber(path).map_err(|error| {
            if error.error.kind() == std::io::ErrorKind::AlreadyExists {
                occupied_destination(path)
            } else {
                error.into()
            }
        })?;
        Ok(())
    }
}

fn occupied_destination(path: &Path) -> anyhow::Error {
    anyhow::anyhow!("take destination {} already exists; remove it or choose another path", path.display())
}

pub struct Interval<'a> {
    writer: &'a mut Writer,
    time: Time,
    samples: BTreeMap<String, Sample>,
    events: BTreeMap<String, Vec<EventBatch>>,
}

impl Interval<'_> {
    /// Register the stream even when this interval had no observations.
    pub fn events<T: Serialize>(&mut self, solver: &str, rows: &[T]) -> Result<()> {
        let batches = self.events.entry(solver.to_owned()).or_default();
        if !rows.is_empty() {
            let start = self.writer.archive.stream_position()?;
            serde_json::to_writer(&mut self.writer.archive, rows)?;
            batches.push(EventBatch { start, bytes: self.writer.archive.stream_position()? - start });
        }
        Ok(())
    }

    pub fn append(&mut self, name: &str, topology: Topology, arrays: &[(Array, &[u8])]) -> Result<()> {
        ensure!(!self.samples.contains_key(name), "duplicate take output {name:?}");
        let sample = self.writer.write_sample(name, self.time, topology, arrays)?;
        self.samples.insert(name.to_owned(), sample);
        Ok(())
    }
}

/// First invalid live floating-point element and its zero-based component.
pub fn invalid_component(bytes: &[u8], width: usize, nonnegative: bool) -> Option<(usize, usize, f32)> {
    bytes.chunks_exact(4).enumerate().find_map(|(index, word)| {
        let value = f32::from_le_bytes(word.try_into().unwrap());
        (!value.is_finite() || (nonnegative && value < 0.))
            .then(|| (index / width, index % width, value))
    })
}

impl Array {
    /// Integer columns, including opaque packed grids, are checked by their producer.
    pub fn invalid_component(&self, bytes: &[u8]) -> Option<(usize, usize, f32)> {
        if self.scalar != Scalar::F32 || self.components == 0 { return None; }
        invalid_component(bytes, usize::from(self.components), self.semantic == "widths")
    }
}

/// One parsed index over one open archive. Clones share both: payload reads are
/// positional, so clones never contend for a file offset.
#[derive(Clone)]
pub struct Reader {
    archive: std::sync::Arc<File>,
    index: std::sync::Arc<Index>,
}
/// Serialize committed observations one batch at a time from the pinned archive.
pub struct EventStreams(pub Reader);

impl Serialize for EventStreams {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        struct Stream<'a>(&'a Reader, &'a str);
        impl Serialize for Stream<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut sequence = serializer.serialize_seq(None)?;
                for row in self.0.events(self.1).map_err(serde::ser::Error::custom)? {
                    sequence.serialize_element(&row.map_err(serde::ser::Error::custom)?)?;
                }
                sequence.end()
            }
        }
        let mut map = serializer.serialize_map(Some(self.0.index.events.len()))?;
        for source in self.0.event_sources() {
            map.serialize_entry(source, &Stream(&self.0, source))?;
        }
        map.end()
    }
}

pub struct Snapshot {
    pub time: Time,
    pub topology: Topology,
    pub arrays: Vec<(Array, Vec<u8>)>,
}

impl Reader {
    pub fn open(path: &Path, generation: &str) -> Result<Self> {
        let reader = Self::open_archive(path)?;
        ensure!(
            reader.generation() == generation,
            "take generation mismatch"
        );
        Ok(reader)
    }

    /// Open the archive selected for export, retaining the same file handle
    /// for the index and every subsequent payload read.
    pub fn open_archive(path: &Path) -> Result<Self> {
        Self::from_file(File::open(path)?)
    }

    /// Read the index and payload from the archive pinned during export admission.
    pub fn from_file(archive: File) -> Result<Self> {
        Self::from_shared_file(archive.into())
    }

    /// Read the index and payload from an already-shared pinned archive handle.
    pub fn from_shared_file(archive: std::sync::Arc<File>) -> Result<Self> {
        let index = read_index(&*archive, archive.metadata()?.len())?;
        Ok(Self { archive, index: index.into() })
    }

    pub fn generation(&self) -> &str {
        &self.index.generation
    }

    /// Summarize outputs, clocks, column count ranges, event batches, and diagnostics
    /// from the already-parsed footer index without reading any payload bytes.
    pub fn summary(&self) -> ArchiveSummary {
        let mut outputs = BTreeMap::new();
        for (name, samples) in &self.index.outputs {
            let first = samples.first().expect("validated take outputs have samples");
            let last = samples.last().expect("validated take outputs have samples");
            let first_topology = first.topology.kind();
            let mut columns: BTreeMap<String, ColumnSummary> = BTreeMap::new();
            let mut last_sample: BTreeMap<&str, usize> = BTreeMap::new();
            let mut varying_schema = false;
            for (sample_idx, sample) in samples.iter().enumerate() {
                if sample.topology.kind() != first_topology {
                    varying_schema = true;
                }
                for span in &sample.columns {
                    let array = &span.array;
                    let first_in_sample = last_sample.insert(array.semantic.as_str(), sample_idx)
                        != Some(sample_idx);
                    if let Some(col) = columns.get_mut(&array.semantic) {
                        if col.scalar != array.scalar || col.components != array.components {
                            varying_schema = true;
                        }
                        col.min_count = col.min_count.min(array.count);
                        col.max_count = col.max_count.max(array.count);
                        if first_in_sample {
                            col.samples_present += 1;
                        }
                    } else {
                        columns.insert(
                            array.semantic.clone(),
                            ColumnSummary {
                                scalar: array.scalar,
                                components: array.components,
                                min_count: array.count,
                                max_count: array.count,
                                samples_present: 1,
                            },
                        );
                    }
                }
            }
            let sample_count = samples.len();
            let varying_counts = columns.values().any(|col| {
                col.min_count != col.max_count || col.samples_present != sample_count
            });
            outputs.insert(
                name.clone(),
                OutputSummary {
                    clock: self.index.clocks.get(name).copied(),
                    columns,
                    first_time: first.time,
                    last_time: last.time,
                    samples: sample_count,
                    topology: first_topology,
                    varying_counts,
                    varying_schema,
                },
            );
        }
        ArchiveSummary {
            event_batches: self
                .index
                .events
                .iter()
                .map(|(source, batches)| (source.clone(), batches.len()))
                .collect(),
            generation: self.index.generation.clone(),
            outputs,
            rigid_uncertified: self.index.rigid_uncertified.clone(),
            simulation_notices: self.index.simulation_notices.len(),
        }
    }

    /// Per-solver diagnostics for degraded intervals in this archive.
    /// Reads both legacy inline JSON entries and compact binary payload batches.
    pub fn rigid_intervals(&self) -> Result<Vec<RigidInterval>> {
        let mut intervals = self.index.rigid_intervals.clone();
        for batch in &self.index.rigid_interval_batches {
            let mut bytes = vec![0; usize::try_from(batch.bytes)?];
            self.archive.read_exact_at(&mut bytes, batch.start)?;
            intervals.extend(rigid_intervals::decode(&bytes)?);
        }
        Ok(intervals)
    }

    pub fn event_sources(&self) -> impl Iterator<Item = &str> {
        self.index.events.keys().map(String::as_str)
    }

    pub fn events(&self, solver: &str) -> Result<impl Iterator<Item = Result<serde_json::Value>> + '_> {
        let batches = self.index.events.get(solver)
            .with_context(|| format!("take has no recorded event stream for solver {solver:?}"))?;
        Ok(batches.iter().flat_map(|batch| {
            let read = || -> Result<Vec<serde_json::Value>> {
                let mut bytes = vec![0; usize::try_from(batch.bytes)?];
                self.archive.read_exact_at(&mut bytes, batch.start)?;
                Ok(serde_json::from_slice(&bytes)?)
            };
            match read() {
                Ok(rows) => rows.into_iter().map(Ok).collect(),
                Err(error) => vec![Err(error)],
            }
        }))
    }

    pub fn simulation_notices(&self) -> &[SimulationNotice] {
        &self.index.simulation_notices
    }

    pub fn outputs(&self) -> impl Iterator<Item = &str> {
        self.index.outputs.keys().map(String::as_str)
    }

    /// Exact times in ascending order, independent for each named output.
    pub fn sample_times(&self, name: &str) -> Result<impl Iterator<Item = Time> + '_> {
        let samples = self
            .index
            .outputs
            .get(name)
            .context("unknown take output")?;
        Ok(samples.iter().map(|sample| sample.time))
    }

    pub fn held_time(&self, name: &str, time: &Germ) -> Result<Time> {
        let samples = self
            .index
            .outputs
            .get(name)
            .context("unknown take output")?;
        Ok(samples[held_index(samples, time, |s| s.time)].time)
    }

    pub fn clocks(&self) -> &BTreeMap<String, Clock> {
        &self.index.clocks
    }

    pub fn hold(&self, name: &str, at: &Germ) -> Result<Hold> {
        let samples = self.index.outputs.get(name).context("unknown take output")?;
        Ok(hold(samples, self.index.clocks.get(name), at, |s| (s.time, &s.topology)))
    }

    pub fn topology(&self, name: &str, at: &Germ) -> Result<&Topology> {
        let samples = self.index.outputs.get(name).context("unknown take output")?;
        Ok(&samples[held_index(samples, at, |sample| sample.time)].topology)
    }

    /// Check the held sample's index without reading its payload.
    pub fn has_column(&self, name: &str, at: &Germ, column: &str) -> Result<bool> {
        let samples = self.index.outputs.get(name).context("unknown take output")?;
        let sample = &samples[held_index(samples, at, |s| s.time)];
        Ok(sample.columns.iter().any(|span| span.array.semantic == column))
    }

    /// Seconds elapsed since the held sample when `at` falls strictly inside a
    /// recorded interval `[held, next)`. Returns `0.0` at exact sample instants
    /// or outside the recorded range `[first, last]`.
    pub fn elapsed_in_interval(&self, name: &str, at: &Germ) -> Result<f32> {
        let samples = self
            .index
            .outputs
            .get(name)
            .context("unknown take output")?;
        interval_elapsed(samples, self.index.clocks.get(name), at, |sample| sample.time)
    }

    /// The strictly following sample and fractional offset from the held
    /// sample. Exact points use the committed sample as their left endpoint.
    pub fn interval(&self, name: &str, at: &Germ) -> Result<Option<(Time, f32)>> {
        let samples = self.index.outputs.get(name).context("unknown take output")?;
        let lower = held_index(samples, at, |sample| sample.time);
        let Some(next) = samples.get(lower + 1) else { return Ok(None); };
        let left = samples[lower].time.exact();
        if matches!(next.topology, Topology::Instances { .. })
            && let Some(clock) = self.index.clocks.get(name)
            && next.time.exact() - &left > clock.dt.exact()
        {
            return Ok(None);
        }
        let elapsed = at.value() - &left;
        if elapsed <= Default::default() {
            return Ok(None);
        }
        let weight = Germ::point(elapsed / (next.time.exact() - left)).numeric()?;
        Ok(Some((next.time, weight)))
    }

    /// Read one named column at the held sample without opening the other payloads.
    pub fn read_column(&self, name: &str, at: &Germ, column: &str) -> Result<(Array, Vec<u8>)> {
        let samples = self.index.outputs.get(name).context("unknown take output")?;
        let sample = &samples[held_index(samples, at, |s| s.time)];
        let span = sample.columns.iter().find(|span| span.array.semantic == column)
            .with_context(|| format!("take output {name:?} has no {column} column"))?;
        read_span(&*self.archive, span)
    }

    /// Inspect the held sample before requesting any of its payloads.
    pub fn sample(&self, name: &str, time: &Germ) -> Result<SampleReader<'_>> {
        let samples = self.index.outputs.get(name).context("unknown take output")?;
        let sample = &samples[held_index(samples, time, |s| s.time)];
        Ok(SampleReader { sample, archive: &*self.archive })
    }

    pub fn read(&self, name: &str, time: &Germ) -> Result<Snapshot> {
        let mut sample = self.sample(name, time)?;
        Ok(Snapshot {
            time: sample.time(),
            topology: sample.topology().clone(),
            arrays: sample.read_columns().collect::<Result<_>>()?,
        })
    }
}

pub struct SampleReader<'a> {
    sample: &'a Sample,
    archive: &'a File,
}

impl SampleReader<'_> {
    pub fn time(&self) -> Time {
        self.sample.time
    }

    pub fn topology(&self) -> &Topology {
        &self.sample.topology
    }

    pub fn columns(&self) -> impl ExactSizeIterator<Item = &Array> + Clone {
        self.sample.columns.iter().map(|span| &span.array)
    }

    pub fn read_columns(&mut self) -> impl ExactSizeIterator<Item = Result<(Array, Vec<u8>)>> + '_ {
        self.sample.columns.iter().map(|span| read_span(self.archive, span))
    }
}

fn read_span(archive: &impl ReadAt, span: &Span) -> Result<(Array, Vec<u8>)> {
    let mut data = vec![0; usize::try_from(span.array.bytes()?)?];
    archive.read_exact_at(&mut data, span.offset)?;
    let stride = usize::from(span.array.components) * 4;
    let mut changes = Vec::new();
    for &(offset, length) in &span.patches {
        changes.resize(usize::try_from(length)?, 0);
        archive.read_exact_at(&mut changes, offset)?;
        rigid_delta::apply(&mut data, &changes, stride)?;
    }
    Ok((span.array.clone(), data))
}

/// Positional reads leave no shared cursor between clones of one reader.
trait ReadAt {
    fn read_exact_at(&self, bytes: &mut [u8], offset: u64) -> std::io::Result<()>;
}
impl ReadAt for File {
    #[cfg(unix)]
    fn read_exact_at(&self, bytes: &mut [u8], offset: u64) -> std::io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(self, bytes, offset)
    }
    #[cfg(windows)]
    fn read_exact_at(&self, mut bytes: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        while !bytes.is_empty() {
            match std::os::windows::fs::FileExt::seek_read(self, bytes, offset) {
                Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                Ok(count) => { bytes = &mut bytes[count..]; offset += count as u64; }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}

/// The index is read with one read of its exact extent, then parsed from memory.
fn read_index(archive: &impl ReadAt, length: u64) -> Result<Index> {
    ensure!(length >= 24, "invalid take footer");
    let mut magic = [0; 8];
    archive.read_exact_at(&mut magic, 0)?;
    ensure!(&magic == MAGIC || &magic == COMPACT_MAGIC, "unsupported take version");
    let footer = length - 16;
    let mut tail = [0; 16];
    archive.read_exact_at(&mut tail, footer)?;
    let offset = u64::from_le_bytes(tail[..8].try_into().unwrap());
    ensure!(
        tail[8..] == magic && (8..footer).contains(&offset),
        "invalid take footer"
    );
    let mut bytes = vec![0; usize::try_from(footer - offset)?];
    archive.read_exact_at(&mut bytes, offset)?;
    let index: Index = serde_json::from_slice(&bytes)?;
    ensure!(!index.generation.is_empty(), "missing take generation");
    for batch in index.events.values().flatten() {
        ensure!(batch.start >= 8 && batch.start <= offset && batch.bytes <= offset - batch.start,
            "event batch outside take payload");
    }
    for batch in &index.rigid_interval_batches {
        ensure!(batch.start >= 8 && batch.start <= offset && batch.bytes <= offset - batch.start,
            "rigid interval batch outside take payload");
    }
    check_clocks(&index.clocks, &index.outputs)?;
    for samples in index.outputs.values() {
        ensure!(
            !samples.is_empty() && samples.windows(2).all(|s| s[0].time < s[1].time),
            "invalid sample times"
        );
        for span in samples.iter().flat_map(|s| &s.columns) {
            let bytes = span.array.bytes()?;
            ensure!(span.offset >= 8 && span.offset <= offset && bytes <= offset - span.offset,
                "array outside take payload");
            ensure!(span.patches.len() < KEYFRAME_INTERVAL
                && (span.patches.is_empty() || &magic == COMPACT_MAGIC), "invalid take patch count");
            let mut end = span.offset + bytes;
            let mut remaining = bytes;
            for &(start, length) in &span.patches {
                ensure!(start >= end && start <= offset && length <= offset - start
                    && length > 0 && length < remaining, "invalid take patch extent");
                end = start + length;
                remaining -= length;
            }
        }
    }
    Ok(index)
}

fn check_clocks<T>(clocks: &BTreeMap<String, Clock>, outputs: &BTreeMap<String, T>) -> Result<()> {
    for (name, clock) in clocks {
        ensure!(outputs.contains_key(name), "take clock for unknown output {name:?}");
        clock.check()?;
    }
    Ok(())
}

fn held_index<T>(samples: &[T], time: &Germ, at: impl Fn(&T) -> Time) -> usize {
    samples
        .partition_point(|s| !time.compare_point(&at(s).exact()).is_lt())
        .saturating_sub(1)
}

fn interval_elapsed<T>(
    samples: &[T],
    clock: Option<&Clock>,
    at: &Germ,
    time: impl Fn(&T) -> Time,
) -> Result<f32> {
    let lower = held_index(samples, at, &time);
    let held = time(&samples[lower]).exact();
    let elapsed = if let Some(clock) = clock {
        let (t0, dt) = (clock.t0.exact(), clock.dt.exact());
        if at.value() <= &t0 || held < t0 {
            return Ok(0.);
        }
        let tick = ((held - &t0) / &dt).floor();
        let origin = t0 + tick * &dt;
        let offset = at.value() - &origin;
        if offset <= Default::default() || offset >= dt {
            return Ok(0.);
        }
        offset
    } else {
        if samples.get(lower + 1).is_none() {
            return Ok(0.);
        }
        let offset = at.value() - &held;
        if offset <= Default::default() {
            return Ok(0.);
        }
        offset
    };
    let seconds = Germ::point(elapsed).numeric()?;
    Ok(if seconds.is_finite() && seconds > 0. { seconds } else { 0. })
}

pub enum Playback {
    Native(Reader),
    Interchange(interchange::Interchange),
}
impl Playback {
    pub fn open(path: &Path, generation: &str) -> Result<Self> {
        if path.is_dir() {
            Ok(Self::Interchange(interchange::Interchange::open(
                path, generation,
            )?))
        } else {
            Ok(Self::Native(Reader::open(path, generation)?))
        }
    }

    pub fn held_time(&self, name: &str, time: &Germ) -> Result<Time> {
        match self {
            Self::Native(r) => r.held_time(name, time),
            Self::Interchange(r) => r.held_time(name, time),
        }
    }

    pub fn elapsed_in_interval(&self, name: &str, at: &Germ) -> Result<f32> {
        match self {
            Self::Native(r) => r.elapsed_in_interval(name, at),
            Self::Interchange(r) => r.elapsed_in_interval(name, at),
        }
    }

    pub fn hold(&self, name: &str, at: &Germ) -> Result<Hold> {
        match self {
            Self::Native(r) => r.hold(name, at),
            Self::Interchange(r) => r.hold(name, at),
        }
    }

    pub fn read(&mut self, name: &str, time: &Germ) -> Result<Snapshot> {
        match self {
            Self::Native(r) => r.read(name, time),
            Self::Interchange(r) => r.read(name, time),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quarter(n: i64) -> Time {
        Time::new(n, 4).unwrap()
    }

    #[test]
    fn compact_pose_seeks_reconstruct_exact_rows_across_keyframes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("poses.vtake");
        let array = Array { components: 4, count: 128, scalar: Scalar::F32, semantic: "ROTATION".into() };
        let mut writer = Writer::new(dir.path(), "g".into())?;
        writer.compact_instances();
        let poses = |frame: usize| {
            let mut bytes = vec![0; 128 * 16];
            bytes[frame * 16..frame * 16 + 4].copy_from_slice(&(-0.0f32).to_le_bytes());
            bytes
        };
        for frame in 0..65 {
            writer.append("pieces", quarter(frame as i64), Topology::Instances { certified: true },
                &[(array.clone(), &poses(frame))])?;
        }
        writer.publish(&path)?;
        assert!(path.metadata()?.len() < 65 * 128 * 16 / 2);
        let reader = Reader::open_archive(&path)?;
        for frame in (0..65).rev() {
            let at = Germ::point(quarter(frame as i64).exact());
            assert_eq!(reader.read_column("pieces", &at, "ROTATION")?.1, poses(frame));
        }
        Ok(())
    }

    #[test]
    fn omitted_rigid_ticks_hold_and_report_the_gap() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("gaps.vtake");
        let mut writer = Writer::new(dir.path(), "g".into())?;
        writer.set_clock("pieces", Clock { t0: Time::ZERO, dt: quarter(1) })?;
        let id = Array { components: 1, count: 1, scalar: Scalar::U32, semantic: "id".into() };
        for tick in [0, 1, 4] {
            writer.append("pieces", quarter(tick), Topology::Instances { certified: true },
                &[(id.clone(), &0u32.to_le_bytes())])?;
        }
        writer.publish(&path)?;
        let reader = Reader::open_archive(&path)?;
        let gap = Germ::point(quarter(2).exact());
        assert_eq!(reader.hold("pieces", &gap)?, Hold::MissingTicks { held: quarter(1) });
        assert!(reader.interval("pieces", &gap)?.is_none());
        let midpoint = Germ::point(Time::new(1, 8)?.exact());
        assert_eq!(reader.hold("pieces", &midpoint)?, Hold::Faithful);
        assert_eq!(reader.interval("pieces", &midpoint)?, Some((quarter(1), 0.5)));
        Ok(())
    }

    /// Five quarter ticks of "phi" and of rigid "bodies"; `clocked` outputs get a quarter clock.
    fn publish_ticks(dir: &Path, name: &str, clocked: &[&str]) -> Result<std::path::PathBuf> {
        let phi = Array { scalar: Scalar::F32, components: 1, count: 1, semantic: "phi".into() };
        let mut writer = Writer::new(dir, "g".into())?;
        for tick in 0..=4 {
            let value = (tick as f32).to_le_bytes();
            writer.append("phi", quarter(tick), Topology::Points, &[(phi.clone(), &value)])?;
            writer.append("bodies", quarter(tick), Topology::Instances { certified: true }, &[(phi.clone(), &value)])?;
        }
        for output in clocked {
            writer.set_clock(output, Clock { t0: Time::ZERO, dt: quarter(1) })?;
        }
        let path = dir.join(name);
        writer.publish(&path)?;
        Ok(path)
    }

    #[test]
    fn clocked_outputs_hold_ticks_and_say_when_a_request_passes_their_end() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let point = |t: Time| Germ::point(t.exact());
        let between = Time::new(3, 8)?;
        let clocked = Reader::open(&publish_ticks(dir.path(), "clocked.vtake", &["phi", "bodies"])?, "g")?;
        assert_eq!(clocked.clocks().len(), 2);
        // Every tick is recorded, so a hold between ticks or before t0 is the solver's own state.
        for at in [point(Time::new(-1, 8)?), point(between), point(Time::new(9, 8)?), Germ::left(quarter(5).exact())] {
            assert_eq!(clocked.hold("phi", &at)?, Hold::Faithful, "{at:?}");
        }
        assert_eq!(clocked.hold("phi", &point(quarter(5)))?, Hold::PastEnd { last: quarter(4) });
        // Rigid instances interpolate toward the next tick, which the take does not have after its last.
        assert_eq!(clocked.hold("bodies", &point(between))?, Hold::Faithful);
        assert_eq!(clocked.hold("bodies", &point(quarter(4)))?, Hold::Faithful);
        assert_eq!(clocked.hold("bodies", &point(Time::new(9, 8)?))?, Hold::PastEnd { last: quarter(4) });
        // An output without a clock, such as one a per-frame producer writes, is exact only at its samples.
        let mixed = Reader::open(&publish_ticks(dir.path(), "mixed.vtake", &["bodies"])?, "g")?;
        assert_eq!(mixed.clocks().keys().collect::<Vec<_>>(), ["bodies"]);
        assert_eq!(mixed.hold("bodies", &point(between))?, Hold::Faithful);
        assert_eq!(mixed.hold("phi", &point(quarter(2)))?, Hold::Faithful);
        assert_eq!(mixed.hold("phi", &point(between))?, Hold::Unrecorded { held: quarter(1) });
        assert_eq!(mixed.hold("phi", &point(Time::new(9, 8)?))?, Hold::PastEnd { last: quarter(4) });
        Ok(())
    }

    #[test]
    fn takes_with_a_zero_or_negative_clock_step_are_refused() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut writer = Writer::new(dir.path(), "g".into())?;
        for dt in [Time::ZERO, quarter(-1)] {
            let error = writer.set_clock("phi", Clock { t0: Time::ZERO, dt }).unwrap_err();
            assert!(format!("{error:#}").contains("dt must be positive"));
        }
        // An index edited in place to a zero step keeps every payload offset.
        let path = publish_ticks(dir.path(), "take.vtake", &["phi"])?;
        let bytes = std::fs::read(&path)?;
        let (from, to) = (br#""dt":[1,4]"#, br#""dt":[0,4]"#);
        let at = bytes.windows(from.len()).position(|w| w == from).context("clock in index")?;
        let mut edited = bytes.clone();
        edited[at..at + to.len()].copy_from_slice(to);
        std::fs::write(&path, &edited)?;
        assert!(format!("{:#}", Reader::open(&path, "g").err().context("zero clock accepted")?).contains("dt must be positive"));
        // The interchange manifest is checked the same way.
        let manifest = dir.path().join("export");
        std::fs::create_dir(&manifest)?;
        let index = serde_json::json!({
            "clocks": {"phi": {"dt": [0, 4], "t0": [0, 1]}}, "version": 1, "generation": "g",
            "outputs": {"phi": [{"time": [0, 1], "topology": "Points", "arrays": [], "file": 0}]},
        });
        std::fs::write(manifest.join("index.json"), serde_json::to_vec(&index)?)?;
        let error = interchange::Interchange::open(&manifest, "g").err().context("zero clock accepted")?;
        assert!(format!("{error:#}").contains("dt must be positive"));
        Ok(())
    }

    /// A malformed manifest is refused at its first byte, not read whole first:
    /// a sparse terabyte manifest would otherwise fail to allocate.
    #[cfg(unix)]
    #[test]
    fn interchange_manifest_is_refused_at_its_first_bad_byte() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let index = File::create(dir.path().join("index.json"))?;
        (&index).write_all(b"x")?;
        index.set_len(1 << 40)?;
        let error = interchange::Interchange::open(dir.path(), "g").err().context("garbage accepted")?;
        assert!(error.is::<serde_json::Error>(), "{error:#}");
        Ok(())
    }

    #[test]
    fn break_event_reads_fractional_angular_impulse() {
        let row = RigidEvent {
            kind: EventKind::Break { bond: 3, angular_impulse: [0.125, -0.25, 0.5] },
            tick: 1, offset: 0.0, time: 0.0, a: Endpoint::Named("rotor".into()),
            b: Endpoint::Named("world".into()), point: [0.; 3], normal: [1., 0., 0.], impulse: [0.; 3],
        };
        let bytes = serde_json::to_vec(&row).unwrap();
        let decoded: RigidEvent = serde_json::from_slice(&bytes).unwrap();
        let EventKind::Break { angular_impulse, bond: 3 } = decoded.kind else { panic!("expected break"); };
        assert_eq!(angular_impulse, [0.125, -0.25, 0.5]);
    }

    #[test]
    fn committed_event_batches_survive_reopen_and_interval_rollback() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut writer = Writer::new(dir.path(), "g".into())?;
        let event = RigidEvent {
            kind: EventKind::Impact, tick: 2, offset: 0.0, time: 0.1,
            a: Endpoint::Unnamed { id: 17 }, b: Endpoint::Collider { node: "floor".into() },
            point: [0.; 3], normal: [0., -1., 0.], impulse: [0., -2., 0.],
        };
        let rejected = writer.interval(Time::ZERO, |i| {
            i.events("rejected", std::slice::from_ref(&event))?;
            anyhow::bail!("retry interval")
        });
        assert!(rejected.is_err());
        writer.interval(Time::ZERO, |i| {
            i.events::<RigidEvent>("quiet", &[])?;
            i.events("marker", &[serde_json::json!({"type":"crossing","time":0.1,"channel":4})])?;
            i.events("marbles", std::slice::from_ref(&event))
        })?;
        let path = dir.path().join("test.vtake");
        writer.publish(&path)?;
        let reader = Reader::open(&path, "g")?;
        assert!(reader.events("rejected").is_err());
        assert_eq!(reader.events("quiet")?.count(), 0);
        assert_eq!(reader.events("marker")?.next().unwrap()?["channel"], 4);
        let rows = reader.events("marbles")?.collect::<Result<Vec<_>>>()?;
        assert_eq!(serde_json::to_value(rows)?, serde_json::json!([event]));
        let report = serde_json::to_value(EventStreams(reader))?;
        assert_eq!(report["marbles"], serde_json::json!([event]));
        assert_eq!(report["marker"][0]["channel"], 4);
        assert_eq!(report["quiet"], serde_json::json!([]));
        Ok(())
    }

    #[test]
    fn published_index_matches_canonical_json() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("take.vtake");
        let mut writer = Writer::new(dir.path(), "génération 😀".into())?;
        let column = Array {
            scalar: Scalar::F32,
            components: 1,
            count: 1,
            semantic: "濃度".into(),
        };
        let time = Time::new(9_007_199_254_740_993, 7)?;
        let mut grid_to_world = [0.; 16];
        grid_to_world[0] = -0.0;
        grid_to_world[1] = 1e100;
        writer.append(
            "الدخان",
            time,
            Topology::SparseVolume { dimensions: [1; 3], grid_to_world, ambient_kelvin: Some(0.1) },
            &[(column, &1f32.to_le_bytes())],
        )?;
        writer.record_diagnostics(vec![RigidInterval {
            islands: vec![RigidIsland {
                bodies: vec![1], id: 1, limiting_elements: vec![2], sweeps: 8, uncertified_seconds: Some(0.1),
            }],
            notices: vec![RigidNotice::RigidSweepsExhausted { island: 1 }],
            outputs: vec!["الدخان".into()],
            solver: "مُحاكاة".into(),
            sweeps: 8,
            tick: 4,
        }], vec![SimulationNotice {
            code: "warning".into(),
            details: serde_json::from_str(r#"{"木":1.2300,"a":{"z":1e-1000,"b":0}}"#)?,
            message: "café".into(),
        }])?;
        writer.index.restart = Some(serde_json::from_str(r#"{"z":["😀"],"a":123456789012345678901234567890}"#)?);

        writer.index.events.insert("marbles".into(), vec![EventBatch { bytes: 0, start: 0 }]);
        let expected = serde_json::to_vec(&writer.index)?;
        let offset = writer.archive.stream_position()? as usize;
        writer.publish(&path)?;
        let bytes = std::fs::read(&path)?;
        let index = &bytes[offset..bytes.len() - 16];
        assert!(index.is_ascii());
        assert_eq!(std::str::from_utf8(index)?, std::str::from_utf8(&expected)?);
        Ok(())
    }

    #[test]
    fn take_rejects_obsolete_held_island_notice() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let current = dir.path().join("current.vtake");
        let mut writer = Writer::new(dir.path(), "held".into())?;
        let column = Array { semantic: "id".into(), scalar: Scalar::U32, count: 1, components: 1 };
        writer.append("crates", Time::ZERO, Topology::Instances { certified: true },
            &[(column, &7u32.to_le_bytes())])?;
        let offset = writer.archive.stream_position()?;
        writer.publish(&current)?;

        let bytes = std::fs::read(&current)?;
        let mut index: serde_json::Value = serde_json::from_slice(&bytes[offset as usize..bytes.len() - 16])?;
        index["rigid_holds"] = serde_json::json!({"rigid": {"bodies": [0], "seconds": 0.25, "ticks": 1}});
        index["rigid_intervals"] = serde_json::json!([{
            "islands": [{"bodies": [0], "id": 0, "limiting_elements": [3], "lost_seconds": 0.25, "sweeps": 32}],
            "notices": [
                {"code": "rigid_sweeps_exhausted", "island": 0},
                {"code": "rigid_unresolved_impact", "elements": [0, 3], "island": 0},
            ],
            "outputs": ["crates"],
            "solver": "rigid",
            "sweeps": 32,
            "tick": 1,
        }]);
        let mut held = bytes[..offset as usize].to_vec();
        serde_json::to_writer(&mut held, &index)?;
        held.extend_from_slice(&offset.to_le_bytes());
        held.extend_from_slice(MAGIC);
        let path = dir.path().join("held.vtake");
        std::fs::write(&path, held)?;

        let error = Reader::open(&path, "held").err().expect("obsolete notice should be rejected");
        assert!(format!("{error:#}").contains("rigid_unresolved_impact"), "{error:#}");
        Ok(())
    }

    #[test]
    fn concurrent_uncertified_islands_count_their_common_tail_once() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut writer = Writer::new(dir.path(), "test".into())?;
        let island = |id, uncertified_seconds| RigidIsland {
            id, bodies: vec![id], sweeps: 8, uncertified_seconds, limiting_elements: vec![],
        };
        let interval = |tick, islands| RigidInterval {
            tick, solver: "stack".into(), outputs: vec![], sweeps: 8, islands, notices: vec![],
        };
        writer.record_diagnostics(vec![
            interval(1, vec![island(2, Some(0.125)), island(5, Some(0.25))]),
            interval(2, vec![island(2, Some(0.125)), island(8, None)]),
        ], vec![])?;
        let path = dir.path().join("stack.vtake");
        writer.publish(&path)?;
        let reader = Reader::open(&path, "test")?;
        let uncertified = &reader.index.rigid_uncertified["stack"];
        assert_eq!(uncertified.ticks, 2);
        assert!((uncertified.seconds - 0.375).abs() < 1e-7);
        assert_eq!(uncertified.bodies.iter().copied().collect::<Vec<_>>(), [2, 5]);
        Ok(())
    }

    #[test]
    fn instance_interval_seeks_at_exact_and_approached_tick_boundaries() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("rigid.vtake");
        let mut writer = Writer::new(directory.path(), "generation".into())?;
        let column = Array { semantic: "id".into(), scalar: Scalar::U32, count: 1, components: 1 };
        let seconds = 100_000_000;
        let left = Time::integer(seconds);
        let right = Time::new(seconds * 480 + 1, 480)?;
        let middle = Time::new(seconds * 960 + 1, 960)?;
        for (time, certified) in [(left, false), (right, true)] {
            writer.append("pieces", time, Topology::Instances { certified }, &[(column.clone(), &[3, 0, 0, 0])])?;
        }
        writer.publish(&path)?;
        let reader = Reader::open(&path, "generation")?;
        assert!(reader.interval("pieces", &Germ::point(right.exact()))?.is_none());
        let at = Germ::point(middle.exact());
        let (end, weight) = reader.interval("pieces", &at)?.context("missing next tick")?;
        assert_eq!(end, right);
        assert!((weight - 0.5).abs() < 1e-6);
        assert!(matches!(reader.read("pieces", &Germ::point(end.exact()))?.topology,
            Topology::Instances { certified: true }));
        let (end, weight) = reader.interval("pieces", &Germ::left(right.exact()))?.context("missing approached tick")?;
        assert_eq!(end, right);
        assert!((weight - 1.).abs() < 1e-6);
        assert_eq!(reader.held_time("pieces", &Germ::point(left.exact()))?, left);
        Ok(())
    }

    /// Counts the reads an open makes; the index is one read whatever its size.
    struct Counted(Vec<u8>, std::cell::Cell<usize>);
    impl ReadAt for Counted {
        fn read_exact_at(&self, bytes: &mut [u8], offset: u64) -> std::io::Result<()> {
            self.1.set(self.1.get() + 1);
            let start = usize::try_from(offset).unwrap();
            bytes.copy_from_slice(self.0.get(start..start + bytes.len()).ok_or(std::io::ErrorKind::UnexpectedEof)?);
            Ok(())
        }
    }

    #[test]
    fn index_of_many_uncertified_ticks_is_one_read_and_shared_by_clones() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("wall.vtake");
        let mut writer = Writer::new(dir.path(), "wall".into())?;
        let column = Array { scalar: Scalar::F32, components: 1, count: 1, semantic: "distance".into() };
        let grid = Topology::Grid { dimensions: [1; 3], grid_to_world: [0.; 16] };
        for tick in 0..2 {
            writer.interval(Time::new(tick, 240)?, |interval|
                interval.append("wall", grid.clone(), &[(column.clone(), &(tick as f32).to_le_bytes())]))?;
        }
        // Thousands of islands in hundreds of degraded ticks stay compact in the payload
        // rather than bloating the JSON footer index.
        writer.record_diagnostics((0..400).map(|tick| RigidInterval {
            tick, solver: "rigid".into(), outputs: vec!["wall".into()], sweeps: 32,
            islands: (0..50).map(|id| RigidIsland {
                id, bodies: (id * 100..id * 100 + 100).collect(), sweeps: 32, uncertified_seconds: Some(0.001),
                limiting_elements: Vec::new(),
            }).collect(),
            notices: Vec::new(),
        }).collect(), Vec::new())?;
        writer.publish(&path)?;
        let bytes = std::fs::read(&path)?;
        // Compact binary RLE payload + tiny JSON footer (instead of >4 MB JSON footer).
        assert!(bytes.len() < 1 << 20, "{}", bytes.len());
        let counted = Counted(bytes, Default::default());
        let index = read_index(&counted, counted.0.len() as u64)?;
        assert_eq!((counted.1.get(), index.rigid_interval_batches.len()), (3, 1));
        assert!(index.rigid_intervals.is_empty());

        let reader = Reader::open(&path, "wall")?;
        let decoded = reader.rigid_intervals()?;
        assert_eq!(decoded.len(), 400);
        assert_eq!(decoded[399].islands[49].bodies.len(), 100);
        assert_eq!(decoded[399].islands[49].bodies[99], 4999);
        let clone = reader.clone();
        assert!(std::sync::Arc::ptr_eq(&reader.index, &clone.index));
        let late = Germ::point(Time::new(1, 240)?.exact());
        assert_eq!(clone.read("wall", &late)?.arrays[0].1, 1f32.to_le_bytes());
        assert_eq!(reader.read_column("wall", &Germ::point(Time::ZERO.exact()), "distance")?.1, 0f32.to_le_bytes());
        Ok(())
    }

    #[test]
    fn immutable_archive_holds_in_resource_clock_order() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("water.vtake");
        let mut writer = Writer::new(dir.path(), "first".into())?;
        let subframe = Time::new(1001, 48000)?;
        for (time, value) in [(Time::ZERO, 1f32), (subframe, 2f32)] {
            let column = Array {
                scalar: Scalar::F32,
                components: 1,
                count: 1,
                semantic: "distance".into(),
            };
            writer.interval(time, |interval| interval.append(
                "water_display",
                Topology::Grid {
                    dimensions: [1; 3],
                    grid_to_world: [
                        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
                    ],
                },
                &[(column, &value.to_le_bytes())],
            ))?;
        }
        writer.publish(&path)?;
        let message = format!("take destination {} already exists; remove it or choose another path", path.display());
        assert_eq!(Writer::check_destination(&path).unwrap_err().to_string(), message);
        assert_eq!(Writer::new(dir.path(), "second".into())?
            .publish(&path).unwrap_err().to_string(), message);
        assert!(Reader::open(&path, "second").is_err());
        let reader = Reader::open(&path, "first")?;
        let export = Reader::open_archive(&path)?;
        assert_eq!(export.generation(), "first");
        assert_eq!(export.outputs().collect::<Vec<_>>(), ["water_display"]);
        assert_eq!(
            export.sample_times("water_display")?.collect::<Vec<_>>(),
            [Time::ZERO, subframe]
        );
        let current = reader.read("water_display", &Germ::point(subframe.exact()))?;
        assert_eq!(current.arrays[0].1, 2f32.to_le_bytes());
        let previous = reader.read("water_display", &Germ::left(subframe.exact()))?;
        assert_eq!(previous.arrays[0].1, 1f32.to_le_bytes());
        Ok(())
    }

    #[test]
    fn curves_archive_round_trips_and_holds_on_clock() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("hair.vtake");
        let mut writer = Writer::new(dir.path(), "hair-gen".into())?;
        writer.set_clock("guides", Clock { t0: Time::ZERO, dt: quarter(1) })?;
        for tick in 0..=2 {
            let y = tick as f32;
            let positions: Vec<u8> = [0f32, y, 0., 0., y + 1., 0.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            let widths: Vec<u8> = [0.004f32, 0.002f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            let counts: Vec<u8> = [2u32].into_iter().flat_map(u32::to_le_bytes).collect();
            writer.append(
                "guides",
                quarter(tick),
                Topology::Curves { basis: CurveBasis::Centripetal },
                &[
                    (Array { scalar: Scalar::F32, components: 3, count: 2, semantic: "POSITION".into() }, &positions),
                    (Array { scalar: Scalar::F32, components: 1, count: 2, semantic: "widths".into() }, &widths),
                    (Array { scalar: Scalar::U32, components: 1, count: 1, semantic: "curve_vertex_counts".into() }, &counts),
                ],
            )?;
        }
        writer.publish(&path)?;

        let reader = Reader::open(&path, "hair-gen")?;
        let mid = Germ::point(Time::new(3, 8)?.exact());
        assert_eq!(reader.hold("guides", &mid)?, Hold::Faithful);
        assert_eq!(reader.hold("guides", &Germ::point(quarter(3).exact()))?, Hold::PastEnd { last: quarter(2) });
        let snap = reader.read("guides", &mid)?;
        assert_eq!(snap.time, quarter(1));
        assert_eq!(snap.topology, Topology::Curves { basis: CurveBasis::Centripetal });
        assert_eq!(snap.arrays.len(), 3);
        let summary = reader.summary();
        let guides = &summary.outputs["guides"];
        assert_eq!(guides.topology, TopologyKind::Curves);
        assert_eq!(guides.samples, 3);
        assert!(!guides.varying_counts);
        assert!(!guides.varying_schema);
        assert_eq!(guides.columns["POSITION"].min_count, 2);
        assert_eq!(guides.columns["curve_vertex_counts"].max_count, 1);

        let export_dir = dir.path().join("export");
        let export_err = interchange::export(&path, &export_dir)
            .expect_err("curves interchange export should be refused until OCurves lands");
        assert!(format!("{export_err:#}").contains("native .vtake archive"), "{export_err:#}");
        Ok(())
    }

    #[test]
    fn summary_reports_varying_topology_events_and_notices_from_index() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let empty_path = dir.path().join("empty.vtake");
        Writer::new(dir.path(), "empty-gen".into())?.publish(&empty_path)?;
        let empty_summary = Reader::open(&empty_path, "empty-gen")?.summary();
        assert!(empty_summary.outputs.is_empty());
        assert!(empty_summary.event_batches.is_empty());

        let path = dir.path().join("coupled.vtake");
        let mut writer = Writer::new(dir.path(), "coupled-gen".into())?;
        writer.set_clock("water", Clock { t0: Time::ZERO, dt: quarter(1) })?;
        // Remeshed water: vertex and index counts change every tick; optional column appears only on tick 1.
        for (tick, verts, indices) in [(0, 3u64, 3u64), (1, 5u64, 9u64), (2, 4u64, 6u64)] {
            let pos = vec![0u8; (verts * 12) as usize];
            let vel = vec![0u8; (verts * 12) as usize];
            let idx = vec![0u8; (indices * 4) as usize];
            let pt = vec![0u8; 24];
            let foam = vec![0u8; 8];
            writer.interval(quarter(tick), |interval| {
                interval.append(
                    "water",
                    Topology::Triangles,
                    &[
                        (Array { scalar: Scalar::F32, components: 3, count: verts, semantic: "POSITION".into() }, &pos),
                        (Array { scalar: Scalar::F32, components: 3, count: verts, semantic: "velocity".into() }, &vel),
                        (Array { scalar: Scalar::U32, components: 1, count: indices, semantic: "indices".into() }, &idx),
                    ],
                )?;
                let mut spray_cols = vec![
                    (Array { scalar: Scalar::F32, components: 3, count: 2, semantic: "POSITION".into() }, pt.as_slice()),
                ];
                if tick == 1 {
                    spray_cols.push((Array { scalar: Scalar::F32, components: 1, count: 2, semantic: "foam".into() }, foam.as_slice()));
                }
                interval.append("spray", Topology::Points, &spray_cols)?;
                // Two event rows in one committed batch confirm event_batches counts batches, not rows.
                interval.events("rigid", &[
                    serde_json::json!({"type": "impact", "tick": tick}),
                    serde_json::json!({"type": "break", "tick": tick}),
                ])
            })?;
        }
        writer.record_diagnostics(
            vec![],
            vec![SimulationNotice {
                code: "test_notice".into(),
                details: serde_json::json!({"tick": 1}),
                message: "ok".into(),
            }],
        )?;
        writer.publish(&path)?;

        let reader = Reader::open(&path, "coupled-gen")?;
        let summary = reader.summary();
        assert_eq!(summary.generation, "coupled-gen");
        assert_eq!(summary.simulation_notices, 1);
        assert_eq!(summary.event_batches.get("rigid"), Some(&3));

        let water = &summary.outputs["water"];
        assert_eq!(water.topology, TopologyKind::Triangles);
        assert_eq!(water.samples, 3);
        assert_eq!(water.first_time, quarter(0));
        assert_eq!(water.last_time, quarter(2));
        assert!(water.varying_counts);
        assert!(!water.varying_schema);
        assert_eq!((water.columns["POSITION"].min_count, water.columns["POSITION"].max_count), (3, 5));
        assert_eq!((water.columns["indices"].min_count, water.columns["indices"].max_count), (3, 9));

        let spray = &summary.outputs["spray"];
        assert_eq!(spray.topology, TopologyKind::Points);
        // Optional column present on only 1 of 3 samples triggers varying_counts even though POSITION stayed at 2.
        assert!(spray.varying_counts);
        assert!(!spray.varying_schema);
        assert_eq!(spray.columns["foam"].samples_present, 1);
        assert_eq!((spray.columns["POSITION"].min_count, spray.columns["POSITION"].max_count), (2, 2));
        Ok(())
    }

    #[test]
    fn elapsed_in_interval_tracks_sub_tick_offsets_and_clamps_outside_range() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("points.vtake");
        let mut writer = Writer::new(dir.path(), "gen".into())?;
        let pos = Array { scalar: Scalar::F32, components: 3, count: 1, semantic: "POSITION".into() };
        for tick in [1, 2, 3] {
            writer.append("rain", quarter(tick), Topology::Points, &[(pos.clone(), &[0; 12])])?;
        }
        writer.publish(&path)?;
        let playback = Playback::open(&path, "gen")?;
        let at = |n, d| Germ::point(Time::new(n, d).unwrap().exact());
        assert_eq!(playback.elapsed_in_interval("rain", &at(0, 1))?, 0.);
        assert_eq!(playback.elapsed_in_interval("rain", &at(1, 8))?, 0.);
        assert_eq!(playback.elapsed_in_interval("rain", &at(1, 4))?, 0.);
        assert!((playback.elapsed_in_interval("rain", &at(3, 8))? - 0.125).abs() < 1e-6);
        assert_eq!(playback.elapsed_in_interval("rain", &at(2, 4))?, 0.);
        assert!((playback.elapsed_in_interval("rain", &at(5, 8))? - 0.125).abs() < 1e-6);
        assert_eq!(playback.elapsed_in_interval("rain", &at(3, 4))?, 0.);
        assert_eq!(playback.elapsed_in_interval("rain", &at(1, 1))?, 0.);

        // Clocked simulation takes may record extra shutter-endpoint samples holding
        // the preceding canonical tick; elapsed time must stay relative to that tick.
        let clocked_path = dir.path().join("clocked.vtake");
        let mut writer = Writer::new(dir.path(), "gen2".into())?;
        writer.set_clock("rain", Clock { t0: Time::ZERO, dt: Time::new(1, 48)? })?;
        for n in 0..=4 {
            writer.append("rain", Time::new(n, 96)?, Topology::Points, &[(pos.clone(), &[0; 12])])?;
        }
        writer.publish(&clocked_path)?;
        let clocked = Playback::open(&clocked_path, "gen2")?;
        assert_eq!(clocked.elapsed_in_interval("rain", &at(2, 96))?, 0.);
        assert!((clocked.elapsed_in_interval("rain", &at(3, 96))? - 1. / 96.).abs() < 1e-6);
        assert!((clocked.elapsed_in_interval("rain", &at(7, 192))? - 3. / 192.).abs() < 1e-6);
        assert_eq!(clocked.elapsed_in_interval("rain", &at(4, 96))?, 0.);
        // Past the final tick's dt span [4/96, 6/96), elapsed clamps back to zero.
        assert_eq!(clocked.elapsed_in_interval("rain", &at(6, 96))?, 0.);
        Ok(())
    }
}
