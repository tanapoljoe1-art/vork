//! Keep deferred payloads under their actual basenames until publication.
//! A stopped metadata split can then finish the already rendered part of a
//! request from staging, even when it spans several previous generations.
use super::*;
use serde_json::{Map, Value};

const PREPARED: &str = "prepared";

pub(crate) struct Request {
    command: String,
    inputs: std::sync::OnceLock<blake3::Hash>,
}

impl Request {
    pub(crate) fn new(command: String) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            command,
            inputs: Default::default(),
        })
    }
}

pub(super) fn key(inputs: &Inputs, receipt: &Path) -> Result<Option<String>> {
    let Some(request) = &inputs.request else {
        return Ok(None);
    };
    let input_hash = match request.inputs.get() {
        Some(hash) => *hash,
        None => {
            let mut hash = blake3::Hasher::new();
            let mut paths: Vec<_> = inputs.paths.values().collect();
            paths.sort();
            for path in paths {
                let bytes = path.as_os_str().as_encoded_bytes();
                hash.update(&(bytes.len() as u64).to_le_bytes());
                hash.update(bytes);
                if fs::metadata(path)?.is_file() {
                    hash.update(
                        crate::asset_revision::FileVersion::read(path)?
                            .content
                            .as_bytes(),
                    );
                }
            }
            *request.inputs.get_or_init(|| hash.finalize())
        }
    };
    let mut hash = blake3::Hasher::new();
    hash.update(input_hash.as_bytes());
    hash.update(&(request.command.len() as u64).to_le_bytes());
    hash.update(request.command.as_bytes());
    hash.update(receipt.as_os_str().as_encoded_bytes());
    Ok(Some(hash.finalize().to_hex().to_string()))
}

pub(super) fn prepare(
    run: &Run,
    progress: &mut Progress,
    mut record: Map<String, Value>,
) -> Result<()> {
    let Some(key) = &run.prepared_key else {
        return Ok(());
    };
    let dir = run.work(progress)?.join(PREPARED);
    fs::create_dir(&dir)?;
    let mut files = Vec::new();
    for (path, staged, digest, role) in std::mem::take(&mut progress.pending) {
        let name = path.file_name().context("missing staged basename")?;
        let target = dir.join(name);
        staged.persist_noclobber(&target)?;
        files.push(serde_json::json!({"name": stored_name(name), "sha256": digest}));
        progress.pending.push((
            path,
            tempfile::TempPath::try_from_path(target)?,
            digest,
            role,
        ));
    }
    record.insert("schema".into(), RECEIPT_SCHEMA.into());
    record.insert(
        "output".into(),
        serde_json::json!([stored_name(destination_name(&run.path))]),
    );
    record.insert("files".into(), files.into());
    let path = dir.join(key);
    progress.prepared = Some(path.clone());
    let mut temp = tempfile::NamedTempFile::new_in(&dir)?;
    serde_json::to_writer(temp.as_file_mut(), &record)?;
    temp.persist_noclobber(path)?;
    Ok(())
}

/// From this point every pre-replacement receipt for the selected files has
/// been retired. Any matching frame after a hard stop was completed later.
pub(super) fn retired(progress: &mut Progress) -> Result<()> {
    if let Some(pending) = &mut progress.prepared {
        let retired = pending.with_extension("retired");
        move_noclobber(pending, &retired)?;
        *pending = retired;
        crash_point("retired", pending);
    }
    Ok(())
}

/// Retain the full selection's filename claims while a retry renders its gaps.
#[derive(Clone)]
pub(crate) struct Lease {
    claims: std::sync::Arc<[Claim]>,
    paths: Vec<PathBuf>,
    frames: RangeInclusive<u32>,
    outputs: Vec<Output>,
    protected: Vec<PathBuf>,
}

impl Lease {
    pub(super) fn protects(&self, path: &Path) -> bool {
        self.protected.iter().any(|p| p == path)
    }

    pub(super) fn for_selection(
        &self,
        paths: &[PathBuf],
        frames: &RangeInclusive<u32>,
        outputs: &[Output],
    ) -> Result<std::sync::Arc<[Claim]>> {
        anyhow::ensure!(
            paths == self.paths
                && self.frames.contains(frames.start())
                && self.frames.contains(frames.end())
                && outputs.iter().all(|o| self.outputs.contains(o)),
            "repair selection exceeds the claimed output names"
        );
        Ok(self.claims.clone())
    }
}

struct Prepared {
    path: PathBuf,
    record: Value,
    run: usize,
}

pub(crate) struct Repair {
    pub(crate) lease: Lease,
    pub(crate) missing: Vec<u32>,
    owner: OutputRun,
    prepared: Vec<Prepared>,
}

impl Repair {
    pub(crate) fn whole_selection(&self, span: &[u32]) -> bool {
        span.first() == Some(self.lease.frames.start())
            && span.last() == Some(self.lease.frames.end())
    }

    pub(crate) fn completed_sidecars(&self) -> Result<Vec<Value>> {
        let mut sidecars = Vec::new();
        for run in self.owner.runs.iter() {
            let names = fs::read_dir(&run.dir)?
                .map(|entry| entry.map(|e| e.file_name()))
                .collect::<std::io::Result<Vec<_>>>()?;
            for receipt in receipt_names(&run.path, &names) {
                let Some(head) = open_regular(&receipt).as_ref().and_then(read_head) else {
                    continue;
                };
                if !head.for_destination(&run.path)
                    || !head.files.iter().any(|f| {
                        ranges::frame_of(&run.path, &f.name)
                            .is_some_and(|i| self.lease.frames.contains(&i))
                    })
                {
                    continue;
                }
                sidecars.push(Value::String(receipt.display().to_string()));
                let chunk = selection_of(&run.path, receipt.file_name().unwrap());
                for suffix in ["timings.json", "camera.json"] {
                    let path = sidecar(&run.path, suffix, chunk.as_ref());
                    let name = stored_name(path.file_name().unwrap());
                    if head.files.iter().any(|file| file.name == name) {
                        sidecars.push(Value::String(path.display().to_string()));
                    }
                }
            }
        }
        Ok(sidecars)
    }

    pub(crate) fn finish(self) -> Result<()> {
        for prepared in self.prepared {
            let run = &self.owner.runs[prepared.run];
            let mut progress = run.progress.lock().unwrap_or_else(|e| e.into_inner());
            clear(&prepared.path, &prepared.record, run, &mut progress)?;
        }
        Ok(())
    }
}

fn clear(marker: &Path, record: &Value, run: &Run, progress: &mut Progress) -> Result<()> {
    {
        // Disjoint new writers may both supersede one wider interrupted run.
        let _gate = claim::Gate::open(&run.dir)?;
        if present(marker)?.is_none() {
            return Ok(());
        }
        anyhow::ensure!(
            retire_locked(marker, run, progress, |aside| open_regular(aside)
                .and_then(|file| serde_json::from_reader::<_, Value>(file).ok())
                .as_ref()
                == Some(record))?,
            "{} changed during recovery",
            marker.display()
        );
    }
    let stage = parent(marker);
    let files = record["files"].as_array().context("prepared files")?;
    let digests: BTreeMap<_, _> = files
        .iter()
        .filter_map(|f| Some((stored_bytes(&f["name"])?, f["sha256"].as_str()?)))
        .collect();
    for entry in fs::read_dir(stage)? {
        let entry = entry?;
        if let Some(digest) = digests.get(entry.file_name().as_encoded_bytes()) {
            retire_locked(&entry.path(), run, progress, |p| {
                payload_digest(p).as_deref() == Some(*digest)
            })?;
        }
    }
    let _ = fs::remove_dir(stage);
    Ok(())
}

fn retire_locked(
    path: &Path,
    run: &Run,
    progress: &mut Progress,
    matches: impl FnOnce(&Path) -> bool,
) -> Result<bool> {
    progress.moves += 1;
    let aside = run
        .work(progress)?
        .join(format!("recovered-{}", progress.moves));
    move_noclobber(path, &aside)?;
    if !matches(&aside) {
        move_noclobber(&aside, path)?;
        return Ok(false);
    }
    progress.displaced.push(aside);
    Ok(true)
}

fn staged_receipts(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut prepared = Vec::new();
    let read = match fs::read_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(prepared),
        result => result?,
    };
    for entry in read {
        let entry = entry?;
        if !entry
            .file_name()
            .as_encoded_bytes()
            .starts_with(RUN_PREFIX.as_bytes())
            || !entry.file_type()?.is_dir()
        {
            continue;
        }
        let stage = entry.path().join(PREPARED);
        if present(&stage)?.is_some_and(|metadata| metadata.is_dir()) {
            prepared.push(stage);
        }
    }
    Ok(prepared)
}

/// Once another command starts publishing an overlapping selection, its
/// predecessor is no longer a resumable request. This also applies to session
/// writers, which acquire the same output claims as one-shot commands.
pub(super) fn superseded(
    path: &Path,
    frames: &RangeInclusive<u32>,
    inputs: &Inputs,
) -> Result<Vec<(PathBuf, Value)>> {
    let mut found = Vec::new();
    for stage in staged_receipts(directory(path))? {
        let entries = match fs::read_dir(&stage) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            result => result?,
        };
        for entry in entries {
            let marker = entry?.path();
            if inputs.protected.contains(&marker)
                || inputs
                    .lease
                    .as_ref()
                    .is_some_and(|lease| lease.protects(&marker))
            {
                continue;
            }
            let Some(stem) = marker.file_stem().and_then(OsStr::to_str) else {
                continue;
            };
            if stem.len() != 64
                || !stem.bytes().all(|b| b.is_ascii_hexdigit())
                || marker.extension().is_some_and(|ext| ext != "retired")
            {
                continue;
            }
            let Some(record) =
                open_regular(&marker).and_then(|f| serde_json::from_reader::<_, Value>(f).ok())
            else {
                continue;
            };
            if record["schema"] == RECEIPT_SCHEMA
                && record["output"] == serde_json::json!([stored_name(destination_name(path))])
                && (record["files"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|file| {
                        ranges::frame_of(path, &file["name"]).is_some_and(|i| frames.contains(&i))
                    })
                    || record["frames"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(ranges::row_index)
                        .any(|i| frames.contains(&i)))
            {
                found.push((marker, record));
            }
        }
    }
    Ok(found)
}

pub(super) fn supersede(run: &Run, progress: &mut Progress) -> Result<()> {
    for (marker, record) in std::mem::take(&mut progress.superseded) {
        clear(&marker, &record, run, progress)?;
    }
    Ok(())
}

/// Match the command and admitted input contents before taking over any staging.
/// Completion is still determined solely by the visible receipts and their files.
pub(crate) fn restore(
    paths: &[PathBuf],
    frames: RangeInclusive<u32>,
    selection: Selection,
    outputs: &[Output],
    inputs: &Inputs,
) -> Result<Option<Repair>> {
    if inputs.request.is_none() {
        return Ok(None);
    }
    let mut candidates = Vec::new();
    for (index, path) in paths.iter().enumerate() {
        let stages = staged_receipts(directory(path))?;
        if stages.is_empty() {
            continue;
        }
        let receipt = sidecar(
            path,
            "meta.json",
            (selection == Selection::Chunk).then_some(&frames),
        );
        let expected = key(inputs, &receipt)?.context("missing recovery request")?;
        for stage in stages {
            let pending = stage.join(&expected);
            for marker in [pending.with_extension("retired"), pending] {
                if present(&marker)?.is_some() {
                    candidates.push((index, marker));
                }
            }
        }
    }
    if candidates.is_empty() {
        return Ok(None);
    }
    let mut replay_inputs = inputs.clone();
    replay_inputs.request = None;
    replay_inputs.protected = candidates.iter().map(|(_, path)| path.clone()).collect();
    let owner = OutputRun::begin(paths, outputs, frames.clone(), selection, &replay_inputs)?;
    let mut prepared = Vec::new();
    for (run, path) in candidates {
        if let Some(file) = open_regular(&path) {
            prepared.push(Prepared {
                run,
                path,
                record: serde_json::from_reader(file)?,
            });
        }
    }
    if prepared.is_empty() {
        return Ok(None);
    }
    // Until retirement, the entire replacement is still in staging, even
    // when no selected frame has a visible receipt.
    for item in &prepared {
        if item.path.extension().is_none() {
            replay(item, &owner.runs[item.run])?;
        }
    }
    let mut missing = std::collections::BTreeSet::new();
    for path in paths {
        missing.extend(incomplete_frames(path, frames.clone())?);
    }
    let lease = Lease {
        claims: owner._claims.clone(),
        paths: paths.to_vec(),
        frames,
        outputs: outputs.to_vec(),
        protected: replay_inputs.protected,
    };
    Ok(Some(Repair {
        missing: missing.into_iter().collect(),
        lease,
        owner,
        prepared,
    }))
}

fn replay(prepared: &Prepared, dest: &Run) -> Result<()> {
    let stage = parent(&prepared.path);
    let files = prepared.record["files"]
        .as_array()
        .context("missing prepared file list")?;
    let entries: BTreeMap<_, _> = fs::read_dir(stage)?
        .map(|e| {
            let name = e?.file_name();
            Ok((name.as_encoded_bytes().to_vec(), name))
        })
        .collect::<std::io::Result<_>>()?;
    let mut payloads = Vec::new();
    for file in files {
        let name = stored_bytes(&file["name"]).context("invalid prepared file name")?;
        let name = entries.get(&name).with_context(|| {
            format!(
                "missing prepared payload listed by {}",
                prepared.path.display()
            )
        })?;
        let target = dest.dir.join(name);
        anyhow::ensure!(
            dest.role(&target) == Some(Role::Payload),
            "unexpected prepared payload {}",
            target.display()
        );
        let mut input = open_regular(&stage.join(name)).context("missing prepared payload")?;
        let temp = dest.stage(&target, |f| {
            std::io::copy(&mut input, f)?;
            Ok(())
        })?;
        let digest = file_digests(&mut temp.reopen()?, false)?.0;
        anyhow::ensure!(
            file["sha256"] == digest,
            "prepared payload {} changed",
            target.display()
        );
        payloads.push((target, temp, digest));
    }
    dest.publish(payloads)?;
    dest.complete(&serde_json::to_vec(&prepared.record)?)
}
