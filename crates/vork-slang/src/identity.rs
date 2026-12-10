//! Conservative compiler-input identity. Slang owns lexing, preprocessing and
//! import resolution. Filesystem callbacks identify the reads and failed probes;
//! vork retains those observations for immutable subsequent compilation.
use super::*;

pub struct PreparedModules {
    root_tokens_used: bool,
    captured_code: Option<Vec<u8>>,
    work: Workspace,
    executable: PathBuf,
    main: PathBuf,
    args: Vec<String>,
    entries: Vec<(String, String)>,
    stage: crate::compile_memory::SlangStage,
    snapshot: Snapshot,
    identity: Vec<u8>,
    reflection: Option<(InputLayout, BTreeSet<String>)>,
}

/// A cheap exact-input validation receipt, stored by the renderer in its
/// ordinary content-addressed store. Failed resolver probes are dependencies
/// too: a new higher-priority file must force compiler resolution again.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InputIdentity {
    pub identity: Vec<u8>,
    supplied_only: bool,
    // File loads are digests; path types, absence and canonical identities retain
    // their exact values. Raw source bytes live only in the in-flight snapshot.
    #[serde(with = "filesystem::observations_serde")]
    observations: filesystem::Observations,
}

/// A captured closure made entirely from supplied modules. The only external
/// observations it may carry are missing path-type probes in declared search
/// roots. Relocation rechecks those exact probes, including binary-module
/// precedence, before returning an ordinary host-local receipt.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClosedInputIdentity {
    identity: Vec<u8>,
    roots: usize,
    missing: Vec<(usize, Vec<String>)>,
}
impl ClosedInputIdentity {
    pub fn relocate(&self, roots: &[PathBuf]) -> Option<InputIdentity> {
        if roots.len() != self.roots { return None; }
        let mut observations = filesystem::Observations::new();
        for (index, relative) in &self.missing {
            if relative.is_empty() || relative.iter().any(|c| c.is_empty() || matches!(c.as_str(), "." | "..") || c.contains(['/', '\\'])) { return None; }
            let path=relative.iter().fold(roots.get(*index)?.clone(),|path,part|path.join(part));
            let query = filesystem::Query { op: 2, path };
            if filesystem::observe(&query).is_some() { return None; }
            observations.insert(query, None);
        }
        Some(InputIdentity { identity: self.identity.clone(), supplied_only: true, observations })
    }
}
impl InputIdentity {
    /// Content fingerprints of compiler-read external files. Generated binding
    /// modules live in the compiler workspace and have no external receipt.
    pub fn loaded_files(&self) -> impl Iterator<Item = (&Path, &[u8])> {
        self.observations.iter().filter(|(query, _)| query.op == 0)
            .filter_map(|(query, bytes)| Some((query.path.as_path(), bytes.as_deref()?)))
    }

    pub fn closed(&self, roots: &[PathBuf]) -> Option<ClosedInputIdentity> {
        if !self.supplied_only { return None; }
        let mut missing = Vec::new();
        for (query, value) in &self.observations {
            if query.op != 2 || value.is_some() { return None; }
            let before = missing.len();
            // A query can belong to several overlapping/aliased roots. Retain
            // every mapping: after relocation they may name different paths.
            missing.extend(roots.iter().enumerate().filter_map(|(i, root)| {
                let relative = query.path.strip_prefix(root).ok()?;
                let parts:Option<Vec<String>>=relative.components().map(|c| match c {
                    std::path::Component::Normal(part)=>part.to_str().map(str::to_owned),_=>None,
                }).collect();
                let parts=parts?;
                (!parts.is_empty()).then_some((i,parts))
            }));
            if missing.len() == before { return None; }
        }
        Some(ClosedInputIdentity { identity: self.identity.clone(), roots: roots.len(), missing })
    }
    /// Verify that all receipts can describe one installation. Different stages
    /// may read different files, but must agree on every shared resolver query.
    pub fn verify_all<'a>(receipts: impl IntoIterator<Item = &'a Self>) -> Result<()> {
        let mut receipts = receipts.into_iter();
        let Some(first) = receipts.next() else { return Ok(()) };
        let Some(second) = receipts.next() else { return Ok(()) };
        let mut seen: BTreeMap<_, _> = first.observations.iter().collect();
        for receipt in std::iter::once(second).chain(receipts) {
            for (query, value) in &receipt.observations {
                if let Some(previous) = seen.insert(query, value) {
                    ensure!(previous == value, "Slang filesystem observation {} changed during compilation; retry the command", query.path.display());
                }
            }
        }
        Ok(())
    }
    /// Preserve both resolver paths when equal executable identities share a bin.
    pub fn merge_alias(&mut self, alias: Self) -> Result<()> {
        ensure!(self.identity == alias.identity, "material alias has a different compiler identity");
        self.verify(&alias)?;
        self.supplied_only &= alias.supplied_only;
        self.observations.extend(alias.observations);
        Ok(())
    }

    pub(super) fn supplied_only(&self) -> bool { self.supplied_only }

    pub fn valid(&self) -> bool { self.current() }
    fn current(&self) -> bool {
        current_observations(&self.observations, None)
    }
    /// A portable proof key must cover every resolver input of code generation.
    /// Native composition separately permits target-only inputs through `verify`.
    pub fn verify_proof(&self, expected: &Self) -> Result<()> {
        self.verify(expected)?;
        ensure!(self.observations.iter().all(|(query,value)|expected.observations.get(query)==Some(value)),
            "Slang proof observed resolver inputs absent from its compiler identity; cannot cache the result");
        Ok(())
    }
    /// Compare shared imported inputs, failed probes and canonical identities.
    pub fn verify(&self, expected: &Self) -> Result<()> {
        for (query,value) in &self.observations {
            if let Some(previous) = expected.observations.get(query) {
                ensure!(value == previous, "Slang filesystem observation {} changed during compilation; retry the command", query.path.display());
            }
        }
        Ok(())
    }
}

/// Keep source bytes for rollback and the same file witness used for other
/// authored assets. A source replayed from a prior revision has no live stamp.
#[derive(Clone, Debug)]
struct ModuleSource {
    bytes: std::sync::Arc<[u8]>,
    reads: Option<vork_inputs::Receipt>,
}
impl ModuleSource {
    fn capture(path: &Path) -> Result<Self> {
        if let Some(files) = vork_inputs::ExportBytes::current() {
            return Ok(Self { bytes: files.read(path)?, reads: None });
        }
        if !filesystem::RevisionFiles::current().is_live() {
            return Ok(Self { bytes: filesystem::RevisionFiles::read(path)?.into(), reads: None });
        }
        let reads = vork_inputs::Receipt::default();
        let bytes = { let _scope = reads.enter(); vork_inputs::bytes(path)? };
        Ok(Self { bytes, reads: Some(reads) })
    }
}

/// Shared resolver queries for one installed generation. Stage identities remain
/// separate cache keys, but a path is revalidated only once for the generation.
#[derive(Debug)]
pub struct InstalledInputs {
    pub host: vork_inputs::Receipt,
    source_bytes: std::sync::Arc<BTreeMap<PathBuf, ModuleSource>>,
    observations: std::sync::Arc<filesystem::Observations>,
    sealed_sources: bool,
}
impl Clone for InstalledInputs {
    fn clone(&self) -> Self {
        Self { host: self.host.fork(), source_bytes: self.source_bytes.clone(), observations: self.observations.clone(), sealed_sources: self.sealed_sources }
    }
}
impl Default for InstalledInputs {
    fn default() -> Self {
        Self { host: vork_inputs::Receipt::active(), source_bytes: Default::default(), observations: Default::default(), sealed_sources: false }
    }
}
impl InstalledInputs {
    pub fn is_empty(&self) -> bool { self.observations.is_empty() && self.host.is_empty() }

    /// Clones share this table until a stage records a new resolver query.
    pub fn shares_observations(&self, prior: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.observations, &prior.observations) && self.host.same(&prior.host)
    }

    /// Commit another reader's observations without losing a native worker's
    /// concurrent additions. A conflicting read leaves this capture untouched.
    pub fn include(&mut self, other: &Self) -> Result<()> {
        if self.shares_observations(other) || other.is_empty() { return Ok(()); }
        let mut combined = self.clone();
        for (query, value) in other.observations.iter() {
            if let Some(prior) = combined.observations.get(query) {
                ensure!(prior == value, "Slang filesystem observation {} changed during rendering; retry the command", query.path.display());
            } else {
                std::sync::Arc::make_mut(&mut combined.observations).insert(query.clone(), value.clone());
                if query.op == 0 && let Some(bytes) = other.source_bytes.get(&query.path) {
                    std::sync::Arc::make_mut(&mut combined.source_bytes).insert(query.path.clone(), bytes.clone());
                }
            }
        }
        combined.host.include(&other.host)?;
        *self = combined;
        Ok(())
    }

    /// The supplied root module was read by the renderer before Slang ran.
    pub fn record_source(&mut self, path: &Path, bytes: &[u8]) -> Result<()> {
        let path = vork_inputs::current_dir()?.join(path);
        let canonical = filesystem::observe(&filesystem::Query { op: 1, path: path.clone() })
            .context("resolve installed program source")?;
        for (op, value) in [(0, blake3::hash(bytes).as_bytes().to_vec()),
            (1, canonical)] {
            let query = filesystem::Query { op, path: path.clone() };
            self.insert(&query, &Some(value))?;
        }
        Ok(())
    }
    pub fn record(&mut self, receipt: &InputIdentity) -> Result<()> {
        for (query, value) in &receipt.observations { self.insert(query, value)?; }
        Ok(())
    }
    fn insert(&mut self, query: &filesystem::Query, value: &Option<Vec<u8>>) -> Result<()> {
        if let Some(previous) = self.observations.get(query) {
            ensure!(previous == value, "Slang filesystem observation {} changed during installation; retry the command", query.path.display());
        } else {
            if query.op == 0 && let Some(hash) = value {
                ensure!(!self.sealed_sources,
                    "program source {} was not resolved during export admission; cannot establish export identity", query.path.display());
                let bytes = ModuleSource::capture(&query.path)?;
                ensure!(blake3::hash(&bytes.bytes).as_bytes().as_slice() == hash,
                    "program source {} changed during installation; retry the command", query.path.display());
                std::sync::Arc::make_mut(&mut self.source_bytes).insert(query.path.clone(), bytes);
            }
            std::sync::Arc::make_mut(&mut self.observations).insert(query.clone(), value.clone());
        }
        Ok(())
    }
    pub fn sources_sealed(&self) -> bool { self.sealed_sources }

    /// Close the source set before a chunk renders. Compiler receipts recorded
    /// later must agree with these bytes and cannot introduce new source reads.
    pub fn seal_sources(&mut self) -> impl Iterator<Item = (&Path, blake3::Hash)> {
        self.sealed_sources = true;
        self.source_bytes.iter().map(|(path, source)| (path.as_path(), blake3::hash(&source.bytes)))
    }

    /// Compare the filesystem that caused an open to fail with later edits.
    pub fn live_stamp(&self) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        hash.update(self.host.live_stamp().as_bytes());
        for query in self.observations.keys() {
            match filesystem::fingerprint(query, &filesystem::observe(query)) {
                Some(value) => { hash.update(&(value.len() as u64).to_le_bytes()); hash.update(&value); }
                None => { hash.update(&u64::MAX.to_le_bytes()); }
            }
        }
        hash.finalize()
    }
    pub fn revision(&self) -> filesystem::RevisionFiles {
        let mut files = (*self.observations).clone();
        for (path, bytes) in self.source_bytes.iter() {
            files.insert(filesystem::Query { op: 0, path: path.clone() }, Some(bytes.bytes.to_vec()));
        }
        filesystem::RevisionFiles::new(files)
    }
    pub fn valid(&self) -> bool { self.host.valid() && current_observations(&self.observations, Some(&self.source_bytes)) }
}

fn current_observations(observations: &filesystem::Observations, sources: Option<&BTreeMap<PathBuf, ModuleSource>>) -> bool {
    // Failed searches commonly probe hundreds of module names below one
    // missing include directory. Resolve that parent once for this check;
    // existing directories still use the exact original filesystem query.
    let mut parents = BTreeMap::new();
    for (query, value) in observations {
        if query.op == 2 && value.is_none() && query.path.is_absolute() && let Some(parent) = query.path.parent() {
            *parents.entry(parent).or_insert(0usize) += 1;
        }
    }
    let missing = |parent: &Path| vork_inputs::ExportBytes::current().is_none() && filesystem::RevisionFiles::current().is_live() && fs::metadata(parent)
        .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound);
    let absent: std::collections::BTreeSet<_> = parents.into_iter()
        .filter_map(|(parent, count)| (count >= 8 && missing(parent)).then_some(parent)).collect();
    observations.iter().all(|(query, value)| {
        if query.op == 0 && filesystem::RevisionFiles::current().is_live()
            && let Some(reads) = sources.and_then(|map| map.get(&query.path)).and_then(|source| source.reads.as_ref()) {
            return reads.valid();
        }
        (query.op == 2 && value.is_none() && query.path.parent().is_some_and(|parent| absent.contains(parent)))
            || filesystem::fingerprint(query, &filesystem::observe(query)) == *value
    }) && absent.iter().all(|parent| missing(parent))
    // No absence survives this validation. A new include directory, even
    // one appearing during the check, must force compiler resolution.
}

pub(super) struct Snapshot {
    files: BTreeMap<PathBuf, Vec<u8>>,
    resolved: BTreeMap<PathBuf, PathBuf>,
    observations: filesystem::Observations,
    supplied_only: bool,
}

/// Verify the retained inputs used to produce each actual proof pass.
/// Shared imports must agree between passes, including failed search probes.
pub(super) fn check_imports(
    compiler: &Compiler,
    work: &Workspace,
    snapshot: &Snapshot,
) -> Result<()> {
    let receipt = snapshot.receipt(work, Vec::new());
    if let Some(expected) = &compiler.expected {
        receipt.verify(expected)?;
    }
    if let Some(captured) = &compiler.captured {
        let mut captured = captured.lock().unwrap();
        if let Some(previous) = captured.as_mut() {
            receipt.verify(previous)?;
            previous.supplied_only &= receipt.supplied_only;
            previous.observations.extend(receipt.observations);
        } else {
            *captured = Some(receipt);
        }
    }
    Ok(())
}

fn part(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

/// The compiler discovers dependencies, but never supplies serialized filesystem
/// state. Only code produced from our retained files may be published.
impl Snapshot {
    fn has_supplied_files(&self, supplied: &BTreeSet<PathBuf>) -> bool {
        self.files.keys().all(|p| supplied.contains(p))
            && self.observations.iter()
                .filter(|(q, value)| q.op == 0 && value.is_some())
                .all(|(q, _)| {
                    supplied.contains(&q.path)
                        || (q.path.extension().is_some_and(|e| e == "slang-module")
                            && supplied.contains(&q.path.with_extension("slang")))
                })
    }
    pub(super) fn compile(
        &self,
        command: &Command,
        work: crate::compile_memory::SlangWork,
    ) -> Result<std::process::Output> {
        Ok(filesystem::compile(command, Some(&self.observations), work)?.0)
    }

    pub(super) fn receipt(&self, work: &Workspace, identity: Vec<u8>) -> InputIdentity {
        InputIdentity {
            identity,
            supplied_only: self.supplied_only,
            observations: self.observations.iter().filter(|(q,_)| !q.path.starts_with(&work.0))
                .map(|(q,v)|(q.clone(),filesystem::fingerprint(q,v))).collect(),
        }
    }

    pub(super) fn dependencies(&self) -> Vec<PathBuf> {
        self.files.keys().cloned().collect()
    }

    pub(super) fn external_sources(&self, work: &Workspace) -> impl Iterator<Item = (&Path, &[u8])> {
        self.files.iter().filter(|(path, _)| !path.starts_with(&work.0))
            .map(|(path, bytes)| (path.as_path(), bytes.as_slice()))
    }
}

#[derive(Debug)]
pub struct MissingDependency(String);
impl std::fmt::Display for MissingDependency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Slang identity: {}", self.0)
    }
}
impl std::error::Error for MissingDependency {}

/// Report Slang's absent dependency at its referring source location, using
/// the failed lookups from this compile instead of guessing the search path.
fn missing_dependencies(work: &Path, diagnostics: &str, observations: &filesystem::Observations) -> Option<String> {
    let compact = |block: &str| -> Option<String> {
        let mut lines = block.lines();
        let header = lines.next()?;
        let location = lines.next()?.trim().strip_prefix("--> ")?;
        let file = if header == "error[E15300]: include file not found" {
            lines.find_map(|line| line.split_once("failed to find include file '").and_then(|(_, tail)| tail.strip_suffix("'")))?
        } else {
            header.strip_prefix("error[E00001]: cannot open file '")?.strip_suffix("'")?
        };
        if let Some(message) = file.strip_suffix(".slang").and_then(vork_scene::libraries::removed_module) { return Some(message); }
        let spelling = PathBuf::from(file.replace('\\', "/"));
        let paths: BTreeSet<_> = observations.iter()
            .filter(|(query, value)| value.is_none() && matches!(query.op, 0 | 2)
                && query.path.ends_with(&spelling) && !query.path.starts_with(work))
            .map(|(query, _)| &query.path)
            .collect();
        // Slang can also issue E00001 for other failures. Only replace a
        // diagnostic when it matches an actual failed dependency lookup.
        if paths.is_empty() { return None; }
        let label = format!("{location}: Slang dependency");
        let message = if paths.len() == 1 {
            vork_scene::v2::diagnostics::file_reference(&label, file, paths.first()?)
        } else {
            let tried = paths.iter().map(|path| format!("{path:?}")).collect::<Vec<_>>().join(", ");
            format!("{label}: file {file:?} (tried {tried})")
        };
        Some(format!("{message}: restore the file or correct the include/import"))
    };
    let mut text = String::new();
    let mut matched = false;
    for block in diagnostics.split_inclusive("--'") {
        let body = block.trim_start();
        if let Some(message) = compact(body) {
            text.push_str(&block[..block.len() - body.len()]);
            text.push_str(&message);
            matched = true;
        } else {
            text.push_str(block);
        }
    }
    matched.then(|| text.trim_end().to_owned())
}

/// Compile with Slang's filesystem interface, retaining the bytes actually
/// returned and every lookup result. The same callbacks serve repeat reads from
/// memory during this pass, so its output is already tied to retained inputs.
pub(super) fn capture_command(
    work: &Workspace,
    command: &mut Command,
    depfile: &Path,
    slang_work: crate::compile_memory::SlangWork,
) -> Result<(std::process::Output, Snapshot)> {
    capture_unit_command(work, command, depfile, None, slang_work)
}

pub(super) fn build_snapshot(
    work: &Workspace,
    observations: filesystem::Observations,
    dep_paths: Vec<PathBuf>,
) -> Result<Snapshot> {
    let mut snapshot = Snapshot {
        files: BTreeMap::new(),
        resolved: BTreeMap::new(),
        observations,
        supplied_only: false,
    };
    for (query, value) in &snapshot.observations {
        if query.op == 1 && !query.path.starts_with(&work.0) {
            if let Some(bytes) = value {
                let target = PathBuf::from(std::str::from_utf8(bytes)?);
                snapshot.resolved.insert(query.path.clone(), target);
            }
        }
    }
    for path in dep_paths {
        let bytes = snapshot
            .observations
            .get(&filesystem::Query {
                op: 0,
                path: path.clone(),
            })
            .and_then(Option::as_ref)
            .or_else(|| {
                snapshot.observations.iter().find_map(|(requested, bytes)| {
                    if requested.op != 0 {
                        return None;
                    }
                    let query = filesystem::Query {
                        op: 1,
                        path: requested.path.clone(),
                    };
                    let target = snapshot.observations.get(&query)?.as_ref()?;
                    (Path::new(std::str::from_utf8(target).ok()?) == path)
                        .then_some(bytes.as_ref())
                        .flatten()
                })
            })
            .with_context(|| {
                format!(
                    "Slang dependency {} was not read through its filesystem",
                    path.display()
                )
            })?;
        snapshot.files.insert(path, bytes.clone());
    }
    ensure!(
        snapshot.receipt(work, Vec::new()).current(),
        "Slang inputs changed during compilation; retry the command"
    );
    Ok(snapshot)
}

pub(super) fn capture_unit_command(
    work: &Workspace,
    command: &mut Command,
    depfile: &Path,
    checked_import: Option<filesystem::CheckedImport<'_>>,
    slang_work: crate::compile_memory::SlangWork,
) -> Result<(std::process::Output, Snapshot)> {
    let (output, observations) = filesystem::compile_unit(command, None, checked_import, slang_work)?;
    if !output.status.success() {
        let diagnostics = String::from_utf8_lossy(&output.stderr);
        // Slang owns import resolution, including nested imports and preprocessing.
        // Condense its missing-file diagnostic only for the retired bundled names.
        for line in diagnostics.lines() {
            if let Some(name) = line.strip_prefix("error[E00001]: cannot open file '")
                .and_then(|name| name.strip_suffix(".slang'"))
                && let Some(message) = vork_scene::libraries::removed_module(name) {
                bail!("{message}");
            }
        }
        if let Some(message) = missing_dependencies(&work.0, &diagnostics, &observations) {
            return Err(MissingDependency(message).into());
        }
        // Successful identity checks skip AST dumps. Recover the declarations only
        // when a failed member lookup needs the compiler's supported-name list.
        if diagnostics.contains("error[E30027]")
            && !command.get_args().any(|arg| arg == "-dump-ast") {
            command.arg("-dump-ast");
            filesystem::compile(command, None, crate::compile_memory::SlangWork::Frontend)?;
        }
        if let Some(message) = enums::missing_members(&work.0, &diagnostics)? {
            bail!("Slang identity: {message}");
        }
        let hint = compute::extent_hint(&diagnostics, &work.0, &observations);
        bail!("Slang identity: {diagnostics}{hint}");
    }
    let snapshot = build_snapshot(work, observations, depfile_paths(&read_compiler_text(depfile)?))?;
    Ok((output, snapshot))
}

/// The compiler's part of every receipt key. Only an admitted compiler has one, so no
/// receipt is looked up, reused or written for an executable that has not been checked.
impl Admitted<'_> {
    fn stage_policy(&self, mut policy: String) -> String {
        if let Some((name, source)) = self.compiler.stage_module {
            write!(policy, ":{name}:{}", blake3::hash(source.as_bytes())).unwrap();
        }
        if let Some(module) = &self.compiler.callback_module {
            write!(policy, ":sim:{}", blake3::hash(module.as_bytes())).unwrap();
        }
        policy
    }
    pub fn portable_input_policy(&self) -> String {
        self.stage_policy(format!("closed-filesystem-inputs-v2:{}:{INITIALIZATION}:{}",self.version(),std::env::consts::OS))
    }
    pub fn input_policy(&self) -> String {
        self.stage_policy(format!("filesystem-callbacks-v3:{}:{}", self.version(), self.compiler.executable.display()))
    }
}

impl Compiler {
    /// Search roots used by the filesystem adapter, in request order. Unknown
    /// external observations cannot be exported as a closed-input receipt.
    pub fn input_roots(&self, includes: &[PathBuf]) -> Result<Vec<PathBuf>> {
        let cwd = vork_inputs::current_dir()?;
        let mut roots: Vec<_> = includes.iter().map(|p| cwd.join(p)).collect();
        roots.push(self.executable.canonicalize()?.parent().context("Slang compiler directory")?.to_path_buf());
        // Windows canonicalize adds a verbatim prefix that the adapter removes
        // before handing paths to Slang. Compare roots in that same spelling.
        #[cfg(windows)]
        let roots = roots.iter().map(|p| PathBuf::from(filesystem::compiler_path(p))).collect();
        Ok(roots)
    }
    pub fn program_input_roots(&self, origin: &Path) -> Result<Vec<PathBuf>> {
        self.input_roots(&include_paths(origin))
    }
    pub fn with_identity(&self, identity: &InputIdentity) -> Self {
        Self { expected: Some(identity.clone()), ..self.clone() }
    }
    /// The current exact receipt associated with a caller's normalized proof key.
    pub fn input_identity(&self) -> Option<&InputIdentity> {
        self.expected.as_ref()
    }

    /// Run a proof against checked compiler input receipts. Changes between
    /// passes or before publication fail rather than caching mismatched output.
    pub fn capture_inputs<T>(&self, build: impl FnOnce(&Compiler) -> Result<T>) -> Result<(T, InputIdentity)> {
        let captured = std::sync::Arc::new(Mutex::new(None));
        let compiler = Self { captured: Some(captured.clone()), ..self.clone() };
        let result = build(&compiler)?;
        let receipt = captured.lock().unwrap().take().context("proof did not capture Slang inputs")?;
        ensure!(receipt.current(), "Slang inputs changed during compilation; retry the command");
        Ok((result, receipt))
    }

    /// Resolve and type-check a native entry without downstream optimization.
    /// Supplied modules retain conservative text identity; only reachable ones
    /// participate. External imports use compiler tokens where safe.
    pub fn prepare_modules(
        &self,
        modules: &[(&str, &str)],
        main: &str,
        entries: &[(&str, &str)],
        args: &[&str],
    ) -> Result<PreparedModules> {
        self.prepare_identity(
            modules,
            main,
            entries,
            args,
            None,
            None,
            &BTreeMap::new(),
            crate::compile_memory::SlangStage::Default,
        )
    }

    /// Generated material modules have compiler-proven input identities. Use
    /// those rather than allowing original comments in their retained source
    /// to re-enter native keys. Their generator/compiler policy is covered by
    /// the renderer's shader namespace; native-only dependencies are still
    /// resolved and keyed by this request.
    pub fn prepare_identified_modules(
        &self,
        modules: &[(&str, &str)],
        main: &str,
        entries: &[(&str, &str)],
        args: &[&str],
        identities: &BTreeMap<String, Vec<u8>>,
    ) -> Result<PreparedModules> {
        self.prepare_identified_modules_with_work(
            modules,
            main,
            entries,
            args,
            identities,
            crate::compile_memory::SlangStage::Default,
        )
    }

    pub fn prepare_identified_modules_with_work(
        &self,
        modules: &[(&str, &str)],
        main: &str,
        entries: &[(&str, &str)],
        args: &[&str],
        identities: &BTreeMap<String, Vec<u8>>,
        stage: crate::compile_memory::SlangStage,
    ) -> Result<PreparedModules> {
        self.prepare_identity(modules, main, entries, args, None, None, identities, stage)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_identity(
        &self,
        modules: &[(&str, &str)],
        main: &str,
        entries: &[(&str, &str)],
        args: &[&str],
        normalize_root: Option<bool>,
        compute_root: Option<&Path>,
        identities: &BTreeMap<String, Vec<u8>>,
        stage: crate::compile_memory::SlangStage,
    ) -> Result<PreparedModules> {
        let metal = args.windows(2).any(|pair| pair == ["-target", "metal"]);
        let capture_code = (metal && matches!(entries, [("path_material", "compute")] | [("path_coverage", "compute")]))
            || (entries == [("path_material", "callable")]
                && args.windows(2).any(|pair| pair == ["-target", "spirv"]))
            || entries == [("camera_program_eval", "compute")]
            || entries == [("hit_program_eval", "compute")];
        let job = if capture_code {
            crate::progress::Job::start(false)
        } else {
            crate::progress::Job::front_end()
        };
        let _progress = job.named(main);
        self.version()?;
        let cwd = vork_inputs::current_dir()?;
        let mut include = false;
        let absolute_args: Vec<String> = args.iter().map(|arg| {
            let value = if include { cwd.join(arg).components().collect::<PathBuf>().to_string_lossy().into_owned() } else { (*arg).to_owned() };
            include = *arg == "-I";
            value
        }).collect();
        let args: Vec<&str> = absolute_args.iter().map(String::as_str).collect();
        let args = args.as_slice();
        let checked_native = capture_code && entries != [("path_coverage", "compute")];
        let mode = filesystem::CheckedImport::for_identity_request(
            checked_native,
            identities,
            normalize_root,
            modules,
        );
        let try_virtual = matches!(mode, Some(filesystem::CheckedImport::Identity))
            && !capture_code
            && main == "program";
        let work = if try_virtual {
            Workspace::virtual_only()?
        } else {
            let w = Workspace::new()?;
            for (name, source) in modules {
                let path = w.0.join(format!("{name}.slang"));
                fs::create_dir_all(path.parent().unwrap())?;
                fs::write(path, source)?;
            }
            w
        };
        let main = work.0.join(format!("{main}.slang"));
        let depfile = work.0.join("capture.d");
        let mut command = Command::new(&self.executable);
        command
            .arg(&main)
            .current_dir(&work.0)
            .arg(INITIALIZATION)
            .arg("-I")
            .arg(&work.0);
        // The API reports dependencies without emitting code or a serialized
        // module. Resolve/type-check once before looking up the native artifact.
        command.args(args);
        let native = work.0.join(if metal { "callable.metal" } else { "callable.spv" });
        if capture_code {
            if metal && !args.contains(&"-line-directive-mode") {
                command.args(["-line-directive-mode", "none"]);
            }
            command.arg("-o").arg(&native);
        } else if normalize_root.is_some() {
            command.arg("-no-codegen");
        } else {
            command.args(["-no-codegen", "-dump-ast"]);
        }
        for (entry, stage) in entries {
            command.args(["-entry", entry, "-stage", stage]);
        }
        command
                .args(["-notes-disable", "88"])
                .arg("-depfile")
                .arg(&depfile);
        let slang_work = if capture_code {
            crate::compile_memory::SlangWork::Codegen(stage)
        } else {
            crate::compile_memory::SlangWork::Frontend
        };
        let virtual_mode = if try_virtual && compute_root.is_none() {
            Some(filesystem::CheckedImport::IdProbe)
        } else {
            mode
        };
        let virtual_hit = if try_virtual && let Some(mode) = virtual_mode {
            let mut file_map = BTreeMap::new();
            let mut vork_src: Option<&str> = None;
            let mut const_src: Option<&str> = None;
            for &(name, src) in modules {
                if name == "vork" {
                    vork_src = Some(src);
                } else if name == "vork_openpbr_constants" {
                    const_src = Some(src);
                }
                file_map.insert(format!("{name}.slang"), src.as_bytes().to_vec());
            }
            let stdlib = vork_src.zip(const_src).and_then(|(v, c)| {
                crate::stdlib_cache::get_cached(self, v, c)
            });
            let vfs = filesystem::VirtualFiles::new(file_map, stdlib);
            let cmd_args: Option<Vec<String>> = command
                .get_args()
                .map(|a| a.to_str().map(str::to_owned))
                .collect();
            if let Some(cmd_args) = cmd_args {
                filesystem::compile_unit_virtual(&self.executable, &work.0, &cmd_args, mode, vfs)?
            } else {
                None
            }
        } else {
            None
        };
        let mut probed_reflection: Option<(InputLayout, BTreeSet<String>)> = None;
        let mut probed_surface_return: Option<crate::SurfaceReturn> = None;
        let (output, mut snapshot) = if let Some(res) = virtual_hit {
            if !res.reflection_json.is_empty() && !res.reflection_decls.is_empty() {
                if let (Ok(val), Ok(decls_text)) = (
                    serde_json::from_slice::<Value>(&res.reflection_json),
                    std::str::from_utf8(&res.reflection_decls),
                ) && let Ok(inputs) = InputLayout::reflect(&val)
                {
                    let decls: BTreeSet<String> = decls_text
                        .lines()
                        .filter(|line| !line.is_empty())
                        .map(str::to_owned)
                        .collect();
                    if decls.contains("vork_entry") {
                        probed_reflection = Some((inputs, decls));
                    }
                }
            }
            if !res.surface_return.is_empty()
                && let Ok(name) = std::str::from_utf8(&res.surface_return)
            {
                probed_surface_return = crate::SurfaceReturn::from_slang_name(name);
            }
            let deps = res
                .dependencies
                .get(&depfile)
                .cloned()
                .unwrap_or_default();
            let snapshot = build_snapshot(&work, res.observations, deps)?;
            (
                std::process::Output {
                    status: filesystem::exit_status_ok(),
                    stdout: res.stdout,
                    stderr: res.stderr,
                },
                snapshot,
            )
        } else {
            if try_virtual {
                work.ensure_on_disk()?;
                for (name, source) in modules {
                    let path = work.0.join(format!("{name}.slang"));
                    fs::create_dir_all(path.parent().unwrap())?;
                    fs::write(path, source)?;
                }
            }
            let fallback_mode = if try_virtual { None } else { mode };
            if try_virtual {
                filesystem::mark_checked_route_ordinary();
            }
            capture_unit_command(&work, &mut command, &depfile, fallback_mode, slang_work)?
        };
        // Exact supplied filenames also exclude case-folded or parent-path
        // aliases whose resolution could differ on the installed filesystem.
        let supplied:BTreeSet<_>=modules.iter().map(|(name,_)|work.0.join(format!("{name}.slang"))).collect();
        snapshot.supplied_only=snapshot.has_supplied_files(&supplied);
        ensure!(
            output.status.success(),
            "Slang identity: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        // The receipt still names the actual opened files and missing probes.
        // A copied compute scene with the same resolved import tree can reuse
        // code. Preserve physical identities when a filename can affect output.
        let compute_root = compute_root.filter(|_| output.stderr.is_empty()
            && snapshot.files.values().all(|bytes| location_independent(bytes)));
        let logical_path = |path: &Path| -> PathBuf {
            if let Ok(module) = path.strip_prefix(&work.0) {return module.to_owned();}
            if let Some(relative) = compute_root.and_then(|root| path.strip_prefix(root).ok()) {
                return Path::new("/<compute-imports>").join(relative);
            }
            path.to_owned()
        };
        let mut dependencies: Vec<_> = snapshot.files.keys().cloned().collect();
        dependencies.sort_by_key(|path| logical_path(path));
        let mut identity = Vec::new();
        part(&mut identity, if normalize_root.is_some() { b"slang-input-filesystem-v1" } else { b"slang-input-filesystem-v1-dependencies" });
        part(&mut identity, VERSION.as_bytes());
        part(&mut identity, INITIALIZATION.as_bytes());
        let external = snapshot.files.keys().any(|path| !path.starts_with(&work.0));
        let mut options = args.iter();
        while let Some(arg) = options.next() {
            // A wholly embedded closure does not depend on unused external
            // search directories. This keeps bundled programs portable across
            // working directories. Exact-input receipts still validate lookups.
            if (!external || compute_root.is_some()) && *arg == "-I" {
                options.next();
                continue;
            }
            part(&mut identity, arg.as_bytes());
        }
        for (entry, stage) in entries {
            part(&mut identity, entry.as_bytes());
            part(&mut identity, stage.as_bytes());
        }
        let mut root_tokens_used = false;
        for path in dependencies {
            let bytes = snapshot
                .files
                .get(&path)
                .with_context(|| format!("Slang snapshot missing {}", path.display()))?;
            let supplied = path.strip_prefix(&work.0).ok();
            part(
                &mut identity,
                logical_path(&path).to_string_lossy().as_bytes(),
            );
            if let Some(relative) = supplied {
                let name = relative
                    .with_extension("")
                    .to_string_lossy()
                    .replace('\\', "/");
                if let Some(proven) = identities.get(&name) {
                    part(&mut identity, b"compiler-proven-material-module");
                    part(&mut identity, proven);
                    continue;
                }
            }
            let root = path == main;
            // -E is a token stream, not a serialization of preprocessor state.
            // Directives may affect that state without emitting tokens. Keep
            // their raw identity, and do the same for any diagnostic. This is
            // deliberately conservative (even a '#' in a string falls back).
            // Proof diagnostics are part of the cached Program. Native cache
            // payloads contain code only: an unrelated renderer warning must
            // not make a comment in an imported helper invalidate that code.
            let eligible = (normalize_root.is_none() || output.stderr.is_empty())
                && if root && normalize_root.is_some() {
                    normalize_root.unwrap()
                } else {
                    supplied.is_none() && !bytes.contains(&b'#')
                };
            if supplied.is_none() {
                reject_reserved(std::str::from_utf8(bytes)?, &path.display().to_string())?;
            }
            if eligible {
                let mut command = Command::new(&self.executable);
                command
                    // Dependencies include headers whose extensions do not
                    // identify a language when preprocessed on their own.
                    .args(["-lang", "slang"])
                    .arg(&path)
                    .current_dir(&work.0)
                    .arg(INITIALIZATION)
                    .arg("-I")
                    .arg(&work.0)
                    .args(args)
                    .args(["-E", "-line-directive-mode", "none"]);
                let tokens = snapshot.compile(&command, crate::compile_memory::SlangWork::Frontend)?;
                ensure!(
                    tokens.status.success(),
                    "preprocess Slang identity: {}",
                    String::from_utf8_lossy(&tokens.stderr)
                );
                if tokens.stderr.is_empty() {
                    root_tokens_used |= root;
                    part(&mut identity, &tokens.stdout);
                } else {
                    part(&mut identity, bytes);
                }
            } else {
                part(&mut identity, bytes);
            }
        }
        let mut bindings: Vec<_> = snapshot
            .resolved
            .iter()
            .map(|(path, target)| {
                (
                    logical_path(path),
                    logical_path(target),
                )
            })
            .collect();
        bindings.sort();
        for (path, target) in bindings {
            part(&mut identity, path.to_string_lossy().as_bytes());
            part(&mut identity, target.to_string_lossy().as_bytes());
        }
        let final_identity = blake3::hash(&identity).as_bytes().to_vec();
        if let Some(ret) = probed_surface_return {
            crate::record_surface_return(&final_identity, ret);
        }
        Ok(PreparedModules {
            root_tokens_used,
            captured_code: if capture_code {
                let code = fs::read(native)?;
                if metal { crate::metal_source::validate(std::str::from_utf8(&code)?)?; }
                Some(crate::metal_source::finalize(args, code)?)
            } else { None },
            work,
            executable: self.executable.clone(),
            main,
            args: args.iter().map(|s| s.to_string()).collect(),
            entries: entries
                .iter()
                .map(|(e, s)| (e.to_string(), s.to_string()))
                .collect(),
            stage,
            snapshot,
            identity: final_identity,
            reflection: probed_reflection,
        })
    }

    /// Surface proofs share the same normalized root and resolved imports.
    /// The returned compiler checks every proof subprocess's captured imports
    /// against this snapshot before returning a publishable result.
    pub fn prepare_program(
        &self,
        abi: &Abi,
        source: &str,
        origin: &Path,
    ) -> Result<PreparedProgram> {
        self.prepare_bound_program(abi,source,origin,"")
    }

    /// Generated compute bindings are trusted compiler input, separate from
    /// authored source so its reserved-name checks stay identical to compilation.
    pub fn prepare_bound_program(
        &self, abi: &Abi, source: &str, origin: &Path, bindings: &str,
    ) -> Result<PreparedProgram> {
        reject_reserved(source, "program")?;
        let mut root = abi.module();
        if let Some((_, module)) = self.stage_module {
            writeln!(root, "\n{module}")?;
        }
        let constants = renderer_registry::generate(true);
        let mut modules: Vec<_> = program_modules(&root, &constants).collect();
        if let Some(module) = &self.callback_module { modules.push(("sim_callback", module)); }
        let program=if bindings.is_empty() {program_text(source,origin)} else {compute::compute_source(source)};
        let program=if bindings.is_empty() {program} else {format!("import vork;\n{bindings}\n{program}")};
        modules.push(("program", &program));
        let includes = include_paths(origin);
        let mut args = vec!["-target", "wgsl"];
        let include_strings: Vec<_> = includes
            .iter()
            .map(|p| vork_inputs::current_dir().map(|cwd| cwd.join(p).display().to_string()))
            .collect::<std::io::Result<_>>()?;
        for include in &include_strings {
            args.extend(["-I", include]);
        }
        let prepared = self.prepare_identity(
            &modules,
            "program",
            &[],
            &args,
            Some(!source.contains('#') && !bindings.contains('#')),
            include_strings.first().filter(|_| !bindings.is_empty()).map(Path::new),
            &BTreeMap::new(),
            crate::compile_memory::SlangStage::Default,
        ).map_err(|error| if bindings.is_empty() {error} else {
            anyhow::anyhow!(compute::compute_diagnostic(&format!("{error:#}"), origin))
        })?;
        let expected = prepared.receipt();
        Ok(PreparedProgram {
            stable_program_origin: !bindings.is_empty(),
            compiler: Compiler { expected: Some(expected), ..self.clone() },
            prepared,
        })
    }
}

fn location_independent(bytes: &[u8]) -> bool {
    ![b"__FILE".as_slice(), b"__BASE_FILE", b"##", b"\\\n", b"\\\r"].iter()
        .any(|needle| bytes.windows(needle.len()).any(|part| part == *needle))
}

pub struct PreparedProgram {
    stable_program_origin: bool,
    compiler: Compiler,
    prepared: PreparedModules,
}
impl PreparedProgram {
    /// A diagnostic filename can be omitted only for a clean token identity
    /// over supplied modules. Reject path-sensitive macros and token assembly.
    pub fn can_relocate_origin(&self) -> bool {
        (self.prepared.root_tokens_used || self.stable_program_origin) && self.prepared.snapshot.supplied_only
            && self.prepared.snapshot.files.values().all(|bytes| location_independent(bytes))
    }

    pub fn identity(&self) -> &[u8] {
        self.prepared.identity()
    }
    pub fn compiler(&self) -> &Compiler {
        &self.compiler
    }
    pub fn receipt(&self) -> InputIdentity {
        self.prepared.receipt()
    }
    /// Reflected inputs and stage declarations captured during `@idprobe`, when
    /// available, allowing callers to skip a separate `reflect_program` pass.
    pub fn reflection(&self) -> Option<&(InputLayout, BTreeSet<String>)> {
        self.prepared.reflection.as_ref()
    }
}

impl PreparedModules {
    pub fn identity(&self) -> &[u8] {
        &self.identity
    }
    pub fn receipt(&self) -> InputIdentity {
        self.snapshot.receipt(&self.work, self.identity.clone())
    }
    pub fn compile(&self) -> Result<Vec<u8>> {
        if let Some(code) = &self.captured_code { return Ok(code.clone()); }
        self.work.ensure_on_disk()?;
        let _progress = crate::progress::Job::start(false).named(&self.main.file_stem().unwrap_or_default().to_string_lossy());
        let output = self.work.0.join("out");
        let mut command = Command::new(&self.executable);
        // Replay source with the immutable filesystem observations. Slang's
        // serialized modules rewrite import spellings and can misbind distinct
        // imports sharing a leaf name; they are not used as filesystem receipts.
        command
            .current_dir(&self.work.0)
            .arg(INITIALIZATION)
            .arg("-I")
            .arg(&self.work.0)
            .args(&self.args)
            .arg(&self.main);
        for (entry, stage) in &self.entries {
            command.args(["-entry", entry, "-stage", stage]);
        }
        let metal = self.args.windows(2).any(|a| a == ["-target", "metal"]);
        if metal && !self.args.iter().any(|a| a == "-line-directive-mode") {
            command.args(["-line-directive-mode", "none"]);
        }
        let depfile = self.work.0.join("native.d");
        command.arg("-depfile").arg(&depfile).arg("-o").arg(&output);
        let result = self
            .snapshot
            .compile(&command, crate::compile_memory::SlangWork::Codegen(self.stage))?;
        ensure!(
            result.status.success(),
            "slangc {}: {}",
            result.status,
            String::from_utf8_lossy(&result.stderr)
        );
        let allowed: BTreeSet<_> = self.snapshot.files.keys().cloned().collect();
        ensure!(depfile_paths(&read_compiler_text(&depfile)?).iter().all(|p| allowed.contains(p)),
            "Slang code generation escaped its captured dependency closure; cannot cache the result");
        let code = fs::read(output)?;
        if metal {crate::metal_source::validate(std::str::from_utf8(&code)?)?;}
        crate::metal_source::finalize(&self.args, code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publishing_stage_inputs_preserves_native_reads_and_refuses_conflicts_atomically() -> Result<()> {
        let work = Workspace::new()?;
        let record = |inputs: &mut InstalledInputs, name: &str, bytes: &[u8]| -> Result<()> {
            let path = work.0.join(name);
            fs::write(&path, bytes)?;
            inputs.record_source(&path, bytes)
        };
        let mut published = InstalledInputs::default();
        record(&mut published, "base.slang", b"base")?;
        let mut stage = published.clone();
        record(&mut stage, "display.slang", b"display")?;
        record(&mut published, "native.slang", b"native")?;
        published.include(&stage)?;
        let snapshot = published.clone();

        let mut conflicting = InstalledInputs::default();
        record(&mut conflicting, "added-before-conflict.slang", b"new")?;
        record(&mut conflicting, "native.slang", b"changed")?;
        assert!(published.include(&conflicting).is_err());
        assert!(published.shares_observations(&snapshot));
        assert_eq!(published.source_bytes.len(), 3);
        let revision = published.revision();
        let _scope = revision.enter();
        for (name, expected) in [("base", "base"), ("display", "display"), ("native", "native")] {
            assert_eq!(filesystem::RevisionFiles::read(&work.0.join(format!("{name}.slang")))?, expected.as_bytes());
        }
        Ok(())
    }

    #[test]
    fn identified_modules_sweep_workspace_path_lengths() -> Result<()> {
        const CHILD: &str = "VORK_TEST_SNAPSHOT_PATH_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let compiler = Compiler::discover();
            let material = "public float value(){return 0.25;}";
            let main = "import material; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}";
            for target in ["spirv", "metal"] {
                let ids = BTreeMap::from([("material".into(), b"proven-material".to_vec())]);
                let prepared = compiler.prepare_identified_modules(
                    &[("main", main), ("material", material)], "main",
                    &[("main", "compute")], &["-target", target], &ids)?;
                assert!(!prepared.compile()?.is_empty());
                assert!(prepared.receipt().valid());
            }
            return Ok(());
        }
        // Each subprocess gets its own TMPDIR (and Windows TEMP/TMP); never
        // mutate the multithreaded test runner's process environment.
        let root = Workspace::new()?;
        for length in 1..=40 {
            let directory = root.0.join("x".repeat(length));
            fs::create_dir(&directory)?;
            let output = Command::new(std::env::current_exe()?)
                .args(["--exact", "identity::tests::identified_modules_sweep_workspace_path_lengths", "--nocapture"])
                .env(CHILD, "1").env("TMPDIR", &directory)
                .env("TEMP", &directory).env("TMP", &directory).output()?;
            ensure!(output.status.success(), "workspace path length {length}: {}{}",
                String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        }
        Ok(())
    }

    #[test]
    fn a_missing_slang_dependency_names_the_observed_path() -> Result<()> {
        let compiler = Compiler::discover();
        let external = Workspace::new()?;
        let include_root = external.0.to_str().context("UTF-8 test path")?;
        for (source, file) in [
            ("#include \"missing/header.slang\"\n", "missing/header.slang"),
            ("import absent_module;\n", "absent_module.slang"),
        ] {
            let error = compiler.prepare_modules(&[("main", source)], "main", &[], &["-I", include_root])
                .err().context("accepted a missing Slang dependency")?;
            let text = format!("{error:#}");
            assert!(error.is::<MissingDependency>(), "{text}");
            assert_eq!(text.lines().count(), 1, "{text}");
            assert!(text.contains(&format!("{file:?}")), "{text}");
            let observed_path = filesystem::compiler_path(&external.0.join(file));
            assert!(text.contains(&format!("{observed_path:?}")), "{text}");
        }
        Ok(())
    }

    #[test]
    fn nested_import_and_textual_include_probes_track_new_files() -> Result<()> {
        let compiler = Compiler::discover();
        let external = Workspace::new()?;
        let first = external.0.join("first");
        let second = external.0.join("second");
        fs::create_dir_all(first.join("nested"))?;
        fs::create_dir_all(second.join("nested"))?;
        fs::write(second.join("nested/helper.slang"), "#include \"value.h\"\npublic float value(){return VALUE;}")?;
        fs::write(second.join("nested/value.h"), "#define VALUE 0.25\n")?;
        let first_text = first.display().to_string();
        let second_text = second.display().to_string();
        let modules = [("main", "import nested.helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}")];
        for target in ["spirv", "metal"] {
            let args = ["-target", target, "-I", &first_text, "-I", &second_text];
            let before = compiler.prepare_modules(&modules, "main", &[("main", "compute")], &args)?;
            let code = before.compile()?;
            assert!(before.receipt().valid());
            fs::write(first.join("nested/helper.slang"), "public float value(){return 0.75;}")?;
            assert!(!before.receipt().valid());
            let after = compiler.prepare_modules(&modules, "main", &[("main", "compute")], &args)?;
            assert_ne!(before.identity(), after.identity());
            assert_ne!(code, after.compile()?);
            assert_eq!(code, before.compile()?);
            fs::remove_file(first.join("nested/helper.slang"))?;
        }
        Ok(())
    }

    #[test]
    fn folded_alias_keeps_its_own_missing_probe() -> Result<()> {
        let work = Workspace::new()?;
        let roots = [work.0.join("first"), work.0.join("second")];
        for root in &roots { fs::create_dir(root)?; }
        let alias = ClosedInputIdentity {
            identity: vec![1],
            roots: 1,
            missing: vec![(0, vec!["helper.slang".into()])],
        };
        let mut folded = alias.relocate(&roots[..1]).unwrap();
        folded.merge_alias(alias.relocate(&roots[1..]).unwrap())?;
        assert!(folded.valid());
        fs::write(roots[1].join("helper.slang"), "")?;
        assert!(!folded.valid());
        Ok(())
    }

    #[test]
    fn proof_capture_rejects_import_changes_between_passes() -> Result<()> {
        let work=Workspace::new()?;
        let helper=work.0.join("helper.slang");
        fs::write(&helper,"public float value(){return 0.25;}")?;
        let origin=work.0.join("main.slang");
        let source="import helper; struct Inputs {}; import std.view; ViewResult view(ViewContext ctx, Inputs inputs){return finish_view(float3(value()),ctx,1.);}";
        let compiler=Compiler::discover();
        let result=compiler.capture_inputs(|compiler| {
            compiler.compile_display(&Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() },source,&origin,"first")?;
            fs::write(&helper,"public float value(){return 0.75;}")?;
            compiler.compile_display(&Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() },source,&origin,"second")
        });
        let error = format!("{:#}", result.unwrap_err());
        assert!(error.contains("changed during compilation"), "{error}");
        Ok(())
    }

    const SOURCE: &str = "struct Inputs {}; Closure surface(ShadingContext ctx, Inputs inputs) { Closure c; c.base_color=float3(value()); return c; }";

    #[test]
    fn same_leaf_library_imports_replay_captured_source() -> Result<()> {
        let compiler = Compiler::discover();
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let vork = abi.module();
        let modules = [
            ("vork", vork.as_str()),
            ("main", "import std.color; import blender.color; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=mix(blackbody(6500.),float3(.2)).x;}"),
            ("std/color", module_source("std/color").unwrap()),
            ("blender/color", module_source("blender/color").unwrap()),
        ];
        for target in ["spirv", "metal"] {
            let args = ["-target", target, "-O2", "-fp-mode", "precise"];
            let entries = [("main", "compute")];
            let prepared = compiler.prepare_modules(&modules, "main", &entries, &args)?;
            assert_eq!(prepared.compile()?, compiler.compile_modules(&modules, "main", &entries, &args)?, "{target}: captured replay must preserve imported functions");
        }
        Ok(())
    }

    #[test]
    fn missing_search_parents_are_rechecked() -> Result<()> {
        let work = Workspace::new()?;
        let parent = work.0.join("new-include");
        let receipt = InputIdentity {
            identity: Vec::new(), supplied_only: true,
            observations: (0..16).map(|i| (filesystem::Query {op: 2, path: parent.join(format!("module{i}.slang"))}, None)).collect(),
        };
        assert!(receipt.valid());
        fs::create_dir(&parent)?;
        fs::write(parent.join("module7.slang"), "public int value=7;")?;
        assert!(!receipt.valid(), "a newly populated include directory must invalidate every subsequent check");
        fs::remove_file(parent.join("module7.slang"))?;
        assert!(receipt.valid(), "existing directories retain exact failed probes");
        #[cfg(unix)] {
            fs::remove_dir(&parent)?;
            let target = work.0.join("target");
            fs::create_dir(&target)?;
            std::os::unix::fs::symlink(&target, &parent)?;
            assert!(receipt.valid());
            fs::write(target.join("module7.slang"), "public int value=7;")?;
            assert!(!receipt.valid(), "include-directory symlinks retain ordinary filesystem resolution");
        }
        Ok(())
    }

    #[test]
    fn checked_native_module_matches_source_codegen() -> Result<()> {
        let compiler = Compiler::discover();
        let modules = [
            ("main", "import helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){float x; result[id.x]=value()+x;}"),
            ("helper", "public float value(){return 0.25;}"),
        ];
        for target in ["spirv", "metal"] {
            let args = ["-target", target, "-O2", "-fp-mode", "precise"];
            let entries = [("main", "compute")];
            let prepared = compiler.prepare_modules(&modules, "main", &entries, &args)?;
            assert_eq!(prepared.compile()?, compiler.compile_modules(&modules, "main", &entries, &args)?, "{target}: checked module must preserve codegen, including initialization and precise math");
        }
        Ok(())
    }

    #[test]
    fn program_tokens_reuse_comments_but_invalidate_real_and_imported_changes() -> Result<()> {
        let compiler = Compiler::discover();
        let work = Workspace::new()?;
        let origin = work.0.join("material.slang");
        let helper = work.0.join("helper.slang");
        fs::write(&helper, "public float value(){return 0.25;}\n")?;
        let source = format!("import helper; {SOURCE}");
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let base = compiler.prepare_program(&abi, &source, &origin)?;
        let comment = compiler.prepare_program(
            &abi,
            &format!("// changed description\n{source}\n/* more */"),
            &origin,
        )?;
        assert!(
            base.identity() == comment.identity(),
            "root comment must hit"
        );
        fs::write(
            &helper,
            "// imported description\npublic float value() { return 0.25; }\n",
        )?;
        let comment = compiler.prepare_program(&abi, &source, &origin)?;
        assert!(
            base.identity() == comment.identity(),
            "imported comment must hit"
        );
        fs::write(&helper, "public float value(){return 0.75;}\n")?;
        let edited = compiler.prepare_program(&abi, &source, &origin)?;
        assert!(
            base.identity() != edited.identity(),
            "imported colour edit must miss"
        );
        let edited = compiler.prepare_program(
            &abi,
            &source.replace("float3(value())", "float3(0.5)"),
            &origin,
        )?;
        assert!(
            comment.identity() != edited.identity(),
            "root colour edit must miss"
        );
        fs::remove_file(&helper)?;
        assert!(
            compiler.prepare_program(&abi, &source, &origin).is_err(),
            "deleted import cannot hit"
        );
        fs::write(&helper, "public float value(){return 0.25;}\n")?;
        assert_eq!(
            base.identity(),
            compiler.prepare_program(&abi, &source, &origin)?.identity()
        );
        assert_ne!(
            base.identity(),
            compiler
                .prepare_program(&abi, &format!("#warning check me\n{source}"), &origin)?
                .identity(),
            "diagnostic cannot disappear behind a hit"
        );
        Ok(())
    }

    #[test]
    fn native_snapshot_tracks_resolution_and_codegen_uses_captured_bytes() -> Result<()> {
        let compiler = Compiler::discover();
        for target in ["spirv", "metal"] {
        let work = Workspace::new()?;
        let first = work.0.join("first");
        let second = work.0.join("second");
        fs::create_dir(&first)?;
        fs::create_dir(&second)?;
        let helper = second.join("helper.slang");
        fs::write(&helper, "public float value(){return 0.25;}")?;
        let main = "import helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}";
        let modules = [
            ("main", main),
            ("unused", "public float unrelated(){return 1.;}"),
        ];
        let first_text = first.display().to_string();
        let second_text = second.display().to_string();
        let args = ["-target", target, "-I", &first_text, "-I", &second_text];
        let base = compiler.prepare_modules(&modules, "main", &[("main", "compute")], &args)?;
        let binary = base.compile()?;
        let mut artifacts = BTreeMap::new();
        artifacts.insert(base.identity().to_vec(), binary.clone());
        assert!(base.receipt().valid());
        fs::write(&helper, "// comment\npublic float value(){return 0.25;}")?;
        assert!(
            !base.receipt().valid(),
            "changed imported bytes must revalidate with the compiler"
        );
        let comment = compiler.prepare_modules(
            &[
                ("main", main),
                ("unused", "public float unrelated(){return 9.;}"),
            ],
            "main",
            &[("main", "compute")],
            &args,
        )?;
        assert!(
            base.identity() == comment.identity(),
            "unused modules and imported comments must hit"
        );
        assert_eq!(
            artifacts.get(comment.identity()),
            Some(&binary),
            "comment edit reuses the stored artifact"
        );
        fs::write(&helper, "public float value(){return 0.75;}")?;
        let edited = compiler.prepare_modules(&modules, "main", &[("main", "compute")], &args)?;
        assert_ne!(base.identity(), edited.identity());
        assert!(
            !artifacts.contains_key(edited.identity()),
            "real imported edit must miss"
        );
        assert_ne!(
            binary,
            edited.compile()?,
            "semantic import edit must produce a new artifact"
        );
        assert_eq!(
            binary,
            base.compile()?,
            "concurrent edit cannot change the keyed snapshot's code"
        );
        fs::write(
            first.join("helper.slang"),
            "public float value(){return 0.5;}",
        )?;
        assert!(
            !edited.receipt().valid(),
            "a previously failed resolution probe is now a file"
        );
        let shadowed = compiler.prepare_modules(&modules, "main", &[("main", "compute")], &args)?;
        assert_ne!(
            edited.identity(),
            shadowed.identity(),
            "new higher-priority file must invalidate"
        );
        assert_ne!(edited.compile()?, shadowed.compile()?);
        let before = edited.receipt();
        let after = shadowed.receipt();
        InputIdentity::verify_all([&before, &before])?;
        assert!(InputIdentity::verify_all([&before, &after]).is_err());
        }
        Ok(())
    }

    #[test]
    fn proven_generated_modules_do_not_reintroduce_original_comments() -> Result<()> {
        let compiler = Compiler::discover();
        for target in ["spirv", "metal"] {
        let work = Workspace::new()?;
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let origin = work.0.join("material.slang");
        let material = "public float value(){return 0.25;}";
        let main = "import material; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}";
        let proof = compiler.prepare_program(&abi, material, &origin)?;
        let ids = BTreeMap::from([("material".into(), proof.identity().to_vec())]);
        let args = ["-target", target];
        let base = compiler.prepare_identified_modules(
            &[("main", main), ("material", material)],
            "main",
            &[("main", "compute")],
            &args,
            &ids,
        )?;
        let binary = base.compile()?;
        let comment = format!("// retained source after a proof-cache rebuild\n{material}");
        let comment_proof = compiler.prepare_program(&abi, &comment, &origin)?;
        assert_eq!(proof.identity(), comment_proof.identity());
        let comment = compiler.prepare_identified_modules(
            &[("main", main), ("material", &comment)],
            "main",
            &[("main", "compute")],
            &args,
            &ids,
        )?;
        assert_eq!(base.identity(), comment.identity());
        let edit = material.replace("0.25", "0.75");
        let edited_proof = compiler.prepare_program(&abi, &edit, &origin)?;
        let ids = BTreeMap::from([("material".into(), edited_proof.identity().to_vec())]);
        let edited = compiler.prepare_identified_modules(
            &[("main", main), ("material", &edit)],
            "main",
            &[("main", "compute")],
            &args,
            &ids,
        )?;
        assert_ne!(base.identity(), edited.identity());
        assert_ne!(binary, edited.compile()?);
        }
        Ok(())
    }

    #[test]
    fn unrelated_native_diagnostics_do_not_invalidate_imported_comments() -> Result<()> {
        let compiler = Compiler::discover();
        let work = Workspace::new()?;
        let helper = work.0.join("helper.slang");
        fs::write(&helper, "public float value(){return 0.25;}")?;
        let include = work.0.display().to_string();
        let args = ["-target", "spirv", "-I", &include];
        let main = "#warning renderer diagnostic\nimport helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}";
        let base =
            compiler.prepare_modules(&[("main", main)], "main", &[("main", "compute")], &args)?;
        fs::write(
            &helper,
            "// imported description\npublic float value(){return 0.25;}",
        )?;
        let comment =
            compiler.prepare_modules(&[("main", main)], "main", &[("main", "compute")], &args)?;
        assert_eq!(base.identity(), comment.identity());
        Ok(())
    }

    #[test]
    fn target_only_imports_invalidate_native_artifacts_on_both_targets() -> Result<()> {
        let compiler = Compiler::discover();
        let work = Workspace::new()?;
        fs::write(
            work.0.join("helper.slang"),
            "#if defined(NATIVE_LINK)\nimport leaf;\npublic float value(){return leaf_value();}\n#else\npublic float value(){return 0.25;}\n#endif\n",
        )?;
        let leaf = work.0.join("leaf.slang");
        let origin = work.0.join("material.slang");
        let source = format!("import helper; {SOURCE}");
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let proof = compiler.prepare_program(&abi, &source, &origin)?;
        let main = "import helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}";
        let include = work.0.display().to_string();
        for target in ["spirv", "metal"] {
            fs::write(&leaf, "public float leaf_value(){return 0.25;}")?;
            let args = ["-target", target, "-DNATIVE_LINK=1", "-I", &include];
            let before = compiler.prepare_modules(
                &[("main", main)],
                "main",
                &[("main", "compute")],
                &args,
            )?;
            let binary = before.compile()?;
            fs::write(&leaf, "public float leaf_value(){return 0.75;}")?;
            assert!(!before.receipt().valid());
            let after = compiler.prepare_modules(
                &[("main", main)],
                "main",
                &[("main", "compute")],
                &args,
            )?;
            assert_ne!(before.identity(), after.identity());
            assert_ne!(
                binary,
                after.compile()?,
                "{target}: native-only import must change code"
            );
            assert_eq!(
                proof.identity(),
                compiler.prepare_program(&abi, &source, &origin)?.identity(),
                "the WGSL proof alone does not see this dependency"
            );
        }
        Ok(())
    }

    #[test]
    #[cfg(unix)]
    fn imported_program_ignores_unreadable_descendants() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let compiler = Compiler::discover();
        let external = Workspace::new()?;
        fs::write(external.0.join("helper.slang"), "public float value(){return 0.25;}")?;
        std::os::unix::fs::symlink("loop", external.0.join("loop"))?;
        let include = external.0.to_string_lossy();
        let modules = [("main", "import helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}")];
        for layout in ["unreadable", "one/two/unreadable", "home/Library"] {
            let blocked = external.0.join(layout);
            fs::create_dir_all(&blocked)?;
            fs::set_permissions(&blocked, fs::Permissions::from_mode(0))?;
            let result = (|| -> Result<()> {
                for target in ["spirv", "metal"] {
                    let args = ["-target", target, "-I", &include];
                    let prepared = compiler.prepare_modules(&modules, "main", &[("main", "compute")], &args)?;
                    assert!(prepared.receipt().valid());
                    assert!(!prepared.compile()?.is_empty());
                }
                Ok(())
            })();
            fs::set_permissions(&blocked, fs::Permissions::from_mode(0o700))?;
            result?;
        }
        Ok(())
    }

    #[test]
    fn bound_compute_identity_follows_relocated_import_contents() -> Result<()> {
        let compiler=Compiler::discover();
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let first=Workspace::new()?;
        let second=Workspace::new()?;
        let source="#include \"callback.slang\"\nstruct Inputs {}; void compute(ComputeContext c,Inputs i) { output_store(c.id.x,callback()); }";
        let bindings="void output_store(uint i,uint v) {}";
        let prepare=|folder:&Path,name:&str| -> Result<Vec<u8>> {
            Ok(compiler.prepare_bound_program(&abi,source,&folder.join(name),bindings)?.identity().to_vec())
        };
        for folder in [&first.0,&second.0] {
            fs::write(folder.join("callback.slang"),"uint callback(){return 17u;}")?;
        }
        let key=prepare(&first.0,"campfire.slang")?;
        assert_eq!(key,prepare(&second.0,"candle.slang")?);
        fs::write(second.0.join("callback.slang"),"uint callback(){return 18u;}")?;
        assert_ne!(key,prepare(&second.0,"candle.slang")?);
        Ok(())
    }

    #[test]
    fn relative_program_origins_and_native_search_paths_use_callers_directory() -> Result<()> {
        let compiler = Compiler::discover();
        let unique = Workspace::new()?;
        let local = Workspace(
            std::env::current_dir()?.join(unique.0.file_name().unwrap()),
            std::sync::atomic::AtomicBool::new(true),
        );
        fs::create_dir(&local.0)?;
        fs::write(local.0.join("helper.slang"), "public float value(){return 0.25;}")?;
        let relative = local.0.file_name().unwrap().to_str().unwrap();
        let modules = [("main", "import helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}")];
        for target in ["spirv", "metal"] {
            let prepared = compiler.prepare_modules(&modules, "main", &[("main", "compute")], &["-target", target, "-I", relative])?;
            assert!(prepared.receipt().valid());
            assert!(!prepared.compile()?.is_empty());
        }
        assert_eq!(include_paths(Path::new("material.slang")), [PathBuf::from(".")]);
        let source = format!("import \"{relative}/helper.slang\"; {SOURCE}");
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        compiler.prepare_program(&abi, &source, Path::new("material.slang"))?;
        Ok(())
    }

    #[test]
    #[cfg(unix)]
    fn file_symlink_names_are_captured_and_probed() -> Result<()> {
        let compiler = Compiler::discover();
        let external = Workspace::new()?;
        let first = external.0.join("first");
        let second = external.0.join("second");
        fs::create_dir(&first)?;
        fs::create_dir(&second)?;
        let implementation = external.0.join("implementation.slang");
        fs::write(&implementation, "public float value(){return 0.25;}")?;
        std::os::unix::fs::symlink(&implementation, second.join("helper.slang"))?;
        let first_text = first.display().to_string();
        let second_text = second.display().to_string();
        let modules = [("main", "import helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}")];
        for target in ["spirv", "metal"] {
            let args = ["-target", target, "-I", &first_text, "-I", &second_text];
            let before = compiler.prepare_modules(&modules, "main", &[("main", "compute")], &args)?;
            let code = before.compile()?;
            assert!(before.receipt().valid());
            fs::write(first.join("helper.slang"), "public float value(){return 0.75;}")?;
            assert!(!before.receipt().valid());
            let after = compiler.prepare_modules(&modules, "main", &[("main", "compute")], &args)?;
            assert_ne!(before.identity(), after.identity());
            assert_ne!(code, after.compile()?);
            assert_eq!(code, before.compile()?);
            fs::remove_file(first.join("helper.slang"))?;
        }
        Ok(())
    }

    #[test]
    #[cfg(unix)]
    fn changing_a_symlink_revalidates_even_when_its_bytes_match() -> Result<()> {
        let compiler = Compiler::discover();
        let work = Workspace::new()?;
        let first = work.0.join("one");
        let second = work.0.join("two");
        fs::create_dir(&first)?;
        fs::create_dir(&second)?;
        for directory in [&first, &second] {
            fs::write(
                directory.join("helper.slang"),
                "public float value(){return 0.25;}",
            )?;
        }
        let link = work.0.join("selected");
        std::os::unix::fs::symlink(&first, &link)?;
        let include = link.display().to_string();
        let args = ["-target", "spirv", "-I", &include];
        let main = "import helper; RWStructuredBuffer<float> result; [numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID){result[id.x]=value();}";
        let base =
            compiler.prepare_modules(&[("main", main)], "main", &[("main", "compute")], &args)?;
        assert!(base.receipt().valid());
        let binary = base.compile()?;
        fs::remove_file(&link)?;
        std::os::unix::fs::symlink(&second, &link)?;
        assert!(
            !base.receipt().valid(),
            "matching file bytes do not prove the same resolution"
        );
        fs::write(
            second.join("helper.slang"),
            "public float value(){return 0.75;}",
        )?;
        let edited =
            compiler.prepare_modules(&[("main", main)], "main", &[("main", "compute")], &args)?;
        assert_ne!(base.identity(), edited.identity());
        assert_ne!(binary, edited.compile()?);
        Ok(())
    }

    #[test]
    fn proof_cannot_publish_against_an_old_dependency_snapshot() -> Result<()> {
        let compiler = Compiler::discover();
        let work = Workspace::new()?;
        fs::write(
            work.0.join("helper.slang"),
            "public float value(){return 0.25;}",
        )?;
        let source = format!("import helper; {SOURCE}");
        let origin = work.0.join("material.slang");
        let abi = Abi {
            aov_count: 0,
            context: Abi::spec_context(),
            closure: openpbr_fields(),
        };
        let prepared = compiler.prepare_program(&abi, &source, &origin)?;
        fs::write(
            work.0.join("helper.slang"),
            "public float value(){return 0.75;}",
        )?;
        let error = prepared
            .compiler()
            .stages(&abi, &source, &origin)
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("changed during compilation"),
            "{error:#}"
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "identity_matrix.rs"]
mod matrix;

#[cfg(test)]
mod closed_input_tests {
    use super::*;

    #[test]
    fn closed_input_rejects_filesystem_dependent_supplied_aliases() {
        let path=PathBuf::from("/workspace/helper.slang");
        let supplied=[path.clone()].into();
        let mut snapshot=Snapshot {files:[(path.clone(),vec![])].into(),resolved:Default::default(),
            observations:[(filesystem::Query {op:0,path},Some(vec![]))].into(),supplied_only:false};
        assert!(snapshot.has_supplied_files(&supplied));
        for alias in ["/workspace/HELPER.slang","/workspace/nested/../helper.slang","/external/helper.slang"] {
            snapshot.observations.clear();
            snapshot.observations.insert(filesystem::Query {op:0,path:PathBuf::from(alias)},Some(vec![]));
            assert!(!snapshot.has_supplied_files(&supplied),"captured alias {alias} must be resolved again");
        }
    }

    #[test]
    fn closed_input_requires_only_mapped_absent_type_probes() {
        let roots=vec![PathBuf::from("/build/includes")];
        let query=filesystem::Query {op:2,path:roots[0].join("helper.slang-module")};
        let mut input=InputIdentity {identity:vec![1,2,3],supplied_only:true,observations:[(query.clone(),None)].into()};
        assert!(input.closed(&roots).is_some());
        input.supplied_only=false;
        assert!(input.closed(&roots).is_none(),"every loaded dependency must be supplied");
        input.supplied_only=true;
        input.observations.insert(query.clone(),Some(vec![1]));
        assert!(input.closed(&roots).is_none(),"existing external files are not closed");
        input.observations.clear();
        input.observations.insert(filesystem::Query {op:0,..query.clone()},None);
        assert!(input.closed(&roots).is_none(),"even absent file loads require ordinary capture");
        input.observations.clear();input.observations.insert(query,None);
        assert!(input.closed(&[PathBuf::from("/elsewhere")]).is_none());
    }

    #[test]
    fn closed_input_rechecks_each_relocated_root_and_rejects_escape() -> Result<()> {
        let root=std::env::temp_dir().join(format!("vork-closed-input-{}",std::process::id()));
        let roots=vec![root.join("first"),root.join("second")];
        for path in &roots {fs::create_dir_all(path)?;}
        // Identical source roots can become distinct after relocation. Neither
        // occurrence may lose its absent-file proof.
        let old=PathBuf::from("/closed-input-build");
        let input=InputIdentity {identity:vec![4,5],supplied_only:true,observations:[(filesystem::Query {op:2,path:old.join("helper.slang-module")},None)].into()};
        let closed=input.closed(&[old.clone(),old]).unwrap();
        assert_eq!(closed.missing.len(),2);
        assert_eq!(closed.relocate(&roots).unwrap().identity,input.identity);
        for path in &roots {
            let file=path.join("helper.slang-module");fs::write(&file,b"new module")?;
            assert!(closed.relocate(&roots).is_none(),"new import precedence must miss");
            fs::remove_file(file)?;
        }
        assert!(closed.relocate(&roots[..1]).is_none());
        let mut invalid=closed.clone();invalid.missing[0].1=vec!["..".into(),"escape".into()];
        assert!(invalid.relocate(&roots).is_none());
        invalid.missing[0].1=vec!["/absolute".into()];assert!(invalid.relocate(&roots).is_none());
        invalid.missing[0].1=vec!["nested\\helper".into()];assert!(invalid.relocate(&roots).is_none());
        invalid.missing[0]=(9,vec!["helper".into()]);assert!(invalid.relocate(&roots).is_none());
        fs::remove_dir_all(root)?;Ok(())
    }
}

#[cfg(test)]
mod checked_import_parity;
