//! Check the graph the driver can expand for each entry point. Counts are
//! static call sites (including copies inherited from a caller), never trips.
use anyhow::{Context, Result, ensure};
use spirv::Op;
mod induction;
use std::collections::{HashMap, HashSet};

fn qualify_raygen(module: &[u8], digest: &str, entry: &str, program: Option<&str>) -> Result<()> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let Some(helper) = std::env::var_os("VORK_RADV_RECEIPT_LOOKUP") else {
        let mut config = blake3::Hasher::new();
        config.update(include_bytes!("v710-config.json"));
        config.update(crate::VERSION.as_bytes());
        let contract = config.finalize().to_hex();
        let mut pins = include_str!("v710-receipts.txt").lines();
        let pinned_contract = pins.next().and_then(|line| line.strip_prefix("# qualification-config "));
        if pinned_contract == Some(contract.as_str()) && pins.any(|line| {
            let mut fields = line.split_whitespace();
            fields.next() == Some(digest) && fields.next() == Some(entry)
                && fields.next().is_some_and(|id| id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()))
        }) {
            return Ok(());
        }
        anyhow::bail!("no receipt runner configured");
    };
    let python = std::env::var_os("VORK_RECEIPT_PYTHON").unwrap_or_else(|| "python3".into());
    let mut command = Command::new(python);
    if let Some(program) = program {
        command.env("VORK_RADV_PROGRAM", program);
    } else {
        command.env_remove("VORK_RADV_PROGRAM");
    }
    let mut child = command
        .arg(helper)
        .args([digest, entry])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .context("starting V710 receipt runner")?;
    let sent = child.stdin.take().expect("piped stdin").write_all(module);
    let status = child.wait().context("waiting for V710 receipt runner")?;
    sent.context("sending module to V710 receipt runner")?;
    ensure!(status.success(), "V710 receipt runner exited with {status}");
    Ok(())
}

#[derive(Default)]
pub(super) struct Graph {
    entries: Vec<(u32, String, bool)>,
    names: HashMap<u32, String>,
    functions: HashMap<u32, Function>,
    types: HashSet<u32>,
    locals: HashSet<u32>,
    constants: HashMap<u32, u32>,
    composite_ranges: Option<HashMap<u32,(u32,u32)>>,
    glsl_std: Option<u32>,
    bool_literals: HashMap<u32,bool>,
    bounds: HashMap<u32, u32>,
    increments: HashMap<u32, u32>,
    comparisons: HashMap<u32, (u32, u32)>,
    integer_widths: HashMap<u32, u32>,
    wide_values: HashSet<u32>,
    function: u32,
    block: u32,
}

#[derive(Default)]
struct Function {
    first: Option<u32>,
    blocks: HashMap<u32, Block>,
}

#[derive(Default)]
struct Block {
    edges: Vec<u32>,
    merge: Option<u32>,
    calls: Vec<(usize, u32)>,
    execute: usize,
    condition: Option<u32>,
    counters: Vec<(u32, u32)>,
    loop_control: u32,
    instructions: Vec<u32>,
}

impl Graph {
    pub(super) fn collect_composite_ranges(&mut self) {
        self.composite_ranges = Some(HashMap::new());
    }

    pub(super) fn instruction(
        &mut self,
        op: Option<Op>,
        bytes: &[u8],
        offset: usize,
    ) -> Result<()> {
        let arg = |n: usize| -> Result<u32> {
            let value = bytes
                .get(n * 4..n * 4 + 4)
                .context("truncated SPIR-V operand")?;
            Ok(u32::from_le_bytes(value.try_into()?))
        };
        let string = |n: usize| -> Result<String> {
            let data = bytes.get(n * 4..).context("missing SPIR-V name")?;
            let end = data
                .iter()
                .position(|b| *b == 0)
                .context("unterminated SPIR-V name")?;
            Ok(String::from_utf8_lossy(&data[..end]).into_owned())
        };
        if matches!(
            op,
            Some(
                Op::TypeVoid
                    | Op::TypeBool
                    | Op::TypeInt
                    | Op::TypeFloat
                    | Op::TypeVector
                    | Op::TypeMatrix
                    | Op::TypeImage
                    | Op::TypeSampler
                    | Op::TypeSampledImage
                    | Op::TypeArray
                    | Op::TypeRuntimeArray
                    | Op::TypeStruct
                    | Op::TypePointer
                    | Op::TypeAccelerationStructureKHR
                    | Op::TypeRayQueryKHR
                    | Op::TypeUntypedPointerKHR
            )
        ) {
            self.types.insert(arg(1)?);
        }
        if self.function != 0 && bytes.len() >= 12 && self.types.contains(&arg(1)?) {
            self.locals.insert(arg(2)?);
        }
        if bytes.len() >= 12 && self.integer_widths.get(&arg(1)?) == Some(&64) {
            self.wide_values.insert(arg(2)?);
        }
        // Slang can erase the call and inline its entire loop before emitting
        // SPIR-V. Keep instruction shapes and call targets to recognize these
        // copies even in modules with no line or inlining debug records.
        if self.block != 0
            && !matches!(
                op,
                Some(Op::Line | Op::NoLine | Op::Label | Op::FunctionEnd)
            )
        {
            let block = self
                .functions
                .get_mut(&self.function)
                .unwrap()
                .blocks
                .get_mut(&self.block)
                .unwrap();
            block.instructions.extend(
                bytes
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap())),
            );
        }
        match op {
            Some(Op::Constant) if bytes.len() == 16 => {
                self.constants.insert(arg(2)?, arg(3)?);
                self.bounds.insert(arg(2)?, arg(3)?);
            }
            Some(Op::ConstantTrue | Op::ConstantFalse) if self.composite_ranges.is_some() => {
                self.bool_literals.insert(arg(2)?, op == Some(Op::ConstantTrue));
            }
            Some(Op::ExtInstImport) if self.composite_ranges.is_some() && string(2)? == "GLSL.std.450" => {
                self.glsl_std = Some(arg(1)?);
            }
            Some(Op::ConstantComposite) => {
                if let Some(ranges) = &mut self.composite_ranges {
                    let mut range = Some((u32::MAX, 0));
                    for component in bytes[12..].chunks_exact(4) {
                        let id = u32::from_le_bytes(component.try_into().unwrap());
                        let part = self.constants.get(&id).map(|&n| (n,n)).or_else(|| ranges.get(&id).copied());
                        range = range.zip(part).map(|((lo,hi),(a,b))| (lo.min(a),hi.max(b)));
                    }
                    if let Some(value) = range { ranges.insert(arg(2)?,value); }
                }
            }
            Some(Op::Select) => {
                if let (Some(x), Some(y)) = (self.bounds.get(&arg(4)?), self.bounds.get(&arg(5)?)) {
                    self.bounds.insert(arg(2)?, *x.max(y));
                }
            }
            Some(Op::IAdd) if self.constants.get(&arg(4)?) == Some(&1) => {
                self.increments.insert(arg(2)?, arg(3)?);
            }
            Some(Op::ULessThan) => {
                self.comparisons.insert(arg(2)?, (arg(3)?, arg(4)?));
            }
            Some(Op::Phi) if bytes.len() == 28 && self.block != 0 => {
                for (initial, step) in [(3, 5), (5, 3)] {
                    if self.constants.get(&arg(initial)?) == Some(&0) {
                        self.functions
                            .get_mut(&self.function)
                            .unwrap()
                            .blocks
                            .get_mut(&self.block)
                            .unwrap()
                            .counters
                            .push((arg(2)?, arg(step)?));
                    }
                }
            }
            Some(Op::TypeInt) => {
                self.integer_widths.insert(arg(1)?, arg(2)?);
            }
            Some(Op::Name) => {
                self.names.insert(arg(1)?, string(2)?);
            }
            Some(Op::EntryPoint) => self.entries.push((
                arg(2)?,
                string(3)?,
                arg(1)? == spirv::ExecutionModel::RayGenerationKHR as u32,
            )),
            Some(Op::Function) => {
                self.function = arg(2)?;
                self.functions.insert(self.function, Function::default());
            }
            Some(Op::FunctionEnd) => {
                self.function = 0;
                self.block = 0;
            }
            Some(Op::Label) => {
                self.block = arg(1)?;
                self.locals.insert(self.block);
                let f = self
                    .functions
                    .get_mut(&self.function)
                    .context("label outside function")?;
                f.first.get_or_insert(self.block);
                f.blocks.insert(self.block, Block::default());
            }
            Some(
                op @ (Op::Branch
                | Op::BranchConditional
                | Op::Switch
                | Op::ExecuteCallableKHR
                | Op::LoopMerge
                | Op::FunctionCall),
            ) => {
                let block = self
                    .functions
                    .get_mut(&self.function)
                    .and_then(|f| f.blocks.get_mut(&self.block))
                    .context("instruction outside block")?;
                match op {
                    Op::Branch => block.edges.push(arg(1)?),
                    Op::BranchConditional => {
                        block.condition = Some(arg(1)?);
                        block.edges.extend([arg(2)?, arg(3)?]);
                    }
                    Op::Switch => {
                        block.edges.push(arg(2)?);
                        let stride = if self.wide_values.contains(&arg(1)?) {
                            3
                        } else {
                            2
                        };
                        ensure!((bytes.len() / 4 - 3) % stride == 0, "truncated OpSwitch");
                        for i in (2 + stride..bytes.len() / 4).step_by(stride) {
                            block.edges.push(arg(i)?);
                        }
                    }
                    Op::ExecuteCallableKHR => block.execute += 1,
                    Op::LoopMerge => {
                        block.merge = Some(arg(1)?);
                        block.loop_control = arg(3)?;
                    }
                    Op::FunctionCall => block.calls.push((offset, arg(3)?)),
                    _ => unreachable!(),
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn can_unroll(&self, f: &Function, header: u32) -> bool {
        let b = &f.blocks[&header];
        if b.loop_control & 2 != 0 {
            return false;
        }
        if b.loop_control & 1 != 0 {
            return true;
        }
        let test = if b.edges.len() == 1 {
            &f.blocks[&b.edges[0]]
        } else {
            b
        };
        let Some((counter, limit)) = test.condition.and_then(|id| self.comparisons.get(&id)) else {
            return false;
        };
        test.edges.get(1) == b.merge.as_ref()
            && self.bounds.get(limit).is_some_and(|limit| *limit > 1)
            && b.counters
                .iter()
                .any(|(phi, step)| phi == counter && self.increments.get(step) == Some(counter))
    }

    /// Find the innermost loop around each native query poll. Removing every
    /// edge known to require counter < limit must disconnect all back edges.
    /// This rules out a guarding branch that can be bypassed by a continue.
    pub(super) fn check_loop_bounds(&self, scope: super::LoopScope) -> Result<usize> {
        if scope == super::LoopScope::All {
            let mut checked = 0;
            let mut seen = HashSet::new();
            let mut functions: Vec<_> = self.entries.iter().map(|entry| entry.0).collect();
            while let Some(id) = functions.pop() {
                if !seen.insert(id) { continue; }
                let f = self.functions.get(&id).context("missing reachable function")?;
                let Some(first) = f.first else { continue; };
                let induction = induction::Induction::new(self, f);
                let mut reachable: Vec<_> = f.walk(first, HashSet::new())?.into_iter().collect();
                reachable.sort_unstable();
                for header in reachable {
                    let block = &f.blocks[&header];
                    functions.extend(block.calls.iter().map(|(_,callee)| *callee));
                    if let Some(merge) = block.merge {
                        let body = f.loop_members(first, header, merge)?;
                        ensure!(induction.proves(f, header, &body),
                            "function %{id} loop %{header} lacks a monotone induction guard on every back edge");
                        checked += 1;
                    }
                }
            }
            return Ok(checked);
        }
        let mut checked = 0;
        for f in self.functions.values() {
            let Some(first) = f.first else { continue };
            let mut polling = HashSet::new();
            let mut negations = HashMap::new();
            let mut strict_bounds = HashMap::new();
            let mut unsigned_steps = HashMap::new();
            for (&label, block) in &f.blocks {
                let mut words = block.instructions.as_slice();
                while let Some(&head) = words.first() {
                    let size = (head >> 16) as usize;
                    match Op::from_u32(head & 0xffff) {
                        Some(Op::RayQueryProceedKHR) => { polling.insert(label); }
                        Some(Op::LogicalNot) => { negations.insert(words[2], words[3]); }
                        Some(Op::ULessThan) => { strict_bounds.insert(words[2], (words[3], words[4], false)); }
                        Some(Op::UGreaterThan) => { strict_bounds.insert(words[2], (words[4], words[3], false)); }
                        Some(Op::UGreaterThanEqual) => { strict_bounds.insert(words[2], (words[3], words[4], true)); }
                        Some(Op::ULessThanEqual) => { strict_bounds.insert(words[2], (words[4], words[3], true)); }
                        Some(Op::IAdd) if self.integer_widths.get(&words[1]) == Some(&32) => {
                            for (counter, amount) in [(words[3], words[4]), (words[4], words[3])] {
                                if let Some(&stride) = self.constants.get(&amount) {
                                    unsigned_steps.insert(words[2], (counter, stride));
                                }
                            }
                        }
                        _ => {}
                    }
                    words = &words[size..];
                }
            }
            if polling.is_empty() { continue; }
            let mut owners = HashMap::new();
            let mut regions = HashMap::new();
            for (&header, block) in &f.blocks {
                let Some(merge) = block.merge else { continue };
                let body = f.loop_members(first, header, merge)?;
                if body.is_disjoint(&polling) { continue; }
                for &poll in polling.intersection(&body) {
                    let owner = owners.entry(poll).or_insert((usize::MAX, header));
                    if body.len() < owner.0 { *owner = (body.len(), header); }
                }
                regions.insert(header, body);
            }
            for header in owners.values().map(|(_, h)| *h).collect::<HashSet<_>>() {
                let block = &f.blocks[&header];
                let proved = block.counters.iter().any(|(counter, next)| {
                    let Some(&(source, stride)) = unsigned_steps.get(next) else { return false; };
                    if source != *counter { return false; }
                    let mut seen = HashSet::new();
                    let mut pending = vec![header];
                    while let Some(label) = pending.pop() {
                        if !regions[&header].contains(&label) || !seen.insert(label) { continue; }
                        let b = &f.blocks[&label];
                        let guard = b.condition.and_then(|id| {
                            let (base, negated) = match negations.get(&id) {
                                Some(&inner) => (inner, true),
                                None => (id, false),
                            };
                            let &(left, end, inverted) = strict_bounds.get(&base)?;
                            let maximum = self.bounds.get(&end).copied().unwrap_or(u32::MAX);
                            crate::counted_loop::strict_unsigned_steps(maximum, stride)?;
                            (left == *counter).then_some(usize::from(inverted ^ negated))
                        });
                        for (index, &target) in b.edges.iter().enumerate() {
                            if Some(index) == guard { continue; }
                            if target == header { return false; }
                            pending.push(target);
                        }
                    }
                    true
                });
                ensure!(proved, "loop %{header} lacks a strict unsigned guard on every back edge");
                checked += 1;
            }
        }
        Ok(checked)
    }

    pub(super) fn check(&self, module: &[u8], program: Option<&str>) -> Result<()> {
        if !self
            .functions
            .values()
            .any(|f| f.blocks.values().any(|b| b.execute != 0))
        {
            return Ok(());
        }
        let mut calls = HashMap::new();
        let mut dispatch = HashSet::new();
        let mut direct = HashMap::new();
        let mut unrolled_calls = HashMap::new();
        let mut bodies = HashMap::new();
        for (&id, f) in &self.functions {
            let Some(first) = f.first else { continue };
            let reachable = f.walk(first, HashSet::new())?;
            let mut sites = Vec::new();
            direct.insert(
                id,
                reachable
                    .iter()
                    .map(|label| f.blocks[label].execute)
                    .sum::<usize>(),
            );

            for &label in &reachable {
                let block = &f.blocks[&label];
                sites.extend_from_slice(&block.calls);
                if block.execute != 0 {
                    dispatch.insert(id);
                }
                if let Some(merge) = block.merge {
                    // Exclude the merge and blocks reachable without passing
                    // the header (for example, an enclosing loop's continue).
                    let labels = f.loop_members(first, label, merge)?;
                    if self.can_unroll(f, label) {
                        for member in &labels {
                            for &(offset, _) in &f.blocks[member].calls {
                                unrolled_calls.insert(offset, label);
                            }
                        }
                    }
                    bodies
                        .entry(id)
                        .or_insert_with(Vec::new)
                        .push((label, labels));
                }
            }
            if let Some(loops) = bodies.get_mut(&id) {
                loops.sort_by_key(|(header, _)| *header);
            }
            sites.sort_unstable();
            calls.insert(id, sites);
        }
        loop {
            let count = dispatch.len();
            for (&id, sites) in &calls {
                if sites.iter().any(|(_, target)| dispatch.contains(target)) {
                    dispatch.insert(id);
                }
            }
            if count == dispatch.len() {
                break;
            }
        }
        // Each call instruction contributes a separate inlined copy, even when
        // several instructions call the same helper. Loops count once.
        const RAYGEN_SITE_LIMIT: usize = 4;
        for (entry, name, raygen) in &self.entries {
            if !raygen {
                continue;
            }
            let mut pending = vec![*entry];
            let mut count = 0;
            while let Some(id) = pending.pop() {
                count += direct.get(&id).copied().unwrap_or(0);
                if count > RAYGEN_SITE_LIMIT {
                    let digest = blake3::hash(module).to_hex();
                    qualify_raygen(module, digest.as_str(), name, program).with_context(|| format!(
                        "raygen {name} (module BLAKE3 {digest}) is not qualified for V710/RADV: at least {count} sites exceed the {RAYGEN_SITE_LIMIT}-site screen"
                    ))?;
                    break;
                }
                if let Some(sites) = calls.get(&id) {
                    pending.extend(
                        sites
                            .iter()
                            .map(|(_, target)| *target)
                            .filter(|target| dispatch.contains(target)),
                    );
                }
            }
        }
        for (id, loops) in &mut bodies {
            loops.retain(|(_, labels)| {
                labels.iter().any(|l| {
                    let b = &self.functions[id].blocks[l];
                    b.execute != 0 || b.calls.iter().any(|(_, target)| dispatch.contains(target))
                })
            });
        }
        let dangerous: HashSet<_> = bodies
            .iter()
            .filter_map(|(id, loops)| (!loops.is_empty()).then_some(*id))
            .collect();
        if dangerous.is_empty() {
            return Ok(());
        }
        for (entry, name, _) in &self.entries {
            let mut copies = HashMap::new();
            let mut paths = vec![(*entry, name.clone())];
            let mut first = HashMap::new();
            let mut twice = HashSet::new();
            while let Some((id, path)) = paths.pop() {
                if let Some(previous) = first.get(&id) {
                    if dangerous.contains(&id) {
                        anyhow::bail!(super::RepeatedCallableLoop(format!(
                            "callable loop reached by {previous} and {path}"
                        )));
                    }
                    if !twice.insert(id) {
                        continue;
                    }
                } else {
                    first.insert(id, path.clone());
                }
                if dangerous.contains(&id) {
                    let f = &self.functions[&id];
                    for (header, labels) in &bodies[&id] {
                        // The driver may still unroll a bounded caller around an
                        // already-inlined callable loop (the stage-12 failure).
                        for (outer, outer_body) in &bodies[&id] {
                            if outer != header
                                && outer_body.contains(header)
                                && self.can_unroll(f, *outer)
                            {
                                anyhow::bail!(super::RepeatedCallableLoop(format!(
                                    "{path} -> unrollable caller loop %{outer} -> callable loop %{header}"
                                )));
                            }
                        }
                        let signature = f.loop_signature(*header, labels, &self.locals);
                        let site = format!("{path} loop %{header}");
                        if let Some(previous) = copies.insert(signature, site.clone()) {
                            anyhow::bail!(super::RepeatedCallableLoop(format!(
                                "matching callable loops at {previous} and {site}"
                            )));
                        }
                    }
                }
                if let Some(sites) = calls.get(&id) {
                    for (offset, target) in sites.iter().rev() {
                        if dispatch.contains(target) {
                            let name = self.names.get(target).map(String::as_str).unwrap_or("");
                            let site = format!("{path} -> {name}%{target} (call at byte {offset})");
                            if let Some(header) = unrolled_calls.get(offset) {
                                paths.push((
                                    *target,
                                    format!("{site} (expanded by loop %{header})"),
                                ));
                            }
                            paths.push((*target, site));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl Function {
    fn loop_members(&self, first: u32, header: u32, merge: u32) -> Result<HashSet<u32>> {
        let mut outside = self.walk(first, HashSet::from([header]))?;
        outside.remove(&header);
        outside.insert(merge);
        let reachable = self.walk(header, outside.clone())?;
        Ok(reachable.difference(&outside).copied().collect())
    }

    // Number blocks by edge order so cloned labels compare independently of
    // their IDs. Preserve exit edges and instruction boundaries.
    fn loop_signature(
        &self,
        header: u32,
        labels: &HashSet<u32>,
        locals: &HashSet<u32>,
    ) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        let mut values = HashMap::new();
        let mut numbers = HashMap::from([(header, 0u32)]);
        let mut queue = std::collections::VecDeque::from([header]);
        while let Some(label) = queue.pop_front() {
            let b = &self.blocks[&label];
            hash.update(&(b.instructions.len() as u32).to_le_bytes());
            let mut words = b.instructions.as_slice();
            while let Some(&instruction) = words.first() {
                let len = (instruction >> 16) as usize;
                hash.update(&instruction.to_le_bytes());
                for &word in &words[1..len] {
                    // Preserve global constants, types, and callee identity. A
                    // bijection on local IDs preserves use/definition wiring.
                    let encoded = if locals.contains(&word) {
                        let next = values.len() as u64;
                        (1u64 << 32) | *values.entry(word).or_insert(next)
                    } else {
                        u64::from(word)
                    };
                    hash.update(&encoded.to_le_bytes());
                }
                words = &words[len..];
            }
            hash.update(&(b.edges.len() as u32).to_le_bytes());
            for edge in &b.edges {
                let number = if labels.contains(edge) {
                    let next = numbers.len() as u32;
                    *numbers.entry(*edge).or_insert_with(|| {
                        queue.push_back(*edge);
                        next
                    })
                } else {
                    u32::MAX
                };
                hash.update(&number.to_le_bytes());
            }
        }
        hash.finalize()
    }

    fn walk(&self, start: u32, mut visited: HashSet<u32>) -> Result<HashSet<u32>> {
        let mut todo = vec![start];
        while let Some(label) = todo.pop() {
            if visited.insert(label) {
                todo.extend(
                    &self
                        .blocks
                        .get(&label)
                        .context("missing branch target")?
                        .edges,
                );
            }
        }
        Ok(visited)
    }
}
