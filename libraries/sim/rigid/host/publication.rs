//! Rigid-body pose publication discovery and take-capture observation.
use crate::sim::{PublishedEventStream, PublishedPoseGroup, TakeObserver, TakeTickStatus};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write as _;
use std::ops::Range;
use vork_scene::libraries::rigid_receipt as layout;
use vork_scene::v2::{Input, Material, Scene};

struct RawGroup {
    centre: String,
    rotation: String,
    turn: String,
    work_counts: String,
    status: String,
    interval_columns: [String; 5],
    initial_overlap: String,
    colliders: Vec<(Range<u32>, String)>,
    events: Option<PublishedEventStream>,
    solver_name: Option<String>,
    element_count: Option<u32>,
}

fn buffer(material: &Material, alias: &str) -> Option<String> {
    material
        .buffer_inputs()
        .find(|(name, _)| *name == alias)
        .map(|(_, buffer)| buffer.clone())
}

fn raw_groups(scene: &Scene) -> BTreeMap<String, RawGroup> {
    let Some(sim) = &scene.simulation else {
        return BTreeMap::new();
    };
    let steps: HashSet<&str> = sim.steps.iter().map(String::as_str).collect();
    let mut publish = Vec::new();
    let mut advance_by_position = HashMap::new();
    let mut clock_by_advance = HashMap::new();
    let mut prepare_by_work_counts = HashMap::new();
    let mut colliders_by_status: HashMap<String, Vec<(Range<u32>, String)>> = HashMap::new();
    let mut owner_by_status: HashMap<String, (String, u32)> = HashMap::new();
    for (occurrence, material, program) in scene.compute_materials() {
        match program.bundled_compute.as_deref() {
            Some("sim/rigid_publish_instances") => publish.push(material),
            Some("sim/rigid_advance_pose") => {
                if let Some(pos) = buffer(material, "position") {
                    advance_by_position.entry(pos).or_insert(material);
                }
            }
            Some("sim/rigid_clock")
                if matches!(material.inputs.get("operation"), Some(Input::Number(1.))) =>
            {
                if let Some(adv) = buffer(material, "advance") {
                    clock_by_advance.entry(adv).or_insert(material);
                }
                if let Some(status) = buffer(material, "ccd_status")
                    && let Some(owner) = scene.solver_ownership.solver_materials.get(occurrence)
                    && let Some(record) = sim.solvers.iter().find(|r| {
                        r.library == "sim/rigid"
                            && r.options.get("name").and_then(serde_json::Value::as_str)
                                == Some(owner.as_str())
                    })
                    && let Some(bodies) = record
                        .options
                        .get("body")
                        .and_then(serde_json::Value::as_array)
                        .and_then(|arr| u32::try_from(arr.len()).ok())
                {
                    owner_by_status.insert(status, (owner.clone(), bodies));
                }
            }
            Some("sim/rigid_prepare_contacts" | "sim/rigid_prepare_contacts_world") => {
                if let Some(wc) = buffer(material, "work_counts") {
                    prepare_by_work_counts.entry(wc).or_insert((material, program));
                }
            }
            Some("sim/rigid_sample_collider") => {
                let (Some(status), Some(Input::Number(body)), Some(dispatch)) = (
                    buffer(material, "ccd_status"),
                    material.inputs.get("body"),
                    program.dispatch,
                ) else {
                    continue;
                };
                let start = *body as u32;
                let Some(end) = start.checked_add(dispatch.threads()[0]) else {
                    continue;
                };
                let entry = colliders_by_status.entry(status).or_default();
                if let Some(Input::Geometries(list)) = material.inputs.get("colliders") {
                    if list.geometries.len() == 1 {
                        entry.push((start..end, list.geometries[0].clone()));
                    } else {
                        entry.extend(
                            (start..end)
                                .zip(list.geometries.iter())
                                .map(|(row, node)| (row..row + 1, node.clone())),
                        );
                    }
                }
            }
            _ => {}
        }
    }
    publish
        .into_iter()
        .filter_map(|material| {
            let translation = buffer(material, "instance_translation")?;
            let position = buffer(material, "position")?;
            let advance = advance_by_position.get(&position)?;
            let advance_buffer = buffer(advance, "advance")?;
            let clock = clock_by_advance.get(&advance_buffer)?;
            let status = buffer(clock, "ccd_status")?;
            let work_counts = buffer(clock, "work_counts")?;
            let &(prepare, prepare_program) = prepare_by_work_counts.get(&work_counts)?;
            let colliders = colliders_by_status.get(&status).cloned().unwrap_or_default();
            let (solver_name, element_count) = owner_by_status
                .get(&status)
                .map(|(n, c)| (Some(n.clone()), Some(*c)))
                .unwrap_or((None, None));
            let events = vork_scene::libraries::simulation::replay(
                prepare_program.bundled_compute.as_deref(),
            )
            .event_stream
            .and_then(|meta| {
                Some(PublishedEventStream {
                    count: buffer(prepare, meta.count)?,
                    epochs: buffer(prepare, meta.epochs)?,
                    payload: buffer(prepare, meta.payload)?,
                    row_bytes: meta.row_bytes,
                })
            });
            let group = RawGroup {
                initial_overlap: buffer(prepare, "initial_overlap")?,
                colliders,
                events,
                centre: buffer(material, "instance_position")?,
                rotation: buffer(material, "instance_rotation")?,
                turn: buffer(material, "instance_turn")?,
                work_counts,
                status,
                interval_columns: [
                    buffer(clock, "parent")?,
                    buffer(clock, "local_sweeps")?,
                    buffer(clock, "local_uncertified")?,
                    buffer(clock, "limit_a")?,
                    buffer(clock, "limit_b")?,
                ],
                solver_name,
                element_count,
            };
            let states = [
                &translation,
                &group.rotation,
                &group.centre,
                &group.turn,
                &group.work_counts,
                &group.status,
            ];
            (steps.contains(material.program.as_str())
                && states.into_iter().all(|name| scene.is_simulation_state(name)))
            .then_some((translation, group))
        })
        .collect()
}

pub(super) fn groups(scene: &Scene) -> BTreeMap<String, PublishedPoseGroup> {
    raw_groups(scene)
        .into_iter()
        .map(|(translation, raw)| {
            let group = PublishedPoseGroup {
                centre: raw.centre,
                rotation: raw.rotation,
                turn: raw.turn,
                certification: [
                    (raw.work_counts.clone(), layout::SWEEPS as u32),
                    (raw.work_counts.clone(), layout::EXHAUSTED_SWEEPS as u32),
                    (raw.status.clone(), layout::FAIL_TICK as u32),
                ],
                status: raw.status,
                element_count: raw.element_count,
                events: raw.events,
                make_observer,
            };
            (translation, group)
        })
        .collect()
}

fn make_observer(scene: &Scene, translation: &str) -> Result<Box<dyn TakeObserver>> {
    let raw = raw_groups(scene)
        .remove(translation)
        .with_context(|| format!("missing rigid publication group for {translation:?}"))?;
    let name = raw
        .solver_name
        .with_context(|| format!("rigid take output for {translation:?} has no admitted solver record"))?;
    let bodies = raw
        .element_count
        .with_context(|| format!("rigid take output for {translation:?} has no admitted body count"))?;
    let body_names = if raw.events.is_some() {
        let record = scene
            .simulation
            .as_ref()
            .and_then(|sim| {
                sim.solvers.iter().find(|r| {
                    r.options.get("name").and_then(serde_json::Value::as_str) == Some(name.as_str())
                })
            })
            .context("missing simulation event source options")?;
        record
            .options
            .get("body")
            .and_then(serde_json::Value::as_array)
            .context("missing simulation event owner names")?
            .iter()
            .map(|b| b["name"].as_str().map(str::to_owned))
            .collect()
    } else {
        Vec::new()
    };
    Ok(Box::new(RigidTakeObserver {
        name,
        bodies,
        work_counts: raw.work_counts,
        status: raw.status,
        initial_overlap: raw.initial_overlap,
        interval_column_names: raw.interval_columns,
        receipt: TakeReceipt::default(),
        diag_columns: std::array::from_fn(|_| 0..0),
        colliders: raw.colliders,
        body_names,
        report: SolverReport::default(),
        runs: UncertifiedRuns::default(),
    }))
}

#[derive(Debug, Default)]
struct TakeReceipt<T> {
    sweeps: T,
    exhausted: T,
    merges: T,
    fail_tick: T,
    fail_body: T,
    fail_code: T,
    required: T,
    initial_overlap: [T; 3],
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

impl TakeReceipt<usize> {
    fn decode(&self, mapped: &[u8]) -> TakeReceipt<u32> {
        let w = |offset| word(mapped, offset);
        TakeReceipt {
            sweeps: w(self.sweeps),
            exhausted: w(self.exhausted),
            merges: w(self.merges),
            fail_tick: w(self.fail_tick),
            fail_body: w(self.fail_body),
            fail_code: w(self.fail_code),
            required: w(self.required),
            initial_overlap: self.initial_overlap.map(w),
        }
    }
}

struct RigidTakeObserver {
    name: String,
    bodies: u32,
    work_counts: String,
    status: String,
    initial_overlap: String,
    interval_column_names: [String; 5],
    receipt: TakeReceipt<usize>,
    diag_columns: [Range<usize>; 5],
    colliders: Vec<(Range<u32>, String)>,
    body_names: Vec<Option<String>>,
    report: SolverReport,
    runs: UncertifiedRuns,
}

#[derive(Default)]
struct SolverReport {
    contacts: BTreeMap<(u32, vork_take::Endpoint), BTreeSet<u32>>,
    output_names: Vec<String>,
    body_outputs: Vec<u32>,
    lowest_speeds: Vec<f64>,
    advances: u64,
    uncertified: u64,
    initial_overlap: Option<(u32, [u32; 2])>,
    worst_gain: Option<(f64, u32)>,
}

impl SolverReport {
    fn body_output(&self, id: u32) -> Option<&str> {
        let idx = *self.body_outputs.get(id as usize)?;
        self.output_names.get(idx as usize).map(String::as_str)
    }

    fn record_outputs(
        &mut self,
        [overlaps, a, b]: [u32; 3],
        outputs: &[(&str, Option<&[u8]>, Option<&[u8]>)],
    ) {
        if overlaps != u32::MAX {
            self.initial_overlap = Some((overlaps, [a, b]));
        }
        for &(name, ids, velocities) in outputs {
            let (Some(ids), Some(velocities)) = (ids, velocities) else {
                continue;
            };
            let out_idx = if let Some(pos) = self.output_names.iter().position(|n| n == name) {
                pos as u32
            } else {
                let pos = self.output_names.len() as u32;
                self.output_names.push(name.to_owned());
                pos
            };
            for (id, velocity) in ids.chunks_exact(4).zip(velocities.chunks_exact(12)) {
                let id = word(id, 0);
                let idx = id as usize;
                let xyz = [0, 4, 8].map(|offset| f64::from(f32::from_bits(word(velocity, offset))));
                let speed = glam::DVec3::from_array(xyz).length();
                if idx >= self.lowest_speeds.len() {
                    let new_len = idx + 1;
                    self.lowest_speeds.resize(new_len, f64::INFINITY);
                    self.body_outputs.resize(new_len, u32::MAX);
                }
                if self.body_outputs[idx] == u32::MAX {
                    self.body_outputs[idx] = out_idx;
                }
                let lowest = &mut self.lowest_speeds[idx];
                if speed < *lowest {
                    *lowest = speed;
                }
                let gain = speed - *lowest;
                if self.worst_gain.is_none_or(|(worst, _)| gain > worst) {
                    self.worst_gain = Some((gain, id));
                }
            }
        }
    }

    fn label(&self, colliders: &[(Range<u32>, String)], id: u32) -> String {
        if let Some(output) = self.body_output(id) {
            format!("{output} (instance ID {id})")
        } else if let Some(node) = collider_label(colliders, id) {
            node.to_owned()
        } else {
            format!("instance ID {id}")
        }
    }

    fn labels(&self, colliders: &[(Range<u32>, String)], ids: &[u32]) -> Vec<String> {
        ids.iter().map(|&id| self.label(colliders, id)).collect()
    }
}

fn collider_label(colliders: &[(Range<u32>, String)], id: u32) -> Option<&str> {
    colliders
        .iter()
        .find(|(range, _)| range.contains(&id))
        .map(|(_, node)| node.as_str())
}

#[derive(Default)]
struct UncertifiedRuns {
    active: BTreeMap<u32, (u32, u32, f64)>,
    longest: Option<(f64, u32)>,
}

impl UncertifiedRuns {
    fn update(
        &mut self,
        solver: &str,
        intervals: &[vork_take::RigidInterval],
        frame_seconds: f64,
        report: &SolverReport,
        colliders: &[(Range<u32>, String)],
    ) {
        for ((start, end, bits), bodies) in self.finished(solver, intervals) {
            let seconds = f64::from_bits(bits);
            if self.longest.is_none_or(|(best, _)| seconds > best) {
                self.longest = Some((seconds, bodies[0]));
            }
            let bodies = report.labels(colliders, &bodies);
            let severity = if seconds > frame_seconds { "WARNING: " } else { "" };
            let _ = writeln!(
                std::io::stderr(),
                "{severity}rigid_sweeps_exhausted: solver {solver:?}, bodies {bodies:?}, ticks {start} through {end}: advanced {seconds:.9} seconds uncertified"
            );
        }
    }

    fn finished(
        &mut self,
        solver: &str,
        intervals: &[vork_take::RigidInterval],
    ) -> BTreeMap<(u32, u32, u64), Vec<u32>> {
        let mut previous = std::mem::take(&mut self.active);
        for interval in intervals.iter().filter(|i| i.solver == solver) {
            let tick = interval.tick;
            for island in &interval.islands {
                let Some(uncertified) = island.uncertified_seconds else {
                    continue;
                };
                for &body in &island.bodies {
                    let (start, _, seconds) = previous.remove(&body).unwrap_or((tick, tick, 0.));
                    self.active
                        .insert(body, (start, tick, seconds + f64::from(uncertified)));
                }
            }
        }
        let mut ended = BTreeMap::<_, Vec<u32>>::new();
        for (body, (start, end, seconds)) in previous {
            ended
                .entry((start, end, seconds.to_bits()))
                .or_default()
                .push(body);
        }
        ended
    }
}

impl RigidTakeObserver {
    fn check_receipt_inner(
        &self,
        receipt_bytes: &[u8],
        resolve_output: &dyn Fn(u32) -> Option<String>,
    ) -> Result<TakeReceipt<u32>> {
        let receipt = self.receipt.decode(receipt_bytes);
        let tick = receipt.fail_tick;
        if tick == u32::MAX {
            return Ok(receipt);
        }
        let detail = (vork_scene::v2::SimReceipt::named("rigid")
            .and_then(|r| r.contract().failure_reason)
            .expect("rigid receipt failure reason"))(
            receipt.fail_code, receipt.required
        );
        let body = receipt.fail_body;
        if body == u32::MAX {
            anyhow::bail!(
                "rigid solver group {:?} refused the advance from tick {tick}: {detail}. No single element is at fault.",
                self.name
            );
        }
        if let Some(output_name) = self.report.body_output(body) {
            anyhow::bail!(
                "node {output_name:?} (instance ID {body}): rigid solver refused the advance from tick {tick}: {detail}"
            );
        }
        if let Some(output_name) = resolve_output(body) {
            anyhow::bail!(
                "node {output_name:?} (instance ID {body}): rigid solver refused the advance from tick {tick}: {detail}"
            );
        }
        if let Some(node) = collider_label(&self.colliders, body) {
            anyhow::bail!(
                "collider node {node:?}: rigid solver refused the advance from tick {tick}: {detail}"
            );
        }
        anyhow::bail!(
            "rigid solver group {:?} refused the advance from tick {tick}, instance ID {body}: {detail}",
            self.name
        );
    }

    fn endpoint(
        names: &[Option<String>],
        colliders: &[(Range<u32>, String)],
        id: u32,
    ) -> Result<vork_take::Endpoint> {
        use vork_take::Endpoint;
        if let Some(name) = names.get(id as usize) {
            return Ok(match name {
                Some(name) => Endpoint::Named(name.clone()),
                None => Endpoint::Unnamed { id },
            });
        }
        if id == u32::MAX {
            return Ok(Endpoint::Named("world".to_owned()));
        }
        let (_, node) = colliders
            .iter()
            .find(|(range, _)| range.contains(&id))
            .context("unknown simulation event collider")?;
        Ok(Endpoint::Collider { node: node.clone() })
    }
}

impl TakeObserver for RigidTakeObserver {
    fn solver_name(&self) -> &str {
        &self.name
    }

    fn stage_receipt(
        &mut self,
        stage_word: &mut dyn FnMut(&str, u32) -> Result<usize>,
    ) -> Result<()> {
        self.receipt = TakeReceipt {
            sweeps: stage_word(&self.work_counts, layout::SWEEPS as u32)?,
            exhausted: stage_word(&self.work_counts, layout::EXHAUSTED_SWEEPS as u32)?,
            merges: stage_word(&self.work_counts, layout::MERGES as u32)?,
            fail_tick: stage_word(&self.status, layout::FAIL_TICK as u32)?,
            fail_body: stage_word(&self.status, layout::FAIL_BODY as u32)?,
            fail_code: stage_word(&self.status, layout::FAIL_CODE as u32)?,
            required: stage_word(&self.status, layout::FAIL_REQUIRED as u32)?,
            initial_overlap: [
                stage_word(&self.initial_overlap, 0)?,
                stage_word(&self.initial_overlap, 1)?,
                stage_word(&self.initial_overlap, 2)?,
            ],
        };
        Ok(())
    }

    fn stage_diagnostics(
        &mut self,
        stage_column: &mut dyn FnMut(&str, u32) -> Result<Range<usize>>,
    ) -> Result<()> {
        for (range, name) in self
            .diag_columns
            .iter_mut()
            .zip(&self.interval_column_names)
        {
            *range = stage_column(name, self.bodies)?;
        }
        Ok(())
    }

    fn check_fast_tick(&self, receipt_bytes: &[u8]) -> Result<TakeTickStatus> {
        let r = self.check_receipt_inner(receipt_bytes, &|_| None)?;
        Ok(TakeTickStatus {
            certified: r.sweeps >= 1 && r.exhausted == 0,
            needs_diagnostics: r.exhausted > 0,
            needs_event_epochs: r.merges > 0,
            sweeps: r.sweeps,
        })
    }

    fn record_fast_tick(&mut self, receipt_bytes: &[u8], tick: u32, status: TakeTickStatus) {
        let r = self.receipt.decode(receipt_bytes);
        self.report.advances += u64::from(tick != 0);
        self.report.uncertified += u64::from(tick != 0 && !status.certified);
        if r.initial_overlap[0] != u32::MAX {
            self.report.initial_overlap =
                Some((r.initial_overlap[0], [r.initial_overlap[1], r.initial_overlap[2]]));
        }
    }

    fn check_sync_tick(
        &self,
        receipt_bytes: &[u8],
        resolve_output: &dyn Fn(u32) -> Option<String>,
    ) -> Result<TakeTickStatus> {
        let r = self.check_receipt_inner(receipt_bytes, resolve_output)?;
        Ok(TakeTickStatus {
            certified: r.sweeps >= 1 && r.exhausted == 0,
            needs_diagnostics: r.exhausted > 0,
            needs_event_epochs: r.merges > 0,
            sweeps: r.sweeps,
        })
    }

    fn record_sync_tick(
        &mut self,
        receipt_bytes: &[u8],
        tick: u32,
        status: TakeTickStatus,
        outputs: &[(&str, Option<&[u8]>, Option<&[u8]>)],
    ) {
        let r = self.receipt.decode(receipt_bytes);
        let can_interpolate = tick == 0 || status.certified;
        self.report.advances += u64::from(tick != 0);
        self.report.uncertified += u64::from(!can_interpolate);
        if !outputs.is_empty() {
            self.report.record_outputs(r.initial_overlap, outputs);
        } else if r.initial_overlap[0] != u32::MAX {
            self.report.initial_overlap =
                Some((r.initial_overlap[0], [r.initial_overlap[1], r.initial_overlap[2]]));
        }
    }

    fn decode_interval(
        &self,
        bytes: &[u8],
        tick: u32,
        sweeps: u32,
        outputs: Vec<String>,
    ) -> Option<vork_take::RigidInterval> {
        use vork_take::{RigidInterval, RigidIsland, RigidNotice};
        let [parent, local_sweeps, uncertified, limit_a, limit_b] =
            self.diag_columns.each_ref().map(|range| &bytes[range.clone()]);
        let read = |column: &[u8], row: u32| word(column, row as usize * 4);
        let mut groups = BTreeMap::<u32, Vec<u32>>::new();
        for (body, root) in parent.chunks_exact(4).enumerate() {
            let root = u32::from_le_bytes(root.try_into().unwrap());
            if f32::from_bits(read(uncertified, root)) > 0. {
                groups.entry(root).or_default().push(body as u32);
            }
        }
        let mut notices = Vec::new();
        let islands: Vec<_> = groups
            .into_iter()
            .filter_map(|(id, bodies)| {
                let sweeps = read(local_sweeps, id);
                let seconds = f32::from_bits(read(uncertified, id));
                if seconds <= 0. {
                    return None;
                }
                notices.push(RigidNotice::RigidSweepsExhausted { island: id });
                let limiting_elements = [read(limit_a, id), read(limit_b, id)]
                    .into_iter()
                    .filter(|&row| row != u32::MAX)
                    .collect();
                Some(RigidIsland {
                    id,
                    bodies,
                    sweeps,
                    uncertified_seconds: Some(seconds),
                    limiting_elements,
                })
            })
            .collect();
        (!islands.is_empty()).then(|| RigidInterval {
            tick,
            solver: self.name.clone(),
            outputs,
            sweeps,
            islands,
            notices,
        })
    }

    fn update_degraded_runs(&mut self, intervals: &[vork_take::RigidInterval], frame_seconds: f64) {
        self.runs.update(
            &self.name,
            intervals,
            frame_seconds,
            &self.report,
            &self.colliders,
        );
    }

    fn decode_events(
        &mut self,
        bytes: &[u8],
        epochs: &[u8],
        tick: u32,
        start: f64,
    ) -> Result<Vec<serde_json::Value>> {
        use vork_take::{EventKind, RigidEvent};
        struct Observation {
            offset: f32,
            sweep: u32,
            tag: u32,
            body: u32,
            other: u32,
            order: u32,
            peak: f32,
            point: glam::Vec3,
            normal: glam::Vec3,
            impulse: glam::Vec3,
            couple: glam::Vec3,
        }
        let mut observed = Vec::new();
        for row in bytes.chunks_exact(80) {
            let u = |i: usize| word(row, 4 * i);
            let f = |i: usize| f32::from_bits(u(i));
            let vec = |i| glam::Vec3::new(f(i), f(i + 1), f(i + 2));
            let body = u(0);
            ensure!((body as usize) < self.body_names.len(), "invalid rigid event owner");
            if !epochs.is_empty() {
                if word(epochs, body as usize * 4) != u(2) {
                    continue;
                }
            } else if u(2) != 0 {
                continue;
            }
            ensure!(
                f(7) >= 0. && (4..=16).all(|i| f(i).is_finite()),
                "nonfinite rigid event"
            );
            ensure!(u(3) <= 2, "unknown rigid event kind");
            observed.push(Observation {
                offset: f(7),
                sweep: u(18),
                tag: u(3),
                body,
                other: u(1),
                order: u(17),
                peak: f(19),
                point: vec(4),
                normal: vec(8),
                impulse: vec(11),
                couple: vec(14),
            });
        }
        observed.sort_by(|a, b| {
            a.offset
                .total_cmp(&b.offset)
                .then(a.sweep.cmp(&b.sweep))
                .then(a.tag.cmp(&b.tag))
                .then(a.body.cmp(&b.body))
                .then(a.other.cmp(&b.other))
                .then(a.order.cmp(&b.order))
        });
        let mut events = Vec::new();
        for batch in observed.chunk_by(|a, b| a.offset == b.offset && a.sweep == b.sweep) {
            let mut onset = BTreeMap::<_, (usize, f32, f32)>::new();
            for row in batch {
                let mut a = Self::endpoint(&self.body_names, &self.colliders, row.body)?;
                let mut b = Self::endpoint(&self.body_names, &self.colliders, row.other)?;
                let key = (row.body, b.clone());
                if row.tag == 2 {
                    if let Some(features) = self.report.contacts.get_mut(&key) {
                        features.remove(&row.other);
                        if features.is_empty() {
                            self.report.contacts.remove(&key);
                        }
                    }
                    continue;
                }
                let mut normal = row.normal;
                let mut impulse = row.impulse;
                let kind = if row.tag == 1 {
                    EventKind::Break {
                        bond: row.order,
                        angular_impulse: row.couple.to_array(),
                    }
                } else {
                    let features = self.report.contacts.entry(key.clone()).or_default();
                    let first = features.is_empty();
                    features.insert(row.other);
                    if (row.other as usize) < self.body_names.len() && b < a {
                        std::mem::swap(&mut a, &mut b);
                        normal = -normal;
                        impulse = -impulse;
                    }
                    let weight = normal.dot(impulse).max(0.);
                    if let Some((index, total, peak)) = onset.get_mut(&key) {
                        let event: &mut RigidEvent = &mut events[*index];
                        if *total + weight > 0. {
                            event.point = ((glam::Vec3::from(event.point) * *total
                                + row.point * weight)
                                / (*total + weight))
                                .to_array();
                        }
                        event.impulse = (glam::Vec3::from(event.impulse) + impulse).to_array();
                        if row.peak > *peak {
                            event.normal = normal.to_array();
                            *peak = row.peak;
                        }
                        *total += weight;
                        continue;
                    }
                    if !first {
                        continue;
                    }
                    onset.insert(key, (events.len(), weight, row.peak));
                    EventKind::Impact
                };
                events.push(RigidEvent {
                    kind,
                    tick,
                    offset: row.offset,
                    time: start + f64::from(row.offset),
                    a,
                    b,
                    point: row.point.to_array(),
                    normal: normal.to_array(),
                    impulse: impulse.to_array(),
                });
            }
        }
        events.sort_by(|a, b| {
            a.offset
                .total_cmp(&b.offset)
                .then(
                    matches!(a.kind, EventKind::Break { .. })
                        .cmp(&matches!(b.kind, EventKind::Break { .. })),
                )
                .then(a.a.cmp(&b.a))
                .then(a.b.cmp(&b.b))
        });
        events
            .into_iter()
            .map(|e| Ok(serde_json::to_value(e)?))
            .collect()
    }

    fn summary_segment(&self, totals: &BTreeMap<String, vork_take::UncertifiedSummary>) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let SolverReport {
            advances,
            uncertified,
            ..
        } = self.report;
        let percent = if advances == 0 {
            0.
        } else {
            100. * uncertified as f64 / advances as f64
        };
        let total = totals
            .get(&self.name)
            .map_or(0., vork_take::UncertifiedSummary::seconds);
        let seconds = self.runs.longest.map_or(0., |(seconds, _)| seconds);
        write!(
            out,
            " solver {:?}: {total:.9} s degraded, longest degraded run {seconds:.9} s",
            self.name
        )
        .unwrap();
        if let Some((_, body)) = self.runs.longest {
            write!(out, " on {:?}", self.report.label(&self.colliders, body)).unwrap();
        }
        write!(
            out,
            ", {uncertified}/{advances} uncertified advances ({percent:.1}%)"
        )
        .unwrap();
        if let Some((gain, body)) = self.report.worst_gain {
            write!(
                out,
                ", worst speed gained {gain:.6} m/s on {:?}",
                self.report.label(&self.colliders, body)
            )
            .unwrap();
        } else {
            out.push_str(", worst speed gained unavailable");
        }
        if let Some((overlaps, [a, b])) = self
            .report
            .initial_overlap
            .filter(|(count, _)| *count > 0)
        {
            write!(
                out,
                ", {overlaps} initial overlaps, first {:?} and {:?}",
                self.report.label(&self.colliders, a),
                self.report.label(&self.colliders, b)
            )
            .unwrap();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vork_take::{RigidInterval, RigidIsland, RigidNotice, Writer};

    fn test_observer(name: &str, colliders: Vec<(Range<u32>, String)>) -> RigidTakeObserver {
        RigidTakeObserver {
            name: name.into(),
            bodies: 6,
            work_counts: String::new(),
            status: String::new(),
            initial_overlap: String::new(),
            interval_column_names: std::array::from_fn(|_| String::new()),
            receipt: TakeReceipt {
                sweeps: 0,
                exhausted: 20,
                merges: 0,
                fail_tick: 4,
                fail_body: 16,
                fail_code: 12,
                required: 8,
                initial_overlap: [0; 3],
            },
            diag_columns: [0..24, 24..48, 48..72, 72..96, 96..120],
            colliders,
            body_names: vec![None],
            report: SolverReport::default(),
            runs: UncertifiedRuns::default(),
        }
    }

    #[test]
    fn mesh_events_keep_the_strongest_point_normal_and_discard_replayed_impacts() -> Result<()> {
        let mut observer = test_observer("rig", vec![(1..3, "floor".into())]);
        let mut payload = vec![];
        for (triangle, epoch, axis, total, peak) in [
            (1, 1, 0, 8.0_f32, 3.0_f32),
            (2, 1, 1, 6., 6.),
            (2, 0, 2, 20., 20.),
        ] {
            let mut words = [0u32; 20];
            words[1] = triangle;
            words[2] = epoch;
            words[4] = (triangle as f32).to_bits();
            words[7] = 0.003_f32.to_bits();
            words[8 + axis] = 1.0_f32.to_bits();
            words[11 + axis] = total.to_bits();
            words[19] = peak.to_bits();
            payload.extend(words.into_iter().flat_map(u32::to_le_bytes));
        }
        let epochs = 1u32.to_le_bytes();
        let rows = observer.decode_events(&payload, &epochs, 12, 0.11)?;
        let [raw] = rows.as_slice() else {
            anyhow::bail!("expected one impact")
        };
        let hit: vork_take::RigidEvent = serde_json::from_value(raw.clone())?;
        assert_eq!(hit.a, vork_take::Endpoint::Unnamed { id: 0 });
        assert_eq!(hit.b, vork_take::Endpoint::Collider { node: "floor".into() });
        assert_eq!(hit.normal, [0., 1., 0.]);
        assert_eq!(hit.impulse, [8., 6., 0.]);
        assert!((hit.point[0] - 20. / 14.).abs() < 1e-6);
        assert!(observer.decode_events(&payload, &epochs, 13, 0.12)?.is_empty());
        Ok(())
    }

    #[test]
    fn rigid_receipt_names_the_solver_for_capacity_and_the_node_for_a_body() {
        let observer = test_observer("crowd", vec![(20..25, "paddle".into())]);
        let resolve = |body: u32| (body == 17).then(|| "crowd_pieces_1".to_owned());
        let bytes = |words: [u32; 8]| words.map(u32::to_le_bytes).concat();
        let capacity = bytes([2, 41, 96, 0, u32::MAX, 1, 1, 17]);
        let error = observer.check_sync_tick(&capacity, &resolve).unwrap_err();
        assert_eq!(
            error.to_string(),
            "rigid solver group \"crowd\" refused the advance from tick 41: rigid contact storage needs 96 pairs. No single element is at fault."
        );
        let bad_body = bytes([2, 41, 0, 4, 17, 0, 1, 17]);
        let error = observer.check_sync_tick(&bad_body, &resolve).unwrap_err();
        assert!(error.to_string().starts_with(
            "node \"crowd_pieces_1\" (instance ID 17): rigid solver refused the advance from tick 41: integrated velocity is nonfinite"
        ));
        let bad_collider = bytes([2, 41, 0, 2, 23, 0, 1, 17]);
        let error = observer.check_sync_tick(&bad_collider, &resolve).unwrap_err();
        assert!(error.to_string().starts_with(
            "collider node \"paddle\": rigid solver refused the advance from tick 41:"
        ));
        let success = bytes([1, u32::MAX, 0, 0, u32::MAX, 0, 1, 17]);
        let status = observer.check_sync_tick(&success, &resolve).unwrap();
        assert!(status.certified && !status.needs_diagnostics);
    }

    #[test]
    fn rigid_interval_names_uncertified_members_and_leaves_out_free_islands() {
        let none = u32::MAX;
        let columns = [
            [0, 0, 2, 3, 3, 5],
            [255, 0, 1, 2, 0, 0],
            [0.003f32.to_bits(), 0, 0, 0, 0, 0],
            [1, none, none, none, none, none],
            [5, none, none, none, none, none],
        ];
        let bytes: Vec<_> = columns
            .into_iter()
            .flatten()
            .flat_map(u32::to_le_bytes)
            .collect();
        let observer = test_observer("rig", Vec::new());
        let interval = observer.decode_interval(&bytes, 7, 257, Vec::new()).unwrap();
        assert_eq!(interval.tick, 7);
        assert_eq!(interval.islands.len(), 1);
        assert_eq!(interval.islands[0].bodies, [0, 1]);
        assert_eq!(interval.islands[0].limiting_elements, [1, 5]);
        assert!((interval.islands[0].uncertified_seconds.unwrap() - 0.003).abs() < 1e-7);
        assert!(matches!(
            &interval.notices[..],
            [RigidNotice::RigidSweepsExhausted { island: 0 }]
        ));
    }

    #[test]
    fn rigid_take_summary_measures_continuous_uncertified_runs() {
        let mut observer = test_observer("rig", vec![(12..13, "press".into())]);
        let tick = |tick| RigidInterval {
            tick,
            solver: "rig".into(),
            outputs: vec!["marbles".into()],
            sweeps: 255,
            islands: vec![RigidIsland {
                id: 0,
                bodies: vec![0],
                sweeps: 255,
                uncertified_seconds: Some(0.002),
                limiting_elements: vec![0, 12],
            }],
            notices: vec![RigidNotice::RigidSweepsExhausted { island: 0 }],
        };
        let sample = |vx: f32| {
            let ids = 0u32.to_le_bytes();
            let vels = [vx.to_bits(), 0, 0].map(u32::to_le_bytes).concat();
            (ids, vels)
        };
        let (ids, vels) = sample(10.);
        observer.report.record_outputs([u32::MAX, 0, 0], &[("marbles", Some(&ids), Some(&vels))]);
        for index in 1..=110 {
            let (ids, vels) = sample(10. + index as f32);
            observer.report.record_outputs([1, 0, 12], &[("marbles", Some(&ids), Some(&vels))]);
        }
        let (ids, vels) = sample(200.);
        observer.report.record_outputs([1, 0, 12], &[("marbles", Some(&ids), Some(&vels))]);
        let (ids, vels) = sample(203.);
        observer.report.record_outputs([1, 0, 12], &[("marbles", Some(&ids), Some(&vels))]);
        assert_eq!(observer.report.worst_gain, Some((193., 0)));
        assert_eq!(observer.report.initial_overlap, Some((1, [0, 12])));
        assert_eq!(
            observer.report.labels(&observer.colliders, &[0, 12]),
            ["marbles (instance ID 0)", "press"]
        );
        let (ids, vels) = sample(-203.);
        observer.report.record_outputs([1, 0, 12], &[("marbles", Some(&ids), Some(&vels))]);
        assert_eq!(observer.report.worst_gain, Some((193., 0)));

        observer.report.advances = 112;
        observer.report.uncertified = 111;
        let dir = tempfile::tempdir().unwrap();
        let mut writer = Writer::new(dir.path(), "g".into()).unwrap();
        for i in 1..=110 {
            let intervals = vec![tick(i)];
            observer.update_degraded_runs(&intervals, 1. / 24.);
            writer.record_diagnostics(intervals, Vec::new()).unwrap();
        }
        observer.update_degraded_runs(&[], 1. / 24.);
        let summary = format!(
            "take publish summary:{}",
            observer.summary_segment(writer.rigid_uncertified())
        );
        assert_eq!(summary.lines().count(), 1);
        assert!(
            summary.contains(r#"0.220000010 s degraded, longest degraded run 0.220000010 s on "marbles (instance ID 0)""#),
            "{summary}"
        );
        assert!(summary.contains("111/112 uncertified advances (99.1%)"), "{summary}");
        assert!(
            summary.contains(r#"worst speed gained 193.000000 m/s on "marbles (instance ID 0)""#),
            "{summary}"
        );
        assert!(
            summary.contains(r#"first "marbles (instance ID 0)" and "press""#),
            "{summary}"
        );
    }

    #[test]
    fn exhausted_warning_accumulates_each_bodys_uncertified_time_across_an_island_split() {
        let interval = |tick, bodies| RigidInterval {
            tick,
            solver: "pile".into(),
            outputs: vec![],
            sweeps: 64,
            notices: vec![],
            islands: vec![RigidIsland {
                id: 1,
                bodies,
                sweeps: 64,
                uncertified_seconds: Some(0.03125),
                limiting_elements: vec![],
            }],
        };
        let mut runs = UncertifiedRuns::default();
        assert!(runs.finished("pile", &[interval(10, vec![1, 2, 3])]).is_empty());
        let released = runs.finished("pile", &[interval(11, vec![1, 3])]);
        assert_eq!(released[&(10, 10, 0.03125_f64.to_bits())], [2]);
        let released = runs.finished("pile", &[]);
        assert_eq!(released[&(10, 11, 0.0625_f64.to_bits())], [1, 3]);
        assert!(runs.finished("pile", &[]).is_empty());
    }
}
