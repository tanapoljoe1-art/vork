//! Solver notices and callback failures are reduced on the GPU and read at
//! the end of a simulation request.
use super::*;
use vork_scene::libraries::rigid_receipt as layout;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub(super) struct Receipt {
    name: String,
    spans: Vec<(wgpu::Buffer, crate::buffers::AttributeSpan)>,
    occurrence: String,
    program: String,
    kind: Kind,
    words: u32,
    reported: Arc<AtomicBool>,
    /// Set once the first budget-spending component is reported.
    exhausted_reported: Arc<AtomicBool>,
}

const CCD_STATUS: &str = "ccd_status";

// Explicit failure codes written by the solver passes.
const DEGENERATE_COLLIDER: u32 = 2;
const NONFINITE_COLLIDER_CENTRE: u32 = 3;
const NONFINITE_VELOCITY: u32 = 4;
const INVALID_BVH: u32 = 5;

// Capacity passes retain their payload layout: the last word is a positive
// storage requirement, or zero for an invalid-data failure.
const PAIR_CAPACITY: u32 = 0;

const CCD_WORDS: u32 = layout::STATUS_WORDS as u32;
const CALLBACK_WORDS: u32 = 4;

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Callback(v2::SimCallback),
    Rigid,
    SmokeOpenFloor,
}

/// The first component that spent its sweep budget, with the seconds it then
/// advanced without a certificate (f32 bits).
fn report_rigid_exhausted(root: u32, uncertified: u32, occurrence: &str, tick: u32, a: u32, b: u32, count: u32) {
    let bodies: Vec<_> = [a, b].into_iter().filter(|&id| id != u32::MAX).collect();
    let named = match bodies[..] {
        [a, b] => format!("rows {a} and {b}"),
        [a] => format!("row {a}"),
        _ => "an unknown pair".to_owned(),
    };
    let rows = "numbers follow the body list, larger ones are collider elements";
    let seconds = f32::from_bits(uncertified);
    crate::warnings::first_approximation(
        "rigid_sweeps_exhausted",
        serde_json::json!({"occurrence":occurrence,"tick":tick,"bodies":bodies,"components":count,
            "component":root,"uncertified_seconds":seconds}),
        format!("tick {tick}: component {root}, limited by {named}, spent its sweep budget and advanced \
            {seconds} seconds uncertified ({count} exhausted component(s) so far; {rows})"),
    );
}

fn report_rigid_status(
    words: &[u32], occurrence: &str, reported: &AtomicBool, exhausted_reported: &AtomicBool,
) {
    let [tick, body, code, required] = words[layout::FAIL_TICK..layout::EXHAUSTED] else { unreachable!() };
    let [first, a, b, count] = words[layout::EXHAUSTED..layout::EXHAUSTED + 4] else { unreachable!() };
    if first != u32::MAX && !exhausted_reported.swap(true, Ordering::Relaxed) {
        report_rigid_exhausted(words[layout::EXHAUSTED_ROOT], words[layout::UNCERTIFIED_SECONDS], occurrence, first, a, b, count);
    }
    if tick != u32::MAX && !reported.swap(true, Ordering::Relaxed) {
        report_rigid_failure(occurrence, tick, body, code, required);
    }
}

fn report_rigid_failure(occurrence: &str, tick: u32, body: u32, code: u32, required: u32) {
    if required > 0 {
        let storage = if code == PAIR_CAPACITY { "pairs" } else { "clip vertices per polygon" };
        crate::warnings::first_approximation(
            "rigid_contact_capacity",
            serde_json::json!({"occurrence":occurrence,"tick":tick,"required":required,"storage":storage}),
            format!("{}; held the last certified pose", rigid_failure_reason(code, required)),
        );
        return;
    }
    let (warning, reason) = rigid_failure(code);
    crate::warnings::first_approximation(
        warning,
        serde_json::json!({"occurrence":occurrence,"tick":tick,"body":body}),
        format!("tick {tick}, element {body}: {reason}; held the last certified pose"),
    );
}

fn rigid_failure(code: u32) -> (&'static str, &'static str) {
    match code {
        DEGENERATE_COLLIDER => (
            "rigid_degenerate_collider",
            "collider world transform has a degenerate basis; use a finite, nonsingular transform",
        ),
        NONFINITE_COLLIDER_CENTRE => (
            "rigid_nonfinite_collider_centre",
            "collider centre is nonfinite in world space; reduce the collider or ancestor transforms",
        ),
        NONFINITE_VELOCITY => (
            "rigid_nonfinite_velocity",
            "integrated velocity is nonfinite; check initial velocity, gravity, and applied acceleration or reduce dt",
        ),
        INVALID_BVH => (
            "rigid_invalid_bvh",
            "invalid collision BVH range or escape; regenerate the rigid solver's collision buffers",
        ),
        _ => ("rigid_unknown_failure", "simulation reported an unknown failure code"),
    }
}

pub(crate) fn rigid_failure_reason(code: u32, required: u32) -> String {
    if required == 0 {
        return rigid_failure(code).1.to_owned();
    }
    let storage = if code == PAIR_CAPACITY { "pairs" } else { "clip vertices per polygon" };
    format!("rigid contact storage needs {required} {storage}")
}

fn report_map_error(error: wgpu::BufferAsyncError, occurrence: &str, program: &str, role: Option<v2::SimCallback>) {
    let Some(role) = role else {
        crate::warnings::first_approximation(
            "rigid_diagnostic_readback_failed",
            serde_json::json!({"occurrence":occurrence,"program":program,"status":CCD_STATUS,"tick":null}),
            format!("rigid contact status {CCD_STATUS} unavailable, tick unknown ({error})"),
        );
        return;
    };
    let (code, slot) = match role {
        v2::SimCallback::SmokeSource => ("smoke_diagnostic_readback_failed", "source"),
        v2::SimCallback::SmokeModifier => ("smoke_diagnostic_readback_failed", "modifier"),
        v2::SimCallback::SmokeForce => ("smoke_diagnostic_readback_failed", "force"),
        v2::SimCallback::RigidForce => ("rigid_diagnostic_readback_failed", "force"),
    };
    crate::warnings::first_approximation(
        code,
        serde_json::json!({"occurrence":occurrence,"program":program,"slot":slot}),
        format!("callback diagnostics unavailable: {error}"),
    );
}

impl Receipt {
    pub(super) fn new(
        scene: &v2::Scene,
        buffers: &ProgramBuffers,
        occurrence: &str,
        material: &v2::Material,
        invocation: &v2::Program,
        kind: Kind,
    ) -> Result<Self> {
        let (status, words) = match kind {
            Kind::Callback(_) => ("__vork_sim_status", CALLBACK_WORDS),
            Kind::Rigid => (CCD_STATUS, CCD_WORDS),
            Kind::SmokeOpenFloor => (vork_std::sim::OPEN_FLOOR_STATUS, 1),
        };
        let (_, name) = material
            .buffer_inputs()
            .find(|(alias, _)| *alias == status)
            .context("simulation diagnostic requires its status buffer")?;
        let binding = &buffers.bindings[name];
        ensure!(
            binding.count == words && scene.buffers[name].element_type == v2::BufferType::U32,
            "simulation status must contain {words} u32 words"
        );
        let spans = binding
            .spans
            .iter()
            .map(|s| (buffers.storage[s.page as usize].clone(), s.clone()))
            .collect();
        let program = invocation
            .callback_origin
            .as_deref()
            .unwrap_or(&material.program)
            .to_owned();
        Ok(Self {
            name: name.clone(),
            spans,
            occurrence: occurrence.to_owned(),
            program,
            kind,
            words,
            reported: Arc::default(),
            exhausted_reported: Arc::default(),
        })
    }

    pub(super) fn rigid_status(&self) -> Option<&str> {
        matches!(self.kind, Kind::Rigid).then_some(&self.name)
    }

    pub(super) fn reserve(&self, device: &wgpu::Device) -> Result<Option<wgpu::Buffer>> {
        if self.reported.load(Ordering::Relaxed) { return Ok(None); }
        contacts::allocate(device, "simulation status", u64::from(self.words) * 4, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ).map(Some)
    }

    pub(super) fn collect(&self, encoder: &mut wgpu::CommandEncoder, readback: wgpu::Buffer) {
        for (page, s) in &self.spans {
            encoder.copy_buffer_to_buffer(
                page,
                u64::from(s.offset) * 4,
                &readback,
                u64::from(s.first) * 4,
                u64::from(s.count) * 4,
            );
        }
        let buffer = readback.clone();
        let kind = self.kind;
        let (occurrence, program, reported, exhausted_reported) = (
            self.occurrence.clone(),
            self.program.clone(),
            self.reported.clone(),
            self.exhausted_reported.clone(),
        );
        let collector = crate::warnings::Collector::current();
        encoder.map_buffer_on_submit(&readback, wgpu::MapMode::Read, .., move |result| {
            if let Err(error) = result {
                let _scope = collector.as_ref().map(|c| c.enter());
                match kind {
                    Kind::Callback(role) => report_map_error(error, &occurrence, &program, Some(role)),
                    Kind::Rigid => report_map_error(error, &occurrence, &program, None),
                    Kind::SmokeOpenFloor => crate::warnings::first_approximation(
                        "smoke_diagnostic_readback_failed",
                        serde_json::json!({"occurrence":occurrence,"program":program,"face":"y_min"}),
                        format!("open-floor diagnostic unavailable ({error})"),
                    ),
                }
                return;
            }
            let words: Vec<u32> = buffer.get_mapped_range(..).chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap())).collect();
            buffer.unmap();
            let role = match kind {
                Kind::Callback(role) => role,
                Kind::Rigid => {
                    let _scope = collector.as_ref().map(|c| c.enter());
                    report_rigid_status(&words, &occurrence, &reported, &exhausted_reported);
                    return;
                }
                Kind::SmokeOpenFloor => {
                    let tick = words[0];
                    if tick != u32::MAX && !reported.swap(true, Ordering::Relaxed) {
                        let _scope = collector.as_ref().map(|c| c.enter());
                        crate::warnings::first_approximation(
                            "smoke_fire_at_open_floor",
                            serde_json::json!({"occurrence":occurrence,"tick":tick,"face":"y_min"}),
                            format!("{occurrence}: ambient air is entering through the open floor (y_min) where fuel is present before ignition. Add a closed collider slab spanning the floor, with its top less than half a cell above the floor plane and its bottom at least one cell below it."),
                        );
                    }
                    return;
                }
            };
            let (element, field) = (0..3).map(|i| (words[i + 1], i)).min().unwrap();
            if element == u32::MAX || reported.swap(true, Ordering::Relaxed) {
                return;
            }
            let _scope = collector.as_ref().map(|c| c.enter());
            let (fields, fix) = if matches!(role,v2::SimCallback::SmokeForce | v2::SimCallback::RigidForce) {
                (
                    ["x", "y", "z"],
                    "return finite acceleration that integrates to a finite velocity",
                )
            } else if role == v2::SimCallback::SmokeSource {
                (
                    ["density", "temperature", "fuel"],
                    "return finite rates with nonnegative density and fuel; skipped the invalid channel",
                )
            } else {
                (
                    ["density", "temperature", "fuel"],
                    "return finite nonnegative smoke values",
                )
            };
            crate::warnings::first_approximation(
                if role == v2::SimCallback::RigidForce { "invalid_rigid_callback" } else { "invalid_smoke_callback" },
                serde_json::json!({"occurrence":occurrence,"program":program,"tick":words[0],"element":element,
                    "field":fields[field],"slot":match role {
                    v2::SimCallback::SmokeSource => "source", v2::SimCallback::SmokeModifier => "modifier",
                    v2::SimCallback::SmokeForce | v2::SimCallback::RigidForce => "force",
                }}),
                format!(
                    "tick {}, element {element}, field {}: {fix}",
                    words[0], fields[field]
                ),
            );
        });
    }
}

#[cfg(test)]
include!("../compute_sim_status_unit_tests.rs");
