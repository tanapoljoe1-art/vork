//! Solver notices and callback failures are reduced on the GPU and read at
//! the end of a simulation request.
use super::*;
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
    /// Secondary notice flag passed to receipt decoders (e.g. non-fatal budget notices).
    auxiliary_reported: Arc<AtomicBool>,
}

const CALLBACK_WORDS: u32 = 4;

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Callback(v2::SimCallback),
    Receipt(v2::SimReceipt),
}

fn emit(diagnostic: v2::ReceiptDiagnostic) {
    crate::warnings::first_approximation(
        diagnostic.code,
        diagnostic.payload,
        diagnostic.message,
    );
}

fn report_map_error(
    error: wgpu::BufferAsyncError,
    occurrence: &str,
    program: &str,
    kind: Kind,
) {
    match kind {
        Kind::Callback(role) => {
            let hook = role.contract();
            crate::warnings::first_approximation(
                hook.diagnostic.unavailable,
                serde_json::json!({"occurrence":occurrence,"program":program,"slot":hook.slot}),
                format!("callback diagnostics unavailable: {error}"),
            );
        }
        Kind::Receipt(receipt) => {
            emit((receipt.contract().on_readback_error)(
                &error.to_string(),
                occurrence,
                program,
            ));
        }
    }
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
            Kind::Receipt(receipt) => {
                let contract = receipt.contract();
                (contract.status_binding, contract.words)
            }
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
            auxiliary_reported: Arc::default(),
        })
    }

    pub(super) fn take_suppressed_status(&self) -> Option<&str> {
        match self.kind {
            Kind::Receipt(receipt) if receipt.contract().suppressed_by_take_capture => {
                Some(&self.name)
            }
            _ => None,
        }
    }

    pub(super) fn reserve(&self, device: &wgpu::Device) -> Result<Option<wgpu::Buffer>> {
        if self.reported.load(Ordering::Relaxed) {
            return Ok(None);
        }
        contacts::allocate(
            device,
            "simulation status",
            u64::from(self.words) * 4,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        )
        .map(Some)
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
        let (occurrence, program, reported, auxiliary_reported) = (
            self.occurrence.clone(),
            self.program.clone(),
            self.reported.clone(),
            self.auxiliary_reported.clone(),
        );
        let collector = crate::warnings::Collector::current();
        encoder.map_buffer_on_submit(&readback, wgpu::MapMode::Read, .., move |result| {
            if let Err(error) = result {
                let _scope = collector.as_ref().map(|c| c.enter());
                report_map_error(error, &occurrence, &program, kind);
                return;
            }
            let words: Vec<u32> = buffer
                .get_mapped_range(..)
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            buffer.unmap();
            let role = match kind {
                Kind::Callback(role) => role,
                Kind::Receipt(receipt) => {
                    let diagnostics = (receipt.contract().decode)(
                        &words,
                        &occurrence,
                        &reported,
                        &auxiliary_reported,
                    );
                    if !diagnostics.is_empty() {
                        let _scope = collector.as_ref().map(|c| c.enter());
                        for diagnostic in diagnostics {
                            emit(diagnostic);
                        }
                    }
                    return;
                }
            };
            let (element, field) = (0..3).map(|i| (words[i + 1], i)).min().unwrap();
            if element == u32::MAX || reported.swap(true, Ordering::Relaxed) {
                return;
            }
            let _scope = collector.as_ref().map(|c| c.enter());
            let hook = role.contract();
            let fields = hook.diagnostic.fields;
            let fix = hook.diagnostic.fix;
            crate::warnings::first_approximation(
                hook.diagnostic.invalid,
                serde_json::json!({"occurrence":occurrence,"program":program,"tick":words[0],"element":element,
                    "field":fields[field],"slot":hook.slot}),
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
