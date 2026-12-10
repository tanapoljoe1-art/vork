# Local changes to vendored crates

vork vendors patched copies of these crates; the edits are in the vendored source and git history.
Each row says why a patch exists and when it can be removed.

| Patch contract | Packages / source | Regression / removal condition |
| --- | --- | --- |
| No-op passthrough shaders and mock TLAS descriptors | wgpu-core device/resource.rs; wgpu-hal noop/mod.rs | GPU-free `scripts/prepare-shaders` and installed archive L4 acceptance; remove when upstream accepts native descriptors on no-op |
| Worker GPU memory admission | wgpu-hal Vulkan and Metal allocation, including interop resources | `worker_memory_paths` and heavy shared-GPU render checks. Remove when upstream offers a shared worker allowance with allocation-time refusal. |
| Passthrough MSL invariance | wgpu-hal, metal/device.rs | `scripts/check-metal --gpu`; remove when upstream preserves invariance for passthrough MSL |
| Safe-math Naga MSL (WGSL modules) | wgpu-hal, metal/device.rs | `compute::tests::ray_techniques_match_authored_compute_instances` on Metal; remove when upstream compiles Naga MSL without fast math |
| Safe-math passthrough MSL uses precise library functions | wgpu-types shader.rs; wgpu-core device/resource.rs; wgpu-hal lib.rs, metal/{mod,device}.rs | `metal::device::compute_pipeline_tests::passthrough_safe_math_policy_applies_without_leading_pragmas` and `pipelines::tests::frame_pixels_do_not_depend_on_variant_compile_timing` on Metal; remove when upstream exposes per-module MTLCompileOptions math settings |
| All Metal completions checked; failed teardown quarantined | wgpu-hal, metal/{completion,mod,device}.rs; wgpu-core device/queue.rs | `metal::completion::tests`, gpu_memory tests; remove when upstream checks every buffer before fence success and reports failed drains without destroying in-flight resources |
| Native resource-limit error | wgpu-hal DeviceError::ResourceLimit and Metal pipeline layout; wgpu-core DeviceError conversion without device loss | `medium::tests::native_buffer_slot_limit_is_a_validation_error_not_device_loss` on Metal; remove when upstream reports per-stage Metal slot exhaustion as a validation error |
| Shadow device-loss reason extension | wgpu-hal DeviceError::LostWithReason and Metal wait; wgpu-core device error conversion, loss delivery and queue teardown | `scripts/check-metal-contracts`, gpu_memory tests; remove when upstream carries native failed-buffer error and command label to the device-loss callback |
| Declarative Metal slot consumption | wgpu-types binding.rs; wgpu-hal metal/device.rs | `native::tests` plus native reflection; remove when upstream exposes an equivalent shared representation contract |
| Public poll device loss | wgpu, wgpu-types | `gpu_memory::tests`; remove when upstream returns loss from poll |
| Duplicate intersection setter | wgpu-hal, metal/conv.rs | `rt::tests`; remove when upstream calls the setter |
| Metal buffer arrays / offsets / residency | wgpu-hal, metal/{adapter,device}.rs | `scripts/check-metal-contracts`, native_argument_prefix_tail_execution; remove when upstream supports Tier-2 buffer arrays |
| Declared argument capacity / initialized tail | wgpu-hal, metal/device.rs | `scripts/check-metal-contracts`, argument_buffer_tests; remove when upstream allocates declared capacity and initializes the tail |
| Flexible MSL argument tables use pipeline capacities | wgpu-hal, metal/{mod,device}.rs | `scripts/check-metal-contracts` small render and descriptor-capacity tests in both API-validation modes, argument_buffer_tests; remove when upstream specializes flexible passthrough tables from the stage's binding layout before Metal compilation |
| Metal pipeline cache as a binary archive | wgpu-hal metal/{adapter,device,mod}.rs, lib.rs PipelineCacheError::Rejected; wgpu-core pipeline_cache.rs Metal adapter key, CreatePipelineCacheError::Rejected | `metal::device::binary_archive_tests` (via `scripts/check-metal-contracts`), `tests::shader_cache_retries_failed_driver_publication` on Metal; remove when upstream persists Metal pipelines through PipelineCache |
| Metal compile admission | wgpu-hal metal/{compile_admission,device,mod}.rs | `metal::compile_admission::tests` (via `scripts/check-metal-contracts`) and a fresh-cache render of a scene with many large material pipelines on Metal; remove when Metal's compiler service bounds its own memory across a client's concurrent compilations |
| Counter resolve before reuse | wgpu-hal, metal/command.rs | `frame::profiling_tests` on Metal; remove when upstream orders both counter dependencies |
| Tracked GPU-written TLAS descriptors | wgpu API; wgpu-core commands/trace; wgpu-hal native descriptor layout | `gpu_tlas::tests`, native descriptor build/query/rebuild contracts, core range tests; remove when upstream provides equivalent tracked buffers, dependency retention and backend ABI authority |
| Submitted BLAS/TLAS update selection | wgpu-core ray_tracing, resource and queue; existing Vulkan UPDATE / Metal refit HAL paths | `refit_generation_tests`, `refits_recorded_ahead_of_submission_preserve_query_results`, `native_blas_refit_tracks_deformation_and_discarded_builds`, `metal_contract_blas_refit_tracks_deformation`; local implementation of `PreferUpdate`, per-command full-build override for native TLAS buffers, immutable index topology, successful-submit source tracking, an earlier compatible build in the same recording as the update source (`dirty_samples_in_one_recording_refit_the_preceding_build`), submission-local compatibility validation across deferred buffers, and update scratch sizing. Upstream reference: [wgpu ray-tracing tracking issue #1040](https://github.com/gfx-rs/wgpu/issues/1040), not a claim that an upstream fix exists. Remove only after equivalent update and failed/discarded submission contracts pass on both backends |
| AS build/query/rebuild ordering | wgpu-hal, metal/{adapter,mod,command}.rs | `scripts/check-metal-contracts`, both cross-buffer AS tests; remove only with equivalent native dependency lowering; never restore the no-op AS barrier |
| Bounded pass segments | wgpu API command_encoder.rs, device.rs | `command_finish::tests::recordings_with_more_passes_than_native_admission_complete_in_order` on Metal; remove when upstream Metal no longer needs a native command buffer per pass before submission |
| Open a native pre-pass only for pending clears, query resets, transitions or indirect validation | wgpu-core command and indirect_validation/draw.rs | `native_buffers_per_pass` and `discard_query_and_indirect_validation_before_draw`. Remove when upstream elides empty pre-passes and preserves fixup order |
| Skip native pre-pass allocation for Metal's implicit buffer and texture transitions | wgpu-hal dynamic command encoder and metal/command.rs | `native_buffers_per_pass` on Metal. Remove when upstream distinguishes implicit transitions while still draining core trackers |
| Typed recording boundaries / merged Vulkan submission | wgpu API; wgpu-core commands/trace; wgpu-hal Vulkan queue | `command_finish::tests` and repeated L4 clips with sync validation; retain core barriers and one native submit per HAL call, never per-cut relay chains |
| Vulkan read-only depth/stencil stores | wgpu-hal Vulkan adapter/device | Read-only depth cut regression and sync validation; remove when upstream uses STORE_OP_NONE with matching capability admission |
| AMD PAL/AMDVLK query-copy compute barrier | wgpu-hal vulkan/{mod,adapter,command}.rs | `vulkan::adapter::tests::query_copy_compute_barrier_matches_amd_pal_drivers` and AMD V710 LLPC multi-command-buffer timestamp readbacks; remove when upstream wgpu-hal or AMD's PAL driver orders `vkCmdCopyQueryPoolResults` against `TRANSFER` barriers |
| Opt-in Vulkan fault reporting (`VORK_DEVICE_FAULT`) | wgpu-hal vulkan/fault.rs and its call sites in adapter, command, device, instance, mod; see wgpu-hal/PROVENANCE.md | A render that loses an NVIDIA device with the switch set prints `vork gpu fault:` lines naming the last dispatch reached (kitchen-mini on an L4, Nov 20); remove when upstream wgpu reports VK_EXT_device_fault and checkpoint data on device loss |
| Omitted HAL examples and example dependencies | wgpu-hal Cargo manifests | `cargo check --workspace --all-targets --locked`; retain while vendoring library-only |
| objc2-metal `MTLFence` feature declared | wgpu-hal Cargo manifest (its Metal backend imports `MTLFence`) | a build where wgpu-hal is compiled without vork-render's objc2-metal features, such as vork-cli's build script through vork-std and moda-engine; retain while the Metal backend uses `MTLFence` |
| Custom header attributes written in name order | exr meta/header.rs `all_named_attributes` | `png_output::exr_tests::multilayer_and_png_control_units_round_trip` (two encodes of one picture are the same bytes; every EXR carries `vork:color_space` and `vork:reference_domain`); remove when upstream writes custom attributes in a fixed order |
| DWA chunk count admission | exr compression/dwa | vendored DWA tests and CLI malformed-image tests; remove when upstream bounds counts before allocation |
| Format-3 sequence context `would_apply` (Moda's patch) | harfrust 0.5.2 hb/ot/contextual.rs; see harfrust/MODA-PATCH.md | Bengali ra-phala in `scenes/greenlight/text/text-bengali-*.json` and `vork-std` std/text tests; remove when cosmic-text takes harfrust 0.14 or later |
| Optional Basis statistics / UASTC hint work | basisu_c_sys encoder/wrapper | compressed_textures tests; remove when upstream offers equivalent opt-outs preserving final ASTC/BC7 blocks |
| Collision sorts that cannot panic (Moda's patch, copied with moda-scene) | flo_curves bezier/path/ray.rs, graph_path/path_collision.rs; see flo_curves/MODA-PATCH.md | moda-scene boolean and Pathfinder paths; remove when upstream sorts collisions without a non-total comparator |
| Refinement levels built from exactly sized arrays (no edge `HashMap`, no pushed growth) | opensubdiv-rs vtr/level.rs, vtr/refinement.rs, far/fvar.rs; see opensubdiv-rs/PROVENANCE.md | vork-mesh `a_plan_allocates_within_its_layout` and vork-render `a_host_bake_takes_no_more_memory_than_its_admission` (counting allocator), `stencils_match_opensubdiv_stencil_tables` and the crate's own tests; remove when upstream builds levels from exactly sized arrays |
| Incremental Vulkan pipeline cache publication | wgpu-hal Vulkan pipeline_cache.rs and native executable creation | Keep until upstream can capture newly compiled recipes and release completed source caches on failed publication. |
| Bounded native submission backlog | wgpu-hal Vulkan native_backlog.rs | Vulkan backlog tests check the shared pending-buffer limit and waiting for the necessary queue prefix. |
| NVIDIA depth attachment alignment | wgpu-hal Vulkan device.rs | Keep while suballocated depth attachments need 64 KiB alignment on NVIDIA. |
| Packaged Metal shader libraries | wgpu-hal Metal library_from_metallib.rs, device.rs, metal_shader.rs, noop/{mod,metal_capture}.rs | Keep until upstream accepts packaged metallib bytes for passthrough and Naga-lowered shaders and captures finalized MSL on noop. |
| Failed Vulkan pipeline creation cleanup | wgpu-hal Vulkan device.rs | Keep until upstream releases temporary shader modules on every failure and propagates driver device loss. |
| Imported managed buffer accounting | wgpu-hal Vulkan device | Keep while OIDN imports managed allocations and their destruction debits the device counters. |
| Runtime descriptor arrays for bindless Slang | wgpu-hal Vulkan adapter | Remove when upstream reports and requests runtimeDescriptorArray for this binding contract. |
| Native AABB geometry | wgpu-types, wgpu, wgpu-core | Remove when upstream validates, tracks and builds procedural geometries on both native backends. |
| Native TLAS triangle options and no-op refit inspection | wgpu-hal native descriptor layouts and noop command stream | Renderer sidedness and refit tests exercise the hardware traversal masks and submitted build modes. |
| Thread-scoped external encoder signals | wgpu-hal Vulkan queue | Keep until upstream can reserve a signal for the producer’s next submit. |
| Optional allocation scopes and targeted Vulkan placement | wgpu, wgpu-core, wgpu-hal Vulkan allocator | Keep while disposable render jobs need recoverable admission and large resources need size-aware placement. |
| Native texture allocation sizes and submission callbacks | wgpu, wgpu-core, wgpu-hal Vulkan/Metal/D3D12 | Capture scheduling needs backend allocation sizes and the actual submission index. |
| Installed MSL capture | wgpu-hal noop and metal_shader.rs | Keep while macci-capture and macOS release shader preparation share native Metal slot assignment, flexible-array specialization, and Naga-to-MSL lowering off device. |
| Material map component count ABI | ufbx generated Rust binding | Keep until the generated field matches the vendored C header’s byte width. |
| Host allocator for triangulation and solid ingest | manifold native sources and Rust bridge | Keep until upstream can charge actual allocation sizes and transfer the live solid charge to the caller. |

Upstream trackers: [wgpu](https://github.com/gfx-rs/wgpu/issues),
[exrs](https://github.com/johannesvollmer/exrs/issues),
[basisu_c_sys](https://github.com/beicause/basisu_c_sys/issues).
These are local extensions/fixes; no unverified upstream issue numbers are implied.
Native tests require actual hardware; a successful reapplication proves source
reproducibility, not GPU correctness. Upgrades must pass both checks.

* wgpu-types and Vulkan HAL expose an optional experimental capability for
  ray-tracing pipeline libraries. Vulkan device creation enables the pipeline
  feature and extensions only when the descriptor requests it.
* The native path trace command registers sets 0, 1 and 3 with wgpu-core's
  resource tracker, validates the dynamic settings offset, initializes prior
  discards and unread resources, tracks TLAS use and retains the executable
  through queue completion. Vulkan maps callable/raygen descriptor visibility
  and includes the trace stage in barriers on devices opened for this route.
