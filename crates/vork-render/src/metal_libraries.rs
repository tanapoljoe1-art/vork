//! Package-built Metal IR shares the portable shader store. The GPU-specific
//! machine code still lives in the existing driver-keyed PSO cache.
use std::{collections::BTreeMap, io, path::{Path, PathBuf}, sync::OnceLock};

use wgpu::hal::metal;

const METAL_LIBRARY_SUFFIX: &str = ".metal-library-v1.entry.xz";

#[derive(serde::Deserialize)]
struct Catalogue {
    metal_compiler: Option<String>,
    files: BTreeMap<String, String>,
}

fn read_catalogue(shaders: &Path) -> io::Result<Option<Catalogue>> {
    let bytes = match std::fs::read(shaders.join("manifest.json")) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound && !shaders.try_exists()? => return Ok(None),
        Err(error) => return Err(error),
    };
    let catalogue: Catalogue = serde_json::from_slice(&bytes)?;
    let has_libraries = catalogue.files.keys().any(|name| name.ends_with(METAL_LIBRARY_SUFFIX));
    if has_libraries && catalogue.metal_compiler.as_deref().is_none_or(str::is_empty) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Metal libraries require a compiler identity"));
    }
    Ok(has_libraries.then_some(catalogue))
}

fn cached_catalogue<'a>(slot: &'a OnceLock<Option<Catalogue>>, shaders: &Path) -> anyhow::Result<Option<&'a Catalogue>> {
    crate::pipelines::try_init(slot, || Ok(read_catalogue(shaders)?)).map(Option::as_ref)
}

fn catalogue() -> Option<&'static Catalogue> {
    static CATALOGUE: OnceLock<Option<Catalogue>> = OnceLock::new();
    static WARNING: std::sync::Once = std::sync::Once::new();
    let shaders = crate::disk_cache::shipped_shaders()?;
    match cached_catalogue(&CATALOGUE, shaders) {
        Ok(catalogue) => catalogue,
        Err(error) => {
            WARNING.call_once(|| diagnostic!("warning: could not read packaged Metal shader manifest {}: {error}; compiling from source",
                shaders.join("manifest.json").display()));
            None
        }
    }
}

pub(crate) fn archive_identity() -> Option<blake3::Hash> {
    static IDENTITY: OnceLock<Option<blake3::Hash>> = OnceLock::new();
    let catalogue = catalogue()?;
    *IDENTITY.get_or_init(|| {
        let mut key = blake3::Hasher::new();
        key.update(b"metal-library-inputs-v1\0");
        let mut files = catalogue.files.iter().filter(|(name, _)| name.ends_with(METAL_LIBRARY_SUFFIX)).peekable();
        files.peek()?;
        for (name, digest) in files {
            key.update(name.as_bytes()).update(b"\0").update(digest.as_bytes()).update(b"\0");
        }
        Some(key.finalize())
    })
}

fn entry(
    store: &crate::disk_cache::Store,
    source: &str,
    math_mode: wgpu::ShaderMathMode,
    compiler: &str,
) -> PathBuf {
    let mut key = blake3::Hasher::new();
    // v1 targets macOS 15 / Metal 3.2 and preserves invariant positions.
    key.update(compiler.as_bytes()).update(b"\0").update(&[u8::from(math_mode.is_safe())]);
    key.update(source.as_bytes());
    store.path("metal-library", 1, key.finalize())
}

pub(crate) fn install() {
    metal::PACKAGED_LIBRARY.get_or_init(|| |source, math_mode| {
        let catalogue = catalogue()?;
        let store = crate::disk_cache::Store::host_paths();
        let path = entry(&store, source, math_mode, catalogue.metal_compiler.as_deref()?);
        let name = path.file_name()?.to_str()?;
        let digest = catalogue.files.get(&format!("{name}.xz"))?;
        let shaders = crate::disk_cache::shipped_shaders()?;
        Some(crate::disk_cache::read_packaged_metal_library(&store, &path, shaders, digest).ok_or(()))
    });
    if source_dir().is_some() {
        wgpu::hal::noop::PREPARE_METAL_SOURCE.get_or_init(|| |source, math_mode| {
            let directory = source_dir().expect("VORK_PREPARE_METAL_SOURCES must stay set during preparation");
            capture(&directory, source, math_mode).expect("stage Metal source for package preparation");
        });
    }
}

pub(crate) fn source_dir() -> Option<PathBuf> {
    std::env::var_os("VORK_PREPARE_METAL_SOURCES").map(PathBuf::from)
}

fn capture_with_compiler(
    directory: &Path,
    source: &str,
    math_mode: wgpu::ShaderMathMode,
    compiler: &str,
) -> anyhow::Result<PathBuf> {
    let mode = if math_mode.is_safe() { "safe" } else { "fast" };
    let target = entry(&crate::disk_cache::Store::host_paths(), source, math_mode, compiler);
    let destination = directory.join(mode).join(target.file_name().unwrap()).with_extension("entry.metal");
    // Independent preparation jobs can produce the same name and bytes.
    // Publish atomically so concurrent workers never truncate or expose partial MSL.
    crate::output_run::write_atomic_once(&destination, source.as_bytes())?;
    Ok(destination)
}

pub(crate) fn capture(directory: &Path, source: &str, math_mode: wgpu::ShaderMathMode) -> anyhow::Result<()> {
    let compiler = std::env::var("VORK_PREPARE_METAL_COMPILER")?;
    capture_with_compiler(directory, source, math_mode, &compiler)?;
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packaged_metal_manifest_distinguishes_missing_and_invalid() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let shaders = temp.path().join("shaders");
        assert!(read_catalogue(&shaders)?.is_none());
        std::fs::create_dir(&shaders)?;
        assert!(read_catalogue(&shaders).is_err());
        let slot = OnceLock::new();
        assert!(cached_catalogue(&slot, &shaders).is_err());
        let manifest = shaders.join("manifest.json");
        std::fs::write(&manifest, "{")?;
        assert!(read_catalogue(&shaders).is_err());
        std::fs::write(&manifest, r#"{"files":{"portable.entry.xz":"digest"}}"#)?;
        assert!(read_catalogue(&shaders)?.is_none());
        std::fs::write(&manifest, r#"{"files":{"hash.metal-library-v1.entry.xz":"digest"}}"#)?;
        assert!(read_catalogue(&shaders).is_err());
        std::fs::write(&manifest, r#"{"metal_compiler":"compiler","files":{"hash.metal-library-v1.entry.xz":"digest"}}"#)?;
        assert!(cached_catalogue(&slot, &shaders)?.is_some());
        Ok(())
    }

    #[test]
    fn concurrent_capture_never_exposes_truncated_source_or_temp_files() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        std::fs::create_dir_all(temp.path().join("fast"))?;
        std::fs::create_dir_all(temp.path().join("safe"))?;
        let compiler = "test-metal-compiler-v1";
        let padding: String = (0..2048)
            .map(|i| format!("// padding line {i:04} 0123456789abcdef0123456789abcdef\n"))
            .collect();
        for (mode, math_mode, prefix) in [
            ("fast", wgpu::ShaderMathMode::Fast, "#include <metal_stdlib>\nusing namespace metal;\nkernel void k() {}\n"),
            ("safe", wgpu::ShaderMathMode::Safe, "// leading comment\n#pragma METAL fp math_mode(safe)\n#include <metal_stdlib>\nusing namespace metal;\nkernel void k() {}\n"),
        ] {
            let source = format!("{prefix}{padding}");
            let expected = temp.path().join(mode)
                .join(entry(&crate::disk_cache::Store::host_paths(), &source, math_mode, compiler).file_name().unwrap())
                .with_extension("entry.metal");
            let done = std::sync::atomic::AtomicBool::new(false);
            let barrier = std::sync::Barrier::new(9);
            std::thread::scope(|scope| {
                let reader = scope.spawn(|| {
                    barrier.wait();
                    while !done.load(std::sync::atomic::Ordering::Acquire) {
                        match std::fs::read(&expected) {
                            Ok(bytes) => assert_eq!(bytes, source.as_bytes()),
                            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                            Err(error) => panic!("unexpected read error: {error}"),
                        }
                    }
                });
                std::thread::scope(|writers| {
                    for _ in 0..8 {
                        writers.spawn(|| {
                            barrier.wait();
                            for _ in 0..100 {
                                let written = capture_with_compiler(temp.path(), &source, math_mode, compiler).unwrap();
                                assert_eq!(written, expected);
                            }
                        });
                    }
                });
                done.store(true, std::sync::atomic::Ordering::Release);
                reader.join().unwrap();
            });
            assert_eq!(std::fs::read_to_string(&expected)?, source);
            let entries: Vec<_> = std::fs::read_dir(temp.path().join(mode))?
                .map(|entry| entry.unwrap().path())
                .collect();
            assert_eq!(entries, vec![expected]);
        }
        Ok(())
    }

    #[test]
    fn capture_and_cache_key_follow_explicit_math_mode_regardless_of_msl_prefix() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        std::fs::create_dir_all(temp.path().join("fast"))?;
        std::fs::create_dir_all(temp.path().join("safe"))?;
        let compiler = "test-metal-compiler-v1";
        let source = "// comment before pragma\n#define VORK_MARKER 1\n#pragma METAL fp math_mode(safe)\n#include <metal_stdlib>\nkernel void k() {}\n";
        let fast = capture_with_compiler(temp.path(), source, wgpu::ShaderMathMode::Fast, compiler)?;
        let safe = capture_with_compiler(temp.path(), source, wgpu::ShaderMathMode::Safe, compiler)?;
        assert_eq!(fast.parent().and_then(Path::file_name).and_then(|n| n.to_str()), Some("fast"));
        assert_eq!(safe.parent().and_then(Path::file_name).and_then(|n| n.to_str()), Some("safe"));
        assert_ne!(fast.file_name(), safe.file_name());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a Metal GPU"]
    fn metal_contract_packaged_libraries_match_noop_capture_for_flexible_and_wgsl() -> anyhow::Result<()> {
        use std::collections::BTreeSet;
        use std::num::NonZeroU32;
        use std::sync::{Mutex, OnceLock};

        const CHILD: &str = "VORK_TEST_METAL_CAPTURE_MATCH";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "metal_libraries::tests::metal_contract_packaged_libraries_match_noop_capture_for_flexible_and_wgsl",
                    "--ignored",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()?;
            assert!(
                output.status.success(),
                "child failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return Ok(());
        }

        static CAPTURED: OnceLock<Mutex<BTreeSet<(String, bool)>>> = OnceLock::new();
        static QUERIED: OnceLock<Mutex<BTreeSet<(String, bool)>>> = OnceLock::new();

        wgpu::hal::noop::PREPARE_METAL_SOURCE
            .set(|source, math_mode| {
                CAPTURED
                    .get_or_init(Default::default)
                    .lock()
                    .unwrap()
                    .insert((source.to_owned(), math_mode.is_safe()));
            })
            .expect("fresh child process must install PREPARE_METAL_SOURCE");

        metal::PACKAGED_LIBRARY
            .set(|source, math_mode| {
                QUERIED
                    .get_or_init(Default::default)
                    .lock()
                    .unwrap()
                    .insert((source.to_owned(), math_mode.is_safe()));
                None
            })
            .expect("fresh child process must install PACKAGED_LIBRARY");

        fn build_pipelines(device: &wgpu::Device) {
            let storage_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("storage bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let flex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("flex bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: NonZeroU32::new(4),
                    },
                ],
            });
            let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("compute layout"),
                bind_group_layouts: &[Some(&storage_bgl)],
                immediate_size: 16,
            });
            let flex_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("flex layout"),
                bind_group_layouts: &[Some(&flex_bgl)],
                immediate_size: 0,
            });

            // 1. Fixed passthrough MSL (Fast math)
            let fixed_msl = r#"#include <metal_stdlib>
using namespace metal;
kernel void fixed_k(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = i + 1u;
}
"#;
            let fixed_mod = unsafe {
                device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some("fixed msl"),
                    msl: Some(fixed_msl.into()),
                    num_workgroups: (1, 1, 1),
                    math_mode: wgpu::ShaderMathMode::Fast,
                    ..Default::default()
                })
            };
            let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("fixed msl"),
                layout: Some(&flex_layout),
                module: &fixed_mod,
                entry_point: Some("fixed_k"),
                compilation_options: Default::default(),
                cache: None,
            });

            // 2. Flexible-array passthrough MSL (Safe math)
            let flex_msl = r#"#include <metal_stdlib>
using namespace metal;
struct Tables { uint device* buffers[]; };
kernel void flex_k(device uint* out [[buffer(0)]], Tables constant* tbl [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    out[i] = tbl->buffers[0][i];
}
"#;
            let flex_mod = unsafe {
                device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some("flex msl"),
                    msl: Some(flex_msl.into()),
                    num_workgroups: (1, 1, 1),
                    math_mode: wgpu::ShaderMathMode::Safe,
                    ..Default::default()
                })
            };
            let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("flex msl"),
                layout: Some(&flex_layout),
                module: &flex_mod,
                entry_point: Some("flex_k"),
                compilation_options: Default::default(),
                cache: None,
            });

            // 3. WGSL/Naga compute pipeline
            let wgsl_compute = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wgsl compute"),
                source: wgpu::ShaderSource::Wgsl(
                    r#"
@group(0) @binding(0) var<storage, read_write> dst: array<u32>;
@group(0) @binding(1) var<uniform> param: vec4<u32>;
var<immediate> imm: vec4<u32>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&dst)) { dst[id.x] = param.x + imm.x; }
}
"#.into(),
                ),
            });
            let _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("wgsl compute"),
                layout: Some(&compute_layout),
                module: &wgsl_compute,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

            // 4. WGSL/Naga render pipeline with vertex attributes
            let render_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("render layout"),
                bind_group_layouts: &[],
                immediate_size: 0,
            });
            let wgsl_render = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wgsl render"),
                source: wgpu::ShaderSource::Wgsl(
                    r#"
struct VsIn { @location(0) pos: vec2<f32> };
@vertex fn vs(v: VsIn) -> @builtin(position) vec4<f32> { return vec4<f32>(v.pos, 0.0, 1.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.5, 0.25, 1.0); }
"#.into(),
                ),
            });
            let attrs = [wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            }];
            let _ = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("wgsl render"),
                layout: Some(&render_layout),
                vertex: wgpu::VertexState {
                    module: &wgsl_render,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attrs,
                    }],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &wgsl_render,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState::from(
                        wgpu::TextureFormat::Rgba8Unorm,
                    ))],
                }),
                multiview_mask: None,
                cache: None,
            });
        }

        let features = wgpu::Features::PASSTHROUGH_SHADERS
            | wgpu::Features::IMMEDIATES
            | wgpu::Features::BUFFER_BINDING_ARRAY
            | wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY;

        let noop_instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::NOOP,
            backend_options: wgpu::BackendOptions {
                noop: wgpu::NoopBackendOptions { enable: true },
                ..Default::default()
            },
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let noop_adapter = pollster::block_on(noop_instance.request_adapter(&Default::default()))?;
        let (noop_device, _) = pollster::block_on(noop_adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: wgpu::Limits {
                max_immediate_size: 16,
                max_binding_array_elements_per_shader_stage: 16,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        }))?;
        build_pipelines(&noop_device);

        let captured = CAPTURED.get_or_init(Default::default).lock().unwrap().clone();
        assert!(captured.iter().any(|(src, safe)| !safe && src.contains("fixed_k")), "missing fixed passthrough capture");
        assert!(captured.iter().any(|(src, safe)| *safe && src.contains("buffers[4];") && !src.contains("[];")), "missing flexible passthrough capture");
        assert!(captured.iter().any(|(src, safe)| *safe && src.contains("dst") && src.contains("imm")), "missing WGSL compute capture");
        assert!(captured.iter().any(|(src, safe)| *safe && src.contains("vertex ")), "missing WGSL vertex capture");
        assert!(captured.iter().any(|(src, safe)| *safe && src.contains("fragment ")), "missing WGSL fragment capture");

        let metal_instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let metal_adapter = pollster::block_on(metal_instance.request_adapter(&Default::default()))?;
        let (metal_device, _) = pollster::block_on(metal_adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: wgpu::Limits {
                max_immediate_size: 16,
                max_binding_array_elements_per_shader_stage: 16,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        }))?;
        build_pipelines(&metal_device);

        let queried = QUERIED.get_or_init(Default::default).lock().unwrap().clone();
        assert!(queried.len() >= 5, "expected real Metal to query PACKAGED_LIBRARY for all 5 test shaders, got {}", queried.len());
        for (source, safe) in &queried {
            assert!(
                captured.contains(&(source.clone(), *safe)),
                "real Metal queried PACKAGED_LIBRARY with (safe={safe}) MSL missing from noop capture:\n{source}"
            );
        }
        Ok(())
    }
}
