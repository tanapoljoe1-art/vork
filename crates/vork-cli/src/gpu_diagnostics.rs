//! Linux ICD diagnostics and EGL retry for loaders without direct driver loading.
#[cfg(target_os = "linux")]
use std::io::Write as _;
#[cfg(not(target_os = "linux"))]
pub fn report() -> Option<String> {
    None
}

#[cfg(target_os = "linux")]
pub fn report() -> Option<String> {
    use std::{env, path::PathBuf};
    let files: Vec<PathBuf> = if let Some(value) =
        env::var_os("VK_DRIVER_FILES").or_else(|| env::var_os("VK_ICD_FILENAMES"))
    {
        env::split_paths(&value).collect()
    } else {
        default_manifests().collect()
    };
    let mut problems = Vec::new();
    for path in files {
        if let Some(problem) = inspect(&path) {
            problems.push(format!("Vulkan driver file {}: {problem}", path.display()));
        }
    }
    let _ = writeln!(std::io::stderr(), "If the GPU is visible (for example in nvidia-smi) but Vulkan sees only a software adapter, check the ICD driver file and its library, not just GPU passthrough. Run `VK_LOADER_DEBUG=error,warn vork setup` for loader diagnostics. See docs/REMOTE-GPU.md#vulkan-driver-discovery."
    );
    (!problems.is_empty()).then(|| problems.join("\n"))
}

#[cfg(target_os = "linux")]
fn default_manifests() -> impl Iterator<Item = std::path::PathBuf> {
    use std::{env, fs, path::PathBuf};
    let home = env::var_os("HOME").map(PathBuf::from);
    let mut roots = vec![PathBuf::from("/etc"), PathBuf::from("/usr/local/etc")];
    for (variable, default) in [
        ("XDG_CONFIG_DIRS", "/etc/xdg"),
        ("XDG_DATA_DIRS", "/usr/local/share:/usr/share"),
    ] {
        let dirs = env::var_os(variable).filter(|value| !value.is_empty());
        roots.extend(env::split_paths(&dirs.unwrap_or_else(|| default.into())));
    }
    for (variable, default) in [
        ("XDG_CONFIG_HOME", ".config"),
        ("XDG_DATA_HOME", ".local/share"),
    ] {
        let dir = env::var_os(variable).filter(|value| !value.is_empty());
        roots.extend(
            dir.map(PathBuf::from)
                .or_else(|| home.as_ref().map(|home| home.join(default))),
        );
    }
    roots
        .into_iter()
        .flat_map(|root| {
            fs::read_dir(root.join("vulkan/icd.d"))
                .into_iter()
                .flatten()
        })
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
}

#[cfg(target_os = "linux")]
fn manifest_library(path: &std::path::Path) -> Option<String> {
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    Some(
        manifest
            .get("ICD")?
            .get("library_path")?
            .as_str()?
            .to_owned(),
    )
}

#[cfg(target_os = "linux")]
fn glx_only_manifests(files: impl Iterator<Item = std::path::PathBuf>) -> Vec<std::path::PathBuf> {
    let mut glx = Vec::new();
    for file in files {
        let Some(library) = manifest_library(&file) else {
            continue;
        };
        let Some(name) = std::path::Path::new(&library)
            .file_name()
            .and_then(|name| name.to_str())
        else {
            continue;
        };
        if name == "libEGL_nvidia.so" || name.starts_with("libEGL_nvidia.so.") {
            return Vec::new();
        }
        if name == "libGLX_nvidia.so" || name.starts_with("libGLX_nvidia.so.") {
            glx.push(file);
        }
    }
    glx.sort();
    glx.dedup();
    glx
}

#[cfg(target_os = "linux")]
pub(crate) fn retry_with_egl() -> anyhow::Result<()> {
    use anyhow::Context;
    use std::{env, io::Write, os::unix::process::CommandExt, process::Command};
    let Some(journal) = env::var_os(crate::supervise::JOURNAL) else {
        return Ok(());
    };
    if vork_render::explicit_driver_selection()
        || ["DISPLAY", "WAYLAND_DISPLAY"]
            .iter()
            .any(|name| env::var_os(name).is_some_and(|value| !value.is_empty()))
    {
        return Ok(());
    }
    let files = glx_only_manifests(default_manifests());
    if files.is_empty() {
        return Ok(());
    }
    let Some(default_error) = vork_render::legacy_vulkan_failure() else {
        return Ok(());
    };

    let manifests = files
        .iter()
        .map(|file| file.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(std::io::stderr(), "Vulkan: default discovery with NVIDIA GLX ICD ({manifests}) failed: {default_error:#}. The loader lacks VK_LUNARG_direct_driver_loading. Retrying with libEGL_nvidia.so.0 through a temporary ICD manifest."
    );
    let retry = || -> anyhow::Result<()> {
        // The supervisor removes the journal after the worker exits. Exec keeps
        // its existing PID, pipes and deadline while the loader reads a fresh
        // process environment. The override also prevents another retry.
        let mut manifest = tempfile::Builder::new()
            .prefix("nvidia-egl-")
            .suffix(".json")
            .tempfile_in(journal)?;
        manifest.write_all(br#"{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.3.0"}}"#)?;
        let (_, path) = manifest.keep()?;
        Err(Command::new(env::current_exe()?)
            .args(env::args_os().skip(1))
            .env("VK_DRIVER_FILES", &path)
            .env("VK_ICD_FILENAMES", &path)
            .exec()
            .into())
    };
    retry()
        .context("NVIDIA EGL ICD retry failed")
        .context(vork_render::failure::FailureKind::Device)
}

#[cfg(target_os = "linux")]
fn inspect(path: &std::path::Path) -> Option<String> {
    let library = manifest_library(path)?;
    let mut resolved = std::path::PathBuf::from(&library);
    // Bare sonames use the dynamic linker's search path; relative paths containing
    // a slash are relative to the manifest, per the Vulkan loader contract.
    if resolved.is_relative() && library.contains('/') {
        resolved = path.parent()?.join(resolved);
    }
    probe_library(&resolved)
        .err()
        .map(|cause| format!("points at {library}, which cannot load as a Vulkan driver: {cause}"))
}

#[cfg(target_os = "linux")]
fn probe_library(path: &std::path::Path) -> Result<(), String> {
    use std::{
        ffi::{CStr, CString},
        os::unix::ffi::OsStrExt,
    };
    let name = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
    // SAFETY: paths and symbol names are NUL terminated. The handle stays open
    // while the Vulkan ABI function is called, and is closed on every path.
    unsafe {
        let handle = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if handle.is_null() {
            let error = libc::dlerror();
            return Err(if error.is_null() {
                "dlopen failed".into()
            } else {
                CStr::from_ptr(error).to_string_lossy().into_owned()
            });
        }
        let mut symbol = libc::dlsym(handle, c"vk_icdGetInstanceProcAddr".as_ptr());
        if symbol.is_null() {
            symbol = libc::dlsym(handle, c"vkGetInstanceProcAddr".as_ptr());
        }
        let result = if symbol.is_null() {
            Err("missing Vulkan instance entry point".into())
        } else {
            type GetProc = unsafe extern "system" fn(
                *mut libc::c_void,
                *const libc::c_char,
            ) -> *mut libc::c_void;
            let get_proc: GetProc = std::mem::transmute(symbol);
            if get_proc(std::ptr::null_mut(), c"vkCreateInstance".as_ptr()).is_null() {
                Err("driver does not expose vkCreateInstance (this can happen with libGLX_nvidia.so.0 in headless containers)".into())
            } else {
                Ok(())
            }
        };
        libc::dlclose(handle);
        result
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    #[test]
    fn glx_manifest_is_eligible_with_software_but_not_egl() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = |name, library| {
            let path = dir.path().join(name);
            std::fs::write(
                &path,
                serde_json::json!({"ICD": {"library_path": library}}).to_string(),
            )
            .unwrap();
            path
        };
        let glx = manifest("nvidia.json", "/usr/lib/libGLX_nvidia.so.620.70.10");
        let software = manifest("software.json", "libvulkan_software_fixture.so");
        let egl = manifest("egl.json", "libEGL_nvidia.so.0");
        assert_eq!(
            glx_only_manifests([glx.clone(), software.clone()].into_iter()),
            [glx.clone()]
        );
        assert!(glx_only_manifests([glx, software, egl].into_iter()).is_empty());
    }

    #[test]
    fn broken_manifest_names_file_library_and_loader_cause() {
        let dir = std::env::temp_dir().join(format!("vork-icd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("nvidia_icd.json");
        std::fs::write(&file, r#"{"ICD":{"library_path":"./missing-nvidia.so"}}"#).unwrap();
        let message = inspect(&file).unwrap();
        assert!(message.contains("./missing-nvidia.so"));
        assert!(message.contains("cannot load as a Vulkan driver"));
        assert!(message.contains(&dir.display().to_string()));
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn headless_driver_missing_create_instance_is_rejected() {
        let dir = std::env::temp_dir().join(format!("vork-headless-icd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("driver.c");
        let library = dir.join("driver.so");
        std::fs::write(
            &source,
            "void *vk_icdGetInstanceProcAddr(void *instance, const char *name) { return 0; }",
        )
        .unwrap();
        assert!(std::process::Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(&source)
            .arg("-o")
            .arg(&library)
            .status()
            .unwrap()
            .success());
        assert!(probe_library(&library)
            .unwrap_err()
            .contains("does not expose vkCreateInstance"));
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn non_vulkan_library_is_rejected() {
        assert!(probe_library(std::path::Path::new("libc.so.6"))
            .unwrap_err()
            .contains("missing Vulkan instance entry point"));
    }
}
