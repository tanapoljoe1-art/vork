//! Host memory headroom and working sets on the supported platforms.

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub rss: u64,
    pub peak: u64,
    pub available: u64,
    pub source: &'static str,
}

#[cfg(target_os = "linux")]
mod platform {
    use super::Sample;
    use std::fs;
    use std::io::ErrorKind;
    use std::path::{Path, PathBuf};

    #[derive(Clone, Copy)]
    pub(crate) enum Version {
        V1,
        V2,
    }

    impl Version {
        fn limit(self) -> &'static str {
            match self {
                Self::V1 => "memory.limit_in_bytes",
                Self::V2 => "memory.max",
            }
        }

        fn usage(self) -> &'static str {
            match self {
                Self::V1 => "memory.usage_in_bytes",
                Self::V2 => "memory.current",
            }
        }

        // Usage at a group counts its descendants. v2 memory.stat is already
        // hierarchical; v1 reports the subtree under the total_ keys.
        fn file_lru_keys(self) -> [&'static str; 4] {
            match self {
                Self::V1 => [
                    "total_inactive_file",
                    "total_active_file",
                    "total_dirty",
                    "total_writeback",
                ],
                Self::V2 => [
                    "inactive_file",
                    "active_file",
                    "file_dirty",
                    "file_writeback",
                ],
            }
        }
    }

    struct Cgroup {
        path: PathBuf,
        version: Version,
    }

    pub struct Monitor(Vec<Cgroup>);

    pub(super) fn kib(contents: &str, field: &str) -> Option<u64> {
        contents.lines().find_map(|line| {
            let mut fields = line.strip_prefix(field)?.split_whitespace();
            let value = fields.next()?.parse::<u64>().ok()?;
            (fields.next()? == "kB").then(|| value.saturating_mul(1024))
        })
    }

    fn peak_resident_bytes(status: &str) -> Option<u64> {
        kib(status, "VmHWM:").or_else(|| {
            // Some Linux procfs implementations omit VmHWM. getrusage reports
            // the same process high-water mark in KiB.
            let mut usage = std::mem::MaybeUninit::uninit();
            if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
                return None;
            }
            let kib = u64::try_from(unsafe { usage.assume_init() }.ru_maxrss).ok()?;
            (kib > 0).then_some(kib)?.checked_mul(1024)
        })
    }

    // mountinfo escapes spaces, tabs, newlines and backslashes with octal.
    fn mount_path(path: &str) -> PathBuf {
        PathBuf::from(
            path.replace("\\040", " ")
                .replace("\\011", "\t")
                .replace("\\012", "\n")
                .replace("\\134", "\\"),
        )
    }

    fn membership_path(member: &Path, root: &Path, mount: &Path) -> PathBuf {
        // A cgroup namespace can report membership relative to the mounted root.
        let relative = member
            .strip_prefix(root)
            .unwrap_or_else(|_| member.strip_prefix("/").unwrap_or(member));
        // A membership above the namespace root can appear as /../... .
        // Never follow that path out of the cgroup mount.
        if relative
            .components()
            .any(|part| part == std::path::Component::ParentDir)
        {
            mount.to_owned()
        } else {
            mount.join(relative)
        }
    }

    fn reclaimable_file_bytes(stat: &str, version: Version) -> Option<u64> {
        let [inactive, active, dirty, writeback] = version.file_lru_keys();
        let bytes = |key| {
            stat.lines().find_map(|line| {
                let value = line.strip_prefix(key)?.strip_prefix(' ')?;
                value.trim().parse::<u64>().ok()
            })
        };
        // The file LRUs used by MemAvailable exclude swap-backed shmem.
        // Allow for clean cache that can be reclaimed without waiting for I/O.
        Some(
            bytes(inactive)?
                .saturating_add(bytes(active)?)
                .saturating_sub(bytes(dirty).unwrap_or(0))
                .saturating_sub(bytes(writeback).unwrap_or(0)),
        )
    }

    impl Monitor {
        pub fn new() -> Option<Self> {
            let memberships = fs::read_to_string("/proc/self/cgroup").ok()?;
            let mounts = fs::read_to_string("/proc/self/mountinfo").ok()?;
            let mut groups = Vec::new();
            for (controllers, member) in memberships
                .lines()
                .filter_map(|line| line.split_once(':'))
                .filter_map(|(_, rest)| rest.split_once(':'))
            {
                let (kind, version) = if controllers.is_empty() {
                    ("cgroup2", Version::V2)
                } else if controllers.split(',').any(|name| name == "memory") {
                    ("cgroup", Version::V1)
                } else {
                    continue;
                };
                for (mount, fs) in mounts.lines().filter_map(|line| line.split_once(" - ")) {
                    let mut fs = fs.split_whitespace();
                    if fs.next()? != kind
                        || (kind == "cgroup" && !fs.nth(1)?.split(',').any(|name| name == "memory"))
                    {
                        continue;
                    }
                    let mut fields = mount.split_whitespace().skip(3);
                    let root = mount_path(fields.next()?);
                    let mount = mount_path(fields.next()?);
                    let leaf = membership_path(Path::new(member), &root, &mount);
                    for path in leaf.ancestors().take_while(|path| path.starts_with(&mount)) {
                        match fs::metadata(path.join(version.limit())) {
                            Ok(_) => groups.push(Cgroup {
                                path: path.to_owned(),
                                version,
                            }),
                            Err(error) if error.kind() == ErrorKind::NotFound => {}
                            Err(_) => return None,
                        }
                    }
                }
            }
            Some(Self(groups))
        }

        /// Groups read from fixture files in place of this process's cgroups.
        #[cfg(test)]
        pub(crate) fn fixture(groups: impl IntoIterator<Item = (PathBuf, Version)>) -> Self {
            Self(
                groups
                    .into_iter()
                    .map(|(path, version)| Cgroup { path, version })
                    .collect(),
            )
        }

        /// Headroom under the tightest cgroup limit: the limit less usage,
        /// crediting clean file cache the kernel can reclaim in that subtree.
        pub(crate) fn cgroup_available(&self) -> Option<u64> {
            let mut cgroup = u64::MAX;
            for group in &self.0 {
                let limit = fs::read_to_string(group.path.join(group.version.limit())).ok()?;
                if limit.trim() == "max" {
                    continue;
                }
                let limit = limit.trim().parse::<u64>().ok()?;
                // v1 uses kernel LONG_MAX rounded down to a page as unlimited.
                if limit >= 1 << 62 {
                    continue;
                }
                let used = fs::read_to_string(group.path.join(group.version.usage())).ok()?;
                let used = used.trim().parse::<u64>().ok()?;
                let reclaimable = fs::read_to_string(group.path.join("memory.stat"))
                    .ok()
                    .and_then(|stat| reclaimable_file_bytes(&stat, group.version))
                    .unwrap_or(0);
                cgroup = cgroup.min(limit.saturating_sub(used.saturating_sub(reclaimable)));
            }
            Some(cgroup)
        }

        pub fn sample(&self) -> Option<Sample> {
            let cgroup = self.cgroup_available()?;
            let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
            let physical = kib(&meminfo, "MemAvailable:")?;
            let status = fs::read_to_string("/proc/self/status").ok()?;
            // An address-space ceiling constrains future allocations even when
            // physical memory and the enclosing cgroup have spare capacity.
            let mut limit = std::mem::MaybeUninit::uninit();
            let address_space = if unsafe { libc::getrlimit(libc::RLIMIT_AS, limit.as_mut_ptr()) } == 0 {
                let limit = unsafe { limit.assume_init() }.rlim_cur;
                if limit == libc::RLIM_INFINITY { u64::MAX }
                else { limit.saturating_sub(kib(&status, "VmSize:")?) }
            } else { u64::MAX };
            Some(Sample {
                rss: kib(&status, "VmRSS:")?,
                peak: peak_resident_bytes(&status)?,
                available: physical.min(cgroup).min(address_space),
                source: if address_space < physical.min(cgroup) {
                    "RLIMIT_AS"
                } else if cgroup <= physical {
                    "cgroup"
                } else {
                    "MemAvailable"
                },
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn address_space_limit_bounds_host_admission() {
            const CHILD: &str = "VORK_ADDRESS_SPACE_LIMIT_TEST";
            if std::env::var_os(CHILD).is_none() {
                let child = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "host_memory::platform::tests::address_space_limit_bounds_host_admission"])
                    .env(CHILD, "1").status().unwrap();
                assert!(child.success());
                return;
            }
            let monitor = Monitor::new().unwrap();
            let status = fs::read_to_string("/proc/self/status").unwrap();
            let vm = kib(&status, "VmSize:").unwrap();
            let remaining = 16 << 20;
            let mut limits = std::mem::MaybeUninit::uninit();
            assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_AS, limits.as_mut_ptr()) }, 0);
            let mut limits = unsafe { limits.assume_init() };
            limits.rlim_cur = limits.rlim_cur.min(vm + remaining);
            assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_AS, &limits) }, 0);
            assert!(monitor.sample().unwrap().available <= remaining);
        }

        #[test]
        fn cgroup_headroom_includes_clean_file_cache_at_each_limit() {
            const MIB: u64 = 1024 * 1024;
            let parent = std::env::temp_dir().join(format!("vork-cgroup-{}", std::process::id()));
            let leaf = parent.join("job");
            fs::create_dir_all(&leaf).unwrap();
            let write = |path: &Path, file, mib| {
                fs::write(path.join(file), format!("{}\n", mib * MIB)).unwrap();
            };
            write(&leaf, "memory.max", 4096);
            write(&leaf, "memory.current", 3968);
            fs::write(
                leaf.join("memory.stat"),
                format!("shmem {}\nactive_file {}\nfile_dirty {}\ninactive_file {}\nfile_writeback {}\n",
                    512 * MIB, 256 * MIB, 128 * MIB, 1024 * MIB, 64 * MIB),
            ).unwrap();
            let group = |path| Cgroup {
                path,
                version: Version::V2,
            };
            let mut monitor = Monitor(vec![group(leaf)]);
            let leaf_available = monitor.cgroup_available();

            write(&parent, "memory.max", 8192);
            write(&parent, "memory.current", 8128);
            fs::write(
                parent.join("memory.stat"),
                format!(
                    "inactive_file {}\nactive_file 0\nfile_dirty {}\nfile_writeback 0\n",
                    1024 * MIB,
                    1024 * MIB
                ),
            )
            .unwrap();
            monitor.0.push(group(parent.clone()));
            let ancestor_available = monitor.cgroup_available();
            fs::remove_file(parent.join("memory.stat")).unwrap();
            let missing_stat_available = monitor.cgroup_available();
            fs::remove_dir_all(parent).unwrap();

            assert_eq!(leaf_available, Some(1216 * MIB));
            assert_eq!(ancestor_available, Some(64 * MIB));
            assert_eq!(missing_stat_available, Some(64 * MIB));
        }

        #[test]
        fn peak_rss_is_available_with_or_without_proc_high_water() {
            assert_eq!(peak_resident_bytes("VmHWM: 123 kB"), Some(123 * 1024));
            assert!(peak_resident_bytes("VmRSS: 42 kB").is_some_and(|bytes| bytes > 0));
        }

        #[test]
        fn resolves_mount_roots_and_namespace_membership() {
            let mount = Path::new("/sys/fs/cgroup");
            let root = Path::new("/host/container");
            assert_eq!(
                membership_path(Path::new("/host/container/job"), root, mount),
                mount.join("job")
            );
            assert_eq!(
                membership_path(Path::new("/job"), root, mount),
                mount.join("job")
            );
            assert_eq!(membership_path(Path::new("/../host"), root, mount), mount);
            assert_eq!(mount_path(r"/a\040b\134c"), Path::new(r"/a b\c"));
        }
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use super::Sample;

    pub struct Monitor;

    impl Monitor {
        pub fn new() -> Option<Self> {
            Some(Self)
        }

        pub fn sample(&self) -> Option<Sample> {
            let (rss, peak) = super::macos_resident_sizes()?;
            let (stats, page_size) = super::macos_vm_stats()?;
            Some(Sample {
                rss,
                peak,
                available: super::macos_available_bytes(
                    stats.free_count,
                    stats.inactive_count,
                    stats.purgeable_count,
                    page_size,
                )?,
                source: "Mach free (including speculative), inactive and purgeable pages",
            })
        }
    }
}

#[cfg(target_os = "macos")]
pub fn macos_resident_sizes() -> Option<(u64, u64)> {
    // SAFETY: task_info writes into a correctly sized Mach info struct.
    unsafe {
        let mut info: libc::mach_task_basic_info = std::mem::zeroed();
        let mut count = libc::MACH_TASK_BASIC_INFO_COUNT;
        if libc::task_info(
            libc::mach_task_self(),
            libc::MACH_TASK_BASIC_INFO,
            &mut info as *mut _ as *mut libc::integer_t,
            &mut count,
        ) != libc::KERN_SUCCESS
        {
            return None;
        }
        Some((info.resident_size, info.resident_size_max))
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use super::Sample;
    use std::mem::size_of;
    use windows_sys::Win32::System::{
        JobObjects::{
            JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOBOBJECT_LIMIT_VIOLATION_INFORMATION,
            JobObjectExtendedLimitInformation, JobObjectLimitViolationInformation,
            QueryInformationJobObject,
        },
        ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX},
        SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX},
        Threading::GetCurrentProcess,
    };

    pub struct Monitor;

    fn job_available(private_usage: u64) -> u64 {
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        // SAFETY: passing a null job handle queries the current process's job
        // object (if any) into an initialized output buffer of matching size.
        let ok = unsafe {
            QueryInformationJobObject(
                std::ptr::null_mut(),
                JobObjectExtendedLimitInformation,
                (&mut limits as *mut JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            return u64::MAX;
        }
        let flags = limits.BasicLimitInformation.LimitFlags;
        let mut available = u64::MAX;
        if flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY != 0 && limits.ProcessMemoryLimit > 0 {
            available = available.min((limits.ProcessMemoryLimit as u64).saturating_sub(private_usage));
        }
        if flags & JOB_OBJECT_LIMIT_JOB_MEMORY != 0 && limits.JobMemoryLimit > 0 {
            let mut usage = JOBOBJECT_LIMIT_VIOLATION_INFORMATION::default();
            // SAFETY: passing a null job handle queries the current process's job
            // object into an initialized output buffer of matching size.
            // JobMemory holds the kernel's current aggregate commit across the job.
            let ok = unsafe {
                QueryInformationJobObject(
                    std::ptr::null_mut(),
                    JobObjectLimitViolationInformation,
                    (&mut usage as *mut JOBOBJECT_LIMIT_VIOLATION_INFORMATION).cast(),
                    size_of::<JOBOBJECT_LIMIT_VIOLATION_INFORMATION>() as u32,
                    std::ptr::null_mut(),
                )
            };
            let job_usage = if ok != 0 {
                usage.JobMemory.max(private_usage)
            } else {
                // Fall back to the job's high-water mark so an unreadable
                // aggregate counter never overstates headroom.
                (limits.PeakJobMemoryUsed as u64).max(private_usage)
            };
            available = available.min((limits.JobMemoryLimit as u64).saturating_sub(job_usage));
        }
        available
    }

    impl Monitor {
        pub fn new() -> Option<Self> {
            Some(Self)
        }

        pub fn sample(&self) -> Option<Sample> {
            let mut rss = PROCESS_MEMORY_COUNTERS_EX {
                cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
                ..Default::default()
            };
            let mut system = MEMORYSTATUSEX {
                dwLength: size_of::<MEMORYSTATUSEX>() as u32,
                ..Default::default()
            };
            // SAFETY: the pseudo-handle and initialized output buffers are valid.
            // K32GetProcessMemoryInfo accepts PROCESS_MEMORY_COUNTERS_EX via its cb field.
            unsafe {
                if K32GetProcessMemoryInfo(
                    GetCurrentProcess(),
                    (&mut rss as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
                    size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
                ) == 0
                    || GlobalMemoryStatusEx(&mut system) == 0
                {
                    return None;
                }
            }
            let system_available = system.ullAvailPhys.min(system.ullAvailPageFile);
            let job = job_available(rss.PrivateUsage as u64);
            Some(Sample {
                rss: rss.WorkingSetSize as u64,
                peak: rss.PeakWorkingSetSize as u64,
                available: system_available.min(job),
                source: if job < system_available {
                    "Windows job memory limit"
                } else {
                    "Windows physical and commit availability"
                },
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use windows_sys::Win32::{
            Foundation::CloseHandle,
            System::JobObjects::{
                AssignProcessToJobObject, CreateJobObjectW, SetInformationJobObject,
            },
        };

        #[test]
        fn job_object_memory_limit_bounds_host_admission() {
            const CHILD: &str = "VORK_JOB_MEMORY_LIMIT_TEST";
            if std::env::var_os(CHILD).is_none() {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "host_memory::platform::tests::job_object_memory_limit_bounds_host_admission",
                    ])
                    .env(CHILD, "1")
                    .status()
                    .unwrap();
                assert!(status.success());
                return;
            }
            let mut rss = PROCESS_MEMORY_COUNTERS_EX {
                cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
                ..Default::default()
            };
            unsafe {
                assert_ne!(
                    K32GetProcessMemoryInfo(
                        GetCurrentProcess(),
                        (&mut rss as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
                        size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
                    ),
                    0
                );
            }
            let remaining = 64usize << 20;
            let limit = rss.PrivateUsage.saturating_add(remaining);
            let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            assert!(!job.is_null());
            let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            info.ProcessMemoryLimit = limit;
            unsafe {
                assert_ne!(
                    SetInformationJobObject(
                        job,
                        JobObjectExtendedLimitInformation,
                        (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                        size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    ),
                    0
                );
                assert_ne!(AssignProcessToJobObject(job, GetCurrentProcess()), 0);
            }
            let sample = Monitor::new().unwrap().sample().unwrap();
            unsafe { CloseHandle(job) };
            assert!(
                sample.available <= remaining as u64,
                "expected job memory limit <= {remaining}, got {}",
                sample.available
            );
            assert_eq!(sample.source, "Windows job memory limit");
        }

        #[test]
        fn shared_job_headroom_tracks_sibling_commit() {
            use std::io::{BufRead, BufReader, Read, Write};
            use std::process::{Command, Stdio};

            const ROLE: &str = "VORK_SHARED_JOB_MEMORY_TEST";
            const HELD: usize = 64 << 20;
            const PROCESS_ROOM: usize = 128 << 20;
            const JOB_ROOM: usize = 256 << 20;
            let mut command = Command::new(std::env::current_exe().unwrap());
            command.args([
                "--exact",
                "host_memory::platform::tests::shared_job_headroom_tracks_sibling_commit",
                "--nocapture",
            ]);
            match std::env::var(ROLE).as_deref() {
                Ok("holder") => {
                    let allocation = vec![1u8; HELD];
                    println!("allocation ready");
                    let _ = std::io::stdin().read_exact(&mut [0]);
                    std::hint::black_box(allocation);
                    return;
                }
                Ok("monitor") => {}
                _ => {
                    assert!(command.env(ROLE, "monitor").status().unwrap().success());
                    return;
                }
            }

            let mut rss = PROCESS_MEMORY_COUNTERS_EX {
                cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
                ..Default::default()
            };
            unsafe {
                assert_ne!(
                    K32GetProcessMemoryInfo(
                        GetCurrentProcess(),
                        (&mut rss as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
                        size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
                    ),
                    0
                );
            }
            let base_private = rss.PrivateUsage;
            let process_limit = base_private.saturating_add(PROCESS_ROOM);
            let job_limit = base_private
                .saturating_mul(2)
                .saturating_add(JOB_ROOM);

            let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            assert!(!job.is_null());
            let set_limits = |flags, proc_cap, job_cap| {
                let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
                info.BasicLimitInformation.LimitFlags = flags;
                info.ProcessMemoryLimit = proc_cap;
                info.JobMemoryLimit = job_cap;
                unsafe {
                    assert_ne!(
                        SetInformationJobObject(
                            job,
                            JobObjectExtendedLimitInformation,
                            (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                        ),
                        0
                    );
                }
            };
            set_limits(JOB_OBJECT_LIMIT_JOB_MEMORY, 0, job_limit);
            unsafe {
                assert_ne!(AssignProcessToJobObject(job, GetCurrentProcess()), 0);
            }

            let monitor = Monitor::new().unwrap();
            let before = monitor.sample().unwrap();
            let mut holder = command
                .env(ROLE, "holder")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let mut stdout = BufReader::new(holder.stdout.take().unwrap());
            assert!(
                (&mut stdout)
                    .lines()
                    .any(|line| line.unwrap() == "allocation ready")
            );
            let held = monitor.sample().unwrap();

            // Adding a tighter per-process limit while the sibling holds HELD
            // must subtract only this process's private commit from ProcessMemoryLimit.
            set_limits(
                JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY,
                process_limit,
                job_limit,
            );
            let process_capped = monitor.sample().unwrap();
            set_limits(JOB_OBJECT_LIMIT_JOB_MEMORY, 0, job_limit);

            holder.stdin.take().unwrap().write_all(b"x").unwrap();
            assert!(holder.wait().unwrap().success());
            let released = monitor.sample().unwrap();
            unsafe { CloseHandle(job) };

            assert_eq!(before.source, "Windows job memory limit");
            assert_eq!(held.source, "Windows job memory limit");
            assert_eq!(process_capped.source, "Windows job memory limit");
            assert_eq!(released.source, "Windows job memory limit");
            assert!(
                before.available >= held.available + HELD as u64,
                "before {before:?}, held {held:?}"
            );
            assert!(
                process_capped.available <= process_limit as u64
                    && process_capped.available < held.available
                    && process_capped.available > (PROCESS_ROOM - HELD) as u64,
                "process_capped {process_capped:?}, held {held:?}"
            );
            assert!(
                released.available >= held.available + HELD as u64,
                "held {held:?}, released {released:?}"
            );
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
mod platform {
    use super::Sample;
    pub struct Monitor;
    impl Monitor {
        pub fn new() -> Option<Self> {
            None
        }
        pub fn sample(&self) -> Option<Sample> {
            None
        }
    }
}

pub use platform::Monitor;
#[cfg(all(test, target_os = "linux"))]
pub(crate) use platform::Version;

#[cfg(any(target_os = "macos", test))]
fn macos_available_bytes(free: u32, inactive: u32, purgeable: u32, page_size: u64) -> Option<u64> {
    // XNU reports speculative pages in free_count as well as separately.
    (u64::from(free) + u64::from(inactive) + u64::from(purgeable)).checked_mul(page_size)
}

#[cfg(target_os = "macos")]
pub fn unified_free() -> Option<u64> {
    // XNU's free_count already includes speculative pages (osfmk/kern/host.c).
    // Purgeable pages can be discarded without application paging. Inactive
    // application pages and swap are not capacity for replication.
    let (stats, page_size) = macos_vm_stats()?;
    (u64::from(stats.free_count) + u64::from(stats.purgeable_count)).checked_mul(page_size)
}

#[cfg(target_os = "macos")]
fn macos_vm_stats() -> Option<(libc::vm_statistics64, u64)> {
    // SAFETY: host_statistics64 writes into a correctly sized Mach info struct.
    unsafe {
        // One process-lifetime send right; repeated probes must not leak ports.
        static HOST: std::sync::OnceLock<libc::mach_port_t> = std::sync::OnceLock::new();
        let host = *HOST.get_or_init(|| libc::mach_host_self());
        let mut stats: libc::vm_statistics64 = std::mem::zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        let status = libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            &mut stats as *mut _ as *mut libc::integer_t,
            &mut count,
        );
        let page_size = libc::sysconf(libc::_SC_PAGESIZE);
        if status != libc::KERN_SUCCESS || page_size <= 0 {
            return None;
        }
        Some((stats, page_size as u64))
    }
}

#[cfg(test)]
#[test]
fn macos_headroom_includes_inactive_pages_when_free_pages_are_low() {
    let page_size = 16 * 1024;
    let free = 200;
    let speculative = 100;
    let purgeable = 200;
    let inactive = 196_608;
    assert_eq!(
        (free + speculative + purgeable) as u64 * page_size,
        8_192_000
    );
    assert_eq!(
        macos_available_bytes(free + speculative, inactive, purgeable, page_size),
        Some(3 * 1024 * 1024 * 1024 + 8_192_000)
    );
}

#[cfg(target_os = "linux")]
pub(crate) fn child_rss(pid: u32) -> Option<u64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    platform::kib(&status, "VmRSS:")
}

#[cfg(target_os = "linux")]
pub(crate) fn child_peak_rss(pid: u32) -> Option<u64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    platform::kib(&status, "VmHWM:").or_else(|| platform::kib(&status, "VmRSS:"))
}

#[cfg(target_os = "macos")]
pub(crate) fn child_rss(pid: u32) -> Option<u64> {
    use std::mem::{MaybeUninit, size_of};
    let mut info = MaybeUninit::<libc::proc_taskinfo>::uninit();
    // SAFETY: proc_pidinfo writes at most the specified size into this buffer.
    unsafe {
        let bytes = libc::proc_pidinfo(
            pid as i32,
            libc::PROC_PIDTASKINFO,
            0,
            info.as_mut_ptr().cast(),
            size_of::<libc::proc_taskinfo>() as i32,
        );
        (bytes as usize == size_of::<libc::proc_taskinfo>())
            .then(|| info.assume_init().pti_resident_size)
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn child_peak_rss(pid: u32) -> Option<u64> {
    use std::mem::MaybeUninit;
    let mut usage = MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: proc_pid_rusage writes at most rusage_info_v4 for RUSAGE_INFO_V4.
    let peak = unsafe {
        let status = libc::proc_pid_rusage(
            pid as i32,
            libc::RUSAGE_INFO_V4,
            usage.as_mut_ptr().cast(),
        );
        (status == 0)
            .then(|| usage.assume_init().ri_lifetime_max_phys_footprint)
            .filter(|&bytes| bytes > 0)
    };
    peak.or_else(|| child_rss(pid))
}

#[cfg(target_os = "windows")]
fn windows_child_memory(pid: u32) -> Option<(u64, u64)> {
    use std::mem::size_of;
    use windows_sys::Win32::{
        Foundation::CloseHandle,
        System::{
            ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
            Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION},
        },
    };
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: the process handle stays open through the query of the sized buffer.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return None;
        }
        let ok = K32GetProcessMemoryInfo(handle, &mut counters, counters.cb);
        CloseHandle(handle);
        (ok != 0).then_some((
            counters.WorkingSetSize as u64,
            counters.PeakWorkingSetSize as u64,
        ))
    }
}

#[cfg(target_os = "windows")]
pub(crate) fn child_rss(pid: u32) -> Option<u64> {
    windows_child_memory(pid).map(|(current, _)| current)
}

#[cfg(target_os = "windows")]
pub(crate) fn child_peak_rss(pid: u32) -> Option<u64> {
    windows_child_memory(pid).map(|(current, peak)| peak.max(current))
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
pub(crate) fn child_rss(_pid: u32) -> Option<u64> {
    None
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
pub(crate) fn child_peak_rss(_pid: u32) -> Option<u64> {
    None
}
