//! Host-memory admission policy for shader compilers.

use std::time::Duration;

pub const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Keep one eighth of observed host headroom in reserve, within these bounds.
pub fn host_memory_reserve(available: u64) -> u64 {
    (available / 8).clamp(256 * MIB, 2 * GIB)
}

pub const MAX_BACKGROUND_PATH_WORKERS: usize = 4;
pub const PATH_DRIVER_WORKING_SET: u64 = 6 * GIB;
pub const IDLE_COMPILER_RSS_LIMIT: u64 = 512 * MIB;
pub const MEMORY_POLL_INTERVAL: Duration = Duration::from_millis(50);
pub const DRIVER_TRIM_AVAILABLE_THRESHOLD: u64 = 4 * GIB;
pub const DRIVER_TRIM_FREE_THRESHOLD: usize = (512 * MIB) as usize;
pub const DRIVER_TRIM_MIN_DURATION: Duration = Duration::from_millis(50);

pub const SLANG_DEFAULT_WORKING_SET: u64 = 512 * MIB;
pub const SLANG_REFRACTIVE_WORKING_SET: u64 = 18 * GIB;
pub const SLANG_SECONDARY_WORKING_SET: u64 = 6 * GIB;
pub const OPTIMIZER_WORKING_SET: u64 = 2 * GIB;

pub const DRIVER_DEFAULT_WORKING_SET: u64 = 512 * MIB;
pub const DRIVER_RASTER_BYTES_PER_CODE_BYTE: u64 = 4 * 1024;
pub const DRIVER_CAMERA_WORKING_SET: u64 = 16 * GIB;
pub const DRIVER_SECONDARY_WORKING_SET: u64 = 6 * GIB;
pub const DRIVER_PATH_BYTES_PER_CODE_BYTE: u64 = 3072;
pub const DRIVER_PATH_MAX_WORKING_SET: u64 = 9 * GIB;
pub const DRIVER_CONTROL_WORKING_SET: u64 = 4 * GIB;
