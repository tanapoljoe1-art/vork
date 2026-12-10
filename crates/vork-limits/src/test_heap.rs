//! Thread-local Rust heap accounting for unit tests.
//!
//! Each test crate installs [`Counting`] as its `#[cfg(test)] #[global_allocator]`
//! so production binaries keep the system allocator without per-allocation overhead.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn add(bytes: isize) {
    let _ = LIVE.try_with(|live| {
        let next = live.get().saturating_add(bytes);
        live.set(next);
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(next)));
    });
}

struct Tracked<A>(A);

unsafe impl<A: GlobalAlloc> GlobalAlloc for Tracked<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { self.0.alloc(layout) };
        if !pointer.is_null() {
            add(layout.size() as isize);
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { self.0.alloc_zeroed(layout) };
        if !pointer.is_null() {
            add(layout.size() as isize);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { self.0.dealloc(pointer, layout) };
        add(-(layout.size() as isize));
    }

    /// Live bytes change by the delta, and only when the reallocation succeeds:
    /// charging the whole new block before releasing the old one would overstate
    /// the peak by the old size.
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let moved = unsafe { self.0.realloc(pointer, layout, size) };
        if !moved.is_null() {
            add(size as isize - layout.size() as isize);
        }
        moved
    }
}

/// Forwarding `System` allocator that counts live and peak bytes per thread.
pub struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { Tracked(System).alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        unsafe { Tracked(System).alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { Tracked(System).dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        unsafe { Tracked(System).realloc(pointer, layout, size) }
    }
}

/// Net bytes allocated and not yet freed on the current thread.
pub fn live() -> isize {
    LIVE.with(Cell::get)
}

/// Highest [`live`] watermark since the previous call, resetting the peak to now.
pub fn take_peak() -> isize {
    PEAK.with(|peak| peak.replace(live()))
}

/// Run `f` and return its result and the most Rust heap this thread held above
/// what it held before. Allocations on other threads or by native code are not
/// seen, so `f` must do its work on this thread in Rust.
pub fn peak<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let start = live();
    PEAK.with(|peak| peak.set(start));
    let value = f();
    let high = PEAK.with(Cell::get);
    (value, high.saturating_sub(start).max(0) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[global_allocator]
    static COUNTING: Counting = Counting;

    struct AlwaysFail;

    unsafe impl GlobalAlloc for AlwaysFail {
        unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
            ptr::null_mut()
        }
        unsafe fn alloc_zeroed(&self, _layout: Layout) -> *mut u8 {
            ptr::null_mut()
        }
        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
        unsafe fn realloc(&self, _ptr: *mut u8, _layout: Layout, _size: usize) -> *mut u8 {
            ptr::null_mut()
        }
    }

    #[test]
    fn tracks_alloc_alloc_zeroed_dealloc_and_take_peak() {
        let start = live();
        take_peak();

        let layout = Layout::from_size_align(4096, 8).unwrap();
        let ((), seen_peak) = peak(|| unsafe {
            let a = COUNTING.alloc(layout);
            assert!(!a.is_null());
            assert_eq!(live() - start, 4096);

            let b = COUNTING.alloc_zeroed(layout);
            assert!(!b.is_null());
            assert_eq!(live() - start, 8192);

            COUNTING.dealloc(a, layout);
            assert_eq!(live() - start, 4096);
            COUNTING.dealloc(b, layout);
            assert_eq!(live(), start);
        });
        assert_eq!(seen_peak, 8192);
        assert_eq!(take_peak() - start, 8192);
        assert_eq!(take_peak(), start);
    }

    #[test]
    fn realloc_uses_delta_accounting_for_grow_and_shrink() {
        let start = live();
        let initial = Layout::from_size_align(64 * 1024, 8).unwrap();
        let ptr = unsafe { COUNTING.alloc(initial) };
        assert!(!ptr.is_null());
        assert_eq!(live() - start, 64 * 1024);

        let (ptr, grow_peak) = peak(|| unsafe { COUNTING.realloc(ptr, initial, 96 * 1024) });
        assert!(!ptr.is_null());
        assert_eq!(grow_peak, 32 * 1024);
        assert_eq!(live() - start, 96 * 1024);

        let grown = Layout::from_size_align(96 * 1024, 8).unwrap();
        let (ptr, shrink_peak) = peak(|| unsafe { COUNTING.realloc(ptr, grown, 16 * 1024) });
        assert!(!ptr.is_null());
        assert_eq!(shrink_peak, 0);
        assert_eq!(live() - start, 16 * 1024);

        let shrunk = Layout::from_size_align(16 * 1024, 8).unwrap();
        unsafe { COUNTING.dealloc(ptr, shrunk) };
        assert_eq!(live(), start);
    }

    #[test]
    fn failed_allocations_do_not_charge_live_or_peak() {
        let failing = Tracked(AlwaysFail);
        let layout = Layout::from_size_align(4096, 8).unwrap();
        let start = live();
        take_peak();

        let ((), failed_peak) = peak(|| unsafe {
            assert!(failing.alloc(layout).is_null());
            assert!(failing.alloc_zeroed(layout).is_null());
            assert!(failing.realloc(ptr::NonNull::dangling().as_ptr(), layout, 8192).is_null());
        });
        assert_eq!(failed_peak, 0);
        assert_eq!(live(), start);
        assert_eq!(take_peak(), start);
    }

    #[test]
    fn peak_is_zero_when_only_freeing() {
        let held = vec![1u8; 16 * 1024];
        let before = live();
        let ((), seen_peak) = peak(|| drop(held));
        assert_eq!(seen_peak, 0);
        assert!(live() < before);
    }
}
