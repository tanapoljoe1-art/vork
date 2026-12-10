fn check_reservation(label: &'static str, size: u64) -> Result<()> {
    crate::gpu_memory::trace_buffer(label);
    if TRACK_PREFERRED.get() {
        let ordinal = PREFERRED_ORDINAL.get() + 1;
        PREFERRED_ORDINAL.set(ordinal);
        ensure!(
            FAIL_PREFERRED.get() != Some(ordinal),
            AllocationRefused {
                role: label.into(),
                size
            }
        );
    }
    if matches!(
        label,
        "grown simulation columns" | "previous simulation columns"
    ) {
        GROW_ALLOCATIONS.with(|count| count.set(count.get() + 1));
    }
    if GROW_ALLOCATION_CAP
        .get()
        .is_some_and(|(capped, _)| capped == label)
    {
        GROW_ROLE_ATTEMPTS.with_borrow_mut(|sizes| sizes.push(size));
    }
    ensure!(
        !GROW_ALLOCATION_CAP
            .get()
            .is_some_and(|(capped, cap)| label == capped && size > cap),
        AllocationRefused {
            role: label.into(),
            size
        }
    );
    Ok(())
}

thread_local! {
    pub(super) static DEMAND_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static ASSERT_NO_ATTEMPT_ALLOCATIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TRACK_PREFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static FAIL_PREFERRED: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    pub(super) static PREFERRED_ORDINAL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static RELOCATED_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(super) static GROW_ALLOCATIONS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    pub(super) static GROW_PIPELINE_REBUILDS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    pub(super) static GROW_ROLE_ATTEMPTS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    pub(super) static GROW_ALLOCATION_CAP: std::cell::Cell<Option<(&'static str, u64)>> = const { std::cell::Cell::new(None) };
    /// Stand in for a preferred layout too hard to settle in the backtracking budget.
    pub(super) static EXHAUST_PREFERRED_PLANNING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct PreferredProbe;

impl PreferredProbe {
    fn enter(preferred: bool) -> Self {
        TRACK_PREFERRED.set(preferred);
        if preferred {
            PREFERRED_ORDINAL.set(0);
        }
        Self
    }
}

impl Drop for PreferredProbe {
    fn drop(&mut self) {
        TRACK_PREFERRED.set(false);
    }
}
