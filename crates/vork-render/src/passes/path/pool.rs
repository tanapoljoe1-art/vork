//! Word offsets in the staged path state binding. The shader keeps the
//! per-region counts and scatter offsets between the slot columns.
pub(super) struct StateLayout {
    pub planes: u64,
    pub buckets: u32,
    pub header_words: u64,
}

impl StateLayout {
    pub fn region_size(&self) -> u32 {
        super::layout::REGION_BUCKET_MIN_SIZE.max(super::layout::REGION_TABLES * self.buckets)
    }

    pub fn region_count(&self, slots: u32) -> u32 {
        slots.div_ceil(self.region_size())
    }

    pub fn header_offset(&self, slots: u32) -> u64 {
        let region_words =
            u64::from(super::layout::REGION_TABLES) * u64::from(self.buckets);
        u64::from(super::layout::FIXED_HEADER_WORDS)
            + u64::from(slots) * self.planes
            + u64::from(self.region_count(slots)) * region_words
    }

    pub fn output_start(&self, slots: u32) -> u64 {
        self.header_offset(slots) + self.header_words
    }

    // One sample publishes directly to film. Only multi-sample batches
    // allocate deferred outputs, with the shader's per-pixel channel stride.
    #[cfg(test)]
    pub fn batch_size(&self, slots: u32, pixels: u64, stride: u64, budget: u64, limit: u32) -> u32 {
        let available = budget - self.output_start(slots);
        (available / pixels / stride)
            .min(u64::from(slots) / pixels)
            .min(u64::from(limit))
            .max(1) as u32
    }

    pub fn capacity(&self, limit: u32, budget: u64) -> u32 {
        capacity_while(limit, |slots| self.output_start(slots) <= budget)
    }
}

pub(super) fn capacity_while(limit: u32, fits: impl Fn(u32) -> bool) -> u32 {
    if fits(limit) {
        return limit;
    }
    let mut low = 0;
    let mut high = limit;
    while low < high {
        let slots = low + (high - low).div_ceil(2);
        if fits(slots) {
            low = slots;
        } else {
            high = slots - 1;
        }
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_sample_publishes_directly_and_batches_need_all_outputs() {
        let layout = StateLayout {
            planes: 320,
            buckets: 37,
            header_words: 780,
        };
        let start = layout.output_start(4097);
        for stride in [4, 5, 12, 13] {
            let sample = 32 * stride;
            assert_eq!(layout.batch_size(4097, 32, stride, start, 16), 1);
            assert_eq!(
                layout.batch_size(4097, 32, stride, start + 2 * sample - 1, 16),
                1
            );
            assert_eq!(
                layout.batch_size(4097, 32, stride, start + 2 * sample, 16),
                2
            );
            assert_eq!(
                layout.batch_size(4097, 32, stride, start + 128 * sample, 16),
                16
            );
        }
    }

    #[test]
    fn admits_the_largest_complete_layout() {
        for slots in [1u32, 4095, 4096, 4097, 1 << 20] {
            for buckets in [1, 37, 1024, 2048, 2049] {
                for (planes, round_words, phases) in
                    [(320, 60, 1), (363, 60, 2), (385, 66, 1), (545, 66, 2)]
                {
                    let layout = StateLayout {
                        planes,
                        buckets,
                        header_words: (12 * phases + 1) * round_words,
                    };
                    let regions = slots.div_ceil(4096u32.max(3 * buckets));
                    let end = 48
                        + planes * u64::from(slots)
                        + u64::from(regions) * u64::from(buckets) * 3
                        + layout.header_words;
                    assert_eq!(layout.output_start(slots), end);
                    for budget in [end - 1, end, end + 1, u64::from(slots) * 360] {
                        let admitted = layout.capacity(slots, budget);
                        assert!(admitted == 0 || layout.output_start(admitted) <= budget);
                        assert!(admitted == slots || layout.output_start(admitted + 1) > budget);
                    }
                }
            }
        }
    }
}
