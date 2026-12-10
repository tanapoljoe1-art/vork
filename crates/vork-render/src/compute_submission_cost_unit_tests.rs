mod tests {
    use super::*;

    #[test]
    fn missing_feedback_keeps_every_repetition_isolated() {
        let mut batch = SubmissionCost::default();
        for _ in 0..64 {
            assert!(batch.admit(0, None));
            assert!(!batch.admit(0, None));
            assert!(!batch.admit(1, Some(KindEstimate::calibrated(0.01))));
            batch.clear();
        }
    }

    #[test]
    fn mixed_prefix_uses_total_and_only_homogeneous_evidence_lowers_estimates() {
        let mut batch = SubmissionCost::default();
        let mut units = vec![
            Some(KindEstimate::calibrated(40.)),
            Some(KindEstimate::calibrated(11.)),
        ];
        for kind in [0, 1, 1] {
            assert!(batch.admit(kind, units[kind]));
        }
        assert!(!batch.admit(1, units[1]));
        batch.retire(&mut units, Some(31.));
        assert_eq!(units.iter().map(|e| e.map(|v| v.unit_ms)).collect::<Vec<_>>(), [Some(40.), Some(11.)]);
        batch.retire(&mut units, Some(82.));
        assert_eq!(units.iter().map(|e| e.map(|v| v.unit_ms)).collect::<Vec<_>>(), [Some(60.), Some(21.)]);
        batch.clear();
        assert!(batch.admit(1, units[1]));
        batch.retire(&mut units, Some(13.));
        assert_eq!(units[1].map(|v| v.unit_ms), Some(20.));
        batch.retire(&mut units, None);
        assert_eq!(units.iter().map(|e| e.map(|v| v.unit_ms)).collect::<Vec<_>>(), [Some(60.), None]);
    }

    #[test]
    fn early_exit_singleton_confirms_before_doubling_and_stays_isolated_on_spike() {
        let mut estimates = Vec::new();
        // First observation of kind 0 early-exits in 0.01 ms.
        let mut first = SubmissionCost::default();
        assert!(first.admit(0, None));
        assert!(!first.admit(0, None));
        first.retire(&mut estimates, Some(0.01));
        assert_eq!(estimates[0], Some(KindEstimate::new(0.01, 1)));

        // Second submission must still isolate kind 0 until a second sample
        // confirms it is not a one-shot early exit.
        let mut second = SubmissionCost::default();
        assert!(second.admit(0, estimates[0]));
        assert!(!second.admit(0, estimates[0]));
        // Even while `second` is in flight, a third submission stays isolated.
        let mut third = SubmissionCost::default();
        assert!(third.admit(0, estimates[0]));
        assert!(!third.admit(0, estimates[0]));

        // When `second` spikes to 114 ms, unit_ms jumps immediately and cap stays 1.
        second.retire(&mut estimates, Some(114.));
        assert_eq!(estimates[0], Some(KindEstimate::new(114., 1)));
        let mut fourth = SubmissionCost::default();
        assert!(fourth.admit(0, estimates[0]));
        assert!(!fourth.admit(0, estimates[0]));
    }

    #[test]
    fn per_kind_cap_ramps_without_overdoubling_in_flight_or_shrinking_other_kinds() {
        let mut estimates = vec![
            Some(KindEstimate::new(0.01, 1)),
            Some(KindEstimate::new(0.01, 16)),
        ];
        // Three concurrent batches of kind 0 recorded at cap = 1 must only
        // advance cap from 1 to 2, never 1 -> 2 -> 4 -> 8.
        let mut in_flight = [SubmissionCost::default(), SubmissionCost::default(), SubmissionCost::default()];
        for batch in &mut in_flight {
            assert!(batch.admit(0, estimates[0]));
            assert!(!batch.admit(0, estimates[0]));
        }
        for batch in &in_flight {
            batch.retire(&mut estimates, Some(0.01));
        }
        assert_eq!(estimates[0].unwrap().cap, 2);

        // Now kind 0 admits 2 tiles and ramps to 4 on retirement.
        let mut pair = SubmissionCost::default();
        assert!(pair.admit(0, estimates[0]));
        assert!(pair.admit(0, estimates[0]));
        assert!(!pair.admit(0, estimates[0]));
        pair.retire(&mut estimates, Some(0.02));
        assert_eq!(estimates[0].unwrap().cap, 4);

        // An expensive sample of kind 0 shrinks kind 0's cap without shrinking
        // unrelated cheap kind 1.
        let mut spike = SubmissionCost::default();
        for _ in 0..4 {
            assert!(spike.admit(0, estimates[0]));
        }
        spike.retire(&mut estimates, Some(200.));
        assert_eq!(estimates[0].unwrap().cap, 1);
        assert_eq!(estimates[1], Some(KindEstimate::new(0.01, 16)));
        let mut cheap = SubmissionCost::default();
        for _ in 0..16 {
            assert!(cheap.admit(1, estimates[1]));
        }
        assert!(!cheap.admit(1, estimates[1]));
    }

    #[test]
    fn distinct_cheap_kinds_ramp_together_in_mixed_batches() {
        let mut estimates = vec![Some(KindEstimate::new(0.05, 2)); 4];
        // Two distinct kinds at cap = 2 share one submission (total_tiles = 2)
        // and advance to cap = 4 when the batch completes under budget.
        let mut pair = SubmissionCost::default();
        assert!(pair.admit(0, estimates[0]));
        assert!(pair.admit(1, estimates[1]));
        assert!(!pair.admit(2, estimates[2]));
        pair.retire(&mut estimates, Some(0.10));
        assert_eq!(estimates[0].unwrap().cap, 4);
        assert_eq!(estimates[1].unwrap().cap, 4);
        assert_eq!(estimates[2].unwrap().cap, 2);
    }
}
