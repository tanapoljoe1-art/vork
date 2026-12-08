mod tests {
    use super::*;

    #[test]
    fn missing_feedback_keeps_every_repetition_isolated() {
        let mut batch = SubmissionCost::default();
        for _ in 0..64 {
            assert!(batch.admit(0, None));
            assert!(!batch.admit(0, None));
            assert!(!batch.admit(1, Some(0.01)));
            batch.clear();
        }
    }

    #[test]
    fn mixed_prefix_uses_total_and_only_homogeneous_evidence_lowers_estimates() {
        let mut batch = SubmissionCost::default();
        let mut units = vec![Some(40.), Some(11.)];
        for kind in [0, 1, 1] {
            assert!(batch.admit(kind, units[kind]));
        }
        assert!(!batch.admit(1, units[1]));
        batch.retire(&mut units, Some(31.));
        assert_eq!(units, [Some(40.), Some(11.)]);
        batch.retire(&mut units, Some(82.));
        assert_eq!(units, [Some(60.), Some(21.)]);
        batch.clear();
        assert!(batch.admit(1, units[1]));
        batch.retire(&mut units, Some(13.));
        assert_eq!(units[1], Some(20.));
        batch.retire(&mut units, None);
        assert_eq!(units, [Some(60.), None]);
    }
}
