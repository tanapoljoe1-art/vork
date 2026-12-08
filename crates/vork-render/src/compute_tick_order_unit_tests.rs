mod tests {
    use super::*;

    #[test]
    fn count_fences_precede_fill_in_each_sweep() {
        let steps = ["count", "offsets", "fill", "solve"].map(str::to_owned);
        let sections = plan(&steps, &[], |_| Sample::Start, |s| if s == "offsets" { vec![2, 3] } else { vec![] });
        assert_eq!(sections[0].0.ranges, [(Sample::Start, 0..2, vec![2, 3]), (Sample::Start, 2..4, vec![])]);
    }

    #[test]
    fn fixed_repeats_keep_endpoint_order_without_expanding_sweeps() {
        let steps = ["setup", "write", "sample", "advance", "end"].map(str::to_owned);
        let repeats = [SimulationRepeat {
            start: 1,
            end: 4,
            iterations: 32,
            grow: None,
            substeps: None,
            until: None,
        }];
        let sections = plan(&steps, &repeats, |step| if step == "sample" { Sample::End } else { Sample::Start }, |_| vec![]);
        assert_eq!(sections.len(), 3);
        assert_eq!(sections[0].0.ranges, [(Sample::Start, 0..1, vec![])]);
        assert_eq!(
            sections[1].0.ranges,
            [(Sample::Start, 1..2, vec![]), (Sample::End, 2..3, vec![]), (Sample::Start, 3..4, vec![])]
        );
        assert_eq!(sections[1].0.iterations, 32);
        assert_eq!(sections[2].0.ranges, [(Sample::Start, 4..5, vec![])]);
        assert!(sections.iter().all(|(_, stop)| stop.is_none()));
    }
}
