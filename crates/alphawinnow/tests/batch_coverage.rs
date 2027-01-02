use std::collections::BTreeSet;

use alphawinnow::batch_selection::{
    BatchCandidate, BatchCaps, SelectionPass, candidate_coverage, select_batch,
};

fn candidate(id: &str, family: &str, template: &str, groups: &[&str]) -> BatchCandidate {
    BatchCandidate {
        id: id.into(),
        family: family.into(),
        template: template.into(),
        groups: groups.iter().map(|g| (*g).into()).collect(),
    }
}

fn pool() -> Vec<BatchCandidate> {
    vec![
        candidate("a", "f1", "t1", &["g1", "g1"]),
        candidate("b", "f1", "t2", &["g1", "g2"]),
        candidate("c", "f1", "t3", &[]),
        candidate("d", "f2", "t4", &[]),
    ]
}

#[test]
fn coverage_exposes_concentration_without_inventing_independent_samples() {
    let report = candidate_coverage(&pool()).unwrap();
    assert_eq!(report.schema, 1);
    assert_eq!(report.candidate_count, 4);
    assert_eq!(report.grouped_candidates, 2);
    assert_eq!(report.families.counts["f1"], 3);
    assert_eq!(report.families.unique_labels, 2);
    assert_eq!(report.families.largest_count, 3);
    assert_eq!(report.families.memberships, 4);
    assert!((report.families.effective_labels - 1.6).abs() < 1e-12);
    assert!((report.templates.effective_labels - 4.0).abs() < 1e-12);
    assert_eq!(report.groups.memberships, 3);
    assert_eq!(report.groups.counts["g1"], 2);
    assert!((report.groups.effective_labels - 1.8).abs() < 1e-12);
    let mut reversed = pool();
    reversed.reverse();
    assert_eq!(report, candidate_coverage(&reversed).unwrap());
}

#[test]
fn selected_coverage_does_not_count_the_unselected_pool_or_change_report() {
    let candidates = pool();
    let passes = [SelectionPass {
        name: "test".into(),
        target: 3,
        ranked_ids: vec!["a".into(), "b".into(), "c".into(), "d".into()],
        family_cap: Some(1),
    }];
    let selection =
        select_batch(&candidates, &passes, BatchCaps::default(), &BTreeSet::new()).unwrap();
    let before = serde_json::to_string(&selection).unwrap();
    let coverage = selection.coverage(&candidates).unwrap();
    assert_eq!(coverage.candidate_count, 2);
    assert_eq!(
        coverage
            .templates
            .counts
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["t1", "t4"]
    );
    assert_eq!(coverage.grouped_candidates, 1);
    assert_eq!(selection.shortfall(), 1);
    assert_eq!(before, serde_json::to_string(&selection).unwrap());
    let mut bad = selection.clone();
    bad.selected.push(bad.selected[0].clone());
    assert!(bad.coverage(&candidates).is_err());
    bad.selected[0].candidate_id = "missing".into();
    assert!(bad.coverage(&candidates).is_err());
}

#[test]
fn empty_coverage_is_finite_and_serializable() {
    let report = candidate_coverage(&[]).unwrap();
    assert_eq!(report.candidate_count, 0);
    assert_eq!(report.grouped_candidates, 0);
    for dimension in [&report.families, &report.templates, &report.groups] {
        assert_eq!(dimension.memberships, 0);
        assert_eq!(dimension.largest_count, 0);
        assert!(dimension.effective_labels.abs() < f64::EPSILON);
    }
    assert_eq!(
        report,
        serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap()
    );
}

#[test]
fn invalid_metadata_and_duplicate_identities_fail_closed() {
    let mut duplicate = pool();
    duplicate.push(duplicate[0].clone());
    assert!(candidate_coverage(&duplicate).is_err());
    for c in [
        candidate("", "f", "t", &[]),
        candidate("a", " ", "t", &[]),
        candidate("a", "f", "", &[]),
        candidate("a", "f", "t", &[" "]),
    ] {
        assert!(candidate_coverage(&[c]).is_err());
    }
}

#[test]
fn explicit_history_counts_repetition_across_batches() {
    let mut history = pool();
    let next = candidate("next:context", "f1", "t1", &["g2"]);
    history.push(next);
    let coverage = candidate_coverage(&history).unwrap();
    assert_eq!(coverage.candidate_count, 5);
    assert_eq!(coverage.families.largest_count, 4);
    assert_eq!(coverage.templates.largest_count, 2);
    assert!((coverage.families.effective_labels - 25.0 / 17.0).abs() < 1e-12);
}
