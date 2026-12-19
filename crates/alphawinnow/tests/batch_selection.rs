use std::collections::BTreeSet;

use alphawinnow::batch_selection::{
    BatchCandidate, BatchCaps, BatchSelectionReport, SelectionPass, SelectionSkip, select_batch,
};
use proptest::prelude::*;

fn candidate(id: &str, family: &str, template: &str, groups: &[&str]) -> BatchCandidate {
    BatchCandidate {
        id: id.into(),
        family: family.into(),
        template: template.into(),
        groups: groups.iter().map(|g| (*g).into()).collect(),
    }
}

fn pass(name: &str, target: usize, ids: &[&str], cap: Option<usize>) -> SelectionPass {
    SelectionPass {
        name: name.into(),
        target,
        ranked_ids: ids.iter().map(|id| (*id).into()).collect(),
        family_cap: cap,
    }
}

fn ids(report: &BatchSelectionReport) -> Vec<&str> {
    report
        .selected
        .iter()
        .map(|s| s.candidate_id.as_str())
        .collect()
}

#[test]
fn caps_are_shared_across_passes_and_group_duplicates_count_once() {
    let candidates = vec![
        candidate("a", "f1", "t1", &["g1", "g1"]),
        candidate("b", "f1", "t2", &["g2"]),
        candidate("c", "f2", "t1", &["g2"]),
        candidate("d", "f2", "t2", &["g1", "g3"]),
        candidate("e", "f3", "t3", &["g1"]),
        candidate("f", "f4", "t4", &["g4"]),
    ];
    let passes = vec![
        pass("quality", 1, &["a"], None),
        pass("exploration", 3, &["a", "b", "c", "d", "e", "f"], None),
    ];
    let caps = BatchCaps {
        family: Some(1),
        template: Some(1),
        group: Some(2),
    };
    let report = select_batch(&candidates, &passes, caps, &BTreeSet::new()).unwrap();
    assert_eq!(ids(&report), ["a", "d", "f"]);
    assert_eq!(report.shortfall(), 1);
    let skipped = &report.passes[1].skipped;
    for reason in [
        SelectionSkip::AlreadySelected,
        SelectionSkip::FamilyCap,
        SelectionSkip::TemplateCap,
        SelectionSkip::GroupCap,
    ] {
        assert_eq!(skipped.get(&reason), Some(&1));
    }
    let mut reversed = candidates;
    reversed.reverse();
    assert_eq!(
        report,
        select_batch(&reversed, &passes, caps, &BTreeSet::new()).unwrap()
    );
}

#[test]
fn explicit_later_pass_can_fill_but_cannot_relax_hard_cap() {
    let candidates = vec![
        candidate("a", "f", "t1", &[]),
        candidate("b", "f", "t2", &[]),
        candidate("c", "f", "t3", &[]),
    ];
    let passes = [
        pass("first", 2, &["a", "b"], Some(1)),
        pass("second", 2, &["b", "c"], Some(3)),
    ];
    let report = select_batch(
        &candidates,
        &passes,
        BatchCaps {
            family: Some(2),
            ..BatchCaps::default()
        },
        &BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(ids(&report), ["a", "b"]);
    assert_eq!(report.shortfall(), 2);
    assert_eq!(report.passes[0].selected, 1);
    assert_eq!(report.passes[1].selected, 1);
}

#[test]
fn exclusions_do_not_consume_caps_and_settings_identities_remain_distinct() {
    let candidates = vec![
        candidate("signal:context1", "f", "t", &[]),
        candidate("signal:context2", "f", "t", &[]),
    ];
    let passes = [pass("p", 2, &["signal:context1", "signal:context2"], None)];
    let excluded = BTreeSet::from(["signal:context1".into(), "old-history-id".into()]);
    let report = select_batch(
        &candidates,
        &passes,
        BatchCaps {
            family: Some(1),
            ..BatchCaps::default()
        },
        &excluded,
    )
    .unwrap();
    assert_eq!(ids(&report), ["signal:context2"]);
    assert_eq!(
        report.passes[0].skipped.get(&SelectionSkip::Excluded),
        Some(&1)
    );
    let both = select_batch(&candidates, &passes, BatchCaps::default(), &BTreeSet::new()).unwrap();
    assert_eq!(both.selected.len(), 2);
}

#[test]
fn zero_targets_and_empty_pools_are_explicit() {
    let report = select_batch(
        &[],
        &[pass("empty", 3, &[], None), pass("zero", 0, &[], None)],
        BatchCaps::default(),
        &BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(report.shortfall(), 3);
    assert_eq!(report.selected, Vec::new());
    assert!(report.passes.iter().all(|p| p.skipped.is_empty()));
    assert_eq!(
        select_batch(&[], &[], BatchCaps::default(), &BTreeSet::new())
            .unwrap()
            .shortfall(),
        0
    );
}

#[test]
fn invalid_inputs_fail_even_after_an_earlier_pool_could_fill() {
    let candidates = vec![candidate("a", "f", "t", &[])];
    let valid = pass("p", 1, &["a"], None);
    for passes in [
        vec![valid.clone(), pass("later", 0, &["missing"], None)],
        vec![valid.clone(), valid.clone()],
        vec![pass("p", 1, &["a", "a"], None)],
        vec![pass(" ", 0, &[], None)],
        vec![pass("p", 1, &["a"], Some(0))],
        vec![pass("p", usize::MAX, &[], None), pass("q", 1, &[], None)],
    ] {
        assert!(
            select_batch(&candidates, &passes, BatchCaps::default(), &BTreeSet::new()).is_err()
        );
    }
    for caps in [
        BatchCaps {
            family: Some(0),
            ..BatchCaps::default()
        },
        BatchCaps {
            template: Some(0),
            ..BatchCaps::default()
        },
        BatchCaps {
            group: Some(0),
            ..BatchCaps::default()
        },
    ] {
        assert!(select_batch(&candidates, &[], caps, &BTreeSet::new()).is_err());
    }
    let mut duplicate = candidates.clone();
    duplicate.push(candidate("a", "different", "t", &[]));
    assert!(select_batch(&duplicate, &[], BatchCaps::default(), &BTreeSet::new()).is_err());
    for invalid in [
        candidate("", "f", "t", &[]),
        candidate("a", " ", "t", &[]),
        candidate("a", "f", "", &[]),
        candidate("a", "f", "t", &[" "]),
    ] {
        assert!(select_batch(&[invalid], &[], BatchCaps::default(), &BTreeSet::new()).is_err());
    }
    assert!(
        select_batch(
            &candidates,
            &[valid],
            BatchCaps::default(),
            &BTreeSet::from([String::new()])
        )
        .is_err()
    );
}

#[test]
fn targets_do_not_preallocate_unbounded_memory() {
    let report = select_batch(
        &[],
        &[pass("empty", usize::MAX, &[], None)],
        BatchCaps::default(),
        &BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(report.shortfall(), usize::MAX);
}

// Independent scan-based reference: recompute counts from selected metadata.
// This deliberately avoids the production counter maps.
fn reference<'a>(
    candidates: &'a [BatchCandidate],
    passes: &[SelectionPass],
    caps: BatchCaps,
    excluded: &BTreeSet<String>,
) -> Vec<&'a str> {
    let mut selected: Vec<&BatchCandidate> = Vec::new();
    for pass in passes {
        let mut added = 0;
        for id in &pass.ranked_ids {
            if added == pass.target {
                break;
            }
            let row = candidates.iter().find(|c| c.id == *id).unwrap();
            let families = selected.iter().filter(|c| c.family == row.family).count();
            if excluded.contains(id)
                || selected.iter().any(|c| c.id == *id)
                || caps.family.is_some_and(|cap| families >= cap)
                || pass.family_cap.is_some_and(|cap| families >= cap)
                || caps.template.is_some_and(|cap| {
                    selected
                        .iter()
                        .filter(|c| c.template == row.template)
                        .count()
                        >= cap
                })
                || caps.group.is_some_and(|cap| {
                    row.groups
                        .iter()
                        .any(|g| selected.iter().filter(|c| c.groups.contains(g)).count() >= cap)
                })
            {
                continue;
            }
            selected.push(row);
            added += 1;
        }
    }
    selected.iter().map(|c| c.id.as_str()).collect()
}

proptest! {
    #[test]
    fn matches_scan_reference(
        metadata in prop::collection::vec((0_u8..5, 0_u8..5, prop::collection::vec(0_u8..4, 0..5)), 0..50),
        targets in prop::collection::vec(0_usize..20, 0..5),
        family in prop::option::of(1_usize..5),
        template in prop::option::of(1_usize..5),
        group in prop::option::of(1_usize..5),
        local_cap in prop::option::of(1_usize..5),
        exclude_even in any::<bool>(),
    ) {
        let candidates: Vec<_> = metadata.iter().enumerate().map(|(i, (f, t, gs))| BatchCandidate {
            id: i.to_string(), family: f.to_string(), template: t.to_string(), groups: gs.iter().map(ToString::to_string).collect()
        }).collect();
        let passes: Vec<_> = targets.iter().enumerate().map(|(i, target)| {
            let mut ranked_ids: Vec<_> = candidates.iter().map(|c| c.id.clone()).collect();
            if i % 2 == 1 { ranked_ids.reverse(); }
            SelectionPass { name: i.to_string(), target: *target, ranked_ids, family_cap: local_cap }
        }).collect();
        let excluded = candidates.iter().enumerate().filter(|(i, _)| exclude_even && i % 2 == 0)
            .map(|(_, c)| c.id.clone()).collect();
        let caps = BatchCaps { family, template, group };
        let report = select_batch(&candidates, &passes, caps, &excluded).unwrap();
        prop_assert_eq!(ids(&report), reference(&candidates, &passes, caps, &excluded));
        prop_assert_eq!(report.selected.len() + report.shortfall(), targets.iter().sum::<usize>());
        prop_assert!(report.passes.iter().all(|p| p.selected <= p.requested));
    }
}
