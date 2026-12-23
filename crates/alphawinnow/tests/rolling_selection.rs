use std::collections::BTreeSet;

use alphawinnow::{
    batch_selection::{
        BatchCandidate, BatchCaps, BatchSelectionReport, SelectionPass, SelectionSkip, select_batch,
    },
    rolling_selection::{RollingBatchConfig, RollingBatchSelector},
};
use proptest::prelude::*;
use serde_json::{Value, json};

fn row(id: &str, family: &str, template: &str, groups: &[&str]) -> BatchCandidate {
    BatchCandidate {
        id: id.into(),
        family: family.into(),
        template: template.into(),
        groups: groups.iter().map(|s| (*s).into()).collect(),
    }
}

fn config(window_batches: usize, caps: BatchCaps) -> RollingBatchConfig {
    RollingBatchConfig {
        context: "synthetic-v1".into(),
        window_batches,
        caps,
        max_requested_per_batch: 32,
    }
}

fn pass(target: usize, rows: &[BatchCandidate]) -> Vec<SelectionPass> {
    vec![SelectionPass {
        name: "p".into(),
        target,
        ranked_ids: rows.iter().map(|r| r.id.clone()).collect(),
        family_cap: None,
    }]
}

fn ids(report: &BatchSelectionReport) -> Vec<&str> {
    report
        .selected
        .iter()
        .map(|r| r.candidate_id.as_str())
        .collect()
}

#[test]
fn window_caps_count_previous_and_current_selections_then_expire() {
    let cfg = config(
        3,
        BatchCaps {
            family: Some(2),
            ..BatchCaps::default()
        },
    );
    let mut selector = RollingBatchSelector::new(cfg.clone()).unwrap();
    for (batch, id) in [(1, "a"), (2, "b")] {
        let rows = [row(id, "f", "t", &[])];
        assert_eq!(
            ids(&selector
                .select(
                    batch,
                    &rows,
                    &pass(1, &rows),
                    BatchCaps::default(),
                    &BTreeSet::new()
                )
                .unwrap()),
            [id]
        );
    }
    let rows = [row("c", "f", "t", &[]), row("d", "other", "t", &[])];
    let result = selector
        .select(
            3,
            &rows,
            &pass(2, &rows),
            BatchCaps::default(),
            &BTreeSet::new(),
        )
        .unwrap();
    assert_eq!(ids(&result), ["d"]);
    assert_eq!(result.shortfall(), 1);
    assert_eq!(result.passes[0].skipped[&SelectionSkip::FamilyCap], 1);
    selector = RollingBatchSelector::restore(&cfg, &selector.checkpoint().unwrap()).unwrap();
    let rows = [row("a", "f", "t", &[])];
    assert_eq!(
        ids(&selector
            .select(
                4,
                &rows,
                &pass(1, &rows),
                BatchCaps::default(),
                &BTreeSet::new()
            )
            .unwrap()),
        ["a"]
    );
}

#[test]
fn local_and_rolling_caps_are_separate_and_neither_can_relax_the_other() {
    let cfg = config(
        2,
        BatchCaps {
            family: Some(3),
            ..BatchCaps::default()
        },
    );
    let mut selector = RollingBatchSelector::new(cfg).unwrap();
    let rows = [
        row("a", "f", "t", &[]),
        row("b", "f", "t", &[]),
        row("c", "f", "t", &[]),
    ];
    let caps = BatchCaps {
        family: Some(2),
        ..BatchCaps::default()
    };
    assert_eq!(
        ids(&selector
            .select(1, &rows, &pass(3, &rows), caps, &BTreeSet::new())
            .unwrap()),
        ["a", "b"]
    );
    let rows = [row("d", "f", "t", &[]), row("e", "f", "t", &[])];
    assert_eq!(
        ids(&selector
            .select(2, &rows, &pass(2, &rows), caps, &BTreeSet::new())
            .unwrap()),
        ["d"]
    );
}

#[test]
fn template_and_multigroup_caps_deduplicate_group_labels() {
    let cfg = config(
        3,
        BatchCaps {
            template: Some(1),
            group: Some(2),
            family: None,
        },
    );
    let mut selector = RollingBatchSelector::new(cfg.clone()).unwrap();
    let rows = [row("a", "f", "t", &["g", "g"])];
    selector
        .select(
            1,
            &rows,
            &pass(1, &rows),
            BatchCaps::default(),
            &BTreeSet::new(),
        )
        .unwrap();
    let rows = [
        row("b", "f", "t", &[]),
        row("c", "f", "u", &["g", "h"]),
        row("d", "f", "v", &["g"]),
    ];
    let report = selector
        .select(
            2,
            &rows,
            &pass(3, &rows),
            BatchCaps::default(),
            &BTreeSet::new(),
        )
        .unwrap();
    assert_eq!(ids(&report), ["c"]);
    assert_eq!(report.passes[0].skipped[&SelectionSkip::TemplateCap], 1);
    assert_eq!(report.passes[0].skipped[&SelectionSkip::GroupCap], 1);
    RollingBatchSelector::restore(&cfg, &selector.checkpoint().unwrap()).unwrap();
}

#[test]
fn empty_batches_advance_window_and_latest_replay_is_not_a_new_batch() {
    let cfg = config(
        2,
        BatchCaps {
            family: Some(1),
            ..BatchCaps::default()
        },
    );
    let mut selector = RollingBatchSelector::new(cfg).unwrap();
    let rows = [row("a", "f", "t", &[])];
    selector
        .select(
            1,
            &rows,
            &pass(1, &rows),
            BatchCaps::default(),
            &BTreeSet::new(),
        )
        .unwrap();
    let empty = selector
        .select(
            2,
            &[],
            &pass(3, &[]),
            BatchCaps::default(),
            &BTreeSet::new(),
        )
        .unwrap();
    let checkpoint = selector.checkpoint().unwrap();
    assert_eq!(empty.shortfall(), 3);
    assert_eq!(
        empty,
        selector
            .select(
                2,
                &[],
                &pass(3, &[]),
                BatchCaps::default(),
                &BTreeSet::new()
            )
            .unwrap()
    );
    assert_eq!(checkpoint, selector.checkpoint().unwrap());
    assert_eq!(
        ids(&selector
            .select(
                3,
                &rows,
                &pass(1, &rows),
                BatchCaps::default(),
                &BTreeSet::new()
            )
            .unwrap()),
        ["a"]
    );
}

#[test]
fn replay_binds_every_input_and_normalizes_storage_order() {
    let cfg = config(2, BatchCaps::default());
    let mut selector = RollingBatchSelector::new(cfg.clone()).unwrap();
    let mut rows = vec![
        row("a", "f", "t", &["z", "g", "g"]),
        row("b", "f", "u", &[]),
    ];
    let passes = pass(1, &rows);
    let result = selector
        .select(1, &rows, &passes, BatchCaps::default(), &BTreeSet::new())
        .unwrap();
    let checkpoint = selector.checkpoint().unwrap();
    selector = RollingBatchSelector::restore(&cfg, &checkpoint).unwrap();
    rows[0].groups = vec!["g".into(), "z".into()];
    rows.reverse();
    assert_eq!(
        result,
        selector
            .select(1, &rows, &passes, BatchCaps::default(), &BTreeSet::new())
            .unwrap()
    );
    assert_eq!(checkpoint, selector.checkpoint().unwrap());
    for (rows, passes, caps, excluded) in [
        (
            vec![
                row("a", "changed", "t", &["g", "z"]),
                row("b", "f", "u", &[]),
            ],
            passes.clone(),
            BatchCaps::default(),
            BTreeSet::new(),
        ),
        (
            rows.clone(),
            pass(1, &rows),
            BatchCaps::default(),
            BTreeSet::new(),
        ),
        (
            rows.clone(),
            passes.clone(),
            BatchCaps {
                group: Some(1),
                ..BatchCaps::default()
            },
            BTreeSet::new(),
        ),
        (
            rows.clone(),
            passes.clone(),
            BatchCaps::default(),
            BTreeSet::from(["unrelated".into()]),
        ),
    ] {
        assert!(selector.select(1, &rows, &passes, caps, &excluded).is_err());
        assert_eq!(checkpoint, selector.checkpoint().unwrap());
    }
    selector
        .select(2, &[], &[], BatchCaps::default(), &BTreeSet::new())
        .unwrap();
    assert!(
        selector
            .select(1, &rows, &passes, BatchCaps::default(), &BTreeSet::new())
            .is_err()
    );
}

#[test]
fn recent_ids_are_excluded_and_conflicting_metadata_is_an_error() {
    let mut selector = RollingBatchSelector::new(config(2, BatchCaps::default())).unwrap();
    let rows = [row("a", "f", "t", &[])];
    selector
        .select(
            1,
            &rows,
            &pass(1, &rows),
            BatchCaps::default(),
            &BTreeSet::new(),
        )
        .unwrap();
    let checkpoint = selector.checkpoint().unwrap();
    let changed = [row("a", "different", "t", &[])];
    assert!(
        selector
            .select(
                2,
                &changed,
                &pass(1, &changed),
                BatchCaps::default(),
                &BTreeSet::new()
            )
            .is_err()
    );
    assert_eq!(checkpoint, selector.checkpoint().unwrap());
    let result = selector
        .select(
            2,
            &rows,
            &pass(1, &rows),
            BatchCaps::default(),
            &BTreeSet::new(),
        )
        .unwrap();
    assert_eq!(result.passes[0].skipped[&SelectionSkip::Excluded], 1);
    assert_eq!(
        result.selected,
        [] as [alphawinnow::batch_selection::BatchSelection; 0]
    );
}

#[test]
fn invalid_input_never_advances_or_evicts_history() {
    let mut selector = RollingBatchSelector::new(config(1, BatchCaps::default())).unwrap();
    let rows = [row("a", "f", "t", &[])];
    selector
        .select(
            1,
            &rows,
            &pass(1, &rows),
            BatchCaps::default(),
            &BTreeSet::new(),
        )
        .unwrap();
    let saved = selector.checkpoint().unwrap();
    for (batch, passes) in [
        (0, pass(1, &rows)),
        (3, pass(1, &rows)),
        (2, pass(33, &rows)),
        (2, pass(1, &[row("missing", "f", "t", &[])])),
    ] {
        assert!(
            selector
                .select(
                    batch,
                    &rows,
                    &passes,
                    BatchCaps::default(),
                    &BTreeSet::new()
                )
                .is_err()
        );
        assert_eq!(saved, selector.checkpoint().unwrap());
    }
    let excluded = (0..4500)
        .map(|i| format!("{i:04}{}", "x".repeat(1000)))
        .collect();
    assert!(
        selector
            .select(2, &rows, &pass(1, &rows), BatchCaps::default(), &excluded)
            .is_err()
    );
    assert_eq!(saved, selector.checkpoint().unwrap());
}

#[test]
fn restore_rejects_schema_context_and_corruption() {
    let cfg = config(2, BatchCaps::default());
    let mut selector = RollingBatchSelector::new(cfg.clone()).unwrap();
    let rows = [row("a", "f", "t", &[])];
    selector
        .select(
            1,
            &rows,
            &pass(1, &rows),
            BatchCaps::default(),
            &BTreeSet::new(),
        )
        .unwrap();
    let checkpoint = selector.checkpoint().unwrap();
    assert_eq!(
        RollingBatchSelector::restore(&cfg, &checkpoint)
            .unwrap()
            .checkpoint()
            .unwrap(),
        checkpoint
    );
    let mut changed = cfg.clone();
    changed.context = "different".into();
    assert!(RollingBatchSelector::restore(&changed, &checkpoint).is_err());
    changed = cfg.clone();
    changed.window_batches = 3;
    assert!(RollingBatchSelector::restore(&changed, &checkpoint).is_err());
    for (key, value) in [
        ("schema", json!(99)),
        ("state_sha256", json!("bad")),
        ("unknown", json!(true)),
    ] {
        let mut bad: Value = serde_json::from_str(&checkpoint).unwrap();
        bad[key] = value;
        assert!(RollingBatchSelector::restore(&cfg, &bad.to_string()).is_err());
    }
    let mut bad: Value = serde_json::from_str(&checkpoint).unwrap();
    bad["state"]["history"][0]["selected"][0]["family"] = json!("corrupt");
    assert!(RollingBatchSelector::restore(&cfg, &bad.to_string()).is_err());
    assert!(RollingBatchSelector::restore(&cfg, &" ".repeat(8 * 1024 * 1024 + 1)).is_err());
}

#[test]
fn invalid_bounds_are_rejected() {
    for cfg in [
        config(0, BatchCaps::default()),
        config(257, BatchCaps::default()),
        config(
            1,
            BatchCaps {
                group: Some(0),
                ..BatchCaps::default()
            },
        ),
        RollingBatchConfig {
            max_requested_per_batch: 0,
            ..config(1, BatchCaps::default())
        },
        RollingBatchConfig {
            context: " ".into(),
            ..config(1, BatchCaps::default())
        },
    ] {
        assert!(RollingBatchSelector::new(cfg).is_err());
    }
}

proptest! {
    #[test]
    fn single_batch_window_matches_existing_selector(
        data in prop::collection::vec((0_u8..4,0_u8..4,0_u8..4),0..30),
        target in 0_usize..30,
        family in prop::option::of(1_usize..5),
        template in prop::option::of(1_usize..5),
        group in prop::option::of(1_usize..5),
    ) {
        let rows:Vec<_>=data.iter().enumerate().map(|(i,(f,t,g))|row(&i.to_string(),&f.to_string(),&t.to_string(),&[&g.to_string()])).collect();
        let caps=BatchCaps{family,template,group};let passes=pass(target,&rows);let excluded=BTreeSet::new();
        let expected=select_batch(&rows,&passes,caps,&excluded).unwrap();
        let cfg=config(1,caps);let mut selector=RollingBatchSelector::new(cfg.clone()).unwrap();
        for batch in 1..=3 {
            prop_assert_eq!(selector.select(batch,&rows,&passes,caps,&excluded).unwrap(),expected.clone());
            selector=RollingBatchSelector::restore(&cfg,&selector.checkpoint().unwrap()).unwrap();
        }
    }
}
