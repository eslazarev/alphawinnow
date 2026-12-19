//! Caller-ranked selection without a network connection or measured labels.
use std::collections::BTreeSet;

use alphawinnow::batch_selection::{BatchCandidate, BatchCaps, SelectionPass, select_batch};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let candidates: Vec<_> = [
        ("a", "family-1", "shape-1", "group-1"),
        ("b", "family-1", "shape-2", "group-2"),
        ("c", "family-2", "shape-3", "group-1"),
        ("d", "family-3", "shape-4", "group-3"),
    ]
    .into_iter()
    .map(|(id, family, template, group)| BatchCandidate {
        id: id.into(),
        family: family.into(),
        template: template.into(),
        groups: vec![group.into()],
    })
    .collect();
    let passes = [
        SelectionPass {
            name: "quality".into(),
            target: 2,
            ranked_ids: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            family_cap: Some(1),
        },
        SelectionPass {
            name: "exploration".into(),
            target: 1,
            ranked_ids: vec!["b".into(), "c".into(), "d".into()],
            family_cap: None,
        },
    ];
    let report = select_batch(
        &candidates,
        &passes,
        BatchCaps {
            family: Some(2),
            template: Some(1),
            group: Some(1),
        },
        &BTreeSet::new(),
    )?;
    for selected in &report.selected {
        println!("{} {}", selected.pass, selected.candidate_id);
    }
    println!("shortfall={}", report.shortfall());
    assert_eq!(
        report
            .selected
            .iter()
            .map(|s| s.candidate_id.as_str())
            .collect::<Vec<_>>(),
        ["a", "d", "b"]
    );
    assert_eq!(report.shortfall(), 0);
    Ok(())
}
