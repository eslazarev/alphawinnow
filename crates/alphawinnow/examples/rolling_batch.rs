//! Synthetic rolling diversity limits. No formulas, measurements, or network.
use std::collections::BTreeSet;

use alphawinnow::{
    batch_selection::{BatchCandidate, BatchCaps, SelectionPass},
    rolling_selection::{RollingBatchConfig, RollingBatchSelector},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = RollingBatchConfig {
        context: "synthetic-family-rules-v1".into(),
        window_batches: 2,
        caps: BatchCaps {
            family: Some(1),
            ..BatchCaps::default()
        },
        max_requested_per_batch: 1,
    };
    let mut selector = RollingBatchSelector::new(config.clone())?;
    for batch_id in 1..=3 {
        let id = format!("candidate-{batch_id}");
        let report = selector.select(
            batch_id,
            &[BatchCandidate {
                id: id.clone(),
                family: "same-family".into(),
                template: "shape".into(),
                groups: vec![],
            }],
            &[SelectionPass {
                name: "quality".into(),
                target: 1,
                ranked_ids: vec![id],
                family_cap: None,
            }],
            BatchCaps::default(),
            &BTreeSet::new(),
        )?;
        println!(
            "batch={batch_id} selected={} shortfall={}",
            report.selected.len(),
            report.shortfall()
        );
        selector = RollingBatchSelector::restore(&config, &selector.checkpoint()?)?;
    }
    Ok(())
}
