//! Bounded selection history for caller-defined diversity groups.
//!
//! The window includes the current batch. History counts selections, not measured
//! successes. Failed or unknown external evaluations do not refund these counts.
//! The caller owns ranking, stable group identities, and durable persistence.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::batch_selection::{
    BatchCandidate, BatchCaps, BatchSelectionError, BatchSelectionReport, SelectionPass,
    select_batch, select_batch_with_history,
};

/// Version of the serialized rolling checkpoint, independent of bridge schemas.
pub const ROLLING_SELECTION_SCHEMA: u32 = 1;
const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
const MAX_CHECKPOINT_BYTES: usize = 8 * 1024 * 1024;

/// Limits for one selection stream. Context identifies the caller's group rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RollingBatchConfig {
    /// Nonblank caller identity, at most 1024 UTF-8 bytes. Include group-rule versions.
    pub context: String,
    /// Current batch plus this many minus one preceding batches (1..=256).
    pub window_batches: usize,
    /// Caps across the whole window, independent of each batch's caps.
    pub caps: BatchCaps,
    /// Bound on each batch's requested quota (1..=256).
    pub max_requested_per_batch: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredBatch {
    batch_id: u64,
    selected: Vec<BatchCandidate>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    config: RollingBatchConfig,
    next_batch_id: u64,
    history: Vec<StoredBatch>,
    last_request_sha256: Option<String>,
    last_report: Option<BatchSelectionReport>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    schema: u32,
    state: State,
    state_sha256: String,
}

/// Stateful, opt-in wrapper around the stateless batch selector.
///
/// Batch IDs start at 1 and must be consecutive. Exact replay of the latest
/// request returns its stored report. An older or conflicting request fails.
/// This is local idempotency, not exactly-once delivery to an external service.
#[derive(Debug, Clone)]
pub struct RollingBatchSelector {
    state: State,
}

fn invalid(message: &str) -> BatchSelectionError {
    BatchSelectionError::InvalidInput(message.to_owned())
}

fn encode<T: Serialize>(value: &T) -> Result<String, BatchSelectionError> {
    serde_json::to_string(value).map_err(|e| invalid(&e.to_string()))
}

fn label(value: &str) -> bool {
    !value.trim().is_empty() && value.len() <= 1024
}

fn validate_config(config: &RollingBatchConfig) -> Result<(), BatchSelectionError> {
    if !label(&config.context)
        || !(1..=256).contains(&config.window_batches)
        || !(1..=256).contains(&config.max_requested_per_batch)
        || [config.caps.family, config.caps.template, config.caps.group].contains(&Some(0))
    {
        return Err(invalid("invalid rolling configuration"));
    }
    Ok(())
}

fn normalize(candidates: &[BatchCandidate]) -> Result<Vec<BatchCandidate>, BatchSelectionError> {
    if candidates.len() > 10_000 {
        return Err(invalid("rolling request exceeds 10000 candidates"));
    }
    let mut rows = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        if !label(&candidate.id)
            || !label(&candidate.family)
            || !label(&candidate.template)
            || candidate.groups.len() > 256
            || candidate.groups.iter().any(|g| !label(g))
        {
            return Err(invalid("invalid or oversized rolling candidate metadata"));
        }
        let mut row = candidate.clone();
        row.groups.sort();
        row.groups.dedup();
        rows.push(row);
    }
    rows.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(rows)
}

impl RollingBatchSelector {
    /// Create an empty stream. No external evaluation or network call occurs.
    ///
    /// # Errors
    /// Rejects an empty context, zero caps, or bounds outside the documented range.
    pub fn new(config: RollingBatchConfig) -> Result<Self, BatchSelectionError> {
        validate_config(&config)?;
        Ok(Self {
            state: State {
                config,
                next_batch_id: 1,
                history: Vec::new(),
                last_request_sha256: None,
                last_report: None,
            },
        })
    }

    #[must_use]
    pub fn next_batch_id(&self) -> u64 {
        self.state.next_batch_id
    }

    /// Select and record one batch atomically in memory.
    ///
    /// The window includes this batch, including an empty or short batch. Group
    /// duplicates count once. Recent selected IDs are excluded automatically;
    /// the caller must supply older exclusions for lifetime deduplication.
    /// Cap reasons cover either local or rolling caps. Caps are never relaxed.
    /// Persist the returned state before external work, using a caller-owned lock
    /// or compare-and-swap. Concurrent calls in separate processes are not locked.
    ///
    /// # Errors
    /// Rejects invalid input, oversized requests, nonconsecutive or conflicting
    /// batch IDs, and inconsistent metadata for a recent selected identity.
    /// Every error leaves state unchanged.
    pub fn select(
        &mut self,
        batch_id: u64,
        candidates: &[BatchCandidate],
        passes: &[SelectionPass],
        caps: BatchCaps,
        excluded: &BTreeSet<String>,
    ) -> Result<BatchSelectionReport, BatchSelectionError> {
        if passes.len() > 256
            || passes
                .iter()
                .any(|p| !label(&p.name) || p.ranked_ids.len() > 10_000)
            || excluded.len() > 100_000
            || excluded.iter().any(|s| !label(s))
        {
            return Err(invalid("oversized rolling request"));
        }
        let rows = normalize(candidates)?;
        // Reuse all input validation, including references in zero-target passes.
        let validated = select_batch(&rows, passes, caps, excluded)?;
        if validated.requested > self.state.config.max_requested_per_batch {
            return Err(invalid("requested quota exceeds rolling batch bound"));
        }
        let request = encode(&(&self.state.config, batch_id, &rows, passes, caps, excluded))?;
        if request.len() > MAX_REQUEST_BYTES {
            return Err(invalid("rolling request exceeds 4 MiB"));
        }
        let digest = crate::canonical::digest(&request);
        if batch_id.checked_add(1) == Some(self.state.next_batch_id)
            && self.state.last_request_sha256.as_ref() == Some(&digest)
        {
            return self
                .state
                .last_report
                .clone()
                .ok_or_else(|| invalid("missing replay report"));
        }
        if batch_id != self.state.next_batch_id {
            return Err(invalid("batch ID is stale, conflicting, or nonconsecutive"));
        }
        let next_batch_id = batch_id
            .checked_add(1)
            .ok_or_else(|| invalid("batch ID overflow"))?;
        let first = batch_id.saturating_sub(self.state.config.window_batches as u64 - 1);
        let mut history: Vec<_> = self
            .state
            .history
            .iter()
            .filter(|batch| batch.batch_id >= first)
            .cloned()
            .collect();
        let previous: Vec<_> = history.iter().flat_map(|b| b.selected.clone()).collect();
        let prior_by_id: BTreeMap<_, _> = previous.iter().map(|r| (&r.id, r)).collect();
        for row in &rows {
            if prior_by_id.get(&row.id).is_some_and(|old| *old != row) {
                return Err(invalid("recent candidate metadata changed"));
            }
        }
        let mut exclusions = excluded.clone();
        exclusions.extend(previous.iter().map(|r| r.id.clone()));
        let report = select_batch_with_history(
            &rows,
            passes,
            caps,
            &exclusions,
            &previous,
            self.state.config.caps,
        )?;
        let by_id: BTreeMap<_, _> = rows.into_iter().map(|r| (r.id.clone(), r)).collect();
        history.push(StoredBatch {
            batch_id,
            selected: report
                .selected
                .iter()
                .map(|r| by_id[&r.candidate_id].clone())
                .collect(),
        });
        let next = Self {
            state: State {
                config: self.state.config.clone(),
                next_batch_id,
                history,
                last_request_sha256: Some(digest),
                last_report: Some(report.clone()),
            },
        };
        // Bound the checkpoint before committing any in-memory change.
        next.checkpoint()?;
        self.state = next.state;
        Ok(report)
    }

    /// Serialize versioned state and its checksum. No file is written.
    ///
    /// The checksum detects accidental corruption. It is not authentication.
    ///
    /// # Errors
    /// Rejects a checkpoint exceeding 8 MiB or a serialization failure.
    pub fn checkpoint(&self) -> Result<String, BatchSelectionError> {
        let checksum = crate::canonical::digest(&encode(&self.state)?);
        let output = encode(&Envelope {
            schema: ROLLING_SELECTION_SCHEMA,
            state: self.state.clone(),
            state_sha256: checksum,
        })?;
        if output.len() > MAX_CHECKPOINT_BYTES {
            return Err(invalid("rolling checkpoint exceeds 8 MiB"));
        }
        Ok(output)
    }

    /// Restore only under an exactly matching caller configuration.
    ///
    /// # Errors
    /// Rejects oversized, malformed, mismatched, or internally inconsistent state.
    pub fn restore(
        config: &RollingBatchConfig,
        checkpoint: &str,
    ) -> Result<Self, BatchSelectionError> {
        validate_config(config)?;
        if checkpoint.len() > MAX_CHECKPOINT_BYTES {
            return Err(invalid("rolling checkpoint exceeds 8 MiB"));
        }
        let envelope: Envelope =
            serde_json::from_str(checkpoint).map_err(|e| invalid(&e.to_string()))?;
        if envelope.schema != ROLLING_SELECTION_SCHEMA
            || &envelope.state.config != config
            || crate::canonical::digest(&encode(&envelope.state)?) != envelope.state_sha256
        {
            return Err(invalid(
                "rolling checkpoint schema, context, configuration, or checksum mismatch",
            ));
        }
        let selector = Self {
            state: envelope.state,
        };
        selector.validate_state()?;
        Ok(selector)
    }

    fn validate_state(&self) -> Result<(), BatchSelectionError> {
        let state = &self.state;
        if state.next_batch_id == 1 {
            return if state.history.is_empty()
                && state.last_report.is_none()
                && state.last_request_sha256.is_none()
            {
                Ok(())
            } else {
                Err(invalid("nonempty initial rolling state"))
            };
        }
        if state.next_batch_id == 0
            || state.history.is_empty()
            || state.history.len()
                != usize::try_from(
                    (state.next_batch_id - 1).min(state.config.window_batches as u64),
                )
                .map_err(|_| invalid("history size overflow"))?
            || state.last_request_sha256.as_ref().is_none_or(|s| {
                s.len() != 64
                    || !s
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            })
        {
            return Err(invalid("invalid rolling history or replay identity"));
        }
        let first = state.next_batch_id - state.history.len() as u64;
        let mut ids = BTreeSet::new();
        let mut all = Vec::new();
        for (i, batch) in state.history.iter().enumerate() {
            if batch.batch_id != first + i as u64
                || batch.selected.len() > state.config.max_requested_per_batch
            {
                return Err(invalid("invalid rolling batch sequence or size"));
            }
            let normalized = normalize(&batch.selected)?;
            for row in &batch.selected {
                if !ids.insert(row.id.clone()) || row.groups.windows(2).any(|p| p[0] >= p[1]) {
                    return Err(invalid("duplicate rolling identity or noncanonical groups"));
                }
            }
            all.extend(normalized);
        }
        // Recompute counters from metadata. Serialized counters are never trusted.
        let pass = SelectionPass {
            name: "validate".into(),
            target: all.len(),
            ranked_ids: all.iter().map(|r| r.id.clone()).collect(),
            family_cap: None,
        };
        if select_batch(&all, &[pass], state.config.caps, &BTreeSet::new())?
            .selected
            .len()
            != all.len()
        {
            return Err(invalid("rolling history exceeds caps"));
        }
        let report = state
            .last_report
            .as_ref()
            .ok_or_else(|| invalid("missing rolling replay report"))?;
        let latest = &state
            .history
            .last()
            .ok_or_else(|| invalid("missing last batch"))?
            .selected;
        let requested = report
            .passes
            .iter()
            .try_fold(0_usize, |n, p| n.checked_add(p.requested))
            .ok_or_else(|| invalid("replay quota overflow"))?;
        let selected = report
            .passes
            .iter()
            .try_fold(0_usize, |n, p| n.checked_add(p.selected))
            .ok_or_else(|| invalid("replay selection overflow"))?;
        let names: BTreeSet<_> = report.passes.iter().map(|p| &p.name).collect();
        if requested != report.requested
            || selected != latest.len()
            || report.selected.len() != latest.len()
            || requested > state.config.max_requested_per_batch
            || names.len() != report.passes.len()
            || report.passes.len() > 256
            || report
                .passes
                .iter()
                .any(|p| !label(&p.name) || p.selected > p.requested)
            || report
                .selected
                .iter()
                .zip(latest)
                .any(|(s, r)| s.candidate_id != r.id || !names.contains(&s.pass))
            || report
                .passes
                .iter()
                .any(|p| report.selected.iter().filter(|s| s.pass == p.name).count() != p.selected)
        {
            return Err(invalid("invalid rolling replay report"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_checks_invariants_even_with_a_valid_checksum() {
        let config = RollingBatchConfig {
            context: "synthetic-validation-v1".into(),
            window_batches: 2,
            caps: BatchCaps {
                family: Some(1),
                ..BatchCaps::default()
            },
            max_requested_per_batch: 2,
        };
        let mut original = RollingBatchSelector::new(config.clone()).unwrap();
        for id in 1..=2 {
            let key = id.to_string();
            original
                .select(
                    id,
                    &[BatchCandidate {
                        id: key.clone(),
                        family: key.clone(),
                        template: "shape".into(),
                        groups: vec![],
                    }],
                    &[SelectionPass {
                        name: "quality".into(),
                        target: 1,
                        ranked_ids: vec![key],
                        family_cap: None,
                    }],
                    BatchCaps::default(),
                    &BTreeSet::new(),
                )
                .unwrap();
        }
        let mut invalid_states = Vec::new();
        let mut bad = original.clone();
        bad.state.next_batch_id = 0;
        invalid_states.push(bad);
        let mut bad = original.clone();
        bad.state.history[0].batch_id = 9;
        invalid_states.push(bad);
        let mut bad = original.clone();
        bad.state.history.pop();
        invalid_states.push(bad);
        let mut bad = original.clone();
        bad.state.history[1].selected[0].id = "1".into();
        invalid_states.push(bad);
        let mut bad = original.clone();
        bad.state.history[1].selected[0].family = "1".into();
        invalid_states.push(bad);
        let mut bad = original.clone();
        bad.state.history[0].selected[0].groups = vec!["g".into(), "g".into()];
        invalid_states.push(bad);
        let mut bad = original.clone();
        bad.state.last_report.as_mut().unwrap().requested = 0;
        invalid_states.push(bad);
        let mut bad = original.clone();
        bad.state.last_report.as_mut().unwrap().selected[0].candidate_id = "other".into();
        invalid_states.push(bad);
        let mut bad = original.clone();
        bad.state.last_request_sha256 = Some("not-a-digest".into());
        invalid_states.push(bad);
        let mut bad = original.clone();
        bad.state.last_report = None;
        invalid_states.push(bad);
        let mut bad = original.clone();
        bad.state.next_batch_id = 1;
        invalid_states.push(bad);
        for bad in invalid_states {
            let checkpoint = bad.checkpoint().unwrap();
            let envelope: Envelope = serde_json::from_str(&checkpoint).unwrap();
            assert_eq!(
                envelope.state_sha256,
                crate::canonical::digest(&encode(&envelope.state).unwrap())
            );
            assert!(RollingBatchSelector::restore(&config, &checkpoint).is_err());
        }
        RollingBatchSelector::restore(&config, &original.checkpoint().unwrap()).unwrap();
    }
}
