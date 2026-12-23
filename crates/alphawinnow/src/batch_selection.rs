//! Select from caller-ranked pools with shared diversity caps.
//!
//! This module does not predict quality, parse expressions, or execute evaluations.
//! Callers supply identities that include all relevant evaluation settings.
//! Ranking and admission policy stay with the caller.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Metadata for one distinct, context-aware candidate identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchCandidate {
    pub id: String,
    pub family: String,
    pub template: String,
    /// A candidate can belong to several groups. Repeated group names count once.
    pub groups: Vec<String>,
}

/// Hard caps shared by all passes. `None` means no cap for that dimension.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchCaps {
    pub family: Option<usize>,
    pub template: Option<usize>,
    pub group: Option<usize>,
}

/// One caller-ranked pool, evaluated in the given order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectionPass {
    pub name: String,
    /// Desired number of new selections in this pass, not a cumulative target.
    pub target: usize,
    pub ranked_ids: Vec<String>,
    /// Optional stricter family cap for this pass, counting earlier selections too.
    pub family_cap: Option<usize>,
}

/// First blocking reason, in precedence order: exclusion, selected, family,
/// template, then group. Counts describe visits, not distinct candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionSkip {
    Excluded,
    AlreadySelected,
    FamilyCap,
    TemplateCap,
    GroupCap,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchSelection {
    pub candidate_id: String,
    pub pass: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassReport {
    pub name: String,
    pub requested: usize,
    pub selected: usize,
    /// Only entries visited before reaching the target contribute to this map.
    pub skipped: BTreeMap<SelectionSkip, usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchSelectionReport {
    pub requested: usize,
    pub selected: Vec<BatchSelection>,
    pub passes: Vec<PassReport>,
}

impl BatchSelectionReport {
    /// Number of unfilled slots. Caps are never relaxed to fill these slots.
    #[must_use]
    pub fn shortfall(&self) -> usize {
        self.requested.saturating_sub(self.selected.len())
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum BatchSelectionError {
    #[error("invalid batch selection input: {0}")]
    InvalidInput(String),
}

fn invalid(message: impl Into<String>) -> BatchSelectionError {
    BatchSelectionError::InvalidInput(message.into())
}

fn valid_label(label: &str) -> bool {
    !label.trim().is_empty()
}

fn reached(counts: &BTreeMap<&str, usize>, key: &str, cap: Option<usize>) -> bool {
    cap.is_some_and(|limit| counts.get(key).copied().unwrap_or(0) >= limit)
}

/// Select deterministically from ranked passes while sharing all cap counters.
///
/// Candidate storage order does not affect selection. Pass order and ranking do.
/// Selection is greedy, not a maximum-cardinality optimizer. An early selection
/// can block later slots. No backtracking, quota transfer, or cap relaxation occurs.
/// A candidate rejected by a stricter pass can still enter a later pass.
///
/// All metadata, references, and quotas are validated before any selection.
/// Duplicate IDs are errors, not silent choices between conflicting metadata.
/// Unknown excluded IDs are allowed because they can refer to historical records.
///
/// # Errors
/// Returns an error for blank labels, duplicate candidates or pass names, duplicate
/// IDs within a ranked pool, unknown ranked IDs, zero caps, or quota overflow.
pub fn select_batch(
    candidates: &[BatchCandidate],
    passes: &[SelectionPass],
    caps: BatchCaps,
    excluded: &BTreeSet<String>,
) -> Result<BatchSelectionReport, BatchSelectionError> {
    select_batch_with_history(
        candidates,
        passes,
        caps,
        excluded,
        &[],
        BatchCaps::default(),
    )
}

pub(crate) fn select_batch_with_history(
    candidates: &[BatchCandidate],
    passes: &[SelectionPass],
    caps: BatchCaps,
    excluded: &BTreeSet<String>,
    history: &[BatchCandidate],
    history_caps: BatchCaps,
) -> Result<BatchSelectionReport, BatchSelectionError> {
    if [caps.family, caps.template, caps.group].contains(&Some(0)) {
        return Err(invalid("caps must be positive or absent"));
    }
    let mut by_id = BTreeMap::new();
    for candidate in candidates {
        if !valid_label(&candidate.id)
            || !valid_label(&candidate.family)
            || !valid_label(&candidate.template)
            || candidate.groups.iter().any(|g| !valid_label(g))
        {
            return Err(invalid("candidate labels must not be blank"));
        }
        if by_id.insert(candidate.id.as_str(), candidate).is_some() {
            return Err(invalid(format!("duplicate candidate: {}", candidate.id)));
        }
    }
    if excluded.iter().any(|id| !valid_label(id)) {
        return Err(invalid("excluded IDs must not be blank"));
    }
    let mut names = BTreeSet::new();
    let mut requested = 0_usize;
    for pass in passes {
        if !valid_label(&pass.name) || !names.insert(pass.name.as_str()) {
            return Err(invalid("pass names must be nonblank and unique"));
        }
        if pass.family_cap == Some(0) {
            return Err(invalid("pass family cap must be positive or absent"));
        }
        requested = requested
            .checked_add(pass.target)
            .ok_or_else(|| invalid("total quota overflow"))?;
        let mut ids = BTreeSet::new();
        for id in &pass.ranked_ids {
            if !by_id.contains_key(id.as_str()) || !ids.insert(id.as_str()) {
                return Err(invalid(format!("unknown or repeated ranked ID: {id}")));
            }
        }
    }
    Ok(choose(
        &by_id,
        passes,
        caps,
        excluded,
        requested,
        history,
        history_caps,
    ))
}

fn choose(
    by_id: &BTreeMap<&str, &BatchCandidate>,
    passes: &[SelectionPass],
    caps: BatchCaps,
    excluded: &BTreeSet<String>,
    requested: usize,
    history: &[BatchCandidate],
    history_caps: BatchCaps,
) -> BatchSelectionReport {
    let mut report = BatchSelectionReport {
        requested,
        selected: Vec::new(),
        passes: Vec::new(),
    };
    let mut seen = BTreeSet::new();
    let mut families = BTreeMap::new();
    let mut templates = BTreeMap::new();
    let mut groups = BTreeMap::new();
    let mut history_families = BTreeMap::new();
    let mut history_templates = BTreeMap::new();
    let mut history_groups = BTreeMap::new();
    for candidate in history {
        *history_families
            .entry(candidate.family.as_str())
            .or_insert(0) += 1;
        *history_templates
            .entry(candidate.template.as_str())
            .or_insert(0) += 1;
        for group in candidate
            .groups
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
        {
            *history_groups.entry(group).or_insert(0) += 1;
        }
    }
    for pass in passes {
        let family_cap = match (caps.family, pass.family_cap) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let mut stats = PassReport {
            name: pass.name.clone(),
            requested: pass.target,
            selected: 0,
            skipped: BTreeMap::new(),
        };
        for id in &pass.ranked_ids {
            if stats.selected == pass.target {
                break;
            }
            let candidate = by_id[id.as_str()];
            let reason = if excluded.contains(id) {
                Some(SelectionSkip::Excluded)
            } else if seen.contains(id.as_str()) {
                Some(SelectionSkip::AlreadySelected)
            } else if reached(&families, &candidate.family, family_cap)
                || reached(&history_families, &candidate.family, history_caps.family)
            {
                Some(SelectionSkip::FamilyCap)
            } else if reached(&templates, &candidate.template, caps.template)
                || reached(
                    &history_templates,
                    &candidate.template,
                    history_caps.template,
                )
            {
                Some(SelectionSkip::TemplateCap)
            } else if candidate.groups.iter().any(|g| {
                reached(&groups, g, caps.group) || reached(&history_groups, g, history_caps.group)
            }) {
                Some(SelectionSkip::GroupCap)
            } else {
                None
            };
            if let Some(reason) = reason {
                *stats.skipped.entry(reason).or_insert(0) += 1;
                continue;
            }
            seen.insert(id.as_str());
            *families.entry(candidate.family.as_str()).or_insert(0) += 1;
            *templates.entry(candidate.template.as_str()).or_insert(0) += 1;
            *history_families
                .entry(candidate.family.as_str())
                .or_insert(0) += 1;
            *history_templates
                .entry(candidate.template.as_str())
                .or_insert(0) += 1;
            for group in candidate
                .groups
                .iter()
                .map(String::as_str)
                .collect::<BTreeSet<_>>()
            {
                *groups.entry(group).or_insert(0) += 1;
                *history_groups.entry(group).or_insert(0) += 1;
            }
            report.selected.push(BatchSelection {
                candidate_id: id.clone(),
                pass: pass.name.clone(),
            });
            stats.selected += 1;
        }
        report.passes.push(stats);
    }
    report
}
