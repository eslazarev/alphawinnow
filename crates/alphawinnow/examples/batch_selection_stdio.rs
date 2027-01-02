//! Versioned JSONL bridge for caller-ranked batch selection. No network access.
use std::{
    collections::BTreeSet,
    io::{self, BufRead, Read, Write},
};

use alphawinnow::batch_selection::{BatchCandidate, BatchCaps, SelectionPass, select_batch};
use alphawinnow::rolling_selection::{RollingBatchConfig, RollingBatchSelector};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const MAX_REQUEST_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: u32,
    #[serde(default)]
    include_coverage: bool,
    candidates: Vec<BatchCandidate>,
    passes: Vec<SelectionPass>,
    caps: BatchCaps,
    excluded: BTreeSet<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RollingRequest {
    schema: u32,
    #[serde(default)]
    include_coverage: bool,
    candidates: Vec<BatchCandidate>,
    passes: Vec<SelectionPass>,
    caps: BatchCaps,
    excluded: BTreeSet<String>,
    rolling_config: RollingBatchConfig,
    checkpoint: Option<String>,
    batch_id: u64,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Rolling(RollingRequest),
    Stateless(Request),
}

fn respond(line: &[u8]) -> Value {
    let digest = format!("{:x}", Sha256::digest(line));
    let schema = serde_json::from_slice::<Value>(line)
        .ok()
        .and_then(|v| v["schema"].as_u64())
        .unwrap_or(1);
    let result = (|| {
        let request: Input = serde_json::from_slice(line).map_err(|e| e.to_string())?;
        match request {
            Input::Stateless(request) => {
                if request.schema != 1 {
                    return Err("unsupported request schema".to_owned());
                }
                select_batch(
                    &request.candidates,
                    &request.passes,
                    request.caps,
                    &request.excluded,
                )
                .map_err(|e| e.to_string())
                .and_then(|report| {
                    let coverage = request
                        .include_coverage
                        .then(|| report.coverage(&request.candidates))
                        .transpose()
                        .map_err(|e| e.to_string())?;
                    Ok((report, None, coverage))
                })
            }
            Input::Rolling(request) => {
                if request.schema != 2 {
                    return Err("unsupported rolling request schema".to_owned());
                }
                let mut selector = match request.checkpoint {
                    Some(checkpoint) => {
                        RollingBatchSelector::restore(&request.rolling_config, &checkpoint)
                    }
                    None => RollingBatchSelector::new(request.rolling_config),
                }
                .map_err(|e| e.to_string())?;
                let report = selector
                    .select(
                        request.batch_id,
                        &request.candidates,
                        &request.passes,
                        request.caps,
                        &request.excluded,
                    )
                    .map_err(|e| e.to_string())?;
                let checkpoint = selector.checkpoint().map_err(|e| e.to_string())?;
                let coverage = request
                    .include_coverage
                    .then(|| report.coverage(&request.candidates))
                    .transpose()
                    .map_err(|e| e.to_string())?;
                Ok((report, Some(checkpoint), coverage))
            }
        }
    })();
    match result {
        Ok((report, checkpoint, coverage)) => {
            let mut response = match checkpoint {
                Some(checkpoint) => {
                    json!({"schema": 2, "request_sha256": digest, "report": report, "checkpoint": checkpoint})
                }
                None => json!({"schema": 1, "request_sha256": digest, "report": report}),
            };
            if let Some(coverage) = coverage {
                response["coverage"] = json!(coverage);
            }
            response
        }
        Err(error) => json!({"schema": schema, "request_sha256": digest, "error": error}),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    loop {
        let mut line = Vec::new();
        let count = (&mut input)
            .take(MAX_REQUEST_BYTES + 1)
            .read_until(b'\n', &mut line)?;
        if count == 0 {
            break;
        }
        if u64::try_from(count)? > MAX_REQUEST_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "request exceeds 4 MiB").into());
        }
        serde_json::to_writer(&mut output, &respond(&line))?;
        writeln!(output)?;
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versioned_response_binds_exact_input_and_preserves_shortfall() {
        let line = br#"{"schema":1,"candidates":[],"passes":[{"name":"test","target":2,"ranked_ids":[],"family_cap":null}],"caps":{},"excluded":[]}"#;
        let response = respond(line);
        assert_eq!(
            response["request_sha256"],
            format!("{:x}", Sha256::digest(line))
        );
        assert_eq!(response["report"]["requested"], 2);
        assert_eq!(response["report"]["selected"], json!([]));
        assert!(response.get("error").is_none());
    }

    #[test]
    fn malformed_unknown_schema_and_unknown_fields_fail() {
        for line in [
            "not json",
            r#"{"schema":2,"candidates":[],"passes":[],"caps":{},"excluded":[]}"#,
            r#"{"schema":1,"candidates":[],"passes":[],"caps":{},"excluded":[],"extra":1}"#,
        ] {
            let response = respond(line.as_bytes());
            assert!(response.get("error").is_some());
            assert!(response.get("report").is_none());
        }
    }

    #[test]
    fn rolling_checkpoint_replay_and_local_requests_do_not_share_hidden_state() {
        let request = json!({"schema":2,"candidates":[{"id":"a","family":"f","template":"t","groups":[]}],
            "passes":[{"name":"p","target":1,"ranked_ids":["a"],"family_cap":null}],
            "caps":{},"excluded":[],"batch_id":1,"checkpoint":null,
            "rolling_config":{"context":"synthetic-v1","window_batches":2,"caps":{"family":1},"max_requested_per_batch":1}});
        let first = respond(&serde_json::to_vec(&request).unwrap());
        assert!(first.get("coverage").is_none());
        assert_eq!(first["schema"], 2);
        assert_eq!(first["report"]["selected"][0]["candidate_id"], "a");
        let mut replay = request.clone();
        replay["checkpoint"] = first["checkpoint"].clone();
        let replayed = respond(&serde_json::to_vec(&replay).unwrap());
        assert_eq!(replayed["report"], first["report"]);
        assert_eq!(replayed["checkpoint"], first["checkpoint"]);
        replay["include_coverage"] = json!(true);
        let audited = respond(&serde_json::to_vec(&replay).unwrap());
        assert_eq!(audited["report"], first["report"]);
        assert_eq!(audited["checkpoint"], first["checkpoint"]);
        assert_eq!(audited["coverage"]["candidate_count"], 1);
        assert_eq!(audited["coverage"]["families"]["largest_count"], 1);
        replay["batch_id"] = json!(2);
        replay["candidates"][0]["id"] = json!("b");
        replay["passes"][0]["ranked_ids"] = json!(["b"]);
        let second = respond(&serde_json::to_vec(&replay).unwrap());
        assert_eq!(second["report"]["selected"], json!([]));
        assert_eq!(respond(&serde_json::to_vec(&request).unwrap()), first);
        replay["rolling_config"]["context"] = json!("changed");
        assert!(
            respond(&serde_json::to_vec(&replay).unwrap())
                .get("error")
                .is_some()
        );
    }

    #[test]
    fn stateless_coverage_is_opt_in_and_selected_only() {
        let mut request = json!({"schema":1,"candidates":[
            {"id":"a","family":"f","template":"t","groups":[]},
            {"id":"b","family":"f","template":"t","groups":[]}],
            "passes":[{"name":"p","target":1,"ranked_ids":["a","b"],"family_cap":null}],
            "caps":{},"excluded":[]});
        let plain = respond(&serde_json::to_vec(&request).unwrap());
        assert!(plain.get("coverage").is_none());
        request["include_coverage"] = json!(true);
        let audited = respond(&serde_json::to_vec(&request).unwrap());
        assert_eq!(audited["report"], plain["report"]);
        assert_eq!(audited["coverage"]["candidate_count"], 1);
        request["candidates"][1]["id"] = json!("a");
        let invalid = respond(&serde_json::to_vec(&request).unwrap());
        assert!(invalid.get("error").is_some());
        assert!(invalid.get("coverage").is_none());
    }
}
