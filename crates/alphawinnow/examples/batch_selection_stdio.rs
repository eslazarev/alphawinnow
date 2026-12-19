//! Versioned JSONL bridge for caller-ranked batch selection. No network access.
use std::{
    collections::BTreeSet,
    io::{self, BufRead, Read, Write},
};

use alphawinnow::batch_selection::{BatchCandidate, BatchCaps, SelectionPass, select_batch};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const MAX_REQUEST_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: u32,
    candidates: Vec<BatchCandidate>,
    passes: Vec<SelectionPass>,
    caps: BatchCaps,
    excluded: BTreeSet<String>,
}

fn respond(line: &[u8]) -> Value {
    let digest = format!("{:x}", Sha256::digest(line));
    let result = (|| {
        let request: Request = serde_json::from_slice(line).map_err(|e| e.to_string())?;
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
    })();
    match result {
        Ok(report) => json!({"schema": 1, "request_sha256": digest, "report": report}),
        Err(error) => json!({"schema": 1, "request_sha256": digest, "error": error}),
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
}
