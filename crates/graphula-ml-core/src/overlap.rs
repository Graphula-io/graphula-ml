//! Order-independent canonical JSONL row fingerprinting and train/eval overlap leakage detection.
//! Inspired by `netstar-labs/grove`'s provenance overlap sketch: catches accidental reuse of
//! training/calibration records inside held-out, test, or trial JSONL files even when row IDs
//! are renamed or row order is shuffled.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::json::{jstr, obj, parse_json, JsonValue};

pub const OVERLAP_SCHEMA_V1: &str = "graphula.ml.overlap/v1";

#[derive(Debug, Clone)]
pub struct OverlapReport {
    pub reference_rows: usize,
    pub candidate_rows: usize,
    pub exact_overlap_count: usize,
    pub same_dataset: bool,
    pub reference_fingerprint: String,
    pub candidate_fingerprint: String,
    pub sample_overlapping_ids: Vec<String>,
}

impl OverlapReport {
    pub fn has_overlap(&self) -> bool {
        self.exact_overlap_count > 0
    }

    pub fn to_json(&self) -> JsonValue {
        let status = if self.exact_overlap_count == 0 {
            "clean"
        } else {
            "overlap_detected"
        };
        obj(vec![
            ("schema", jstr(OVERLAP_SCHEMA_V1)),
            ("status", jstr(status)),
            (
                "reference_rows",
                JsonValue::Int(self.reference_rows as i128),
            ),
            (
                "candidate_rows",
                JsonValue::Int(self.candidate_rows as i128),
            ),
            (
                "exact_overlap_count",
                JsonValue::Int(self.exact_overlap_count as i128),
            ),
            ("same_dataset", JsonValue::Bool(self.same_dataset)),
            ("reference_fingerprint", jstr(&self.reference_fingerprint)),
            ("candidate_fingerprint", jstr(&self.candidate_fingerprint)),
            (
                "sample_overlapping_ids",
                JsonValue::Array(self.sample_overlapping_ids.iter().map(jstr).collect()),
            ),
        ])
    }
}

/// Computes an order-independent 128-bit fingerprint of a JSONL row's semantic content
/// (excluding transient `"id"` so renamed duplicates are still detected).
fn row_fingerprint_128(row: &JsonValue) -> (u64, u64) {
    let normalized = match row {
        JsonValue::Object(m) => {
            let mut stripped = BTreeMap::new();
            for (k, v) in m {
                if k == "id" {
                    continue;
                }
                stripped.insert(k.clone(), v.clone());
            }
            JsonValue::Object(stripped)
        }
        other => other.clone(),
    };
    let canonical = normalized.to_json_string();
    let bytes = canonical.as_bytes();
    // Dual independent 64-bit FNV-1a + SplitMix64 avalanche for 128-bit collision resistance.
    let h1 = splitmix64(fnv1a_64(bytes, 0xcbf2_9ce4_8422_2325));
    let h2 = splitmix64(fnv1a_64(bytes, 0x8422_2325_cbf2_9ce4) ^ (bytes.len() as u64));
    (h1, h2)
}

fn fnv1a_64(bytes: &[u8], mut hash: u64) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn fold_dataset_fingerprint(hashes: &[(u64, u64)]) -> String {
    // Order-independent multiset sum over u64 lanes so shuffling rows preserves the fingerprint.
    let mut a = 0u64;
    let mut b = 0u64;
    for &(h1, h2) in hashes {
        a = a.wrapping_add(h1);
        b = b.wrapping_add(h2);
    }
    a = splitmix64(a ^ (hashes.len() as u64));
    b = splitmix64(b ^ ((hashes.len() as u64).rotate_left(17)));
    format!("{:016x}{:016x}", a, b)
}

type RowHash128 = (u64, u64);

fn load_jsonl_fingerprints(path: &Path) -> Result<Vec<(String, RowHash128)>, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("failed reading {} for overlap check: {}", path.display(), e))?;
    let mut out = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json(trimmed).map_err(|e| {
            format!(
                "JSONL parse error in {} line {}: {}",
                path.display(),
                idx + 1,
                e
            )
        })?;
        let id = val
            .as_obj()
            .ok()
            .and_then(|m| m.get("id"))
            .and_then(|v| v.as_str().ok())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("row-{}", idx + 1));
        out.push((id, row_fingerprint_128(&val)));
    }
    Ok(out)
}

/// Checks whether two JSONL files share any semantically identical records (ignoring row `"id"` and order).
pub fn check_jsonl_overlap(
    reference_path: &Path,
    candidate_path: &Path,
) -> Result<OverlapReport, String> {
    let ref_rows = load_jsonl_fingerprints(reference_path)?;
    let cand_rows = load_jsonl_fingerprints(candidate_path)?;

    let ref_hashes: Vec<(u64, u64)> = ref_rows.iter().map(|(_, h)| *h).collect();
    let cand_hashes: Vec<(u64, u64)> = cand_rows.iter().map(|(_, h)| *h).collect();

    let ref_set: BTreeSet<(u64, u64)> = ref_hashes.iter().copied().collect();
    let mut overlap_count = 0usize;
    let mut sample_ids = Vec::new();
    for (id, h) in &cand_rows {
        if ref_set.contains(h) {
            overlap_count += 1;
            if sample_ids.len() < 10 {
                sample_ids.push(id.clone());
            }
        }
    }

    let ref_fp = fold_dataset_fingerprint(&ref_hashes);
    let cand_fp = fold_dataset_fingerprint(&cand_hashes);
    let same_dataset = !ref_rows.is_empty()
        && ref_rows.len() == cand_rows.len()
        && ref_fp == cand_fp
        && overlap_count == cand_rows.len();

    Ok(OverlapReport {
        reference_rows: ref_rows.len(),
        candidate_rows: cand_rows.len(),
        exact_overlap_count: overlap_count,
        same_dataset,
        reference_fingerprint: ref_fp,
        candidate_fingerprint: cand_fp,
        sample_overlapping_ids: sample_ids,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::write_exclusive_temp_with;

    #[test]
    fn overlap_detects_reordered_and_renamed_rows_and_clears_disjoint_sets() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let f_ref = write_exclusive_temp_with(
            b"{\"id\":\"a1\",\"params\":{\"x\":\"10\"},\"expected\":{\"verdict\":\"pass\"}}\n{\"id\":\"a2\",\"params\":{\"x\":\"20\"},\"expected\":{\"verdict\":\"fail\"}}\n",
            |k| dir.join(format!("gml_ov_ref_{}_{}.jsonl", pid, k)),
        )
        .unwrap();
        let f_reordered = write_exclusive_temp_with(
            b"{\"id\":\"z9\",\"params\":{\"x\":\"20\"},\"expected\":{\"verdict\":\"fail\"}}\n{\"id\":\"z8\",\"params\":{\"x\":\"10\"},\"expected\":{\"verdict\":\"pass\"}}\n",
            |k| dir.join(format!("gml_ov_reord_{}_{}.jsonl", pid, k)),
        )
        .unwrap();
        let f_disjoint = write_exclusive_temp_with(
            b"{\"id\":\"b1\",\"params\":{\"x\":\"30\"},\"expected\":{\"verdict\":\"pass\"}}\n",
            |k| dir.join(format!("gml_ov_disj_{}_{}.jsonl", pid, k)),
        )
        .unwrap();

        let rep_same = check_jsonl_overlap(&f_ref, &f_reordered).unwrap();
        assert!(rep_same.same_dataset);
        assert_eq!(rep_same.exact_overlap_count, 2);

        let rep_clean = check_jsonl_overlap(&f_ref, &f_disjoint).unwrap();
        assert!(!rep_clean.has_overlap());
        assert!(!rep_clean.same_dataset);

        let _ = fs::remove_file(&f_ref);
        let _ = fs::remove_file(&f_reordered);
        let _ = fs::remove_file(&f_disjoint);
    }
}
