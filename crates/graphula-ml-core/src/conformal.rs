//! Exact arbitrary-precision split conformal prediction (Mondrian per-class and marginal)
//! over any `graphula/v1`, `graphula.ml.rubric/v1`, `graphula.ml.tree/v1`, or `graphula.ml.ensemble/v1`
//! numeric score output, with built-in canonical row-hash leakage checking and explicit epistemic counts.
//!
//! Uses order-preserving exact rational nonconformity scores (no IEEE-754 sigmoid/softmax rounding)
//! and exact integer rank `ceil((n + 1) * (1 - alpha))` via `ExactRat::ceil_usize()`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::driver::{resolve_to_graphula_v1, run_graphula_json, validate_key};
use crate::exact::ExactRat;
use crate::json::{jstr, obj, parse_json, validate_exact_scalar, JsonValue};
use crate::overlap::check_jsonl_overlap;

pub const CONFORMAL_SCHEMA_V1: &str = "graphula.ml.conformal/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConformalMode {
    Class,
    Marginal,
}

impl ConformalMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "class" => Ok(ConformalMode::Class),
            "marginal" => Ok(ConformalMode::Marginal),
            other => Err(format!(
                "invalid conformal mode '{}'; expected 'class' or 'marginal'",
                other
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ConformalMode::Class => "class",
            ConformalMode::Marginal => "marginal",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConformalOptions {
    pub score_node: String,
    pub label_node: String,
    pub negative_class: String,
    pub positive_class: String,
    pub alpha: String,
    pub mode: ConformalMode,
    pub strict_missing: bool,
    pub fail_on_overlap: bool,
}

#[derive(Debug, Clone)]
pub struct ClassThreshold {
    pub class_name: String,
    pub calibration_rows: usize,
    pub rank: usize,
    pub all_included: bool,
    pub q_nonconformity: Option<ExactRat>,
    /// For positive class: included iff score >= cutoff.
    /// For negative class: included iff score <= cutoff.
    pub score_cutoff: Option<ExactRat>,
}

/// Computes exact `ceil((n + 1) * (1 - alpha))` purely in exact rational arithmetic.
pub fn exact_conformal_rank(n: usize, alpha: &ExactRat) -> Result<usize, String> {
    let one = ExactRat::one();
    if !alpha.is_positive() || alpha >= &one {
        return Err(format!("conformal alpha must lie in (0, 1), got {}", alpha));
    }
    let one_minus_alpha = one.sub(alpha);
    let prod = ExactRat::from_int((n + 1) as i128).mul(&one_minus_alpha);
    prod.ceil_usize()
}

/// Minimum calibration rows required (per class in Mondrian `class` mode) for a finite threshold:
/// exact closed-form `ceil(1 / alpha) - 1` (equivalently smallest `n >= 1` with `ceil((n+1)*(1-alpha)) <= n`).
pub fn conformal_min_rows(alpha: &ExactRat) -> Result<usize, String> {
    let one = ExactRat::one();
    if !alpha.is_positive() || alpha >= &one {
        return Err(format!("conformal alpha must lie in (0, 1), got {}", alpha));
    }
    let inv = one.div(alpha)?;
    let c = inv.ceil_usize()?;
    Ok(c.saturating_sub(1).max(1))
}

fn fit_quantile(
    mut scores: Vec<ExactRat>,
    alpha: &ExactRat,
) -> Result<(usize, bool, Option<ExactRat>), String> {
    let n = scores.len();
    if n == 0 {
        return Ok((0, true, None));
    }
    let k = exact_conformal_rank(n, alpha)?;
    if k == 0 || k > n {
        return Ok((k, true, None));
    }
    scores.sort();
    Ok((k, false, Some(scores[k - 1].clone())))
}

#[derive(Debug, Clone)]
struct EvalRow {
    expected_label: String,
    status: String, // "determined", "unresolved", "outside_scope"
    score: Option<ExactRat>,
}

fn evaluate_labeled_scores(
    graphula_bin: &str,
    graph_path: &Path,
    rows_path: &Path,
    score_node: &str,
    label_node: &str,
    strict_missing: bool,
) -> Result<Vec<EvalRow>, String> {
    let raw_lines = fs::read_to_string(rows_path)
        .map_err(|e| format!("failed reading {}: {}", rows_path.display(), e))?;
    let mut expected_labels = Vec::new();
    for (idx, line) in raw_lines.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json(trimmed).map_err(|e| {
            format!(
                "JSONL parse error in {} line {}: {}",
                rows_path.display(),
                idx + 1,
                e
            )
        })?;
        let rm = val.as_obj().map_err(|e| e.0)?;
        let exp_obj = rm
            .get("expected")
            .and_then(|v| v.as_obj().ok())
            .ok_or_else(|| format!("row {} missing 'expected' object", idx + 1))?;
        let lbl = exp_obj
            .get(label_node)
            .and_then(|v| v.as_str().ok())
            .ok_or_else(|| format!("row {} missing string expected.{}", idx + 1, label_node))?
            .to_string();
        expected_labels.push(lbl);
    }
    if expected_labels.is_empty() {
        return Err(format!(
            "{} contains zero labeled rows",
            rows_path.display()
        ));
    }

    let mut bargs = vec![
        "batch".to_string(),
        graph_path.to_string_lossy().into_owned(),
        "--input".to_string(),
        rows_path.to_string_lossy().into_owned(),
        "--output".to_string(),
        score_node.to_string(),
    ];
    if strict_missing {
        bargs.push("--strict-missing".to_string());
    }
    bargs.push("--json".to_string());

    let batch_json = run_graphula_json(graphula_bin, &bargs)?;
    let results = batch_json
        .as_obj()
        .map_err(|e| e.0)?
        .get("items")
        .or_else(|| batch_json.as_obj().ok().and_then(|m| m.get("records")))
        .or_else(|| batch_json.as_obj().ok().and_then(|m| m.get("results")))
        .and_then(|v| v.as_arr().ok())
        .ok_or_else(|| "graphula batch output missing 'items' array".to_string())?;

    if results.len() != expected_labels.len() {
        return Err(format!(
            "graphula batch returned {} records for {} labeled rows",
            results.len(),
            expected_labels.len()
        ));
    }

    let mut out = Vec::with_capacity(results.len());
    for (rec, exp_lbl) in results.iter().zip(expected_labels) {
        let rm = rec.as_obj().map_err(|e| e.0)?;
        let outputs = rm
            .get("outputs")
            .and_then(|v| v.as_obj().ok())
            .ok_or_else(|| "batch record missing 'outputs'".to_string())?;
        let node_v = outputs
            .get(score_node)
            .ok_or_else(|| format!("batch record missing output '{}'", score_node))?;
        let nm = node_v.as_obj().map_err(|e| e.0)?;
        let kind = nm
            .get("kind")
            .or_else(|| nm.get("status"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or("determined");
        match kind {
            "determined" => {
                let raw_val = nm.get("value").or_else(|| nm.get("num")).ok_or_else(|| {
                    format!("determined score node '{}' missing value", score_node)
                })?;
                let s = match raw_val {
                    JsonValue::Str(sv) => sv.clone(),
                    JsonValue::Int(n) => n.to_string(),
                    JsonValue::Object(vm) => vm
                        .get("exact")
                        .or_else(|| vm.get("value"))
                        .and_then(|v| v.as_str().ok())
                        .ok_or_else(|| {
                            format!(
                                "score node '{}' value object missing exact string",
                                score_node
                            )
                        })?
                        .to_string(),
                    _ => {
                        return Err(format!(
                            "score node '{}' is not numeric (got {:?})",
                            score_node, raw_val
                        ))
                    }
                };
                let r = ExactRat::parse_exact(&s)?;
                out.push(EvalRow {
                    expected_label: exp_lbl,
                    status: "determined".to_string(),
                    score: Some(r),
                });
            }
            "unresolved" => out.push(EvalRow {
                expected_label: exp_lbl,
                status: "unresolved".to_string(),
                score: None,
            }),
            "outside_scope" | "outsideScope" => out.push(EvalRow {
                expected_label: exp_lbl,
                status: "outside_scope".to_string(),
                score: None,
            }),
            other => {
                return Err(format!(
                    "unexpected batch output status '{}' for '{}'",
                    other, score_node
                ))
            }
        }
    }
    Ok(out)
}

/// Runs exact rational split conformal calibration (Mondrian `class` or `marginal`) and optional
/// held-out test coverage & triage evaluation with built-in canonical row-hash leakage checking.
pub fn run_conformal(
    graphula_bin: &str,
    input_path: &Path,
    calib_path: &Path,
    test_path: Option<&Path>,
    opts: &ConformalOptions,
) -> Result<JsonValue, String> {
    validate_key("score_node", &opts.score_node)?;
    validate_key("label_node", &opts.label_node)?;
    validate_exact_scalar(&opts.alpha)
        .map_err(|e| format!("invalid --alpha '{}': {}", opts.alpha, e))?;
    let alpha = ExactRat::parse_exact(&opts.alpha)?;
    let min_rows = conformal_min_rows(&alpha)?;

    if opts.negative_class.trim().is_empty()
        || opts.positive_class.trim().is_empty()
        || opts.negative_class == opts.positive_class
    {
        return Err("conformal requires two distinct non-empty class labels".to_string());
    }

    let leakage = if let Some(tp) = test_path {
        let rep = check_jsonl_overlap(calib_path, tp)?;
        if opts.fail_on_overlap && rep.has_overlap() {
            return Err(format!(
                "data leakage detected: {} rows in {} overlap calibration set {}",
                rep.exact_overlap_count,
                tp.display(),
                calib_path.display()
            ));
        }
        Some(rep)
    } else {
        None
    };

    let resolved = resolve_to_graphula_v1(input_path)?;
    let calib_rows = evaluate_labeled_scores(
        graphula_bin,
        &resolved.path,
        calib_path,
        &opts.score_node,
        &opts.label_node,
        opts.strict_missing,
    )?;

    let mut neg_nc = Vec::new();
    let mut pos_nc = Vec::new();
    let mut all_nc = Vec::new();
    let mut cal_unresolved = 0usize;
    let mut cal_oos = 0usize;
    let mut cal_other_labels = 0usize;

    for row in &calib_rows {
        match row.status.as_str() {
            "unresolved" => {
                cal_unresolved += 1;
                continue;
            }
            "outside_scope" => {
                cal_oos += 1;
                continue;
            }
            _ => {}
        }
        let score = row.score.as_ref().unwrap();
        if row.expected_label == opts.negative_class {
            // Higher score is less consistent with negative class -> nonconformity = +score
            neg_nc.push(score.clone());
            all_nc.push(score.clone());
        } else if row.expected_label == opts.positive_class {
            // Lower score is less consistent with positive class -> nonconformity = -score
            let nc = score.negate();
            pos_nc.push(nc.clone());
            all_nc.push(nc);
        } else {
            cal_other_labels += 1;
        }
    }

    let (neg_thr, pos_thr) = match opts.mode {
        ConformalMode::Class => {
            let (rk_n, all_n, q_n) = fit_quantile(neg_nc.clone(), &alpha)?;
            let (rk_p, all_p, q_p) = fit_quantile(pos_nc.clone(), &alpha)?;
            (
                ClassThreshold {
                    class_name: opts.negative_class.clone(),
                    calibration_rows: neg_nc.len(),
                    rank: rk_n,
                    all_included: all_n,
                    score_cutoff: q_n.clone(),
                    q_nonconformity: q_n,
                },
                ClassThreshold {
                    class_name: opts.positive_class.clone(),
                    calibration_rows: pos_nc.len(),
                    rank: rk_p,
                    all_included: all_p,
                    score_cutoff: q_p.as_ref().map(|q| q.negate()),
                    q_nonconformity: q_p,
                },
            )
        }
        ConformalMode::Marginal => {
            let (rk, all_flag, q) = fit_quantile(all_nc.clone(), &alpha)?;
            (
                ClassThreshold {
                    class_name: opts.negative_class.clone(),
                    calibration_rows: all_nc.len(),
                    rank: rk,
                    all_included: all_flag,
                    score_cutoff: q.clone(),
                    q_nonconformity: q.clone(),
                },
                ClassThreshold {
                    class_name: opts.positive_class.clone(),
                    calibration_rows: all_nc.len(),
                    rank: rk,
                    all_included: all_flag,
                    score_cutoff: q.as_ref().map(|r| r.negate()),
                    q_nonconformity: q,
                },
            )
        }
    };

    let mut thresholds_json = Vec::new();
    for (thr, direction) in [(&neg_thr, "<="), (&pos_thr, ">=")] {
        thresholds_json.push(obj(vec![
            ("class", jstr(&thr.class_name)),
            (
                "calibration_rows",
                JsonValue::Int(thr.calibration_rows as i128),
            ),
            ("rank", JsonValue::Int(thr.rank as i128)),
            ("all_included", JsonValue::Bool(thr.all_included)),
            ("include_rule", jstr(format!("score {} cutoff", direction))),
            (
                "score_cutoff_exact",
                thr.score_cutoff
                    .as_ref()
                    .map(|r| jstr(r.to_exact_string()))
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "score_cutoff_decimal",
                thr.score_cutoff
                    .as_ref()
                    .map(|r| jstr(r.to_decimal_approx(6)))
                    .unwrap_or(JsonValue::Null),
            ),
        ]));
    }

    let test_eval_json = if let Some(tp) = test_path {
        let test_rows = evaluate_labeled_scores(
            graphula_bin,
            &resolved.path,
            tp,
            &opts.score_node,
            &opts.label_node,
            opts.strict_missing,
        )?;
        let mut total_det = 0usize;
        let mut covered_all = 0usize;
        let mut neg_total = 0usize;
        let mut neg_cov = 0usize;
        let mut pos_total = 0usize;
        let mut pos_cov = 0usize;
        let mut singleton_neg = 0usize;
        let mut singleton_neg_true = 0usize;
        let mut singleton_pos = 0usize;
        let mut singleton_pos_true = 0usize;
        let mut ambiguous_both = 0usize;
        let mut empty_sets = 0usize;
        let mut test_unresolved = 0usize;
        let mut test_oos = 0usize;
        let mut test_other_labels = 0usize;

        for row in &test_rows {
            match row.status.as_str() {
                "unresolved" => {
                    test_unresolved += 1;
                    continue;
                }
                "outside_scope" => {
                    test_oos += 1;
                    continue;
                }
                _ => {}
            }
            let score = row.score.as_ref().unwrap();
            let in_neg = neg_thr.all_included
                || neg_thr
                    .score_cutoff
                    .as_ref()
                    .map(|c| score <= c)
                    .unwrap_or(true);
            let in_pos = pos_thr.all_included
                || pos_thr
                    .score_cutoff
                    .as_ref()
                    .map(|c| score >= c)
                    .unwrap_or(true);

            let is_neg = row.expected_label == opts.negative_class;
            let is_pos = row.expected_label == opts.positive_class;
            if is_neg {
                total_det += 1;
                neg_total += 1;
                if in_neg {
                    neg_cov += 1;
                    covered_all += 1;
                }
            } else if is_pos {
                total_det += 1;
                pos_total += 1;
                if in_pos {
                    pos_cov += 1;
                    covered_all += 1;
                }
            } else {
                test_other_labels += 1;
                continue;
            }

            match (in_neg, in_pos) {
                (true, false) => {
                    singleton_neg += 1;
                    if is_neg {
                        singleton_neg_true += 1;
                    }
                }
                (false, true) => {
                    singleton_pos += 1;
                    if is_pos {
                        singleton_pos_true += 1;
                    }
                }
                (true, true) => ambiguous_both += 1,
                (false, false) => empty_sets += 1,
            }
        }

        let mut class_cov = BTreeMap::new();
        class_cov.insert(
            opts.negative_class.clone(),
            ratio_summary(neg_cov, neg_total),
        );
        class_cov.insert(
            opts.positive_class.clone(),
            ratio_summary(pos_cov, pos_total),
        );

        let mut singletons = BTreeMap::new();
        singletons.insert(
            opts.negative_class.clone(),
            obj(vec![
                ("count", JsonValue::Int(singleton_neg as i128)),
                ("truly_class", JsonValue::Int(singleton_neg_true as i128)),
                ("purity", ratio_summary(singleton_neg_true, singleton_neg)),
            ]),
        );
        singletons.insert(
            opts.positive_class.clone(),
            obj(vec![
                ("count", JsonValue::Int(singleton_pos as i128)),
                ("truly_class", JsonValue::Int(singleton_pos_true as i128)),
                ("purity", ratio_summary(singleton_pos_true, singleton_pos)),
            ]),
        );

        obj(vec![
            ("evaluated_determined", JsonValue::Int(total_det as i128)),
            ("unresolved", JsonValue::Int(test_unresolved as i128)),
            ("outside_scope", JsonValue::Int(test_oos as i128)),
            ("other_labels", JsonValue::Int(test_other_labels as i128)),
            ("overall_coverage", ratio_summary(covered_all, total_det)),
            ("per_class_coverage", JsonValue::Object(class_cov)),
            ("singletons", JsonValue::Object(singletons)),
            (
                "ambiguous_multi_class",
                JsonValue::Int(ambiguous_both as i128),
            ),
            ("empty_sets", JsonValue::Int(empty_sets as i128)),
        ])
    } else {
        JsonValue::Null
    };

    let promised = ExactRat::one().sub(&alpha);
    Ok(obj(vec![
        ("schema", jstr(CONFORMAL_SCHEMA_V1)),
        ("graph_id", jstr(&resolved.graph_id)),
        ("source_schema", jstr(&resolved.source_schema)),
        ("mode", jstr(opts.mode.as_str())),
        ("alpha_exact", jstr(alpha.to_exact_string())),
        ("promised_coverage_exact", jstr(promised.to_exact_string())),
        (
            "promised_coverage_decimal",
            jstr(promised.to_decimal_approx(6)),
        ),
        (
            "min_rows_for_finite_threshold",
            JsonValue::Int(min_rows as i128),
        ),
        ("score_node", jstr(&opts.score_node)),
        ("label_node", jstr(&opts.label_node)),
        (
            "calibration_total_rows",
            JsonValue::Int(calib_rows.len() as i128),
        ),
        (
            "calibration_unresolved",
            JsonValue::Int(cal_unresolved as i128),
        ),
        ("calibration_outside_scope", JsonValue::Int(cal_oos as i128)),
        (
            "calibration_other_labels",
            JsonValue::Int(cal_other_labels as i128),
        ),
        ("thresholds", JsonValue::Array(thresholds_json)),
        (
            "leakage_check",
            leakage.map(|l| l.to_json()).unwrap_or(JsonValue::Null),
        ),
        ("test_evaluation", test_eval_json),
    ]))
}

fn ratio_summary(num: usize, den: usize) -> JsonValue {
    if den == 0 {
        return obj(vec![
            ("covered", JsonValue::Int(0)),
            ("total", JsonValue::Int(0)),
            ("exact", JsonValue::Null),
            ("decimal", JsonValue::Null),
        ]);
    }
    let r = ExactRat::from_u128_ratio(num as u128, den as u128).unwrap();
    obj(vec![
        ("covered", JsonValue::Int(num as i128)),
        ("total", JsonValue::Int(den as i128)),
        ("exact", jstr(r.to_exact_string())),
        ("decimal", jstr(r.to_decimal_approx(6))),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_conformal_rank_matches_integer_math_without_float_nudge() {
        let a01 = ExactRat::parse_exact("1/10").unwrap();
        // (9 + 1) * 9/10 = 9 -> finite at n = 9!
        assert_eq!(exact_conformal_rank(9, &a01).unwrap(), 9);
        // (8 + 1) * 9/10 = 81/10 -> ceil = 9 > 8 (unbounded)
        assert_eq!(exact_conformal_rank(8, &a01).unwrap(), 9);
        assert_eq!(conformal_min_rows(&a01).unwrap(), 9);

        let a001 = ExactRat::parse_exact("1/100").unwrap();
        assert_eq!(conformal_min_rows(&a001).unwrap(), 99);
        assert_eq!(exact_conformal_rank(99, &a001).unwrap(), 99);

        // Exact boundary where float64 90.00000000000001 would misfire without exact arithmetic:
        assert_eq!(exact_conformal_rank(99, &a01).unwrap(), 90);
    }
}
