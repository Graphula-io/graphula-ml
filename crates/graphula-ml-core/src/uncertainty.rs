//! Exact rational uncertainty propagation over 1D/2D noise boxes and
//! piecewise-constant probability histograms (`graphula.ml.uncertainty/v1`).
//!
//! Computes exact verdict probability distributions, exact flip probabilities,
//! and guaranteed worst-case reachable verdicts by integrating over exact
//! `graphula atlas` / `atlas2d` regime partitions — zero Monte Carlo noise,
//! zero IEEE-754 floats.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::driver::{resolve_to_graphula_v1, run_graphula_json, validate_key};
use crate::exact::ExactRat;
use crate::json::{jstr, obj, parse_json, validate_exact_scalar, JsonValue};

pub const DIST_SCHEMA_V1: &str = "graphula.ml.dist/v1";
pub const UNCERTAINTY_SCHEMA_V1: &str = "graphula.ml.uncertainty/v1";
pub const MAX_DIST_BUCKETS: usize = 1024;

#[derive(Debug, Clone)]
pub enum UncertaintyInput {
    Box1D {
        axis: String,
        at: String,
        radius: String,
    },
    Histogram1D {
        dist_path: PathBuf,
    },
    Box2D {
        axis_x: String,
        at_x: String,
        radius_x: String,
        axis_y: String,
        at_y: String,
        radius_y: String,
    },
}

#[derive(Debug, Clone)]
struct HistBucket {
    lo: ExactRat,
    hi: ExactRat,
    weight: ExactRat,
}

#[derive(Debug, Clone)]
struct ParsedDist {
    axis: String,
    buckets: Vec<HistBucket>,
    total_weight: ExactRat,
    min_lo: ExactRat,
    max_hi: ExactRat,
    weighted_mean: ExactRat,
}

/// Evaluates exact rational verdict probabilities over a 1D noise box, 1D histogram, or 2D noise box.
pub fn analyze_uncertainty(
    graphula_bin: &str,
    input_path: &Path,
    spec: &UncertaintyInput,
    output_node: &str,
    params: &[(String, String)],
    circumstances: &[(String, String)],
    strict_missing: bool,
) -> Result<JsonValue, String> {
    if output_node.trim().is_empty() {
        return Err("uncertainty requires non-empty --output node".to_string());
    }
    for (k, _) in params {
        validate_key("param", k)?;
    }
    for (k, _) in circumstances {
        validate_key("circumstance", k)?;
    }

    let resolved = resolve_to_graphula_v1(input_path)?;
    match spec {
        UncertaintyInput::Box1D { axis, at, radius } => run_box_1d(
            graphula_bin,
            &resolved,
            axis,
            at,
            radius,
            output_node,
            params,
            circumstances,
            strict_missing,
        ),
        UncertaintyInput::Histogram1D { dist_path } => run_histogram_1d(
            graphula_bin,
            &resolved,
            dist_path,
            output_node,
            params,
            circumstances,
            strict_missing,
        ),
        UncertaintyInput::Box2D {
            axis_x,
            at_x,
            radius_x,
            axis_y,
            at_y,
            radius_y,
        } => run_box_2d(
            graphula_bin,
            &resolved,
            axis_x,
            at_x,
            radius_x,
            axis_y,
            at_y,
            radius_y,
            output_node,
            params,
            circumstances,
            strict_missing,
        ),
    }
}

fn find_declared_bounds(
    resolved: &crate::driver::ResolvedGraph,
    axis: &str,
) -> Result<(ExactRat, ExactRat), String> {
    let (_, lo_s, hi_s) = resolved
        .declared_params
        .iter()
        .find(|(n, _, _)| n == axis)
        .ok_or_else(|| format!("axis '{}' is not declared in {}", axis, resolved.graph_id))?;
    let lo = ExactRat::parse_exact(lo_s)?;
    let hi = ExactRat::parse_exact(hi_s)?;
    if lo >= hi {
        return Err(format!(
            "axis '{}' has degenerate domain [{}, {}]",
            axis, lo_s, hi_s
        ));
    }
    Ok((lo, hi))
}

/// Extracts a canonical outcome label from a `graphula` output node JSON payload.
/// Preserves `<unresolved>` and `<outside_scope>` explicitly (matching Graphula's camelCase `"outsideScope"`).
/// For `atlas` / `atlas2d` regime outputs, inspects `formula` FIRST so non-constant numeric
/// formulas fail closed instead of misreporting a polygon's interior `at_witness` value.
fn extract_outcome_label(val: &JsonValue, node_name: &str) -> Result<String, String> {
    let m = val
        .as_obj()
        .map_err(|_| format!("invalid output object for node '{}'", node_name))?;
    // `eval` puts `status` at top level; `atlas` / `atlas2d` provide `formula` describing the whole regime.
    let (inner, is_regime_formula) = if m.contains_key("status") {
        (m, false)
    } else if let Some(fm) = m.get("formula").and_then(|v| v.as_obj().ok()) {
        (fm, true)
    } else {
        return Err(format!(
            "output '{}' missing 'status' or 'formula'",
            node_name
        ));
    };

    let status = inner
        .get("status")
        .and_then(|v| v.as_str().ok())
        .ok_or_else(|| format!("output '{}' missing string 'status'", node_name))?;
    match status {
        "unresolved" => Ok("<unresolved>".to_string()),
        "outsideScope" | "outside_scope" => Ok("<outside_scope>".to_string()),
        "determined" => {
            if let Some(sym) = inner.get("sym").and_then(|v| v.as_str().ok()) {
                return Ok(sym.to_string());
            }
            if !is_regime_formula {
                if let Some(num) = inner.get("value").and_then(|v| v.as_str().ok()) {
                    return Ok(num.to_string());
                }
            }
            // For regime formulas, accept numeric outputs ONLY when mathematically constant across the entire regime:
            // 1D (`slope == "0"`) or 2D (`slope_x == "0" && slope_y == "0"`).
            if inner.get("type").and_then(|v| v.as_str().ok()) == Some("num") {
                let is_const_1d = inner.get("slope").and_then(|v| v.as_str().ok()) == Some("0");
                let is_const_2d = inner.get("slope_x").and_then(|v| v.as_str().ok()) == Some("0")
                    && inner.get("slope_y").and_then(|v| v.as_str().ok()) == Some("0");
                if is_const_1d || is_const_2d {
                    if let Some(c) = inner.get("intercept").and_then(|v| v.as_str().ok()) {
                        return Ok(c.to_string());
                    }
                }
                if let Some(val_s) = inner.get("value").and_then(|v| v.as_str().ok()) {
                    if !inner.contains_key("slope")
                        && !inner.contains_key("slope_x")
                        && !inner.contains_key("slope_y")
                    {
                        return Ok(val_s.to_string());
                    }
                }
            }
            Err(format!(
                "output '{}' varies continuously across a regime; uncertainty requires a categorical or piecewise-constant output node",
                node_name
            ))
        }
        other => Err(format!(
            "unsupported output status '{}' on '{}'",
            other, node_name
        )),
    }
}

fn eval_nominal_outcome(
    graphula_bin: &str,
    graph_path: &Path,
    output_node: &str,
    base_params: &[(String, String)],
    override_params: &[(&str, String)],
    circumstances: &[(String, String)],
    strict_missing: bool,
) -> Result<String, String> {
    let mut args = vec![
        "eval".to_string(),
        graph_path.to_string_lossy().into_owned(),
    ];
    for (k, v) in circumstances {
        args.push("--circumstance".to_string());
        args.push(format!("{}={}", k, v));
    }
    let override_names: BTreeSet<&str> = override_params.iter().map(|(k, _)| *k).collect();
    for (k, v) in base_params {
        if !override_names.contains(k.as_str()) {
            args.push("--param".to_string());
            args.push(format!("{}={}", k, v));
        }
    }
    for (k, v) in override_params {
        args.push("--param".to_string());
        args.push(format!("{}={}", k, v));
    }
    if strict_missing {
        args.push("--strict-missing".to_string());
    }
    args.push("--output".to_string());
    args.push(output_node.to_string());
    args.push("--json".to_string());

    let ej = run_graphula_json(graphula_bin, &args)?;
    let out_val = ej
        .as_obj()
        .ok()
        .and_then(|m| m.get("outputs"))
        .and_then(|v| v.as_obj().ok())
        .and_then(|o| o.get(output_node))
        .ok_or_else(|| format!("graphula eval missing output '{}'", output_node))?;
    extract_outcome_label(out_val, output_node)
}

fn classify_robustness(flip_prob: &ExactRat, reachable_count: usize) -> &'static str {
    let five_pct = ExactRat::parse_exact("1/20").unwrap();
    let twenty_five_pct = ExactRat::parse_exact("1/4").unwrap();
    if flip_prob.is_zero() && reachable_count <= 1 {
        "CERTAIN"
    } else if flip_prob <= &five_pct {
        "ROBUST"
    } else if flip_prob <= &twenty_five_pct {
        "UNCERTAIN"
    } else {
        "FRAGILE"
    }
}

#[allow(clippy::too_many_arguments)]
fn build_uncertainty_report(
    resolved: &crate::driver::ResolvedGraph,
    mode: &str,
    output_node: &str,
    nominal_outcome: &str,
    box_clamped: bool,
    domain_summary: JsonValue,
    probs: BTreeMap<String, (ExactRat, i128)>,
    reachable: BTreeSet<String>,
) -> Result<JsonValue, String> {
    let mut total = ExactRat::zero();
    for (p, _) in probs.values() {
        total = total.add(p);
    }
    if total != ExactRat::one() {
        return Err(format!(
            "internal soundness error: exact verdict probabilities summed to {} instead of 1",
            total.to_exact_string()
        ));
    }

    let nominal_prob = probs
        .get(nominal_outcome)
        .map(|(p, _)| p.clone())
        .unwrap_or_else(ExactRat::zero);
    let flip_prob = ExactRat::one().sub(&nominal_prob);
    let robustness = classify_robustness(&flip_prob, reachable.len());

    let prob_rows: Vec<JsonValue> = probs
        .into_iter()
        .map(|(outcome, (p, count))| {
            obj(vec![
                ("outcome", jstr(outcome)),
                ("probability_exact", jstr(p.to_exact_string())),
                ("probability_decimal", jstr(p.to_decimal_approx(6))),
                ("regime_count", JsonValue::Int(count)),
            ])
        })
        .collect();
    let reachable_arr: Vec<JsonValue> = reachable.into_iter().map(jstr).collect();

    Ok(obj(vec![
        ("schema", jstr(UNCERTAINTY_SCHEMA_V1)),
        ("graph_id", jstr(&resolved.graph_id)),
        ("source_schema", jstr(&resolved.source_schema)),
        ("mode", jstr(mode)),
        ("output", jstr(output_node)),
        ("nominal_outcome", jstr(nominal_outcome)),
        ("box_clamped", JsonValue::Bool(box_clamped)),
        ("domain", domain_summary),
        ("verdict_probabilities", JsonValue::Array(prob_rows)),
        ("flip_probability_exact", jstr(flip_prob.to_exact_string())),
        (
            "flip_probability_decimal",
            jstr(flip_prob.to_decimal_approx(6)),
        ),
        ("reachable_outcomes", JsonValue::Array(reachable_arr)),
        ("robustness", jstr(robustness)),
    ]))
}

#[allow(clippy::too_many_arguments)]
fn run_box_1d(
    graphula_bin: &str,
    resolved: &crate::driver::ResolvedGraph,
    axis: &str,
    at_s: &str,
    radius_s: &str,
    output_node: &str,
    params: &[(String, String)],
    circumstances: &[(String, String)],
    strict_missing: bool,
) -> Result<JsonValue, String> {
    validate_key("axis", axis)?;
    validate_exact_scalar(at_s).map_err(|e| format!("invalid --at '{}': {}", at_s, e))?;
    validate_exact_scalar(radius_s)
        .map_err(|e| format!("invalid --radius '{}': {}", radius_s, e))?;
    let (dom_lo, dom_hi) = find_declared_bounds(resolved, axis)?;
    let at = ExactRat::parse_exact(at_s)?;
    let radius = ExactRat::parse_exact(radius_s)?;
    if !radius.is_positive() {
        return Err(format!("--radius must be > 0, got '{}'", radius_s));
    }
    if at < dom_lo || at > dom_hi {
        return Err(format!(
            "nominal --at {} outside declared domain [{}, {}] for '{}'",
            at, dom_lo, dom_hi, axis
        ));
    }

    let raw_lo = at.sub(&radius);
    let raw_hi = at.add(&radius);
    let box_lo = if raw_lo < dom_lo {
        dom_lo.clone()
    } else {
        raw_lo.clone()
    };
    let box_hi = if raw_hi > dom_hi {
        dom_hi.clone()
    } else {
        raw_hi.clone()
    };
    let clamped = box_lo != raw_lo || box_hi != raw_hi;
    let span = box_hi.sub(&box_lo);
    if !span.is_positive() {
        return Err(format!(
            "clamped uncertainty interval [{}, {}] has zero width",
            box_lo, box_hi
        ));
    }

    let nominal = eval_nominal_outcome(
        graphula_bin,
        &resolved.path,
        output_node,
        params,
        &[(axis, at.to_exact_string())],
        circumstances,
        strict_missing,
    )?;

    let mut aargs = vec![
        "atlas".to_string(),
        resolved.path.to_string_lossy().into_owned(),
        "--axis".to_string(),
        axis.to_string(),
        "--min".to_string(),
        box_lo.to_exact_string(),
        "--max".to_string(),
        box_hi.to_exact_string(),
    ];
    for (k, v) in circumstances {
        aargs.push("--circumstance".to_string());
        aargs.push(format!("{}={}", k, v));
    }
    for (k, v) in params {
        if k != axis {
            aargs.push("--param".to_string());
            aargs.push(format!("{}={}", k, v));
        }
    }
    if strict_missing {
        aargs.push("--strict-missing".to_string());
    }
    aargs.push("--output".to_string());
    aargs.push(output_node.to_string());
    aargs.push("--json".to_string());

    let aj = run_graphula_json(graphula_bin, &aargs)?;
    let regimes = aj
        .as_obj()
        .ok()
        .and_then(|m| m.get("regimes"))
        .and_then(|v| v.as_arr().ok())
        .ok_or_else(|| "graphula atlas output missing 'regimes' array".to_string())?;

    let mut probs: BTreeMap<String, (ExactRat, i128)> = BTreeMap::new();
    let mut reachable = BTreeSet::new();
    for reg in regimes {
        let rm = reg.as_obj().map_err(|e| e.0)?;
        let iv = rm
            .get("interval")
            .and_then(|v| v.as_obj().ok())
            .ok_or_else(|| "atlas regime missing 'interval'".to_string())?;
        let r_lo = ExactRat::parse_exact(
            iv.get("lo")
                .and_then(|v| v.as_str().ok())
                .ok_or("regime interval missing 'lo'")?,
        )?;
        let r_hi = ExactRat::parse_exact(
            iv.get("hi")
                .and_then(|v| v.as_str().ok())
                .ok_or("regime interval missing 'hi'")?,
        )?;
        let out_v = rm
            .get("outputs")
            .and_then(|v| v.as_obj().ok())
            .and_then(|o| o.get(output_node))
            .ok_or_else(|| format!("atlas regime missing output '{}'", output_node))?;
        let label = extract_outcome_label(out_v, output_node)?;
        reachable.insert(label.clone());
        let width = r_hi.sub(&r_lo);
        if width.is_positive() {
            let frac = width.div(&span)?;
            let entry = probs.entry(label).or_insert_with(|| (ExactRat::zero(), 0));
            entry.0 = entry.0.add(&frac);
            entry.1 += 1;
        }
    }

    let domain_summary = obj(vec![
        ("axis", jstr(axis)),
        ("at", jstr(at.to_exact_string())),
        ("radius", jstr(radius.to_exact_string())),
        ("lo", jstr(box_lo.to_exact_string())),
        ("hi", jstr(box_hi.to_exact_string())),
    ]);
    build_uncertainty_report(
        resolved,
        "1d_box",
        output_node,
        &nominal,
        clamped,
        domain_summary,
        probs,
        reachable,
    )
}

fn parse_dist_file(
    dist_path: &Path,
    resolved: &crate::driver::ResolvedGraph,
) -> Result<ParsedDist, String> {
    let raw = fs::read_to_string(dist_path)
        .map_err(|e| format!("failed reading {}: {}", dist_path.display(), e))?;
    let val = parse_json(&raw).map_err(|e| format!("dist JSON parse error: {}", e))?;
    let m = val.as_obj().map_err(|e| e.0)?;
    let schema = m
        .get("schema")
        .and_then(|v| v.as_str().ok())
        .ok_or_else(|| "dist file missing string 'schema'".to_string())?;
    if schema != DIST_SCHEMA_V1 {
        return Err(format!(
            "unsupported dist schema '{}'; expected '{}'",
            schema, DIST_SCHEMA_V1
        ));
    }
    let axis = m
        .get("axis")
        .and_then(|v| v.as_str().ok())
        .ok_or_else(|| "dist file missing string 'axis'".to_string())?
        .to_string();
    validate_key("axis", &axis)?;
    let (dom_lo, dom_hi) = find_declared_bounds(resolved, &axis)?;

    let b_arr = m
        .get("buckets")
        .and_then(|v| v.as_arr().ok())
        .ok_or_else(|| "dist file missing 'buckets' array".to_string())?;
    if b_arr.is_empty() {
        return Err("dist 'buckets' must not be empty".to_string());
    }
    if b_arr.len() > MAX_DIST_BUCKETS {
        return Err(format!(
            "dist 'buckets' count {} exceeds maximum {}",
            b_arr.len(),
            MAX_DIST_BUCKETS
        ));
    }

    let mut buckets = Vec::with_capacity(b_arr.len());
    let mut total_weight = ExactRat::zero();
    for (idx, item) in b_arr.iter().enumerate() {
        let bm = item
            .as_obj()
            .map_err(|_| format!("bucket {} must be an object", idx))?;
        let lo_s = bm
            .get("lo")
            .ok_or_else(|| format!("bucket {} missing 'lo'", idx))?
            .as_exact_scalar_str()
            .map_err(|e| format!("bucket {} 'lo': {}", idx, e))?;
        let hi_s = bm
            .get("hi")
            .ok_or_else(|| format!("bucket {} missing 'hi'", idx))?
            .as_exact_scalar_str()
            .map_err(|e| format!("bucket {} 'hi': {}", idx, e))?;
        let w_s = bm
            .get("weight")
            .ok_or_else(|| format!("bucket {} missing 'weight'", idx))?
            .as_exact_scalar_str()
            .map_err(|e| format!("bucket {} 'weight': {}", idx, e))?;
        let lo = ExactRat::parse_exact(&lo_s)?;
        let hi = ExactRat::parse_exact(&hi_s)?;
        let weight = ExactRat::parse_exact(&w_s)?;
        if lo >= hi {
            return Err(format!(
                "bucket {} must satisfy lo ({}) < hi ({})",
                idx, lo, hi
            ));
        }
        if lo < dom_lo || hi > dom_hi {
            return Err(format!(
                "bucket {} [{}, {}] lies outside declared domain [{}, {}] for '{}'",
                idx, lo, hi, dom_lo, dom_hi, axis
            ));
        }
        if !weight.is_positive() {
            return Err(format!("bucket {} weight must be > 0, got {}", idx, weight));
        }
        total_weight = total_weight.add(&weight);
        buckets.push(HistBucket { lo, hi, weight });
    }

    buckets.sort_by(|a, b| a.lo.cmp(&b.lo).then_with(|| a.hi.cmp(&b.hi)));
    for pair in buckets.windows(2) {
        if pair[0].hi > pair[1].lo {
            return Err(format!(
                "overlapping histogram buckets [{}, {}] and [{}, {}]",
                pair[0].lo, pair[0].hi, pair[1].lo, pair[1].hi
            ));
        }
    }

    let min_lo = buckets.first().unwrap().lo.clone();
    let max_hi = buckets.last().unwrap().hi.clone();
    let two = ExactRat::from_int(2);
    let mut mean_num = ExactRat::zero();
    for b in &buckets {
        let mid = b.lo.add(&b.hi).div(&two)?;
        mean_num = mean_num.add(&mid.mul(&b.weight));
    }
    let weighted_mean = mean_num.div(&total_weight)?;

    Ok(ParsedDist {
        axis,
        buckets,
        total_weight,
        min_lo,
        max_hi,
        weighted_mean,
    })
}

fn run_histogram_1d(
    graphula_bin: &str,
    resolved: &crate::driver::ResolvedGraph,
    dist_path: &Path,
    output_node: &str,
    params: &[(String, String)],
    circumstances: &[(String, String)],
    strict_missing: bool,
) -> Result<JsonValue, String> {
    let dist = parse_dist_file(dist_path, resolved)?;
    let nominal = eval_nominal_outcome(
        graphula_bin,
        &resolved.path,
        output_node,
        params,
        &[(dist.axis.as_str(), dist.weighted_mean.to_exact_string())],
        circumstances,
        strict_missing,
    )?;

    let mut aargs = vec![
        "atlas".to_string(),
        resolved.path.to_string_lossy().into_owned(),
        "--axis".to_string(),
        dist.axis.clone(),
        "--min".to_string(),
        dist.min_lo.to_exact_string(),
        "--max".to_string(),
        dist.max_hi.to_exact_string(),
    ];
    for (k, v) in circumstances {
        aargs.push("--circumstance".to_string());
        aargs.push(format!("{}={}", k, v));
    }
    for (k, v) in params {
        if k != &dist.axis {
            aargs.push("--param".to_string());
            aargs.push(format!("{}={}", k, v));
        }
    }
    if strict_missing {
        aargs.push("--strict-missing".to_string());
    }
    aargs.push("--output".to_string());
    aargs.push(output_node.to_string());
    aargs.push("--json".to_string());

    let aj = run_graphula_json(graphula_bin, &aargs)?;
    let regimes = aj
        .as_obj()
        .ok()
        .and_then(|m| m.get("regimes"))
        .and_then(|v| v.as_arr().ok())
        .ok_or_else(|| "graphula atlas output missing 'regimes' array".to_string())?;

    let mut probs: BTreeMap<String, (ExactRat, i128)> = BTreeMap::new();
    let mut reachable = BTreeSet::new();

    for reg in regimes {
        let rm = reg.as_obj().map_err(|e| e.0)?;
        let iv = rm
            .get("interval")
            .and_then(|v| v.as_obj().ok())
            .ok_or_else(|| "atlas regime missing 'interval'".to_string())?;
        let r_lo = ExactRat::parse_exact(
            iv.get("lo")
                .and_then(|v| v.as_str().ok())
                .ok_or("regime interval missing 'lo'")?,
        )?;
        let r_hi = ExactRat::parse_exact(
            iv.get("hi")
                .and_then(|v| v.as_str().ok())
                .ok_or("regime interval missing 'hi'")?,
        )?;
        let out_v = rm
            .get("outputs")
            .and_then(|v| v.as_obj().ok())
            .and_then(|o| o.get(output_node))
            .ok_or_else(|| format!("atlas regime missing output '{}'", output_node))?;
        let label = extract_outcome_label(out_v, output_node)?;

        let mut reg_mass = ExactRat::zero();
        let mut touches_bucket = false;
        for b in &dist.buckets {
            let ov_lo = if r_lo > b.lo { &r_lo } else { &b.lo };
            let ov_hi = if r_hi < b.hi { &r_hi } else { &b.hi };
            if ov_lo < ov_hi {
                touches_bucket = true;
                let ov_len = ov_hi.sub(ov_lo);
                let b_len = b.hi.sub(&b.lo);
                let b_prob = b.weight.div(&dist.total_weight)?;
                let contrib = b_prob.mul(&ov_len.div(&b_len)?);
                reg_mass = reg_mass.add(&contrib);
            } else if r_lo == r_hi && r_lo >= b.lo && r_lo <= b.hi {
                touches_bucket = true;
            }
        }
        if touches_bucket {
            reachable.insert(label.clone());
        }
        if reg_mass.is_positive() {
            let entry = probs.entry(label).or_insert_with(|| (ExactRat::zero(), 0));
            entry.0 = entry.0.add(&reg_mass);
            entry.1 += 1;
        }
    }

    let domain_summary = obj(vec![
        ("axis", jstr(&dist.axis)),
        ("bucket_count", JsonValue::Int(dist.buckets.len() as i128)),
        ("lo", jstr(dist.min_lo.to_exact_string())),
        ("hi", jstr(dist.max_hi.to_exact_string())),
        ("weighted_mean", jstr(dist.weighted_mean.to_exact_string())),
    ]);
    build_uncertainty_report(
        resolved,
        "1d_histogram",
        output_node,
        &nominal,
        false,
        domain_summary,
        probs,
        reachable,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_box_2d(
    graphula_bin: &str,
    resolved: &crate::driver::ResolvedGraph,
    axis_x: &str,
    at_x_s: &str,
    radius_x_s: &str,
    axis_y: &str,
    at_y_s: &str,
    radius_y_s: &str,
    output_node: &str,
    params: &[(String, String)],
    circumstances: &[(String, String)],
    strict_missing: bool,
) -> Result<JsonValue, String> {
    validate_key("axis-x", axis_x)?;
    validate_key("axis-y", axis_y)?;
    validate_exact_scalar(at_x_s).map_err(|e| format!("invalid --at-x '{}': {}", at_x_s, e))?;
    validate_exact_scalar(radius_x_s)
        .map_err(|e| format!("invalid --radius-x '{}': {}", radius_x_s, e))?;
    validate_exact_scalar(at_y_s).map_err(|e| format!("invalid --at-y '{}': {}", at_y_s, e))?;
    validate_exact_scalar(radius_y_s)
        .map_err(|e| format!("invalid --radius-y '{}': {}", radius_y_s, e))?;
    if axis_x == axis_y {
        return Err(format!(
            "--axis-x and --axis-y must be distinct, both were '{}'",
            axis_x
        ));
    }
    let (dom_x_lo, dom_x_hi) = find_declared_bounds(resolved, axis_x)?;
    let (dom_y_lo, dom_y_hi) = find_declared_bounds(resolved, axis_y)?;

    let at_x = ExactRat::parse_exact(at_x_s)?;
    let rx = ExactRat::parse_exact(radius_x_s)?;
    let at_y = ExactRat::parse_exact(at_y_s)?;
    let ry = ExactRat::parse_exact(radius_y_s)?;
    if !rx.is_positive() || !ry.is_positive() {
        return Err("--radius-x and --radius-y must both be > 0".to_string());
    }
    if at_x < dom_x_lo || at_x > dom_x_hi {
        return Err(format!(
            "nominal --at-x {} outside declared domain [{}, {}] for '{}'",
            at_x, dom_x_lo, dom_x_hi, axis_x
        ));
    }
    if at_y < dom_y_lo || at_y > dom_y_hi {
        return Err(format!(
            "nominal --at-y {} outside declared domain [{}, {}] for '{}'",
            at_y, dom_y_lo, dom_y_hi, axis_y
        ));
    }

    let raw_x_lo = at_x.sub(&rx);
    let raw_x_hi = at_x.add(&rx);
    let x_lo = if raw_x_lo < dom_x_lo {
        dom_x_lo.clone()
    } else {
        raw_x_lo.clone()
    };
    let x_hi = if raw_x_hi > dom_x_hi {
        dom_x_hi.clone()
    } else {
        raw_x_hi.clone()
    };

    let raw_y_lo = at_y.sub(&ry);
    let raw_y_hi = at_y.add(&ry);
    let y_lo = if raw_y_lo < dom_y_lo {
        dom_y_lo.clone()
    } else {
        raw_y_lo.clone()
    };
    let y_hi = if raw_y_hi > dom_y_hi {
        dom_y_hi.clone()
    } else {
        raw_y_hi.clone()
    };

    if x_lo >= x_hi || y_lo >= y_hi {
        return Err("clamped 2D uncertainty box has zero area".to_string());
    }
    let clamped = x_lo != raw_x_lo || x_hi != raw_x_hi || y_lo != raw_y_lo || y_hi != raw_y_hi;

    let nominal = eval_nominal_outcome(
        graphula_bin,
        &resolved.path,
        output_node,
        params,
        &[
            (axis_x, at_x.to_exact_string()),
            (axis_y, at_y.to_exact_string()),
        ],
        circumstances,
        strict_missing,
    )?;

    let mut aargs = vec![
        "atlas2d".to_string(),
        resolved.path.to_string_lossy().into_owned(),
        "--axis-x".to_string(),
        axis_x.to_string(),
        "--min-x".to_string(),
        x_lo.to_exact_string(),
        "--max-x".to_string(),
        x_hi.to_exact_string(),
        "--axis-y".to_string(),
        axis_y.to_string(),
        "--min-y".to_string(),
        y_lo.to_exact_string(),
        "--max-y".to_string(),
        y_hi.to_exact_string(),
    ];
    for (k, v) in circumstances {
        aargs.push("--circumstance".to_string());
        aargs.push(format!("{}={}", k, v));
    }
    for (k, v) in params {
        if k != axis_x && k != axis_y {
            aargs.push("--param".to_string());
            aargs.push(format!("{}={}", k, v));
        }
    }
    if strict_missing {
        aargs.push("--strict-missing".to_string());
    }
    aargs.push("--output".to_string());
    aargs.push(output_node.to_string());
    aargs.push("--json".to_string());

    let aj = run_graphula_json(graphula_bin, &aargs)?;
    let am = aj.as_obj().map_err(|e| e.0)?;
    if am
        .get("truncated")
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(false)
    {
        return Err(
            "graphula atlas2d truncated cells; exact 2D probability cannot be certified"
                .to_string(),
        );
    }
    let regimes = am
        .get("regimes")
        .and_then(|v| v.as_arr().ok())
        .ok_or_else(|| "graphula atlas2d output missing 'regimes' array".to_string())?;

    let mut probs: BTreeMap<String, (ExactRat, i128)> = BTreeMap::new();
    let mut reachable = BTreeSet::new();
    for reg in regimes {
        let rm = reg.as_obj().map_err(|e| e.0)?;
        let area_frac_s = rm
            .get("area_fraction")
            .and_then(|v| v.as_str().ok())
            .ok_or_else(|| "atlas2d regime missing 'area_fraction'".to_string())?;
        let area_frac = ExactRat::parse_exact(area_frac_s)?;
        let out_v = rm
            .get("outputs")
            .and_then(|v| v.as_obj().ok())
            .and_then(|o| o.get(output_node))
            .ok_or_else(|| format!("atlas2d regime missing output '{}'", output_node))?;
        let label = extract_outcome_label(out_v, output_node)?;
        reachable.insert(label.clone());
        if area_frac.is_positive() {
            let entry = probs.entry(label).or_insert_with(|| (ExactRat::zero(), 0));
            entry.0 = entry.0.add(&area_frac);
            entry.1 += 1;
        }
    }

    let domain_summary = obj(vec![
        ("axis_x", jstr(axis_x)),
        ("at_x", jstr(at_x.to_exact_string())),
        ("radius_x", jstr(rx.to_exact_string())),
        ("x_lo", jstr(x_lo.to_exact_string())),
        ("x_hi", jstr(x_hi.to_exact_string())),
        ("axis_y", jstr(axis_y)),
        ("at_y", jstr(at_y.to_exact_string())),
        ("radius_y", jstr(ry.to_exact_string())),
        ("y_lo", jstr(y_lo.to_exact_string())),
        ("y_hi", jstr(y_hi.to_exact_string())),
    ]);
    build_uncertainty_report(
        resolved,
        "2d_box",
        output_node,
        &nominal,
        clamped,
        domain_summary,
        probs,
        reachable,
    )
}
