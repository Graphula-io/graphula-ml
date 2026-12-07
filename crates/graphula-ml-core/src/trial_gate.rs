//! Pre-trial safety & blast-radius checks plus exact paired live-trial
//! statistical promotion gate (`graphula.ml.trial_gate/v1`).
//!
//! Combines deterministic pre-flight checks (1D per-axis zero-influence override
//! invariance across all declared parameters around default non-target state,
//! rejecting any unbounded parameter; informational cliff delta; exact
//! transition/replay blast radius) with bounded paired live-trial auditing
//! (capital-cap enforcement + exact binomial sign-test combinatorics in
//! arbitrary-precision rational arithmetic).

use std::fs;
use std::path::{Path, PathBuf};

use crate::driver::{audit_reward, resolve_to_graphula_v1, run_graphula_json, validate_key};
use crate::exact::{exact_binomial_upper_tail, ExactRat};
use crate::json::{jstr, obj, parse_json, validate_exact_scalar, JsonValue};

pub const TRIAL_GATE_SCHEMA_V1: &str = "graphula.ml.trial_gate/v1";

#[derive(Debug, Clone)]
pub struct SafetyInvariant {
    pub circumstance: String,
    pub value: String,
    pub expected_verdict: String,
}

impl SafetyInvariant {
    /// Parses `<circumstance>=<value>=><expected_verdict>`.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let (left, expected) = raw
            .split_once("=>")
            .ok_or_else(|| format!("expected 'circ=val=>verdict', got '{}'", raw))?;
        let (circ, val) = left
            .split_once('=')
            .ok_or_else(|| format!("expected 'circ=val=>verdict', got '{}'", raw))?;
        let circ_t = circ.trim();
        let val_t = val.trim();
        let exp_t = expected.trim();
        validate_key("circumstance", circ_t)?;
        if val_t.is_empty() || exp_t.is_empty() {
            return Err(format!(
                "empty value or expected verdict in safety invariant '{}'",
                raw
            ));
        }
        Ok(Self {
            circumstance: circ_t.to_string(),
            value: val_t.to_string(),
            expected_verdict: exp_t.to_string(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct TrialGateOptions {
    pub output_node: String,
    pub safety_invariants: Vec<SafetyInvariant>,
    pub transition_axis: Option<String>,
    pub replay_rows: Option<PathBuf>,
    pub max_blast_radius: Option<String>,
    pub trials_path: Option<PathBuf>,
    pub max_capital: Option<String>,
    pub min_discordant: usize,
    pub alpha: String,
}

impl Default for TrialGateOptions {
    fn default() -> Self {
        Self {
            output_node: "verdict".to_string(),
            safety_invariants: Vec::new(),
            transition_axis: None,
            replay_rows: None,
            max_blast_radius: None,
            trials_path: None,
            max_capital: None,
            min_discordant: 5,
            alpha: "1/20".to_string(),
        }
    }
}

/// Evaluates an incumbent vs. candidate rule/rubric across pre-flight static proofs
/// and optional paired live-trial records, returning a deterministic `PROMOTE` / `HOLD` / `REJECT` verdict.
pub fn run_trial_gate(
    graphula_bin: &str,
    incumbent_path: &Path,
    candidate_path: &Path,
    opts: &TrialGateOptions,
) -> Result<JsonValue, String> {
    if opts.output_node.trim().is_empty() {
        return Err("trial-gate requires non-empty --output node".to_string());
    }
    validate_exact_scalar(&opts.alpha)
        .map_err(|e| format!("invalid --alpha '{}': {}", opts.alpha, e))?;
    let alpha_rat = ExactRat::parse_exact(&opts.alpha)?;
    if !alpha_rat.is_positive() || alpha_rat >= ExactRat::one() {
        return Err(format!(
            "--alpha must satisfy 0 < alpha < 1, got '{}'",
            opts.alpha
        ));
    }

    let max_blast_rat = match opts.max_blast_radius {
        Some(ref s) => {
            validate_exact_scalar(s)
                .map_err(|e| format!("invalid --max-blast-radius '{}': {}", s, e))?;
            let r = ExactRat::parse_exact(s)?;
            if r.is_negative() || r > ExactRat::one() {
                return Err(format!("--max-blast-radius must be in [0, 1], got '{}'", s));
            }
            Some(r)
        }
        None => None,
    };

    let max_cap_rat = match opts.max_capital {
        Some(ref s) => {
            validate_exact_scalar(s)
                .map_err(|e| format!("invalid --max-capital '{}': {}", s, e))?;
            let r = ExactRat::parse_exact(s)?;
            if r.is_negative() {
                return Err(format!("--max-capital must be >= 0, got '{}'", s));
            }
            Some(r)
        }
        None => None,
    };

    let inc = resolve_to_graphula_v1(incumbent_path)?;
    let cand = resolve_to_graphula_v1(candidate_path)?;

    // 1. Validate & audit incumbent and candidate
    let inc_audit = audit_reward(graphula_bin, &inc.path, &[], &[], &[])?;
    let cand_audit = audit_reward(graphula_bin, &cand.path, &[], &[], &[])?;
    let inc_cliffs = inc_audit
        .as_obj()
        .ok()
        .and_then(|m| m.get("total_discontinuous_cliffs"))
        .and_then(|v| v.as_i128().ok())
        .unwrap_or(0);
    let cand_cliffs = cand_audit
        .as_obj()
        .ok()
        .and_then(|m| m.get("total_discontinuous_cliffs"))
        .and_then(|v| v.as_i128().ok())
        .unwrap_or(0);

    let mut reasons: Vec<String> = Vec::new();
    let mut reject = false;

    // 2. Stage A1: Per-axis zero-influence safety invariant checks across all declared parameters
    // (rejects any unbounded parameter skipped by `rank-axes`).
    let mut inv_reports = Vec::new();
    let mut safety_passed = true;
    for inv in &opts.safety_invariants {
        let circ_pair = vec![(inv.circumstance.clone(), inv.value.clone())];
        let out_vec = vec![opts.output_node.clone()];
        let sa = audit_reward(graphula_bin, &cand.path, &[], &circ_pair, &out_vec)?;
        let sam = sa.as_obj().map_err(|e| e.0)?;
        let sa_cliffs = sam
            .get("total_discontinuous_cliffs")
            .and_then(|v| v.as_i128().ok())
            .unwrap_or(0);
        let sa_flips = sam
            .get("total_label_flips")
            .and_then(|v| v.as_i128().ok())
            .unwrap_or(0);
        let pruned_count = sam
            .get("pruned_zero_influence_axes")
            .and_then(|v| v.as_arr().ok())
            .map(|a| a.len())
            .unwrap_or(0);
        let skipped_unbounded = sam
            .get("axis_ranking")
            .and_then(|v| v.as_obj().ok())
            .and_then(|rm| rm.get("skipped_unbounded_axes"))
            .and_then(|v| v.as_arr().ok())
            .map(|a| a.len())
            .unwrap_or(0);
        let all_pruned = skipped_unbounded == 0 && pruned_count == cand.total_param_count;

        // Confirm exact verdict at nominal point under safety circumstance
        let eval_args = vec![
            "eval".to_string(),
            cand.path.to_string_lossy().into_owned(),
            "--circumstance".to_string(),
            format!("{}={}", inv.circumstance, inv.value),
            "--output".to_string(),
            opts.output_node.clone(),
            "--json".to_string(),
        ];
        let ej = run_graphula_json(graphula_bin, &eval_args)?;
        let actual_verdict = ej
            .as_obj()
            .ok()
            .and_then(|m| m.get("outputs"))
            .and_then(|v| v.as_obj().ok())
            .and_then(|o| o.get(&opts.output_node))
            .and_then(|v| v.as_obj().ok())
            .and_then(|om| {
                let st = om.get("status").and_then(|v| v.as_str().ok())?;
                match st {
                    "determined" => om
                        .get("sym")
                        .or_else(|| om.get("value"))
                        .and_then(|v| v.as_str().ok())
                        .map(|s| s.to_string()),
                    "unresolved" => Some("<unresolved>".to_string()),
                    "outsideScope" | "outside_scope" => Some("<outside_scope>".to_string()),
                    _ => None,
                }
            })
            .unwrap_or_else(|| "<missing>".to_string());

        let passed =
            actual_verdict == inv.expected_verdict && sa_cliffs == 0 && sa_flips == 0 && all_pruned;
        if !passed {
            safety_passed = false;
            reject = true;
            reasons.push(format!(
                "safety invariant {}={} => {} failed (actual={}, cliffs={}, flips={}, pruned={}/{}, skipped_unbounded={})",
                inv.circumstance,
                inv.value,
                inv.expected_verdict,
                actual_verdict,
                sa_cliffs,
                sa_flips,
                pruned_count,
                cand.total_param_count,
                skipped_unbounded
            ));
        }
        inv_reports.push(obj(vec![
            ("circumstance", jstr(&inv.circumstance)),
            ("value", jstr(&inv.value)),
            ("expected_verdict", jstr(&inv.expected_verdict)),
            ("actual_verdict", jstr(actual_verdict)),
            ("cliffs", JsonValue::Int(sa_cliffs)),
            ("label_flips", JsonValue::Int(sa_flips)),
            ("pruned_axes", JsonValue::Int(pruned_count as i128)),
            ("total_axes", JsonValue::Int(cand.total_param_count as i128)),
            (
                "skipped_unbounded_axes",
                JsonValue::Int(skipped_unbounded as i128),
            ),
            ("all_axes_pruned", JsonValue::Bool(all_pruned)),
            ("passed", JsonValue::Bool(passed)),
        ]));
    }

    // 3. Stage A2: Exact blast-radius diff (transition and/or replay batch --compare)
    let mut blast_radius_ok = true;
    let transition_json = if let Some(ref ax) = opts.transition_axis {
        validate_key("axis", ax)?;
        let (_, lo_a, hi_a) = inc
            .declared_params
            .iter()
            .find(|(n, _, _)| n == ax)
            .ok_or_else(|| format!("axis '{}' not declared in incumbent {}", ax, inc.graph_id))?;
        let (_, lo_b, hi_b) = cand
            .declared_params
            .iter()
            .find(|(n, _, _)| n == ax)
            .ok_or_else(|| format!("axis '{}' not declared in candidate {}", ax, cand.graph_id))?;
        let r_lo_a = ExactRat::parse_exact(lo_a)?;
        let r_hi_a = ExactRat::parse_exact(hi_a)?;
        let r_lo_b = ExactRat::parse_exact(lo_b)?;
        let r_hi_b = ExactRat::parse_exact(hi_b)?;
        let common_lo = if r_lo_a > r_lo_b { r_lo_a } else { r_lo_b };
        let common_hi = if r_hi_a < r_hi_b { r_hi_a } else { r_hi_b };
        if common_lo >= common_hi {
            return Err(format!(
                "incumbent and candidate have disjoint domains on axis '{}'",
                ax
            ));
        }
        let targs = vec![
            "transition".to_string(),
            inc.path.to_string_lossy().into_owned(),
            cand.path.to_string_lossy().into_owned(),
            "--axis".to_string(),
            ax.clone(),
            "--min".to_string(),
            common_lo.to_exact_string(),
            "--max".to_string(),
            common_hi.to_exact_string(),
            "--output".to_string(),
            opts.output_node.clone(),
            "--json".to_string(),
        ];
        let tj = run_graphula_json(graphula_bin, &targs)?;
        let tm = tj.as_obj().map_err(|e| e.0)?;
        let frac_s = tm
            .get("changed_domain_fraction")
            .and_then(|v| v.as_str().ok())
            .ok_or("graphula transition missing 'changed_domain_fraction'")?;
        let changed_segs = tm
            .get("changed_segments")
            .and_then(|v| v.as_i128().ok())
            .unwrap_or(0);
        let frac_r = ExactRat::parse_exact(frac_s)?;
        if let Some(ref cap) = max_blast_rat {
            if &frac_r > cap {
                blast_radius_ok = false;
                reject = true;
                reasons.push(format!(
                    "transition blast radius {} on '{}' exceeds max_blast_radius {}",
                    frac_r, ax, cap
                ));
            }
        }
        obj(vec![
            ("axis", jstr(ax)),
            (
                "changed_domain_fraction_exact",
                jstr(frac_r.to_exact_string()),
            ),
            (
                "changed_domain_fraction_decimal",
                jstr(frac_r.to_decimal_approx(6)),
            ),
            ("changed_segments", JsonValue::Int(changed_segs)),
        ])
    } else {
        JsonValue::Null
    };

    let replay_json = if let Some(ref rpath) = opts.replay_rows {
        let bargs = vec![
            "batch".to_string(),
            inc.path.to_string_lossy().into_owned(),
            "--input".to_string(),
            rpath.to_string_lossy().into_owned(),
            "--compare".to_string(),
            cand.path.to_string_lossy().into_owned(),
            "--output".to_string(),
            opts.output_node.clone(),
            "--json".to_string(),
        ];
        let bj = run_graphula_json(graphula_bin, &bargs)?;
        let bm = bj.as_obj().map_err(|e| e.0)?;
        let drifted = bm
            .get("drifted_records")
            .and_then(|v| v.as_i128().ok())
            .unwrap_or(0);
        let total = bm
            .get("total_records")
            .and_then(|v| v.as_i128().ok())
            .or_else(|| {
                bm.get("items")
                    .and_then(|v| v.as_arr().ok())
                    .map(|a| a.len() as i128)
            })
            .unwrap_or(0);
        let drift_frac = if total > 0 {
            ExactRat::from_int(drifted).div(&ExactRat::from_int(total))?
        } else {
            ExactRat::zero()
        };
        if let Some(ref cap) = max_blast_rat {
            if &drift_frac > cap {
                blast_radius_ok = false;
                reject = true;
                reasons.push(format!(
                    "replay drift fraction {} ({}/{}) exceeds max_blast_radius {}",
                    drift_frac, drifted, total, cap
                ));
            }
        }
        obj(vec![
            ("total_records", JsonValue::Int(total)),
            ("drifted_records", JsonValue::Int(drifted)),
            ("drift_fraction_exact", jstr(drift_frac.to_exact_string())),
            (
                "drift_fraction_decimal",
                jstr(drift_frac.to_decimal_approx(6)),
            ),
        ])
    } else {
        JsonValue::Null
    };

    // 4. Stage B: Optional paired live-trial statistical evidence audit
    let mut trial_evidence_ready = false;
    let live_trials_json = if let Some(ref tpath) = opts.trials_path {
        let content = fs::read_to_string(tpath)
            .map_err(|e| format!("failed reading {}: {}", tpath.display(), e))?;
        let mut total_trials: usize = 0;
        let mut n_cand_win: usize = 0;
        let mut n_inc_win: usize = 0;
        let mut n_ties: usize = 0;
        let mut has_numeric_outcomes = false;
        let mut net_delta = ExactRat::zero();
        let mut max_cap_observed = ExactRat::zero();
        let mut cap_breaches: Vec<JsonValue> = Vec::new();

        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let row = parse_json(trimmed)
                .map_err(|e| format!("trial JSONL parse error on line {}: {}", idx + 1, e))?;
            let rm = row.as_obj().map_err(|e| e.0)?;
            let row_id = rm
                .get("id")
                .and_then(|v| v.as_str().ok())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("trial-{}", idx + 1));

            total_trials += 1;

            // Optional/required capital cap check
            if let Some(cap_v) = rm.get("capital_used") {
                let cap_s = cap_v
                    .as_exact_scalar_str()
                    .map_err(|e| format!("trial '{}' capital_used: {}", row_id, e))?;
                let cap_r = ExactRat::parse_exact(&cap_s)?;
                if cap_r.is_negative() {
                    return Err(format!(
                        "trial '{}' capital_used must be >= 0, got {}",
                        row_id, cap_r
                    ));
                }
                if cap_r > max_cap_observed {
                    max_cap_observed = cap_r.clone();
                }
                if let Some(ref max_cap) = max_cap_rat {
                    if &cap_r > max_cap {
                        cap_breaches.push(obj(vec![
                            ("id", jstr(&row_id)),
                            ("capital_used", jstr(cap_r.to_exact_string())),
                            ("max_capital", jstr(max_cap.to_exact_string())),
                        ]));
                    }
                }
            } else if max_cap_rat.is_some() {
                return Err(format!(
                    "trial '{}' missing required 'capital_used' while --max-capital is enforced",
                    row_id
                ));
            }

            // Optional numeric outcome delta (exact reward / cost deltas)
            let numeric_pair = match (rm.get("incumbent_outcome"), rm.get("candidate_outcome")) {
                (Some(iv), Some(cv)) => {
                    let is = iv
                        .as_exact_scalar_str()
                        .map_err(|e| format!("trial '{}' incumbent_outcome: {}", row_id, e))?;
                    let cs = cv
                        .as_exact_scalar_str()
                        .map_err(|e| format!("trial '{}' candidate_outcome: {}", row_id, e))?;
                    let ir = ExactRat::parse_exact(&is)?;
                    let cr = ExactRat::parse_exact(&cs)?;
                    has_numeric_outcomes = true;
                    net_delta = net_delta.add(&cr.sub(&ir));
                    Some((ir, cr))
                }
                (None, None) => None,
                _ => {
                    return Err(format!(
                        "trial '{}' must specify both incumbent_outcome and candidate_outcome",
                        row_id
                    ));
                }
            };

            // Paired head-to-head comparison (explicit win booleans take priority if present)
            match (rm.get("incumbent_win"), rm.get("candidate_win")) {
                (Some(iw_v), Some(cw_v)) => {
                    let iw = iw_v
                        .as_bool()
                        .map_err(|_| format!("trial '{}' incumbent_win must be bool", row_id))?;
                    let cw = cw_v
                        .as_bool()
                        .map_err(|_| format!("trial '{}' candidate_win must be bool", row_id))?;
                    if cw && !iw {
                        n_cand_win += 1;
                    } else if iw && !cw {
                        n_inc_win += 1;
                    } else {
                        n_ties += 1;
                    }
                }
                (None, None) => {
                    if let Some((ir, cr)) = numeric_pair {
                        if cr > ir {
                            n_cand_win += 1;
                        } else if ir > cr {
                            n_inc_win += 1;
                        } else {
                            n_ties += 1;
                        }
                    } else {
                        return Err(format!(
                            "trial '{}' must provide (incumbent_win, candidate_win) or (incumbent_outcome, candidate_outcome)",
                            row_id
                        ));
                    }
                }
                _ => {
                    return Err(format!(
                        "trial '{}' must specify both incumbent_win and candidate_win",
                        row_id
                    ));
                }
            }
        }

        let discordant = n_cand_win + n_inc_win;
        let p_cand = exact_binomial_upper_tail(n_cand_win, discordant)?;
        let p_inc = exact_binomial_upper_tail(n_inc_win, discordant)?;

        if !cap_breaches.is_empty() {
            reject = true;
            reasons.push(format!(
                "{} live trial(s) exceeded --max-capital",
                cap_breaches.len()
            ));
        }

        if discordant < opts.min_discordant {
            reasons.push(format!(
                "insufficient discordant live pairs ({} < min_discordant {})",
                discordant, opts.min_discordant
            ));
        } else if n_inc_win > n_cand_win && p_inc <= alpha_rat {
            reject = true;
            reasons.push(format!(
                "candidate significantly worse than incumbent ({} vs {}, exact p={})",
                n_cand_win,
                n_inc_win,
                p_inc.to_exact_string()
            ));
        } else if has_numeric_outcomes && net_delta.is_negative() {
            reject = true;
            reasons.push(format!(
                "negative net live outcome delta ({}) across {} trials",
                net_delta.to_exact_string(),
                total_trials
            ));
        } else if n_cand_win > n_inc_win && p_cand <= alpha_rat {
            if has_numeric_outcomes && !net_delta.is_positive() {
                reasons.push(format!(
                    "live paired win rate significant ({}/{} discordant wins, exact p={}) but net outcome delta is non-positive ({})",
                    n_cand_win,
                    discordant,
                    p_cand.to_exact_string(),
                    net_delta.to_exact_string()
                ));
            } else {
                if cap_breaches.is_empty() {
                    trial_evidence_ready = true;
                }
                reasons.push(format!(
                    "live paired evidence statistically significant ({}/{} discordant wins, exact p={} <= alpha {})",
                    n_cand_win,
                    discordant,
                    p_cand.to_exact_string(),
                    alpha_rat.to_exact_string()
                ));
            }
        } else {
            reasons.push(format!(
                "live paired evidence not yet statistically significant ({}/{} discordant wins, exact p={} > alpha {})",
                n_cand_win,
                discordant,
                p_cand.to_exact_string(),
                alpha_rat.to_exact_string()
            ));
        }

        obj(vec![
            ("total_trials", JsonValue::Int(total_trials as i128)),
            (
                "candidate_wins_discordant",
                JsonValue::Int(n_cand_win as i128),
            ),
            (
                "incumbent_wins_discordant",
                JsonValue::Int(n_inc_win as i128),
            ),
            ("ties", JsonValue::Int(n_ties as i128)),
            ("discordant_total", JsonValue::Int(discordant as i128)),
            (
                "min_discordant",
                JsonValue::Int(opts.min_discordant as i128),
            ),
            ("alpha_exact", jstr(alpha_rat.to_exact_string())),
            (
                "exact_p_value_candidate_better",
                jstr(p_cand.to_exact_string()),
            ),
            (
                "p_value_candidate_better_decimal",
                jstr(p_cand.to_decimal_approx(6)),
            ),
            (
                "exact_p_value_incumbent_better",
                jstr(p_inc.to_exact_string()),
            ),
            (
                "net_outcome_delta_exact",
                if has_numeric_outcomes {
                    jstr(net_delta.to_exact_string())
                } else {
                    JsonValue::Null
                },
            ),
            (
                "net_outcome_delta_decimal",
                if has_numeric_outcomes {
                    jstr(net_delta.to_decimal_approx(6))
                } else {
                    JsonValue::Null
                },
            ),
            (
                "max_capital_observed",
                jstr(max_cap_observed.to_exact_string()),
            ),
            ("capital_cap_breaches", JsonValue::Array(cap_breaches)),
        ])
    } else {
        reasons.push(
            "pre-trial static checks complete; no live paired trial log supplied yet".to_string(),
        );
        JsonValue::Null
    };

    let verdict = if reject {
        "REJECT"
    } else if safety_passed && blast_radius_ok && trial_evidence_ready {
        "PROMOTE"
    } else {
        "HOLD"
    };

    Ok(obj(vec![
        ("schema", jstr(TRIAL_GATE_SCHEMA_V1)),
        ("incumbent_id", jstr(&inc.graph_id)),
        ("candidate_id", jstr(&cand.graph_id)),
        ("output", jstr(&opts.output_node)),
        ("verdict", jstr(verdict)),
        (
            "reasons",
            JsonValue::Array(reasons.into_iter().map(jstr).collect()),
        ),
        (
            "pre_trial",
            obj(vec![
                ("safety_passed", JsonValue::Bool(safety_passed)),
                ("blast_radius_ok", JsonValue::Bool(blast_radius_ok)),
                ("incumbent_cliffs", JsonValue::Int(inc_cliffs)),
                ("candidate_cliffs", JsonValue::Int(cand_cliffs)),
                (
                    "new_discontinuous_cliffs",
                    JsonValue::Int(cand_cliffs - inc_cliffs),
                ),
                ("safety_invariants", JsonValue::Array(inv_reports)),
                ("transition", transition_json),
                ("replay", replay_json),
            ]),
        ),
        ("live_trials", live_trials_json),
    ]))
}
