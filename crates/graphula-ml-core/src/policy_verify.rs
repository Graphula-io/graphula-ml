//! Author-time compiler-verified NL-to-policy loop (`graphula.ml.policy_signoff/v1`).
//!
//! Accepts any candidate `graphula/v1`, `graphula.ml.rubric/v1`, `graphula.ml.tree/v1`,
//! or `graphula.ml.ensemble/v1` draft (from file or inline JSON string over MCP), compiles
//! and validates it through `graphula`, audits missing-input handling, node `cite` coverage,
//! coverage gaps (`outsideScope`/`unresolved`), dead axes, and synthesizes concrete
//! human sign-off cliff cards with exact rational before/after test witnesses.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::driver::{
    audit_reward, resolve_to_graphula_v1, run_graphula_json, validate_key,
    write_exclusive_temp_with,
};
use crate::exact::ExactRat;
use crate::json::{jstr, obj, parse_json, JsonValue};

pub const POLICY_SIGNOFF_SCHEMA_V1: &str = "graphula.ml.policy_signoff/v1";

#[derive(Debug, Clone, Default)]
pub struct PolicyVerifyOptions {
    pub output: Option<String>,
    pub params: Vec<(String, String)>,
    pub circumstances: Vec<(String, String)>,
    pub require_citations: bool,
    pub strict_missing_guards: bool,
}

fn diag(code: &str, severity: &str, message: String, hint: &str) -> JsonValue {
    obj(vec![
        ("code", jstr(code)),
        ("severity", jstr(severity)),
        ("message", jstr(message)),
        ("hint", jstr(hint)),
    ])
}

/// Verifies an inline JSON draft string without requiring caller-managed temp files.
/// Designed for LLM/MCP compile-verify-repair-signoff loops.
pub fn verify_policy_json_str(
    graphula_bin: &str,
    raw_json: &str,
    opts: &PolicyVerifyOptions,
) -> Result<JsonValue, String> {
    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let path = write_exclusive_temp_with(raw_json.as_bytes(), |attempt| {
        tmp_dir.join(format!(
            "graphula-ml-draft-{}-{}.json",
            pid,
            attempt
                .wrapping_mul(0x9e37_79b9)
                .wrapping_add(raw_json.len())
        ))
    })?;
    let res = verify_policy_file(graphula_bin, &path, opts);
    let _ = fs::remove_file(&path);
    res
}

/// Verifies a candidate policy spec on disk and emits a `graphula.ml.policy_signoff/v1` report
/// containing structured `repair_diagnostics` (for LLM repair) and human `signoff_cards`.
pub fn verify_policy_file(
    graphula_bin: &str,
    input_path: &Path,
    opts: &PolicyVerifyOptions,
) -> Result<JsonValue, String> {
    for (k, _) in &opts.params {
        validate_key("param", k)?;
    }
    for (k, _) in &opts.circumstances {
        validate_key("circumstance", k)?;
    }
    if let Some(ref o) = opts.output {
        validate_key("output", o)?;
    }

    // Step 1: Parse + compile candidate draft into graphula/v1
    let resolved = match resolve_to_graphula_v1(input_path) {
        Ok(r) => r,
        Err(err) => {
            let hint = if err.contains("IEEE-754") {
                "Encode every numeric threshold, bound, weight, and constant as an integer or exact decimal/rational string (e.g. \"0.5\" or \"1/2\"), never a raw JSON float."
            } else {
                "Fix the JSON syntax or schema fields to match graphula/v1, graphula.ml.rubric/v1, graphula.ml.tree/v1, or graphula.ml.ensemble/v1."
            };
            return Ok(needs_repair_report(
                None,
                None,
                vec![diag("compile_or_schema_error", "error", err, hint)],
            ));
        }
    };

    // Step 2: Validate compiled graphula/v1 via `graphula validate --json`
    let val_args = vec![
        "validate".to_string(),
        resolved.path.to_string_lossy().into_owned(),
        "--json".to_string(),
    ];
    let val_json = match run_graphula_json(graphula_bin, &val_args) {
        Ok(v) => v,
        Err(err) => {
            return Ok(needs_repair_report(
                Some(&resolved.graph_id),
                Some(&resolved.source_schema),
                vec![diag(
                    "graphula_validate_failed",
                    "error",
                    err,
                    "Repair DAG node references, static Num/Sym/Set types, or rational expressions reported by `graphula validate`.",
                )],
            ));
        }
    };
    let is_valid = val_json
        .as_obj()
        .ok()
        .and_then(|m| m.get("valid"))
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(false);
    if !is_valid {
        return Ok(needs_repair_report(
            Some(&resolved.graph_id),
            Some(&resolved.source_schema),
            vec![diag(
                "graphula_validate_invalid",
                "error",
                val_json.to_json_string(),
                "Fix all validation errors reported by `graphula validate`.",
            )],
        ));
    }

    let mut diagnostics: Vec<JsonValue> = Vec::new();
    let mut has_error = false;

    // Step 3: Inspect compiled graphula/v1 nodes for `cite` provenance coverage
    let raw_compiled = fs::read_to_string(&resolved.path)
        .map_err(|e| format!("failed reading compiled graph: {}", e))?;
    let compiled_val = parse_json(&raw_compiled).map_err(|e| e.0)?;
    let (total_nodes, cited_nodes, uncited_ids, node_citations) =
        inspect_node_citations(&compiled_val);
    if opts.require_citations && !uncited_ids.is_empty() {
        has_error = true;
        diagnostics.push(diag(
            "missing_citations",
            "error",
            format!(
                "{} rule node(s) lack a 'citations' source reference: {}",
                uncited_ids.len(),
                uncited_ids.join(", ")
            ),
            "Attach a non-empty verbatim 'citations' array to every rule node in the draft policy.",
        ));
    } else if !uncited_ids.is_empty() {
        diagnostics.push(diag(
            "uncited_nodes",
            "warning",
            format!(
                "{} of {} node(s) have no 'citations' provenance attached",
                uncited_ids.len(),
                total_nodes
            ),
            "Attach verbatim source policy quotes in each node's 'citations' array for auditable sign-off cards.",
        ));
    }

    // Pick target output(s)
    let target_outputs: Vec<String> = match opts.output {
        Some(ref o) => vec![o.clone()],
        None => resolved.default_outputs.clone(),
    };
    let primary_output = target_outputs
        .first()
        .cloned()
        .unwrap_or_else(|| "verdict".to_string());

    // Step 4: Probe structural missing-input guards for every declared bounded parameter
    let mut silent_default_params: Vec<String> = Vec::new();
    let mut guarded_missing_params: Vec<String> = Vec::new();
    for (param_name, _, _) in &resolved.declared_params {
        let mut eargs = vec![
            "eval".to_string(),
            resolved.path.to_string_lossy().into_owned(),
        ];
        for (k, v) in &opts.circumstances {
            eargs.push("--circumstance".to_string());
            eargs.push(format!("{}={}", k, v));
        }
        for (k, v) in &opts.params {
            if k != param_name {
                eargs.push("--param".to_string());
                eargs.push(format!("{}={}", k, v));
            }
        }
        eargs.push("--param".to_string());
        eargs.push(format!("{}=missing", param_name));
        eargs.push("--json".to_string());
        if let Ok(ev) = run_graphula_json(graphula_bin, &eargs) {
            let status = ev
                .as_obj()
                .ok()
                .and_then(|m| m.get("outputs"))
                .and_then(|v| v.as_obj().ok())
                .and_then(|om| om.get(&primary_output))
                .and_then(|v| v.as_obj().ok())
                .and_then(|nm| nm.get("status"))
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            if status == "unresolved" || status == "outsideScope" {
                guarded_missing_params.push(param_name.clone());
            } else if status == "determined" {
                silent_default_params.push(param_name.clone());
            }
        }
    }
    if !silent_default_params.is_empty() {
        let sev = if opts.strict_missing_guards {
            has_error = true;
            "error"
        } else {
            "warning"
        };
        diagnostics.push(diag(
            "unguarded_missing_params",
            sev,
            format!(
                "Setting parameter(s) [{}] to missing still yields a determined '{}' verdict instead of unresolved/outsideScope",
                silent_default_params.join(", "),
                primary_output
            ),
            "Guard required inputs with `param_missing` -> `unresolved` unless the source policy explicitly allows omitting them.",
        ));
    }

    // Step 5: Exact cliff, dead-axis, and sign-off card synthesis via `audit_reward`
    let audit = audit_reward(
        graphula_bin,
        &resolved.path,
        &opts.params,
        &opts.circumstances,
        &target_outputs,
    )?;
    let am = audit
        .as_obj()
        .map_err(|e| format!("unexpected audit_reward JSON: {}", e))?;

    let dead_axes: Vec<String> = am
        .get("pruned_zero_influence_axes")
        .and_then(|v| v.as_arr().ok())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().ok().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    if !dead_axes.is_empty() {
        diagnostics.push(diag(
            "dead_or_shadowed_axes",
            "warning",
            format!(
                "Declared bounded axis/axes [{}] have zero effect on '{}' under the active circumstances",
                dead_axes.join(", "),
                primary_output
            ),
            "Confirm whether these axes are intentionally overridden under the active circumstances or shadowed by an earlier `first_match` rule.",
        ));
    }

    // Build concrete human sign-off cards for every label flip or discontinuous value cliff
    let mut signoff_cards: Vec<JsonValue> = Vec::new();
    let mut card_seq = 0usize;
    if let Some(axis_cliffs) = am.get("axis_cliffs").and_then(|v| v.as_arr().ok()) {
        for ac in axis_cliffs {
            let Ok(acm) = ac.as_obj() else {
                continue;
            };
            let axis = acm.get("axis").and_then(|v| v.as_str().ok()).unwrap_or("");
            let min_s = acm.get("min").and_then(|v| v.as_str().ok()).unwrap_or("0");
            let max_s = acm.get("max").and_then(|v| v.as_str().ok()).unwrap_or("0");
            let Some(boundaries) = acm.get("boundaries").and_then(|v| v.as_arr().ok()) else {
                continue;
            };

            // Collect sorted exact boundary coordinates to compute interior test midpoints
            let mut coords: Vec<ExactRat> = Vec::with_capacity(boundaries.len() + 2);
            if let Ok(lo) = ExactRat::parse_exact(min_s) {
                coords.push(lo);
            }
            for b in boundaries {
                if let Some(at_s) = b
                    .as_obj()
                    .ok()
                    .and_then(|bm| bm.get("at"))
                    .and_then(|v| v.as_str().ok())
                {
                    if let Ok(r) = ExactRat::parse_exact(at_s) {
                        coords.push(r);
                    }
                }
            }
            if let Ok(hi) = ExactRat::parse_exact(max_s) {
                coords.push(hi);
            }

            for (idx, b) in boundaries.iter().enumerate() {
                let Ok(bm) = b.as_obj() else {
                    continue;
                };
                let kind = bm.get("kind").and_then(|v| v.as_str().ok()).unwrap_or("");
                let at_s = bm.get("at").and_then(|v| v.as_str().ok()).unwrap_or("0");
                let at_dec = ExactRat::parse_exact(at_s)
                    .map(|r| r.to_decimal_approx(4))
                    .unwrap_or_else(|_| at_s.to_string());

                // Compute concrete below/above rational midpoints flanking this cliff
                let (below_s, above_s) = if idx + 2 < coords.len() {
                    let two = ExactRat::from_int(2);
                    let below = coords[idx]
                        .add(&coords[idx + 1])
                        .div(&two)
                        .map(|r| r.to_exact_string())
                        .unwrap_or_else(|_| min_s.to_string());
                    let above = coords[idx + 1]
                        .add(&coords[idx + 2])
                        .div(&two)
                        .map(|r| r.to_exact_string())
                        .unwrap_or_else(|_| max_s.to_string());
                    (below, above)
                } else {
                    (min_s.to_string(), max_s.to_string())
                };

                // Collect branch citations attached to activated/deactivated branch node IDs
                let mut card_cites: Vec<String> = Vec::new();
                for field in ["activated_branches", "deactivated_branches"] {
                    if let Some(arr) = bm.get(field).and_then(|v| v.as_arr().ok()) {
                        for item in arr {
                            if let Ok(br) = item.as_str() {
                                let node_id = br.split(':').next().unwrap_or(br);
                                if let Some(c) = node_citations.get(node_id) {
                                    if !card_cites.contains(c) {
                                        card_cites.push(c.clone());
                                    }
                                }
                            }
                        }
                    }
                }

                // Emit one card per label flip (or discontinuous numeric value jump)
                let mut emitted_flip = false;
                if let Some(flips) = bm.get("label_flips").and_then(|v| v.as_obj().ok()) {
                    for (out_name, fv) in flips {
                        if let Ok(fm) = fv.as_obj() {
                            let from_v = fm.get("from").and_then(|v| v.as_str().ok()).unwrap_or("");
                            let to_v = fm.get("to").and_then(|v| v.as_str().ok()).unwrap_or("");
                            card_seq += 1;
                            emitted_flip = true;
                            let mut cites_for_card = card_cites.clone();
                            if let Some(oc) = node_citations.get(out_name) {
                                if !cites_for_card.contains(oc) {
                                    cites_for_card.push(oc.clone());
                                }
                            }
                            let question = format!(
                                "On axis '{}', '{}' flips from '{}' to '{}' at {} (exact: {}). Does this match the source policy?",
                                axis, out_name, from_v, to_v, at_dec, at_s
                            );
                            signoff_cards.push(obj(vec![
                                ("card_id", jstr(format!("cliff-{}", card_seq))),
                                ("kind", jstr("label_flip")),
                                ("output", jstr(out_name)),
                                ("axis", jstr(axis)),
                                ("cliff_at_exact", jstr(at_s)),
                                ("cliff_at_decimal", jstr(&at_dec)),
                                ("from_value", jstr(from_v)),
                                ("to_value", jstr(to_v)),
                                (
                                    "concrete_pair",
                                    obj(vec![
                                        ("below_at_exact", jstr(&below_s)),
                                        ("above_at_exact", jstr(&above_s)),
                                    ]),
                                ),
                                (
                                    "citations",
                                    JsonValue::Array(cites_for_card.iter().map(jstr).collect()),
                                ),
                                ("question", jstr(question)),
                            ]));
                        }
                    }
                }
                if !emitted_flip && kind == "discontinuity" {
                    if let Some(jumps) = bm.get("value_jumps").and_then(|v| v.as_obj().ok()) {
                        for (out_name, jv) in jumps {
                            if let Ok(jm) = jv.as_obj() {
                                let from_v =
                                    jm.get("from").and_then(|v| v.as_str().ok()).unwrap_or("");
                                let to_v = jm.get("to").and_then(|v| v.as_str().ok()).unwrap_or("");
                                card_seq += 1;
                                let question = format!(
                                    "On axis '{}', numeric output '{}' jumps discontinuously from {} to {} at {} (exact: {}). Is this cliff intentional?",
                                    axis, out_name, from_v, to_v, at_dec, at_s
                                );
                                signoff_cards.push(obj(vec![
                                    ("card_id", jstr(format!("cliff-{}", card_seq))),
                                    ("kind", jstr("discontinuity")),
                                    ("output", jstr(out_name)),
                                    ("axis", jstr(axis)),
                                    ("cliff_at_exact", jstr(at_s)),
                                    ("cliff_at_decimal", jstr(&at_dec)),
                                    ("from_value", jstr(from_v)),
                                    ("to_value", jstr(to_v)),
                                    (
                                        "concrete_pair",
                                        obj(vec![
                                            ("below_at_exact", jstr(&below_s)),
                                            ("above_at_exact", jstr(&above_s)),
                                        ]),
                                    ),
                                    (
                                        "citations",
                                        JsonValue::Array(card_cites.iter().map(jstr).collect()),
                                    ),
                                    ("question", jstr(question)),
                                ]));
                            }
                        }
                    }
                }
            }
        }
    }

    let status = if has_error {
        "needs_repair"
    } else {
        "ready_for_signoff"
    };

    Ok(obj(vec![
        ("schema", jstr(POLICY_SIGNOFF_SCHEMA_V1)),
        ("status", jstr(status)),
        ("valid", JsonValue::Bool(true)),
        ("graph_id", jstr(&resolved.graph_id)),
        ("source_schema", jstr(&resolved.source_schema)),
        ("primary_output", jstr(&primary_output)),
        (
            "citation_coverage",
            obj(vec![
                ("total_nodes", JsonValue::Int(total_nodes as i128)),
                ("cited_nodes", JsonValue::Int(cited_nodes as i128)),
                (
                    "uncited_node_ids",
                    JsonValue::Array(uncited_ids.into_iter().map(jstr).collect()),
                ),
            ]),
        ),
        (
            "missing_input_audit",
            obj(vec![
                (
                    "guarded_params",
                    JsonValue::Array(guarded_missing_params.into_iter().map(jstr).collect()),
                ),
                (
                    "silent_default_params",
                    JsonValue::Array(silent_default_params.into_iter().map(jstr).collect()),
                ),
            ]),
        ),
        (
            "dead_or_shadowed_axes",
            JsonValue::Array(dead_axes.into_iter().map(jstr).collect()),
        ),
        (
            "signoff_card_count",
            JsonValue::Int(signoff_cards.len() as i128),
        ),
        ("signoff_cards", JsonValue::Array(signoff_cards)),
        ("repair_diagnostics", JsonValue::Array(diagnostics)),
    ]))
}

fn needs_repair_report(
    graph_id: Option<&str>,
    source_schema: Option<&str>,
    diagnostics: Vec<JsonValue>,
) -> JsonValue {
    obj(vec![
        ("schema", jstr(POLICY_SIGNOFF_SCHEMA_V1)),
        ("status", jstr("needs_repair")),
        ("valid", JsonValue::Bool(false)),
        ("graph_id", graph_id.map(jstr).unwrap_or(JsonValue::Null)),
        (
            "source_schema",
            source_schema.map(jstr).unwrap_or(JsonValue::Null),
        ),
        ("signoff_card_count", JsonValue::Int(0)),
        ("signoff_cards", JsonValue::Array(Vec::new())),
        ("repair_diagnostics", JsonValue::Array(diagnostics)),
    ])
}

fn inspect_node_citations(
    compiled: &JsonValue,
) -> (usize, usize, Vec<String>, BTreeMap<String, String>) {
    let mut total = 0usize;
    let mut cited = 0usize;
    let mut uncited = Vec::new();
    let mut map = BTreeMap::new();
    let Some(nodes) = compiled
        .as_obj()
        .ok()
        .and_then(|m| m.get("nodes"))
        .and_then(|v| v.as_arr().ok())
    else {
        return (0, 0, uncited, map);
    };
    for node in nodes {
        let Ok(nm) = node.as_obj() else {
            continue;
        };
        total += 1;
        let id = nm
            .get("id")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("unnamed")
            .to_string();
        let cite_str = match nm.get("citations") {
            Some(JsonValue::Array(arr)) => {
                let parts: Vec<String> = arr
                    .iter()
                    .filter_map(|item| {
                        item.as_str()
                            .ok()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                    })
                    .collect();
                if parts.is_empty() {
                    None
                } else {
                    Some(parts.join("; "))
                }
            }
            _ => match nm.get("cite") {
                Some(JsonValue::Str(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
                _ => None,
            },
        };
        if let Some(c) = cite_str {
            cited += 1;
            map.insert(id, c);
        } else {
            uncited.push(id);
        }
    }
    (total, cited, uncited, map)
}
