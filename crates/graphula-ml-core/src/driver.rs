//! Zero-dependency process driver invoking public `graphula` (`graphula/v1` CLI)
//! to perform exact RLVR reward-cliff auditing, boundary hard-negative mining,
//! and continuous post-model threshold/weight calibration.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::json::{jstr, obj, parse_json, JsonValue};
use crate::rubric::{compile_rubric_to_graphula_v1, parse_rubric_spec, RUBRIC_SCHEMA_V1};
use crate::tree::{
    compile_tree_to_graphula_v1, parse_tree_spec, GRAPHULA_SCHEMA_V1, TREE_SCHEMA_V1,
};

pub const AUDIT_SCHEMA_V1: &str = "graphula.ml.audit/v1";
pub const BOUNDARY_SCHEMA_V1: &str = "graphula.ml.boundary/v1";
pub const CALIBRATE_SCHEMA_V1: &str = "graphula.ml.calibrate/v1";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Holds a resolved `graphula/v1` file path, automatically deleting temp compiled files on drop.
pub struct ResolvedGraph {
    pub path: PathBuf,
    pub graph_id: String,
    pub source_schema: String,
    pub declared_params: Vec<(String, String, String)>, // (name, min, max)
    pub default_outputs: Vec<String>,
    temp_file: Option<PathBuf>,
}

impl Drop for ResolvedGraph {
    fn drop(&mut self) {
        if let Some(ref p) = self.temp_file {
            let _ = fs::remove_file(p);
        }
    }
}

/// Resolves the `graphula` CLI binary: explicit override -> `GRAPHULA_BIN` -> sibling checkout -> PATH.
pub fn resolve_graphula_bin(explicit: Option<&str>) -> String {
    if let Some(b) = explicit {
        if !b.is_empty() {
            return b.to_string();
        }
    }
    if let Ok(env_b) = env::var("GRAPHULA_BIN") {
        if !env_b.is_empty() {
            return env_b;
        }
    }
    for rel in [
        "../graphula/target/release/graphula",
        "../graphula/target/debug/graphula",
    ] {
        let p = Path::new(rel);
        if p.is_file() {
            return p.to_string_lossy().into_owned();
        }
    }
    "graphula".to_string()
}

/// Loads `graphula/v1`, `graphula.ml.tree/v1`, or `graphula.ml.rubric/v1` and returns
/// a validated `graphula/v1` JSON path ready for the `graphula` CLI.
pub fn resolve_to_graphula_v1(input_path: &Path) -> Result<ResolvedGraph, String> {
    let raw = fs::read_to_string(input_path)
        .map_err(|e| format!("failed reading {}: {}", input_path.display(), e))?;
    let val = parse_json(&raw).map_err(|e| format!("JSON parse error: {}", e))?;
    let obj_m = val.as_obj().map_err(|e| e.0)?;
    let schema = obj_m
        .get("schema")
        .and_then(|v| v.as_str().ok())
        .ok_or_else(|| "input missing string 'schema'".to_string())?
        .to_string();

    let (compiled_val, temp_needed) = match schema.as_str() {
        GRAPHULA_SCHEMA_V1 => (val, false),
        TREE_SCHEMA_V1 => {
            let spec = parse_tree_spec(&val).map_err(|e| format!("tree spec error: {}", e))?;
            (compile_tree_to_graphula_v1(&spec), true)
        }
        RUBRIC_SCHEMA_V1 => {
            let spec = parse_rubric_spec(&val).map_err(|e| format!("rubric spec error: {}", e))?;
            (compile_rubric_to_graphula_v1(&spec), true)
        }
        other => {
            return Err(format!(
                "unsupported input schema '{}'; expected {}, {}, or {}",
                other, GRAPHULA_SCHEMA_V1, TREE_SCHEMA_V1, RUBRIC_SCHEMA_V1
            ))
        }
    };

    let cm = compiled_val.as_obj().map_err(|e| e.0)?;
    let graph_id = cm
        .get("id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("unknown")
        .to_string();

    let mut declared_params = Vec::new();
    if let Some(arr) = cm.get("params").and_then(|v| v.as_arr().ok()) {
        for item in arr {
            if let Ok(pm) = item.as_obj() {
                if let (Some(n), Some(lo), Some(hi)) = (
                    pm.get("name").and_then(|v| v.as_str().ok()),
                    pm.get("min").and_then(|v| v.as_str().ok()),
                    pm.get("max").and_then(|v| v.as_str().ok()),
                ) {
                    declared_params.push((n.to_string(), lo.to_string(), hi.to_string()));
                }
            }
        }
    }

    let mut default_outputs = Vec::new();
    let mut last_node_id: Option<String> = None;
    if let Some(arr) = cm.get("nodes").and_then(|v| v.as_arr().ok()) {
        for item in arr {
            if let Some(id) = item
                .as_obj()
                .ok()
                .and_then(|m| m.get("id"))
                .and_then(|v| v.as_str().ok())
            {
                last_node_id = Some(id.to_string());
                if matches!(id, "reward_score" | "verdict" | "prediction" | "leaf_id") {
                    default_outputs.push(id.to_string());
                }
            }
        }
    }
    if default_outputs.is_empty() {
        if let Some(last) = last_node_id {
            default_outputs.push(last);
        }
    }

    if temp_needed {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = env::temp_dir().join(format!("graphula_ml_{}_{}.json", std::process::id(), n));
        fs::write(&tmp, compiled_val.to_json_string())
            .map_err(|e| format!("failed writing compiled temp graph: {}", e))?;
        Ok(ResolvedGraph {
            path: tmp.clone(),
            graph_id,
            source_schema: schema,
            declared_params,
            default_outputs,
            temp_file: Some(tmp),
        })
    } else {
        Ok(ResolvedGraph {
            path: input_path.to_path_buf(),
            graph_id,
            source_schema: schema,
            declared_params,
            default_outputs,
            temp_file: None,
        })
    }
}

pub fn run_graphula_json(bin: &str, args: &[String]) -> Result<JsonValue, String> {
    run_graphula_json_with_codes(bin, args, &[0])
}

/// Runs `graphula` and parses canonical JSON stdout for any exit code in `ok_codes`.
/// Any other exit code or unparseable stdout fails closed.
fn run_graphula_json_with_codes(
    bin: &str,
    args: &[String],
    ok_codes: &[i32],
) -> Result<JsonValue, String> {
    let out = Command::new(bin)
        .args(args)
        .output()
        .map_err(|e| format!("failed to execute graphula binary '{}': {}", bin, e))?;
    let code = out.status.code();
    let allowed = code.map(|c| ok_codes.contains(&c)).unwrap_or(false);
    if !allowed {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "graphula {} failed (exit {:?}): {}",
            args.first().map(|s| s.as_str()).unwrap_or(""),
            code,
            stderr.trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_json(stdout.trim()).map_err(|e| format!("failed decoding graphula JSON: {}", e))
}

/// Audits a reward rubric or graph for discontinuous cliffs, tipping points, and pruned signals.
pub fn audit_reward(
    graphula_bin: &str,
    input_path: &Path,
    params: &[(String, String)],
    circumstances: &[(String, String)],
    outputs: &[String],
) -> Result<JsonValue, String> {
    let resolved = resolve_to_graphula_v1(input_path)?;
    let eff_outputs: Vec<String> = if outputs.is_empty() {
        resolved.default_outputs.clone()
    } else {
        outputs.to_vec()
    };

    // 1. Validate compiled graphula/v1 contract
    let val_args = vec![
        "validate".to_string(),
        resolved.path.to_string_lossy().into_owned(),
        "--json".to_string(),
    ];
    let _ = run_graphula_json(graphula_bin, &val_args)?;

    // 2. Rank axes across declared bounded parameters
    let mut rank_args = vec![
        "rank-axes".to_string(),
        resolved.path.to_string_lossy().into_owned(),
    ];
    for (k, v) in circumstances {
        rank_args.push("--circumstance".to_string());
        rank_args.push(format!("{}={}", k, v));
    }
    for (k, v) in params {
        rank_args.push("--param".to_string());
        rank_args.push(format!("{}={}", k, v));
    }
    for o in &eff_outputs {
        rank_args.push("--output".to_string());
        rank_args.push(o.clone());
    }
    rank_args.push("--json".to_string());
    let rank_json = run_graphula_json(graphula_bin, &rank_args)?;

    // 3. Collect exact cliffs on every bounded axis and pruned-zero-influence axes from rank-axes
    let mut axis_cliffs = Vec::new();
    let mut total_cliffs = 0i128;
    let mut total_label_flips = 0i128;
    let mut pruned_axes = Vec::new();
    if let Some(ranked) = rank_json
        .as_obj()
        .ok()
        .and_then(|m| m.get("axes"))
        .and_then(|v| v.as_arr().ok())
    {
        for ax in ranked {
            if let Ok(am) = ax.as_obj() {
                let is_pruned = am
                    .get("pruned_zero_influence")
                    .and_then(|v| v.as_bool().ok())
                    .unwrap_or(false);
                if is_pruned {
                    if let Some(name) = am.get("axis").and_then(|v| v.as_str().ok()) {
                        pruned_axes.push(jstr(name));
                    }
                }
            }
        }
    }

    for (axis_name, lo, hi) in &resolved.declared_params {
        let mut cargs = vec![
            "cliffs".to_string(),
            resolved.path.to_string_lossy().into_owned(),
            "--axis".to_string(),
            axis_name.clone(),
            "--min".to_string(),
            lo.clone(),
            "--max".to_string(),
            hi.clone(),
        ];
        for (k, v) in circumstances {
            cargs.push("--circumstance".to_string());
            cargs.push(format!("{}={}", k, v));
        }
        for (k, v) in params {
            if k != axis_name {
                cargs.push("--param".to_string());
                cargs.push(format!("{}={}", k, v));
            }
        }
        for o in &eff_outputs {
            cargs.push("--output".to_string());
            cargs.push(o.clone());
        }
        cargs.push("--json".to_string());
        let cj = run_graphula_json(graphula_bin, &cargs)?;
        let b_arr = cj
            .as_obj()
            .ok()
            .and_then(|m| m.get("boundaries"))
            .and_then(|v| v.as_arr().ok())
            .cloned()
            .unwrap_or_default();
        if !b_arr.is_empty() {
            for b in &b_arr {
                if let Ok(bm) = b.as_obj() {
                    let kind = bm.get("kind").and_then(|v| v.as_str().ok()).unwrap_or("");
                    let has_jump = bm
                        .get("value_jumps")
                        .and_then(|v| v.as_obj().ok())
                        .map(|m| !m.is_empty())
                        .unwrap_or(false);
                    let has_flip = bm
                        .get("label_flips")
                        .and_then(|v| v.as_obj().ok())
                        .map(|m| !m.is_empty())
                        .unwrap_or(false);
                    if kind == "cliff" || has_jump {
                        total_cliffs += 1;
                    }
                    if kind == "label_flip" || has_flip {
                        total_label_flips += 1;
                    }
                }
            }
            axis_cliffs.push(obj(vec![
                ("axis", jstr(axis_name)),
                ("min", jstr(lo)),
                ("max", jstr(hi)),
                ("boundary_count", JsonValue::Int(b_arr.len() as i128)),
                ("boundaries", JsonValue::Array(b_arr)),
            ]));
        }
    }

    Ok(obj(vec![
        ("schema", jstr(AUDIT_SCHEMA_V1)),
        ("graph_id", jstr(&resolved.graph_id)),
        ("source_schema", jstr(&resolved.source_schema)),
        ("total_discontinuous_cliffs", JsonValue::Int(total_cliffs)),
        ("total_label_flips", JsonValue::Int(total_label_flips)),
        ("pruned_zero_influence_axes", JsonValue::Array(pruned_axes)),
        ("axis_cliffs", JsonValue::Array(axis_cliffs)),
        ("axis_ranking", rank_json),
    ]))
}

/// Mines exact minimal-perturbation boundary examples across JSONL rows via `graphula flip`.
pub fn mine_boundary(
    graphula_bin: &str,
    input_path: &Path,
    rows_path: &Path,
    axis: &str,
    output_node: &str,
    target_expr: &str,
    step: Option<&str>,
) -> Result<Vec<JsonValue>, String> {
    let resolved = resolve_to_graphula_v1(input_path)?;
    let (lo, hi) = resolved
        .declared_params
        .iter()
        .find(|(n, _, _)| n == axis)
        .map(|(_, lo, hi)| (lo.clone(), hi.clone()))
        .ok_or_else(|| format!("axis '{}' is not declared in {}", axis, resolved.graph_id))?;

    let content = fs::read_to_string(rows_path)
        .map_err(|e| format!("failed reading {}: {}", rows_path.display(), e))?;

    let mut mined = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row = parse_json(trimmed)
            .map_err(|e| format!("JSONL parse error on line {}: {}", idx + 1, e))?;
        let rm = row.as_obj().map_err(|e| e.0)?;
        let row_id = rm
            .get("id")
            .and_then(|v| v.as_str().ok())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("row-{}", idx + 1));

        let params_map = rm
            .get("params")
            .and_then(|v| v.as_obj().ok())
            .ok_or_else(|| format!("row '{}' missing 'params' object", row_id))?;

        let start_val = match params_map.get(axis) {
            Some(JsonValue::Null) | None => {
                mined.push(obj(vec![
                    ("schema", jstr(BOUNDARY_SCHEMA_V1)),
                    ("id", jstr(&row_id)),
                    ("axis", jstr(axis)),
                    ("status", jstr("skipped_missing_axis")),
                ]));
                continue;
            }
            Some(v) => v
                .as_exact_scalar_str()
                .map_err(|e| format!("row '{}' axis '{}': {}", row_id, axis, e))?,
        };

        let mut fargs = vec![
            "flip".to_string(),
            resolved.path.to_string_lossy().into_owned(),
            "--axis".to_string(),
            axis.to_string(),
            "--min".to_string(),
            lo.clone(),
            "--max".to_string(),
            hi.clone(),
            "--at".to_string(),
            start_val.clone(),
            "--output".to_string(),
            output_node.to_string(),
            "--target".to_string(),
            target_expr.to_string(),
        ];
        if let Some(st) = step {
            fargs.push("--step".to_string());
            fargs.push(st.to_string());
        }
        if let Some(cm) = rm.get("circumstances").and_then(|v| v.as_obj().ok()) {
            for (k, v) in cm {
                if let Ok(sv) = v.as_str() {
                    fargs.push("--circumstance".to_string());
                    fargs.push(format!("{}={}", k, sv));
                }
            }
        }
        for (k, v) in params_map {
            if k == axis {
                continue;
            }
            fargs.push("--param".to_string());
            if matches!(v, JsonValue::Null) {
                fargs.push(format!("{}=missing", k));
            } else {
                let sv = v
                    .as_exact_scalar_str()
                    .map_err(|e| format!("row '{}' param '{}': {}", row_id, k, e))?;
                fargs.push(format!("{}={}", k, sv));
            }
        }
        fargs.push("--json".to_string());

        // Exit code 2 from `graphula flip` denotes an unsatisfiable/unreachable target
        // while still emitting canonical JSON with `"best": null`.
        let fj = run_graphula_json_with_codes(graphula_bin, &fargs, &[0, 2])?;
        let fm = fj.as_obj().map_err(|e| e.0)?;
        let already = fm
            .get("already_satisfied")
            .and_then(|v| v.as_bool().ok())
            .unwrap_or(false);
        let best = fm.get("best").cloned().unwrap_or(JsonValue::Null);
        let status = if already {
            "already_satisfied"
        } else if matches!(best, JsonValue::Null) {
            "unreachable_on_axis"
        } else {
            "mined_boundary"
        };

        let mut entry = BTreeMap::new();
        entry.insert("schema".to_string(), jstr(BOUNDARY_SCHEMA_V1));
        entry.insert("id".to_string(), jstr(&row_id));
        entry.insert("axis".to_string(), jstr(axis));
        entry.insert("start_at".to_string(), jstr(&start_val));
        entry.insert("target".to_string(), jstr(target_expr));
        entry.insert("status".to_string(), jstr(status));
        entry.insert("best".to_string(), best);
        mined.push(JsonValue::Object(entry));
    }
    Ok(mined)
}

/// Calibrates a model/rubric threshold or weight continuously over labeled JSONL via `graphula tune`.
pub fn calibrate_scores(
    graphula_bin: &str,
    input_path: &Path,
    rows_path: &Path,
    param: &str,
    output_node: &str,
    positive_label: &str,
    objective: &str,
) -> Result<JsonValue, String> {
    let resolved = resolve_to_graphula_v1(input_path)?;
    let targs = vec![
        "tune".to_string(),
        resolved.path.to_string_lossy().into_owned(),
        "--input".to_string(),
        rows_path.to_string_lossy().into_owned(),
        "--param".to_string(),
        param.to_string(),
        "--output".to_string(),
        output_node.to_string(),
        "--positive".to_string(),
        positive_label.to_string(),
        "--objective".to_string(),
        objective.to_string(),
        "--json".to_string(),
    ];
    let tune_json = run_graphula_json(graphula_bin, &targs)?;
    Ok(obj(vec![
        ("schema", jstr(CALIBRATE_SCHEMA_V1)),
        ("graph_id", jstr(&resolved.graph_id)),
        ("source_schema", jstr(&resolved.source_schema)),
        ("tune", tune_json),
    ]))
}
