//! Zero-dependency process driver invoking public `graphula` (`graphula/v1` CLI)
//! to perform exact RLVR reward-cliff auditing, boundary hard-negative mining,
//! and continuous post-model threshold/weight calibration.

use std::collections::hash_map::RandomState;
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{ErrorKind, Write};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::ensemble::{compile_ensemble_to_graphula_v1, parse_ensemble_spec, ENSEMBLE_SCHEMA_V1};
use crate::exact::ExactRat;
use crate::json::{jstr, obj, parse_json, validate_exact_scalar, JsonValue};
use crate::overlap::check_jsonl_overlap;
use crate::rubric::{compile_rubric_to_graphula_v1, parse_rubric_spec, RUBRIC_SCHEMA_V1};
use crate::tree::{
    compile_tree_to_graphula_v1, parse_tree_spec, GRAPHULA_SCHEMA_V1, TREE_SCHEMA_V1,
};

pub const AUDIT_SCHEMA_V1: &str = "graphula.ml.audit/v1";
pub const BOUNDARY_SCHEMA_V1: &str = "graphula.ml.boundary/v1";
pub const CALIBRATE_SCHEMA_V1: &str = "graphula.ml.calibrate/v1";
pub const CALIBRATE_MULTI_SCHEMA_V1: &str = "graphula.ml.calibrate_multi/v1";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Holds a resolved `graphula/v1` file path, automatically deleting temp compiled files on drop.
/// Note: on `SIGKILL` (including ungraceful process termination), `Drop` does not execute.
pub struct ResolvedGraph {
    pub path: PathBuf,
    pub graph_id: String,
    pub source_schema: String,
    pub declared_params: Vec<(String, String, String)>, // bounded (name, min, max)
    pub total_param_count: usize,                       // all params (bounded + unbounded)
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

/// Generates an unpredictable 64-bit nonce using stdlib RandomState, wall clock, PID, and counter.
fn next_temp_nonce() -> u64 {
    let mut h = RandomState::new().build_hasher();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    h.write_u128(nanos);
    h.write_u32(std::process::id());
    h.write_u64(TMP_COUNTER.fetch_add(1, Ordering::Relaxed));
    h.finish()
}

/// Atomically creates an exclusive (`O_CREAT | O_EXCL`, mode `0600` on Unix) temporary file
/// using `candidate_fn` to propose paths, refusing to follow symlinks or overwrite existing files.
pub fn write_exclusive_temp_with<F>(content: &[u8], mut candidate_fn: F) -> Result<PathBuf, String>
where
    F: FnMut(usize) -> PathBuf,
{
    for attempt in 0..64 {
        let path = candidate_fn(attempt);
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            opts.mode(0o600);
        }
        match opts.open(&path) {
            Ok(mut file) => {
                if let Err(e) = file.write_all(content) {
                    let _ = fs::remove_file(&path);
                    return Err(format!(
                        "failed writing temp graph {}: {}",
                        path.display(),
                        e
                    ));
                }
                return Ok(path);
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "failed creating exclusive temp graph {}: {}",
                    path.display(),
                    e
                ));
            }
        }
    }
    Err("exhausted 64 attempts creating exclusive temporary graph file".to_string())
}

pub(crate) fn validate_key(kind: &str, key: &str) -> Result<(), String> {
    if key.trim().is_empty() {
        return Err(format!("{} key must not be empty", kind));
    }
    if key.contains('=') {
        return Err(format!("{} key '{}' must not contain '='", kind, key));
    }
    Ok(())
}

/// Resolves the `graphula` CLI binary:
/// explicit override -> `GRAPHULA_BIN` -> sibling checkout (CWD or `current_exe()`) -> `PATH`.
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
    if let Ok(exe) = env::current_exe() {
        // Handle `<repo>/target/{release,debug}/graphula-ml` -> `<repo>/../graphula/target/...`
        for ancestor in exe.ancestors().skip(1).take(5) {
            for rel in [
                "graphula/target/release/graphula",
                "graphula/target/debug/graphula",
            ] {
                let cand = ancestor.join(rel);
                if cand.is_file() {
                    return cand.to_string_lossy().into_owned();
                }
            }
        }
    }
    "graphula".to_string()
}

/// Loads `graphula/v1`, `graphula.ml.tree/v1`, `graphula.ml.rubric/v1`, or
/// `graphula.ml.ensemble/v1` and returns a validated `graphula/v1` JSON path ready for the `graphula` CLI.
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
        ENSEMBLE_SCHEMA_V1 => {
            let spec =
                parse_ensemble_spec(&val).map_err(|e| format!("ensemble spec error: {}", e))?;
            (compile_ensemble_to_graphula_v1(&spec), true)
        }
        other => {
            return Err(format!(
                "unsupported input schema '{}'; expected {}, {}, {}, or {}",
                other, GRAPHULA_SCHEMA_V1, TREE_SCHEMA_V1, RUBRIC_SCHEMA_V1, ENSEMBLE_SCHEMA_V1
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
    let mut total_param_count = 0usize;
    if let Some(arr) = cm.get("params").and_then(|v| v.as_arr().ok()) {
        total_param_count = arr.len();
        for item in arr {
            let pm = item
                .as_obj()
                .map_err(|e| format!("invalid param entry in {}: {}", graph_id, e))?;
            if let Some(name) = pm.get("name").and_then(|v| v.as_str().ok()) {
                if let (Some(lo_v), Some(hi_v)) = (pm.get("min"), pm.get("max")) {
                    if !matches!(lo_v, JsonValue::Null) && !matches!(hi_v, JsonValue::Null) {
                        let lo = lo_v
                            .as_exact_scalar_str()
                            .map_err(|e| format!("param '{}' min: {}", name, e))?;
                        let hi = hi_v
                            .as_exact_scalar_str()
                            .map_err(|e| format!("param '{}' max: {}", name, e))?;
                        declared_params.push((name.to_string(), lo, hi));
                    }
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
                if matches!(
                    id,
                    "reward_score" | "raw_score" | "verdict" | "prediction" | "leaf_id"
                ) {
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
        let dir = env::temp_dir();
        let pid = std::process::id();
        let payload = compiled_val.to_json_string();
        let tmp = write_exclusive_temp_with(payload.as_bytes(), |_| {
            dir.join(format!(
                "graphula_ml_{}_{:016x}.json",
                pid,
                next_temp_nonce()
            ))
        })?;
        Ok(ResolvedGraph {
            path: tmp.clone(),
            graph_id,
            source_schema: schema,
            declared_params,
            total_param_count,
            default_outputs,
            temp_file: Some(tmp),
        })
    } else {
        Ok(ResolvedGraph {
            path: input_path.to_path_buf(),
            graph_id,
            source_schema: schema,
            declared_params,
            total_param_count,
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
pub(crate) fn run_graphula_json_with_codes(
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
    for (k, _) in params {
        validate_key("param", k)?;
    }
    for (k, _) in circumstances {
        validate_key("circumstance", k)?;
    }

    let resolved = resolve_to_graphula_v1(input_path)?;
    let eff_outputs: Vec<String> = if outputs.is_empty() {
        resolved.default_outputs.clone()
    } else {
        outputs.to_vec()
    };

    // 1. Validate compiled graphula/v1 contract and assert valid == true
    let val_args = vec![
        "validate".to_string(),
        resolved.path.to_string_lossy().into_owned(),
        "--json".to_string(),
    ];
    let val_json = run_graphula_json(graphula_bin, &val_args)?;
    let is_valid = val_json
        .as_obj()
        .ok()
        .and_then(|m| m.get("valid"))
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(false);
    if !is_valid {
        return Err(format!(
            "graphula validate did not report valid=true for {}",
            resolved.graph_id
        ));
    }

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
    validate_key("axis", axis)?;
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
        if let Some(circ_val) = rm.get("circumstances") {
            if !matches!(circ_val, JsonValue::Null) {
                let cm = circ_val.as_obj().map_err(|_| {
                    format!("row '{}' 'circumstances' must be a JSON object", row_id)
                })?;
                for (k, v) in cm {
                    validate_key("circumstance", k)?;
                    fargs.push("--circumstance".to_string());
                    match v {
                        JsonValue::Null => fargs.push(format!("{}=missing", k)),
                        JsonValue::Str(sv) => fargs.push(format!("{}={}", k, sv)),
                        _ => {
                            return Err(format!(
                                "row '{}' circumstance '{}' must be a string or null",
                                row_id, k
                            ));
                        }
                    }
                }
            }
        }
        for (k, v) in params_map {
            validate_key("param", k)?;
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

/// Optional stability, constraint, held-out, and k-fold options for `calibrate_scores_with_options`.
#[derive(Debug, Clone, Default)]
pub struct CalibrateOptions {
    pub min_margin: Option<String>,
    pub held_out: Option<PathBuf>,
    pub folds: Option<usize>,
    pub max_fpr: Option<String>,
    pub min_precision: Option<String>,
    pub min_recall: Option<String>,
    pub strict_missing: bool,
    pub fail_on_overlap: bool,
}

/// Options for multi-parameter calibration via Graphula M9 `descent`.
#[derive(Debug, Clone)]
pub struct CalibrateMultiOptions {
    pub objective: String,
    pub restarts: usize,
    pub seed: u64,
    pub max_iters: usize,
    pub directions: String,
    pub min_margin: Option<String>,
    pub held_out: Option<PathBuf>,
    pub strict_missing: bool,
    pub fail_on_overlap: bool,
}

impl Default for CalibrateMultiOptions {
    fn default() -> Self {
        Self {
            objective: "f1".to_string(),
            restarts: 3,
            seed: 0,
            max_iters: 50,
            directions: "coordinate+diagonal".to_string(),
            min_margin: None,
            held_out: None,
            strict_missing: false,
            fail_on_overlap: false,
        }
    }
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
    calibrate_scores_with_options(
        graphula_bin,
        input_path,
        rows_path,
        param,
        output_node,
        positive_label,
        objective,
        &CalibrateOptions::default(),
    )
}

/// Calibrates a model/rubric parameter continuously with optional M8 margin, k-fold consensus,
/// held-out evaluation, and metric constraints, attaching an exact rational `stability` verdict.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_scores_with_options(
    graphula_bin: &str,
    input_path: &Path,
    rows_path: &Path,
    param: &str,
    output_node: &str,
    positive_label: &str,
    objective: &str,
    opts: &CalibrateOptions,
) -> Result<JsonValue, String> {
    validate_key("param", param)?;
    let resolved = resolve_to_graphula_v1(input_path)?;
    let mut targs = vec![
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
    ];
    if let Some(ref mm) = opts.min_margin {
        validate_exact_scalar(mm).map_err(|e| format!("invalid --min-margin '{}': {}", mm, e))?;
        let r = ExactRat::parse_exact(mm)?;
        if r.is_negative() {
            return Err(format!("--min-margin must be >= 0, got '{}'", mm));
        }
        targs.push("--min-margin".to_string());
        targs.push(mm.clone());
    }
    if let Some(ref mf) = opts.max_fpr {
        validate_exact_scalar(mf).map_err(|e| format!("invalid --max-fpr '{}': {}", mf, e))?;
        targs.push("--max-fpr".to_string());
        targs.push(mf.clone());
    }
    if let Some(ref mp) = opts.min_precision {
        validate_exact_scalar(mp)
            .map_err(|e| format!("invalid --min-precision '{}': {}", mp, e))?;
        targs.push("--min-precision".to_string());
        targs.push(mp.clone());
    }
    if let Some(ref mr) = opts.min_recall {
        validate_exact_scalar(mr).map_err(|e| format!("invalid --min-recall '{}': {}", mr, e))?;
        targs.push("--min-recall".to_string());
        targs.push(mr.clone());
    }
    if let Some(ref ho) = opts.held_out {
        targs.push("--held-out".to_string());
        targs.push(ho.to_string_lossy().into_owned());
    }
    if let Some(k) = opts.folds {
        if k < 2 {
            return Err(format!("--folds must be >= 2, got {}", k));
        }
        targs.push("--folds".to_string());
        targs.push(k.to_string());
    }
    if opts.strict_missing {
        targs.push("--strict-missing".to_string());
    }
    targs.push("--json".to_string());

    let leakage = if let Some(ref ho) = opts.held_out {
        if rows_path.as_os_str() == "-" || ho.as_os_str() == "-" {
            if opts.fail_on_overlap {
                return Err(
                    "--fail-on-overlap cannot be used when --input or --held-out is stdin ('-')"
                        .to_string(),
                );
            }
            None
        } else {
            let rep = check_jsonl_overlap(rows_path, ho)?;
            if opts.fail_on_overlap && rep.has_overlap() {
                return Err(format!(
                    "data leakage detected: {} rows in held-out {} overlap training input {}",
                    rep.exact_overlap_count,
                    ho.display(),
                    rows_path.display()
                ));
            }
            Some(rep)
        }
    } else {
        None
    };

    // Exit code 2 from `graphula tune` denotes no feasible interval while emitting valid JSON (`best: null`).
    let tune_json = run_graphula_json_with_codes(graphula_bin, &targs, &[0, 2])?;
    let stability = build_calibrate_stability(&tune_json);
    Ok(obj(vec![
        ("schema", jstr(CALIBRATE_SCHEMA_V1)),
        ("graph_id", jstr(&resolved.graph_id)),
        ("source_schema", jstr(&resolved.source_schema)),
        ("stability", stability),
        (
            "leakage_check",
            leakage.map(|l| l.to_json()).unwrap_or(JsonValue::Null),
        ),
        ("tune", tune_json),
    ]))
}

/// Jointly calibrates multiple coupled rubric/model parameters via Graphula M9 exact directional
/// line-search descent (`graphula descent`), preserving `scope_label` and attaching `leakage_check`.
pub fn calibrate_multi(
    graphula_bin: &str,
    input_path: &Path,
    rows_path: &Path,
    params: &[String],
    output_node: &str,
    positive_label: &str,
    opts: &CalibrateMultiOptions,
) -> Result<JsonValue, String> {
    if params.len() < 2 {
        return Err("calibrate-multi requires at least 2 parameters".to_string());
    }
    for p in params {
        validate_key("param", p)?;
    }
    validate_key("output", output_node)?;

    let leakage = if let Some(ref ho) = opts.held_out {
        if rows_path.as_os_str() == "-" || ho.as_os_str() == "-" {
            if opts.fail_on_overlap {
                return Err(
                    "--fail-on-overlap cannot be used when --input or --held-out is stdin ('-')"
                        .to_string(),
                );
            }
            None
        } else {
            let rep = check_jsonl_overlap(rows_path, ho)?;
            if opts.fail_on_overlap && rep.has_overlap() {
                return Err(format!(
                    "data leakage detected: {} rows in held-out {} overlap training input {}",
                    rep.exact_overlap_count,
                    ho.display(),
                    rows_path.display()
                ));
            }
            Some(rep)
        }
    } else {
        None
    };

    let resolved = resolve_to_graphula_v1(input_path)?;
    let mut dargs = vec![
        "descent".to_string(),
        resolved.path.to_string_lossy().into_owned(),
        "--input".to_string(),
        rows_path.to_string_lossy().into_owned(),
        "--params".to_string(),
        params.join(","),
        "--output".to_string(),
        output_node.to_string(),
        "--positive".to_string(),
        positive_label.to_string(),
        "--objective".to_string(),
        opts.objective.clone(),
        "--directions".to_string(),
        opts.directions.clone(),
        "--restarts".to_string(),
        opts.restarts.to_string(),
        "--seed".to_string(),
        opts.seed.to_string(),
        "--max-iters".to_string(),
        opts.max_iters.to_string(),
    ];
    if let Some(ref mm) = opts.min_margin {
        validate_exact_scalar(mm).map_err(|e| format!("invalid --min-margin '{}': {}", mm, e))?;
        let r = ExactRat::parse_exact(mm)?;
        if r.is_negative() {
            return Err(format!("--min-margin must be >= 0, got '{}'", mm));
        }
        dargs.push("--min-margin".to_string());
        dargs.push(mm.clone());
    }
    if let Some(ref ho) = opts.held_out {
        dargs.push("--held-out".to_string());
        dargs.push(ho.to_string_lossy().into_owned());
    }
    if opts.strict_missing {
        dargs.push("--strict-missing".to_string());
    }
    dargs.push("--json".to_string());

    let descent_json = run_graphula_json_with_codes(graphula_bin, &dargs, &[0, 2])?;
    let scope_label = descent_json
        .as_obj()
        .ok()
        .and_then(|m| m.get("scope_label"))
        .and_then(|v| v.as_str().ok())
        .unwrap_or(
            "optimal along the searched directions (not a global optimum over >2 parameters)",
        )
        .to_string();
    Ok(obj(vec![
        ("schema", jstr(CALIBRATE_MULTI_SCHEMA_V1)),
        ("graph_id", jstr(&resolved.graph_id)),
        ("source_schema", jstr(&resolved.source_schema)),
        ("scope_label", jstr(scope_label)),
        (
            "leakage_check",
            leakage.map(|l| l.to_json()).unwrap_or(JsonValue::Null),
        ),
        ("descent", descent_json),
    ]))
}

fn build_calibrate_stability(tune_json: &JsonValue) -> JsonValue {
    let Ok(tm) = tune_json.as_obj() else {
        return obj(vec![
            ("has_feasible_interval", JsonValue::Bool(false)),
            ("verdict", jstr("infeasible")),
        ]);
    };
    let best_obj = tm.get("best").and_then(|v| v.as_obj().ok());
    let Some(bm) = best_obj else {
        return obj(vec![
            ("has_feasible_interval", JsonValue::Bool(false)),
            ("margin_exact", JsonValue::Null),
            ("margin_decimal", JsonValue::Null),
            ("consensus_non_empty", JsonValue::Null),
            ("held_out_f1", JsonValue::Null),
            ("verdict", jstr("infeasible")),
        ]);
    };

    // Read M8 `margin` directly when present; fall back to exact `width / (2 * (hi - lo))` for v0.1.0 compatibility.
    let margin_rat: Option<ExactRat> = bm
        .get("margin")
        .and_then(|v| v.as_str().ok())
        .and_then(|s| ExactRat::parse_exact(s).ok())
        .or_else(|| {
            let width = bm
                .get("width")
                .and_then(|v| v.as_str().ok())
                .and_then(|s| ExactRat::parse_exact(s).ok())?;
            let lo = tm
                .get("lo")
                .and_then(|v| v.as_str().ok())
                .and_then(|s| ExactRat::parse_exact(s).ok())?;
            let hi = tm
                .get("hi")
                .and_then(|v| v.as_str().ok())
                .and_then(|s| ExactRat::parse_exact(s).ok())?;
            let span = hi.sub(&lo);
            if !span.is_positive() {
                return Some(ExactRat::zero());
            }
            width.div(&span.mul(&ExactRat::from_int(2))).ok()
        });

    let consensus_non_empty: Option<bool> = tm
        .get("kfold")
        .and_then(|v| v.as_obj().ok())
        .and_then(|kf| kf.get("consensus"))
        .and_then(|v| v.as_obj().ok())
        .and_then(|c| c.get("empty"))
        .and_then(|v| v.as_bool().ok())
        .map(|empty| !empty);

    let held_out_f1 = tm
        .get("held_out")
        .and_then(|v| v.as_obj().ok())
        .and_then(|ho| ho.get("f1"))
        .and_then(|v| v.as_str().ok())
        .map(jstr)
        .unwrap_or(JsonValue::Null);

    let two_pct = ExactRat::parse_exact("1/50").unwrap();
    let five_pct = ExactRat::parse_exact("1/20").unwrap();
    let verdict = if consensus_non_empty == Some(false) {
        "unstable_no_fold_consensus"
    } else if let Some(ref m) = margin_rat {
        if m < &two_pct {
            "fragile_spike"
        } else if m < &five_pct {
            "moderate_plateau"
        } else {
            "stable_plateau"
        }
    } else {
        "unknown_margin"
    };

    obj(vec![
        ("has_feasible_interval", JsonValue::Bool(true)),
        (
            "margin_exact",
            margin_rat
                .as_ref()
                .map(|m| jstr(m.to_exact_string()))
                .unwrap_or(JsonValue::Null),
        ),
        (
            "margin_decimal",
            margin_rat
                .as_ref()
                .map(|m| jstr(m.to_decimal_approx(6)))
                .unwrap_or(JsonValue::Null),
        ),
        (
            "consensus_non_empty",
            consensus_non_empty
                .map(JsonValue::Bool)
                .unwrap_or(JsonValue::Null),
        ),
        ("held_out_f1", held_out_f1),
        ("verdict", jstr(verdict)),
    ])
}
