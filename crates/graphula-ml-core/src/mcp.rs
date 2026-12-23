//! Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for `graphula-ml`.
//!
//! Protocol revision: `2025-11-25`, strict 2 MiB line cap, read-only tool annotations,
//! exposing exact ML auditing, `why`, calibration, uncertainty, conformal prediction,
//! pairwise ensemble auditing, and paired trial gating over newline-delimited JSON-RPC 2.0.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use crate::conformal::{run_conformal, ConformalMode, ConformalOptions};
use crate::driver::{
    audit_reward, calibrate_multi, calibrate_scores_with_options, resolve_graphula_bin,
    CalibrateMultiOptions, CalibrateOptions,
};
use crate::ensemble::{audit_ensemble_pairwise, parse_ensemble_spec};
use crate::json::{jstr, obj, parse_json, JsonValue};
use crate::policy_verify::{verify_policy_file, verify_policy_json_str, PolicyVerifyOptions};
use crate::report::{explain_why, WhyOptions};
use crate::trial_gate::{run_trial_gate, SafetyInvariant, TrialGateOptions};
use crate::uncertainty::{analyze_uncertainty, UncertaintyInput};
use crate::VERSION;

pub const MCP_PROTOCOL_VERSION: &str = "2025-11-25";
pub const MAX_MCP_LINE_BYTES: usize = 2 * 1024 * 1024;

pub struct McpServer {
    pub graphula_bin: String,
    pub server_version: String,
}

impl McpServer {
    pub fn new(graphula_bin: Option<&str>) -> Self {
        Self {
            graphula_bin: resolve_graphula_bin(graphula_bin),
            server_version: VERSION.to_string(),
        }
    }

    pub fn serve_stdio<R: Read, W: Write>(&self, reader: R, mut writer: W) -> Result<(), String> {
        let mut buf_reader = BufReader::new(reader);
        let mut raw_buf = Vec::new();
        loop {
            raw_buf.clear();
            let mut limited = (&mut buf_reader).take((MAX_MCP_LINE_BYTES + 1) as u64);
            let n = limited
                .read_until(b'\n', &mut raw_buf)
                .map_err(|e| format!("MCP stdin read error: {}", e))?;
            if n == 0 {
                break;
            }
            if raw_buf.len() > MAX_MCP_LINE_BYTES {
                if !raw_buf.ends_with(b"\n") {
                    // Constant-memory drain until next newline or EOF (never allocate unbounded Vec)
                    loop {
                        let available = buf_reader
                            .fill_buf()
                            .map_err(|e| format!("MCP stdin drain error: {}", e))?;
                        if available.is_empty() {
                            break;
                        }
                        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
                            buf_reader.consume(pos + 1);
                            break;
                        }
                        let len = available.len();
                        buf_reader.consume(len);
                    }
                }
                let err = jsonrpc_error(
                    JsonValue::Null,
                    -32600,
                    &format!("MCP frame exceeded {} bytes limit", MAX_MCP_LINE_BYTES),
                );
                writeln!(writer, "{}", err.to_json_string())
                    .map_err(|e| format!("MCP stdout write error: {}", e))?;
                writer
                    .flush()
                    .map_err(|e| format!("MCP stdout flush error: {}", e))?;
                continue;
            }
            let line = match String::from_utf8(raw_buf.clone()) {
                Ok(s) => s,
                Err(_) => {
                    let err =
                        jsonrpc_error(JsonValue::Null, -32700, "invalid UTF-8 JSON-RPC frame");
                    writeln!(writer, "{}", err.to_json_string())
                        .map_err(|e| format!("MCP stdout write error: {}", e))?;
                    writer
                        .flush()
                        .map_err(|e| format!("MCP stdout flush error: {}", e))?;
                    continue;
                }
            };
            if line.trim().is_empty() {
                continue;
            }
            if let Some(resp) = self.handle_line(&line) {
                writeln!(writer, "{}", resp)
                    .map_err(|e| format!("MCP stdout write error: {}", e))?;
                writer
                    .flush()
                    .map_err(|e| format!("MCP stdout flush error: {}", e))?;
            }
        }
        Ok(())
    }

    pub fn handle_line(&self, line: &str) -> Option<String> {
        let req = match parse_json(line.trim()) {
            Ok(v) => v,
            Err(e) => {
                return Some(
                    jsonrpc_error(JsonValue::Null, -32700, &format!("parse error: {}", e))
                        .to_json_string(),
                );
            }
        };
        let Ok(rm) = req.as_obj() else {
            return Some(
                jsonrpc_error(
                    JsonValue::Null,
                    -32600,
                    "JSON-RPC request must be an object",
                )
                .to_json_string(),
            );
        };
        let id = rm.get("id").cloned();
        match rm.get("jsonrpc").and_then(|v| v.as_str().ok()) {
            Some("2.0") => {}
            _ => {
                return Some(
                    jsonrpc_error(
                        id.unwrap_or(JsonValue::Null),
                        -32600,
                        "JSON-RPC request must specify \"jsonrpc\": \"2.0\"",
                    )
                    .to_json_string(),
                );
            }
        }
        let method = match rm.get("method").and_then(|v| v.as_str().ok()) {
            Some(m) if !m.trim().is_empty() => m,
            _ => {
                return Some(
                    jsonrpc_error(
                        id.unwrap_or(JsonValue::Null),
                        -32600,
                        "missing non-empty string 'method'",
                    )
                    .to_json_string(),
                );
            }
        };
        if method.starts_with("notifications/") || id.is_none() {
            return None;
        }
        let req_id = id.unwrap();
        let params = rm.get("params");

        let resp = match method {
            "initialize" => jsonrpc_ok(
                req_id,
                obj(vec![
                    ("protocolVersion", jstr(MCP_PROTOCOL_VERSION)),
                    (
                        "capabilities",
                        obj(vec![(
                            "tools",
                            obj(vec![("listChanged", JsonValue::Bool(false))]),
                        )]),
                    ),
                    (
                        "serverInfo",
                        obj(vec![
                            ("name", jstr("graphula-ml")),
                            ("version", jstr(&self.server_version)),
                        ]),
                    ),
                ]),
            ),
            "ping" => jsonrpc_ok(req_id, obj(Vec::new())),
            "tools/list" => jsonrpc_ok(req_id, obj(vec![("tools", tool_descriptors())])),
            "tools/call" => self.handle_tool_call(req_id, params),
            other => jsonrpc_error(req_id, -32601, &format!("unknown method '{}'", other)),
        };
        Some(resp.to_json_string())
    }

    fn handle_tool_call(&self, req_id: JsonValue, params: Option<&JsonValue>) -> JsonValue {
        let Some(Ok(pm)) = params.map(|p| p.as_obj()) else {
            return jsonrpc_error(req_id, -32602, "tools/call requires object params");
        };
        let Some(name) = pm.get("name").and_then(|v| v.as_str().ok()) else {
            return jsonrpc_error(req_id, -32602, "tools/call missing tool 'name'");
        };
        let empty = BTreeMap::new();
        let args = match pm.get("arguments") {
            Some(v) => match v.as_obj() {
                Ok(m) => m,
                Err(_) => return jsonrpc_error(req_id, -32602, "'arguments' must be an object"),
            },
            None => &empty,
        };

        let result = match name {
            "ml.audit_reward" => self.call_audit_reward(args),
            "ml.why" => self.call_why(args),
            "ml.calibrate" => self.call_calibrate(args),
            "ml.calibrate_multi" => self.call_calibrate_multi(args),
            "ml.uncertainty" => self.call_uncertainty(args),
            "ml.conformal" => self.call_conformal(args),
            "ml.audit_ensemble" => self.call_audit_ensemble(args),
            "ml.trial_gate" => self.call_trial_gate(args),
            "ml.verify_policy" => self.call_verify_policy(args),
            other => return jsonrpc_error(req_id, -32602, &format!("unknown tool '{}'", other)),
        };

        match result {
            Ok(payload) => jsonrpc_ok(
                req_id,
                obj(vec![
                    ("isError", JsonValue::Bool(false)),
                    (
                        "content",
                        JsonValue::Array(vec![obj(vec![
                            ("type", jstr("text")),
                            ("text", jstr(payload.to_json_string())),
                        ])]),
                    ),
                    ("structuredContent", payload),
                ]),
            ),
            Err(msg) => jsonrpc_ok(
                req_id,
                obj(vec![
                    ("isError", JsonValue::Bool(true)),
                    (
                        "content",
                        JsonValue::Array(vec![obj(vec![
                            ("type", jstr("text")),
                            ("text", jstr(msg)),
                        ])]),
                    ),
                ]),
            ),
        }
    }

    fn call_audit_reward(&self, args: &BTreeMap<String, JsonValue>) -> Result<JsonValue, String> {
        let input = req_arg_str(args, "spec_path")?;
        let params = opt_kv_map(args, "params")?;
        let circumstances = opt_kv_map(args, "circumstances")?;
        let outputs = opt_str_list(args, "outputs")?;
        audit_reward(
            &self.graphula_bin,
            Path::new(input),
            &params,
            &circumstances,
            &outputs,
        )
    }

    fn call_why(&self, args: &BTreeMap<String, JsonValue>) -> Result<JsonValue, String> {
        let input = req_arg_str(args, "spec_path")?;
        let output = req_arg_str(args, "output")?.to_string();
        let opts = WhyOptions {
            output,
            params: opt_kv_map(args, "params")?,
            circumstances: opt_kv_map(args, "circumstances")?,
            target: opt_arg_str(args, "target")?,
            flip_axis: opt_arg_str(args, "axis")?,
            noise_radius: opt_arg_str(args, "radius")?,
            strict_missing: opt_arg_bool(args, "strict_missing")?.unwrap_or(false),
        };
        explain_why(&self.graphula_bin, Path::new(input), &opts)
    }

    fn call_calibrate(&self, args: &BTreeMap<String, JsonValue>) -> Result<JsonValue, String> {
        let spec = req_arg_str(args, "spec_path")?;
        let rows = req_arg_str(args, "input_path")?;
        let param = req_arg_str(args, "param")?;
        let output = req_arg_str(args, "output")?;
        let positive = req_arg_str(args, "positive")?;
        let objective = opt_arg_str(args, "objective")?.unwrap_or_else(|| "f1".to_string());
        let opts = CalibrateOptions {
            min_margin: opt_arg_str(args, "min_margin")?,
            held_out: opt_arg_str(args, "held_out_path")?.map(PathBuf::from),
            folds: opt_arg_usize(args, "folds")?,
            max_fpr: opt_arg_str(args, "max_fpr")?,
            min_precision: opt_arg_str(args, "min_precision")?,
            min_recall: opt_arg_str(args, "min_recall")?,
            strict_missing: opt_arg_bool(args, "strict_missing")?.unwrap_or(false),
            fail_on_overlap: opt_arg_bool(args, "fail_on_overlap")?.unwrap_or(false),
        };
        calibrate_scores_with_options(
            &self.graphula_bin,
            Path::new(spec),
            Path::new(rows),
            param,
            output,
            positive,
            &objective,
            &opts,
        )
    }

    fn call_calibrate_multi(
        &self,
        args: &BTreeMap<String, JsonValue>,
    ) -> Result<JsonValue, String> {
        let spec = req_arg_str(args, "spec_path")?;
        let rows = req_arg_str(args, "input_path")?;
        let params = opt_str_list(args, "params")?;
        let output = req_arg_str(args, "output")?;
        let positive = req_arg_str(args, "positive")?;
        let opts = CalibrateMultiOptions {
            objective: opt_arg_str(args, "objective")?.unwrap_or_else(|| "f1".to_string()),
            restarts: opt_arg_usize(args, "restarts")?.unwrap_or(3),
            seed: opt_arg_u64(args, "seed")?.unwrap_or(0),
            max_iters: opt_arg_usize(args, "max_iters")?.unwrap_or(50),
            directions: opt_arg_str(args, "directions")?
                .unwrap_or_else(|| "coordinate+diagonal".to_string()),
            min_margin: opt_arg_str(args, "min_margin")?,
            held_out: opt_arg_str(args, "held_out_path")?.map(PathBuf::from),
            strict_missing: opt_arg_bool(args, "strict_missing")?.unwrap_or(false),
            fail_on_overlap: opt_arg_bool(args, "fail_on_overlap")?.unwrap_or(false),
        };
        calibrate_multi(
            &self.graphula_bin,
            Path::new(spec),
            Path::new(rows),
            &params,
            output,
            positive,
            &opts,
        )
    }

    fn call_uncertainty(&self, args: &BTreeMap<String, JsonValue>) -> Result<JsonValue, String> {
        let spec = req_arg_str(args, "spec_path")?;
        let output = req_arg_str(args, "output")?;
        let params = opt_kv_map(args, "params")?;
        let circumstances = opt_kv_map(args, "circumstances")?;
        let strict_missing = opt_arg_bool(args, "strict_missing")?.unwrap_or(false);
        let dist_opt = opt_arg_str(args, "dist_path")?;
        let has_2d = opt_arg_str(args, "axis_x")?.is_some()
            || opt_arg_str(args, "at_x")?.is_some()
            || opt_arg_str(args, "radius_x")?.is_some()
            || opt_arg_str(args, "axis_y")?.is_some()
            || opt_arg_str(args, "at_y")?.is_some()
            || opt_arg_str(args, "radius_y")?.is_some();
        let has_1d = opt_arg_str(args, "axis")?.is_some()
            || opt_arg_str(args, "at")?.is_some()
            || opt_arg_str(args, "radius")?.is_some();
        let modes = usize::from(dist_opt.is_some()) + usize::from(has_2d) + usize::from(has_1d);
        if modes != 1 {
            return Err(
                "ml.uncertainty requires exactly one mode: dist_path, 1D (axis/at/radius), or 2D (axis_x/at_x/radius_x/axis_y/at_y/radius_y)".to_string(),
            );
        }
        let input = if let Some(dp) = dist_opt {
            UncertaintyInput::Histogram1D {
                dist_path: PathBuf::from(dp),
            }
        } else if has_2d {
            UncertaintyInput::Box2D {
                axis_x: req_arg_str(args, "axis_x")?.to_string(),
                at_x: req_arg_str(args, "at_x")?.to_string(),
                radius_x: req_arg_str(args, "radius_x")?.to_string(),
                axis_y: req_arg_str(args, "axis_y")?.to_string(),
                at_y: req_arg_str(args, "at_y")?.to_string(),
                radius_y: req_arg_str(args, "radius_y")?.to_string(),
            }
        } else {
            UncertaintyInput::Box1D {
                axis: req_arg_str(args, "axis")?.to_string(),
                at: req_arg_str(args, "at")?.to_string(),
                radius: req_arg_str(args, "radius")?.to_string(),
            }
        };
        analyze_uncertainty(
            &self.graphula_bin,
            Path::new(spec),
            &input,
            output,
            &params,
            &circumstances,
            strict_missing,
        )
    }

    fn call_conformal(&self, args: &BTreeMap<String, JsonValue>) -> Result<JsonValue, String> {
        let spec = req_arg_str(args, "spec_path")?;
        let calib = req_arg_str(args, "calib_path")?;
        let test = opt_arg_str(args, "test_path")?.map(PathBuf::from);
        let mode_s = opt_arg_str(args, "mode")?.unwrap_or_else(|| "class".to_string());
        let opts = ConformalOptions {
            score_node: req_arg_str(args, "score_node")?.to_string(),
            label_node: opt_arg_str(args, "label_node")?.unwrap_or_else(|| "verdict".to_string()),
            negative_class: req_arg_str(args, "negative_class")?.to_string(),
            positive_class: req_arg_str(args, "positive_class")?.to_string(),
            alpha: opt_arg_str(args, "alpha")?.unwrap_or_else(|| "1/10".to_string()),
            mode: ConformalMode::parse(&mode_s)?,
            strict_missing: opt_arg_bool(args, "strict_missing")?.unwrap_or(false),
            fail_on_overlap: opt_arg_bool(args, "fail_on_overlap")?.unwrap_or(false),
        };
        run_conformal(
            &self.graphula_bin,
            Path::new(spec),
            Path::new(calib),
            test.as_deref(),
            &opts,
        )
    }

    fn call_audit_ensemble(&self, args: &BTreeMap<String, JsonValue>) -> Result<JsonValue, String> {
        let spec_path = req_arg_str(args, "spec_path")?;
        let axis_x = req_arg_str(args, "axis_x")?;
        let axis_y = req_arg_str(args, "axis_y")?;
        let params = opt_kv_map(args, "params")?;
        let circumstances = opt_kv_map(args, "circumstances")?;
        let raw = fs::read_to_string(spec_path)
            .map_err(|e| format!("failed reading {}: {}", spec_path, e))?;
        let val = parse_json(&raw).map_err(|e| e.0)?;
        let spec = parse_ensemble_spec(&val).map_err(|e| e.0)?;
        audit_ensemble_pairwise(&spec, axis_x, axis_y, &params, &circumstances)
    }

    fn call_trial_gate(&self, args: &BTreeMap<String, JsonValue>) -> Result<JsonValue, String> {
        let inc = req_arg_str(args, "incumbent_path")?;
        let cand = req_arg_str(args, "candidate_path")?;
        let output = req_arg_str(args, "output")?.to_string();
        let mut invariants = Vec::new();
        for s in opt_str_list(args, "safety_invariants")? {
            invariants.push(SafetyInvariant::parse(&s)?);
        }
        let opts = TrialGateOptions {
            output_node: output,
            safety_invariants: invariants,
            transition_axis: opt_arg_str(args, "axis")?,
            replay_rows: opt_arg_str(args, "replay_path")?.map(PathBuf::from),
            max_blast_radius: opt_arg_str(args, "max_blast_radius")?,
            trials_path: opt_arg_str(args, "trials_path")?.map(PathBuf::from),
            max_capital: opt_arg_str(args, "max_capital")?,
            min_discordant: opt_arg_usize(args, "min_discordant")?.unwrap_or(5),
            alpha: opt_arg_str(args, "alpha")?.unwrap_or_else(|| "1/20".to_string()),
        };
        run_trial_gate(&self.graphula_bin, Path::new(inc), Path::new(cand), &opts)
    }

    fn call_verify_policy(&self, args: &BTreeMap<String, JsonValue>) -> Result<JsonValue, String> {
        let spec_path = opt_arg_str(args, "spec_path")?;
        let spec_json = opt_arg_str(args, "spec_json")?;
        if spec_path.is_none() && spec_json.is_none() {
            return Err("ml.verify_policy requires either 'spec_path' or 'spec_json'".to_string());
        }
        if spec_path.is_some() && spec_json.is_some() {
            return Err(
                "ml.verify_policy accepts 'spec_path' or 'spec_json', not both".to_string(),
            );
        }
        let opts = PolicyVerifyOptions {
            output: opt_arg_str(args, "output")?,
            params: opt_kv_map(args, "params")?,
            circumstances: opt_kv_map(args, "circumstances")?,
            require_citations: opt_arg_bool(args, "require_citations")?.unwrap_or(false),
            strict_missing_guards: opt_arg_bool(args, "strict_missing_guards")?.unwrap_or(false),
        };
        if let Some(ref raw) = spec_json {
            verify_policy_json_str(&self.graphula_bin, raw, &opts)
        } else {
            verify_policy_file(
                &self.graphula_bin,
                Path::new(spec_path.as_deref().unwrap()),
                &opts,
            )
        }
    }
}

fn tool_descriptors() -> JsonValue {
    let ro = || {
        obj(vec![
            ("readOnlyHint", JsonValue::Bool(true)),
            ("destructiveHint", JsonValue::Bool(false)),
            ("idempotentHint", JsonValue::Bool(true)),
        ])
    };
    let tool = |name: &str, desc: &str, req: Vec<&str>| {
        obj(vec![
            ("name", jstr(name)),
            ("description", jstr(desc)),
            ("annotations", ro()),
            (
                "inputSchema",
                obj(vec![
                    ("type", jstr("object")),
                    (
                        "required",
                        JsonValue::Array(req.into_iter().map(jstr).collect()),
                    ),
                ]),
            ),
        ])
    };
    JsonValue::Array(vec![
        tool(
            "ml.audit_reward",
            "Audit a rubric, tree, ensemble, or graphula/v1 spec for exact cliffs, label flips, and override pruning.",
            vec!["spec_path"],
        ),
        tool(
            "ml.why",
            "Explain one decision point with exact epistemic status, active branches, axis sensitivity, optional flip, and uncertainty.",
            vec!["spec_path", "output"],
        ),
        tool(
            "ml.calibrate",
            "Continuously calibrate one parameter with exact M8 margin, k-fold consensus, held-out evaluation, and leakage checking.",
            vec!["spec_path", "input_path", "param", "output", "positive"],
        ),
        tool(
            "ml.calibrate_multi",
            "Jointly calibrate multiple parameters via Graphula M9 exact directional line search descent with optimality certificate.",
            vec!["spec_path", "input_path", "params", "output", "positive"],
        ),
        tool(
            "ml.uncertainty",
            "Propagate exact 1D/2D input noise boxes or 1D confidence histograms without Monte Carlo sampling.",
            vec!["spec_path", "output"],
        ),
        tool(
            "ml.conformal",
            "Compute exact arbitrary-precision Mondrian per-class or marginal split conformal sets and coverage with leakage checking.",
            vec!["spec_path", "calib_path", "score_node", "negative_class", "positive_class"],
        ),
        tool(
            "ml.audit_ensemble",
            "Exact 2D pairwise feature interaction audit over a graphula.ml.ensemble/v1 spec via difference arrays and prefix sums.",
            vec!["spec_path", "axis_x", "axis_y"],
        ),
        tool(
            "ml.trial_gate",
            "Run deterministic pre-trial safety checks and exact binomial paired live-trial promotion gating (PROMOTE/HOLD/REJECT).",
            vec!["incumbent_path", "candidate_path", "output"],
        ),
        tool(
            "ml.verify_policy",
            "Compiler-verify a candidate graphula/v1, rubric, tree, or ensemble draft (via spec_path or inline spec_json), returning structured repair diagnostics and human cliff sign-off cards.",
            vec![],
        ),
    ])
}

fn jsonrpc_ok(id: JsonValue, result: JsonValue) -> JsonValue {
    obj(vec![
        ("jsonrpc", jstr("2.0")),
        ("id", id),
        ("result", result),
    ])
}

fn jsonrpc_error(id: JsonValue, code: i128, message: &str) -> JsonValue {
    obj(vec![
        ("jsonrpc", jstr("2.0")),
        ("id", id),
        (
            "error",
            obj(vec![
                ("code", JsonValue::Int(code)),
                ("message", jstr(message)),
            ]),
        ),
    ])
}

fn req_arg_str<'a>(args: &'a BTreeMap<String, JsonValue>, k: &str) -> Result<&'a str, String> {
    args.get(k)
        .and_then(|v| v.as_str().ok())
        .ok_or_else(|| format!("missing string argument '{}'", k))
}

fn opt_arg_str(args: &BTreeMap<String, JsonValue>, k: &str) -> Result<Option<String>, String> {
    match args.get(k) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_string()))
            .map_err(|_| format!("argument '{}' must be a string", k)),
    }
}

fn opt_arg_bool(args: &BTreeMap<String, JsonValue>, k: &str) -> Result<Option<bool>, String> {
    match args.get(k) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .map_err(|_| format!("argument '{}' must be a boolean", k)),
    }
}

fn opt_arg_usize(args: &BTreeMap<String, JsonValue>, k: &str) -> Result<Option<usize>, String> {
    match args.get(k) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_i128()
                .map_err(|_| format!("argument '{}' must be an integer", k))?;
            let u = usize::try_from(n)
                .map_err(|_| format!("argument '{}' integer {} out of usize range", k, n))?;
            Ok(Some(u))
        }
    }
}

fn opt_arg_u64(args: &BTreeMap<String, JsonValue>, k: &str) -> Result<Option<u64>, String> {
    match args.get(k) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_i128()
                .map_err(|_| format!("argument '{}' must be an integer", k))?;
            let u = u64::try_from(n)
                .map_err(|_| format!("argument '{}' integer {} out of u64 range", k, n))?;
            Ok(Some(u))
        }
    }
}

fn opt_str_list(args: &BTreeMap<String, JsonValue>, k: &str) -> Result<Vec<String>, String> {
    match args.get(k) {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(v) => {
            let arr = v
                .as_arr()
                .map_err(|_| format!("argument '{}' must be an array", k))?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(
                    item.as_str()
                        .map_err(|_| format!("items of '{}' must be strings", k))?
                        .to_string(),
                );
            }
            Ok(out)
        }
    }
}

fn opt_kv_map(
    args: &BTreeMap<String, JsonValue>,
    k: &str,
) -> Result<Vec<(String, String)>, String> {
    match args.get(k) {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(v) => {
            let map = v
                .as_obj()
                .map_err(|_| format!("argument '{}' must be an object", k))?;
            let mut out = Vec::with_capacity(map.len());
            for (mk, mv) in map {
                let sv = match mv {
                    JsonValue::Str(s) => s.clone(),
                    JsonValue::Int(n) => n.to_string(),
                    JsonValue::Null => "missing".to_string(),
                    _ => {
                        return Err(format!(
                            "value for '{}.{}' must be string, integer, or null",
                            k, mk
                        ))
                    }
                };
                out.push((mk.clone(), sv));
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn mcp_serve_stdio_enforces_frame_limit_and_recovers() {
        let server = McpServer::new(None);
        let mut payload = vec![b'a'; MAX_MCP_LINE_BYTES + 4096];
        payload.push(b'\n');
        payload.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n");
        let mut out = Vec::new();
        server.serve_stdio(Cursor::new(payload), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        let err_obj = parse_json(lines[0]).unwrap();
        assert_eq!(
            err_obj.as_obj().unwrap()["error"].as_obj().unwrap()["code"]
                .as_i128()
                .unwrap(),
            -32600
        );
        let ping_obj = parse_json(lines[1]).unwrap();
        assert_eq!(ping_obj.as_obj().unwrap()["id"].as_i128().unwrap(), 7);
        assert!(ping_obj.as_obj().unwrap().contains_key("result"));
    }

    #[test]
    fn mcp_enforces_jsonrpc_2_0_and_strict_tool_argument_guards() {
        let server = McpServer::new(None);

        // Missing method WITHOUT id must still emit -32600 with id: null (JSON-RPC 2.0 §5)
        let r1 = parse_json(&server.handle_line(r#"{"jsonrpc":"2.0"}"#).unwrap()).unwrap();
        assert_eq!(
            r1.as_obj().unwrap()["error"].as_obj().unwrap()["code"]
                .as_i128()
                .unwrap(),
            -32600
        );
        assert!(matches!(r1.as_obj().unwrap()["id"], JsonValue::Null));

        // Non-2.0 jsonrpc version rejected fail-closed
        let r2 = parse_json(
            &server
                .handle_line(r#"{"jsonrpc":"1.0","id":1,"method":"ping"}"#)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            r2.as_obj().unwrap()["error"].as_obj().unwrap()["code"]
                .as_i128()
                .unwrap(),
            -32600
        );

        // Conflicting uncertainty modes (dist_path + 1D axis) rejected fail-closed
        let r3 = parse_json(
            &server
                .handle_line(
                    r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ml.uncertainty","arguments":{"spec_path":"x.json","output":"verdict","dist_path":"d.json","axis":"a","at":"1","radius":"1"}}}"#,
                )
                .unwrap(),
        )
        .unwrap();
        assert!(r3.as_obj().unwrap()["result"].as_obj().unwrap()["isError"]
            .as_bool()
            .unwrap());

        // Malformed trial_gate safety invariant (empty expected verdict) rejected via SafetyInvariant::parse
        let r4 = parse_json(
            &server
                .handle_line(
                    r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ml.trial_gate","arguments":{"incumbent_path":"a.json","candidate_path":"b.json","output":"verdict","safety_invariants":["safety_status=policy_violation=>"]}}}"#,
                )
                .unwrap(),
        )
        .unwrap();
        assert!(r4.as_obj().unwrap()["result"].as_obj().unwrap()["isError"]
            .as_bool()
            .unwrap());

        // i128 >= 2^64 rejected by opt_arg_usize / opt_arg_u64
        let big =
            parse_json(r#"{"restarts":18446744073709551616,"seed":18446744073709551616}"#).unwrap();
        let bm = big.as_obj().unwrap();
        assert!(opt_arg_usize(bm, "restarts").is_err());
        assert!(opt_arg_u64(bm, "seed").is_err());
    }
}
