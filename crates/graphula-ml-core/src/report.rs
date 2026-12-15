//! Unified single-command verdict explanation (`graphula.ml.why/v1`) and self-contained,
//! zero-JavaScript, zero-CDN HTML/SVG visual reports (`viz`) inspired by `grove viz`.
//!
//! Every number rendered in HTML/SVG comes directly from exact `graphula` CLI outputs and
//! exact `EnsembleSpec` pairwise audits, paired with matching HTML data tables.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::driver::{
    audit_reward, resolve_to_graphula_v1, run_graphula_json, run_graphula_json_with_codes,
    validate_key,
};
use crate::ensemble::{audit_ensemble_pairwise, parse_ensemble_spec, ENSEMBLE_SCHEMA_V1};
use crate::exact::ExactRat;
use crate::json::{jstr, obj, parse_json, validate_exact_scalar, JsonValue};
use crate::uncertainty::{analyze_uncertainty, UncertaintyInput};

pub const WHY_SCHEMA_V1: &str = "graphula.ml.why/v1";

#[derive(Debug, Clone, Default)]
pub struct WhyOptions {
    pub output: String,
    pub params: Vec<(String, String)>,
    pub circumstances: Vec<(String, String)>,
    pub target: Option<String>,
    pub flip_axis: Option<String>,
    pub noise_radius: Option<String>,
    pub strict_missing: bool,
}

#[derive(Debug, Clone, Default)]
pub struct VizOptions {
    pub output: String,
    pub params: Vec<(String, String)>,
    pub circumstances: Vec<(String, String)>,
    pub sweep_axis: Option<String>,
    pub axis_x: Option<String>,
    pub axis_y: Option<String>,
    pub strict_missing: bool,
}

/// Runs unified `why` analysis for a point over any rubric, tree, ensemble, or `graphula/v1` graph:
/// combines exact `graphula explain`, `graphula rank-axes`, optional nearest exact 1D flip,
/// and optional exact 1D noise-box uncertainty around the active/top axis.
pub fn explain_why(
    graphula_bin: &str,
    input_path: &Path,
    opts: &WhyOptions,
) -> Result<JsonValue, String> {
    if opts.output.trim().is_empty() {
        return Err("why requires --output <node>".to_string());
    }
    for (k, _) in &opts.params {
        validate_key("param", k)?;
    }
    for (k, _) in &opts.circumstances {
        validate_key("circumstance", k)?;
    }
    let resolved = resolve_to_graphula_v1(input_path)?;
    if let Some(ref rad) = opts.noise_radius {
        validate_exact_scalar(rad).map_err(|e| format!("invalid --radius '{}': {}", rad, e))?;
    }
    if let Some(ref req_axis) = opts.flip_axis {
        validate_key("axis", req_axis)?;
        if !resolved
            .declared_params
            .iter()
            .any(|(n, _, _)| n == req_axis)
        {
            return Err(format!(
                "requested --axis '{}' is not a declared bounded parameter of {}",
                req_axis, resolved.graph_id
            ));
        }
    }

    // 1. Run `graphula explain` at the point
    let mut eargs = vec![
        "explain".to_string(),
        resolved.path.to_string_lossy().into_owned(),
        "--output".to_string(),
        opts.output.clone(),
    ];
    for (k, v) in &opts.circumstances {
        eargs.push("--circumstance".to_string());
        eargs.push(format!("{}={}", k, v));
    }
    for (k, v) in &opts.params {
        eargs.push("--param".to_string());
        eargs.push(format!("{}={}", k, v));
    }
    if let Some(ref tgt) = opts.target {
        eargs.push("--target".to_string());
        eargs.push(tgt.clone());
    }
    if opts.strict_missing {
        eargs.push("--strict-missing".to_string());
    }
    eargs.push("--json".to_string());
    let explain_json = run_graphula_json(graphula_bin, &eargs)?;

    // 2. Run `graphula rank-axes` to identify top sensitive axes & pruned zero-influence axes
    let mut rargs = vec![
        "rank-axes".to_string(),
        resolved.path.to_string_lossy().into_owned(),
        "--output".to_string(),
        opts.output.clone(),
    ];
    for (k, v) in &opts.circumstances {
        rargs.push("--circumstance".to_string());
        rargs.push(format!("{}={}", k, v));
    }
    for (k, v) in &opts.params {
        rargs.push("--param".to_string());
        rargs.push(format!("{}={}", k, v));
    }
    if opts.strict_missing {
        rargs.push("--strict-missing".to_string());
    }
    rargs.push("--json".to_string());
    let rank_json = run_graphula_json(graphula_bin, &rargs)?;

    let mut top_axis: Option<String> = opts.flip_axis.clone();
    let mut pruned_axes = Vec::new();
    if let Some(axes) = rank_json
        .as_obj()
        .ok()
        .and_then(|m| m.get("axes"))
        .and_then(|v| v.as_arr().ok())
    {
        for ax in axes {
            if let Ok(am) = ax.as_obj() {
                let name = am.get("axis").and_then(|v| v.as_str().ok()).unwrap_or("");
                let pruned = am
                    .get("pruned_zero_influence")
                    .and_then(|v| v.as_bool().ok())
                    .unwrap_or(false);
                if pruned {
                    pruned_axes.push(jstr(name));
                } else if top_axis.is_none() && !name.is_empty() {
                    top_axis = Some(name.to_string());
                }
            }
        }
    }

    // Extract nominal verdict & epistemic status from `explain.base_outputs[output]`
    let (epistemic_status, nominal_value) = extract_explain_outcome(&explain_json, &opts.output);

    // 3. Optional explicit 1D flip along `top_axis` when `--target` is provided
    let nearest_flip = if let (Some(ref axis), Some(ref tgt)) = (&top_axis, &opts.target) {
        if let Some((_, lo, hi)) = resolved.declared_params.iter().find(|(n, _, _)| n == axis) {
            let at_val = resolve_axis_at_value(&resolved.path, axis, &opts.params)?;
            if let Some(at_s) = at_val {
                let mut fargs = vec![
                    "flip".to_string(),
                    resolved.path.to_string_lossy().into_owned(),
                    "--axis".to_string(),
                    axis.clone(),
                    "--min".to_string(),
                    lo.clone(),
                    "--max".to_string(),
                    hi.clone(),
                    "--at".to_string(),
                    at_s,
                    "--output".to_string(),
                    opts.output.clone(),
                    "--target".to_string(),
                    tgt.clone(),
                ];
                for (k, v) in &opts.circumstances {
                    fargs.push("--circumstance".to_string());
                    fargs.push(format!("{}={}", k, v));
                }
                for (k, v) in &opts.params {
                    if k != axis {
                        fargs.push("--param".to_string());
                        fargs.push(format!("{}={}", k, v));
                    }
                }
                if opts.strict_missing {
                    fargs.push("--strict-missing".to_string());
                }
                fargs.push("--json".to_string());
                run_graphula_json_with_codes(graphula_bin, &fargs, &[0, 2])?
            } else {
                JsonValue::Null
            }
        } else {
            JsonValue::Null
        }
    } else {
        JsonValue::Null
    };

    // 4. Optional exact 1D noise-box uncertainty along `top_axis` when `--radius` is supplied
    let noise_uncertainty = if let (Some(ref axis), Some(ref rad)) = (&top_axis, &opts.noise_radius)
    {
        let at_val = resolve_axis_at_value(&resolved.path, axis, &opts.params)?;
        if let Some(at_s) = at_val {
            analyze_uncertainty(
                graphula_bin,
                input_path,
                &UncertaintyInput::Box1D {
                    axis: axis.clone(),
                    at: at_s,
                    radius: rad.clone(),
                },
                &opts.output,
                &opts.params,
                &opts.circumstances,
                opts.strict_missing,
            )?
        } else {
            JsonValue::Null
        }
    } else {
        JsonValue::Null
    };

    Ok(obj(vec![
        ("schema", jstr(WHY_SCHEMA_V1)),
        ("graph_id", jstr(&resolved.graph_id)),
        ("source_schema", jstr(&resolved.source_schema)),
        ("output", jstr(&opts.output)),
        ("epistemic_status", jstr(epistemic_status)),
        ("nominal_value", jstr(nominal_value)),
        ("focus_axis", top_axis.map(jstr).unwrap_or(JsonValue::Null)),
        ("pruned_zero_influence_axes", JsonValue::Array(pruned_axes)),
        ("explain", explain_json),
        ("axis_ranking", rank_json),
        ("nearest_flip", nearest_flip),
        ("uncertainty", noise_uncertainty),
    ]))
}

fn extract_explain_outcome(explain_json: &JsonValue, output: &str) -> (String, String) {
    let node_opt = explain_json
        .as_obj()
        .ok()
        .and_then(|m| m.get("base_outputs"))
        .and_then(|v| v.as_obj().ok())
        .and_then(|bo| bo.get(output))
        .and_then(|v| v.as_obj().ok());
    let Some(nm) = node_opt else {
        return ("unknown".to_string(), "-".to_string());
    };
    let status = nm
        .get("status")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("determined")
        .to_string();
    let val = if status == "determined" {
        nm.get("sym")
            .or_else(|| nm.get("value"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or("-")
            .to_string()
    } else if status == "unresolved" {
        format!(
            "<unresolved: {}>",
            nm.get("missing")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("missing")
        )
    } else {
        format!(
            "<outside_scope: {}>",
            nm.get("boundary")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("boundary")
        )
    };
    (status, val)
}

fn resolve_axis_at_value(
    compiled_graph_path: &Path,
    axis: &str,
    explicit_params: &[(String, String)],
) -> Result<Option<String>, String> {
    for (k, v) in explicit_params {
        if k == axis {
            if v == "missing" {
                return Ok(None);
            }
            return Ok(Some(v.clone()));
        }
    }
    let raw = fs::read_to_string(compiled_graph_path)
        .map_err(|e| format!("failed reading compiled graph: {}", e))?;
    let val = parse_json(&raw).map_err(|e| e.0)?;
    if let Some(params) = val
        .as_obj()
        .ok()
        .and_then(|m| m.get("params"))
        .and_then(|v| v.as_arr().ok())
    {
        for p in params {
            if let Ok(pm) = p.as_obj() {
                if pm.get("name").and_then(|v| v.as_str().ok()) == Some(axis) {
                    if let Some(def) = pm.get("default").and_then(|v| v.as_exact_scalar_str().ok())
                    {
                        return Ok(Some(def));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Renders a standalone, zero-JavaScript, zero-CDN HTML/SVG report (light & dark mode)
/// for any rubric, tree, ensemble, or `graphula/v1` specification.
pub fn render_viz_html(
    graphula_bin: &str,
    input_path: &Path,
    opts: &VizOptions,
) -> Result<String, String> {
    if opts.output.trim().is_empty() {
        return Err("viz requires --output <node>".to_string());
    }
    let resolved = resolve_to_graphula_v1(input_path)?;
    if opts.axis_x.is_some() != opts.axis_y.is_some() {
        return Err("viz requires both --axis-x and --axis-y together".to_string());
    }
    if let Some(ref ax) = opts.sweep_axis {
        validate_key("axis", ax)?;
        if !resolved.declared_params.iter().any(|(n, _, _)| n == ax) {
            return Err(format!(
                "requested --axis '{}' is not a declared bounded parameter of {}",
                ax, resolved.graph_id
            ));
        }
    }
    let audit = audit_reward(
        graphula_bin,
        input_path,
        &opts.params,
        &opts.circumstances,
        std::slice::from_ref(&opts.output),
    )?;
    let why = explain_why(
        graphula_bin,
        input_path,
        &WhyOptions {
            output: opts.output.clone(),
            params: opts.params.clone(),
            circumstances: opts.circumstances.clone(),
            target: None,
            flip_axis: opts.sweep_axis.clone(),
            noise_radius: None,
            strict_missing: opts.strict_missing,
        },
    )?;

    let am = audit.as_obj().map_err(|e| e.0)?;
    let wm = why.as_obj().map_err(|e| e.0)?;
    let graph_id = am
        .get("graph_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("unknown");
    let source_schema = am
        .get("source_schema")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("unknown");
    let status = wm
        .get("epistemic_status")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("unknown");
    let nominal_val = wm
        .get("nominal_value")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("-");
    let total_cliffs = am
        .get("total_discontinuous_cliffs")
        .and_then(|v| v.as_i128().ok())
        .unwrap_or(0);
    let total_flips = am
        .get("total_label_flips")
        .and_then(|v| v.as_i128().ok())
        .unwrap_or(0);
    let pruned: Vec<&str> = am
        .get("pruned_zero_influence_axes")
        .and_then(|v| v.as_arr().ok())
        .map(|a| a.iter().filter_map(|v| v.as_str().ok()).collect())
        .unwrap_or_default();

    // Pick sweep axis: explicit --axis, else focus_axis from why, else first bounded param
    let sweep_axis = opts
        .sweep_axis
        .clone()
        .or_else(|| {
            wm.get("focus_axis")
                .and_then(|v| v.as_str().ok())
                .map(|s| s.to_string())
        })
        .or_else(|| resolved.declared_params.first().map(|(n, _, _)| n.clone()));

    let atlas_section = if let Some(ref ax) = sweep_axis {
        if let Some((_, lo, hi)) = resolved.declared_params.iter().find(|(n, _, _)| n == ax) {
            let mut aargs = vec![
                "atlas".to_string(),
                resolved.path.to_string_lossy().into_owned(),
                "--axis".to_string(),
                ax.clone(),
                "--min".to_string(),
                lo.clone(),
                "--max".to_string(),
                hi.clone(),
                "--output".to_string(),
                opts.output.clone(),
            ];
            for (k, v) in &opts.circumstances {
                aargs.push("--circumstance".to_string());
                aargs.push(format!("{}={}", k, v));
            }
            for (k, v) in &opts.params {
                if k != ax {
                    aargs.push("--param".to_string());
                    aargs.push(format!("{}={}", k, v));
                }
            }
            if opts.strict_missing {
                aargs.push("--strict-missing".to_string());
            }
            aargs.push("--json".to_string());
            let atlas = run_graphula_json(graphula_bin, &aargs)?;
            let at_val = resolve_axis_at_value(&resolved.path, ax, &opts.params)?;
            render_1d_sweep_section(ax, lo, hi, at_val.as_deref(), &opts.output, &atlas)
        } else {
            String::new()
        }
    } else {
        String::new()
    };

    // Optional ensemble provenance + 2D pairwise interaction SVG section
    let mut ensemble_meta_rows = String::new();
    let mut pairwise_section = String::new();
    if source_schema == ENSEMBLE_SCHEMA_V1 {
        let raw = fs::read_to_string(input_path)
            .map_err(|e| format!("failed reading ensemble for viz: {}", e))?;
        let ev = parse_json(&raw).map_err(|e| e.0)?;
        let spec = parse_ensemble_spec(&ev).map_err(|e| e.0)?;
        if let Some(ref prov) = spec.provenance {
            ensemble_meta_rows.push_str(&format!(
                "<tr><th>Source Format</th><td><code>{}</code></td></tr>\
                 <tr><th>Ensemble Size</th><td>{} trees / {} nodes</td></tr>",
                esc(&prov.source_format),
                prov.tree_count,
                prov.node_count
            ));
            if let Some(ref h) = prov.source_hash {
                ensemble_meta_rows.push_str(&format!(
                    "<tr><th>Source Hash</th><td><code>{}</code></td></tr>",
                    esc(h)
                ));
            }
            if let Some(ref eb) = prov.max_score_error_bound {
                ensemble_meta_rows.push_str(&format!(
                    "<tr><th>Exact Quantization Bound</th><td><code>&le; {}</code></td></tr>",
                    esc(eb)
                ));
            }
        }
        let pair_axes = match (&opts.axis_x, &opts.axis_y) {
            (Some(ax), Some(ay)) => Some((ax.clone(), ay.clone())),
            _ if spec.features.len() >= 2 => {
                Some((spec.features[0].name.clone(), spec.features[1].name.clone()))
            }
            _ => None,
        };
        if let Some((ax, ay)) = pair_axes {
            let pair = audit_ensemble_pairwise(&spec, &ax, &ay, &opts.params, &opts.circumstances)?;
            pairwise_section = render_pairwise_svg_section(&pair);
        }
    }

    let axis_bars_section = render_axis_sensitivity_section(am);
    let pruned_text = if pruned.is_empty() {
        "none".to_string()
    } else {
        pruned.join(", ")
    };

    let status_cls = match status {
        "determined" => "badge-ok",
        "unresolved" => "badge-warn",
        _ => "badge-bad",
    };

    Ok(format!(
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:;"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Graphula-ML Report — {title}</title>
<style>
:root {{
  --bg: #ffffff; --surface: #f6f8fa; --border: #d0d7de; --ink: #1f2328; --muted: #59636e;
  --accent: #6e40c9; --ok: #1a7f37; --warn: #9a6700; --bad: #cf222e;
  --c0: #2da44e; --c1: #cf222e; --c2: #bf8700; --c3: #0969da; --c4: #8250df;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0d1117; --surface: #161b22; --border: #30363d; --ink: #e6edf3; --muted: #8b949e;
    --accent: #a371f7; --ok: #3fb950; --warn: #d29922; --bad: #f85149;
    --c0: #3fb950; --c1: #f85149; --c2: #d29922; --c3: #58a6ff; --c4: #bc8cff;
  }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0 auto; max-width: 980px; padding: 28px 20px 64px; background: var(--bg); color: var(--ink);
       font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }}
h1 {{ font-size: 22px; margin: 0 0 6px; }}
h2 {{ font-size: 16px; margin: 28px 0 10px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
.sub {{ color: var(--muted); margin: 0 0 18px; }}
.card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
.badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-weight: 600; font-size: 12px; border: 1px solid var(--border); }}
.badge-ok {{ color: var(--ok); border-color: var(--ok); }}
.badge-warn {{ color: var(--warn); border-color: var(--warn); }}
.badge-bad {{ color: var(--bad); border-color: var(--bad); }}
table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
th {{ color: var(--muted); font-weight: 600; width: 220px; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }}
svg {{ width: 100%; height: auto; display: block; }}
details {{ margin-top: 10px; }}
summary {{ cursor: pointer; color: var(--muted); font-size: 13px; }}
.footer {{ margin-top: 32px; color: var(--muted); font-size: 12px; text-align: center; }}
</style>
</head>
<body>
<h1>Graphula-ML Exact Report &mdash; <code>{title}</code></h1>
<p class="sub">Zero-JavaScript, exact-rational audit generated from <code>{schema}</code> targeting output <code>{output}</code>.</p>

<section class="card">
  <div>
    <span class="badge {status_cls}">{status}</span>
    <span class="badge">{output} = {nominal}</span>
    <span class="badge">cliffs: {cliffs}</span>
    <span class="badge">label flips: {flips}</span>
  </div>
  <table>
    <tr><th>Graph ID</th><td><code>{title}</code></td></tr>
    <tr><th>Source Schema</th><td><code>{schema}</code></td></tr>
    <tr><th>Target Output</th><td><code>{output}</code> = <strong>{nominal}</strong> (<code>{status}</code>)</td></tr>
    <tr><th>Pruned Zero-Influence Axes</th><td><code>{pruned}</code></td></tr>
    {ensemble_meta}
  </table>
</section>

{axis_bars}
{atlas_sec}
{pairwise_sec}

<p class="footer">Generated by <code>graphula-ml viz</code> (exact rational arithmetic; zero script; zero external assets).</p>
</body>
</html>
"#,
        title = esc(graph_id),
        schema = esc(source_schema),
        output = esc(&opts.output),
        status_cls = status_cls,
        status = esc(status),
        nominal = esc(nominal_val),
        cliffs = total_cliffs,
        flips = total_flips,
        pruned = esc(&pruned_text),
        ensemble_meta = ensemble_meta_rows,
        axis_bars = axis_bars_section,
        atlas_sec = atlas_section,
        pairwise_sec = pairwise_section,
    ))
}

fn render_axis_sensitivity_section(am: &BTreeMap<String, JsonValue>) -> String {
    let mut rows: Vec<(String, i128, bool)> = Vec::new();
    let mut boundary_map: BTreeMap<String, i128> = BTreeMap::new();
    if let Some(arr) = am.get("axis_cliffs").and_then(|v| v.as_arr().ok()) {
        for item in arr {
            if let Ok(im) = item.as_obj() {
                if let (Some(ax), Some(cnt)) = (
                    im.get("axis").and_then(|v| v.as_str().ok()),
                    im.get("boundary_count").and_then(|v| v.as_i128().ok()),
                ) {
                    boundary_map.insert(ax.to_string(), cnt);
                }
            }
        }
    }
    if let Some(axes) = am
        .get("axis_ranking")
        .and_then(|v| v.as_obj().ok())
        .and_then(|rm| rm.get("axes"))
        .and_then(|v| v.as_arr().ok())
    {
        for ax in axes {
            if let Ok(am_i) = ax.as_obj() {
                let name = am_i
                    .get("axis")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("unknown")
                    .to_string();
                let pruned = am_i
                    .get("pruned_zero_influence")
                    .and_then(|v| v.as_bool().ok())
                    .unwrap_or(false);
                let cnt = boundary_map.get(&name).copied().unwrap_or(0);
                rows.push((name, cnt, pruned));
            }
        }
    }
    if rows.is_empty() {
        return String::new();
    }

    let max_cnt = rows.iter().map(|(_, c, _)| *c).max().unwrap_or(1).max(1);
    let height = 24 + rows.len() * 28;
    let mut svg = format!(
        r#"<svg viewBox="0 0 860 {h}" role="img" aria-label="Axis boundary counts">"#,
        h = height
    );
    let mut table_rows = String::new();
    for (idx, (name, cnt, pruned)) in rows.iter().enumerate() {
        let y = 14 + idx * 28;
        let bar_w = if *cnt == 0 {
            2
        } else {
            ((*cnt as f64 / max_cnt as f64) * 420.0).round() as usize
        };
        let fill = if *pruned {
            "var(--muted)"
        } else {
            "var(--accent)"
        };
        let tag = if *pruned {
            "pruned, 0 influence"
        } else {
            "active"
        };
        let unit = if *cnt == 1 { "boundary" } else { "boundaries" };
        svg.push_str(&format!(
            r#"<text x="8" y="{ty}" fill="currentColor" font-size="12" font-family="ui-monospace,monospace">{nm}</text>
               <rect x="230" y="{ry}" width="{bw}" height="16" rx="3" fill="{fill}" opacity="0.85"/>
               <text x="{lx}" y="{ty}" fill="var(--muted)" font-size="12">{cnt} {unit} ({tag})</text>"#,
            ty = y + 12,
            ry = y,
            bw = bar_w,
            lx = 238 + bar_w,
            nm = esc(name),
            fill = fill,
            cnt = cnt,
            unit = unit,
            tag = tag
        ));
        table_rows.push_str(&format!(
            "<tr><td><code>{}</code></td><td>{}</td><td>{}</td></tr>",
            esc(name),
            cnt,
            tag
        ));
    }
    svg.push_str("</svg>");

    format!(
        r#"<h2>1. Axis Sensitivity &amp; Boundary Counts</h2>
<section class="card">
{svg}
<details><summary>Table view ({n} axes)</summary>
<table><tr><th>Axis</th><th>Exact Boundaries</th><th>Status</th></tr>{tr}</table>
</details>
</section>"#,
        svg = svg,
        n = rows.len(),
        tr = table_rows
    )
}

fn render_1d_sweep_section(
    axis: &str,
    lo_s: &str,
    hi_s: &str,
    at_opt: Option<&str>,
    output: &str,
    atlas: &JsonValue,
) -> String {
    let regimes = match atlas
        .as_obj()
        .ok()
        .and_then(|m| m.get("regimes"))
        .and_then(|v| v.as_arr().ok())
    {
        Some(r) if !r.is_empty() => r,
        _ => return String::new(),
    };
    let lo_f = rat_to_f64(lo_s).unwrap_or(0.0);
    let hi_f = rat_to_f64(hi_s).unwrap_or(1.0);
    let span = (hi_f - lo_f).abs().max(1e-9);

    let mut palette_map: BTreeMap<String, &'static str> = BTreeMap::new();
    let palette = [
        "var(--c0)",
        "var(--c1)",
        "var(--c2)",
        "var(--c3)",
        "var(--c4)",
    ];

    let mut svg = String::from(
        r#"<svg viewBox="0 0 860 130" role="img" aria-label="Exact 1D regime sweep">"#,
    );
    let mut table_rows = String::new();
    let x_left = 40.0f64;
    let x_width = 780.0f64;

    for r in regimes {
        let Ok(rm) = r.as_obj() else { continue };
        let intv = rm.get("interval").and_then(|v| v.as_obj().ok());
        let r_lo = intv
            .and_then(|im| im.get("lo"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or(lo_s);
        let r_hi = intv
            .and_then(|im| im.get("hi"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or(hi_s);
        let notation = intv
            .and_then(|im| im.get("notation"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or("-");

        let out_obj = rm
            .get("outputs")
            .and_then(|v| v.as_obj().ok())
            .and_then(|om| om.get(output))
            .and_then(|v| v.as_obj().ok())
            .and_then(|no| no.get("formula"))
            .and_then(|v| v.as_obj().ok());

        let label = if let Some(fo) = out_obj {
            let st = fo.get("status").and_then(|v| v.as_str().ok()).unwrap_or("");
            if st == "determined" {
                if let Some(s) = fo
                    .get("sym")
                    .or_else(|| fo.get("expr"))
                    .or_else(|| fo.get("expression"))
                    .or_else(|| fo.get("value"))
                    .and_then(|v| v.as_str().ok())
                {
                    s.to_string()
                } else if let Some(tags) = fo.get("tags").and_then(|v| v.as_arr().ok()) {
                    let parts: Vec<&str> = tags.iter().filter_map(|v| v.as_str().ok()).collect();
                    format!("{{{}}}", parts.join(", "))
                } else {
                    "determined".to_string()
                }
            } else {
                format!("<{}>", st)
            }
        } else {
            "-".to_string()
        };

        let next_idx = palette_map.len();
        let color = *palette_map
            .entry(label.clone())
            .or_insert_with(|| palette[next_idx % palette.len()]);

        let x0 =
            x_left + ((rat_to_f64(r_lo).unwrap_or(lo_f) - lo_f) / span).clamp(0.0, 1.0) * x_width;
        let x1 =
            x_left + ((rat_to_f64(r_hi).unwrap_or(hi_f) - lo_f) / span).clamp(0.0, 1.0) * x_width;
        let w = (x1 - x0).max(2.0);
        svg.push_str(&format!(
            r#"<rect x="{x0:.1}" y="28" width="{w:.1}" height="46" fill="{color}" opacity="0.8" stroke="var(--bg)" stroke-width="1"><title>{notn}: {lbl}</title></rect>"#,
            x0 = x0,
            w = w,
            color = color,
            notn = esc(notation),
            lbl = esc(&label)
        ));
        if w >= 54.0 {
            svg.push_str(&format!(
                r##"<text x="{cx:.1}" y="55" text-anchor="middle" fill="#ffffff" font-size="11" font-weight="600">{lbl}</text>"##,
                cx = x0 + w / 2.0,
                lbl = esc(&label)
            ));
        }
        table_rows.push_str(&format!(
            "<tr><td><code>{}</code></td><td><strong>{}</strong></td></tr>",
            esc(notation),
            esc(&label)
        ));
    }

    if let Some(at_s) = at_opt {
        if let Some(at_f) = rat_to_f64(at_s) {
            let mx = x_left + ((at_f - lo_f) / span).clamp(0.0, 1.0) * x_width;
            svg.push_str(&format!(
                r#"<line x1="{mx:.1}" y1="16" x2="{mx:.1}" y2="86" stroke="currentColor" stroke-width="2" stroke-dasharray="4 3"/>
                   <text x="{mx:.1}" y="13" text-anchor="middle" fill="currentColor" font-size="11">nominal={at}</text>"#,
                mx = mx,
                at = esc(at_s)
            ));
        }
    }
    svg.push_str(&format!(
        r#"<text x="40" y="106" fill="var(--muted)" font-size="11">{lo}</text>
           <text x="820" y="106" text-anchor="end" fill="var(--muted)" font-size="11">{hi}</text>
           <text x="430" y="122" text-anchor="middle" fill="var(--muted)" font-size="12">Exact regimes along {ax}</text></svg>"#,
        lo = esc(lo_s),
        hi = esc(hi_s),
        ax = esc(axis)
    ));

    format!(
        r#"<h2>2. Exact 1D Sweep &mdash; <code>{ax}</code></h2>
<section class="card">
{svg}
<details><summary>Table view ({n} exact regimes)</summary>
<table><tr><th>Exact Interval</th><th>{out}</th></tr>{tr}</table>
</details>
</section>"#,
        ax = esc(axis),
        svg = svg,
        n = regimes.len(),
        out = esc(output),
        tr = table_rows
    )
}

fn render_pairwise_svg_section(pair: &JsonValue) -> String {
    let Ok(pm) = pair.as_obj() else {
        return String::new();
    };
    let ax = pm
        .get("axis_x")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("x");
    let ay = pm
        .get("axis_y")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("y");
    let cells = pm
        .get("cell_count")
        .and_then(|v| v.as_i128().ok())
        .unwrap_or(0);
    let edges = pm
        .get("flip_edges")
        .and_then(|v| v.as_i128().ok())
        .unwrap_or(0);
    let joint: Vec<&str> = pm
        .get("joint_only_verdicts")
        .and_then(|v| v.as_arr().ok())
        .map(|a| a.iter().filter_map(|v| v.as_str().ok()).collect())
        .unwrap_or_default();

    let mut grid_svg = String::new();
    if let (Some(xc), Some(yc), Some(gv)) = (
        pm.get("x_cells").and_then(|v| v.as_arr().ok()),
        pm.get("y_cells").and_then(|v| v.as_arr().ok()),
        pm.get("grid_verdicts").and_then(|v| v.as_arr().ok()),
    ) {
        // Plot open-interval cells cleanly on a 420x240 grid
        let x_open: Vec<usize> = xc
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                !c.as_obj()
                    .ok()
                    .and_then(|m| m.get("is_point"))
                    .and_then(|v| v.as_bool().ok())
                    .unwrap_or(false)
            })
            .map(|(i, _)| i)
            .collect();
        let y_open: Vec<usize> = yc
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                !c.as_obj()
                    .ok()
                    .and_then(|m| m.get("is_point"))
                    .and_then(|v| v.as_bool().ok())
                    .unwrap_or(false)
            })
            .map(|(i, _)| i)
            .collect();
        let ny = yc.len();
        if !x_open.is_empty() && !y_open.is_empty() {
            let mut pmap: BTreeMap<String, &'static str> = BTreeMap::new();
            let palette = [
                "var(--c0)",
                "var(--c1)",
                "var(--c2)",
                "var(--c3)",
                "var(--c4)",
            ];
            let cw = 720.0 / (x_open.len() as f64);
            let ch = 220.0 / (y_open.len() as f64);
            grid_svg.push_str(
                r#"<svg viewBox="0 0 820 292" role="img" aria-label="2D pairwise interaction grid">"#,
            );
            for (xi, &ix) in x_open.iter().enumerate() {
                for (yi, &iy) in y_open.iter().enumerate() {
                    let v = gv
                        .get(ix * ny + iy)
                        .and_then(|s| s.as_str().ok())
                        .unwrap_or("-");
                    let nidx = pmap.len();
                    let col = *pmap
                        .entry(v.to_string())
                        .or_insert_with(|| palette[nidx % palette.len()]);
                    let rx = 60.0 + (xi as f64) * cw;
                    let ry = 16.0 + ((y_open.len() - 1 - yi) as f64) * ch;
                    grid_svg.push_str(&format!(
                        r#"<rect x="{rx:.1}" y="{ry:.1}" width="{cw:.1}" height="{ch:.1}" fill="{col}" opacity="0.82" stroke="var(--bg)" stroke-width="0.6"><title>{v}</title></rect>"#,
                        rx = rx,
                        ry = ry,
                        cw = cw,
                        ch = ch,
                        col = col,
                        v = esc(v)
                    ));
                }
            }
            grid_svg.push_str(&format!(
                r#"<text x="420" y="254" text-anchor="middle" fill="var(--muted)" font-size="12">{ax} (horizontal) &times; {ay} (vertical)</text>"#,
                ax = esc(ax),
                ay = esc(ay)
            ));
            let mut lx = 60.0f64;
            let mut hidden_legend = 0usize;
            for (verdict_lbl, col) in &pmap {
                let item_w = 34.0 + (verdict_lbl.len() as f64) * 7.2;
                if lx + item_w > 790.0 {
                    hidden_legend += 1;
                    continue;
                }
                grid_svg.push_str(&format!(
                    r#"<rect x="{lx:.1}" y="268" width="12" height="12" rx="2" fill="{col}" opacity="0.85"/><text x="{tx:.1}" y="278" fill="currentColor" font-size="11" font-family="ui-monospace,monospace">{lbl}</text>"#,
                    lx = lx,
                    col = col,
                    tx = lx + 17.0,
                    lbl = esc(verdict_lbl)
                ));
                lx += item_w;
            }
            if hidden_legend > 0 {
                grid_svg.push_str(&format!(
                    r#"<text x="{lx:.1}" y="278" fill="var(--muted)" font-size="11">+{more} more</text>"#,
                    lx = lx.min(735.0),
                    more = hidden_legend
                ));
            }
            grid_svg.push_str("</svg>");
        }
    } else if pm
        .get("override_pruned")
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(false)
    {
        let ov_v = pm
            .get("override_verdict")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("<pruned>");
        grid_svg.push_str(&format!(
            "<p><strong>2D grid pruned by hard override / scope guard:</strong> <code>{}</code></p>",
            esc(ov_v)
        ));
    } else if cells > 4096 {
        grid_svg.push_str(&format!(
            "<p class=\"sub\">SVG heatmap omitted ({} cells exceeds 4096-cell visual cap; exact counts below).</p>",
            cells
        ));
    }

    let joint_str = if joint.is_empty() {
        "none (all 2D verdicts reachable via 1D slices)".to_string()
    } else {
        joint.join(", ")
    };

    format!(
        r#"<h2>3. Exact 2D Pairwise Ensemble Interaction &mdash; <code>{ax}</code> &times; <code>{ay}</code></h2>
<section class="card">
{svg}
<table>
  <tr><th>Grid Cells</th><td>{cells}</td></tr>
  <tr><th>Flip Edges</th><td>{edges}</td></tr>
  <tr><th>Joint-Only Verdicts (2D synergy)</th><td><code>{joint}</code></td></tr>
</table>
</section>"#,
        ax = esc(ax),
        ay = esc(ay),
        svg = grid_svg,
        cells = cells,
        edges = edges,
        joint = esc(&joint_str)
    )
}

fn rat_to_f64(s: &str) -> Option<f64> {
    let r = ExactRat::parse_exact(s).ok()?;
    r.to_decimal_approx(9).parse::<f64>().ok()
}

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}
