use std::env;
use std::fs;
use std::io::{self, ErrorKind, Write};
use std::path::Path;
use std::process;

use graphula_ml_core::driver::{
    audit_reward, calibrate_scores, mine_boundary, resolve_graphula_bin,
};
use graphula_ml_core::json::{parse_json, JsonValue};
use graphula_ml_core::rubric::{
    compile_rubric_to_graphula_v1, parse_rubric_spec, RUBRIC_SCHEMA_V1,
};
use graphula_ml_core::tree::{
    compile_tree_to_graphula_v1, parse_tree_spec, GRAPHULA_SCHEMA_V1, TREE_SCHEMA_V1,
};
use graphula_ml_core::VERSION;

fn usage() {
    let _ = writeln!(
        io::stderr(),
        "graphula-ml {} — exact ML/LLM reward auditing, tree compilation, boundary mining & calibration via Graphula\n\
         \n\
         Usage:\n\
           graphula-ml version\n\
           graphula-ml compile-tree <tree.json> [--out <graph.json>]\n\
           graphula-ml compile-rubric <rubric.json> [--out <graph.json>]\n\
           graphula-ml audit-reward <rubric-or-graph.json> [--param k=v]... [--circumstance k=v]... [--output id]... [--graphula-bin path] [--json]\n\
           graphula-ml mine-boundary <rubric-or-tree-or-graph.json> --input <rows.jsonl> --axis <param> --output <node> --target <expr> [--step val] [--graphula-bin path] [--json]\n\
           graphula-ml calibrate <rubric-or-graph.json> --input <labeled.jsonl> --param <axis> --output <node> --positive <label> [--objective f1|cost|recall|precision|accuracy] [--graphula-bin path] [--json]",
        VERSION
    );
}

fn write_line(out: &mut impl Write, line: &str) -> Result<bool, String> {
    match writeln!(out, "{}", line) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(false),
        Err(e) => Err(format!("stdout write error: {}", e)),
    }
}

fn parse_kv(raw: &str) -> Result<(String, String), String> {
    let (k, v) = raw
        .split_once('=')
        .ok_or_else(|| format!("expected key=value, got '{}'", raw))?;
    if k.trim().is_empty() {
        return Err(format!("empty key in '{}'", raw));
    }
    if v.trim().is_empty() {
        return Err(format!("empty value in '{}'", raw));
    }
    Ok((k.to_string(), v.to_string()))
}

fn write_or_print(out_path: Option<&str>, content: &str) -> Result<(), String> {
    if let Some(p) = out_path {
        fs::write(p, content).map_err(|e| format!("failed writing {}: {}", p, e))
    } else {
        let mut stdout = io::stdout().lock();
        let _ = write_line(&mut stdout, content)?;
        Ok(())
    }
}

fn is_help_flag(s: &str) -> bool {
    matches!(s, "-h" | "--help" | "help")
}

fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || is_help_flag(&args[0]) {
        usage();
        return Ok(());
    }

    match args[0].as_str() {
        "version" => {
            let mut stdout = io::stdout().lock();
            let _ = write_line(
                &mut stdout,
                &format!(
                    "graphula-ml {} (schemas: {}, {} -> {})",
                    VERSION, TREE_SCHEMA_V1, RUBRIC_SCHEMA_V1, GRAPHULA_SCHEMA_V1
                ),
            )?;
            Ok(())
        }
        "compile-tree" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("compile-tree requires <tree.json>".to_string());
            }
            let input = &args[1];
            let mut out_path: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" => {
                        i += 1;
                        out_path = Some(args.get(i).ok_or("--out requires path")?.clone());
                    }
                    "-h" | "--help" => {
                        usage();
                        return Ok(());
                    }
                    other => return Err(format!("unknown flag '{}'", other)),
                }
                i += 1;
            }
            let raw = fs::read_to_string(input).map_err(|e| format!("read error: {}", e))?;
            let val = parse_json(&raw).map_err(|e| e.0)?;
            let spec = parse_tree_spec(&val).map_err(|e| e.0)?;
            let compiled = compile_tree_to_graphula_v1(&spec);
            write_or_print(out_path.as_deref(), &compiled.to_json_string())
        }
        "compile-rubric" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("compile-rubric requires <rubric.json>".to_string());
            }
            let input = &args[1];
            let mut out_path: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" => {
                        i += 1;
                        out_path = Some(args.get(i).ok_or("--out requires path")?.clone());
                    }
                    "-h" | "--help" => {
                        usage();
                        return Ok(());
                    }
                    other => return Err(format!("unknown flag '{}'", other)),
                }
                i += 1;
            }
            let raw = fs::read_to_string(input).map_err(|e| format!("read error: {}", e))?;
            let val = parse_json(&raw).map_err(|e| e.0)?;
            let spec = parse_rubric_spec(&val).map_err(|e| e.0)?;
            let compiled = compile_rubric_to_graphula_v1(&spec);
            write_or_print(out_path.as_deref(), &compiled.to_json_string())
        }
        "audit-reward" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("audit-reward requires <rubric-or-graph.json>".to_string());
            }
            let input = Path::new(&args[1]);
            let mut params = Vec::new();
            let mut circumstances = Vec::new();
            let mut outputs = Vec::new();
            let mut bin_override: Option<String> = None;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--param" => {
                        i += 1;
                        params.push(parse_kv(args.get(i).ok_or("--param requires k=v")?)?);
                    }
                    "--circumstance" => {
                        i += 1;
                        circumstances
                            .push(parse_kv(args.get(i).ok_or("--circumstance requires k=v")?)?);
                    }
                    "--output" => {
                        i += 1;
                        outputs.push(args.get(i).ok_or("--output requires node id")?.clone());
                    }
                    "--graphula-bin" => {
                        i += 1;
                        bin_override =
                            Some(args.get(i).ok_or("--graphula-bin requires path")?.clone());
                    }
                    "--json" => as_json = true,
                    "-h" | "--help" => {
                        usage();
                        return Ok(());
                    }
                    other => return Err(format!("unknown flag '{}'", other)),
                }
                i += 1;
            }
            let bin = resolve_graphula_bin(bin_override.as_deref());
            let rep = audit_reward(&bin, input, &params, &circumstances, &outputs)?;
            let mut stdout = io::stdout().lock();
            if as_json {
                let _ = write_line(&mut stdout, &rep.to_json_string())?;
            } else {
                print_audit_human(&mut stdout, &rep)?;
            }
            Ok(())
        }
        "mine-boundary" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("mine-boundary requires <rubric-or-tree-or-graph.json>".to_string());
            }
            let input = Path::new(&args[1]);
            let mut rows_path: Option<String> = None;
            let mut axis: Option<String> = None;
            let mut output_node: Option<String> = None;
            let mut target_expr: Option<String> = None;
            let mut step: Option<String> = None;
            let mut bin_override: Option<String> = None;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--input" => {
                        i += 1;
                        rows_path = Some(args.get(i).ok_or("--input requires path")?.clone());
                    }
                    "--axis" => {
                        i += 1;
                        axis = Some(args.get(i).ok_or("--axis requires name")?.clone());
                    }
                    "--output" => {
                        i += 1;
                        output_node = Some(args.get(i).ok_or("--output requires node")?.clone());
                    }
                    "--target" => {
                        i += 1;
                        target_expr = Some(args.get(i).ok_or("--target requires expr")?.clone());
                    }
                    "--step" => {
                        i += 1;
                        step = Some(args.get(i).ok_or("--step requires scalar")?.clone());
                    }
                    "--graphula-bin" => {
                        i += 1;
                        bin_override =
                            Some(args.get(i).ok_or("--graphula-bin requires path")?.clone());
                    }
                    "--json" => as_json = true,
                    "-h" | "--help" => {
                        usage();
                        return Ok(());
                    }
                    other => return Err(format!("unknown flag '{}'", other)),
                }
                i += 1;
            }
            let rows = rows_path.ok_or("mine-boundary requires --input <rows.jsonl>")?;
            let ax = axis.ok_or("mine-boundary requires --axis <param>")?;
            let out_n = output_node.ok_or("mine-boundary requires --output <node>")?;
            let tgt = target_expr.ok_or("mine-boundary requires --target <expr>")?;
            let bin = resolve_graphula_bin(bin_override.as_deref());
            let items = mine_boundary(
                &bin,
                input,
                Path::new(&rows),
                &ax,
                &out_n,
                &tgt,
                step.as_deref(),
            )?;
            let mut stdout = io::stdout().lock();
            if as_json {
                for it in items {
                    if !write_line(&mut stdout, &it.to_json_string())? {
                        break;
                    }
                }
            } else {
                for it in &items {
                    if !print_mined_human(&mut stdout, it)? {
                        break;
                    }
                }
            }
            Ok(())
        }
        "calibrate" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("calibrate requires <rubric-or-graph.json>".to_string());
            }
            let input = Path::new(&args[1]);
            let mut rows_path: Option<String> = None;
            let mut param: Option<String> = None;
            let mut output_node: Option<String> = None;
            let mut positive: Option<String> = None;
            let mut objective = "f1".to_string();
            let mut bin_override: Option<String> = None;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--input" => {
                        i += 1;
                        rows_path = Some(args.get(i).ok_or("--input requires path")?.clone());
                    }
                    "--param" => {
                        i += 1;
                        param = Some(args.get(i).ok_or("--param requires axis")?.clone());
                    }
                    "--output" => {
                        i += 1;
                        output_node = Some(args.get(i).ok_or("--output requires node")?.clone());
                    }
                    "--positive" => {
                        i += 1;
                        positive = Some(args.get(i).ok_or("--positive requires label")?.clone());
                    }
                    "--objective" => {
                        i += 1;
                        objective = args.get(i).ok_or("--objective requires metric")?.clone();
                    }
                    "--graphula-bin" => {
                        i += 1;
                        bin_override =
                            Some(args.get(i).ok_or("--graphula-bin requires path")?.clone());
                    }
                    "--json" => as_json = true,
                    "-h" | "--help" => {
                        usage();
                        return Ok(());
                    }
                    other => return Err(format!("unknown flag '{}'", other)),
                }
                i += 1;
            }
            let rows = rows_path.ok_or("calibrate requires --input <labeled.jsonl>")?;
            let pm = param.ok_or("calibrate requires --param <axis>")?;
            let out_n = output_node.ok_or("calibrate requires --output <node>")?;
            let pos = positive.ok_or("calibrate requires --positive <label>")?;
            let bin = resolve_graphula_bin(bin_override.as_deref());
            let rep =
                calibrate_scores(&bin, input, Path::new(&rows), &pm, &out_n, &pos, &objective)?;
            let mut stdout = io::stdout().lock();
            if as_json {
                let _ = write_line(&mut stdout, &rep.to_json_string())?;
            } else {
                print_calibrate_human(&mut stdout, &rep)?;
            }
            Ok(())
        }
        other => Err(format!("unknown subcommand '{}'", other)),
    }
}

fn print_audit_human(out: &mut impl Write, rep: &JsonValue) -> Result<(), String> {
    let Ok(m) = rep.as_obj() else {
        return Ok(());
    };
    let gid = m
        .get("graph_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let cliffs = m
        .get("total_discontinuous_cliffs")
        .and_then(|v| v.as_i128().ok())
        .unwrap_or(0);
    let flips = m
        .get("total_label_flips")
        .and_then(|v| v.as_i128().ok())
        .unwrap_or(0);
    if !write_line(
        out,
        &format!(
            "Graphula-ML Reward Audit — {} (cliffs: {}, label_flips: {})",
            gid, cliffs, flips
        ),
    )? {
        return Ok(());
    }
    if let Some(arr) = m.get("axis_cliffs").and_then(|v| v.as_arr().ok()) {
        for ax in arr {
            let Ok(am) = ax.as_obj() else {
                continue;
            };
            let name = am.get("axis").and_then(|v| v.as_str().ok()).unwrap_or("");
            if let Some(bs) = am.get("boundaries").and_then(|v| v.as_arr().ok()) {
                for b in bs {
                    let Ok(bm) = b.as_obj() else {
                        continue;
                    };
                    let kind = bm.get("kind").and_then(|v| v.as_str().ok()).unwrap_or("");
                    let at = bm.get("at").and_then(|v| v.as_str().ok()).unwrap_or("");
                    let vj = bm
                        .get("value_jumps")
                        .map(|v| v.to_json_string())
                        .unwrap_or_default();
                    let lf = bm
                        .get("label_flips")
                        .map(|v| v.to_json_string())
                        .unwrap_or_default();
                    if !write_line(
                        out,
                        &format!(
                            "  axis={:<20} kind={:<10} at={:<10} jumps={} flips={}",
                            name, kind, at, vj, lf
                        ),
                    )? {
                        return Ok(());
                    }
                }
            }
        }
    }
    if let Some(pruned) = m
        .get("pruned_zero_influence_axes")
        .and_then(|v| v.as_arr().ok())
    {
        if !pruned.is_empty() {
            let names: Vec<&str> = pruned.iter().filter_map(|v| v.as_str().ok()).collect();
            let _ = write_line(
                out,
                &format!("  pruned_zero_influence_axes: {}", names.join(", ")),
            )?;
        }
    }
    Ok(())
}

fn print_mined_human(out: &mut impl Write, item: &JsonValue) -> Result<bool, String> {
    let Ok(m) = item.as_obj() else {
        return Ok(true);
    };
    let id = m.get("id").and_then(|v| v.as_str().ok()).unwrap_or("");
    let status = m.get("status").and_then(|v| v.as_str().ok()).unwrap_or("");
    let axis = m.get("axis").and_then(|v| v.as_str().ok()).unwrap_or("");
    let start = m
        .get("start_at")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("-");
    if status == "mined_boundary" {
        let bm = m.get("best").and_then(|v| v.as_obj().ok());
        let at = bm
            .and_then(|b| b.get("target_at"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or("?");
        let delta = bm
            .and_then(|b| b.get("delta"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or("?");
        let snapped = bm
            .and_then(|b| b.get("actionable"))
            .and_then(|v| v.as_obj().ok())
            .and_then(|a| a.get("target_at"))
            .and_then(|v| v.as_str().ok());
        let line = if let Some(sn) = snapped {
            format!(
                "  {:<10} [{}] {}={} -> boundary={} (delta={}, snapped={})",
                id, status, axis, start, at, delta, sn
            )
        } else {
            format!(
                "  {:<10} [{}] {}={} -> boundary={} (delta={})",
                id, status, axis, start, at, delta
            )
        };
        write_line(out, &line)
    } else {
        write_line(
            out,
            &format!("  {:<10} [{}] {}={}", id, status, axis, start),
        )
    }
}

fn print_calibrate_human(out: &mut impl Write, rep: &JsonValue) -> Result<(), String> {
    let Ok(m) = rep.as_obj() else {
        return Ok(());
    };
    let gid = m
        .get("graph_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    if let Some(tm) = m.get("tune").and_then(|v| v.as_obj().ok()) {
        let axis = tm.get("axis").and_then(|v| v.as_str().ok()).unwrap_or("");
        let obj_s = tm
            .get("objective")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("");
        if !write_line(
            out,
            &format!(
                "Graphula-ML Exact Calibration — {} (param={}, objective={})",
                gid, axis, obj_s
            ),
        )? {
            return Ok(());
        }
        if let Some(bm) = tm.get("best").and_then(|v| v.as_obj().ok()) {
            let iv = bm
                .get("interval")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("n/a");
            let wit = bm
                .get("witness")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("n/a");
            let f1 = bm.get("f1").and_then(|v| v.as_str().ok()).unwrap_or("n/a");
            let prec = bm
                .get("precision")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("n/a");
            let rec = bm
                .get("recall")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("n/a");
            let fpr = bm.get("fpr").and_then(|v| v.as_str().ok()).unwrap_or("n/a");
            let unres = bm
                .get("unresolved")
                .and_then(|v| v.as_i128().ok())
                .unwrap_or(0);
            let oos = bm
                .get("outside_scope")
                .and_then(|v| v.as_i128().ok())
                .unwrap_or(0);
            if !write_line(
                out,
                &format!("  optimal interval: {}  witness: {}", iv, wit),
            )? {
                return Ok(());
            }
            let _ = write_line(
                out,
                &format!(
                    "  metrics: F1={}  Precision={}  Recall={}  FPR={}  (unresolved={}, outsideScope={})",
                    f1, prec, rec, fpr, unres, oos
                ),
            )?;
        } else {
            let _ = write_line(out, "  no feasible interval")?;
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(err) = run(&args) {
        let _ = writeln!(io::stderr(), "error: {}", err);
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_kv_rejects_empty_keys_and_values() {
        assert_eq!(parse_kv("a=1").unwrap(), ("a".to_string(), "1".to_string()));
        assert!(parse_kv("=1").is_err());
        assert!(parse_kv("a=").is_err());
        assert!(parse_kv("   =1").is_err());
        assert!(parse_kv("no_equals").is_err());
    }

    #[test]
    fn print_calibrate_handles_null_best_without_panicking() {
        let rep = parse_json(
            r#"{"schema":"graphula.ml.calibrate/v1","graph_id":"g","source_schema":"graphula/v1","tune":{"axis":"w","objective":"f1","best":null}}"#,
        )
        .unwrap();
        let mut buf = Vec::new();
        print_calibrate_human(&mut buf, &rep).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("no feasible interval"));
    }
}
