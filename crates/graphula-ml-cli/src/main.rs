use std::env;
use std::fs;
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
    eprintln!(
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

fn parse_kv(raw: &str) -> Result<(String, String), String> {
    raw.split_once('=')
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .ok_or_else(|| format!("expected key=value, got '{}'", raw))
}

fn write_or_print(out_path: Option<&str>, content: &str) -> Result<(), String> {
    if let Some(p) = out_path {
        fs::write(p, content).map_err(|e| format!("failed writing {}: {}", p, e))
    } else {
        println!("{}", content);
        Ok(())
    }
}

fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        usage();
        return Ok(());
    }

    match args[0].as_str() {
        "version" => {
            println!(
                "graphula-ml {} (schemas: {}, {} -> {})",
                VERSION, TREE_SCHEMA_V1, RUBRIC_SCHEMA_V1, GRAPHULA_SCHEMA_V1
            );
            Ok(())
        }
        "compile-tree" => {
            if args.len() < 2 {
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
            if args.len() < 2 {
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
            if args.len() < 2 {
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
                    other => return Err(format!("unknown flag '{}'", other)),
                }
                i += 1;
            }
            let bin = resolve_graphula_bin(bin_override.as_deref());
            let rep = audit_reward(&bin, input, &params, &circumstances, &outputs)?;
            if as_json {
                println!("{}", rep.to_json_string());
            } else {
                print_audit_human(&rep);
            }
            Ok(())
        }
        "mine-boundary" => {
            if args.len() < 2 {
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
            if as_json {
                for it in items {
                    println!("{}", it.to_json_string());
                }
            } else {
                for it in &items {
                    print_mined_human(it);
                }
            }
            Ok(())
        }
        "calibrate" => {
            if args.len() < 2 {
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
            if as_json {
                println!("{}", rep.to_json_string());
            } else {
                print_calibrate_human(&rep);
            }
            Ok(())
        }
        other => Err(format!("unknown subcommand '{}'", other)),
    }
}

fn print_audit_human(rep: &JsonValue) {
    let m = rep.as_obj().unwrap();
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
    println!(
        "Graphula-ML Reward Audit — {} (cliffs: {}, label_flips: {})",
        gid, cliffs, flips
    );
    if let Some(arr) = m.get("axis_cliffs").and_then(|v| v.as_arr().ok()) {
        for ax in arr {
            let am = ax.as_obj().unwrap();
            let name = am.get("axis").and_then(|v| v.as_str().ok()).unwrap_or("");
            if let Some(bs) = am.get("boundaries").and_then(|v| v.as_arr().ok()) {
                for b in bs {
                    let bm = b.as_obj().unwrap();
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
                    println!(
                        "  axis={:<20} kind={:<10} at={:<10} jumps={} flips={}",
                        name, kind, at, vj, lf
                    );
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
            println!("  pruned_zero_influence_axes: {}", names.join(", "));
        }
    }
}

fn print_mined_human(item: &JsonValue) {
    let m = item.as_obj().unwrap();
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
        if let Some(sn) = snapped {
            println!(
                "  {:<10} [{}] {}={} -> boundary={} (delta={}, snapped={})",
                id, status, axis, start, at, delta, sn
            );
        } else {
            println!(
                "  {:<10} [{}] {}={} -> boundary={} (delta={})",
                id, status, axis, start, at, delta
            );
        }
    } else {
        println!("  {:<10} [{}] {}={}", id, status, axis, start);
    }
}

fn print_calibrate_human(rep: &JsonValue) {
    let m = rep.as_obj().unwrap();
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
        println!(
            "Graphula-ML Exact Calibration — {} (param={}, objective={})",
            gid, axis, obj_s
        );
        if let Some(bm) = tm.get("best").and_then(|v| v.as_obj().ok()) {
            let iv = bm
                .get("interval")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            let wit = bm
                .get("witness")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            let f1 = bm.get("f1").and_then(|v| v.as_str().ok()).unwrap_or("");
            let prec = bm
                .get("precision")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            let rec = bm.get("recall").and_then(|v| v.as_str().ok()).unwrap_or("");
            let fpr = bm.get("fpr").and_then(|v| v.as_str().ok()).unwrap_or("");
            let unres = bm
                .get("unresolved")
                .and_then(|v| v.as_i128().ok())
                .unwrap_or(0);
            let oos = bm
                .get("outside_scope")
                .and_then(|v| v.as_i128().ok())
                .unwrap_or(0);
            println!("  optimal interval: {}  witness: {}", iv, wit);
            println!(
                "  metrics: F1={}  Precision={}  Recall={}  FPR={}  (unresolved={}, outsideScope={})",
                f1, prec, rec, fpr, unres, oos
            );
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(err) = run(&args) {
        eprintln!("error: {}", err);
        process::exit(1);
    }
}
