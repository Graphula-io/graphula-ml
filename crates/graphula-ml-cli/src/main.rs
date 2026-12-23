use std::env;
use std::fs;
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process;

use graphula_ml_core::conformal::{run_conformal, ConformalMode, ConformalOptions};
use graphula_ml_core::driver::{
    audit_reward, calibrate_multi, calibrate_scores_with_options, mine_boundary,
    resolve_graphula_bin, CalibrateMultiOptions, CalibrateOptions,
};
use graphula_ml_core::ensemble::{
    audit_ensemble_pairwise, compile_ensemble_to_graphula_v1, ensemble_to_json,
    import_lightgbm_model, import_xgboost_model, parse_circumstances_and_overrides,
    parse_ensemble_spec, GbdtImportOptions, DEFAULT_GBDT_SCALE_DECIMALS, ENSEMBLE_SCHEMA_V1,
};
use graphula_ml_core::json::{parse_json, JsonValue};
use graphula_ml_core::mcp::McpServer;
use graphula_ml_core::policy_verify::{verify_policy_file, PolicyVerifyOptions};
use graphula_ml_core::report::{explain_why, render_viz_html, VizOptions, WhyOptions};
use graphula_ml_core::rubric::{
    compile_rubric_to_graphula_v1, parse_rubric_spec, RUBRIC_SCHEMA_V1,
};
use graphula_ml_core::tree::{
    compile_tree_to_graphula_v1, parse_tree_spec, GRAPHULA_SCHEMA_V1, TREE_SCHEMA_V1,
};
use graphula_ml_core::trial_gate::{run_trial_gate, SafetyInvariant, TrialGateOptions};
use graphula_ml_core::uncertainty::{analyze_uncertainty, UncertaintyInput};
use graphula_ml_core::VERSION;

fn usage() {
    let _ = writeln!(
        io::stderr(),
        "graphula-ml {} — exact ML/LLM reward auditing, tree/ensemble compilation, boundary mining, calibration, conformal triage, uncertainty, viz, MCP & trial gating via Graphula\n\
         \n\
         Usage:\n\
           graphula-ml version\n\
           graphula-ml compile-tree <tree.json> [--out <graph.json>]\n\
           graphula-ml compile-rubric <rubric.json> [--out <graph.json>]\n\
           graphula-ml compile-ensemble <ensemble.json> [--out <graph.json>]\n\
           graphula-ml import-xgboost <xgb_model.json> [--id name] [--title text] [--scale-decimals 6] [--margin q] [--enforce-ranges] [--overrides policy.json] [--out <ensemble.json>]\n\
           graphula-ml import-lightgbm <lgbm_model.json> [--id name] [--title text] [--scale-decimals 6] [--margin q] [--enforce-ranges] [--overrides policy.json] [--out <ensemble.json>]\n\
           graphula-ml audit-ensemble <ensemble.json> --axis-x <feat> --axis-y <feat> [--param k=v]... [--circumstance k=v]... [--json]\n\
           graphula-ml audit-reward <spec.json> [--param k=v]... [--circumstance k=v]... [--output id]... [--graphula-bin path] [--json]\n\
           graphula-ml mine-boundary <spec.json> --input <rows.jsonl> --axis <param> --output <node> --target <expr> [--step val] [--graphula-bin path] [--json]\n\
           graphula-ml calibrate <spec.json> --input <labeled.jsonl> --param <axis> --output <node> --positive <label>\n\
                                 [--objective f1|cost|recall|precision|accuracy] [--min-margin q] [--held-out file.jsonl]\n\
                                 [--folds k] [--max-fpr q] [--min-precision q] [--min-recall q] [--strict-missing] [--fail-on-overlap] [--graphula-bin path] [--json]\n\
           graphula-ml calibrate-multi <spec.json> --input <labeled.jsonl> --params <p1,p2,...> --output <node> --positive <label>\n\
                                       [--objective f1|cost|recall|precision|accuracy] [--directions coordinate|coordinate+diagonal]\n\
                                       [--restarts 3] [--seed 0] [--max-iters 50] [--min-margin q] [--held-out file.jsonl] [--strict-missing] [--fail-on-overlap] [--graphula-bin path] [--json]\n\
           graphula-ml conformal <spec.json> --calib <calib.jsonl> --score-node <node> --negative <label> --positive <label>\n\
                                 [--label-node verdict] [--alpha 1/10] [--mode class|marginal] [--test <test.jsonl>] [--strict-missing] [--fail-on-overlap] [--graphula-bin path] [--json]\n\
           graphula-ml uncertainty <spec.json> --output <node>\n\
                                   (--axis p --at v --radius r | --dist dist.json | --axis-x px --at-x vx --radius-x rx --axis-y py --at-y vy --radius-y ry)\n\
                                   [--param k=v]... [--circumstance k=v]... [--strict-missing] [--graphula-bin path] [--json]\n\
           graphula-ml why <spec.json> --output <node> [--param k=v]... [--circumstance k=v]... [--axis p] [--target expr] [--radius q] [--strict-missing] [--graphula-bin path] [--json]\n\
           graphula-ml viz <spec.json> --output <node> [--out <report.html>] [--param k=v]... [--circumstance k=v]... [--axis p] [--axis-x px --axis-y py] [--strict-missing] [--graphula-bin path]\n\
           graphula-ml verify-policy <spec.json> [--output <node>] [--param k=v]... [--circumstance k=v]... [--require-citations] [--strict-missing-guards] [--graphula-bin path] [--json]\n\
           graphula-ml trial-gate <incumbent.json> <candidate.json> --output <node>\n\
                                  [--safety-invariant circ=val=>verdict]... [--axis param] [--replay rows.jsonl] [--max-blast-radius q]\n\
                                  [--trials paired.jsonl] [--max-capital q] [--min-discordant N] [--alpha q] [--graphula-bin path] [--json]\n\
           graphula-ml mcp [--graphula-bin path]",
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
                    "graphula-ml {} (schemas: {}, {}, {} -> {})",
                    VERSION,
                    TREE_SCHEMA_V1,
                    RUBRIC_SCHEMA_V1,
                    ENSEMBLE_SCHEMA_V1,
                    GRAPHULA_SCHEMA_V1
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
            let mut opts = CalibrateOptions::default();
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
                    "--min-margin" => {
                        i += 1;
                        opts.min_margin =
                            Some(args.get(i).ok_or("--min-margin requires scalar")?.clone());
                    }
                    "--held-out" => {
                        i += 1;
                        opts.held_out = Some(PathBuf::from(
                            args.get(i).ok_or("--held-out requires path")?,
                        ));
                    }
                    "--folds" => {
                        i += 1;
                        let raw = args.get(i).ok_or("--folds requires integer >= 2")?;
                        let k: usize = raw.parse().map_err(|_| {
                            format!("invalid --folds '{}': expected integer >= 2", raw)
                        })?;
                        opts.folds = Some(k);
                    }
                    "--max-fpr" => {
                        i += 1;
                        opts.max_fpr =
                            Some(args.get(i).ok_or("--max-fpr requires scalar")?.clone());
                    }
                    "--min-precision" => {
                        i += 1;
                        opts.min_precision = Some(
                            args.get(i)
                                .ok_or("--min-precision requires scalar")?
                                .clone(),
                        );
                    }
                    "--min-recall" => {
                        i += 1;
                        opts.min_recall =
                            Some(args.get(i).ok_or("--min-recall requires scalar")?.clone());
                    }
                    "--strict-missing" => opts.strict_missing = true,
                    "--fail-on-overlap" => opts.fail_on_overlap = true,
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
            let rep = calibrate_scores_with_options(
                &bin,
                input,
                Path::new(&rows),
                &pm,
                &out_n,
                &pos,
                &objective,
                &opts,
            )?;
            let mut stdout = io::stdout().lock();
            if as_json {
                let _ = write_line(&mut stdout, &rep.to_json_string())?;
            } else {
                print_calibrate_human(&mut stdout, &rep)?;
            }
            Ok(())
        }
        "uncertainty" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("uncertainty requires <rubric-or-tree-or-graph.json>".to_string());
            }
            let input = Path::new(&args[1]);
            let mut output_node: Option<String> = None;
            let mut axis: Option<String> = None;
            let mut at: Option<String> = None;
            let mut radius: Option<String> = None;
            let mut dist: Option<PathBuf> = None;
            let mut axis_x: Option<String> = None;
            let mut at_x: Option<String> = None;
            let mut radius_x: Option<String> = None;
            let mut axis_y: Option<String> = None;
            let mut at_y: Option<String> = None;
            let mut radius_y: Option<String> = None;
            let mut params = Vec::new();
            let mut circumstances = Vec::new();
            let mut strict_missing = false;
            let mut bin_override: Option<String> = None;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--output" => {
                        i += 1;
                        output_node = Some(args.get(i).ok_or("--output requires node")?.clone());
                    }
                    "--axis" => {
                        i += 1;
                        axis = Some(args.get(i).ok_or("--axis requires name")?.clone());
                    }
                    "--at" => {
                        i += 1;
                        at = Some(args.get(i).ok_or("--at requires scalar")?.clone());
                    }
                    "--radius" => {
                        i += 1;
                        radius = Some(args.get(i).ok_or("--radius requires scalar")?.clone());
                    }
                    "--dist" => {
                        i += 1;
                        dist = Some(PathBuf::from(args.get(i).ok_or("--dist requires path")?));
                    }
                    "--axis-x" => {
                        i += 1;
                        axis_x = Some(args.get(i).ok_or("--axis-x requires name")?.clone());
                    }
                    "--at-x" => {
                        i += 1;
                        at_x = Some(args.get(i).ok_or("--at-x requires scalar")?.clone());
                    }
                    "--radius-x" => {
                        i += 1;
                        radius_x = Some(args.get(i).ok_or("--radius-x requires scalar")?.clone());
                    }
                    "--axis-y" => {
                        i += 1;
                        axis_y = Some(args.get(i).ok_or("--axis-y requires name")?.clone());
                    }
                    "--at-y" => {
                        i += 1;
                        at_y = Some(args.get(i).ok_or("--at-y requires scalar")?.clone());
                    }
                    "--radius-y" => {
                        i += 1;
                        radius_y = Some(args.get(i).ok_or("--radius-y requires scalar")?.clone());
                    }
                    "--param" => {
                        i += 1;
                        params.push(parse_kv(args.get(i).ok_or("--param requires k=v")?)?);
                    }
                    "--circumstance" => {
                        i += 1;
                        circumstances
                            .push(parse_kv(args.get(i).ok_or("--circumstance requires k=v")?)?);
                    }
                    "--strict-missing" => strict_missing = true,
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
            let out_n = output_node.ok_or("uncertainty requires --output <node>")?;
            let mode_count = usize::from(dist.is_some())
                + usize::from(axis.is_some() || at.is_some() || radius.is_some())
                + usize::from(
                    axis_x.is_some()
                        || at_x.is_some()
                        || radius_x.is_some()
                        || axis_y.is_some()
                        || at_y.is_some()
                        || radius_y.is_some(),
                );
            if mode_count != 1 {
                return Err(
                    "uncertainty requires exactly one mode: (--axis/--at/--radius), (--dist), or (--axis-x/--at-x/--radius-x --axis-y/--at-y/--radius-y)"
                        .to_string(),
                );
            }
            let spec = if let Some(dp) = dist {
                UncertaintyInput::Histogram1D { dist_path: dp }
            } else if axis.is_some() || at.is_some() || radius.is_some() {
                UncertaintyInput::Box1D {
                    axis: axis.ok_or("1D uncertainty requires --axis")?,
                    at: at.ok_or("1D uncertainty requires --at")?,
                    radius: radius.ok_or("1D uncertainty requires --radius")?,
                }
            } else {
                UncertaintyInput::Box2D {
                    axis_x: axis_x.ok_or("2D uncertainty requires --axis-x")?,
                    at_x: at_x.ok_or("2D uncertainty requires --at-x")?,
                    radius_x: radius_x.ok_or("2D uncertainty requires --radius-x")?,
                    axis_y: axis_y.ok_or("2D uncertainty requires --axis-y")?,
                    at_y: at_y.ok_or("2D uncertainty requires --at-y")?,
                    radius_y: radius_y.ok_or("2D uncertainty requires --radius-y")?,
                }
            };
            let bin = resolve_graphula_bin(bin_override.as_deref());
            let rep = analyze_uncertainty(
                &bin,
                input,
                &spec,
                &out_n,
                &params,
                &circumstances,
                strict_missing,
            )?;
            let mut stdout = io::stdout().lock();
            if as_json {
                let _ = write_line(&mut stdout, &rep.to_json_string())?;
            } else {
                print_uncertainty_human(&mut stdout, &rep)?;
            }
            Ok(())
        }
        "trial-gate" => {
            if args.len() < 3 || is_help_flag(&args[1]) || is_help_flag(&args[2]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false)
                    || args.get(2).map(|s| is_help_flag(s)).unwrap_or(false)
                {
                    usage();
                    return Ok(());
                }
                return Err("trial-gate requires <incumbent.json> <candidate.json>".to_string());
            }
            let incumbent = Path::new(&args[1]);
            let candidate = Path::new(&args[2]);
            let mut opts = TrialGateOptions::default();
            let mut output_set = false;
            let mut bin_override: Option<String> = None;
            let mut as_json = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--output" => {
                        i += 1;
                        opts.output_node = args.get(i).ok_or("--output requires node")?.clone();
                        output_set = true;
                    }
                    "--safety-invariant" => {
                        i += 1;
                        let raw = args
                            .get(i)
                            .ok_or("--safety-invariant requires circ=val=>verdict")?;
                        opts.safety_invariants.push(SafetyInvariant::parse(raw)?);
                    }
                    "--axis" => {
                        i += 1;
                        opts.transition_axis =
                            Some(args.get(i).ok_or("--axis requires name")?.clone());
                    }
                    "--replay" => {
                        i += 1;
                        opts.replay_rows =
                            Some(PathBuf::from(args.get(i).ok_or("--replay requires path")?));
                    }
                    "--max-blast-radius" => {
                        i += 1;
                        opts.max_blast_radius = Some(
                            args.get(i)
                                .ok_or("--max-blast-radius requires scalar")?
                                .clone(),
                        );
                    }
                    "--trials" => {
                        i += 1;
                        opts.trials_path =
                            Some(PathBuf::from(args.get(i).ok_or("--trials requires path")?));
                    }
                    "--max-capital" => {
                        i += 1;
                        opts.max_capital =
                            Some(args.get(i).ok_or("--max-capital requires scalar")?.clone());
                    }
                    "--min-discordant" => {
                        i += 1;
                        let raw = args.get(i).ok_or("--min-discordant requires integer")?;
                        opts.min_discordant = raw.parse().map_err(|_| {
                            format!("invalid --min-discordant '{}': expected integer", raw)
                        })?;
                    }
                    "--alpha" => {
                        i += 1;
                        opts.alpha = args.get(i).ok_or("--alpha requires scalar")?.clone();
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
            if !output_set {
                return Err("trial-gate requires --output <node>".to_string());
            }
            let bin = resolve_graphula_bin(bin_override.as_deref());
            let rep = run_trial_gate(&bin, incumbent, candidate, &opts)?;
            let mut stdout = io::stdout().lock();
            if as_json {
                let _ = write_line(&mut stdout, &rep.to_json_string())?;
            } else {
                print_trial_gate_human(&mut stdout, &rep)?;
            }
            Ok(())
        }
        "compile-ensemble" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("compile-ensemble requires <ensemble.json>".to_string());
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
            let spec = parse_ensemble_spec(&val).map_err(|e| e.0)?;
            let compiled = compile_ensemble_to_graphula_v1(&spec);
            write_or_print(out_path.as_deref(), &compiled.to_json_string())
        }
        "import-xgboost" | "import-lightgbm" => {
            let cmd = args[0].as_str();
            let is_xgb = cmd == "import-xgboost";
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err(format!("{} requires <model.json>", cmd));
            }
            let input = &args[1];
            let mut opts = GbdtImportOptions {
                scale_decimals: DEFAULT_GBDT_SCALE_DECIMALS,
                ..Default::default()
            };
            let mut overrides_path: Option<String> = None;
            let mut out_path: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--id" => {
                        i += 1;
                        opts.id = Some(args.get(i).ok_or("--id requires string")?.clone());
                    }
                    "--title" => {
                        i += 1;
                        opts.title = Some(args.get(i).ok_or("--title requires string")?.clone());
                    }
                    "--scale-decimals" => {
                        i += 1;
                        let raw = args
                            .get(i)
                            .ok_or("--scale-decimals requires integer 1..=9")?;
                        opts.scale_decimals = raw
                            .parse()
                            .map_err(|_| format!("invalid --scale-decimals '{}'", raw))?;
                    }
                    "--margin" => {
                        i += 1;
                        opts.margin = Some(args.get(i).ok_or("--margin requires scalar")?.clone());
                    }
                    "--enforce-ranges" => opts.enforce_training_ranges = true,
                    "--overrides" => {
                        i += 1;
                        overrides_path =
                            Some(args.get(i).ok_or("--overrides requires path")?.clone());
                    }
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
            if let Some(ref op) = overrides_path {
                let raw_ov =
                    fs::read_to_string(op).map_err(|e| format!("read overrides error: {}", e))?;
                let val_ov = parse_json(&raw_ov).map_err(|e| e.0)?;
                let om = val_ov.as_obj().map_err(|e| e.0)?;
                let (circs, ovs) = parse_circumstances_and_overrides(om).map_err(|e| e.0)?;
                opts.circumstances = circs;
                opts.overrides = ovs;
            }
            let raw = fs::read_to_string(input).map_err(|e| format!("read error: {}", e))?;
            let val = parse_json(&raw).map_err(|e| e.0)?;
            let spec = if is_xgb {
                import_xgboost_model(&val, &opts).map_err(|e| e.0)?
            } else {
                import_lightgbm_model(&val, &opts).map_err(|e| e.0)?
            };
            let out_json = ensemble_to_json(&spec);
            write_or_print(out_path.as_deref(), &out_json.to_json_string())
        }
        "audit-ensemble" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("audit-ensemble requires <ensemble.json>".to_string());
            }
            let input = &args[1];
            let mut axis_x: Option<String> = None;
            let mut axis_y: Option<String> = None;
            let mut params = Vec::new();
            let mut circumstances = Vec::new();
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--axis-x" => {
                        i += 1;
                        axis_x = Some(args.get(i).ok_or("--axis-x requires name")?.clone());
                    }
                    "--axis-y" => {
                        i += 1;
                        axis_y = Some(args.get(i).ok_or("--axis-y requires name")?.clone());
                    }
                    "--param" => {
                        i += 1;
                        params.push(parse_kv(args.get(i).ok_or("--param requires k=v")?)?);
                    }
                    "--circumstance" => {
                        i += 1;
                        circumstances
                            .push(parse_kv(args.get(i).ok_or("--circumstance requires k=v")?)?);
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
            let ax = axis_x.ok_or("audit-ensemble requires --axis-x <feat>")?;
            let ay = axis_y.ok_or("audit-ensemble requires --axis-y <feat>")?;
            let raw = fs::read_to_string(input).map_err(|e| format!("read error: {}", e))?;
            let val = parse_json(&raw).map_err(|e| e.0)?;
            let spec = parse_ensemble_spec(&val).map_err(|e| e.0)?;
            let rep = audit_ensemble_pairwise(&spec, &ax, &ay, &params, &circumstances)?;
            let mut stdout = io::stdout().lock();
            if as_json {
                let _ = write_line(&mut stdout, &rep.to_json_string())?;
            } else {
                print_audit_ensemble_human(&mut stdout, &rep)?;
            }
            Ok(())
        }
        "calibrate-multi" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("calibrate-multi requires <spec.json>".to_string());
            }
            let input = Path::new(&args[1]);
            let mut rows_path: Option<String> = None;
            let mut params: Vec<String> = Vec::new();
            let mut output_node: Option<String> = None;
            let mut positive: Option<String> = None;
            let mut opts = CalibrateMultiOptions::default();
            let mut bin_override: Option<String> = None;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--input" => {
                        i += 1;
                        rows_path = Some(args.get(i).ok_or("--input requires path")?.clone());
                    }
                    "--params" => {
                        i += 1;
                        let raw = args
                            .get(i)
                            .ok_or("--params requires comma-separated names")?;
                        for p in raw.split(',') {
                            let s = p.trim();
                            if !s.is_empty() {
                                params.push(s.to_string());
                            }
                        }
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
                        opts.objective = args.get(i).ok_or("--objective requires metric")?.clone();
                    }
                    "--directions" => {
                        i += 1;
                        opts.directions = args
                            .get(i)
                            .ok_or("--directions requires coordinate|coordinate+diagonal")?
                            .clone();
                    }
                    "--restarts" => {
                        i += 1;
                        let raw = args.get(i).ok_or("--restarts requires integer")?;
                        opts.restarts = raw
                            .parse()
                            .map_err(|_| format!("invalid --restarts '{}'", raw))?;
                    }
                    "--seed" => {
                        i += 1;
                        let raw = args.get(i).ok_or("--seed requires integer")?;
                        opts.seed = raw
                            .parse()
                            .map_err(|_| format!("invalid --seed '{}'", raw))?;
                    }
                    "--max-iters" => {
                        i += 1;
                        let raw = args.get(i).ok_or("--max-iters requires integer")?;
                        opts.max_iters = raw
                            .parse()
                            .map_err(|_| format!("invalid --max-iters '{}'", raw))?;
                    }
                    "--min-margin" => {
                        i += 1;
                        opts.min_margin =
                            Some(args.get(i).ok_or("--min-margin requires scalar")?.clone());
                    }
                    "--held-out" => {
                        i += 1;
                        opts.held_out = Some(PathBuf::from(
                            args.get(i).ok_or("--held-out requires path")?,
                        ));
                    }
                    "--strict-missing" => opts.strict_missing = true,
                    "--fail-on-overlap" => opts.fail_on_overlap = true,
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
            let rows = rows_path.ok_or("calibrate-multi requires --input <labeled.jsonl>")?;
            let out_n = output_node.ok_or("calibrate-multi requires --output <node>")?;
            let pos = positive.ok_or("calibrate-multi requires --positive <label>")?;
            let bin = resolve_graphula_bin(bin_override.as_deref());
            let rep = calibrate_multi(&bin, input, Path::new(&rows), &params, &out_n, &pos, &opts)?;
            let mut stdout = io::stdout().lock();
            if as_json {
                let _ = write_line(&mut stdout, &rep.to_json_string())?;
            } else {
                print_calibrate_multi_human(&mut stdout, &rep)?;
            }
            Ok(())
        }
        "conformal" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("conformal requires <spec.json>".to_string());
            }
            let input = Path::new(&args[1]);
            let mut calib_path: Option<String> = None;
            let mut test_path: Option<PathBuf> = None;
            let mut score_node: Option<String> = None;
            let mut label_node = "verdict".to_string();
            let mut negative_class: Option<String> = None;
            let mut positive_class: Option<String> = None;
            let mut alpha = "1/10".to_string();
            let mut mode = ConformalMode::Class;
            let mut strict_missing = false;
            let mut fail_on_overlap = false;
            let mut bin_override: Option<String> = None;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--calib" => {
                        i += 1;
                        calib_path = Some(args.get(i).ok_or("--calib requires path")?.clone());
                    }
                    "--test" => {
                        i += 1;
                        test_path = Some(PathBuf::from(args.get(i).ok_or("--test requires path")?));
                    }
                    "--score-node" => {
                        i += 1;
                        score_node =
                            Some(args.get(i).ok_or("--score-node requires node id")?.clone());
                    }
                    "--label-node" => {
                        i += 1;
                        label_node = args.get(i).ok_or("--label-node requires node id")?.clone();
                    }
                    "--negative" => {
                        i += 1;
                        negative_class = Some(
                            args.get(i)
                                .ok_or("--negative requires class label")?
                                .clone(),
                        );
                    }
                    "--positive" => {
                        i += 1;
                        positive_class = Some(
                            args.get(i)
                                .ok_or("--positive requires class label")?
                                .clone(),
                        );
                    }
                    "--alpha" => {
                        i += 1;
                        alpha = args.get(i).ok_or("--alpha requires exact scalar")?.clone();
                    }
                    "--mode" => {
                        i += 1;
                        mode = ConformalMode::parse(
                            args.get(i).ok_or("--mode requires class|marginal")?,
                        )?;
                    }
                    "--strict-missing" => strict_missing = true,
                    "--fail-on-overlap" => fail_on_overlap = true,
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
            let calib = calib_path.ok_or("conformal requires --calib <calib.jsonl>")?;
            let snode = score_node.ok_or("conformal requires --score-node <node>")?;
            let neg = negative_class.ok_or("conformal requires --negative <label>")?;
            let pos = positive_class.ok_or("conformal requires --positive <label>")?;
            let opts = ConformalOptions {
                score_node: snode,
                label_node,
                negative_class: neg,
                positive_class: pos,
                alpha,
                mode,
                strict_missing,
                fail_on_overlap,
            };
            let bin = resolve_graphula_bin(bin_override.as_deref());
            let rep = run_conformal(&bin, input, Path::new(&calib), test_path.as_deref(), &opts)?;
            let mut stdout = io::stdout().lock();
            if as_json {
                let _ = write_line(&mut stdout, &rep.to_json_string())?;
            } else {
                print_conformal_human(&mut stdout, &rep)?;
            }
            Ok(())
        }
        "verify-policy" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("verify-policy requires <spec.json>".to_string());
            }
            let input = Path::new(&args[1]);
            let mut opts = PolicyVerifyOptions::default();
            let mut bin_override: Option<String> = None;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--output" => {
                        i += 1;
                        opts.output = Some(args.get(i).ok_or("--output requires node")?.clone());
                    }
                    "--param" => {
                        i += 1;
                        opts.params
                            .push(parse_kv(args.get(i).ok_or("--param requires k=v")?)?);
                    }
                    "--circumstance" => {
                        i += 1;
                        opts.circumstances
                            .push(parse_kv(args.get(i).ok_or("--circumstance requires k=v")?)?);
                    }
                    "--require-citations" => opts.require_citations = true,
                    "--strict-missing-guards" => opts.strict_missing_guards = true,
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
            let rep = verify_policy_file(&bin, input, &opts)?;
            let mut stdout = io::stdout().lock();
            if as_json {
                let _ = write_line(&mut stdout, &rep.to_json_string())?;
            } else {
                print_verify_policy_human(&mut stdout, &rep)?;
            }
            Ok(())
        }
        "why" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("why requires <spec.json>".to_string());
            }
            let input = Path::new(&args[1]);
            let mut opts = WhyOptions::default();
            let mut bin_override: Option<String> = None;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--output" => {
                        i += 1;
                        opts.output = args.get(i).ok_or("--output requires node")?.clone();
                    }
                    "--param" => {
                        i += 1;
                        opts.params
                            .push(parse_kv(args.get(i).ok_or("--param requires k=v")?)?);
                    }
                    "--circumstance" => {
                        i += 1;
                        opts.circumstances
                            .push(parse_kv(args.get(i).ok_or("--circumstance requires k=v")?)?);
                    }
                    "--axis" => {
                        i += 1;
                        opts.flip_axis = Some(args.get(i).ok_or("--axis requires name")?.clone());
                    }
                    "--target" => {
                        i += 1;
                        opts.target = Some(args.get(i).ok_or("--target requires expr")?.clone());
                    }
                    "--radius" => {
                        i += 1;
                        opts.noise_radius =
                            Some(args.get(i).ok_or("--radius requires scalar")?.clone());
                    }
                    "--strict-missing" => opts.strict_missing = true,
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
            let rep = explain_why(&bin, input, &opts)?;
            let mut stdout = io::stdout().lock();
            if as_json {
                let _ = write_line(&mut stdout, &rep.to_json_string())?;
            } else {
                print_why_human(&mut stdout, &rep)?;
            }
            Ok(())
        }
        "viz" => {
            if args.len() < 2 || is_help_flag(&args[1]) {
                if args.get(1).map(|s| is_help_flag(s)).unwrap_or(false) {
                    usage();
                    return Ok(());
                }
                return Err("viz requires <spec.json>".to_string());
            }
            let input = Path::new(&args[1]);
            let mut opts = VizOptions::default();
            let mut out_path: Option<String> = None;
            let mut bin_override: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--output" => {
                        i += 1;
                        opts.output = args.get(i).ok_or("--output requires node")?.clone();
                    }
                    "--out" => {
                        i += 1;
                        out_path = Some(args.get(i).ok_or("--out requires html path")?.clone());
                    }
                    "--param" => {
                        i += 1;
                        opts.params
                            .push(parse_kv(args.get(i).ok_or("--param requires k=v")?)?);
                    }
                    "--circumstance" => {
                        i += 1;
                        opts.circumstances
                            .push(parse_kv(args.get(i).ok_or("--circumstance requires k=v")?)?);
                    }
                    "--axis" => {
                        i += 1;
                        opts.sweep_axis = Some(args.get(i).ok_or("--axis requires name")?.clone());
                    }
                    "--axis-x" => {
                        i += 1;
                        opts.axis_x = Some(args.get(i).ok_or("--axis-x requires name")?.clone());
                    }
                    "--axis-y" => {
                        i += 1;
                        opts.axis_y = Some(args.get(i).ok_or("--axis-y requires name")?.clone());
                    }
                    "--strict-missing" => opts.strict_missing = true,
                    "--graphula-bin" => {
                        i += 1;
                        bin_override =
                            Some(args.get(i).ok_or("--graphula-bin requires path")?.clone());
                    }
                    "-h" | "--help" => {
                        usage();
                        return Ok(());
                    }
                    other => return Err(format!("unknown flag '{}'", other)),
                }
                i += 1;
            }
            if opts.axis_x.is_some() != opts.axis_y.is_some() {
                return Err("viz requires both --axis-x and --axis-y together".to_string());
            }
            let bin = resolve_graphula_bin(bin_override.as_deref());
            let html = render_viz_html(&bin, input, &opts)?;
            write_or_print(out_path.as_deref(), &html)
        }
        "mcp" => {
            let mut bin_override: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--graphula-bin" => {
                        i += 1;
                        bin_override =
                            Some(args.get(i).ok_or("--graphula-bin requires path")?.clone());
                    }
                    "-h" | "--help" => {
                        usage();
                        return Ok(());
                    }
                    other => return Err(format!("unknown flag '{}'", other)),
                }
                i += 1;
            }
            let server = McpServer::new(bin_override.as_deref());
            server.serve_stdio(io::stdin().lock(), io::stdout().lock())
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
            if !write_line(
                out,
                &format!(
                    "  metrics: F1={}  Precision={}  Recall={}  FPR={}  (unresolved={}, outsideScope={})",
                    f1, prec, rec, fpr, unres, oos
                ),
            )? {
                return Ok(());
            }
            if let Some(st) = m.get("stability").and_then(|v| v.as_obj().ok()) {
                let sv = st
                    .get("verdict")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("n/a");
                let marg = st
                    .get("margin_exact")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("n/a");
                let ho = st
                    .get("held_out_f1")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("n/a");
                let _ = write_line(
                    out,
                    &format!("  stability: {}  margin={}  held_out_f1={}", sv, marg, ho),
                )?;
            }
        } else {
            let _ = write_line(out, "  no feasible interval")?;
        }
    }
    Ok(())
}

fn print_uncertainty_human(out: &mut impl Write, rep: &JsonValue) -> Result<(), String> {
    let Ok(m) = rep.as_obj() else {
        return Ok(());
    };
    let gid = m
        .get("graph_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let mode = m.get("mode").and_then(|v| v.as_str().ok()).unwrap_or("");
    let nom = m
        .get("nominal_outcome")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let rob = m
        .get("robustness")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let flip_ex = m
        .get("flip_probability_exact")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("0");
    let flip_dec = m
        .get("flip_probability_decimal")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("0");
    if !write_line(
        out,
        &format!(
            "Graphula-ML Exact Uncertainty — {} (mode={}, nominal={}, robustness={})",
            gid, mode, nom, rob
        ),
    )? {
        return Ok(());
    }
    if !write_line(
        out,
        &format!("  flip_probability: {} ({})", flip_ex, flip_dec),
    )? {
        return Ok(());
    }
    if let Some(arr) = m.get("verdict_probabilities").and_then(|v| v.as_arr().ok()) {
        for row in arr {
            let Ok(rm) = row.as_obj() else {
                continue;
            };
            let outcome = rm
                .get("outcome")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            let pe = rm
                .get("probability_exact")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            let pd = rm
                .get("probability_decimal")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            if !write_line(out, &format!("  P({}) = {} ({})", outcome, pe, pd))? {
                return Ok(());
            }
        }
    }
    Ok(())
}

fn print_trial_gate_human(out: &mut impl Write, rep: &JsonValue) -> Result<(), String> {
    let Ok(m) = rep.as_obj() else {
        return Ok(());
    };
    let inc = m
        .get("incumbent_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let cand = m
        .get("candidate_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let verdict = m.get("verdict").and_then(|v| v.as_str().ok()).unwrap_or("");
    if !write_line(
        out,
        &format!(
            "Graphula-ML Trial Gate — {} -> {}  VERDICT: {}",
            inc, cand, verdict
        ),
    )? {
        return Ok(());
    }
    if let Some(pt) = m.get("pre_trial").and_then(|v| v.as_obj().ok()) {
        let sp = pt
            .get("safety_passed")
            .and_then(|v| v.as_bool().ok())
            .unwrap_or(false);
        let br = pt
            .get("blast_radius_ok")
            .and_then(|v| v.as_bool().ok())
            .unwrap_or(false);
        let nc = pt
            .get("new_discontinuous_cliffs")
            .and_then(|v| v.as_i128().ok())
            .unwrap_or(0);
        if !write_line(
            out,
            &format!(
                "  pre_trial: safety_passed={}  blast_radius_ok={}  new_cliffs={}",
                sp, br, nc
            ),
        )? {
            return Ok(());
        }
    }
    if let Some(lt) = m.get("live_trials").and_then(|v| v.as_obj().ok()) {
        let cw = lt
            .get("candidate_wins_discordant")
            .and_then(|v| v.as_i128().ok())
            .unwrap_or(0);
        let iw = lt
            .get("incumbent_wins_discordant")
            .and_then(|v| v.as_i128().ok())
            .unwrap_or(0);
        let p_ex = lt
            .get("exact_p_value_candidate_better")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("n/a");
        let p_dec = lt
            .get("p_value_candidate_better_decimal")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("n/a");
        let delta = lt
            .get("net_outcome_delta_exact")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("n/a");
        if !write_line(
            out,
            &format!(
                "  live_trials: cand_wins={}  inc_wins={}  exact_p={} ({})  net_delta={}",
                cw, iw, p_ex, p_dec, delta
            ),
        )? {
            return Ok(());
        }
    }
    if let Some(rs) = m.get("reasons").and_then(|v| v.as_arr().ok()) {
        for r in rs {
            if let Ok(s) = r.as_str() {
                if !write_line(out, &format!("  reason: {}", s))? {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

fn print_audit_ensemble_human(out: &mut impl Write, rep: &JsonValue) -> Result<(), String> {
    let Ok(m) = rep.as_obj() else {
        return Ok(());
    };
    let gid = m
        .get("graph_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let ax = m.get("axis_x").and_then(|v| v.as_str().ok()).unwrap_or("");
    let ay = m.get("axis_y").and_then(|v| v.as_str().ok()).unwrap_or("");
    let cells = m
        .get("cell_count")
        .and_then(|v| v.as_i128().ok())
        .unwrap_or(0);
    let edges = m
        .get("flip_edges")
        .and_then(|v| v.as_i128().ok())
        .unwrap_or(0);
    let pruned = m
        .get("override_pruned")
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(false);
    let _ = write_line(
        out,
        &format!(
            "Graphula-ML Pairwise Ensemble Audit — {} ({} x {}, cells={}, flip_edges={}, override_pruned={})",
            gid, ax, ay, cells, edges, pruned
        ),
    )?;
    if let Some(joint) = m.get("joint_only_verdicts").and_then(|v| v.as_arr().ok()) {
        let names: Vec<&str> = joint.iter().filter_map(|v| v.as_str().ok()).collect();
        let _ = write_line(
            out,
            &format!(
                "  joint_only_verdicts: {}",
                if names.is_empty() {
                    "none".to_string()
                } else {
                    names.join(", ")
                }
            ),
        )?;
    }
    Ok(())
}

fn print_calibrate_multi_human(out: &mut impl Write, rep: &JsonValue) -> Result<(), String> {
    let Ok(m) = rep.as_obj() else {
        return Ok(());
    };
    let gid = m
        .get("graph_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let scope = m
        .get("scope_label")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let _ = write_line(
        out,
        &format!("Graphula-ML Multi-Parameter Calibration — {}", gid),
    )?;
    let _ = write_line(out, &format!("  scope: {}", scope))?;
    if let Some(dm) = m.get("descent").and_then(|v| v.as_obj().ok()) {
        if let Some(fp) = dm.get("final_point") {
            let _ = write_line(out, &format!("  final_point: {}", fp.to_json_string()))?;
        }
        if let Some(fe) = dm.get("final_eval").and_then(|v| v.as_obj().ok()) {
            let f1 = fe.get("f1").and_then(|v| v.as_str().ok()).unwrap_or("n/a");
            let _ = write_line(out, &format!("  final_f1: {}", f1))?;
        }
    }
    Ok(())
}

fn print_conformal_human(out: &mut impl Write, rep: &JsonValue) -> Result<(), String> {
    let Ok(m) = rep.as_obj() else {
        return Ok(());
    };
    let gid = m
        .get("graph_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let mode = m.get("mode").and_then(|v| v.as_str().ok()).unwrap_or("");
    let alpha = m
        .get("alpha_exact")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let prom = m
        .get("promised_coverage_decimal")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let _ = write_line(
        out,
        &format!(
            "Graphula-ML Exact Conformal — {} (mode={}, alpha={}, promised>={})",
            gid, mode, alpha, prom
        ),
    )?;
    if let Some(thrs) = m.get("thresholds").and_then(|v| v.as_arr().ok()) {
        for t in thrs {
            if let Ok(tm) = t.as_obj() {
                let cls = tm.get("class").and_then(|v| v.as_str().ok()).unwrap_or("");
                let cut = tm
                    .get("score_cutoff_exact")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("ALL");
                let n = tm
                    .get("calibration_rows")
                    .and_then(|v| v.as_i128().ok())
                    .unwrap_or(0);
                let _ = write_line(
                    out,
                    &format!("  class={:<14} n={:<5} cutoff={}", cls, n, cut),
                )?;
            }
        }
    }
    if let Some(lk) = m.get("leakage_check").and_then(|v| v.as_obj().ok()) {
        let st = lk.get("status").and_then(|v| v.as_str().ok()).unwrap_or("");
        let ov = lk
            .get("exact_overlap_count")
            .and_then(|v| v.as_i128().ok())
            .unwrap_or(0);
        let _ = write_line(out, &format!("  leakage_check: {} (overlap={})", st, ov))?;
    }
    Ok(())
}

fn print_why_human(out: &mut impl Write, rep: &JsonValue) -> Result<(), String> {
    let Ok(m) = rep.as_obj() else {
        return Ok(());
    };
    let gid = m
        .get("graph_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let out_n = m.get("output").and_then(|v| v.as_str().ok()).unwrap_or("");
    let val = m
        .get("nominal_value")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("-");
    let st = m
        .get("epistemic_status")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    let _ = write_line(
        out,
        &format!(
            "Graphula-ML Why — {} ({}={}, status={})",
            gid, out_n, val, st
        ),
    )?;
    if let Some(fa) = m.get("focus_axis").and_then(|v| v.as_str().ok()) {
        let _ = write_line(out, &format!("  focus_axis: {}", fa))?;
    }
    if let Some(pr) = m
        .get("pruned_zero_influence_axes")
        .and_then(|v| v.as_arr().ok())
    {
        if !pr.is_empty() {
            let names: Vec<&str> = pr.iter().filter_map(|v| v.as_str().ok()).collect();
            let _ = write_line(
                out,
                &format!("  pruned_zero_influence_axes: {}", names.join(", ")),
            )?;
        }
    }
    Ok(())
}

fn print_verify_policy_human(out: &mut impl Write, rep: &JsonValue) -> Result<(), String> {
    let m = rep.as_obj().map_err(|e| e.0)?;
    let status = m.get("status").and_then(|v| v.as_str().ok()).unwrap_or("");
    let gid = m
        .get("graph_id")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("<invalid>");
    let cards = m
        .get("signoff_cards")
        .and_then(|v| v.as_arr().ok())
        .map(|a| a.as_slice())
        .unwrap_or(&[]);
    let diags = m
        .get("repair_diagnostics")
        .and_then(|v| v.as_arr().ok())
        .map(|a| a.as_slice())
        .unwrap_or(&[]);
    let _ = write_line(
        out,
        &format!(
            "Graphula-ML Policy Verification — {} (status={}, signoff_cards={}, diagnostics={})",
            gid,
            status,
            cards.len(),
            diags.len()
        ),
    )?;
    for d in diags {
        if let Ok(dm) = d.as_obj() {
            let sev = dm
                .get("severity")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            let code = dm.get("code").and_then(|v| v.as_str().ok()).unwrap_or("");
            let msg = dm
                .get("message")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            let _ = write_line(out, &format!("  [{}] {}: {}", sev, code, msg))?;
        }
    }
    for c in cards {
        if let Ok(cm) = c.as_obj() {
            let cid = cm
                .get("card_id")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            let q = cm
                .get("question")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            let _ = write_line(out, &format!("  {}: {}", cid, q))?;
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

    #[test]
    fn safety_invariant_parser_validates_grammar() {
        let inv = SafetyInvariant::parse("safety_status=policy_violation=>fail").unwrap();
        assert_eq!(inv.circumstance, "safety_status");
        assert_eq!(inv.value, "policy_violation");
        assert_eq!(inv.expected_verdict, "fail");
        assert!(SafetyInvariant::parse("missing_arrow=1").is_err());
        assert!(SafetyInvariant::parse("bad=val=>").is_err());
        assert!(SafetyInvariant::parse("=val=>fail").is_err());
    }
}
