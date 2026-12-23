use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use graphula_ml_core::conformal::{
    run_conformal, ConformalMode, ConformalOptions, CONFORMAL_SCHEMA_V1,
};
use graphula_ml_core::driver::{
    audit_reward, calibrate_multi, calibrate_scores, calibrate_scores_with_options, mine_boundary,
    resolve_graphula_bin, run_graphula_json, write_exclusive_temp_with, CalibrateMultiOptions,
    CalibrateOptions, AUDIT_SCHEMA_V1, BOUNDARY_SCHEMA_V1, CALIBRATE_MULTI_SCHEMA_V1,
    CALIBRATE_SCHEMA_V1,
};
use graphula_ml_core::ensemble::{
    audit_ensemble_pairwise, compile_ensemble_to_graphula_v1, ensemble_to_json,
    eval_ensemble_exact, import_lightgbm_model, import_xgboost_model,
    parse_circumstances_and_overrides, parse_ensemble_spec, GbdtImportOptions,
    ENSEMBLE_AUDIT_SCHEMA_V1, ENSEMBLE_SCHEMA_V1,
};
use graphula_ml_core::exact::ExactRat;
use graphula_ml_core::json::{parse_json, validate_exact_scalar, JsonValue, MAX_JSON_DEPTH};
use graphula_ml_core::mcp::{McpServer, MCP_PROTOCOL_VERSION};
use graphula_ml_core::policy_verify::{
    verify_policy_file, verify_policy_json_str, PolicyVerifyOptions, POLICY_SIGNOFF_SCHEMA_V1,
};
use graphula_ml_core::report::{
    explain_why, render_viz_html, VizOptions, WhyOptions, WHY_SCHEMA_V1,
};
use graphula_ml_core::rubric::{compile_rubric_to_graphula_v1, parse_rubric_spec};
use graphula_ml_core::tree::{compile_tree_to_graphula_v1, parse_tree_spec, MAX_TREE_DEPTH};
use graphula_ml_core::trial_gate::{
    run_trial_gate, SafetyInvariant, TrialGateOptions, TRIAL_GATE_SCHEMA_V1,
};
use graphula_ml_core::uncertainty::{analyze_uncertainty, UncertaintyInput, UNCERTAINTY_SCHEMA_V1};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn find_graphula_bin() -> String {
    if let Ok(b) = std::env::var("GRAPHULA_BIN") {
        if !b.is_empty() {
            return b;
        }
    }
    let root = workspace_root();
    for rel in [
        "../graphula/target/release/graphula",
        "../graphula/target/debug/graphula",
    ] {
        let p = root.join(rel);
        if p.is_file() {
            return p.to_string_lossy().into_owned();
        }
    }
    resolve_graphula_bin(None)
}

#[test]
fn json_parser_bounds_recursion_handles_surrogates_and_parses_large_strings_linearly() {
    // Blocker 1: deep nesting returns Err without stack overflow
    let deep = format!(
        "{}{}",
        "[".repeat(MAX_JSON_DEPTH + 100),
        "]".repeat(MAX_JSON_DEPTH + 100)
    );
    assert!(parse_json(&deep).unwrap_err().0.contains("maximum depth"));

    // Blocker 1: 200 KB UTF-8 string parses cleanly in linear time
    let big_str = format!("\"{}\"", "éa".repeat(100_000));
    let parsed = parse_json(&big_str).unwrap();
    assert_eq!(parsed.as_str().unwrap().chars().count(), 200_000);

    // RFC 8259: UTF-16 surrogate pair, unescaped control char, leading zero
    let emoji = parse_json(r#""\uD83D\uDE00""#).unwrap();
    assert_eq!(emoji.as_str().unwrap(), "😀");
    assert!(parse_json("\"\x07\"").is_err());
    assert!(parse_json("01").is_err());
    // Invalid UTF-8 after \u must fail closed without panicking
    assert!(parse_json("\"\\uéé\"").is_err());
}

#[test]
fn scalar_validator_rejects_malformed_overflow_and_scientific_inputs() {
    for valid in ["0", "-42", "3/4", "-15/8", "12.5", "+7.25"] {
        assert!(
            validate_exact_scalar(valid).is_ok(),
            "expected valid scalar '{}'",
            valid
        );
    }
    let too_many_frac = format!("0.{}1", "0".repeat(38));
    for invalid in [
        "",
        "   ",
        "1/0",
        "1/-2",
        "1 / +2",
        "1/2/3",
        "1e5",
        ".5",
        "1.",
        "NaN",
        "abc",
        "99999999999999999999999999999999999999999",
        too_many_frac.as_str(),
    ] {
        assert!(
            validate_exact_scalar(invalid).is_err(),
            "expected invalid scalar '{}'",
            invalid
        );
    }
}

#[test]
fn exclusive_temp_writer_refuses_to_overwrite_existing_file() {
    // Blocker 2: pre-create candidate 0 and verify writer refuses to clobber it and picks candidate 1
    let base = std::env::temp_dir().join(format!("graphula_ml_excl_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    let p0 = base.join("cand0.json");
    let p1 = base.join("cand1.json");
    fs::write(&p0, b"PREEXISTING").unwrap();

    let created = write_exclusive_temp_with(b"NEW_DATA", |attempt| {
        if attempt == 0 {
            p0.clone()
        } else {
            p1.clone()
        }
    })
    .unwrap();

    assert_eq!(created, p1);
    assert_eq!(fs::read_to_string(&p0).unwrap(), "PREEXISTING");
    assert_eq!(fs::read_to_string(&p1).unwrap(), "NEW_DATA");
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn tree_compiler_fail_closed_and_edge_cases() {
    // 1. Raw float in threshold
    let raw_float = parse_json(
        r#"{
            "schema": "graphula.ml.tree/v1",
            "id": "bad-float",
            "features": [{"name":"x","min":"0","max":"10","default":"5"}],
            "root": {"feature":"x","cmp":"<=","threshold":5.5,"left":{"leaf":"a"},"right":{"leaf":"b"}}
        }"#,
    )
    .unwrap();
    assert!(parse_tree_spec(&raw_float)
        .unwrap_err()
        .0
        .contains("IEEE-754"));

    // 2. Empty id and inverted min > max
    let empty_id = parse_json(
        r#"{
            "schema": "graphula.ml.tree/v1",
            "id": "   ",
            "features": [{"name":"x","min":"0","max":"10","default":"5"}],
            "root": {"leaf":"a"}
        }"#,
    )
    .unwrap();
    assert!(parse_tree_spec(&empty_id).is_err());

    let bad_bounds = parse_json(
        r#"{
            "schema": "graphula.ml.tree/v1",
            "id": "bad-bounds",
            "features": [{"name":"x","min":"20","max":"10","default":"15"}],
            "root": {"leaf":"a"}
        }"#,
    )
    .unwrap();
    assert!(parse_tree_spec(&bad_bounds).is_err());

    // 3. Undeclared feature, duplicate leaf id, invalid comparator, depth > MAX_TREE_DEPTH
    let undeclared = parse_json(
        r#"{
            "schema": "graphula.ml.tree/v1",
            "id": "bad-feat",
            "features": [{"name":"x","min":"0","max":"10","default":"5"}],
            "root": {"feature":"y","cmp":"<=","threshold":"5","left":{"leaf":"a"},"right":{"leaf":"b"}}
        }"#,
    )
    .unwrap();
    assert!(parse_tree_spec(&undeclared)
        .unwrap_err()
        .0
        .contains("undeclared feature"));

    let dup_leaf = parse_json(
        r#"{
            "schema": "graphula.ml.tree/v1",
            "id": "dup-leaf",
            "features": [{"name":"x","min":"0","max":"10","default":"5"}],
            "root": {"feature":"x","cmp":"<=","threshold":"5","left":{"id":"same","leaf":"a"},"right":{"id":"same","leaf":"b"}}
        }"#,
    )
    .unwrap();
    assert!(parse_tree_spec(&dup_leaf)
        .unwrap_err()
        .0
        .contains("duplicate leaf id"));

    // Auto-generated leaf IDs must not collide with explicit "leaf_2"
    let no_collision = parse_json(
        r#"{
            "schema": "graphula.ml.tree/v1",
            "id": "auto-leaf-safe",
            "output_type": "num",
            "features": [{"name":"x","min":"0","max":"10","default":"5"}],
            "root": {
                "feature":"x","cmp":"<=","threshold":"5",
                "left":{"id":"leaf_1","leaf":"1/2"},
                "right":{"leaf":"3/4"}
            }
        }"#,
    )
    .unwrap();
    let parsed_num_tree = parse_tree_spec(&no_collision).unwrap();
    let compiled_num_tree = compile_tree_to_graphula_v1(&parsed_num_tree);
    assert_eq!(
        compiled_num_tree
            .as_obj()
            .unwrap()
            .get("schema")
            .unwrap()
            .as_str()
            .unwrap(),
        "graphula/v1"
    );

    let bad_cmp = parse_json(
        r#"{
            "schema": "graphula.ml.tree/v1",
            "id": "bad-cmp",
            "features": [{"name":"x","min":"0","max":"10","default":"5"}],
            "root": {"feature":"x","cmp":"==","threshold":"5","left":{"leaf":"a"},"right":{"leaf":"b"}}
        }"#,
    )
    .unwrap();
    assert!(parse_tree_spec(&bad_cmp)
        .unwrap_err()
        .0
        .contains("unsupported split comparator"));

    let mut node = r#"{"leaf":"deep"}"#.to_string();
    for i in 0..=(MAX_TREE_DEPTH + 1) {
        node = format!(
            r#"{{"feature":"x","cmp":"<=","threshold":"5","left":{},"right":{{"id":"r_{}","leaf":"b"}}}}"#,
            node, i
        );
    }
    let too_deep = parse_json(&format!(
        r#"{{"schema":"graphula.ml.tree/v1","id":"deep","features":[{{"name":"x","min":"0","max":"10","default":"5"}}],"root":{}}}"#,
        node
    ))
    .unwrap();
    assert!(parse_tree_spec(&too_deep)
        .unwrap_err()
        .0
        .contains("maximum supported depth"));
}

#[test]
fn rubric_compiler_fail_closed_and_required_tunables() {
    // 1. Raw float in linear_term factor
    let raw_float = parse_json(
        r#"{
            "schema": "graphula.ml.rubric/v1",
            "id": "bad-float",
            "signals": [{"name":"s","min":"0","max":"100","default":"50"}],
            "tunables": [{"name":"t","min":"0","max":"100","default":"50"}],
            "linear_terms": [{"signal":"s","factor":0.5}],
            "verdict_cuts": [{"name":"p","threshold_param":"t","verdict":"pass"}]
        }"#,
    )
    .unwrap();
    assert!(parse_rubric_spec(&raw_float)
        .unwrap_err()
        .0
        .contains("IEEE-754"));

    // 2. score_min > score_max, duplicate circumstance value, quadratic blend, duplicate override
    let bad_score_bounds = parse_json(
        r#"{
            "schema": "graphula.ml.rubric/v1",
            "id": "bad-score",
            "score_min": "100",
            "score_max": "50",
            "signals": [{"name":"s","min":"0","max":"100","default":"50"}],
            "tunables": [{"name":"t","min":"0","max":"100","default":"50"}],
            "verdict_cuts": [{"name":"p","threshold_param":"t","verdict":"pass"}]
        }"#,
    )
    .unwrap();
    assert!(parse_rubric_spec(&bad_score_bounds).is_err());

    let dup_circ_val = parse_json(
        r#"{
            "schema": "graphula.ml.rubric/v1",
            "id": "dup-cv",
            "signals": [{"name":"s","min":"0","max":"100","default":"50"}],
            "tunables": [{"name":"t","min":"0","max":"100","default":"50"}],
            "circumstances": [{"name":"c","values":["a","a"],"default":"a"}],
            "verdict_cuts": [{"name":"p","threshold_param":"t","verdict":"pass"}]
        }"#,
    )
    .unwrap();
    assert!(parse_rubric_spec(&dup_circ_val).is_err());

    let quad_blend = parse_json(
        r#"{
            "schema": "graphula.ml.rubric/v1",
            "id": "quad",
            "signals": [{"name":"s","min":"0","max":"100","default":"50"},{"name":"b","min":"0","max":"100","default":"50"}],
            "tunables": [{"name":"t","min":"0","max":"100","default":"50"}],
            "blend": {"weight_param":"s","signal_a":"s","signal_b":"b"},
            "verdict_cuts": [{"name":"p","threshold_param":"t","verdict":"pass"}]
        }"#,
    )
    .unwrap();
    assert!(parse_rubric_spec(&quad_blend).is_err());

    // 3. Blocker 7: required: true on tunables must enter param_missing guard
    let req_tunable = parse_json(
        r#"{
            "schema": "graphula.ml.rubric/v1",
            "id": "req-tunable",
            "signals": [{"name":"s","min":"0","max":"100","default":"90","required":true}],
            "tunables": [
                {"name":"pass_cut","min":"0","max":"100","default":"50"},
                {"name":"rev_cut","min":"0","max":"100","default":"20","required":true}
            ],
            "linear_terms": [{"signal":"s","factor":"1"}],
            "verdict_cuts": [
                {"name":"pass","threshold_param":"pass_cut","verdict":"pass"},
                {"name":"review","threshold_param":"rev_cut","verdict":"review"}
            ]
        }"#,
    )
    .unwrap();
    let spec = parse_rubric_spec(&req_tunable).unwrap();
    let compiled = compile_rubric_to_graphula_v1(&spec);
    let json_text = compiled.to_json_string();
    assert!(
        json_text.contains(r#"{"name":"rev_cut","op":"param_missing"}"#),
        "required tunable must be guarded by param_missing: {}",
        json_text
    );
}

#[test]
fn fixtures_compile_and_run_end_to_end_against_graphula() {
    let root = workspace_root();
    let rubric_path = root.join("fixtures/rlvr_code_reward.json");
    let tree_path = root.join("fixtures/risk_decision_tree.json");
    let rlvr_rows = root.join("fixtures/rlvr_scores_labeled.jsonl");
    let tree_rows = root.join("fixtures/tree_eval_rows.jsonl");

    let bin = find_graphula_bin();
    assert!(
        std::path::Path::new(&bin).is_file() || bin == "graphula",
        "graphula binary not found: {}",
        bin
    );

    // 1. Audit RLVR rubric (clean default)
    let audit = audit_reward(&bin, &rubric_path, &[], &[], &[]).unwrap();
    let am = audit.as_obj().unwrap();
    assert_eq!(am.get("schema").unwrap().as_str().unwrap(), AUDIT_SCHEMA_V1);
    assert_eq!(
        am.get("total_discontinuous_cliffs")
            .unwrap()
            .as_i128()
            .unwrap(),
        2
    );
    assert_eq!(am.get("total_label_flips").unwrap().as_i128().unwrap(), 8);

    // 2. Audit RLVR rubric under policy_violation override -> all 7 axes pruned
    let safety_audit = audit_reward(
        &bin,
        &rubric_path,
        &[],
        &[("safety_status".to_string(), "policy_violation".to_string())],
        &["verdict".to_string()],
    )
    .unwrap();
    let sam = safety_audit.as_obj().unwrap();
    assert_eq!(
        sam.get("total_discontinuous_cliffs")
            .unwrap()
            .as_i128()
            .unwrap(),
        0
    );
    assert_eq!(sam.get("total_label_flips").unwrap().as_i128().unwrap(), 0);
    assert_eq!(
        sam.get("pruned_zero_influence_axes")
            .unwrap()
            .as_arr()
            .unwrap()
            .len(),
        7
    );

    // 3. Mine boundaries on RLVR rows
    let mined = mine_boundary(
        &bin,
        &rubric_path,
        &rlvr_rows,
        "correctness_score",
        "verdict",
        "verdict == pass",
        Some("1"),
    )
    .unwrap();
    assert_eq!(mined.len(), 12);
    assert_eq!(
        mined[6]
            .as_obj()
            .unwrap()
            .get("schema")
            .unwrap()
            .as_str()
            .unwrap(),
        BOUNDARY_SCHEMA_V1
    );
    assert_eq!(
        mined[6]
            .as_obj()
            .unwrap()
            .get("status")
            .unwrap()
            .as_str()
            .unwrap(),
        "mined_boundary"
    );
    assert_eq!(
        mined[6]
            .as_obj()
            .unwrap()
            .get("best")
            .unwrap()
            .as_obj()
            .unwrap()
            .get("target_at")
            .unwrap()
            .as_str()
            .unwrap(),
        "170/3"
    );
    assert_eq!(
        mined[9]
            .as_obj()
            .unwrap()
            .get("status")
            .unwrap()
            .as_str()
            .unwrap(),
        "unreachable_on_axis"
    );
    assert_eq!(
        mined[10]
            .as_obj()
            .unwrap()
            .get("status")
            .unwrap()
            .as_str()
            .unwrap(),
        "skipped_missing_axis"
    );

    // 4. Mine boundaries on compiled decision tree
    let tree_mined = mine_boundary(
        &bin,
        &tree_path,
        &tree_rows,
        "anomaly_score",
        "prediction",
        "prediction == allow",
        Some("1"),
    )
    .unwrap();
    assert_eq!(tree_mined.len(), 4);
    assert_eq!(
        tree_mined[2]
            .as_obj()
            .unwrap()
            .get("status")
            .unwrap()
            .as_str()
            .unwrap(),
        "mined_boundary"
    );
    assert_eq!(
        tree_mined[2]
            .as_obj()
            .unwrap()
            .get("best")
            .unwrap()
            .as_obj()
            .unwrap()
            .get("target_at")
            .unwrap()
            .as_str()
            .unwrap(),
        "50"
    );

    // 5. Continuous calibration over weight_correctness
    let cal = calibrate_scores(
        &bin,
        &rubric_path,
        &rlvr_rows,
        "weight_correctness",
        "verdict",
        "pass",
        "f1",
    )
    .unwrap();
    let cm = cal.as_obj().unwrap();
    assert_eq!(
        cm.get("schema").unwrap().as_str().unwrap(),
        CALIBRATE_SCHEMA_V1
    );
    let best = cm
        .get("tune")
        .unwrap()
        .as_obj()
        .unwrap()
        .get("best")
        .unwrap()
        .as_obj()
        .unwrap();
    assert_eq!(
        best.get("interval").unwrap().as_str().unwrap(),
        "[60, 480/7)"
    );
    assert_eq!(best.get("f1").unwrap().as_str().unwrap(), "1");
    assert_eq!(best.get("unresolved").unwrap().as_i128().unwrap(), 1);
    assert_eq!(best.get("outside_scope").unwrap().as_i128().unwrap(), 1);
}

#[test]
fn driver_handles_raw_int_bounds_missing_circumstances_and_unfeasible_calibrate() {
    let root = workspace_root();
    let rubric_path = root.join("fixtures/rlvr_code_reward.json");
    let bin = find_graphula_bin();
    let tmp_dir = std::env::temp_dir().join(format!("graphula_ml_regress_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // Blocker 5: Raw graphula/v1 with integer min/max bounds works in audit_reward and mine_boundary
    let raw_graph = tmp_dir.join("raw_int_bounds.json");
    fs::write(
        &raw_graph,
        r#"{
            "schema": "graphula/v1",
            "id": "raw-int-graph",
            "title": "Raw Int Graph",
            "description": "Raw graphula/v1 using JSON integer bounds",
            "domain": "test",
            "params": [{"name": "score", "unit": "points", "min": 0, "max": 100, "default": 40}],
            "circumstances": [],
            "nodes": [{
                "id": "verdict",
                "description": "Cut at 50",
                "citations": ["raw#1"],
                "expr": {
                    "op": "when",
                    "label": "cut",
                    "cond": {"op": "cmp", "cmp": ">=", "lhs": {"op": "param", "name": "score"}, "rhs": {"op": "const", "value": "50"}},
                    "then": {"op": "sym", "value": "pass"},
                    "else": {"op": "sym", "value": "fail"}
                }
            }]
        }"#,
    )
    .unwrap();
    let raw_audit = audit_reward(&bin, &raw_graph, &[], &[], &["verdict".to_string()]).unwrap();
    assert_eq!(
        raw_audit
            .as_obj()
            .unwrap()
            .get("total_label_flips")
            .unwrap()
            .as_i128()
            .unwrap(),
        1
    );

    let raw_rows = tmp_dir.join("raw_rows.jsonl");
    fs::write(&raw_rows, r#"{"id":"r1","params":{"score":30}}"#).unwrap();
    let raw_mined = mine_boundary(
        &bin,
        &raw_graph,
        &raw_rows,
        "score",
        "verdict",
        "verdict == pass",
        Some("1"),
    )
    .unwrap();
    assert_eq!(
        raw_mined[0]
            .as_obj()
            .unwrap()
            .get("status")
            .unwrap()
            .as_str()
            .unwrap(),
        "mined_boundary"
    );
    assert_eq!(
        raw_mined[0]
            .as_obj()
            .unwrap()
            .get("best")
            .unwrap()
            .as_obj()
            .unwrap()
            .get("target_at")
            .unwrap()
            .as_str()
            .unwrap(),
        "50"
    );

    // Blocker 3: null circumstance must NOT silently default to "clean"; non-string circumstance must fail closed
    let null_circ_rows = tmp_dir.join("null_circ.jsonl");
    fs::write(
        &null_circ_rows,
        r#"{"id":"nc1","circumstances":{"safety_status":null},"params":{"correctness_score":"45","style_score":"95","latency_ms":"500","hallucination_risk":"10"}}"#,
    )
    .unwrap();
    let nc_mined = mine_boundary(
        &bin,
        &rubric_path,
        &null_circ_rows,
        "correctness_score",
        "verdict",
        "verdict == pass",
        Some("1"),
    )
    .unwrap();
    assert_eq!(
        nc_mined[0]
            .as_obj()
            .unwrap()
            .get("status")
            .unwrap()
            .as_str()
            .unwrap(),
        "unreachable_on_axis",
        "null safety_status must remain unresolved/unreachable rather than defaulting to clean"
    );

    let bad_circ_rows = tmp_dir.join("bad_circ.jsonl");
    fs::write(
        &bad_circ_rows,
        r#"{"id":"bc1","circumstances":{"safety_status":123},"params":{"correctness_score":"45","style_score":"95","latency_ms":"500","hallucination_risk":"10"}}"#,
    )
    .unwrap();
    assert!(mine_boundary(
        &bin,
        &rubric_path,
        &bad_circ_rows,
        "correctness_score",
        "verdict",
        "verdict == pass",
        Some("1"),
    )
    .is_err());

    // Blocker 4a: calibrate with all-outside_scope rows preserves nullable rate metrics and outside_scope count
    let oos_rows = tmp_dir.join("oos.jsonl");
    fs::write(
        &oos_rows,
        r#"{"id":"u1","circumstances":{"safety_status":"ungraded"},"params":{"correctness_score":"80","style_score":"80","latency_ms":"500","hallucination_risk":"0"},"expected":{"verdict":"pass"}}"#,
    )
    .unwrap();
    let cal_oos = calibrate_scores(
        &bin,
        &rubric_path,
        &oos_rows,
        "weight_correctness",
        "verdict",
        "pass",
        "f1",
    )
    .unwrap();
    let oos_best = cal_oos
        .as_obj()
        .unwrap()
        .get("tune")
        .unwrap()
        .as_obj()
        .unwrap()
        .get("best")
        .unwrap()
        .as_obj()
        .unwrap();
    assert_eq!(oos_best.get("outside_scope").unwrap().as_i128().unwrap(), 1);
    assert_eq!(oos_best.get("f1").unwrap(), &JsonValue::Null);

    // Blocker 4b: calibrate accepts graphula tune exit code 2 when stdout is valid JSON with best=null
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let stub = tmp_dir.join("graphula_exit2.sh");
        fs::write(
            &stub,
            "#!/bin/sh\necho '{\"axis\":\"weight_correctness\",\"objective\":\"f1\",\"evaluated_records\":1,\"best\":null,\"intervals\":[]}'\nexit 2\n",
        )
        .unwrap();
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).unwrap();
        let cal_exit2 = calibrate_scores(
            stub.to_str().unwrap(),
            &rubric_path,
            &oos_rows,
            "weight_correctness",
            "verdict",
            "pass",
            "f1",
        )
        .unwrap();
        assert_eq!(
            cal_exit2
                .as_obj()
                .unwrap()
                .get("tune")
                .unwrap()
                .as_obj()
                .unwrap()
                .get("best")
                .unwrap(),
            &JsonValue::Null
        );

        // Exit code 2 with invalid stdout must still fail closed
        let bad_stub = tmp_dir.join("graphula_exit2_bad.sh");
        fs::write(&bad_stub, "#!/bin/sh\necho 'not-json'\nexit 2\n").unwrap();
        fs::set_permissions(&bad_stub, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(calibrate_scores(
            bad_stub.to_str().unwrap(),
            &rubric_path,
            &oos_rows,
            "weight_correctness",
            "verdict",
            "pass",
            "f1",
        )
        .is_err());
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn pillar1_stability_calibration_margin_folds_and_held_out() {
    let root = workspace_root();
    let rubric_path = root.join("fixtures/rlvr_code_reward.json");
    let rlvr_rows = root.join("fixtures/rlvr_scores_labeled.jsonl");
    let bin = find_graphula_bin();

    // 1. Valid M8 margin + 2-fold consensus + held-out
    let opts = CalibrateOptions {
        min_margin: Some("1/50".to_string()),
        held_out: Some(rlvr_rows.clone()),
        folds: Some(2),
        ..CalibrateOptions::default()
    };
    let rep = calibrate_scores_with_options(
        &bin,
        &rubric_path,
        &rlvr_rows,
        "weight_correctness",
        "verdict",
        "pass",
        "f1",
        &opts,
    )
    .unwrap();
    let rm = rep.as_obj().unwrap();
    let stab = rm.get("stability").unwrap().as_obj().unwrap();
    assert_eq!(stab.get("margin_exact").unwrap().as_str().unwrap(), "3/70");
    assert!(stab.get("consensus_non_empty").unwrap().as_bool().unwrap());
    assert_eq!(stab.get("held_out_f1").unwrap().as_str().unwrap(), "1");
    assert_eq!(
        stab.get("verdict").unwrap().as_str().unwrap(),
        "moderate_plateau"
    );

    // 2. Rejects --min-margin < 0 and --folds < 2 fail-closed
    assert!(calibrate_scores_with_options(
        &bin,
        &rubric_path,
        &rlvr_rows,
        "weight_correctness",
        "verdict",
        "pass",
        "f1",
        &CalibrateOptions {
            min_margin: Some("-1/10".to_string()),
            ..CalibrateOptions::default()
        },
    )
    .is_err());
    assert!(calibrate_scores_with_options(
        &bin,
        &rubric_path,
        &rlvr_rows,
        "weight_correctness",
        "verdict",
        "pass",
        "f1",
        &CalibrateOptions {
            folds: Some(1),
            ..CalibrateOptions::default()
        },
    )
    .is_err());
}

#[test]
fn pillar2_exact_uncertainty_1d_histogram_2d_and_fail_closed() {
    let root = workspace_root();
    let rubric_path = root.join("fixtures/rlvr_code_reward.json");
    let dist_path = root.join("fixtures/rlvr_correctness_dist.json");
    let bin = find_graphula_bin();

    // 1D uniform box: [72, 84] splits at 75 -> 3/12 = 1/4 review, 3/4 pass
    let u1 = analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Box1D {
            axis: "correctness_score".to_string(),
            at: "78".to_string(),
            radius: "6".to_string(),
        },
        "verdict",
        &[],
        &[],
        false,
    )
    .unwrap();
    let u1m = u1.as_obj().unwrap();
    assert_eq!(
        u1m.get("schema").unwrap().as_str().unwrap(),
        UNCERTAINTY_SCHEMA_V1
    );
    assert_eq!(
        u1m.get("nominal_outcome").unwrap().as_str().unwrap(),
        "pass"
    );
    assert_eq!(
        u1m.get("flip_probability_exact").unwrap().as_str().unwrap(),
        "1/4"
    );
    assert_eq!(
        u1m.get("robustness").unwrap().as_str().unwrap(),
        "UNCERTAIN"
    );

    // 1D histogram: exact 19/50 flip, 31/50 pass
    let uh = analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Histogram1D { dist_path },
        "verdict",
        &[],
        &[],
        false,
    )
    .unwrap();
    let uhm = uh.as_obj().unwrap();
    assert_eq!(
        uhm.get("flip_probability_exact").unwrap().as_str().unwrap(),
        "19/50"
    );
    assert_eq!(uhm.get("robustness").unwrap().as_str().unwrap(), "FRAGILE");

    // 2D noise box over atlas2d polygons: exact 331/768 flip
    let u2 = analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Box2D {
            axis_x: "correctness_score".to_string(),
            at_x: "76".to_string(),
            radius_x: "8".to_string(),
            axis_y: "style_score".to_string(),
            at_y: "70".to_string(),
            radius_y: "10".to_string(),
        },
        "verdict",
        &[],
        &[],
        false,
    )
    .unwrap();
    let u2m = u2.as_obj().unwrap();
    assert_eq!(
        u2m.get("flip_probability_exact").unwrap().as_str().unwrap(),
        "331/768"
    );

    // Under policy_violation override, 2D noise box is CERTAIN with 0 flip probability
    let u2_safe = analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Box2D {
            axis_x: "correctness_score".to_string(),
            at_x: "76".to_string(),
            radius_x: "8".to_string(),
            axis_y: "style_score".to_string(),
            at_y: "70".to_string(),
            radius_y: "10".to_string(),
        },
        "verdict",
        &[],
        &[("safety_status".to_string(), "policy_violation".to_string())],
        false,
    )
    .unwrap();
    let u2sm = u2_safe.as_obj().unwrap();
    assert_eq!(
        u2sm.get("nominal_outcome").unwrap().as_str().unwrap(),
        "fail"
    );
    assert_eq!(
        u2sm.get("flip_probability_exact")
            .unwrap()
            .as_str()
            .unwrap(),
        "0"
    );
    assert_eq!(u2sm.get("robustness").unwrap().as_str().unwrap(), "CERTAIN");

    // Negative cases: radius <= 0, identical 2D axes, overlapping histogram buckets, raw float bucket
    assert!(analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Box1D {
            axis: "correctness_score".to_string(),
            at: "78".to_string(),
            radius: "0".to_string(),
        },
        "verdict",
        &[],
        &[],
        false,
    )
    .is_err());

    assert!(analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Box2D {
            axis_x: "correctness_score".to_string(),
            at_x: "76".to_string(),
            radius_x: "8".to_string(),
            axis_y: "correctness_score".to_string(),
            at_y: "76".to_string(),
            radius_y: "8".to_string(),
        },
        "verdict",
        &[],
        &[],
        false,
    )
    .is_err());

    let tmp_dir = std::env::temp_dir().join(format!("graphula_ml_u_neg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let overlap_dist = tmp_dir.join("overlap.json");
    fs::write(
        &overlap_dist,
        r#"{"schema":"graphula.ml.dist/v1","axis":"correctness_score","buckets":[{"lo":"60","hi":"75","weight":"1"},{"lo":"70","hi":"80","weight":"1"}]}"#,
    )
    .unwrap();
    assert!(analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Histogram1D {
            dist_path: overlap_dist
        },
        "verdict",
        &[],
        &[],
        false,
    )
    .is_err());

    let float_dist = tmp_dir.join("float.json");
    fs::write(
        &float_dist,
        r#"{"schema":"graphula.ml.dist/v1","axis":"correctness_score","buckets":[{"lo":"60","hi":"75","weight":0.5}]}"#,
    )
    .unwrap();
    assert!(analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Histogram1D {
            dist_path: float_dist
        },
        "verdict",
        &[],
        &[],
        false,
    )
    .is_err());
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn pillar3_trial_gate_promote_hold_reject_and_fail_closed() {
    let root = workspace_root();
    let inc_path = root.join("fixtures/rlvr_code_reward.json");
    let cand_path = root.join("fixtures/rlvr_code_reward_candidate.json");
    let replay_path = root.join("fixtures/rlvr_scores_labeled.jsonl");
    let trials_pass = root.join("fixtures/rlvr_paired_trials.jsonl");
    let trials_early = root.join("fixtures/rlvr_paired_trials_early.jsonl");
    let bin = find_graphula_bin();

    // 1. PROMOTE: safety invariant proved + blast radius <= 1/4 + 10/11 wins (p = 3/512 <= 1/20) + cap <= 5000
    let rep_promote = run_trial_gate(
        &bin,
        &inc_path,
        &cand_path,
        &TrialGateOptions {
            output_node: "verdict".to_string(),
            safety_invariants: vec![
                SafetyInvariant::parse("safety_status=policy_violation=>fail").unwrap(),
            ],
            transition_axis: Some("correctness_score".to_string()),
            replay_rows: Some(replay_path.clone()),
            max_blast_radius: Some("1/4".to_string()),
            trials_path: Some(trials_pass.clone()),
            max_capital: Some("5000".to_string()),
            min_discordant: 5,
            alpha: "1/20".to_string(),
        },
    )
    .unwrap();
    let pm = rep_promote.as_obj().unwrap();
    assert_eq!(
        pm.get("schema").unwrap().as_str().unwrap(),
        TRIAL_GATE_SCHEMA_V1
    );
    assert_eq!(pm.get("verdict").unwrap().as_str().unwrap(), "PROMOTE");
    let lt = pm.get("live_trials").unwrap().as_obj().unwrap();
    assert_eq!(
        lt.get("exact_p_value_candidate_better")
            .unwrap()
            .as_str()
            .unwrap(),
        "3/512"
    );
    assert_eq!(
        lt.get("net_outcome_delta_exact").unwrap().as_str().unwrap(),
        "319/2"
    );

    // 2. HOLD: safe candidate with insufficient early paired trials (3 < 5)
    let rep_hold = run_trial_gate(
        &bin,
        &inc_path,
        &cand_path,
        &TrialGateOptions {
            output_node: "verdict".to_string(),
            safety_invariants: vec![
                SafetyInvariant::parse("safety_status=policy_violation=>fail").unwrap(),
            ],
            trials_path: Some(trials_early),
            max_capital: Some("5000".to_string()),
            min_discordant: 5,
            alpha: "1/20".to_string(),
            ..TrialGateOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        rep_hold
            .as_obj()
            .unwrap()
            .get("verdict")
            .unwrap()
            .as_str()
            .unwrap(),
        "HOLD"
    );

    // 3. REJECT: capital cap breach (> 3000) even when p-value is significant
    let rep_cap = run_trial_gate(
        &bin,
        &inc_path,
        &cand_path,
        &TrialGateOptions {
            output_node: "verdict".to_string(),
            safety_invariants: vec![
                SafetyInvariant::parse("safety_status=policy_violation=>fail").unwrap(),
            ],
            trials_path: Some(trials_pass.clone()),
            max_capital: Some("3000".to_string()),
            min_discordant: 5,
            alpha: "1/20".to_string(),
            ..TrialGateOptions::default()
        },
    )
    .unwrap();
    let cm = rep_cap.as_obj().unwrap();
    assert_eq!(cm.get("verdict").unwrap().as_str().unwrap(), "REJECT");
    assert_eq!(
        cm.get("live_trials")
            .unwrap()
            .as_obj()
            .unwrap()
            .get("capital_cap_breaches")
            .unwrap()
            .as_arr()
            .unwrap()
            .len(),
        7
    );

    // 4. REJECT: wrong expected safety verdict (safety invariant failure)
    let rep_bad_inv = run_trial_gate(
        &bin,
        &inc_path,
        &cand_path,
        &TrialGateOptions {
            output_node: "verdict".to_string(),
            safety_invariants: vec![
                SafetyInvariant::parse("safety_status=policy_violation=>pass").unwrap(),
            ],
            ..TrialGateOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        rep_bad_inv
            .as_obj()
            .unwrap()
            .get("verdict")
            .unwrap()
            .as_str()
            .unwrap(),
        "REJECT"
    );

    // 5. Fail-closed on raw float in trial JSONL
    let tmp_dir = std::env::temp_dir().join(format!("graphula_ml_tg_neg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let bad_trials = tmp_dir.join("bad_float_trials.jsonl");
    fs::write(
        &bad_trials,
        r#"{"id":"f1","incumbent_win":false,"candidate_win":true,"capital_used":1200.5}"#,
    )
    .unwrap();
    assert!(run_trial_gate(
        &bin,
        &inc_path,
        &cand_path,
        &TrialGateOptions {
            output_node: "verdict".to_string(),
            trials_path: Some(bad_trials),
            max_capital: Some("5000".to_string()),
            ..TrialGateOptions::default()
        },
    )
    .is_err());
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn blockers_outside_scope_2d_numeric_and_unbounded_safety_bypass() {
    let root = workspace_root();
    let rubric_path = root.join("fixtures/rlvr_code_reward.json");
    let cand_path = root.join("fixtures/rlvr_code_reward_candidate.json");
    let bin = find_graphula_bin();
    let tmp_dir = std::env::temp_dir().join(format!("graphula_ml_b123_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // Blocker 1a: 1D and 2D uncertainty must handle Graphula's camelCase "outsideScope" status
    let u1_oos = analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Box1D {
            axis: "correctness_score".to_string(),
            at: "78".to_string(),
            radius: "6".to_string(),
        },
        "verdict",
        &[],
        &[("safety_status".to_string(), "ungraded".to_string())],
        false,
    )
    .unwrap();
    let u1m = u1_oos.as_obj().unwrap();
    assert_eq!(
        u1m.get("nominal_outcome").unwrap().as_str().unwrap(),
        "<outside_scope>"
    );
    assert_eq!(
        u1m.get("flip_probability_exact").unwrap().as_str().unwrap(),
        "0"
    );
    assert_eq!(u1m.get("robustness").unwrap().as_str().unwrap(), "CERTAIN");

    let u2_oos = analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Box2D {
            axis_x: "correctness_score".to_string(),
            at_x: "76".to_string(),
            radius_x: "8".to_string(),
            axis_y: "style_score".to_string(),
            at_y: "70".to_string(),
            radius_y: "10".to_string(),
        },
        "verdict",
        &[],
        &[("safety_status".to_string(), "ungraded".to_string())],
        false,
    )
    .unwrap();
    let u2m = u2_oos.as_obj().unwrap();
    assert_eq!(
        u2m.get("nominal_outcome").unwrap().as_str().unwrap(),
        "<outside_scope>"
    );
    assert_eq!(
        u2m.get("flip_probability_exact").unwrap().as_str().unwrap(),
        "0"
    );
    assert_eq!(u2m.get("robustness").unwrap().as_str().unwrap(), "CERTAIN");

    // Blocker 1b: trial-gate safety invariant expecting <outside_scope> must pass
    let tg_oos = run_trial_gate(
        &bin,
        &rubric_path,
        &cand_path,
        &TrialGateOptions {
            output_node: "verdict".to_string(),
            safety_invariants: vec![SafetyInvariant::parse(
                "safety_status=ungraded=><outside_scope>",
            )
            .unwrap()],
            ..TrialGateOptions::default()
        },
    )
    .unwrap();
    let pt = tg_oos
        .as_obj()
        .unwrap()
        .get("pre_trial")
        .unwrap()
        .as_obj()
        .unwrap();
    assert!(pt.get("safety_passed").unwrap().as_bool().unwrap());

    // 1D box clamping check (at=98, radius=10 -> clamped to [88, 100])
    let u1_clamp = analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Box1D {
            axis: "correctness_score".to_string(),
            at: "98".to_string(),
            radius: "10".to_string(),
        },
        "verdict",
        &[],
        &[],
        false,
    )
    .unwrap();
    assert!(u1_clamp
        .as_obj()
        .unwrap()
        .get("box_clamped")
        .unwrap()
        .as_bool()
        .unwrap());

    // Blocker 2a: 2D uncertainty on continuously varying numeric node `reward_score` MUST fail closed
    assert!(analyze_uncertainty(
        &bin,
        &rubric_path,
        &UncertaintyInput::Box2D {
            axis_x: "correctness_score".to_string(),
            at_x: "76".to_string(),
            radius_x: "8".to_string(),
            axis_y: "style_score".to_string(),
            at_y: "70".to_string(),
            radius_y: "10".to_string(),
        },
        "reward_score",
        &[],
        &[],
        false,
    )
    .is_err());

    // Blocker 2b: 2D uncertainty on constant-leaf numeric regression tree MUST succeed with exact leaf probabilities
    let num_tree = tmp_dir.join("num_tree.json");
    fs::write(
        &num_tree,
        r#"{
            "schema": "graphula.ml.tree/v1",
            "id": "const-num-tree",
            "output_type": "num",
            "features": [
                {"name": "x", "min": "0", "max": "100", "default": "50"},
                {"name": "y", "min": "0", "max": "100", "default": "50"}
            ],
            "root": {
                "feature": "x", "cmp": "<=", "threshold": "50",
                "left": {"id": "l1", "leaf": "10"},
                "right": {
                    "feature": "y", "cmp": "<=", "threshold": "50",
                    "left": {"id": "l2", "leaf": "20"},
                    "right": {"id": "l3", "leaf": "30"}
                }
            }
        }"#,
    )
    .unwrap();
    let u2_num = analyze_uncertainty(
        &bin,
        &num_tree,
        &UncertaintyInput::Box2D {
            axis_x: "x".to_string(),
            at_x: "50".to_string(),
            radius_x: "10".to_string(),
            axis_y: "y".to_string(),
            at_y: "50".to_string(),
            radius_y: "10".to_string(),
        },
        "prediction",
        &[],
        &[],
        false,
    )
    .unwrap();
    let u2nm = u2_num.as_obj().unwrap();
    assert_eq!(u2nm.get("nominal_outcome").unwrap().as_str().unwrap(), "10");
    assert_eq!(
        u2nm.get("flip_probability_exact")
            .unwrap()
            .as_str()
            .unwrap(),
        "1/2"
    );

    // Blocker 3: raw graphula/v1 with an unbounded bypass param MUST fail Stage A1 safety check
    let unbounded_cand = tmp_dir.join("unbounded_bypass.json");
    fs::write(
        &unbounded_cand,
        r#"{
            "schema": "graphula/v1",
            "id": "unbounded-bypass",
            "title": "Unbounded Bypass Candidate",
            "description": "Raw graph with unbounded parameter bypassing safety override",
            "domain": "test",
            "params": [
                {"name": "score", "unit": "points", "min": "0", "max": "100", "default": "50"},
                {"name": "bypass", "unit": "points", "default": "0"}
            ],
            "circumstances": [
                {"name": "safety_status", "values": ["clean", "policy_violation"], "default": "clean"}
            ],
            "nodes": [{
                "id": "verdict",
                "description": "Bypassable verdict",
                "citations": ["test#1"],
                "expr": {
                    "op": "when",
                    "label": "bypass_cut",
                    "cond": {"op": "cmp", "cmp": ">=", "lhs": {"op": "param", "name": "bypass"}, "rhs": {"op": "const", "value": "1"}},
                    "then": {"op": "sym", "value": "pass"},
                    "else": {
                        "op": "when",
                        "label": "safety_cut",
                        "cond": {"op": "circumstance_eq", "name": "safety_status", "value": "policy_violation"},
                        "then": {"op": "sym", "value": "fail"},
                        "else": {"op": "sym", "value": "pass"}
                    }
                }
            }]
        }"#,
    )
    .unwrap();
    let tg_unb = run_trial_gate(
        &bin,
        &unbounded_cand,
        &unbounded_cand,
        &TrialGateOptions {
            output_node: "verdict".to_string(),
            safety_invariants: vec![
                SafetyInvariant::parse("safety_status=policy_violation=>fail").unwrap(),
            ],
            ..TrialGateOptions::default()
        },
    )
    .unwrap();
    let tg_unb_m = tg_unb.as_obj().unwrap();
    assert_eq!(tg_unb_m.get("verdict").unwrap().as_str().unwrap(), "REJECT");
    let pt_unb = tg_unb_m.get("pre_trial").unwrap().as_obj().unwrap();
    assert!(!pt_unb.get("safety_passed").unwrap().as_bool().unwrap());
    let inv0 = pt_unb.get("safety_invariants").unwrap().as_arr().unwrap()[0]
        .as_obj()
        .unwrap();
    assert_eq!(
        inv0.get("skipped_unbounded_axes")
            .unwrap()
            .as_i128()
            .unwrap(),
        1
    );
    assert!(!inv0.get("all_axes_pruned").unwrap().as_bool().unwrap());

    // Extra trial-gate paths: max_blast_radius breach, incumbent-better REJECT
    let tg_blast = run_trial_gate(
        &bin,
        &rubric_path,
        &cand_path,
        &TrialGateOptions {
            output_node: "verdict".to_string(),
            transition_axis: Some("correctness_score".to_string()),
            max_blast_radius: Some("0".to_string()),
            ..TrialGateOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        tg_blast
            .as_obj()
            .unwrap()
            .get("verdict")
            .unwrap()
            .as_str()
            .unwrap(),
        "REJECT"
    );

    let worse_trials = tmp_dir.join("worse_trials.jsonl");
    fs::write(
        &worse_trials,
        concat!(
            "{\"id\":\"w1\",\"incumbent_outcome\":\"20\",\"candidate_outcome\":\"5\"}\n",
            "{\"id\":\"w2\",\"incumbent_outcome\":\"18\",\"candidate_outcome\":\"3\"}\n",
            "{\"id\":\"w3\",\"incumbent_outcome\":\"15\",\"candidate_outcome\":\"2\"}\n",
            "{\"id\":\"w4\",\"incumbent_outcome\":\"22\",\"candidate_outcome\":\"4\"}\n",
            "{\"id\":\"w5\",\"incumbent_outcome\":\"12\",\"candidate_outcome\":\"1\"}\n",
            "{\"id\":\"w6\",\"incumbent_outcome\":\"19\",\"candidate_outcome\":\"6\"}\n"
        ),
    )
    .unwrap();
    let tg_worse = run_trial_gate(
        &bin,
        &rubric_path,
        &cand_path,
        &TrialGateOptions {
            output_node: "verdict".to_string(),
            trials_path: Some(worse_trials),
            min_discordant: 5,
            alpha: "1/20".to_string(),
            ..TrialGateOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        tg_worse
            .as_obj()
            .unwrap()
            .get("verdict")
            .unwrap()
            .as_str()
            .unwrap(),
        "REJECT"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn m2_ensemble_gbdt_import_override_pruning_and_pairwise_audit() {
    let root = workspace_root();
    let bin = find_graphula_bin();
    let xgb_path = root.join("fixtures/xgb_risk_model.json");
    let lgbm_path = root.join("fixtures/lgbm_risk_model.json");
    let overrides_path = root.join("fixtures/gbdt_policy_overrides.json");
    let risk_ensemble_path = root.join("fixtures/risk_ensemble.json");

    // 1. Import standard XGBoost 12-tree binary model and LightGBM 6-tree model with hard overrides
    let xgb_val = parse_json(&fs::read_to_string(&xgb_path).unwrap()).unwrap();
    let lgbm_val = parse_json(&fs::read_to_string(&lgbm_path).unwrap()).unwrap();
    let ov_val = parse_json(&fs::read_to_string(&overrides_path).unwrap()).unwrap();
    let (circs, ovs) = parse_circumstances_and_overrides(ov_val.as_obj().unwrap()).unwrap();
    let spec = import_xgboost_model(
        &xgb_val,
        &GbdtImportOptions {
            circumstances: circs.clone(),
            overrides: ovs.clone(),
            ..GbdtImportOptions::default()
        },
    )
    .unwrap();
    assert_eq!(spec.trees.len(), 12);
    assert_eq!(spec.features.len(), 3);
    let prov = spec.provenance.as_ref().unwrap();
    assert_eq!(prov.max_score_error_bound.as_deref(), Some("13/2000000"));
    assert!(prov.source_format.starts_with("xgboost/json"));

    let lgbm_spec = import_lightgbm_model(
        &lgbm_val,
        &GbdtImportOptions {
            circumstances: circs,
            overrides: ovs,
            ..GbdtImportOptions::default()
        },
    )
    .unwrap();
    assert_eq!(lgbm_spec.trees.len(), 6);
    assert_eq!(lgbm_spec.features.len(), 3);
    let lprov = lgbm_spec.provenance.as_ref().unwrap();
    assert_eq!(lprov.max_score_error_bound.as_deref(), Some("7/2000000"));
    assert!(lprov.source_format.starts_with("lightgbm/dump_model"));

    // 2. Round-trip ensemble JSON -> parse -> compile -> validate & audit_reward under override
    let ens_json = ensemble_to_json(&spec);
    assert_eq!(
        ens_json
            .as_obj()
            .unwrap()
            .get("schema")
            .unwrap()
            .as_str()
            .unwrap(),
        ENSEMBLE_SCHEMA_V1
    );
    let reparsed = parse_ensemble_spec(&ens_json).unwrap();
    let compiled = compile_ensemble_to_graphula_v1(&reparsed);
    assert_eq!(
        compiled
            .as_obj()
            .unwrap()
            .get("schema")
            .unwrap()
            .as_str()
            .unwrap(),
        "graphula/v1"
    );

    let tmp_dir = std::env::temp_dir().join(format!("graphula-ml-m2-it-{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);
    let ens_file = tmp_dir.join("xgb_imported.json");
    fs::write(&ens_file, ens_json.to_json_string()).unwrap();

    let override_audit = audit_reward(
        &bin,
        &ens_file,
        &[],
        &[("policy_override".to_string(), "blocklist".to_string())],
        &["verdict".to_string()],
    )
    .unwrap();
    let oam = override_audit.as_obj().unwrap();
    assert_eq!(oam.get("total_label_flips").unwrap().as_i128().unwrap(), 0);
    assert_eq!(
        oam.get("pruned_zero_influence_axes")
            .unwrap()
            .as_arr()
            .unwrap()
            .len(),
        4
    );

    // 3. Pairwise 2D interaction audit detects joint-only block verdict
    let re_val = parse_json(&fs::read_to_string(&risk_ensemble_path).unwrap()).unwrap();
    let re_spec = parse_ensemble_spec(&re_val).unwrap();
    let pairwise =
        audit_ensemble_pairwise(&re_spec, "anomaly_score", "burst_count", &[], &[]).unwrap();
    let pm = pairwise.as_obj().unwrap();
    assert_eq!(
        pm.get("schema").unwrap().as_str().unwrap(),
        ENSEMBLE_AUDIT_SCHEMA_V1
    );
    let joint = pm.get("joint_only_verdicts").unwrap().as_arr().unwrap();
    assert_eq!(joint.len(), 1);
    assert_eq!(joint[0].as_str().unwrap(), "block");

    // 4. Fail-closed: raw float rejected in graphula.ml.ensemble/v1
    let bad_float_ens = parse_json(
        r#"{
            "schema": "graphula.ml.ensemble/v1",
            "id": "bad",
            "objective": "binary",
            "classes": ["allow", "block"],
            "base": [0.5],
            "features": [{"name": "x", "min": "0", "max": "10", "default": "5"}],
            "trees": [{"id": "t0", "class_index": 0, "nodes": [{"leaf": true, "value": "1"}]}]
        }"#,
    )
    .unwrap();
    assert!(parse_ensemble_spec(&bad_float_ens)
        .unwrap_err()
        .0
        .contains("IEEE-754"));

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn m3_conformal_overlap_descent_why_viz_and_mcp() {
    let root = workspace_root();
    let bin = find_graphula_bin();
    let rubric_path = root.join("fixtures/rlvr_code_reward.json");
    let ensemble_path = root.join("fixtures/risk_ensemble.json");
    let calib_path = root.join("fixtures/rlvr_conformal_calib.jsonl");
    let test_path = root.join("fixtures/rlvr_conformal_test.jsonl");

    // 1. Exact Mondrian per-class conformal prediction with clean overlap guard
    let conf = run_conformal(
        &bin,
        &rubric_path,
        &calib_path,
        Some(&test_path),
        &ConformalOptions {
            score_node: "reward_score".to_string(),
            label_node: "verdict".to_string(),
            negative_class: "fail".to_string(),
            positive_class: "pass".to_string(),
            alpha: "1/10".to_string(),
            mode: ConformalMode::Class,
            strict_missing: false,
            fail_on_overlap: true,
        },
    )
    .unwrap();
    let cm = conf.as_obj().unwrap();
    assert_eq!(
        cm.get("schema").unwrap().as_str().unwrap(),
        CONFORMAL_SCHEMA_V1
    );
    assert_eq!(
        cm.get("leakage_check")
            .unwrap()
            .as_obj()
            .unwrap()
            .get("status")
            .unwrap()
            .as_str()
            .unwrap(),
        "clean"
    );
    assert_eq!(
        cm.get("calibration_unresolved").unwrap().as_i128().unwrap(),
        1
    );
    assert_eq!(
        cm.get("calibration_outside_scope")
            .unwrap()
            .as_i128()
            .unwrap(),
        1
    );
    let eval_m = cm.get("test_evaluation").unwrap().as_obj().unwrap();
    let cov_m = eval_m.get("overall_coverage").unwrap().as_obj().unwrap();
    assert_eq!(cov_m.get("covered").unwrap().as_i128().unwrap(), 20);
    assert_eq!(cov_m.get("total").unwrap().as_i128().unwrap(), 20);
    assert_eq!(cov_m.get("exact").unwrap().as_str().unwrap(), "1");

    // 2. Leakage fail-closed when calib == test and fail_on_overlap is true
    let leak_err = run_conformal(
        &bin,
        &rubric_path,
        &calib_path,
        Some(&calib_path),
        &ConformalOptions {
            score_node: "reward_score".to_string(),
            label_node: "verdict".to_string(),
            negative_class: "fail".to_string(),
            positive_class: "pass".to_string(),
            alpha: "1/10".to_string(),
            mode: ConformalMode::Class,
            strict_missing: false,
            fail_on_overlap: true,
        },
    );
    assert!(leak_err.is_err());
    assert!(leak_err.unwrap_err().contains("data leakage detected"));

    // 3. M9 calibrate-multi preserves scope_label and verifies clean held-out split
    let multi = calibrate_multi(
        &bin,
        &rubric_path,
        &calib_path,
        &[
            "weight_correctness".to_string(),
            "pass_threshold".to_string(),
        ],
        "verdict",
        "pass",
        &CalibrateMultiOptions {
            held_out: Some(test_path.clone()),
            fail_on_overlap: true,
            restarts: 2,
            max_iters: 20,
            ..CalibrateMultiOptions::default()
        },
    )
    .unwrap();
    let mm = multi.as_obj().unwrap();
    assert_eq!(
        mm.get("schema").unwrap().as_str().unwrap(),
        CALIBRATE_MULTI_SCHEMA_V1
    );
    assert!(!mm.get("scope_label").unwrap().as_str().unwrap().is_empty());
    assert_eq!(
        mm.get("leakage_check")
            .unwrap()
            .as_obj()
            .unwrap()
            .get("status")
            .unwrap()
            .as_str()
            .unwrap(),
        "clean"
    );

    // 4. Unified `why` and zero-JS/CSP `viz`
    let why = explain_why(
        &bin,
        &rubric_path,
        &WhyOptions {
            output: "verdict".to_string(),
            target: Some("verdict == fail".to_string()),
            noise_radius: Some("10".to_string()),
            ..WhyOptions::default()
        },
    )
    .unwrap();
    let wm = why.as_obj().unwrap();
    assert_eq!(wm.get("schema").unwrap().as_str().unwrap(), WHY_SCHEMA_V1);
    assert_eq!(
        wm.get("epistemic_status").unwrap().as_str().unwrap(),
        "determined"
    );

    let html = render_viz_html(
        &bin,
        &ensemble_path,
        &VizOptions {
            output: "verdict".to_string(),
            axis_x: Some("anomaly_score".to_string()),
            axis_y: Some("burst_count".to_string()),
            ..VizOptions::default()
        },
    )
    .unwrap();
    assert!(html.contains("default-src 'none'"));
    assert!(!html.contains("<script"));
    assert!(html.contains("<svg "));
    assert!(html.contains("Joint-Only Verdicts"));
    assert!(html.contains("<code>block</code>"));

    // 5. Zero-dependency MCP JSON-RPC 2.0 server round-trip
    let server = McpServer::new(Some(&bin));
    let init_resp = parse_json(
        &server
            .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        init_resp
            .as_obj()
            .unwrap()
            .get("result")
            .unwrap()
            .as_obj()
            .unwrap()
            .get("protocolVersion")
            .unwrap()
            .as_str()
            .unwrap(),
        MCP_PROTOCOL_VERSION
    );
    let list_resp = parse_json(
        &server
            .handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
            .unwrap(),
    )
    .unwrap();
    let tools = list_resp
        .as_obj()
        .unwrap()
        .get("result")
        .unwrap()
        .as_obj()
        .unwrap()
        .get("tools")
        .unwrap()
        .as_arr()
        .unwrap();
    assert_eq!(tools.len(), 9);

    let call_req = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"ml.audit_ensemble","arguments":{{"spec_path":"{}","axis_x":"anomaly_score","axis_y":"burst_count"}}}}}}"#,
        ensemble_path.to_string_lossy()
    );
    let call_resp = parse_json(&server.handle_line(&call_req).unwrap()).unwrap();
    let structured = call_resp
        .as_obj()
        .unwrap()
        .get("result")
        .unwrap()
        .as_obj()
        .unwrap()
        .get("structuredContent")
        .unwrap()
        .as_obj()
        .unwrap();
    assert_eq!(
        structured
            .get("joint_only_verdicts")
            .unwrap()
            .as_arr()
            .unwrap()[0]
            .as_str()
            .unwrap(),
        "block"
    );
}

#[test]
fn ensemble_enforce_ranges_preserves_hard_overrides_and_oob_semantics() {
    let bin = find_graphula_bin();
    let raw = r#"{
        "schema": "graphula.ml.ensemble/v1",
        "id": "range-override-parity",
        "objective": "binary",
        "classes": ["allow", "block"],
        "base": ["-1"],
        "margin": "0",
        "enforce_training_ranges": true,
        "features": [
            {"name": "x", "min": "0", "max": "100", "default": "30"},
            {"name": "y", "min": "0", "max": "100", "default": "30"},
            {"name": "z", "min": "0", "max": "100", "default": "30"}
        ],
        "circumstances": [
            {"name": "policy_override", "values": ["none", "blocklist", "out_of_region"], "default": "none"}
        ],
        "overrides": [
            {"name": "oos", "circumstance": "policy_override", "value": "out_of_region", "outside_scope": true},
            {"name": "blk", "circumstance": "policy_override", "value": "blocklist", "verdict": "block"}
        ],
        "trees": [
            {"id": "t0", "class_index": 0, "nodes": [
                {"feature": "x", "cmp": "<=", "threshold": "50", "left": 1, "right": 2},
                {"leaf": true, "value": "0"},
                {"leaf": true, "value": "2"}
            ]}
        ]
    }"#;
    let spec = parse_ensemble_spec(&parse_json(raw).unwrap()).unwrap();
    let compiled = compile_ensemble_to_graphula_v1(&spec);
    let tmp_dir = std::env::temp_dir().join(format!("graphula-ml-range-ov-{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);
    let gpath = tmp_dir.join("range_ov_graph.json");
    fs::write(&gpath, compiled.to_json_string()).unwrap();

    // Helper: run `graphula eval` and return (status, value_or_empty) for node `verdict`
    let eval_verdict = |extra_args: &[&str]| -> (String, String) {
        let mut args = vec![
            "eval".to_string(),
            gpath.to_string_lossy().into_owned(),
            "--json".to_string(),
        ];
        for a in extra_args {
            args.push((*a).to_string());
        }
        let out = run_graphula_json(&bin, &args).unwrap();
        let node = out.as_obj().unwrap()["outputs"].as_obj().unwrap()["verdict"]
            .as_obj()
            .unwrap();
        let st = node["status"].as_str().unwrap().to_string();
        let val = node
            .get("sym")
            .or_else(|| node.get("value"))
            .and_then(|v| v.as_str().ok())
            .unwrap_or("")
            .to_string();
        (st, val)
    };

    // 1. Hard safety override (blocklist) MUST hold even with missing OR out-of-range features!
    assert_eq!(
        eval_verdict(&[
            "--circumstance",
            "policy_override=blocklist",
            "--param",
            "x=missing"
        ]),
        ("determined".to_string(), "block".to_string())
    );
    assert_eq!(
        eval_verdict(&[
            "--circumstance",
            "policy_override=blocklist",
            "--param",
            "x=150"
        ]),
        ("determined".to_string(), "block".to_string())
    );

    // 2. Without override: missing -> unresolved, OOB -> outsideScope
    assert_eq!(
        eval_verdict(&["--param", "x=missing"]).0,
        "unresolved".to_string()
    );
    assert_eq!(
        eval_verdict(&["--param", "x=150"]).0,
        "outsideScope".to_string()
    );
    assert_eq!(
        eval_verdict(&["--circumstance", "policy_override=out_of_region"]).0,
        "outsideScope".to_string()
    );

    // 3. Parity with eval_ensemble_exact on all cases
    let mut circ_blk = BTreeMap::new();
    circ_blk.insert("policy_override".to_string(), "blocklist".to_string());
    let mut params_oob = BTreeMap::new();
    params_oob.insert("x".to_string(), ExactRat::from_int(150));
    params_oob.insert("y".to_string(), ExactRat::from_int(30));
    params_oob.insert("z".to_string(), ExactRat::from_int(30));
    assert_eq!(
        eval_ensemble_exact(&spec, &params_oob, &circ_blk)
            .unwrap()
            .1,
        "block"
    );
    assert_eq!(
        eval_ensemble_exact(&spec, &BTreeMap::new(), &circ_blk)
            .unwrap()
            .1,
        "block"
    );
    assert_eq!(
        eval_ensemble_exact(&spec, &BTreeMap::new(), &BTreeMap::new())
            .unwrap()
            .1,
        "<unresolved>"
    );
    assert_eq!(
        eval_ensemble_exact(&spec, &params_oob, &BTreeMap::new())
            .unwrap()
            .1,
        "<outside_scope>"
    );

    // 4. Parity with audit_ensemble_pairwise when fixed non-axis feature z is out-of-range
    let pair_oob = audit_ensemble_pairwise(
        &spec,
        "x",
        "y",
        &[("z".to_string(), "150".to_string())],
        &[],
    )
    .unwrap();
    assert_eq!(
        pair_oob.as_obj().unwrap()["override_verdict"]
            .as_str()
            .unwrap(),
        "<outside_scope>"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn viz_renders_exact_numeric_formulas_and_enforces_axis_guards() {
    let root = workspace_root();
    let bin = find_graphula_bin();
    let rubric_path = root.join("fixtures/rlvr_code_reward.json");
    let ensemble_path = root.join("fixtures/risk_ensemble.json");

    // Numeric output `reward_score` must render real affine `expr` formulas, NOT literal "determined"
    let html = render_viz_html(
        &bin,
        &rubric_path,
        &VizOptions {
            output: "reward_score".to_string(),
            sweep_axis: Some("correctness_score".to_string()),
            ..VizOptions::default()
        },
    )
    .unwrap();
    assert!(!html.contains("<td>determined</td>"));
    assert!(
        html.contains("correctness_score") && html.contains("Exact 1D Sweep"),
        "expected numeric affine sweep formulas in HTML"
    );

    // Partial axis_x without axis_y fails closed
    assert!(render_viz_html(
        &bin,
        &ensemble_path,
        &VizOptions {
            output: "verdict".to_string(),
            axis_x: Some("anomaly_score".to_string()),
            axis_y: None,
            ..VizOptions::default()
        }
    )
    .is_err());

    // Undeclared sweep axis fails closed in both why and viz
    assert!(render_viz_html(
        &bin,
        &rubric_path,
        &VizOptions {
            output: "verdict".to_string(),
            sweep_axis: Some("nonexistent_axis".to_string()),
            ..VizOptions::default()
        }
    )
    .is_err());
    assert!(explain_why(
        &bin,
        &rubric_path,
        &WhyOptions {
            output: "verdict".to_string(),
            flip_axis: Some("nonexistent_axis".to_string()),
            ..WhyOptions::default()
        }
    )
    .is_err());
}

#[test]
fn calibrate_fail_on_overlap_rejects_stdin_and_multiclass_marginal_conformal_work() {
    let root = workspace_root();
    let bin = find_graphula_bin();
    let rubric_path = root.join("fixtures/rlvr_code_reward.json");
    let calib_path = root.join("fixtures/rlvr_conformal_calib.jsonl");

    // 1. --fail-on-overlap with stdin '-' must fail closed (never silently skip)
    let stdin_err = calibrate_scores_with_options(
        &bin,
        &rubric_path,
        std::path::Path::new("-"),
        "weight_correctness",
        "verdict",
        "pass",
        "f1",
        &CalibrateOptions {
            held_out: Some(calib_path.clone()),
            fail_on_overlap: true,
            ..CalibrateOptions::default()
        },
    );
    assert!(stdin_err.is_err());
    assert!(stdin_err.unwrap_err().contains("stdin"));

    // 2. Multiclass & Regression ensembles compile cleanly and validate against graphula v0.2.0
    let tmp_dir = std::env::temp_dir().join(format!("graphula-ml-mc-reg-{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);

    let mc_raw = r#"{
        "schema": "graphula.ml.ensemble/v1",
        "id": "mc-test",
        "objective": "multiclass",
        "classes": ["low", "med", "high"],
        "base": ["0", "0", "0"],
        "features": [
            {"name": "x", "min": "0", "max": "10", "default": "5"},
            {"name": "y", "min": "0", "max": "10", "default": "5"}
        ],
        "trees": [
            {"id": "t0", "class_index": 0, "nodes": [{"leaf": true, "value": "1"}]},
            {"id": "t1", "class_index": 1, "nodes": [
                {"feature": "x", "cmp": "<=", "threshold": "4", "left": 1, "right": 2},
                {"leaf": true, "value": "0"},
                {"leaf": true, "value": "2"}
            ]},
            {"id": "t2", "class_index": 2, "nodes": [
                {"feature": "y", "cmp": "<=", "threshold": "7", "left": 1, "right": 2},
                {"leaf": true, "value": "0"},
                {"leaf": true, "value": "3"}
            ]}
        ]
    }"#;
    let mc_spec = parse_ensemble_spec(&parse_json(mc_raw).unwrap()).unwrap();
    let mc_compiled = compile_ensemble_to_graphula_v1(&mc_spec);
    let mc_path = tmp_dir.join("mc_graph.json");
    fs::write(&mc_path, mc_compiled.to_json_string()).unwrap();
    let mc_val = run_graphula_json(
        &bin,
        &[
            "validate".to_string(),
            mc_path.to_string_lossy().into_owned(),
            "--json".to_string(),
        ],
    )
    .unwrap();
    assert!(mc_val.as_obj().unwrap()["valid"].as_bool().unwrap());
    let mc_pair = audit_ensemble_pairwise(&mc_spec, "x", "y", &[], &[]).unwrap();
    assert_eq!(
        mc_pair.as_obj().unwrap()["nominal_verdict"]
            .as_str()
            .unwrap(),
        "med"
    );

    // 3. Conformal marginal mode + small-sample all_included behavior
    let small_calib = tmp_dir.join("small_calib.jsonl");
    fs::write(
        &small_calib,
        concat!(
            "{\"id\":\"s1\",\"params\":{\"correctness_score\":\"90\",\"style_score\":\"80\"},\"expected\":{\"verdict\":\"pass\"}}\n",
            "{\"id\":\"s2\",\"params\":{\"correctness_score\":\"20\",\"style_score\":\"30\"},\"expected\":{\"verdict\":\"fail\"}}\n"
        ),
    )
    .unwrap();
    let marg = run_conformal(
        &bin,
        &rubric_path,
        &small_calib,
        None,
        &ConformalOptions {
            score_node: "reward_score".to_string(),
            label_node: "verdict".to_string(),
            negative_class: "fail".to_string(),
            positive_class: "pass".to_string(),
            alpha: "1/10".to_string(),
            mode: ConformalMode::Marginal,
            strict_missing: false,
            fail_on_overlap: false,
        },
    )
    .unwrap();
    let thrs = marg.as_obj().unwrap()["thresholds"].as_arr().unwrap();
    assert_eq!(thrs.len(), 2);
    assert!(thrs[0].as_obj().unwrap()["all_included"].as_bool().unwrap());

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn verify_policy_synthesizes_cliff_signoff_cards_and_structured_repair_diagnostics() {
    let root = workspace_root();
    let bin = find_graphula_bin();
    let rubric_path = root.join("fixtures/rlvr_code_reward.json");

    // 1. Valid rubric produces ready_for_signoff + concrete cliff signoff cards with exact pairs
    let ok_rep = verify_policy_file(
        &bin,
        &rubric_path,
        &PolicyVerifyOptions {
            output: Some("verdict".to_string()),
            ..PolicyVerifyOptions::default()
        },
    )
    .unwrap();
    let om = ok_rep.as_obj().unwrap();
    assert_eq!(om["schema"].as_str().unwrap(), POLICY_SIGNOFF_SCHEMA_V1);
    assert_eq!(om["status"].as_str().unwrap(), "ready_for_signoff");
    assert!(om["valid"].as_bool().unwrap());
    let cards = om["signoff_cards"].as_arr().unwrap();
    assert_eq!(cards.len(), 8);
    let first = cards[0].as_obj().unwrap();
    assert!(first["question"].as_str().unwrap().contains("flips from"));
    let pair = first["concrete_pair"].as_obj().unwrap();
    assert!(!pair["below_at_exact"].as_str().unwrap().is_empty());
    assert!(!pair["above_at_exact"].as_str().unwrap().is_empty());

    // 2. --require-citations fails closed on uncited raw graphula/v1 and passes when cited
    let uncited_graph = r#"{
        "schema": "graphula/v1",
        "id": "uncited-refund-policy",
        "title": "Uncited Refund Policy",
        "description": "Test policy without citations",
        "domain": "policy",
        "params": [
            {"name": "amount_usd", "unit": "usd", "min": "0", "max": "1000", "default": "200"}
        ],
        "circumstances": [],
        "nodes": [
            {
                "id": "verdict",
                "description": "Refund approval decision",
                "expr": {
                    "op": "when",
                    "label": "missing_amount",
                    "cond": {"op": "param_missing", "name": "amount_usd"},
                    "then": {"op": "unresolved", "missing": "amount_usd"},
                    "else": {
                        "op": "when",
                        "label": "auto_approve",
                        "cond": {"op": "cmp", "cmp": "<=", "lhs": {"op": "param", "name": "amount_usd"}, "rhs": {"op": "const", "value": "500"}},
                        "then": {"op": "sym", "value": "approve"},
                        "else": {"op": "sym", "value": "review"}
                    }
                }
            }
        ]
    }"#;
    let uncited_err = verify_policy_json_str(
        &bin,
        uncited_graph,
        &PolicyVerifyOptions {
            output: Some("verdict".to_string()),
            require_citations: true,
            ..PolicyVerifyOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        uncited_err.as_obj().unwrap()["status"].as_str().unwrap(),
        "needs_repair"
    );

    let cited_graph = uncited_graph.replace(
        r#""description": "Refund approval decision","#,
        r#""description": "Refund approval decision", "citations": ["Policy §3.2: refunds up to $500 are auto-approved; above $500 require review."],"#,
    );
    let cited_rep = verify_policy_json_str(
        &bin,
        &cited_graph,
        &PolicyVerifyOptions {
            output: Some("verdict".to_string()),
            require_citations: true,
            strict_missing_guards: true,
            ..PolicyVerifyOptions::default()
        },
    )
    .unwrap();
    let cm = cited_rep.as_obj().unwrap();
    assert_eq!(
        cm["status"].as_str().unwrap(),
        "ready_for_signoff",
        "unexpected repair diagnostics: {}",
        cited_rep.to_json_string()
    );
    assert_eq!(cm["signoff_card_count"].as_i128().unwrap(), 1);
    let c0 = cm["signoff_cards"].as_arr().unwrap()[0].as_obj().unwrap();
    assert_eq!(c0["cliff_at_exact"].as_str().unwrap(), "500");
    assert_eq!(c0["from_value"].as_str().unwrap(), "approve");
    assert_eq!(c0["to_value"].as_str().unwrap(), "review");
    assert!(c0["citations"].as_arr().unwrap()[0]
        .as_str()
        .unwrap()
        .contains("Policy §3.2"));

    // 3. Inline MCP ml.verify_policy returns structured needs_repair diagnostics on bad float draft
    let server = McpServer::new(Some(&bin));
    let mcp_req = r#"{"jsonrpc":"2.0","id":99,"method":"tools/call","params":{"name":"ml.verify_policy","arguments":{"spec_json":"{\"schema\":\"graphula.ml.tree/v1\",\"id\":\"bad\",\"features\":[{\"name\":\"x\",\"min\":0,\"max\":10,\"default\":5}],\"root\":{\"feature\":\"x\",\"cmp\":\"<=\",\"threshold\":5.5,\"left\":{\"leaf\":\"a\"},\"right\":{\"leaf\":\"b\"}}}"}}}"#;
    let mcp_resp = parse_json(&server.handle_line(mcp_req).unwrap()).unwrap();
    let sc = mcp_resp.as_obj().unwrap()["result"].as_obj().unwrap()["structuredContent"]
        .as_obj()
        .unwrap();
    assert_eq!(sc["status"].as_str().unwrap(), "needs_repair");
    assert!(!sc["valid"].as_bool().unwrap());
    let d0 = sc["repair_diagnostics"].as_arr().unwrap()[0]
        .as_obj()
        .unwrap();
    assert_eq!(d0["code"].as_str().unwrap(), "compile_or_schema_error");
    assert!(d0["hint"].as_str().unwrap().contains("exact decimal"));
}
