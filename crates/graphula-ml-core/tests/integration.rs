use std::fs;
use std::path::PathBuf;

use graphula_ml_core::driver::{
    audit_reward, calibrate_scores, mine_boundary, resolve_graphula_bin, write_exclusive_temp_with,
    AUDIT_SCHEMA_V1, BOUNDARY_SCHEMA_V1, CALIBRATE_SCHEMA_V1,
};
use graphula_ml_core::json::{parse_json, validate_exact_scalar, JsonValue, MAX_JSON_DEPTH};
use graphula_ml_core::rubric::{compile_rubric_to_graphula_v1, parse_rubric_spec};
use graphula_ml_core::tree::{compile_tree_to_graphula_v1, parse_tree_spec, MAX_TREE_DEPTH};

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
