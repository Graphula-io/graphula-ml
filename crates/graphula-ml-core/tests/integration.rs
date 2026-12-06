use std::path::PathBuf;

use graphula_ml_core::driver::{
    audit_reward, calibrate_scores, mine_boundary, resolve_graphula_bin, AUDIT_SCHEMA_V1,
    BOUNDARY_SCHEMA_V1, CALIBRATE_SCHEMA_V1,
};
use graphula_ml_core::json::{parse_json, validate_exact_scalar};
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
fn scalar_validator_rejects_malformed_and_scientific_inputs() {
    for valid in ["0", "-42", "3/4", "-15/8", "12.5", "+7.25"] {
        assert!(
            validate_exact_scalar(valid).is_ok(),
            "expected valid scalar '{}'",
            valid
        );
    }
    for invalid in [
        "", "   ", "1/0", "1/-2", "1/2/3", "1e5", ".5", "1.", "NaN", "abc",
    ] {
        assert!(
            validate_exact_scalar(invalid).is_err(),
            "expected invalid scalar '{}'",
            invalid
        );
    }
}

#[test]
fn tree_compiler_fail_closed_negative_cases() {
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

    // 2. Undeclared feature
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

    // 3. Duplicate leaf id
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

    // 4. Invalid comparator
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

    // 5. Depth > MAX_TREE_DEPTH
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
fn rubric_compiler_fail_closed_negative_cases() {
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

    // 2. Empty signals
    let empty_sig = parse_json(
        r#"{
            "schema": "graphula.ml.rubric/v1",
            "id": "empty-sig",
            "signals": [],
            "tunables": [{"name":"t","min":"0","max":"100","default":"50"}],
            "verdict_cuts": [{"name":"p","threshold_param":"t","verdict":"pass"}]
        }"#,
    )
    .unwrap();
    assert!(parse_rubric_spec(&empty_sig)
        .unwrap_err()
        .0
        .contains("must not be empty"));

    // 3. Unknown override circumstance
    let bad_ov = parse_json(
        r#"{
            "schema": "graphula.ml.rubric/v1",
            "id": "bad-ov",
            "signals": [{"name":"s","min":"0","max":"100","default":"50"}],
            "tunables": [{"name":"t","min":"0","max":"100","default":"50"}],
            "circumstances": [{"name":"safety","values":["clean","blocked"],"default":"clean"}],
            "overrides": [{"name":"o1","circumstance":"safety","value":"typo","verdict":"fail"}],
            "verdict_cuts": [{"name":"p","threshold_param":"t","verdict":"pass"}]
        }"#,
    )
    .unwrap();
    assert!(parse_rubric_spec(&bad_ov)
        .unwrap_err()
        .0
        .contains("unknown circumstance"));

    // 4. Duplicate cliff id
    let dup_cliff = parse_json(
        r#"{
            "schema": "graphula.ml.rubric/v1",
            "id": "dup-cliff",
            "signals": [{"name":"s","min":"0","max":"100","default":"50"}],
            "tunables": [{"name":"t","min":"0","max":"100","default":"50"}],
            "cliffs": [
                {"id":"c1","signal":"s","cmp":">=","threshold":"50","delta":"10"},
                {"id":"c1","signal":"s","cmp":">=","threshold":"80","delta":"5"}
            ],
            "verdict_cuts": [{"name":"p","threshold_param":"t","verdict":"pass"}]
        }"#,
    )
    .unwrap();
    assert!(parse_rubric_spec(&dup_cliff)
        .unwrap_err()
        .0
        .contains("duplicate cliff id"));
}

#[test]
fn fixtures_compile_and_run_end_to_end_against_graphula() {
    let root = workspace_root();
    let rubric_path = root.join("fixtures/rlvr_code_reward.json");
    let tree_path = root.join("fixtures/risk_decision_tree.json");
    let rlvr_rows = root.join("fixtures/rlvr_scores_labeled.jsonl");
    let tree_rows = root.join("fixtures/tree_eval_rows.jsonl");

    // Verify compilers emit canonical graphula/v1
    let r_spec =
        parse_rubric_spec(&parse_json(&std::fs::read_to_string(&rubric_path).unwrap()).unwrap())
            .unwrap();
    let r_graph = compile_rubric_to_graphula_v1(&r_spec);
    assert_eq!(
        r_graph
            .as_obj()
            .unwrap()
            .get("schema")
            .unwrap()
            .as_str()
            .unwrap(),
        "graphula/v1"
    );

    let t_spec =
        parse_tree_spec(&parse_json(&std::fs::read_to_string(&tree_path).unwrap()).unwrap())
            .unwrap();
    let t_graph = compile_tree_to_graphula_v1(&t_spec);
    assert_eq!(
        t_graph
            .as_obj()
            .unwrap()
            .get("schema")
            .unwrap()
            .as_str()
            .unwrap(),
        "graphula/v1"
    );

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
