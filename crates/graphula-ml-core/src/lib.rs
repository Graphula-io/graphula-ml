pub mod conformal;
pub mod driver;
pub mod ensemble;
pub mod exact;
pub mod json;
pub mod mcp;
pub mod overlap;
pub mod policy_verify;
pub mod report;
pub mod rubric;
pub mod tree;
pub mod trial_gate;
pub mod uncertainty;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::json::parse_json;
    use super::rubric::{compile_rubric_to_graphula_v1, parse_rubric_spec};
    use super::tree::{compile_tree_to_graphula_v1, parse_tree_spec};

    #[test]
    fn tree_compiler_rejects_raw_float_and_emits_valid_graphula_v1() {
        let bad = r#"{"schema":"graphula.ml.tree/v1","id":"bad","features":[{"name":"x","min":0,"max":100,"default":50}],"root":{"feature":"x","cmp":"<=","threshold":12.5,"left":{"leaf":"a"},"right":{"leaf":"b"}}}"#;
        let v = parse_json(bad).unwrap();
        let err = parse_tree_spec(&v).unwrap_err();
        assert!(err.0.contains("raw IEEE-754 float"), "got: {}", err.0);

        let good = r#"{"schema":"graphula.ml.tree/v1","id":"ok","features":[{"name":"x","min":"0","max":"100","default":"50"}],"root":{"feature":"x","cmp":"<=","threshold":"12.5","left":{"id":"l1","leaf":"low"},"right":{"id":"l2","leaf":"high"}}}"#;
        let vg = parse_json(good).unwrap();
        let spec = parse_tree_spec(&vg).unwrap();
        let compiled = compile_tree_to_graphula_v1(&spec);
        let cm = compiled.as_obj().unwrap();
        assert_eq!(cm.get("schema").unwrap().as_str().unwrap(), "graphula/v1");
        assert_eq!(cm.get("nodes").unwrap().as_arr().unwrap().len(), 2);
    }

    #[test]
    fn rubric_compiler_emits_cliffs_and_overrides() {
        let raw = r#"{
            "schema":"graphula.ml.rubric/v1",
            "id":"test-rubric",
            "signals":[{"name":"a","min":"0","max":"100","default":"50"},{"name":"b","min":"0","max":"100","default":"50"}],
            "tunables":[{"name":"w","min":"0","max":"100","default":"50"},{"name":"cut","min":"0","max":"100","default":"60"}],
            "circumstances":[{"name":"safety","values":["clean","blocked","ungraded"],"default":"clean"}],
            "blend":{"weight_param":"w","signal_a":"a","signal_b":"b","scale":"1"},
            "cliffs":[{"id":"bonus_80","signal":"a","cmp":">=","threshold":"80","delta":"10","description":"step bonus"}],
            "overrides":[
                {"name":"ungraded_oos","circumstance":"safety","value":"ungraded","outside_scope":true},
                {"name":"blocked_fail","circumstance":"safety","value":"blocked","verdict":"fail"}
            ],
            "verdict_cuts":[{"name":"pass_cut","threshold_param":"cut","verdict":"pass"}],
            "default_verdict":"fail"
        }"#;
        let v = parse_json(raw).unwrap();
        let spec = parse_rubric_spec(&v).unwrap();
        let compiled = compile_rubric_to_graphula_v1(&spec);
        let cm = compiled.as_obj().unwrap();
        assert_eq!(cm.get("schema").unwrap().as_str().unwrap(), "graphula/v1");
        assert_eq!(cm.get("nodes").unwrap().as_arr().unwrap().len(), 4);
    }
}
