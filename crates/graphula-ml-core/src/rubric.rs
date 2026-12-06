//! RLVR / LLM-as-a-Judge / Classifier scoring rubric compiler
//! (`graphula.ml.rubric/v1` -> `graphula/v1`).
//! Compiles weighted model signals, discontinuous bonus/penalty reward cliffs,
//! hard safety overrides, and pass/review/fail cutoffs into exact `graphula/v1` graphs.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::json::{compare_exact_scalars, jstr, obj, JsonError, JsonValue};
use crate::tree::GRAPHULA_SCHEMA_V1;

pub const RUBRIC_SCHEMA_V1: &str = "graphula.ml.rubric/v1";

#[derive(Debug, Clone)]
pub struct SignalSpec {
    pub name: String,
    pub unit: String,
    pub min: String,
    pub max: String,
    pub default: String,
    pub required: bool,
}

#[derive(Debug, Clone)]
pub struct CircumstanceSpec {
    pub name: String,
    pub values: Vec<String>,
    pub default: String,
}

#[derive(Debug, Clone)]
pub struct BlendSpec {
    pub weight_param: String,
    pub signal_a: String,
    pub signal_b: String,
    pub scale: String,
}

#[derive(Debug, Clone)]
pub struct LinearTerm {
    pub signal: String,
    pub factor: String,
}

#[derive(Debug, Clone)]
pub struct CliffRule {
    pub id: String,
    pub signal: String,
    pub cmp: String,
    pub threshold: String,
    pub delta: String,
    pub description: String,
}

#[derive(Debug, Clone)]
pub struct OverrideRule {
    pub name: String,
    pub circumstance: String,
    pub value: String,
    pub verdict: String,
    pub outside_scope: bool,
}

#[derive(Debug, Clone)]
pub struct VerdictCut {
    pub name: String,
    pub threshold_param: String,
    pub verdict: String,
}

#[derive(Debug, Clone)]
pub struct RubricSpec {
    pub id: String,
    pub title: String,
    pub description: String,
    pub score_min: String,
    pub score_max: String,
    pub signals: Vec<SignalSpec>,
    pub tunables: Vec<SignalSpec>,
    pub circumstances: Vec<CircumstanceSpec>,
    pub blend: Option<BlendSpec>,
    pub linear_terms: Vec<LinearTerm>,
    pub cliffs: Vec<CliffRule>,
    pub overrides: Vec<OverrideRule>,
    pub verdict_cuts: Vec<VerdictCut>,
    pub default_verdict: String,
}

pub fn parse_rubric_spec(val: &JsonValue) -> Result<RubricSpec, JsonError> {
    let m = val.as_obj()?;
    let schema = req_str(m, "schema")?;
    if schema != RUBRIC_SCHEMA_V1 {
        return Err(JsonError(format!(
            "unsupported schema '{}'; expected '{}'",
            schema, RUBRIC_SCHEMA_V1
        )));
    }
    let id = req_non_empty_str(m, "id")?.to_string();
    let title = m
        .get("title")
        .map(|v| v.as_str())
        .transpose()?
        .unwrap_or(&id)
        .to_string();
    let description = m
        .get("description")
        .map(|v| v.as_str())
        .transpose()?
        .unwrap_or("Compiled ML/RLVR reward rubric")
        .to_string();
    let score_min = m
        .get("score_min")
        .map(|v| v.as_exact_scalar_str())
        .transpose()?
        .unwrap_or_else(|| "0".to_string());
    let score_max = m
        .get("score_max")
        .map(|v| v.as_exact_scalar_str())
        .transpose()?
        .unwrap_or_else(|| "100".to_string());
    if compare_exact_scalars(&score_min, &score_max)? == Ordering::Greater {
        return Err(JsonError(format!(
            "score_min ({}) must be <= score_max ({})",
            score_min, score_max
        )));
    }

    let mut all_params = BTreeSet::new();
    let signals = parse_param_list(m, "signals", true, &mut all_params)?;
    if signals.is_empty() {
        return Err(JsonError("'signals' must not be empty".to_string()));
    }
    let tunables = if m.contains_key("tunables") {
        parse_param_list(m, "tunables", false, &mut all_params)?
    } else {
        Vec::new()
    };

    let mut circumstances = Vec::new();
    let mut circ_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    if let Some(cv) = m.get("circumstances") {
        for item in cv.as_arr()? {
            let cm = item.as_obj()?;
            let name = req_non_empty_str(cm, "name")?.to_string();
            if name.contains('=') {
                return Err(JsonError(format!(
                    "circumstance '{}' must not contain '='",
                    name
                )));
            }
            if circ_map.contains_key(&name) {
                return Err(JsonError(format!("duplicate circumstance '{}'", name)));
            }
            let vals_arr = cm
                .get("values")
                .ok_or_else(|| JsonError(format!("circumstance '{}' missing 'values'", name)))?
                .as_arr()?;
            if vals_arr.is_empty() {
                return Err(JsonError(format!(
                    "circumstance '{}' must have non-empty 'values'",
                    name
                )));
            }
            let mut vals = Vec::with_capacity(vals_arr.len());
            let mut vset = BTreeSet::new();
            for v in vals_arr {
                let s = v.as_str()?.to_string();
                if s.trim().is_empty() {
                    return Err(JsonError(format!(
                        "circumstance '{}' contains empty value",
                        name
                    )));
                }
                if !vset.insert(s.clone()) {
                    return Err(JsonError(format!(
                        "circumstance '{}' contains duplicate value '{}'",
                        name, s
                    )));
                }
                vals.push(s);
            }
            let def = req_str(cm, "default")?.to_string();
            if !vset.contains(&def) {
                return Err(JsonError(format!(
                    "circumstance '{}' default '{}' not in values",
                    name, def
                )));
            }
            circ_map.insert(name.clone(), vset);
            circumstances.push(CircumstanceSpec {
                name,
                values: vals,
                default: def,
            });
        }
    }

    let blend = if let Some(bv) = m.get("blend") {
        let bm = bv.as_obj()?;
        let weight_param = req_str(bm, "weight_param")?.to_string();
        let signal_a = req_str(bm, "signal_a")?.to_string();
        let signal_b = req_str(bm, "signal_b")?.to_string();
        let scale = bm
            .get("scale")
            .map(|v| v.as_exact_scalar_str())
            .transpose()?
            .unwrap_or_else(|| "1".to_string());
        for nm in [&weight_param, &signal_a, &signal_b] {
            if !all_params.contains(nm) {
                return Err(JsonError(format!(
                    "blend references undeclared param '{}'",
                    nm
                )));
            }
        }
        if weight_param == signal_a || weight_param == signal_b {
            return Err(JsonError(format!(
                "blend weight_param '{}' must be distinct from signal_a ('{}') and signal_b ('{}')",
                weight_param, signal_a, signal_b
            )));
        }
        Some(BlendSpec {
            weight_param,
            signal_a,
            signal_b,
            scale,
        })
    } else {
        None
    };

    let mut linear_terms = Vec::new();
    if let Some(lv) = m.get("linear_terms") {
        for item in lv.as_arr()? {
            let lm = item.as_obj()?;
            let signal = req_str(lm, "signal")?.to_string();
            if !all_params.contains(&signal) {
                return Err(JsonError(format!(
                    "linear_term references undeclared param '{}'",
                    signal
                )));
            }
            let factor = lm
                .get("factor")
                .ok_or_else(|| JsonError("linear_term missing 'factor'".to_string()))?
                .as_exact_scalar_str()?;
            linear_terms.push(LinearTerm { signal, factor });
        }
    }

    let mut cliffs = Vec::new();
    let mut cliff_ids = BTreeSet::new();
    if let Some(clv) = m.get("cliffs") {
        for item in clv.as_arr()? {
            let cm = item.as_obj()?;
            let cid = req_str(cm, "id")?.to_string();
            if !cliff_ids.insert(cid.clone()) {
                return Err(JsonError(format!("duplicate cliff id '{}'", cid)));
            }
            let signal = req_str(cm, "signal")?.to_string();
            if !all_params.contains(&signal) {
                return Err(JsonError(format!(
                    "cliff '{}' references undeclared param '{}'",
                    cid, signal
                )));
            }
            let cmp = req_str(cm, "cmp")?.to_string();
            if !matches!(cmp.as_str(), "<" | "<=" | ">" | ">=") {
                return Err(JsonError(format!("cliff '{}' invalid cmp '{}'", cid, cmp)));
            }
            let threshold = cm
                .get("threshold")
                .ok_or_else(|| JsonError(format!("cliff '{}' missing 'threshold'", cid)))?
                .as_exact_scalar_str()?;
            let delta = cm
                .get("delta")
                .ok_or_else(|| JsonError(format!("cliff '{}' missing 'delta'", cid)))?
                .as_exact_scalar_str()?;
            let description = cm
                .get("description")
                .map(|v| v.as_str())
                .transpose()?
                .unwrap_or(&cid)
                .to_string();
            cliffs.push(CliffRule {
                id: cid,
                signal,
                cmp,
                threshold,
                delta,
                description,
            });
        }
    }

    let mut overrides = Vec::new();
    let mut override_names = BTreeSet::new();
    if let Some(ov) = m.get("overrides") {
        for item in ov.as_arr()? {
            let om = item.as_obj()?;
            let name = req_non_empty_str(om, "name")?.to_string();
            if !override_names.insert(name.clone()) {
                return Err(JsonError(format!("duplicate override '{}'", name)));
            }
            let circumstance = req_str(om, "circumstance")?.to_string();
            let value = req_str(om, "value")?.to_string();
            let outside_scope = om
                .get("outside_scope")
                .map(|v| v.as_bool())
                .transpose()?
                .unwrap_or(false);
            let verdict = if outside_scope {
                String::new()
            } else {
                req_str(om, "verdict")?.to_string()
            };
            match circ_map.get(&circumstance) {
                Some(vset) if vset.contains(&value) => {}
                _ => {
                    return Err(JsonError(format!(
                        "override '{}' references unknown circumstance {}={}",
                        name, circumstance, value
                    )))
                }
            }
            overrides.push(OverrideRule {
                name,
                circumstance,
                value,
                verdict,
                outside_scope,
            });
        }
    }

    let mut verdict_cuts = Vec::new();
    let mut cut_names = BTreeSet::new();
    let vc_arr = m
        .get("verdict_cuts")
        .ok_or_else(|| JsonError("missing 'verdict_cuts'".to_string()))?
        .as_arr()?;
    if vc_arr.is_empty() {
        return Err(JsonError("'verdict_cuts' must not be empty".to_string()));
    }
    for item in vc_arr {
        let vm = item.as_obj()?;
        let name = req_str(vm, "name")?.to_string();
        if !cut_names.insert(name.clone()) {
            return Err(JsonError(format!("duplicate verdict_cut '{}'", name)));
        }
        let threshold_param = req_str(vm, "threshold_param")?.to_string();
        if !all_params.contains(&threshold_param) {
            return Err(JsonError(format!(
                "verdict_cut '{}' references undeclared threshold_param '{}'",
                name, threshold_param
            )));
        }
        let verdict = req_str(vm, "verdict")?.to_string();
        verdict_cuts.push(VerdictCut {
            name,
            threshold_param,
            verdict,
        });
    }
    let default_verdict = m
        .get("default_verdict")
        .map(|v| v.as_str())
        .transpose()?
        .unwrap_or("fail")
        .to_string();

    Ok(RubricSpec {
        id,
        title,
        description,
        score_min,
        score_max,
        signals,
        tunables,
        circumstances,
        blend,
        linear_terms,
        cliffs,
        overrides,
        verdict_cuts,
        default_verdict,
    })
}

fn parse_param_list(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    default_required: bool,
    seen: &mut BTreeSet<String>,
) -> Result<Vec<SignalSpec>, JsonError> {
    let arr = m
        .get(key)
        .ok_or_else(|| JsonError(format!("missing '{}'", key)))?
        .as_arr()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pm = item.as_obj()?;
        let name = req_non_empty_str(pm, "name")?.to_string();
        if name.contains('=') {
            return Err(JsonError(format!("param '{}' must not contain '='", name)));
        }
        if !seen.insert(name.clone()) {
            return Err(JsonError(format!("duplicate param '{}'", name)));
        }
        let unit = pm
            .get("unit")
            .map(|v| v.as_str())
            .transpose()?
            .unwrap_or("score")
            .to_string();
        let min = pm
            .get("min")
            .ok_or_else(|| JsonError(format!("param '{}' missing 'min'", name)))?
            .as_exact_scalar_str()?;
        let max = pm
            .get("max")
            .ok_or_else(|| JsonError(format!("param '{}' missing 'max'", name)))?
            .as_exact_scalar_str()?;
        if compare_exact_scalars(&min, &max)? == Ordering::Greater {
            return Err(JsonError(format!(
                "param '{}' has min ({}) > max ({})",
                name, min, max
            )));
        }
        let default = pm
            .get("default")
            .ok_or_else(|| JsonError(format!("param '{}' missing 'default'", name)))?
            .as_exact_scalar_str()?;
        let required = pm
            .get("required")
            .map(|v| v.as_bool())
            .transpose()?
            .unwrap_or(default_required);
        out.push(SignalSpec {
            name,
            unit,
            min,
            max,
            default,
            required,
        });
    }
    Ok(out)
}

/// Compiles a validated `graphula.ml.rubric/v1` spec into a canonical `graphula/v1` graph.
pub fn compile_rubric_to_graphula_v1(spec: &RubricSpec) -> JsonValue {
    let mut params = Vec::new();
    for s in spec.signals.iter().chain(spec.tunables.iter()) {
        params.push(obj(vec![
            ("name", jstr(&s.name)),
            ("unit", jstr(&s.unit)),
            ("min", jstr(&s.min)),
            ("max", jstr(&s.max)),
            ("default", jstr(&s.default)),
        ]));
    }
    let circumstances: Vec<JsonValue> = spec
        .circumstances
        .iter()
        .map(|c| {
            obj(vec![
                ("name", jstr(&c.name)),
                (
                    "values",
                    JsonValue::Array(c.values.iter().map(jstr).collect()),
                ),
                ("default", jstr(&c.default)),
            ])
        })
        .collect();

    let mut nodes: Vec<JsonValue> = Vec::new();
    let mut score_refs: Vec<JsonValue> = Vec::new();

    if let Some(ref b) = spec.blend {
        let blend_raw = obj(vec![
            ("op", jstr("scale")),
            ("factor", jstr("1/100")),
            (
                "expr",
                obj(vec![
                    ("op", jstr("add")),
                    (
                        "lhs",
                        obj(vec![
                            ("op", jstr("mul")),
                            (
                                "lhs",
                                obj(vec![("op", jstr("param")), ("name", jstr(&b.weight_param))]),
                            ),
                            (
                                "rhs",
                                obj(vec![("op", jstr("param")), ("name", jstr(&b.signal_a))]),
                            ),
                        ]),
                    ),
                    (
                        "rhs",
                        obj(vec![
                            ("op", jstr("mul")),
                            (
                                "lhs",
                                obj(vec![
                                    ("op", jstr("sub")),
                                    (
                                        "lhs",
                                        obj(vec![("op", jstr("const")), ("value", jstr("100"))]),
                                    ),
                                    (
                                        "rhs",
                                        obj(vec![
                                            ("op", jstr("param")),
                                            ("name", jstr(&b.weight_param)),
                                        ]),
                                    ),
                                ]),
                            ),
                            (
                                "rhs",
                                obj(vec![("op", jstr("param")), ("name", jstr(&b.signal_b))]),
                            ),
                        ]),
                    ),
                ]),
            ),
        ]);
        let blend_scaled = if b.scale == "1" {
            blend_raw
        } else {
            obj(vec![
                ("op", jstr("scale")),
                ("factor", jstr(&b.scale)),
                ("expr", blend_raw),
            ])
        };
        nodes.push(obj(vec![
            ("id", jstr("signal_blend")),
            (
                "description",
                jstr("Tunable weighted blend of primary evaluation signals"),
            ),
            (
                "citations",
                JsonValue::Array(vec![jstr(format!("{}#blend", spec.id))]),
            ),
            ("expr", blend_scaled),
        ]));
        score_refs.push(obj(vec![
            ("op", jstr("ref")),
            ("node", jstr("signal_blend")),
        ]));
    }

    for lt in &spec.linear_terms {
        score_refs.push(obj(vec![
            ("op", jstr("scale")),
            ("factor", jstr(&lt.factor)),
            (
                "expr",
                obj(vec![("op", jstr("param")), ("name", jstr(&lt.signal))]),
            ),
        ]));
    }

    for cl in &spec.cliffs {
        let node_id = format!("cliff_{}", cl.id);
        let cliff_expr = obj(vec![
            ("op", jstr("when")),
            ("label", jstr(&cl.id)),
            (
                "cond",
                obj(vec![
                    ("op", jstr("cmp")),
                    ("cmp", jstr(&cl.cmp)),
                    (
                        "lhs",
                        obj(vec![("op", jstr("param")), ("name", jstr(&cl.signal))]),
                    ),
                    (
                        "rhs",
                        obj(vec![("op", jstr("const")), ("value", jstr(&cl.threshold))]),
                    ),
                ]),
            ),
            (
                "then",
                obj(vec![("op", jstr("const")), ("value", jstr(&cl.delta))]),
            ),
            (
                "else",
                obj(vec![("op", jstr("const")), ("value", jstr("0"))]),
            ),
        ]);
        nodes.push(obj(vec![
            ("id", jstr(&node_id)),
            ("description", jstr(&cl.description)),
            (
                "citations",
                JsonValue::Array(vec![jstr(format!("{}#{}", spec.id, cl.id))]),
            ),
            ("expr", cliff_expr),
        ]));
        score_refs.push(obj(vec![("op", jstr("ref")), ("node", jstr(&node_id))]));
    }

    let raw_sum = if score_refs.is_empty() {
        obj(vec![("op", jstr("const")), ("value", jstr("0"))])
    } else {
        score_refs
            .into_iter()
            .reduce(|acc, term| obj(vec![("op", jstr("add")), ("lhs", acc), ("rhs", term)]))
            .unwrap()
    };

    let clamped = obj(vec![
        ("op", jstr("clamp")),
        ("min", jstr(&spec.score_min)),
        ("max", jstr(&spec.score_max)),
        ("expr", raw_sum),
    ]);

    // Guard with missing required signals or required tunables -> unresolved
    let req_signals: Vec<&SignalSpec> = spec
        .signals
        .iter()
        .chain(spec.tunables.iter())
        .filter(|s| s.required)
        .collect();
    let with_missing = if req_signals.is_empty() {
        clamped
    } else {
        let miss_cond = if req_signals.len() == 1 {
            obj(vec![
                ("op", jstr("param_missing")),
                ("name", jstr(&req_signals[0].name)),
            ])
        } else {
            obj(vec![
                ("op", jstr("or")),
                (
                    "args",
                    JsonValue::Array(
                        req_signals
                            .iter()
                            .map(|s| {
                                obj(vec![("op", jstr("param_missing")), ("name", jstr(&s.name))])
                            })
                            .collect(),
                    ),
                ),
            ])
        };
        obj(vec![
            ("op", jstr("when")),
            ("label", jstr("required_signals_missing")),
            ("cond", miss_cond),
            (
                "then",
                obj(vec![
                    ("op", jstr("unresolved")),
                    ("missing", jstr("required evaluation signal")),
                ]),
            ),
            ("else", clamped),
        ])
    };

    // Guard with outsideScope overrides (highest epistemic precedence)
    let mut score_expr = with_missing;
    for ov in spec.overrides.iter().rev().filter(|o| o.outside_scope) {
        score_expr = obj(vec![
            ("op", jstr("when")),
            ("label", jstr(&ov.name)),
            (
                "cond",
                obj(vec![
                    ("op", jstr("circumstance_eq")),
                    ("name", jstr(&ov.circumstance)),
                    ("value", jstr(&ov.value)),
                ]),
            ),
            (
                "then",
                obj(vec![
                    ("op", jstr("outside_scope")),
                    (
                        "boundary",
                        jstr(format!("{} == {}", ov.circumstance, ov.value)),
                    ),
                ]),
            ),
            ("else", score_expr),
        ]);
    }

    nodes.push(obj(vec![
        ("id", jstr("reward_score")),
        (
            "description",
            jstr("Clamped exact rational reward / evaluation score"),
        ),
        (
            "citations",
            JsonValue::Array(vec![jstr(format!("{}#reward-score", spec.id))]),
        ),
        ("expr", score_expr),
    ]));

    // Build verdict first_match node (hard overrides first, then threshold cuts)
    let mut cases = Vec::new();
    for ov in spec.overrides.iter().filter(|o| !o.outside_scope) {
        cases.push(obj(vec![
            ("name", jstr(&ov.name)),
            (
                "cond",
                obj(vec![
                    ("op", jstr("circumstance_eq")),
                    ("name", jstr(&ov.circumstance)),
                    ("value", jstr(&ov.value)),
                ]),
            ),
            (
                "then",
                obj(vec![("op", jstr("sym")), ("value", jstr(&ov.verdict))]),
            ),
        ]));
    }
    for vc in &spec.verdict_cuts {
        cases.push(obj(vec![
            ("name", jstr(&vc.name)),
            (
                "cond",
                obj(vec![
                    ("op", jstr("cmp")),
                    ("cmp", jstr(">=")),
                    (
                        "lhs",
                        obj(vec![("op", jstr("ref")), ("node", jstr("reward_score"))]),
                    ),
                    (
                        "rhs",
                        obj(vec![
                            ("op", jstr("param")),
                            ("name", jstr(&vc.threshold_param)),
                        ]),
                    ),
                ]),
            ),
            (
                "then",
                obj(vec![("op", jstr("sym")), ("value", jstr(&vc.verdict))]),
            ),
        ]));
    }

    let mut verdict_expr = obj(vec![
        ("op", jstr("first_match")),
        ("label", jstr("verdict")),
        ("cases", JsonValue::Array(cases)),
        (
            "default",
            obj(vec![
                ("op", jstr("sym")),
                ("value", jstr(&spec.default_verdict)),
            ]),
        ),
    ]);
    // Wrap verdict with outside_scope overrides too so outsideScope takes precedence
    for ov in spec.overrides.iter().rev().filter(|o| o.outside_scope) {
        verdict_expr = obj(vec![
            ("op", jstr("when")),
            ("label", jstr(format!("verdict_{}", ov.name))),
            (
                "cond",
                obj(vec![
                    ("op", jstr("circumstance_eq")),
                    ("name", jstr(&ov.circumstance)),
                    ("value", jstr(&ov.value)),
                ]),
            ),
            (
                "then",
                obj(vec![
                    ("op", jstr("outside_scope")),
                    (
                        "boundary",
                        jstr(format!("{} == {}", ov.circumstance, ov.value)),
                    ),
                ]),
            ),
            ("else", verdict_expr),
        ]);
    }

    nodes.push(obj(vec![
        ("id", jstr("verdict")),
        ("description", jstr("Ordered reward / guardrail verdict")),
        (
            "citations",
            JsonValue::Array(vec![jstr(format!("{}#verdict", spec.id))]),
        ),
        ("expr", verdict_expr),
    ]));

    obj(vec![
        ("schema", jstr(GRAPHULA_SCHEMA_V1)),
        ("id", jstr(&spec.id)),
        ("title", jstr(&spec.title)),
        ("description", jstr(&spec.description)),
        ("domain", jstr("ml-reward-rubric")),
        ("params", JsonValue::Array(params)),
        ("circumstances", JsonValue::Array(circumstances)),
        ("nodes", JsonValue::Array(nodes)),
    ])
}

fn req_str<'a>(m: &'a BTreeMap<String, JsonValue>, key: &str) -> Result<&'a str, JsonError> {
    m.get(key)
        .ok_or_else(|| JsonError(format!("missing '{}'", key)))?
        .as_str()
}

fn req_non_empty_str<'a>(
    m: &'a BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<&'a str, JsonError> {
    let s = req_str(m, key)?;
    if s.trim().is_empty() {
        return Err(JsonError(format!("'{}' must not be empty", key)));
    }
    Ok(s)
}
