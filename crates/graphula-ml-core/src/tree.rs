//! Axis-aligned decision tree compiler (`graphula.ml.tree/v1` -> `graphula/v1`).
//! Compiles exported decision trees (e.g. scikit-learn, XGBoost, LightGBM JSON dumps)
//! into exact, zero-float `graphula/v1` formula graphs with explicit missing-feature
//! `unresolved` guards and leaf provenance.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::json::{compare_exact_scalars, jstr, obj, JsonError, JsonValue};

pub const TREE_SCHEMA_V1: &str = "graphula.ml.tree/v1";
pub const GRAPHULA_SCHEMA_V1: &str = "graphula/v1";
pub const MAX_TREE_DEPTH: usize = 32;

#[derive(Debug, Clone)]
pub struct FeatureSpec {
    pub name: String,
    pub unit: String,
    pub min: String,
    pub max: String,
    pub default: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputKind {
    Sym,
    Num,
}

#[derive(Debug, Clone)]
pub enum TreeNode {
    Split {
        label: String,
        feature: String,
        cmp: String,
        threshold: String,
        left: Box<TreeNode>,
        right: Box<TreeNode>,
    },
    Leaf {
        id: String,
        value: String,
    },
}

#[derive(Debug, Clone)]
pub struct TreeSpec {
    pub id: String,
    pub title: String,
    pub description: String,
    pub output_kind: OutputKind,
    pub features: Vec<FeatureSpec>,
    pub root: TreeNode,
}

pub fn parse_tree_spec(val: &JsonValue) -> Result<TreeSpec, JsonError> {
    let m = val.as_obj()?;
    let schema = req_str(m, "schema")?;
    if schema != TREE_SCHEMA_V1 {
        return Err(JsonError(format!(
            "unsupported schema '{}'; expected '{}'",
            schema, TREE_SCHEMA_V1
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
        .unwrap_or("Compiled axis-aligned decision tree")
        .to_string();
    let output_kind = match m
        .get("output_type")
        .map(|v| v.as_str())
        .transpose()?
        .unwrap_or("sym")
    {
        "sym" => OutputKind::Sym,
        "num" => OutputKind::Num,
        other => {
            return Err(JsonError(format!(
                "invalid output_type '{}'; expected 'sym' or 'num'",
                other
            )))
        }
    };

    let feat_arr = m
        .get("features")
        .ok_or_else(|| JsonError("missing 'features'".to_string()))?
        .as_arr()?;
    if feat_arr.is_empty() {
        return Err(JsonError("'features' must not be empty".to_string()));
    }
    let mut features = Vec::with_capacity(feat_arr.len());
    let mut feat_names = BTreeSet::new();
    for item in feat_arr {
        let fm = item.as_obj()?;
        let name = req_non_empty_str(fm, "name")?.to_string();
        if name.contains('=') {
            return Err(JsonError(format!(
                "feature '{}' must not contain '='",
                name
            )));
        }
        if !feat_names.insert(name.clone()) {
            return Err(JsonError(format!("duplicate feature '{}'", name)));
        }
        let unit = fm
            .get("unit")
            .map(|v| v.as_str())
            .transpose()?
            .unwrap_or("score")
            .to_string();
        let min = fm
            .get("min")
            .ok_or_else(|| JsonError(format!("feature '{}' missing 'min'", name)))?
            .as_exact_scalar_str()?;
        let max = fm
            .get("max")
            .ok_or_else(|| JsonError(format!("feature '{}' missing 'max'", name)))?
            .as_exact_scalar_str()?;
        if compare_exact_scalars(&min, &max)? == Ordering::Greater {
            return Err(JsonError(format!(
                "feature '{}' has min ({}) > max ({})",
                name, min, max
            )));
        }
        let default = fm
            .get("default")
            .ok_or_else(|| JsonError(format!("feature '{}' missing 'default'", name)))?
            .as_exact_scalar_str()?;
        features.push(FeatureSpec {
            name,
            unit,
            min,
            max,
            default,
        });
    }

    let root_val = m
        .get("root")
        .ok_or_else(|| JsonError("missing 'root'".to_string()))?;
    let mut split_counter = 0usize;
    let mut leaf_counter = 0usize;
    let mut leaf_ids = BTreeSet::new();
    let root = parse_tree_node(
        root_val,
        0,
        output_kind,
        &feat_names,
        &mut split_counter,
        &mut leaf_counter,
        &mut leaf_ids,
    )?;

    Ok(TreeSpec {
        id,
        title,
        description,
        output_kind,
        features,
        root,
    })
}

fn parse_tree_node(
    val: &JsonValue,
    depth: usize,
    output_kind: OutputKind,
    feat_names: &BTreeSet<String>,
    split_counter: &mut usize,
    leaf_counter: &mut usize,
    leaf_ids: &mut BTreeSet<String>,
) -> Result<TreeNode, JsonError> {
    if depth > MAX_TREE_DEPTH {
        return Err(JsonError(format!(
            "decision tree exceeds maximum supported depth {}",
            MAX_TREE_DEPTH
        )));
    }
    let m = val.as_obj()?;
    if let Some(leaf_val) = m.get("leaf") {
        let id = match m.get("id") {
            Some(v) => {
                let s = v.as_str()?;
                if s.trim().is_empty() {
                    return Err(JsonError("leaf 'id' must not be empty".to_string()));
                }
                s.to_string()
            }
            None => loop {
                *leaf_counter += 1;
                let cand = format!("leaf_{}", *leaf_counter);
                if !leaf_ids.contains(&cand) {
                    break cand;
                }
            },
        };
        if !leaf_ids.insert(id.clone()) {
            return Err(JsonError(format!("duplicate leaf id '{}'", id)));
        }
        let value = match output_kind {
            OutputKind::Sym => {
                let s = leaf_val.as_str()?;
                if s.trim().is_empty() {
                    return Err(JsonError(format!("leaf '{}' symbol must not be empty", id)));
                }
                s.to_string()
            }
            OutputKind::Num => leaf_val.as_exact_scalar_str()?,
        };
        return Ok(TreeNode::Leaf { id, value });
    }

    let feature = req_str(m, "feature")?.to_string();
    if !feat_names.contains(&feature) {
        return Err(JsonError(format!(
            "tree split references undeclared feature '{}'",
            feature
        )));
    }
    let cmp = m
        .get("cmp")
        .map(|v| v.as_str())
        .transpose()?
        .unwrap_or("<=")
        .to_string();
    if !matches!(cmp.as_str(), "<" | "<=" | ">" | ">=") {
        return Err(JsonError(format!(
            "unsupported split comparator '{}'; expected <, <=, >, >=",
            cmp
        )));
    }
    let threshold = m
        .get("threshold")
        .ok_or_else(|| JsonError("split node missing 'threshold'".to_string()))?
        .as_exact_scalar_str()?;
    *split_counter += 1;
    let label = m
        .get("label")
        .map(|v| v.as_str())
        .transpose()?
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("split_{}", *split_counter));

    let left_v = m
        .get("left")
        .ok_or_else(|| JsonError(format!("split '{}' missing 'left'", label)))?;
    let right_v = m
        .get("right")
        .ok_or_else(|| JsonError(format!("split '{}' missing 'right'", label)))?;
    let left = parse_tree_node(
        left_v,
        depth + 1,
        output_kind,
        feat_names,
        split_counter,
        leaf_counter,
        leaf_ids,
    )?;
    let right = parse_tree_node(
        right_v,
        depth + 1,
        output_kind,
        feat_names,
        split_counter,
        leaf_counter,
        leaf_ids,
    )?;
    Ok(TreeNode::Split {
        label,
        feature,
        cmp,
        threshold,
        left: Box::new(left),
        right: Box::new(right),
    })
}

/// Compiles a validated `graphula.ml.tree/v1` specification into a canonical `graphula/v1` graph.
pub fn compile_tree_to_graphula_v1(spec: &TreeSpec) -> JsonValue {
    let params: Vec<JsonValue> = spec
        .features
        .iter()
        .map(|f| {
            obj(vec![
                ("name", jstr(&f.name)),
                ("unit", jstr(&f.unit)),
                ("min", jstr(&f.min)),
                ("max", jstr(&f.max)),
                ("default", jstr(&f.default)),
            ])
        })
        .collect();

    let missing_cond = if spec.features.len() == 1 {
        obj(vec![
            ("op", jstr("param_missing")),
            ("name", jstr(&spec.features[0].name)),
        ])
    } else {
        obj(vec![
            ("op", jstr("or")),
            (
                "args",
                JsonValue::Array(
                    spec.features
                        .iter()
                        .map(|f| obj(vec![("op", jstr("param_missing")), ("name", jstr(&f.name))]))
                        .collect(),
                ),
            ),
        ])
    };

    let pred_body = compile_node(&spec.root, spec.output_kind, false);
    let pred_expr = obj(vec![
        ("op", jstr("when")),
        ("label", jstr("features_missing")),
        ("cond", missing_cond.clone()),
        (
            "then",
            obj(vec![
                ("op", jstr("unresolved")),
                ("missing", jstr("decision tree input feature")),
            ]),
        ),
        ("else", pred_body),
    ]);

    let leaf_body = compile_node(&spec.root, OutputKind::Sym, true);
    let leaf_expr = obj(vec![
        ("op", jstr("when")),
        ("label", jstr("leaf_features_missing")),
        ("cond", missing_cond),
        (
            "then",
            obj(vec![
                ("op", jstr("unresolved")),
                ("missing", jstr("decision tree input feature")),
            ]),
        ),
        ("else", leaf_body),
    ]);

    let citation = format!("{}#tree", spec.id);
    obj(vec![
        ("schema", jstr(GRAPHULA_SCHEMA_V1)),
        ("id", jstr(&spec.id)),
        ("title", jstr(&spec.title)),
        ("description", jstr(&spec.description)),
        ("domain", jstr("ml-decision-tree")),
        ("params", JsonValue::Array(params)),
        ("circumstances", JsonValue::Array(Vec::new())),
        (
            "nodes",
            JsonValue::Array(vec![
                obj(vec![
                    ("id", jstr("prediction")),
                    (
                        "description",
                        jstr("Compiled exact decision tree prediction"),
                    ),
                    ("citations", JsonValue::Array(vec![jstr(&citation)])),
                    ("expr", pred_expr),
                ]),
                obj(vec![
                    ("id", jstr("leaf_id")),
                    ("description", jstr("Active decision tree leaf identifier")),
                    ("citations", JsonValue::Array(vec![jstr(&citation)])),
                    ("expr", leaf_expr),
                ]),
            ]),
        ),
    ])
}

fn compile_node(node: &TreeNode, kind: OutputKind, emit_leaf_id: bool) -> JsonValue {
    match node {
        TreeNode::Leaf { id, value } => {
            if emit_leaf_id {
                obj(vec![("op", jstr("sym")), ("value", jstr(id))])
            } else {
                match kind {
                    OutputKind::Sym => obj(vec![("op", jstr("sym")), ("value", jstr(value))]),
                    OutputKind::Num => obj(vec![("op", jstr("const")), ("value", jstr(value))]),
                }
            }
        }
        TreeNode::Split {
            label,
            feature,
            cmp,
            threshold,
            left,
            right,
        } => {
            let lbl = if emit_leaf_id {
                format!("leaf_{}", label)
            } else {
                label.clone()
            };
            obj(vec![
                ("op", jstr("when")),
                ("label", jstr(lbl)),
                (
                    "cond",
                    obj(vec![
                        ("op", jstr("cmp")),
                        ("cmp", jstr(cmp)),
                        (
                            "lhs",
                            obj(vec![("op", jstr("param")), ("name", jstr(feature))]),
                        ),
                        (
                            "rhs",
                            obj(vec![("op", jstr("const")), ("value", jstr(threshold))]),
                        ),
                    ]),
                ),
                ("then", compile_node(left, kind, emit_leaf_id)),
                ("else", compile_node(right, kind, emit_leaf_id)),
            ])
        }
    }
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
