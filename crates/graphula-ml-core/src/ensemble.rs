//! Multi-tree additive ensemble compiler (`graphula.ml.ensemble/v1` -> `graphula/v1`),
//! native Apache-2.0 `netstar-labs/grove` v1/v2 model importer (explicit float-to-exact
//! quantization boundary with provable score error bound), and fast exact 2D pairwise
//! interaction auditing via per-tree rectangle difference arrays and 2D prefix sums.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::exact::{ExactRat, ExactUint};
use crate::json::{compare_exact_scalars, jstr, obj, JsonError, JsonValue};
use crate::tree::GRAPHULA_SCHEMA_V1;

pub const ENSEMBLE_SCHEMA_V1: &str = "graphula.ml.ensemble/v1";
pub const ENSEMBLE_AUDIT_SCHEMA_V1: &str = "graphula.ml.ensemble_audit/v1";
pub const MAX_ENSEMBLE_TREES: usize = 256;
pub const MAX_ENSEMBLE_NODES: usize = 16_384;
pub const MAX_ENSEMBLE_TREE_DEPTH: usize = 32;
pub const MAX_PAIRWISE_GRID_CELLS: usize = 250_000;
pub const DEFAULT_GROVE_SCALE_DECIMALS: u32 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnsembleObjective {
    Binary,
    Multiclass,
    Regression,
}

impl EnsembleObjective {
    pub fn as_str(&self) -> &'static str {
        match self {
            EnsembleObjective::Binary => "binary",
            EnsembleObjective::Multiclass => "multiclass",
            EnsembleObjective::Regression => "regression",
        }
    }
}

#[derive(Debug, Clone)]
pub struct EnsembleFeature {
    pub name: String,
    pub unit: String,
    pub min: String,
    pub max: String,
    pub default: String,
    pub monotone: i8, // -1, 0, +1
}

#[derive(Debug, Clone)]
pub struct EnsembleCircumstance {
    pub name: String,
    pub values: Vec<String>,
    pub default: String,
}

#[derive(Debug, Clone)]
pub struct EnsembleOverride {
    pub name: String,
    pub circumstance: String,
    pub value: String,
    pub verdict: String,
    pub outside_scope: bool,
}

#[derive(Debug, Clone)]
pub enum EnsembleNode {
    Leaf {
        value: String,
    },
    Split {
        feature: String,
        cmp: String,
        threshold: String,
        left: usize,
        right: usize,
        default_left: bool,
    },
}

#[derive(Debug, Clone)]
pub struct EnsembleTree {
    pub id: String,
    pub class_index: usize,
    pub nodes: Vec<EnsembleNode>,
}

#[derive(Debug, Clone, Default)]
pub struct EnsembleProvenance {
    pub source_format: String,
    pub source_hash: Option<String>,
    pub scale_decimals: Option<u32>,
    pub max_score_error_bound: Option<String>,
    pub tree_count: usize,
    pub node_count: usize,
}

#[derive(Debug, Clone)]
pub struct EnsembleSpec {
    pub id: String,
    pub title: String,
    pub description: String,
    pub objective: EnsembleObjective,
    pub classes: Vec<String>,
    pub base: Vec<String>,
    pub margin: String,
    pub margin_min: String,
    pub margin_max: String,
    pub enforce_training_ranges: bool,
    pub features: Vec<EnsembleFeature>,
    pub circumstances: Vec<EnsembleCircumstance>,
    pub overrides: Vec<EnsembleOverride>,
    pub trees: Vec<EnsembleTree>,
    pub provenance: Option<EnsembleProvenance>,
}

#[derive(Debug, Clone)]
pub struct GroveImportOptions {
    pub id: Option<String>,
    pub title: Option<String>,
    pub scale_decimals: u32,
    pub margin: Option<String>,
    pub enforce_training_ranges: bool,
    pub circumstances: Vec<EnsembleCircumstance>,
    pub overrides: Vec<EnsembleOverride>,
}

impl Default for GroveImportOptions {
    fn default() -> Self {
        Self {
            id: None,
            title: None,
            scale_decimals: DEFAULT_GROVE_SCALE_DECIMALS,
            margin: None,
            enforce_training_ranges: false,
            circumstances: Vec::new(),
            overrides: Vec::new(),
        }
    }
}

pub fn parse_ensemble_spec(val: &JsonValue) -> Result<EnsembleSpec, JsonError> {
    let m = val.as_obj()?;
    let schema = req_str(m, "schema")?;
    if schema != ENSEMBLE_SCHEMA_V1 {
        return Err(JsonError(format!(
            "unsupported schema '{}'; expected '{}'",
            schema, ENSEMBLE_SCHEMA_V1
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
        .unwrap_or("Compiled exact additive decision-tree ensemble")
        .to_string();

    let objective = match req_str(m, "objective")? {
        "binary" => EnsembleObjective::Binary,
        "multiclass" => EnsembleObjective::Multiclass,
        "regression" => EnsembleObjective::Regression,
        other => {
            return Err(JsonError(format!(
                "unsupported ensemble objective '{}'; expected binary, multiclass, or regression",
                other
            )))
        }
    };

    let mut classes = Vec::new();
    if let Some(cv) = m.get("classes") {
        for item in cv.as_arr()? {
            let s = item.as_str()?;
            if s.trim().is_empty() {
                return Err(JsonError("class name must not be empty".to_string()));
            }
            classes.push(s.to_string());
        }
    }
    match objective {
        EnsembleObjective::Binary => {
            if classes.is_empty() {
                classes = vec!["negative".to_string(), "positive".to_string()];
            } else if classes.len() != 2 {
                return Err(JsonError(format!(
                    "binary ensemble requires exactly 2 class names, got {}",
                    classes.len()
                )));
            }
        }
        EnsembleObjective::Multiclass => {
            if classes.len() < 2 {
                return Err(JsonError(format!(
                    "multiclass ensemble requires at least 2 class names, got {}",
                    classes.len()
                )));
            }
        }
        EnsembleObjective::Regression => {
            if !classes.is_empty() {
                return Err(JsonError(
                    "regression ensemble must not declare 'classes'".to_string(),
                ));
            }
        }
    }
    if classes.len() > 1 {
        let uniq: BTreeSet<&str> = classes.iter().map(|s| s.as_str()).collect();
        if uniq.len() != classes.len() {
            return Err(JsonError("duplicate class names in ensemble".to_string()));
        }
    }

    let num_score_channels = match objective {
        EnsembleObjective::Binary | EnsembleObjective::Regression => 1usize,
        EnsembleObjective::Multiclass => classes.len(),
    };

    let base_arr = m
        .get("base")
        .ok_or_else(|| JsonError("ensemble missing 'base'".to_string()))?
        .as_arr()?;
    if base_arr.len() != num_score_channels {
        return Err(JsonError(format!(
            "ensemble 'base' length {} does not match objective score channels {}",
            base_arr.len(),
            num_score_channels
        )));
    }
    let mut base = Vec::with_capacity(base_arr.len());
    for bv in base_arr {
        base.push(bv.as_exact_scalar_str()?);
    }

    let margin = m
        .get("margin")
        .map(|v| v.as_exact_scalar_str())
        .transpose()?
        .unwrap_or_else(|| "0".to_string());
    let margin_min = m
        .get("margin_min")
        .map(|v| v.as_exact_scalar_str())
        .transpose()?
        .unwrap_or_else(|| "-20".to_string());
    let margin_max = m
        .get("margin_max")
        .map(|v| v.as_exact_scalar_str())
        .transpose()?
        .unwrap_or_else(|| "20".to_string());
    if compare_exact_scalars(&margin_min, &margin_max)? == Ordering::Greater {
        return Err(JsonError(format!(
            "ensemble margin_min ({}) > margin_max ({})",
            margin_min, margin_max
        )));
    }
    if compare_exact_scalars(&margin, &margin_min)? == Ordering::Less
        || compare_exact_scalars(&margin, &margin_max)? == Ordering::Greater
    {
        return Err(JsonError(format!(
            "ensemble margin ({}) outside [margin_min={}, margin_max={}]",
            margin, margin_min, margin_max
        )));
    }

    let enforce_training_ranges = m
        .get("enforce_training_ranges")
        .map(|v| v.as_bool())
        .transpose()?
        .unwrap_or(false);

    let feat_arr = m
        .get("features")
        .ok_or_else(|| JsonError("ensemble missing 'features'".to_string()))?
        .as_arr()?;
    if feat_arr.is_empty() {
        return Err(JsonError(
            "ensemble 'features' must not be empty".to_string(),
        ));
    }
    let mut features = Vec::with_capacity(feat_arr.len());
    let mut feat_index = BTreeMap::new();
    let mut any_monotone = false;
    for item in feat_arr {
        let fm = item.as_obj()?;
        let name = req_non_empty_str(fm, "name")?.to_string();
        if name.contains('=') || name == "decision_margin" {
            return Err(JsonError(format!(
                "feature name '{}' is reserved or contains '='",
                name
            )));
        }
        if feat_index.contains_key(&name) {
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
        let monotone_i = fm
            .get("monotone")
            .map(|v| v.as_i128())
            .transpose()?
            .unwrap_or(0);
        if !(-1..=1).contains(&monotone_i) {
            return Err(JsonError(format!(
                "feature '{}' monotone must be -1, 0, or 1; got {}",
                name, monotone_i
            )));
        }
        if monotone_i != 0 {
            any_monotone = true;
        }
        feat_index.insert(name.clone(), features.len());
        features.push(EnsembleFeature {
            name,
            unit,
            min,
            max,
            default,
            monotone: monotone_i as i8,
        });
    }
    if any_monotone && objective == EnsembleObjective::Multiclass {
        return Err(JsonError(
            "multiclass ensemble cannot declare monotone constraints".to_string(),
        ));
    }

    let (circumstances, overrides) = parse_circumstances_and_overrides(m)?;
    if objective == EnsembleObjective::Regression && overrides.iter().any(|o| !o.outside_scope) {
        return Err(JsonError(
            "regression ensemble only supports outside_scope overrides (no symbolic verdict node)"
                .to_string(),
        ));
    }

    let trees_arr = m
        .get("trees")
        .ok_or_else(|| JsonError("ensemble missing 'trees'".to_string()))?
        .as_arr()?;
    if trees_arr.is_empty() {
        return Err(JsonError("ensemble 'trees' must not be empty".to_string()));
    }
    if trees_arr.len() > MAX_ENSEMBLE_TREES {
        return Err(JsonError(format!(
            "ensemble tree count {} exceeds MAX_ENSEMBLE_TREES ({})",
            trees_arr.len(),
            MAX_ENSEMBLE_TREES
        )));
    }

    let mut trees = Vec::with_capacity(trees_arr.len());
    let mut tree_ids = BTreeSet::new();
    let mut total_nodes = 0usize;
    for (ti, tv) in trees_arr.iter().enumerate() {
        let tm = tv.as_obj()?;
        let tid = tm
            .get("id")
            .map(|v| v.as_str())
            .transpose()?
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("tree_{}", ti));
        if tid.trim().is_empty() || !tree_ids.insert(tid.clone()) {
            return Err(JsonError(format!("invalid or duplicate tree id '{}'", tid)));
        }
        let class_index_i = tm
            .get("class_index")
            .map(|v| v.as_i128())
            .transpose()?
            .unwrap_or(0);
        let class_index = usize::try_from(class_index_i).map_err(|_| {
            JsonError(format!(
                "tree '{}' class_index {} out of range [0, {})",
                tid, class_index_i, num_score_channels
            ))
        })?;
        if class_index >= num_score_channels {
            return Err(JsonError(format!(
                "tree '{}' class_index {} out of range [0, {})",
                tid, class_index_i, num_score_channels
            )));
        }
        let nodes_arr = tm
            .get("nodes")
            .ok_or_else(|| JsonError(format!("tree '{}' missing 'nodes'", tid)))?
            .as_arr()?;
        if nodes_arr.is_empty() {
            return Err(JsonError(format!("tree '{}' has zero nodes", tid)));
        }
        total_nodes += nodes_arr.len();
        if total_nodes > MAX_ENSEMBLE_NODES {
            return Err(JsonError(format!(
                "ensemble total node count {} exceeds MAX_ENSEMBLE_NODES ({})",
                total_nodes, MAX_ENSEMBLE_NODES
            )));
        }
        let mut nodes = Vec::with_capacity(nodes_arr.len());
        for (ni, nv) in nodes_arr.iter().enumerate() {
            let nm = nv.as_obj()?;
            let is_leaf = nm
                .get("leaf")
                .map(|v| v.as_bool())
                .transpose()?
                .unwrap_or(false);
            if is_leaf {
                let value = nm
                    .get("value")
                    .ok_or_else(|| {
                        JsonError(format!("tree '{}' leaf {} missing 'value'", tid, ni))
                    })?
                    .as_exact_scalar_str()?;
                nodes.push(EnsembleNode::Leaf { value });
            } else {
                let feature = req_str(nm, "feature")?.to_string();
                if !feat_index.contains_key(&feature) {
                    return Err(JsonError(format!(
                        "tree '{}' node {} references undeclared feature '{}'",
                        tid, ni, feature
                    )));
                }
                let cmp = nm
                    .get("cmp")
                    .map(|v| v.as_str())
                    .transpose()?
                    .unwrap_or("<=")
                    .to_string();
                if !matches!(cmp.as_str(), "<" | "<=" | ">" | ">=") {
                    return Err(JsonError(format!(
                        "tree '{}' node {} unsupported comparator '{}'",
                        tid, ni, cmp
                    )));
                }
                let threshold = nm
                    .get("threshold")
                    .ok_or_else(|| {
                        JsonError(format!("tree '{}' node {} missing 'threshold'", tid, ni))
                    })?
                    .as_exact_scalar_str()?;
                let left_i = nm
                    .get("left")
                    .ok_or_else(|| JsonError(format!("tree '{}' node {} missing 'left'", tid, ni)))?
                    .as_i128()?;
                let right_i = nm
                    .get("right")
                    .ok_or_else(|| {
                        JsonError(format!("tree '{}' node {} missing 'right'", tid, ni))
                    })?
                    .as_i128()?;
                let left = usize::try_from(left_i).map_err(|_| {
                    JsonError(format!(
                        "tree '{}' node {} left child index {} out of range",
                        tid, ni, left_i
                    ))
                })?;
                let right = usize::try_from(right_i).map_err(|_| {
                    JsonError(format!(
                        "tree '{}' node {} right child index {} out of range",
                        tid, ni, right_i
                    ))
                })?;
                let default_left = nm
                    .get("default_left")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(true);
                nodes.push(EnsembleNode::Split {
                    feature,
                    cmp,
                    threshold,
                    left,
                    right,
                    default_left,
                });
            }
        }
        validate_ensemble_tree(&tid, &nodes, &features, &feat_index)?;
        trees.push(EnsembleTree {
            id: tid,
            class_index,
            nodes,
        });
    }

    let provenance = if let Some(pv) = m.get("provenance") {
        let pm = pv.as_obj()?;
        Some(EnsembleProvenance {
            source_format: pm
                .get("source_format")
                .map(|v| v.as_str())
                .transpose()?
                .unwrap_or("native")
                .to_string(),
            source_hash: pm
                .get("source_hash")
                .and_then(|v| {
                    if matches!(v, JsonValue::Null) {
                        None
                    } else {
                        Some(v.as_str().map(|s| s.to_string()))
                    }
                })
                .transpose()?,
            scale_decimals: pm
                .get("scale_decimals")
                .and_then(|v| {
                    if matches!(v, JsonValue::Null) {
                        None
                    } else {
                        Some(v.as_i128().and_then(|n| {
                            let d = u32::try_from(n).map_err(|_| {
                                JsonError(format!(
                                    "provenance.scale_decimals {} out of range 1..=9",
                                    n
                                ))
                            })?;
                            if !(1..=9).contains(&d) {
                                return Err(JsonError(format!(
                                    "provenance.scale_decimals {} out of range 1..=9",
                                    d
                                )));
                            }
                            Ok(d)
                        }))
                    }
                })
                .transpose()?,
            max_score_error_bound: pm
                .get("max_score_error_bound")
                .and_then(|v| {
                    if matches!(v, JsonValue::Null) {
                        None
                    } else {
                        Some(v.as_exact_scalar_str())
                    }
                })
                .transpose()?,
            tree_count: trees.len(),
            node_count: total_nodes,
        })
    } else {
        None
    };

    Ok(EnsembleSpec {
        id,
        title,
        description,
        objective,
        classes,
        base,
        margin,
        margin_min,
        margin_max,
        enforce_training_ranges,
        features,
        circumstances,
        overrides,
        trees,
        provenance,
    })
}

pub fn parse_circumstances_and_overrides(
    m: &BTreeMap<String, JsonValue>,
) -> Result<(Vec<EnsembleCircumstance>, Vec<EnsembleOverride>), JsonError> {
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
                    "circumstance '{}' values must not be empty",
                    name
                )));
            }
            let mut values = Vec::with_capacity(vals_arr.len());
            let mut vset = BTreeSet::new();
            for v in vals_arr {
                let s = v.as_str()?;
                if s.trim().is_empty() {
                    return Err(JsonError(format!(
                        "circumstance '{}' has empty value",
                        name
                    )));
                }
                if !vset.insert(s.to_string()) {
                    return Err(JsonError(format!(
                        "circumstance '{}' has duplicate value '{}'",
                        name, s
                    )));
                }
                values.push(s.to_string());
            }
            let default = req_str(cm, "default")?.to_string();
            if !vset.contains(&default) {
                return Err(JsonError(format!(
                    "circumstance '{}' default '{}' not in values",
                    name, default
                )));
            }
            circ_map.insert(name.clone(), vset);
            circumstances.push(EnsembleCircumstance {
                name,
                values,
                default,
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
                req_non_empty_str(om, "verdict")?.to_string()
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
            overrides.push(EnsembleOverride {
                name,
                circumstance,
                value,
                verdict,
                outside_scope,
            });
        }
    }
    Ok((circumstances, overrides))
}

fn validate_ensemble_tree(
    tid: &str,
    nodes: &[EnsembleNode],
    features: &[EnsembleFeature],
    feat_index: &BTreeMap<String, usize>,
) -> Result<(), JsonError> {
    let n = nodes.len();
    let mut has_parent = vec![false; n];
    for (i, node) in nodes.iter().enumerate() {
        if let EnsembleNode::Split { left, right, .. } = node {
            if *left <= i || *left >= n || *right <= i || *right >= n {
                return Err(JsonError(format!(
                    "tree '{}' node {} has invalid non-forward child links (left={}, right={}, nodes={})",
                    tid, i, left, right, n
                )));
            }
            if *left == *right || has_parent[*left] || has_parent[*right] {
                return Err(JsonError(format!(
                    "tree '{}' node {} shares a child link (left={}, right={}): not a valid tree",
                    tid, i, left, right
                )));
            }
            has_parent[*left] = true;
            has_parent[*right] = true;
        }
    }

    // Check max depth from root (node 0)
    fn check_depth(
        tid: &str,
        nodes: &[EnsembleNode],
        idx: usize,
        depth: usize,
    ) -> Result<(), JsonError> {
        if depth > MAX_ENSEMBLE_TREE_DEPTH {
            return Err(JsonError(format!(
                "tree '{}' exceeds maximum supported depth {}",
                tid, MAX_ENSEMBLE_TREE_DEPTH
            )));
        }
        if let EnsembleNode::Split { left, right, .. } = &nodes[idx] {
            check_depth(tid, nodes, *left, depth + 1)?;
            check_depth(tid, nodes, *right, depth + 1)?;
        }
        Ok(())
    }
    check_depth(tid, nodes, 0, 0)?;

    // Exact bottom-up monotone verification (matching grove's monotoneTree invariant)
    let any_monotone = features.iter().any(|f| f.monotone != 0);
    if any_monotone {
        let mut lo = vec![ExactRat::zero(); n];
        let mut hi = vec![ExactRat::zero(); n];
        for i in (0..n).rev() {
            match &nodes[i] {
                EnsembleNode::Leaf { value } => {
                    let r = ExactRat::parse_exact(value).map_err(JsonError)?;
                    lo[i] = r.clone();
                    hi[i] = r;
                }
                EnsembleNode::Split {
                    feature,
                    cmp,
                    left,
                    right,
                    ..
                } => {
                    lo[i] = if lo[*left] <= lo[*right] {
                        lo[*left].clone()
                    } else {
                        lo[*right].clone()
                    };
                    hi[i] = if hi[*left] >= hi[*right] {
                        hi[*left].clone()
                    } else {
                        hi[*right].clone()
                    };
                    let fidx = feat_index[feature];
                    let mono = features[fidx].monotone;
                    if mono != 0 {
                        // Left is the lower side for '<' / '<=', upper side for '>' / '>='
                        let (low_side, high_side) = if cmp == "<" || cmp == "<=" {
                            (*left, *right)
                        } else {
                            (*right, *left)
                        };
                        if mono > 0 && hi[low_side] > lo[high_side] {
                            return Err(JsonError(format!(
                                "tree '{}' node {} violates monotone +1 constraint on feature '{}'",
                                tid, i, feature
                            )));
                        }
                        if mono < 0 && lo[low_side] < hi[high_side] {
                            return Err(JsonError(format!(
                                "tree '{}' node {} violates monotone -1 constraint on feature '{}'",
                                tid, i, feature
                            )));
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Explicit float-to-exact quantization boundary importing a public `netstar-labs/grove` v1/v2 model JSON
/// into a validated, zero-float `graphula.ml.ensemble/v1` specification with provable rounding receipt.
pub fn import_grove_model(
    val: &JsonValue,
    opts: &GroveImportOptions,
) -> Result<EnsembleSpec, JsonError> {
    if opts.scale_decimals == 0 || opts.scale_decimals > 9 {
        return Err(JsonError(format!(
            "scale_decimals must be in 1..=9, got {}",
            opts.scale_decimals
        )));
    }
    let m = val.as_obj()?;
    let version = m
        .get("version")
        .ok_or_else(|| JsonError("grove model missing 'version'".to_string()))?
        .as_i128()?;
    if !(1..=2).contains(&version) {
        return Err(JsonError(format!(
            "unsupported grove model version {}; expected 1 or 2",
            version
        )));
    }

    let objective = match req_str(m, "objective")? {
        "binary" => EnsembleObjective::Binary,
        "multiclass" => EnsembleObjective::Multiclass,
        "regression" => EnsembleObjective::Regression,
        other => {
            return Err(JsonError(format!(
                "unsupported grove objective '{}'",
                other
            )))
        }
    };
    let num_class = m
        .get("num_class")
        .ok_or_else(|| JsonError("grove model missing 'num_class'".to_string()))?
        .as_i128()?;
    let num_feature = m
        .get("num_feature")
        .ok_or_else(|| JsonError("grove model missing 'num_feature'".to_string()))?
        .as_i128()?;
    if num_class < 1 {
        return Err(JsonError(format!("grove num_class {} < 1", num_class)));
    }
    if (objective == EnsembleObjective::Multiclass) != (num_class >= 2) {
        return Err(JsonError(format!(
            "grove objective '{}' mismatches num_class {}",
            objective.as_str(),
            num_class
        )));
    }
    if num_feature < 1 {
        return Err(JsonError(format!(
            "grove model must have at least 1 feature, got {}",
            num_feature
        )));
    }
    let num_class_u = usize::try_from(num_class)
        .map_err(|_| JsonError(format!("grove num_class {} out of range", num_class)))?;
    let num_feature_u = usize::try_from(num_feature)
        .map_err(|_| JsonError(format!("grove num_feature {} out of range", num_feature)))?;

    let base_arr = m
        .get("base")
        .ok_or_else(|| JsonError("grove model missing 'base'".to_string()))?
        .as_arr()?;
    if base_arr.len() != num_class_u {
        return Err(JsonError(format!(
            "grove base length {} != num_class {}",
            base_arr.len(),
            num_class_u
        )));
    }
    let mut base = Vec::with_capacity(num_class_u);
    let mut base_f64 = Vec::with_capacity(num_class_u);
    for bv in base_arr {
        let f = json_to_finite_f64(bv, "base")?;
        base_f64.push(f);
        base.push(quantize_f64_to_decimal(f, opts.scale_decimals)?);
    }

    let mut feature_names = Vec::with_capacity(num_feature_u);
    if let Some(fnv) = m.get("feature_names") {
        let arr = fnv.as_arr()?;
        for (i, item) in arr.iter().enumerate() {
            let s = item.as_str()?;
            if s.trim().is_empty() || s.contains('=') || s == "decision_margin" {
                return Err(JsonError(format!(
                    "grove feature_names[{}] '{}' is invalid or reserved",
                    i, s
                )));
            }
            feature_names.push(s.to_string());
        }
    }
    while feature_names.len() < num_feature_u {
        feature_names.push(format!("f{}", feature_names.len()));
    }
    if feature_names.len() > num_feature_u {
        return Err(JsonError(format!(
            "grove feature_names length {} > num_feature {}",
            feature_names.len(),
            num_feature_u
        )));
    }

    let mut classes = Vec::new();
    if let Some(cv) = m.get("classes") {
        for item in cv.as_arr()? {
            classes.push(item.as_str()?.to_string());
        }
    }
    match objective {
        EnsembleObjective::Binary => {
            if classes.is_empty() {
                classes = vec!["0".to_string(), "1".to_string()];
            } else if classes.len() != 2 {
                return Err(JsonError(format!(
                    "grove binary classes length {} != 2",
                    classes.len()
                )));
            }
        }
        EnsembleObjective::Multiclass => {
            if classes.is_empty() {
                classes = (0..num_class_u).map(|c| format!("class_{}", c)).collect();
            } else if classes.len() != num_class_u {
                return Err(JsonError(format!(
                    "grove multiclass classes length {} != num_class {}",
                    classes.len(),
                    num_class_u
                )));
            }
        }
        EnsembleObjective::Regression => {
            classes.clear();
        }
    }

    let mut monotone = vec![0i8; num_feature_u];
    if let Some(mv) = m.get("monotone") {
        if !matches!(mv, JsonValue::Null) {
            if objective == EnsembleObjective::Multiclass {
                return Err(JsonError(
                    "grove multiclass model cannot carry monotone constraints".to_string(),
                ));
            }
            let marr = mv.as_arr()?;
            if marr.len() != num_feature_u {
                return Err(JsonError(format!(
                    "grove monotone length {} != num_feature {}",
                    marr.len(),
                    num_feature_u
                )));
            }
            for (i, item) in marr.iter().enumerate() {
                let c = item.as_i128()?;
                if !(-1..=1).contains(&c) {
                    return Err(JsonError(format!(
                        "grove monotone[{}] = {} out of [-1, 1]",
                        i, c
                    )));
                }
                monotone[i] = c as i8;
            }
        }
    }

    let rounds_arr = m
        .get("rounds")
        .ok_or_else(|| JsonError("grove model missing 'rounds'".to_string()))?
        .as_arr()?;
    let total_trees = rounds_arr.len() * num_class_u;
    if total_trees == 0 {
        return Err(JsonError("grove model has zero trees".to_string()));
    }
    if total_trees > MAX_ENSEMBLE_TREES {
        return Err(JsonError(format!(
            "grove tree count {} exceeds MAX_ENSEMBLE_TREES ({})",
            total_trees, MAX_ENSEMBLE_TREES
        )));
    }

    let mut feat_split_min: Vec<Option<f64>> = vec![None; num_feature_u];
    let mut feat_split_max: Vec<Option<f64>> = vec![None; num_feature_u];
    let mut score_abs_bound = base_f64.iter().map(|b| b.abs()).fold(0.0f64, f64::max);

    let mut trees = Vec::with_capacity(total_trees);
    let mut total_nodes = 0usize;
    for (r_idx, rv) in rounds_arr.iter().enumerate() {
        let round = rv.as_arr()?;
        if round.len() != num_class_u {
            return Err(JsonError(format!(
                "grove round {} has {} trees, expected num_class {}",
                r_idx,
                round.len(),
                num_class_u
            )));
        }
        for (c_idx, tv) in round.iter().enumerate() {
            let tm = tv.as_obj()?;
            let nodes_arr = tm
                .get("nodes")
                .ok_or_else(|| {
                    JsonError(format!(
                        "grove round {} class {} missing 'nodes'",
                        r_idx, c_idx
                    ))
                })?
                .as_arr()?;
            if nodes_arr.is_empty() {
                return Err(JsonError(format!(
                    "grove round {} class {} has empty tree",
                    r_idx, c_idx
                )));
            }
            total_nodes += nodes_arr.len();
            if total_nodes > MAX_ENSEMBLE_NODES {
                return Err(JsonError(format!(
                    "grove total nodes {} exceeds MAX_ENSEMBLE_NODES ({})",
                    total_nodes, MAX_ENSEMBLE_NODES
                )));
            }

            let mut max_leaf_abs = 0.0f64;
            let mut nodes = Vec::with_capacity(nodes_arr.len());
            for (ni, nv) in nodes_arr.iter().enumerate() {
                let nm = nv.as_obj()?;
                let is_leaf = nm
                    .get("leaf")
                    .map(|v| v.as_bool())
                    .transpose()?
                    .unwrap_or(false);
                if is_leaf {
                    let v_f64 = match nm.get("v") {
                        Some(v) => json_to_finite_f64(v, "leaf value 'v'")?,
                        None => 0.0, // Go omitempty zero value
                    };
                    max_leaf_abs = max_leaf_abs.max(v_f64.abs());
                    nodes.push(EnsembleNode::Leaf {
                        value: quantize_f64_to_decimal(v_f64, opts.scale_decimals)?,
                    });
                } else {
                    // Go omitempty: feature 0 and threshold 0.0 may be omitted
                    let f_idx = match nm.get("f") {
                        Some(fv) => fv.as_i128()?,
                        None => 0,
                    };
                    let f_u = usize::try_from(f_idx).map_err(|_| {
                        JsonError(format!(
                            "grove round {} class {} node {} feature {} out of range [0, {})",
                            r_idx, c_idx, ni, f_idx, num_feature_u
                        ))
                    })?;
                    if f_u >= num_feature_u {
                        return Err(JsonError(format!(
                            "grove round {} class {} node {} feature {} out of range [0, {})",
                            r_idx, c_idx, ni, f_idx, num_feature_u
                        )));
                    }
                    let t_f64 = match nm.get("t") {
                        Some(tv) => json_to_finite_f64(tv, "split threshold 't'")?,
                        None => 0.0,
                    };
                    feat_split_min[f_u] = Some(match feat_split_min[f_u] {
                        Some(prev) => prev.min(t_f64),
                        None => t_f64,
                    });
                    feat_split_max[f_u] = Some(match feat_split_max[f_u] {
                        Some(prev) => prev.max(t_f64),
                        None => t_f64,
                    });
                    let left_i = nm
                        .get("l")
                        .ok_or_else(|| {
                            JsonError(format!(
                                "grove round {} class {} node {} missing 'l'",
                                r_idx, c_idx, ni
                            ))
                        })?
                        .as_i128()?;
                    let right_i = nm
                        .get("r")
                        .ok_or_else(|| {
                            JsonError(format!(
                                "grove round {} class {} node {} missing 'r'",
                                r_idx, c_idx, ni
                            ))
                        })?
                        .as_i128()?;
                    let left = usize::try_from(left_i).map_err(|_| {
                        JsonError(format!(
                            "grove round {} class {} node {} left link {} out of range",
                            r_idx, c_idx, ni, left_i
                        ))
                    })?;
                    let right = usize::try_from(right_i).map_err(|_| {
                        JsonError(format!(
                            "grove round {} class {} node {} right link {} out of range",
                            r_idx, c_idx, ni, right_i
                        ))
                    })?;
                    let dl = nm
                        .get("dl")
                        .map(|v| v.as_bool())
                        .transpose()?
                        .unwrap_or(false);
                    nodes.push(EnsembleNode::Split {
                        feature: feature_names[f_u].clone(),
                        cmp: "<=".to_string(),
                        threshold: quantize_f64_to_decimal(t_f64, opts.scale_decimals)?,
                        left,
                        right,
                        default_left: dl,
                    });
                }
            }
            score_abs_bound += max_leaf_abs;
            let tid = if num_class_u == 1 {
                format!("r{}", r_idx)
            } else {
                format!("r{}_c{}", r_idx, c_idx)
            };
            trees.push(EnsembleTree {
                id: tid,
                class_index: c_idx,
                nodes,
            });
        }
    }

    // Build feature bounds from grove `ranges` when available, else padded split extent.
    let mut features = Vec::with_capacity(num_feature_u);
    let ranges_opt = m.get("ranges").filter(|&v| !matches!(v, JsonValue::Null));
    let ranges_arr = match ranges_opt {
        Some(rv) => {
            let arr = rv.as_arr()?;
            if arr.len() != num_feature_u {
                return Err(JsonError(format!(
                    "grove ranges length {} != num_feature {}",
                    arr.len(),
                    num_feature_u
                )));
            }
            Some(arr)
        }
        None => None,
    };

    for f_u in 0..num_feature_u {
        let (lo_f, hi_f) = if let Some(rarr) = ranges_arr {
            let rm = rarr[f_u].as_obj()?;
            let seen = rm
                .get("seen")
                .map(|v| v.as_i128())
                .transpose()?
                .unwrap_or(0);
            if seen > 0 {
                let lo = rm
                    .get("lo")
                    .map(|v| json_to_finite_f64(v, "range.lo"))
                    .transpose()?
                    .unwrap_or(0.0);
                let hi = rm
                    .get("hi")
                    .map(|v| json_to_finite_f64(v, "range.hi"))
                    .transpose()?
                    .unwrap_or(0.0);
                if lo <= hi {
                    (lo, hi)
                } else {
                    (hi, lo)
                }
            } else {
                fallback_range(feat_split_min[f_u], feat_split_max[f_u])
            }
        } else {
            fallback_range(feat_split_min[f_u], feat_split_max[f_u])
        };

        // Ensure [lo, hi] strictly encloses split thresholds when grove had no range metadata
        let (eff_lo, eff_hi) = if (hi_f - lo_f).abs() == 0.0 {
            (lo_f, hi_f + 1.0)
        } else {
            (lo_f, hi_f)
        };
        let lo_s = quantize_f64_to_decimal(eff_lo, opts.scale_decimals)?;
        let hi_s = quantize_f64_to_decimal(eff_hi, opts.scale_decimals)?;
        let lo_r = ExactRat::parse_exact(&lo_s).map_err(JsonError)?;
        let hi_r = ExactRat::parse_exact(&hi_s).map_err(JsonError)?;
        let (final_lo, final_hi) = if lo_r <= hi_r {
            (lo_s, hi_s)
        } else {
            (hi_s, lo_s)
        };
        let mid_r = ExactRat::parse_exact(&final_lo)
            .map_err(JsonError)?
            .add(&ExactRat::parse_exact(&final_hi).map_err(JsonError)?)
            .div(&ExactRat::from_int(2))
            .map_err(JsonError)?;
        features.push(EnsembleFeature {
            name: feature_names[f_u].clone(),
            unit: "feature".to_string(),
            min: final_lo,
            max: final_hi,
            default: mid_r.to_decimal_approx(opts.scale_decimals as usize),
            monotone: monotone[f_u],
        });
    }

    let margin = match opts.margin {
        Some(ref ms) => {
            let _ = ExactRat::parse_exact(ms).map_err(JsonError)?;
            ms.clone()
        }
        None => "0".to_string(),
    };
    let margin_r = ExactRat::parse_exact(&margin).map_err(JsonError)?;
    let bound_int = (score_abs_bound.ceil() as i128).max(10) + 5;
    let mut margin_min_r = ExactRat::from_int(-bound_int);
    let mut margin_max_r = ExactRat::from_int(bound_int);
    if margin_r < margin_min_r {
        margin_min_r = margin_r.sub(&ExactRat::from_int(1));
    }
    if margin_r > margin_max_r {
        margin_max_r = margin_r.add(&ExactRat::from_int(1));
    }

    let source_hash = m
        .get("hash")
        .and_then(|v| v.as_str().ok())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());

    let id = opts.id.clone().unwrap_or_else(|| match source_hash {
        Some(ref h) if h.len() >= 12 => format!("grove-{}", &h[..12]),
        _ => format!("grove-{}-ensemble", objective.as_str()),
    });
    let title = opts
        .title
        .clone()
        .unwrap_or_else(|| format!("Imported grove {} ensemble ({})", objective.as_str(), id));

    if objective == EnsembleObjective::Regression && opts.overrides.iter().any(|o| !o.outside_scope)
    {
        return Err(JsonError(
            "regression ensemble only supports outside_scope overrides (no symbolic verdict node)"
                .to_string(),
        ));
    }

    // Exact provable worst-case quantization error bound per class:
    // base + rounds_arr.len() trees, each rounded to <= 1 / (2 * 10^scale_decimals)
    let summands = (1 + rounds_arr.len()) as u128;
    let denom = 2u128 * 10u128.pow(opts.scale_decimals);
    let err_bound = ExactRat::from_u128_ratio(summands, denom)
        .map_err(JsonError)?
        .to_exact_string();

    let spec = EnsembleSpec {
        id,
        title,
        description: format!(
            "Exact rational ensemble imported from netstar-labs/grove v{} ({} trees, scale 10^-{})",
            version, total_trees, opts.scale_decimals
        ),
        objective,
        classes,
        base,
        margin,
        margin_min: margin_min_r.to_exact_string(),
        margin_max: margin_max_r.to_exact_string(),
        enforce_training_ranges: opts.enforce_training_ranges,
        features,
        circumstances: opts.circumstances.clone(),
        overrides: opts.overrides.clone(),
        trees,
        provenance: Some(EnsembleProvenance {
            source_format: format!("netstar-labs/grove/v{}", version),
            source_hash,
            scale_decimals: Some(opts.scale_decimals),
            max_score_error_bound: Some(err_bound),
            tree_count: total_trees,
            node_count: total_nodes,
        }),
    };

    // Round-trip through strict validator to verify DAG, monotone, and exact scalar invariants.
    let as_json = ensemble_to_json(&spec);
    parse_ensemble_spec(&as_json)
}

fn fallback_range(min_opt: Option<f64>, max_opt: Option<f64>) -> (f64, f64) {
    match (min_opt, max_opt) {
        (Some(lo), Some(hi)) => {
            let pad = ((hi - lo).abs() * 0.1).max(1.0);
            (lo - pad, hi + pad)
        }
        _ => (0.0, 1.0),
    }
}

fn json_to_finite_f64(val: &JsonValue, label: &str) -> Result<f64, JsonError> {
    let f = match val {
        JsonValue::Int(n) => *n as f64,
        JsonValue::RawFloat(s) => s
            .parse::<f64>()
            .map_err(|_| JsonError(format!("invalid float in {}: '{}'", label, s)))?,
        _ => return Err(JsonError(format!("expected numeric value in {}", label))),
    };
    if !f.is_finite() {
        return Err(JsonError(format!("non-finite float in {}", label)));
    }
    Ok(f)
}

/// Exact IEEE-754 `f64` to fixed `10^-decimals` decimal string quantization using exact bit
/// decomposition and single integer round-half-away-from-zero (`ExactUint`, zero `f64` scaling
/// and zero double rounding). Guarantees `|q(v) - v| <= 1 / (2 * 10^decimals)` for every accepted
/// finite input.
pub fn quantize_f64_to_decimal(v: f64, decimals: u32) -> Result<String, JsonError> {
    if !v.is_finite() {
        return Err(JsonError("cannot quantize non-finite float".to_string()));
    }
    if decimals > 9 {
        return Err(JsonError(format!(
            "scale_decimals {} exceeds maximum 9",
            decimals
        )));
    }
    let bits = v.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac_bits = bits & 0x000f_ffff_ffff_ffff;
    if exp_bits == 0 && frac_bits == 0 {
        return Ok("0".to_string());
    }
    let (mantissa, exp2) = if exp_bits == 0 {
        (frac_bits, -1074i32)
    } else {
        ((1u64 << 52) | frac_bits, exp_bits - 1075)
    };

    // Fast magnitude bounds:
    // - If exp2 > 8, normal mantissa >= 2^52 => |v| >= 2^60 > 10^18, always overflows.
    // - If exp2 < -85, |v| * 10^9 < 2^53 * 2^-85 * 10^9 < 0.25 < 0.5, always rounds to 0.
    if exp2 > 8 {
        return Err(JsonError(format!(
            "float '{}' overflows exact quantization range at 10^-{}",
            v, decimals
        )));
    }
    if exp2 < -85 {
        return Ok("0".to_string());
    }

    let scaled_num = ExactUint::from_u64(mantissa).mul(&ExactUint::pow10(decimals as usize));
    let rounded = if exp2 >= 0 {
        scaled_num.shl(exp2 as usize)
    } else {
        let shift = (-exp2) as usize;
        // Exact round-half-away-from-zero: floor((scaled_num / 2^shift) + 1/2)
        // = (scaled_num + 2^(shift - 1)) >> shift
        scaled_num.add(&ExactUint::pow2(shift - 1)).shr(shift)
    };

    const MAX_QUANTIZED_UNITS: u128 = 1_000_000_000_000_000_000;
    let abs = match rounded.to_u128() {
        Some(u) if u <= MAX_QUANTIZED_UNITS => u,
        _ => {
            return Err(JsonError(format!(
                "float '{}' overflows exact quantization range at 10^-{}",
                v, decimals
            )));
        }
    };
    if abs == 0 {
        return Ok("0".to_string());
    }
    let pow10 = 10u128.pow(decimals);
    let whole = abs / pow10;
    let frac = abs % pow10;
    if frac == 0 {
        return Ok(if neg {
            format!("-{}", whole)
        } else {
            whole.to_string()
        });
    }
    let frac_padded = format!("{:0width$}", frac, width = decimals as usize);
    let trimmed = frac_padded.trim_end_matches('0');
    Ok(if neg {
        format!("-{}.{}", whole, trimmed)
    } else {
        format!("{}.{}", whole, trimmed)
    })
}

/// Serializes an `EnsembleSpec` into canonical zero-float `graphula.ml.ensemble/v1` JSON.
pub fn ensemble_to_json(spec: &EnsembleSpec) -> JsonValue {
    let features = spec
        .features
        .iter()
        .map(|f| {
            let mut pairs = vec![
                ("name", jstr(&f.name)),
                ("unit", jstr(&f.unit)),
                ("min", jstr(&f.min)),
                ("max", jstr(&f.max)),
                ("default", jstr(&f.default)),
            ];
            if f.monotone != 0 {
                pairs.push(("monotone", JsonValue::Int(f.monotone as i128)));
            }
            obj(pairs)
        })
        .collect();

    let trees = spec
        .trees
        .iter()
        .map(|t| {
            let nodes = t
                .nodes
                .iter()
                .map(|nd| match nd {
                    EnsembleNode::Leaf { value } => obj(vec![
                        ("leaf", JsonValue::Bool(true)),
                        ("value", jstr(value)),
                    ]),
                    EnsembleNode::Split {
                        feature,
                        cmp,
                        threshold,
                        left,
                        right,
                        default_left,
                    } => obj(vec![
                        ("feature", jstr(feature)),
                        ("cmp", jstr(cmp)),
                        ("threshold", jstr(threshold)),
                        ("left", JsonValue::Int(*left as i128)),
                        ("right", JsonValue::Int(*right as i128)),
                        ("default_left", JsonValue::Bool(*default_left)),
                    ]),
                })
                .collect();
            obj(vec![
                ("id", jstr(&t.id)),
                ("class_index", JsonValue::Int(t.class_index as i128)),
                ("nodes", JsonValue::Array(nodes)),
            ])
        })
        .collect();

    let mut pairs = vec![
        ("schema", jstr(ENSEMBLE_SCHEMA_V1)),
        ("id", jstr(&spec.id)),
        ("title", jstr(&spec.title)),
        ("description", jstr(&spec.description)),
        ("objective", jstr(spec.objective.as_str())),
        (
            "base",
            JsonValue::Array(spec.base.iter().map(jstr).collect()),
        ),
        ("margin", jstr(&spec.margin)),
        ("margin_min", jstr(&spec.margin_min)),
        ("margin_max", jstr(&spec.margin_max)),
        (
            "enforce_training_ranges",
            JsonValue::Bool(spec.enforce_training_ranges),
        ),
        ("features", JsonValue::Array(features)),
        ("trees", JsonValue::Array(trees)),
    ];
    if !spec.classes.is_empty() {
        pairs.push((
            "classes",
            JsonValue::Array(spec.classes.iter().map(jstr).collect()),
        ));
    }
    if !spec.circumstances.is_empty() {
        pairs.push((
            "circumstances",
            JsonValue::Array(
                spec.circumstances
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
                    .collect(),
            ),
        ));
    }
    if !spec.overrides.is_empty() {
        pairs.push((
            "overrides",
            JsonValue::Array(
                spec.overrides
                    .iter()
                    .map(|ov| {
                        let mut op = vec![
                            ("name", jstr(&ov.name)),
                            ("circumstance", jstr(&ov.circumstance)),
                            ("value", jstr(&ov.value)),
                            ("outside_scope", JsonValue::Bool(ov.outside_scope)),
                        ];
                        if !ov.outside_scope {
                            op.push(("verdict", jstr(&ov.verdict)));
                        }
                        obj(op)
                    })
                    .collect(),
            ),
        ));
    }
    if let Some(ref prov) = spec.provenance {
        let mut pp = vec![
            ("source_format", jstr(&prov.source_format)),
            ("tree_count", JsonValue::Int(prov.tree_count as i128)),
            ("node_count", JsonValue::Int(prov.node_count as i128)),
        ];
        if let Some(ref h) = prov.source_hash {
            pp.push(("source_hash", jstr(h)));
        }
        if let Some(sd) = prov.scale_decimals {
            pp.push(("scale_decimals", JsonValue::Int(sd as i128)));
        }
        if let Some(ref eb) = prov.max_score_error_bound {
            pp.push(("max_score_error_bound", jstr(eb)));
        }
        pairs.push(("provenance", obj(pp)));
    }
    obj(pairs)
}

/// Compiles a validated `graphula.ml.ensemble/v1` specification into a canonical `graphula/v1` graph.
/// Uses balanced binary-tree summation over tree DAG nodes so JSON nesting depth stays O(log T).
pub fn compile_ensemble_to_graphula_v1(spec: &EnsembleSpec) -> JsonValue {
    let mut params: Vec<JsonValue> = spec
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
    if spec.objective == EnsembleObjective::Binary {
        params.push(obj(vec![
            ("name", jstr("decision_margin")),
            ("unit", jstr("log_odds")),
            ("min", jstr(&spec.margin_min)),
            ("max", jstr(&spec.margin_max)),
            ("default", jstr(&spec.margin)),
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

    let range_oos_cond: Option<JsonValue> = if spec.enforce_training_ranges {
        let mut checks = Vec::with_capacity(spec.features.len() * 2);
        for f in &spec.features {
            checks.push(obj(vec![
                ("op", jstr("cmp")),
                ("cmp", jstr("<")),
                (
                    "lhs",
                    obj(vec![("op", jstr("param")), ("name", jstr(&f.name))]),
                ),
                (
                    "rhs",
                    obj(vec![("op", jstr("const")), ("value", jstr(&f.min))]),
                ),
            ]));
            checks.push(obj(vec![
                ("op", jstr("cmp")),
                ("cmp", jstr(">")),
                (
                    "lhs",
                    obj(vec![("op", jstr("param")), ("name", jstr(&f.name))]),
                ),
                (
                    "rhs",
                    obj(vec![("op", jstr("const")), ("value", jstr(&f.max))]),
                ),
            ]));
        }
        Some(obj(vec![
            ("op", jstr("or")),
            ("args", JsonValue::Array(checks)),
        ]))
    } else {
        None
    };

    let mut nodes = Vec::new();
    let num_channels = spec.base.len();
    let mut channel_terms: Vec<Vec<JsonValue>> = (0..num_channels)
        .map(|c| {
            vec![obj(vec![
                ("op", jstr("const")),
                ("value", jstr(&spec.base[c])),
            ])]
        })
        .collect();

    for (ti, tree) in spec.trees.iter().enumerate() {
        let node_id = format!("tree_{}", ti);
        let expr = compile_indexed_tree(&tree.id, &tree.nodes, 0);
        nodes.push(obj(vec![
            ("id", jstr(&node_id)),
            (
                "description",
                jstr(format!("Additive ensemble tree {}", tree.id)),
            ),
            (
                "citations",
                JsonValue::Array(vec![jstr(format!("{}#{}", spec.id, tree.id))]),
            ),
            ("expr", expr),
        ]));
        channel_terms[tree.class_index]
            .push(obj(vec![("op", jstr("ref")), ("node", jstr(&node_id))]));
    }

    let score_node_ids: Vec<String> = if num_channels == 1 {
        vec!["raw_score".to_string()]
    } else {
        (0..num_channels)
            .map(|c| format!("raw_score_{}", c))
            .collect()
    };

    for (c, terms) in channel_terms.into_iter().enumerate() {
        let summed = balanced_add(terms);
        let guarded_ranges = if let Some(ref rc) = range_oos_cond {
            obj(vec![
                ("op", jstr("when")),
                ("label", jstr("training_range_guard")),
                ("cond", rc.clone()),
                (
                    "then",
                    obj(vec![
                        ("op", jstr("outside_scope")),
                        ("boundary", jstr("feature outside training range")),
                    ]),
                ),
                ("else", summed),
            ])
        } else {
            summed
        };
        let guarded_missing = obj(vec![
            ("op", jstr("when")),
            ("label", jstr("features_missing")),
            ("cond", missing_cond.clone()),
            (
                "then",
                obj(vec![
                    ("op", jstr("unresolved")),
                    ("missing", jstr("ensemble input feature")),
                ]),
            ),
            ("else", guarded_ranges),
        ]);
        let final_score = wrap_outside_scope_overrides(guarded_missing, &spec.overrides);
        nodes.push(obj(vec![
            ("id", jstr(&score_node_ids[c])),
            (
                "description",
                jstr(format!("Exact additive raw ensemble score (channel {})", c)),
            ),
            (
                "citations",
                JsonValue::Array(vec![jstr(format!("{}#score-{}", spec.id, c))]),
            ),
            ("expr", final_score),
        ]));
    }

    if spec.objective != EnsembleObjective::Regression {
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
        // Epistemic & training-range guards run AFTER hard safety overrides so missing or
        // out-of-range features can never bypass a hard circumstance override (e.g. blocklist).
        cases.push(obj(vec![
            ("name", jstr("verdict_features_missing")),
            ("cond", missing_cond.clone()),
            (
                "then",
                obj(vec![
                    ("op", jstr("unresolved")),
                    ("missing", jstr("ensemble input feature")),
                ]),
            ),
        ]));
        if let Some(ref rc) = range_oos_cond {
            cases.push(obj(vec![
                ("name", jstr("verdict_training_range_guard")),
                ("cond", rc.clone()),
                (
                    "then",
                    obj(vec![
                        ("op", jstr("outside_scope")),
                        ("boundary", jstr("feature outside training range")),
                    ]),
                ),
            ]));
        }

        let verdict_body = match spec.objective {
            EnsembleObjective::Binary => {
                cases.push(obj(vec![
                    ("name", jstr("positive_margin_cut")),
                    (
                        "cond",
                        obj(vec![
                            ("op", jstr("cmp")),
                            ("cmp", jstr(">=")),
                            (
                                "lhs",
                                obj(vec![("op", jstr("ref")), ("node", jstr("raw_score"))]),
                            ),
                            (
                                "rhs",
                                obj(vec![
                                    ("op", jstr("param")),
                                    ("name", jstr("decision_margin")),
                                ]),
                            ),
                        ]),
                    ),
                    (
                        "then",
                        obj(vec![("op", jstr("sym")), ("value", jstr(&spec.classes[1]))]),
                    ),
                ]));
                obj(vec![
                    ("op", jstr("first_match")),
                    ("label", jstr("ensemble_verdict")),
                    ("cases", JsonValue::Array(cases)),
                    (
                        "default",
                        obj(vec![("op", jstr("sym")), ("value", jstr(&spec.classes[0]))]),
                    ),
                ])
            }
            EnsembleObjective::Multiclass => {
                // Exact lowest-index tie-breaking argmax (matching grove's argmax):
                // class c wins iff score_c > score_j for j < c and score_c >= score_j for j > c.
                for c in 0..spec.classes.len().saturating_sub(1) {
                    let mut cmps = Vec::new();
                    for j in 0..spec.classes.len() {
                        if j == c {
                            continue;
                        }
                        let cmp_op = if j < c { ">" } else { ">=" };
                        cmps.push(obj(vec![
                            ("op", jstr("cmp")),
                            ("cmp", jstr(cmp_op)),
                            (
                                "lhs",
                                obj(vec![
                                    ("op", jstr("ref")),
                                    ("node", jstr(&score_node_ids[c])),
                                ]),
                            ),
                            (
                                "rhs",
                                obj(vec![
                                    ("op", jstr("ref")),
                                    ("node", jstr(&score_node_ids[j])),
                                ]),
                            ),
                        ]));
                    }
                    let cond = if cmps.len() == 1 {
                        cmps.pop().unwrap()
                    } else {
                        obj(vec![("op", jstr("and")), ("args", JsonValue::Array(cmps))])
                    };
                    cases.push(obj(vec![
                        ("name", jstr(format!("argmax_class_{}", c))),
                        ("cond", cond),
                        (
                            "then",
                            obj(vec![("op", jstr("sym")), ("value", jstr(&spec.classes[c]))]),
                        ),
                    ]));
                }
                let last_class = spec.classes.last().unwrap();
                obj(vec![
                    ("op", jstr("first_match")),
                    ("label", jstr("ensemble_verdict")),
                    ("cases", JsonValue::Array(cases)),
                    (
                        "default",
                        obj(vec![("op", jstr("sym")), ("value", jstr(last_class))]),
                    ),
                ])
            }
            EnsembleObjective::Regression => unreachable!(),
        };

        let final_verdict = wrap_outside_scope_overrides(verdict_body, &spec.overrides);
        nodes.push(obj(vec![
            ("id", jstr("verdict")),
            ("description", jstr("Exact ensemble classification verdict")),
            (
                "citations",
                JsonValue::Array(vec![jstr(format!("{}#verdict", spec.id))]),
            ),
            ("expr", final_verdict),
        ]));
    }

    obj(vec![
        ("schema", jstr(GRAPHULA_SCHEMA_V1)),
        ("id", jstr(&spec.id)),
        ("title", jstr(&spec.title)),
        ("description", jstr(&spec.description)),
        ("domain", jstr("ml-tree-ensemble")),
        ("params", JsonValue::Array(params)),
        ("circumstances", JsonValue::Array(circumstances)),
        ("nodes", JsonValue::Array(nodes)),
    ])
}

fn wrap_outside_scope_overrides(mut expr: JsonValue, overrides: &[EnsembleOverride]) -> JsonValue {
    for ov in overrides.iter().rev().filter(|o| o.outside_scope) {
        expr = obj(vec![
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
            ("else", expr),
        ]);
    }
    expr
}

fn balanced_add(mut terms: Vec<JsonValue>) -> JsonValue {
    if terms.is_empty() {
        return obj(vec![("op", jstr("const")), ("value", jstr("0"))]);
    }
    while terms.len() > 1 {
        let mut next = Vec::with_capacity(terms.len().div_ceil(2));
        let mut iter = terms.into_iter();
        while let Some(a) = iter.next() {
            if let Some(b) = iter.next() {
                next.push(obj(vec![("op", jstr("add")), ("lhs", a), ("rhs", b)]));
            } else {
                next.push(a);
            }
        }
        terms = next;
    }
    terms.pop().unwrap()
}

fn compile_indexed_tree(tid: &str, nodes: &[EnsembleNode], idx: usize) -> JsonValue {
    match &nodes[idx] {
        EnsembleNode::Leaf { value } => obj(vec![("op", jstr("const")), ("value", jstr(value))]),
        EnsembleNode::Split {
            feature,
            cmp,
            threshold,
            left,
            right,
            ..
        } => obj(vec![
            ("op", jstr("when")),
            ("label", jstr(format!("{}_n{}", tid, idx))),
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
            ("then", compile_indexed_tree(tid, nodes, *left)),
            ("else", compile_indexed_tree(tid, nodes, *right)),
        ]),
    }
}

/// Evaluates an `EnsembleSpec` directly in exact arbitrary-precision `ExactRat` arithmetic.
/// Useful for cell-level verification and exact scoring without subprocess overhead.
pub fn eval_ensemble_exact(
    spec: &EnsembleSpec,
    params: &BTreeMap<String, ExactRat>,
    circumstances: &BTreeMap<String, String>,
) -> Result<(Vec<ExactRat>, String), String> {
    // Unified precedence matching compiled graphula/v1:
    // 1. outside_scope circumstance overrides
    // 2. hard non-outside_scope circumstance overrides (non-regression)
    // 3. missing required feature -> <unresolved>
    // 4. enforce_training_ranges -> <outside_scope>
    // 5. additive tree scores + margin cut / argmax
    for ov in spec.overrides.iter().filter(|o| o.outside_scope) {
        if circumstances.get(&ov.circumstance).map(|s| s.as_str()) == Some(ov.value.as_str()) {
            return Ok((Vec::new(), "<outside_scope>".to_string()));
        }
    }
    if spec.objective != EnsembleObjective::Regression {
        for ov in spec.overrides.iter().filter(|o| !o.outside_scope) {
            if circumstances.get(&ov.circumstance).map(|s| s.as_str()) == Some(ov.value.as_str()) {
                return Ok((Vec::new(), ov.verdict.clone()));
            }
        }
    }
    for f in &spec.features {
        if !params.contains_key(&f.name) {
            return Ok((Vec::new(), "<unresolved>".to_string()));
        }
    }
    if spec.enforce_training_ranges {
        for f in &spec.features {
            let v = &params[&f.name];
            let lo = ExactRat::parse_exact(&f.min)?;
            let hi = ExactRat::parse_exact(&f.max)?;
            if v < &lo || v > &hi {
                return Ok((Vec::new(), "<outside_scope>".to_string()));
            }
        }
    }

    let mut scores = Vec::with_capacity(spec.base.len());
    for b in &spec.base {
        scores.push(ExactRat::parse_exact(b)?);
    }
    for tree in &spec.trees {
        let mut idx = 0usize;
        loop {
            match &tree.nodes[idx] {
                EnsembleNode::Leaf { value } => {
                    scores[tree.class_index] =
                        scores[tree.class_index].add(&ExactRat::parse_exact(value)?);
                    break;
                }
                EnsembleNode::Split {
                    feature,
                    cmp,
                    threshold,
                    left,
                    right,
                    ..
                } => {
                    let v = &params[feature];
                    let t = ExactRat::parse_exact(threshold)?;
                    let go_left = cmp_exact(v, cmp, &t);
                    idx = if go_left { *left } else { *right };
                }
            }
        }
    }

    let verdict = match spec.objective {
        EnsembleObjective::Binary => {
            let margin = params
                .get("decision_margin")
                .cloned()
                .unwrap_or(ExactRat::parse_exact(&spec.margin)?);
            if scores[0] >= margin {
                spec.classes[1].clone()
            } else {
                spec.classes[0].clone()
            }
        }
        EnsembleObjective::Multiclass => {
            let mut best = 0usize;
            for c in 1..scores.len() {
                if scores[c] > scores[best] {
                    best = c;
                }
            }
            spec.classes[best].clone()
        }
        EnsembleObjective::Regression => scores[0].to_exact_string(),
    };
    Ok((scores, verdict))
}

fn cmp_exact(v: &ExactRat, cmp: &str, t: &ExactRat) -> bool {
    match cmp {
        "<" => v < t,
        "<=" => v <= t,
        ">" => v > t,
        ">=" => v >= t,
        _ => false,
    }
}

/// Fast exact 2D pairwise interaction audit over an `EnsembleSpec` using per-tree active-split pruning
/// and exact `ExactRat` 2D rectangle difference arrays + prefix sums (`O(T * active_leaves + nx * ny)`).
/// Detects `joint_only_verdicts` (verdicts reachable in 2D that neither 1D slice reaches) and reports
/// the exact cheapest normalized L1 2D counterfactual witness from the nominal point.
pub fn audit_ensemble_pairwise(
    spec: &EnsembleSpec,
    axis_x: &str,
    axis_y: &str,
    fixed_params: &[(String, String)],
    fixed_circumstances: &[(String, String)],
) -> Result<JsonValue, String> {
    if axis_x == axis_y {
        return Err(format!(
            "pairwise audit requires two distinct axes, got '{}' twice",
            axis_x
        ));
    }
    let fx = spec
        .features
        .iter()
        .find(|f| f.name == axis_x)
        .ok_or_else(|| format!("axis_x '{}' is not a feature of {}", axis_x, spec.id))?;
    let fy = spec
        .features
        .iter()
        .find(|f| f.name == axis_y)
        .ok_or_else(|| format!("axis_y '{}' is not a feature of {}", axis_y, spec.id))?;

    let mut circ_map = BTreeMap::new();
    let mut circ_allowed: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for c in &spec.circumstances {
        circ_map.insert(c.name.clone(), c.default.clone());
        circ_allowed.insert(c.name.clone(), c.values.iter().cloned().collect());
    }
    let mut missing_circs = BTreeSet::new();
    for (k, v) in fixed_circumstances {
        let Some(allowed) = circ_allowed.get(k) else {
            return Err(format!(
                "unknown circumstance '{}' for ensemble {}",
                k, spec.id
            ));
        };
        if v == "missing" {
            missing_circs.insert(k.clone());
            circ_map.remove(k);
        } else if !allowed.contains(v) {
            return Err(format!(
                "invalid value '{}' for circumstance '{}' on ensemble {}",
                v, k, spec.id
            ));
        } else {
            circ_map.insert(k.clone(), v.clone());
        }
    }

    let pruned_response = |verdict: &str| {
        obj(vec![
            ("schema", jstr(ENSEMBLE_AUDIT_SCHEMA_V1)),
            ("graph_id", jstr(&spec.id)),
            ("axis_x", jstr(axis_x)),
            ("axis_y", jstr(axis_y)),
            ("override_pruned", JsonValue::Bool(true)),
            ("override_verdict", jstr(verdict)),
            ("cell_count", JsonValue::Int(1)),
            ("x_threshold_count", JsonValue::Int(0)),
            ("y_threshold_count", JsonValue::Int(0)),
            ("flip_edges", JsonValue::Int(0)),
            ("joint_only_verdicts", JsonValue::Array(Vec::new())),
            ("cheapest_2d_flip", JsonValue::Null),
        ])
    };

    // Check overrides in exact compiled precedence order (handling missing override circumstances fail-closed)
    for ov in spec.overrides.iter().filter(|o| o.outside_scope) {
        if missing_circs.contains(&ov.circumstance) {
            return Ok(pruned_response("<unresolved>"));
        }
        if circ_map.get(&ov.circumstance).map(|s| s.as_str()) == Some(ov.value.as_str()) {
            return Ok(pruned_response("<outside_scope>"));
        }
    }
    if spec.objective != EnsembleObjective::Regression {
        for ov in spec.overrides.iter().filter(|o| !o.outside_scope) {
            if missing_circs.contains(&ov.circumstance) {
                return Ok(pruned_response("<unresolved>"));
            }
            if circ_map.get(&ov.circumstance).map(|s| s.as_str()) == Some(ov.value.as_str()) {
                return Ok(pruned_response(&ov.verdict));
            }
        }
    }

    let mut param_vals = BTreeMap::new();
    let mut feat_names = BTreeSet::new();
    for f in &spec.features {
        param_vals.insert(f.name.clone(), ExactRat::parse_exact(&f.default)?);
        feat_names.insert(f.name.clone());
    }
    let mut margin_val = ExactRat::parse_exact(&spec.margin)?;
    for (k, v) in fixed_params {
        if k == "decision_margin" {
            if spec.objective != EnsembleObjective::Binary {
                return Err(format!(
                    "parameter 'decision_margin' is only valid on binary ensembles (got {})",
                    spec.objective.as_str()
                ));
            }
            if v == "missing" {
                return Ok(pruned_response("<unresolved>"));
            }
            margin_val = ExactRat::parse_exact(v)?;
        } else if feat_names.contains(k) {
            if v == "missing" {
                if k == axis_x || k == axis_y {
                    return Err(format!(
                        "swept axis '{}' cannot be set to 'missing' in audit-ensemble",
                        k
                    ));
                }
                return Ok(pruned_response("<unresolved>"));
            }
            param_vals.insert(k.clone(), ExactRat::parse_exact(v)?);
        } else {
            return Err(format!(
                "unknown parameter '{}' for ensemble {}",
                k, spec.id
            ));
        }
    }

    // If enforce_training_ranges is enabled, check fixed non-axis features against declared ranges
    if spec.enforce_training_ranges {
        for f in &spec.features {
            if f.name == axis_x || f.name == axis_y {
                continue;
            }
            let v = &param_vals[&f.name];
            let lo = ExactRat::parse_exact(&f.min)?;
            let hi = ExactRat::parse_exact(&f.max)?;
            if v < &lo || v > &hi {
                return Ok(pruned_response("<outside_scope>"));
            }
        }
    }

    let min_x = ExactRat::parse_exact(&fx.min)?;
    let max_x = ExactRat::parse_exact(&fx.max)?;
    let min_y = ExactRat::parse_exact(&fy.min)?;
    let max_y = ExactRat::parse_exact(&fy.max)?;
    let nom_x = param_vals[axis_x].clone();
    let nom_y = param_vals[axis_y].clone();
    if nom_x < min_x || nom_x > max_x {
        return Err(format!(
            "nominal value {} for axis_x '{}' is outside declared range [{}, {}]",
            nom_x, axis_x, min_x, max_x
        ));
    }
    if nom_y < min_y || nom_y > max_y {
        return Err(format!(
            "nominal value {} for axis_y '{}' is outside declared range [{}, {}]",
            nom_y, axis_y, min_y, max_y
        ));
    }

    // 1. Collect active thresholds along axis_x and axis_y under fixed context (per-tree active pruning)
    let mut x_cuts = BTreeSet::new();
    let mut y_cuts = BTreeSet::new();
    for tree in &spec.trees {
        collect_active_thresholds(
            &tree.nodes,
            0,
            axis_x,
            axis_y,
            &param_vals,
            &min_x,
            &max_x,
            &min_y,
            &max_y,
            &mut x_cuts,
            &mut y_cuts,
        )?;
    }

    // Build exact elementary 1D buckets:
    // For cuts [c0, c1, ...], we track both open intervals and exact cut points so <, <=, >, >= are 100% exact!
    let x_cells = build_axis_cells(&min_x, &max_x, &x_cuts);
    let y_cells = build_axis_cells(&min_y, &max_y, &y_cuts);
    let nx = x_cells.len();
    let ny = y_cells.len();
    let total_cells = nx
        .checked_mul(ny)
        .ok_or_else(|| "pairwise grid size overflow".to_string())?;
    if total_cells > MAX_PAIRWISE_GRID_CELLS {
        return Err(format!(
            "pairwise grid {}x{} = {} exceeds MAX_PAIRWISE_GRID_CELLS ({})",
            nx, ny, total_cells, MAX_PAIRWISE_GRID_CELLS
        ));
    }

    // 2. Exact 2D difference array per score channel
    let num_ch = spec.base.len();
    let stride = ny + 1;
    let mut diff: Vec<Vec<ExactRat>> = (0..num_ch)
        .map(|_| vec![ExactRat::zero(); (nx + 1) * stride])
        .collect();

    for tree in &spec.trees {
        let ch = tree.class_index;
        accumulate_tree_diff(
            &tree.nodes,
            0,
            axis_x,
            axis_y,
            &param_vals,
            &x_cells,
            &y_cells,
            0,
            nx,
            0,
            ny,
            stride,
            &mut diff[ch],
        )?;
    }

    // 3. Single 2D prefix sum per channel + add base
    let mut grid: Vec<Vec<ExactRat>> = (0..num_ch)
        .map(|_| vec![ExactRat::zero(); nx * ny])
        .collect();
    for ch in 0..num_ch {
        let base_r = ExactRat::parse_exact(&spec.base[ch])?;
        for ix in 0..nx {
            let mut row_acc = ExactRat::zero();
            for iy in 0..ny {
                row_acc = row_acc.add(&diff[ch][ix * stride + iy]);
                let above = if ix > 0 {
                    grid[ch][(ix - 1) * ny + iy].clone()
                } else {
                    ExactRat::zero()
                };
                grid[ch][ix * ny + iy] = above.add(&row_acc);
            }
        }
        for cell in &mut grid[ch] {
            *cell = cell.add(&base_r);
        }
    }

    // 4. Classify every cell and locate nominal cell (ix0, iy0)
    let nom_ix = locate_cell(&x_cells, &nom_x).ok_or_else(|| {
        format!(
            "nominal x={} outside partitioned domain for '{}'",
            nom_x, axis_x
        )
    })?;
    let nom_iy = locate_cell(&y_cells, &nom_y).ok_or_else(|| {
        format!(
            "nominal y={} outside partitioned domain for '{}'",
            nom_y, axis_y
        )
    })?;

    let mut verdicts: Vec<String> = Vec::with_capacity(total_cells);
    let mut verdict_counts: BTreeMap<String, i128> = BTreeMap::new();
    for ix in 0..nx {
        for iy in 0..ny {
            let idx = ix * ny + iy;
            let v = match spec.objective {
                EnsembleObjective::Binary => {
                    if grid[0][idx] >= margin_val {
                        spec.classes[1].clone()
                    } else {
                        spec.classes[0].clone()
                    }
                }
                EnsembleObjective::Multiclass => {
                    let mut best = 0usize;
                    for ch in 1..num_ch {
                        if grid[ch][idx] > grid[best][idx] {
                            best = ch;
                        }
                    }
                    spec.classes[best].clone()
                }
                EnsembleObjective::Regression => grid[0][idx].to_exact_string(),
            };
            *verdict_counts.entry(v.clone()).or_insert(0) += 1;
            verdicts.push(v);
        }
    }

    let nominal_verdict = verdicts[nom_ix * ny + nom_iy].clone();
    let mut slice_x_verdicts = BTreeSet::new();
    let mut slice_y_verdicts = BTreeSet::new();
    for ix in 0..nx {
        slice_x_verdicts.insert(verdicts[ix * ny + nom_iy].clone());
    }
    for iy in 0..ny {
        slice_y_verdicts.insert(verdicts[nom_ix * ny + iy].clone());
    }
    let mut single_axis_verdicts = slice_x_verdicts.clone();
    for v in &slice_y_verdicts {
        single_axis_verdicts.insert(v.clone());
    }
    let joint_only_verdicts: Vec<JsonValue> = verdict_counts
        .keys()
        .filter(|v| !single_axis_verdicts.contains(*v))
        .map(jstr)
        .collect();

    // Count adjacent flip edges and find cheapest normalized L1 2D flip from nominal point
    let mut flip_edges = 0i128;
    for ix in 0..nx {
        for iy in 0..ny {
            let cur = &verdicts[ix * ny + iy];
            if ix + 1 < nx && cur != &verdicts[(ix + 1) * ny + iy] {
                flip_edges += 1;
            }
            if iy + 1 < ny && cur != &verdicts[ix * ny + (iy + 1)] {
                flip_edges += 1;
            }
        }
    }

    let span_x = max_x.sub(&min_x);
    let span_y = max_y.sub(&min_y);
    let interval_inf_dist = |cell: &AxisCell, nom: &ExactRat| -> (ExactRat, bool, ExactRat) {
        if nom < &cell.lo {
            (cell.lo.sub(nom), !cell.is_point, cell.lo.clone())
        } else if nom > &cell.hi {
            (nom.sub(&cell.hi), !cell.is_point, cell.hi.clone())
        } else {
            (ExactRat::zero(), false, nom.clone())
        }
    };
    #[allow(clippy::type_complexity)]
    let mut best_flip: Option<(
        ExactRat, // exact infimum normalized L1 cost
        bool,     // boundary_open (true when optimal point is on an open cell boundary)
        ExactRat, // witness normalized L1 cost (tie-breaker)
        ExactRat, // x_boundary_at
        ExactRat, // y_boundary_at
        ExactRat, // x_witness (strictly inside cell)
        ExactRat, // y_witness (strictly inside cell)
        String,   // verdict
    )> = None;
    for ix in 0..nx {
        for iy in 0..ny {
            let v = &verdicts[ix * ny + iy];
            if v == &nominal_verdict {
                continue;
            }
            let (dx_inf, open_x, bx) = interval_inf_dist(&x_cells[ix], &nom_x);
            let (dy_inf, open_y, by) = interval_inf_dist(&y_cells[iy], &nom_y);
            let cx = if span_x.is_positive() {
                dx_inf.div(&span_x)?
            } else {
                dx_inf
            };
            let cy = if span_y.is_positive() {
                dy_inf.div(&span_y)?
            } else {
                dy_inf
            };
            let cost = cx.add(&cy);
            let boundary_open = open_x || open_y;

            let wx = x_cells[ix].witness.clone();
            let wy = y_cells[iy].witness.clone();
            let wdx = wx.sub(&nom_x).abs();
            let wdy = wy.sub(&nom_y).abs();
            let wcx = if span_x.is_positive() {
                wdx.div(&span_x)?
            } else {
                wdx
            };
            let wcy = if span_y.is_positive() {
                wdy.div(&span_y)?
            } else {
                wdy
            };
            let wcost = wcx.add(&wcy);

            let better = match &best_flip {
                None => true,
                Some((bc, bopen, bwcost, _, _, _, _, _)) => {
                    cost < *bc
                        || (cost == *bc && !boundary_open && *bopen)
                        || (cost == *bc && boundary_open == *bopen && wcost < *bwcost)
                }
            };
            if better {
                best_flip = Some((cost, boundary_open, wcost, bx, by, wx, wy, v.clone()));
            }
        }
    }

    let cheapest_2d_flip = match best_flip {
        Some((cost, boundary_open, _, bx, by, wx, wy, v)) => obj(vec![
            ("verdict", jstr(v)),
            ("x_boundary_at", jstr(bx.to_exact_string())),
            ("y_boundary_at", jstr(by.to_exact_string())),
            ("x_witness", jstr(wx.to_exact_string())),
            ("y_witness", jstr(wy.to_exact_string())),
            ("boundary_open", JsonValue::Bool(boundary_open)),
            ("normalized_l1_cost_exact", jstr(cost.to_exact_string())),
            (
                "normalized_l1_cost_decimal",
                jstr(cost.to_decimal_approx(6)),
            ),
        ]),
        None => JsonValue::Null,
    };

    let vc_obj = JsonValue::Object(
        verdict_counts
            .into_iter()
            .map(|(k, c)| (k, JsonValue::Int(c)))
            .collect(),
    );

    // Compact cell summary for viz/inspection (only emitted for modest grids <= 4096 cells)
    let mut res = vec![
        ("schema", jstr(ENSEMBLE_AUDIT_SCHEMA_V1)),
        ("graph_id", jstr(&spec.id)),
        ("axis_x", jstr(axis_x)),
        ("axis_y", jstr(axis_y)),
        ("override_pruned", JsonValue::Bool(false)),
        ("nominal_x", jstr(nom_x.to_exact_string())),
        ("nominal_y", jstr(nom_y.to_exact_string())),
        ("nominal_verdict", jstr(nominal_verdict)),
        ("x_threshold_count", JsonValue::Int(x_cuts.len() as i128)),
        ("y_threshold_count", JsonValue::Int(y_cuts.len() as i128)),
        ("nx_cells", JsonValue::Int(nx as i128)),
        ("ny_cells", JsonValue::Int(ny as i128)),
        ("cell_count", JsonValue::Int(total_cells as i128)),
        ("flip_edges", JsonValue::Int(flip_edges)),
        ("verdict_counts", vc_obj),
        (
            "slice_x_verdicts",
            JsonValue::Array(slice_x_verdicts.into_iter().map(jstr).collect()),
        ),
        (
            "slice_y_verdicts",
            JsonValue::Array(slice_y_verdicts.into_iter().map(jstr).collect()),
        ),
        ("joint_only_verdicts", JsonValue::Array(joint_only_verdicts)),
        ("cheapest_2d_flip", cheapest_2d_flip),
    ];
    if total_cells <= 4096 {
        let x_bounds: Vec<JsonValue> = x_cells
            .iter()
            .map(|c| {
                obj(vec![
                    ("lo", jstr(c.lo.to_exact_string())),
                    ("hi", jstr(c.hi.to_exact_string())),
                    ("is_point", JsonValue::Bool(c.is_point)),
                    ("witness", jstr(c.witness.to_exact_string())),
                ])
            })
            .collect();
        let y_bounds: Vec<JsonValue> = y_cells
            .iter()
            .map(|c| {
                obj(vec![
                    ("lo", jstr(c.lo.to_exact_string())),
                    ("hi", jstr(c.hi.to_exact_string())),
                    ("is_point", JsonValue::Bool(c.is_point)),
                    ("witness", jstr(c.witness.to_exact_string())),
                ])
            })
            .collect();
        res.push(("x_cells", JsonValue::Array(x_bounds)));
        res.push(("y_cells", JsonValue::Array(y_bounds)));
        res.push((
            "grid_verdicts",
            JsonValue::Array(verdicts.into_iter().map(jstr).collect()),
        ));
    }

    Ok(obj(res))
}

#[derive(Debug, Clone)]
struct AxisCell {
    lo: ExactRat,
    hi: ExactRat,
    is_point: bool,
    witness: ExactRat,
}

fn build_axis_cells(lo: &ExactRat, hi: &ExactRat, cuts: &BTreeSet<ExactRat>) -> Vec<AxisCell> {
    if lo == hi {
        return vec![AxisCell {
            lo: lo.clone(),
            hi: hi.clone(),
            is_point: true,
            witness: lo.clone(),
        }];
    }
    let mut pts: Vec<ExactRat> = vec![lo.clone()];
    for c in cuts {
        if c > lo && c < hi {
            pts.push(c.clone());
        }
    }
    pts.push(hi.clone());

    let two = ExactRat::from_int(2);
    let mut cells = Vec::new();
    for i in 0..pts.len() {
        cells.push(AxisCell {
            lo: pts[i].clone(),
            hi: pts[i].clone(),
            is_point: true,
            witness: pts[i].clone(),
        });
        if i + 1 < pts.len() {
            let mid = pts[i].add(&pts[i + 1]).div(&two).unwrap();
            cells.push(AxisCell {
                lo: pts[i].clone(),
                hi: pts[i + 1].clone(),
                is_point: false,
                witness: mid,
            });
        }
    }
    cells
}

fn locate_cell(cells: &[AxisCell], v: &ExactRat) -> Option<usize> {
    for (i, c) in cells.iter().enumerate() {
        if c.is_point {
            if v == &c.lo {
                return Some(i);
            }
        } else if v > &c.lo && v < &c.hi {
            return Some(i);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn collect_active_thresholds(
    nodes: &[EnsembleNode],
    idx: usize,
    axis_x: &str,
    axis_y: &str,
    fixed: &BTreeMap<String, ExactRat>,
    min_x: &ExactRat,
    max_x: &ExactRat,
    min_y: &ExactRat,
    max_y: &ExactRat,
    x_cuts: &mut BTreeSet<ExactRat>,
    y_cuts: &mut BTreeSet<ExactRat>,
) -> Result<(), String> {
    match &nodes[idx] {
        EnsembleNode::Leaf { .. } => Ok(()),
        EnsembleNode::Split {
            feature,
            cmp,
            threshold,
            left,
            right,
            ..
        } => {
            let t = ExactRat::parse_exact(threshold)?;
            if feature == axis_x {
                if &t >= min_x && &t <= max_x {
                    x_cuts.insert(t);
                }
                collect_active_thresholds(
                    nodes, *left, axis_x, axis_y, fixed, min_x, max_x, min_y, max_y, x_cuts, y_cuts,
                )?;
                collect_active_thresholds(
                    nodes, *right, axis_x, axis_y, fixed, min_x, max_x, min_y, max_y, x_cuts,
                    y_cuts,
                )
            } else if feature == axis_y {
                if &t >= min_y && &t <= max_y {
                    y_cuts.insert(t);
                }
                collect_active_thresholds(
                    nodes, *left, axis_x, axis_y, fixed, min_x, max_x, min_y, max_y, x_cuts, y_cuts,
                )?;
                collect_active_thresholds(
                    nodes, *right, axis_x, axis_y, fixed, min_x, max_x, min_y, max_y, x_cuts,
                    y_cuts,
                )
            } else {
                let v = &fixed[feature];
                let next = if cmp_exact(v, cmp, &t) { *left } else { *right };
                collect_active_thresholds(
                    nodes, next, axis_x, axis_y, fixed, min_x, max_x, min_y, max_y, x_cuts, y_cuts,
                )
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_tree_diff(
    nodes: &[EnsembleNode],
    idx: usize,
    axis_x: &str,
    axis_y: &str,
    fixed: &BTreeMap<String, ExactRat>,
    x_cells: &[AxisCell],
    y_cells: &[AxisCell],
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    stride: usize,
    diff: &mut [ExactRat],
) -> Result<(), String> {
    if x0 >= x1 || y0 >= y1 {
        return Ok(());
    }
    match &nodes[idx] {
        EnsembleNode::Leaf { value } => {
            let v = ExactRat::parse_exact(value)?;
            let neg_v = ExactRat::zero().sub(&v);
            diff[x0 * stride + y0] = diff[x0 * stride + y0].add(&v);
            diff[x1 * stride + y0] = diff[x1 * stride + y0].add(&neg_v);
            diff[x0 * stride + y1] = diff[x0 * stride + y1].add(&neg_v);
            diff[x1 * stride + y1] = diff[x1 * stride + y1].add(&v);
            Ok(())
        }
        EnsembleNode::Split {
            feature,
            cmp,
            threshold,
            left,
            right,
            ..
        } => {
            let t = ExactRat::parse_exact(threshold)?;
            if feature == axis_x {
                let (l0, l1, r0, r1) = split_cell_range(x_cells, x0, x1, cmp, &t);
                accumulate_tree_diff(
                    nodes, *left, axis_x, axis_y, fixed, x_cells, y_cells, l0, l1, y0, y1, stride,
                    diff,
                )?;
                accumulate_tree_diff(
                    nodes, *right, axis_x, axis_y, fixed, x_cells, y_cells, r0, r1, y0, y1, stride,
                    diff,
                )
            } else if feature == axis_y {
                let (l0, l1, r0, r1) = split_cell_range(y_cells, y0, y1, cmp, &t);
                accumulate_tree_diff(
                    nodes, *left, axis_x, axis_y, fixed, x_cells, y_cells, x0, x1, l0, l1, stride,
                    diff,
                )?;
                accumulate_tree_diff(
                    nodes, *right, axis_x, axis_y, fixed, x_cells, y_cells, x0, x1, r0, r1, stride,
                    diff,
                )
            } else {
                let v = &fixed[feature];
                let next = if cmp_exact(v, cmp, &t) { *left } else { *right };
                accumulate_tree_diff(
                    nodes, next, axis_x, axis_y, fixed, x_cells, y_cells, x0, x1, y0, y1, stride,
                    diff,
                )
            }
        }
    }
}

/// Splits contiguous cell index range `[lo, hi)` into `(left_lo, left_hi, right_lo, right_hi)`
/// where `left` is the range satisfying `witness <cmp> t` and `right` is the complement.
fn split_cell_range(
    cells: &[AxisCell],
    lo: usize,
    hi: usize,
    cmp: &str,
    t: &ExactRat,
) -> (usize, usize, usize, usize) {
    match cmp {
        "<" | "<=" => {
            // Prefix satisfies `<` / `<=`
            let mut split = lo;
            while split < hi && cmp_exact(&cells[split].witness, cmp, t) {
                split += 1;
            }
            (lo, split, split, hi)
        }
        ">" | ">=" => {
            // Suffix satisfies `>` / `>=`
            let mut split = lo;
            while split < hi && !cmp_exact(&cells[split].witness, cmp, t) {
                split += 1;
            }
            (split, hi, lo, split)
        }
        _ => (lo, lo, lo, hi),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    #[test]
    fn quantize_f64_produces_exact_clean_decimals() {
        assert_eq!(quantize_f64_to_decimal(0.0, 6).unwrap(), "0");
        assert_eq!(quantize_f64_to_decimal(-0.0, 6).unwrap(), "0");
        assert_eq!(quantize_f64_to_decimal(0.5, 6).unwrap(), "0.5");
        assert_eq!(
            quantize_f64_to_decimal(-0.26826398659, 6).unwrap(),
            "-0.268264"
        );
        assert_eq!(quantize_f64_to_decimal(12.34, 6).unwrap(), "12.34");
        assert!(quantize_f64_to_decimal(f64::NAN, 6).is_err());
        assert!(quantize_f64_to_decimal(f64::INFINITY, 6).is_err());
    }

    #[test]
    fn import_grove_handles_omitempty_and_enforces_monotone_and_dag() {
        let grove_json = r#"{
            "version": 2,
            "objective": "binary",
            "num_class": 1,
            "num_feature": 2,
            "base": [-0.25],
            "learning_rate": 0.1,
            "feature_names": ["risk", "trust"],
            "classes": ["allow", "block"],
            "monotone": [1, -1],
            "ranges": [
                {"lo": 0.0, "hi": 100.0, "seen": 50, "missing": 0},
                {"lo": 0.0, "hi": 100.0, "seen": 50, "missing": 0}
            ],
            "hash": "abcdef1234567890",
            "rounds": [
                [{"nodes": [
                    {"t": 50.0, "l": 1, "r": 2, "dl": true},
                    {"leaf": true, "v": -0.5},
                    {"leaf": true, "v": 0.8}
                ]}],
                [{"nodes": [
                    {"f": 1, "t": 40.0, "l": 1, "r": 2},
                    {"leaf": true, "v": 0.6},
                    {"leaf": true, "v": -0.4}
                ]}]
            ]
        }"#;
        let v = parse_json(grove_json).unwrap();
        let spec = import_grove_model(&v, &GroveImportOptions::default()).unwrap();
        assert_eq!(spec.id, "grove-abcdef123456");
        assert_eq!(spec.trees.len(), 2);
        assert_eq!(
            spec.provenance
                .as_ref()
                .unwrap()
                .max_score_error_bound
                .as_deref(),
            Some("3/2000000")
        );

        // Pairwise 2D audit finds all 4 quadrant verdicts and matches exact evaluation
        let audit = audit_ensemble_pairwise(&spec, "risk", "trust", &[], &[]).unwrap();
        let am = audit.as_obj().unwrap();
        assert_eq!(am["x_threshold_count"].as_i128().unwrap(), 1);
        assert_eq!(am["y_threshold_count"].as_i128().unwrap(), 1);
        assert!(am["flip_edges"].as_i128().unwrap() > 0);
        // Nominal point is (50, 50) -> risk<=50 (-0.5), trust>40 (-0.4), base -0.25 => -1.15 (allow).
        // Moving risk > 50 alone gives -0.25 + 0.8 - 0.4 = +0.15 (block).
        assert_eq!(am["nominal_verdict"].as_str().unwrap(), "allow");
        assert!(!matches!(am["cheapest_2d_flip"], JsonValue::Null));

        // Shared child DAG is rejected fail-closed
        let bad_dag = grove_json.replace(r#""l": 1, "r": 2"#, r#""l": 1, "r": 1"#);
        let bv = parse_json(&bad_dag).unwrap();
        assert!(import_grove_model(&bv, &GroveImportOptions::default()).is_err());

        // Monotone violation is rejected fail-closed
        let bad_mono = grove_json.replace(r#""monotone": [1, -1]"#, r#""monotone": [-1, -1]"#);
        let bmv = parse_json(&bad_mono).unwrap();
        assert!(import_grove_model(&bmv, &GroveImportOptions::default()).is_err());
    }

    #[test]
    fn pairwise_audit_detects_joint_only_and_interaction() {
        // Classic AND interaction: block ONLY when x > 60 AND y > 60.
        // Nominal default is (30, 30) -> neither 1D slice alone can reach "block", ONLY 2D joint move can!
        let raw = r#"{
            "schema": "graphula.ml.ensemble/v1",
            "id": "and-interaction",
            "objective": "binary",
            "classes": ["allow", "block"],
            "base": ["-1"],
            "margin": "0",
            "features": [
                {"name": "x", "min": "0", "max": "100", "default": "30"},
                {"name": "y", "min": "0", "max": "100", "default": "30"}
            ],
            "trees": [
                {"id": "t0", "class_index": 0, "nodes": [
                    {"feature": "x", "cmp": "<=", "threshold": "60", "left": 1, "right": 2},
                    {"leaf": true, "value": "0"},
                    {"leaf": true, "value": "3/4"}
                ]},
                {"id": "t1", "class_index": 0, "nodes": [
                    {"feature": "y", "cmp": "<=", "threshold": "60", "left": 1, "right": 2},
                    {"leaf": true, "value": "0"},
                    {"leaf": true, "value": "3/4"}
                ]}
            ]
        }"#;
        let v = parse_json(raw).unwrap();
        let spec = parse_ensemble_spec(&v).unwrap();
        let audit = audit_ensemble_pairwise(&spec, "x", "y", &[], &[]).unwrap();
        let am = audit.as_obj().unwrap();
        assert_eq!(am["nominal_verdict"].as_str().unwrap(), "allow");
        let joint = am["joint_only_verdicts"].as_arr().unwrap();
        assert_eq!(joint.len(), 1);
        assert_eq!(joint[0].as_str().unwrap(), "block");
        // Exact infimum normalized L1 distance from (30, 30) to (60, 100] x (60, 100] is 30/100 + 30/100 = 3/5
        let flip = am["cheapest_2d_flip"].as_obj().unwrap();
        assert_eq!(flip["normalized_l1_cost_exact"].as_str().unwrap(), "3/5");
        assert_eq!(flip["x_boundary_at"].as_str().unwrap(), "60");
        assert_eq!(flip["y_boundary_at"].as_str().unwrap(), "60");
        assert!(flip["boundary_open"].as_bool().unwrap());
    }

    #[test]
    fn quantize_f64_satisfies_exact_half_ulp_bound_without_double_rounding() {
        // Double-rounding edge case: v < 2.5e-6 must round to 2e-6 (NOT 3e-6!)
        let v_tiny = 2.499_999_999_999_999_8e-6_f64;
        assert_eq!(quantize_f64_to_decimal(v_tiny, 6).unwrap(), "0.000002");

        // Large f64 near 1e11 where v * 1e6 exceeds 2^53 (f64 ULP >= 16):
        let v_large = 100_000_000_000.0_f64.next_up();
        // Exact value is 100000000000.0000152587890625 -> must round to .000015 (error 2.58e-7 < 5e-7)
        assert_eq!(
            quantize_f64_to_decimal(v_large, 6).unwrap(),
            "100000000000.000015"
        );

        // Exact overflow rejected fail-closed
        assert!(quantize_f64_to_decimal(1e13, 6).is_err());
    }

    #[test]
    fn pairwise_audit_rejects_oob_nominal_unknown_keys_and_selects_true_infimum() {
        // 2-sided flip: nom=50 in [0, 200], flips on [0, 20] (dist 30) and (51, 200] (dist 1, midpoint 125.5!).
        let raw = r#"{
            "schema": "graphula.ml.ensemble/v1",
            "id": "two-sided-inf",
            "objective": "binary",
            "classes": ["allow", "block"],
            "base": ["0"],
            "margin": "0",
            "features": [
                {"name": "x", "min": "0", "max": "200", "default": "50"},
                {"name": "y", "min": "0", "max": "10", "default": "5"}
            ],
            "circumstances": [
                {"name": "policy", "values": ["none", "blocklist"], "default": "none"}
            ],
            "overrides": [
                {"name": "blk", "circumstance": "policy", "value": "blocklist", "verdict": "block"}
            ],
            "trees": [
                {"id": "t0", "class_index": 0, "nodes": [
                    {"feature": "x", "cmp": "<=", "threshold": "20", "left": 1, "right": 2},
                    {"leaf": true, "value": "1"},
                    {"feature": "x", "cmp": "<=", "threshold": "51", "left": 3, "right": 4},
                    {"leaf": true, "value": "-1"},
                    {"leaf": true, "value": "1"}
                ]}
            ]
        }"#;
        let spec = parse_ensemble_spec(&parse_json(raw).unwrap()).unwrap();
        let rep = audit_ensemble_pairwise(&spec, "x", "y", &[], &[]).unwrap();
        let flip = rep.as_obj().unwrap()["cheapest_2d_flip"].as_obj().unwrap();
        // Must pick (51, 200] at exact infimum cost 1/200, NOT [0, 20] at cost 30/200!
        assert_eq!(flip["normalized_l1_cost_exact"].as_str().unwrap(), "1/200");
        assert_eq!(flip["x_boundary_at"].as_str().unwrap(), "51");
        assert!(flip["boundary_open"].as_bool().unwrap());

        // Out-of-bounds nominal rejected fail-closed
        assert!(audit_ensemble_pairwise(
            &spec,
            "x",
            "y",
            &[("x".to_string(), "250".to_string())],
            &[]
        )
        .is_err());

        // Unknown param / circumstance rejected fail-closed
        assert!(audit_ensemble_pairwise(
            &spec,
            "x",
            "y",
            &[("nonexistent".to_string(), "1".to_string())],
            &[]
        )
        .is_err());
        assert!(audit_ensemble_pairwise(
            &spec,
            "x",
            "y",
            &[],
            &[("policy".to_string(), "bogus".to_string())]
        )
        .is_err());

        // Missing override circumstance returns override_pruned=<unresolved>
        let miss = audit_ensemble_pairwise(
            &spec,
            "x",
            "y",
            &[],
            &[("policy".to_string(), "missing".to_string())],
        )
        .unwrap();
        assert_eq!(
            miss.as_obj().unwrap()["override_verdict"].as_str().unwrap(),
            "<unresolved>"
        );
    }

    #[test]
    fn parse_ensemble_rejects_i128_truncation_and_regression_verdict_override() {
        // left = 2^64 + 1 must fail closed rather than truncating to 1
        let trunc_child = parse_json(
            r#"{
                "schema": "graphula.ml.ensemble/v1",
                "id": "trunc",
                "objective": "binary",
                "classes": ["a", "b"],
                "base": ["0"],
                "features": [{"name": "x", "min": "0", "max": "10", "default": "5"}],
                "trees": [{"id": "t0", "class_index": 0, "nodes": [
                    {"feature": "x", "cmp": "<=", "threshold": "5", "left": 18446744073709551617, "right": 2},
                    {"leaf": true, "value": "0"},
                    {"leaf": true, "value": "1"}
                ]}]
            }"#,
        )
        .unwrap();
        assert!(parse_ensemble_spec(&trunc_child).is_err());

        // class_index = 2^64 must fail closed rather than truncating to 0
        let trunc_cls = parse_json(
            r#"{
                "schema": "graphula.ml.ensemble/v1",
                "id": "trunc-c",
                "objective": "binary",
                "classes": ["a", "b"],
                "base": ["0"],
                "features": [{"name": "x", "min": "0", "max": "10", "default": "5"}],
                "trees": [{"id": "t0", "class_index": 18446744073709551616, "nodes": [{"leaf": true, "value": "1"}]}]
            }"#,
        )
        .unwrap();
        assert!(parse_ensemble_spec(&trunc_cls).is_err());

        // Negative provenance.scale_decimals rejected fail-closed
        let neg_dec = parse_json(
            r#"{
                "schema": "graphula.ml.ensemble/v1",
                "id": "neg-dec",
                "objective": "binary",
                "classes": ["a", "b"],
                "base": ["0"],
                "features": [{"name": "x", "min": "0", "max": "10", "default": "5"}],
                "trees": [{"id": "t0", "class_index": 0, "nodes": [{"leaf": true, "value": "1"}]}],
                "provenance": {"source_format": "native", "scale_decimals": -1}
            }"#,
        )
        .unwrap();
        assert!(parse_ensemble_spec(&neg_dec).is_err());

        // Non-outside_scope override on regression rejected fail-closed
        let reg_ov = parse_json(
            r#"{
                "schema": "graphula.ml.ensemble/v1",
                "id": "reg-ov",
                "objective": "regression",
                "base": ["0"],
                "features": [{"name": "x", "min": "0", "max": "10", "default": "5"}],
                "circumstances": [{"name": "c", "values": ["a", "b"], "default": "a"}],
                "overrides": [{"name": "o", "circumstance": "c", "value": "b", "verdict": "block"}],
                "trees": [{"id": "t0", "class_index": 0, "nodes": [{"leaf": true, "value": "1"}]}]
            }"#,
        )
        .unwrap();
        assert!(parse_ensemble_spec(&reg_ov).is_err());
    }
}
