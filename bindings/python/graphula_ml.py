"""Thin stdlib-only Python wrapper for the graphula-ml CLI and sklearn tree export.

Zero third-party runtime dependencies: invokes the standalone `graphula-ml` binary
for compilation, reward auditing, boundary mining, and continuous calibration, and
provides a duck-typed `export_sklearn_tree` helper that emits exact string-encoded
`graphula.ml.tree/v1` JSON without raw IEEE-754 floats.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping, Sequence


MAX_TREE_DEPTH = 32
MAX_FRAC_DIGITS = 38
I128_MAX = (1 << 127) - 1
I128_MIN = -(1 << 127)

_INT_RE = re.compile(r"^[-+]?[0-9]+$")
_DEC_RE = re.compile(r"^[-+]?[0-9]+\.[0-9]+$")
_RAT_RE = re.compile(r"^[-+]?[0-9]+/[1-9][0-9]*$")


def _validate_exact_scalar_str(raw: str) -> str:
    """Validates an exact integer, decimal, or rational string against checked i128 bounds."""
    s = raw.strip()
    if not s:
        raise ValueError("empty scalar string")
    if _RAT_RE.match(s):
        num_s, den_s = s.split("/", 1)
        num = int(num_s)
        den = int(den_s)
        if num <= I128_MIN or num > I128_MAX or den <= 0 or den > I128_MAX:
            raise ValueError(f"rational out of i128 bounds: '{raw}'")
        return s
    if _DEC_RE.match(s):
        neg = s.startswith("-")
        body = s[1:] if s[0] in "+-" else s
        whole, frac = body.split(".", 1)
        trimmed_frac = frac.rstrip("0")
        if len(trimmed_frac) > MAX_FRAC_DIGITS:
            raise ValueError(f"decimal '{raw}' exceeds {MAX_FRAC_DIGITS} fractional digits")
        den = 10 ** len(trimmed_frac)
        num = int(whole + trimmed_frac)
        if neg:
            num = -num
        if num <= I128_MIN or num > I128_MAX or den > I128_MAX:
            raise ValueError(f"decimal out of i128 bounds: '{raw}'")
        return s
    if _INT_RE.match(s):
        num = int(s)
        if num <= I128_MIN or num > I128_MAX:
            raise ValueError(f"integer out of i128 bounds: '{raw}'")
        return s
    raise ValueError(
        f"invalid exact scalar '{raw}': expected integer, decimal, or positive-denominator rational"
    )


def _format_decimal_exact(dec: Decimal) -> str:
    if not dec.is_finite():
        raise ValueError(f"non-finite Decimal: {dec}")
    s = format(dec, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("", "-0"):
        s = "0"
    return _validate_exact_scalar_str(s)


def _exact_scalar_str(value: Any) -> str:
    """Encodes an int, Decimal, Fraction, string, or finite float into a validated exact scalar string."""
    if isinstance(value, bool):
        raise TypeError("boolean is not a numeric scalar")
    if isinstance(value, int):
        return _validate_exact_scalar_str(str(value))
    if isinstance(value, Fraction):
        text = str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
        return _validate_exact_scalar_str(text)
    if isinstance(value, Decimal):
        return _format_decimal_exact(value)
    if isinstance(value, str):
        return _validate_exact_scalar_str(value)
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"unsupported scalar type {type(value).__name__}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"non-finite float scalar: {value}")
    try:
        dec = Decimal(repr(fval))
    except InvalidOperation as exc:
        raise ValueError(f"cannot convert float scalar '{value}' to exact decimal") from exc
    return _format_decimal_exact(dec)


def _is_scalar_like(obj: Any) -> bool:
    return isinstance(obj, (int, float, Decimal, Fraction, str, bytes))


def _extract_leaf_row(raw_val: Any) -> list[Any]:
    """Extracts a 1D leaf value list from sklearn `(1, k)` arrays, flat 1D sequences, or scalars."""
    if _is_scalar_like(raw_val):
        return [raw_val]
    if not hasattr(raw_val, "__len__") or not hasattr(raw_val, "__getitem__"):
        raise ValueError(f"unsupported leaf value container: {type(raw_val).__name__}")
    if len(raw_val) == 0:
        raise ValueError("empty leaf value array")
    first = raw_val[0]
    if not _is_scalar_like(first) and hasattr(first, "__len__") and hasattr(first, "__getitem__"):
        row = first
    else:
        row = raw_val
    return [row[i] for i in range(len(row))]


def _validate_kv_key(kind: str, key: str) -> None:
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"{kind} key must be a non-empty string")
    if "=" in key:
        raise ValueError(f"{kind} key '{key}' must not contain '='")


def export_sklearn_tree(
    estimator: Any,
    feature_names: Sequence[str],
    feature_bounds: Mapping[str, tuple[Any, Any, Any]],
    class_names: Sequence[str] | None = None,
    *,
    tree_id: str = "sklearn-decision-tree",
    title: str | None = None,
    description: str = "Exported scikit-learn decision tree",
    unit: str = "score",
) -> dict[str, Any]:
    """Exports a fitted sklearn-like DecisionTreeClassifier or Regressor to `graphula.ml.tree/v1`.

    Duck-typed over `estimator.tree_` (`feature`, `threshold`, `children_left`,
    `children_right`, `value`) so no `scikit-learn` import is required at runtime.

    `feature_bounds` maps each feature name to `(min, max, default)`.
    If `class_names` is provided, emits `output_type: "sym"` using argmax of leaf counts;
    otherwise emits `output_type: "num"` using the leaf's first exact scalar prediction.
    """
    if not tree_id or not tree_id.strip():
        raise ValueError("tree_id must not be empty")
    tree = getattr(estimator, "tree_", None)
    if tree is None:
        raise ValueError("estimator has no fitted 'tree_' attribute")

    if class_names is not None and len(class_names) == 0:
        raise ValueError("class_names must not be empty when provided")

    features_spec: list[dict[str, str]] = []
    for name in feature_names:
        _validate_kv_key("feature", name)
        if name not in feature_bounds:
            raise ValueError(f"missing bounds (min, max, default) for feature '{name}'")
        lo, hi, default = feature_bounds[name]
        features_spec.append(
            {
                "name": str(name),
                "unit": unit,
                "min": _exact_scalar_str(lo),
                "max": _exact_scalar_str(hi),
                "default": _exact_scalar_str(default),
            }
        )

    is_classifier = class_names is not None
    children_left = tree.children_left
    children_right = tree.children_right
    feat_idx = tree.feature
    thresholds = tree.threshold
    values = tree.value
    n_nodes = len(children_left)
    if n_nodes == 0:
        raise ValueError("fitted tree has zero nodes")

    def build_node(node_id: int, depth: int, ancestors: frozenset[int]) -> dict[str, Any]:
        if depth > MAX_TREE_DEPTH:
            raise ValueError(f"tree exceeds maximum supported depth {MAX_TREE_DEPTH}")
        if node_id < 0 or node_id >= n_nodes:
            raise ValueError(f"node index {node_id} out of range [0, {n_nodes})")
        if node_id in ancestors:
            raise ValueError(f"cycle detected in decision tree at node {node_id}")

        left_id = int(children_left[node_id])
        right_id = int(children_right[node_id])
        if left_id == -1 and right_id == -1:
            row = _extract_leaf_row(values[node_id])
            if class_names is not None:
                if len(row) != len(class_names):
                    raise ValueError(
                        f"leaf {node_id} class vector length {len(row)} != len(class_names) {len(class_names)}"
                    )
                scores = [
                    x if isinstance(x, (int, float, Decimal, Fraction)) else float(x)
                    for x in row
                ]
                best_idx = max(range(len(scores)), key=lambda idx: scores[idx])
                leaf_val = str(class_names[best_idx])
            else:
                leaf_val = _exact_scalar_str(row[0])
            return {"id": f"leaf_{node_id}", "leaf": leaf_val}

        if left_id < 0 or left_id >= n_nodes or right_id < 0 or right_id >= n_nodes:
            raise ValueError(
                f"internal node {node_id} has invalid child indices ({left_id}, {right_id})"
            )

        f_idx = int(feat_idx[node_id])
        if f_idx < 0 or f_idx >= len(feature_names):
            raise ValueError(f"node {node_id} references out-of-range feature index {f_idx}")
        next_anc = ancestors | {node_id}
        return {
            "label": f"split_{node_id}",
            "feature": str(feature_names[f_idx]),
            "cmp": "<=",
            "threshold": _exact_scalar_str(thresholds[node_id]),
            "left": build_node(left_id, depth + 1, next_anc),
            "right": build_node(right_id, depth + 1, next_anc),
        }

    return {
        "schema": "graphula.ml.tree/v1",
        "id": tree_id,
        "title": title or tree_id,
        "description": description,
        "output_type": "sym" if is_classifier else "num",
        "features": features_spec,
        "root": build_node(0, 0, frozenset()),
    }


class GraphulaMLClient:
    """Subprocess client wrapping the `graphula-ml` CLI."""

    def __init__(self, bin_path: str | None = None, graphula_bin: str | None = None) -> None:
        self.bin_path = bin_path or os.environ.get("GRAPHULA_ML_BIN") or "graphula-ml"
        self.graphula_bin = graphula_bin or os.environ.get("GRAPHULA_BIN")

    def _run(self, args: list[str]) -> str:
        proc = subprocess.run(
            [self.bin_path, *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip()
            raise RuntimeError(f"graphula-ml {args[0]} failed (exit {proc.returncode}): {detail}")
        return proc.stdout

    def _with_graphula_bin(self, args: list[str]) -> list[str]:
        if self.graphula_bin:
            return [*args, "--graphula-bin", self.graphula_bin]
        return args

    def compile_tree(self, tree_path: str | Path) -> dict[str, Any]:
        return json.loads(self._run(["compile-tree", str(tree_path)]))

    def compile_rubric(self, rubric_path: str | Path) -> dict[str, Any]:
        return json.loads(self._run(["compile-rubric", str(rubric_path)]))

    def audit_reward(
        self,
        input_path: str | Path,
        *,
        params: Mapping[str, str] | None = None,
        circumstances: Mapping[str, str] | None = None,
        outputs: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        args = ["audit-reward", str(input_path)]
        for k in sorted(params or {}):
            _validate_kv_key("param", k)
            args.extend(["--param", f"{k}={params[k]}"])  # type: ignore[index]
        for k in sorted(circumstances or {}):
            _validate_kv_key("circumstance", k)
            args.extend(["--circumstance", f"{k}={circumstances[k]}"])  # type: ignore[index]
        for o in outputs or ():
            args.extend(["--output", o])
        args = self._with_graphula_bin(args)
        args.append("--json")
        return json.loads(self._run(args))

    def mine_boundary(
        self,
        input_path: str | Path,
        rows_path: str | Path,
        *,
        axis: str,
        output: str,
        target: str,
        step: str | None = None,
    ) -> list[dict[str, Any]]:
        _validate_kv_key("axis", axis)
        args = [
            "mine-boundary",
            str(input_path),
            "--input",
            str(rows_path),
            "--axis",
            axis,
            "--output",
            output,
            "--target",
            target,
        ]
        if step:
            args.extend(["--step", step])
        args = self._with_graphula_bin(args)
        args.append("--json")
        out = self._run(args)
        return [json.loads(line) for line in out.splitlines() if line.strip()]

    def calibrate(
        self,
        input_path: str | Path,
        rows_path: str | Path,
        *,
        param: str,
        output: str,
        positive: str,
        objective: str = "f1",
        min_margin: str | None = None,
        held_out: str | Path | None = None,
        folds: int | None = None,
        max_fpr: str | None = None,
        min_precision: str | None = None,
        min_recall: str | None = None,
        strict_missing: bool = False,
    ) -> dict[str, Any]:
        _validate_kv_key("param", param)
        args = [
            "calibrate",
            str(input_path),
            "--input",
            str(rows_path),
            "--param",
            param,
            "--output",
            output,
            "--positive",
            positive,
            "--objective",
            objective,
        ]
        if min_margin:
            args.extend(["--min-margin", min_margin])
        if held_out is not None:
            args.extend(["--held-out", str(held_out)])
        if folds is not None:
            if isinstance(folds, bool) or folds < 2:
                raise ValueError(f"folds must be an integer >= 2, got {folds!r}")
            args.extend(["--folds", str(folds)])
        if max_fpr:
            args.extend(["--max-fpr", max_fpr])
        if min_precision:
            args.extend(["--min-precision", min_precision])
        if min_recall:
            args.extend(["--min-recall", min_recall])
        if strict_missing:
            args.append("--strict-missing")
        args = self._with_graphula_bin(args)
        args.append("--json")
        return json.loads(self._run(args))

    def uncertainty(
        self,
        input_path: str | Path,
        *,
        output: str,
        axis: str | None = None,
        at: str | None = None,
        radius: str | None = None,
        dist: str | Path | None = None,
        axis_x: str | None = None,
        at_x: str | None = None,
        radius_x: str | None = None,
        axis_y: str | None = None,
        at_y: str | None = None,
        radius_y: str | None = None,
        params: Mapping[str, str] | None = None,
        circumstances: Mapping[str, str] | None = None,
        strict_missing: bool = False,
    ) -> dict[str, Any]:
        has_dist = dist is not None
        has_1d = any(v is not None for v in (axis, at, radius))
        has_2d = any(v is not None for v in (axis_x, at_x, radius_x, axis_y, at_y, radius_y))
        if int(has_dist) + int(has_1d) + int(has_2d) != 1:
            raise ValueError(
                "uncertainty requires exactly one mode: dist, (axis/at/radius), or (axis_x/at_x/radius_x + axis_y/at_y/radius_y)"
            )
        args = ["uncertainty", str(input_path), "--output", output]
        if has_dist:
            args.extend(["--dist", str(dist)])
        elif has_1d:
            if not axis or at is None or radius is None:
                raise ValueError("1D uncertainty requires axis, at, and radius")
            _validate_kv_key("axis", axis)
            args.extend(["--axis", axis, "--at", str(at), "--radius", str(radius)])
        else:
            if (
                not axis_x
                or not axis_y
                or at_x is None
                or radius_x is None
                or at_y is None
                or radius_y is None
            ):
                raise ValueError(
                    "2D uncertainty requires axis_x, at_x, radius_x, axis_y, at_y, and radius_y"
                )
            _validate_kv_key("axis-x", axis_x)
            _validate_kv_key("axis-y", axis_y)
            args.extend(
                [
                    "--axis-x",
                    axis_x,
                    "--at-x",
                    str(at_x),
                    "--radius-x",
                    str(radius_x),
                    "--axis-y",
                    axis_y,
                    "--at-y",
                    str(at_y),
                    "--radius-y",
                    str(radius_y),
                ]
            )
        for k in sorted(params or {}):
            _validate_kv_key("param", k)
            args.extend(["--param", f"{k}={params[k]}"])  # type: ignore[index]
        for k in sorted(circumstances or {}):
            _validate_kv_key("circumstance", k)
            args.extend(["--circumstance", f"{k}={circumstances[k]}"])  # type: ignore[index]
        if strict_missing:
            args.append("--strict-missing")
        args = self._with_graphula_bin(args)
        args.append("--json")
        return json.loads(self._run(args))

    def trial_gate(
        self,
        incumbent_path: str | Path,
        candidate_path: str | Path,
        *,
        output: str,
        safety_invariants: Sequence[str] | None = None,
        axis: str | None = None,
        replay: str | Path | None = None,
        max_blast_radius: str | None = None,
        trials: str | Path | None = None,
        max_capital: str | None = None,
        min_discordant: int | None = None,
        alpha: str | None = None,
    ) -> dict[str, Any]:
        args = ["trial-gate", str(incumbent_path), str(candidate_path), "--output", output]
        for inv in safety_invariants or ():
            args.extend(["--safety-invariant", inv])
        if axis:
            _validate_kv_key("axis", axis)
            args.extend(["--axis", axis])
        if replay is not None:
            args.extend(["--replay", str(replay)])
        if max_blast_radius:
            args.extend(["--max-blast-radius", max_blast_radius])
        if trials is not None:
            args.extend(["--trials", str(trials)])
        if max_capital:
            args.extend(["--max-capital", max_capital])
        if min_discordant is not None:
            if isinstance(min_discordant, bool) or min_discordant < 0:
                raise ValueError(f"min_discordant must be an integer >= 0, got {min_discordant!r}")
            args.extend(["--min-discordant", str(min_discordant)])
        if alpha:
            args.extend(["--alpha", alpha])
        args = self._with_graphula_bin(args)
        args.append("--json")
        return json.loads(self._run(args))
