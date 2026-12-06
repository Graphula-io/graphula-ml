"""Thin stdlib-only Python wrapper for the graphula-ml CLI and sklearn tree export.

Zero third-party runtime dependencies: invokes the standalone `graphula-ml` binary
for compilation, reward auditing, boundary mining, and continuous calibration, and
provides a duck-typed `export_sklearn_tree` helper that emits exact string-encoded
`graphula.ml.tree/v1` JSON without raw IEEE-754 floats.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence


def _exact_scalar_str(value: Any, max_denominator: int = 1_000_000) -> str:
    """Encodes an int, Decimal, Fraction, string, or float into an exact decimal/rational string."""
    if isinstance(value, bool):
        raise TypeError("boolean is not a numeric scalar")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, Fraction):
        return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"non-finite Decimal: {value}")
        s = format(value, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s or "0"
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError("empty scalar string")
        return s
    # Convert binary float cleanly via shortest decimal representation first; if scientific notation,
    # fall back to bounded rational string so no float or exponent enters graphula.ml.tree/v1.
    fval = float(value)
    if fval != fval or fval in (float("inf"), float("-inf")):
        raise ValueError(f"non-finite float threshold: {value}")
    text = repr(fval)
    if "e" not in text and "E" not in text:
        if text.endswith(".0"):
            return text[:-2]
        return text
    frac = Fraction(fval).limit_denominator(max_denominator)
    return str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"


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
    max_denominator: int = 1_000_000,
) -> dict[str, Any]:
    """Exports a fitted sklearn-like DecisionTreeClassifier or Regressor to `graphula.ml.tree/v1`.

    Duck-typed over `estimator.tree_` (`feature`, `threshold`, `children_left`,
    `children_right`, `value`) so no `scikit-learn` import is required at runtime.

    `feature_bounds` maps each feature name to `(min, max, default)`.
    If `class_names` is provided, emits `output_type: "sym"` using argmax of leaf counts;
    otherwise emits `output_type: "num"` using the leaf's first scalar prediction.
    """
    tree = getattr(estimator, "tree_", None)
    if tree is None:
        raise ValueError("estimator has no fitted 'tree_' attribute")

    features_spec: list[dict[str, str]] = []
    for name in feature_names:
        if name not in feature_bounds:
            raise ValueError(f"missing bounds (min, max, default) for feature '{name}'")
        lo, hi, default = feature_bounds[name]
        features_spec.append(
            {
                "name": str(name),
                "unit": unit,
                "min": _exact_scalar_str(lo, max_denominator),
                "max": _exact_scalar_str(hi, max_denominator),
                "default": _exact_scalar_str(default, max_denominator),
            }
        )

    is_classifier = class_names is not None
    children_left = tree.children_left
    children_right = tree.children_right
    feat_idx = tree.feature
    thresholds = tree.threshold
    values = tree.value

    def build_node(node_id: int) -> dict[str, Any]:
        left_id = int(children_left[node_id])
        right_id = int(children_right[node_id])
        if left_id == right_id:
            raw_val = values[node_id]
            # Handle sklearn shape (1, n_classes) or flat sequence
            row = raw_val[0] if isinstance(raw_val, (list, tuple)) or hasattr(raw_val, "__getitem__") else [raw_val]
            if hasattr(row, "__getitem__") and not isinstance(row, (int, float, Decimal, Fraction)):
                flat = [float(x) for x in row]
            else:
                flat = [float(row)]
            if is_classifier:
                best_idx = max(range(len(flat)), key=lambda idx: flat[idx])
                leaf_val = str(class_names[best_idx])  # type: ignore[index]
            else:
                leaf_val = _exact_scalar_str(flat[0], max_denominator)
            return {"id": f"leaf_{node_id}", "leaf": leaf_val}

        f_idx = int(feat_idx[node_id])
        if f_idx < 0 or f_idx >= len(feature_names):
            raise ValueError(f"node {node_id} references out-of-range feature index {f_idx}")
        return {
            "label": f"split_{node_id}",
            "feature": str(feature_names[f_idx]),
            "cmp": "<=",
            "threshold": _exact_scalar_str(thresholds[node_id], max_denominator),
            "left": build_node(left_id),
            "right": build_node(right_id),
        }

    return {
        "schema": "graphula.ml.tree/v1",
        "id": tree_id,
        "title": title or tree_id,
        "description": description,
        "output_type": "sym" if is_classifier else "num",
        "features": features_spec,
        "root": build_node(0),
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
            args.extend(["--param", f"{k}={params[k]}"])  # type: ignore[index]
        for k in sorted(circumstances or {}):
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
        if step is not None:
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
    ) -> dict[str, Any]:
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
        args = self._with_graphula_bin(args)
        args.append("--json")
        return json.loads(self._run(args))
