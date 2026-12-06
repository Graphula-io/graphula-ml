"""Offline and end-to-end tests for the stdlib Python wrapper and sklearn tree exporter."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from graphula_ml import GraphulaMLClient, export_sklearn_tree


REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_bins() -> tuple[str, str]:
    ml_bin = os.environ.get("GRAPHULA_ML_BIN")
    if not ml_bin:
        for cand in (
            REPO_ROOT / "target/release/graphula-ml",
            REPO_ROOT / "target/debug/graphula-ml",
        ):
            if cand.is_file():
                ml_bin = str(cand)
                break
    g_bin = os.environ.get("GRAPHULA_BIN")
    if not g_bin:
        for cand in (
            REPO_ROOT.parent / "graphula/target/release/graphula",
            REPO_ROOT.parent / "graphula/target/debug/graphula",
        ):
            if cand.is_file():
                g_bin = str(cand)
                break
    if not ml_bin:
        raise RuntimeError("graphula-ml binary not found")
    return ml_bin, g_bin or "graphula"


class GraphulaMLPythonTest(unittest.TestCase):
    def test_export_sklearn_tree_and_compile(self) -> None:
        # Mock fitted sklearn DecisionTreeClassifier.tree_ structure:
        # node 0: x <= 50.5 -> left=1 (leaf: allow), right=2 (y <= 25.0 -> 3 block, 4 review)
        mock_tree = SimpleNamespace(
            children_left=[1, -1, 3, -1, -1],
            children_right=[2, -1, 4, -1, -1],
            feature=[0, -2, 1, -2, -2],
            threshold=[50.5, -2.0, 25.0, -2.0, -2.0],
            value=[
                [[10.0, 5.0, 5.0]],
                [[10.0, 0.0, 0.0]],
                [[0.0, 5.0, 5.0]],
                [[0.0, 0.0, 5.0]],
                [[0.0, 5.0, 0.0]],
            ],
        )
        estimator = SimpleNamespace(tree_=mock_tree)
        spec = export_sklearn_tree(
            estimator,
            feature_names=["anomaly_score", "trust_score"],
            feature_bounds={
                "anomaly_score": (0, 100, 40),
                "trust_score": (0, 100, 60),
            },
            class_names=["allow", "review", "block"],
            tree_id="mock-sklearn-tree",
        )
        self.assertEqual(spec["schema"], "graphula.ml.tree/v1")
        self.assertEqual(spec["root"]["threshold"], "50.5")
        self.assertIsInstance(spec["root"]["threshold"], str)

        ml_bin, g_bin = _resolve_bins()
        client = GraphulaMLClient(bin_path=ml_bin, graphula_bin=g_bin)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "exported_tree.json"
            p.write_text(json.dumps(spec), encoding="utf-8")
            compiled = client.compile_tree(p)
            self.assertEqual(compiled["schema"], "graphula/v1")
            self.assertEqual(compiled["id"], "mock-sklearn-tree")

    def test_client_audit_mine_and_calibrate(self) -> None:
        ml_bin, g_bin = _resolve_bins()
        client = GraphulaMLClient(bin_path=ml_bin, graphula_bin=g_bin)
        rubric = REPO_ROOT / "fixtures/rlvr_code_reward.json"
        rows = REPO_ROOT / "fixtures/rlvr_scores_labeled.jsonl"

        audit = client.audit_reward(rubric)
        self.assertEqual(audit["total_discontinuous_cliffs"], 2)
        self.assertEqual(audit["total_label_flips"], 8)

        mined = client.mine_boundary(
            rubric,
            rows,
            axis="correctness_score",
            output="verdict",
            target="verdict == pass",
            step="1",
        )
        self.assertEqual(len(mined), 12)
        self.assertEqual(mined[6]["best"]["target_at"], "170/3")

        cal = client.calibrate(
            rubric,
            rows,
            param="weight_correctness",
            output="verdict",
            positive="pass",
            objective="f1",
        )
        self.assertEqual(cal["tune"]["best"]["interval"], "[60, 480/7)")
        self.assertEqual(cal["tune"]["best"]["f1"], "1")


if __name__ == "__main__":
    unittest.main()
