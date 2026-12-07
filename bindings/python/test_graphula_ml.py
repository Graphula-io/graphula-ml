"""Offline and end-to-end tests for the stdlib Python wrapper and sklearn tree exporter."""

from __future__ import annotations

from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from graphula_ml import GraphulaMLClient, _exact_scalar_str, export_sklearn_tree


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
    def test_exact_scalar_str_preserves_tiny_floats_and_rejects_bad_strings(self) -> None:
        self.assertEqual(_exact_scalar_str(1e-7), "0.0000001")
        self.assertEqual(_exact_scalar_str(Decimal("0.0000000125")), "0.0000000125")
        self.assertEqual(_exact_scalar_str("3/4"), "3/4")
        for bad in ("1e-3", "NaN", "1/0", "1 / +2", "", "abc"):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                _exact_scalar_str(bad)

    def test_export_sklearn_tree_flat_1d_leaf_and_regressor(self) -> None:
        # Flat 1D class array must pick index 2 ('block'), not collapse to index 0 ('allow')
        flat_tree = SimpleNamespace(
            children_left=[-1],
            children_right=[-1],
            feature=[-2],
            threshold=[-2.0],
            value=[[0.0, 0.0, 10.0]],
        )
        spec = export_sklearn_tree(
            SimpleNamespace(tree_=flat_tree),
            feature_names=["x"],
            feature_bounds={"x": (0, 100, 50)},
            class_names=["allow", "review", "block"],
            tree_id="flat-leaf-tree",
        )
        self.assertEqual(spec["root"]["leaf"], "block")

        # Regressor preserves exact Decimal leaf without float coercion
        reg_tree = SimpleNamespace(
            children_left=[1, -1, -1],
            children_right=[2, -1, -1],
            feature=[0, -2, -2],
            threshold=[1e-7, -2.0, -2.0],
            value=[[Decimal("0.1")], [Decimal("0.1234567890123456789")], [Decimal("9.5")]],
        )
        reg_spec = export_sklearn_tree(
            SimpleNamespace(tree_=reg_tree),
            feature_names=["x"],
            feature_bounds={"x": (0, 10, 1)},
            class_names=None,
            tree_id="exact-regressor",
        )
        self.assertEqual(reg_spec["output_type"], "num")
        self.assertEqual(reg_spec["root"]["threshold"], "0.0000001")
        self.assertEqual(reg_spec["root"]["left"]["leaf"], "0.1234567890123456789")

    def test_export_sklearn_tree_rejects_cycles_and_bad_children(self) -> None:
        cyclic_tree = SimpleNamespace(
            children_left=[1, 0],
            children_right=[1, 0],
            feature=[0, 0],
            threshold=[5.0, 5.0],
            value=[[[1.0, 0.0]], [[0.0, 1.0]]],
        )
        with self.assertRaises(ValueError):
            export_sklearn_tree(
                SimpleNamespace(tree_=cyclic_tree),
                feature_names=["x"],
                feature_bounds={"x": (0, 10, 5)},
                class_names=["a", "b"],
            )

        bad_child = SimpleNamespace(
            children_left=[-1],
            children_right=[0],
            feature=[0],
            threshold=[5.0],
            value=[[[1.0, 0.0]]],
        )
        with self.assertRaises(ValueError):
            export_sklearn_tree(
                SimpleNamespace(tree_=bad_child),
                feature_names=["x"],
                feature_bounds={"x": (0, 10, 5)},
                class_names=["a", "b"],
            )

    def test_export_sklearn_tree_and_compile(self) -> None:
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

        # Key with '=' is rejected fail-closed
        with self.assertRaises(ValueError):
            client.audit_reward(rubric, params={"bad=key": "1"})

    def test_stability_uncertainty_and_trial_gate(self) -> None:
        ml_bin, g_bin = _resolve_bins()
        client = GraphulaMLClient(bin_path=ml_bin, graphula_bin=g_bin)
        rubric = REPO_ROOT / "fixtures/rlvr_code_reward.json"
        cand = REPO_ROOT / "fixtures/rlvr_code_reward_candidate.json"
        rows = REPO_ROOT / "fixtures/rlvr_scores_labeled.jsonl"
        dist = REPO_ROOT / "fixtures/rlvr_correctness_dist.json"
        trials = REPO_ROOT / "fixtures/rlvr_paired_trials.jsonl"

        cal = client.calibrate(
            rubric,
            rows,
            param="weight_correctness",
            output="verdict",
            positive="pass",
            min_margin="1/50",
            held_out=rows,
            folds=2,
        )
        self.assertEqual(cal["stability"]["margin_exact"], "3/70")
        self.assertEqual(cal["stability"]["verdict"], "moderate_plateau")

        u_hist = client.uncertainty(rubric, output="verdict", dist=dist)
        self.assertEqual(u_hist["flip_probability_exact"], "19/50")

        u_2d = client.uncertainty(
            rubric,
            output="verdict",
            axis_x="correctness_score",
            at_x="76",
            radius_x="8",
            axis_y="style_score",
            at_y="70",
            radius_y="10",
        )
        self.assertEqual(u_2d["flip_probability_exact"], "331/768")

        tg = client.trial_gate(
            rubric,
            cand,
            output="verdict",
            safety_invariants=["safety_status=policy_violation=>fail"],
            axis="correctness_score",
            replay=rows,
            max_blast_radius="1/4",
            trials=trials,
            max_capital="5000",
            min_discordant=5,
            alpha="1/20",
        )
        self.assertEqual(tg["verdict"], "PROMOTE")
        self.assertEqual(tg["live_trials"]["exact_p_value_candidate_better"], "3/512")

        # Mode exclusivity and negative-integer guards
        with self.assertRaises(ValueError):
            client.uncertainty(rubric, output="verdict", dist=dist, axis="correctness_score", at="78", radius="6")
        with self.assertRaises(ValueError):
            client.uncertainty(rubric, output="verdict", axis="correctness_score")
        with self.assertRaises(ValueError):
            client.calibrate(rubric, rows, param="weight_correctness", output="verdict", positive="pass", folds=-2)
        with self.assertRaises(ValueError):
            client.trial_gate(rubric, cand, output="verdict", min_discordant=-1)


if __name__ == "__main__":
    unittest.main()
