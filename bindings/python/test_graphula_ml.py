"""Offline and end-to-end tests for the stdlib Python wrapper and sklearn tree exporter."""

from __future__ import annotations

from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from graphula_ml import (
    GraphulaMLClient,
    _exact_scalar_str,
    export_gbdt_ensemble,
    export_sklearn_tree,
)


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

    def test_m2_ensemble_and_m3_conformal_why_viz(self) -> None:
        ml_bin, g_bin = _resolve_bins()
        client = GraphulaMLClient(bin_path=ml_bin, graphula_bin=g_bin)
        xgb_model = REPO_ROOT / "fixtures/xgb_risk_model.json"
        lgbm_model = REPO_ROOT / "fixtures/lgbm_risk_model.json"
        gbdt_overrides = REPO_ROOT / "fixtures/gbdt_policy_overrides.json"
        risk_ensemble = REPO_ROOT / "fixtures/risk_ensemble.json"
        rubric = REPO_ROOT / "fixtures/rlvr_code_reward.json"
        calib = REPO_ROOT / "fixtures/rlvr_conformal_calib.jsonl"
        test_rows = REPO_ROOT / "fixtures/rlvr_conformal_test.jsonl"

        # 1. Duck-typed sklearn GBDT export -> compile_ensemble
        mock_stump = SimpleNamespace(
            children_left=[1, -1, -1],
            children_right=[2, -1, -1],
            feature=[0, -2, -2],
            threshold=[50.0, -2.0, -2.0],
            value=[[[0.0]], [[-0.5]], [[0.75]]],
        )
        ens_spec = export_gbdt_ensemble(
            [SimpleNamespace(tree_=mock_stump)],
            feature_names=["risk_score"],
            feature_bounds={"risk_score": (0, 100, 40)},
            classes=("allow", "block"),
            ensemble_id="py-mock-gbdt",
        )
        self.assertEqual(ens_spec["schema"], "graphula.ml.ensemble/v1")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "py_ens.json"
            p.write_text(json.dumps(ens_spec), encoding="utf-8")
            compiled = client.compile_ensemble(p)
            self.assertEqual(compiled["schema"], "graphula/v1")
            self.assertEqual(compiled["id"], "py-mock-gbdt")

        # 2. Import XGBoost + LightGBM JSON models + compile + pairwise audit
        imported = client.import_xgboost(xgb_model, overrides_path=gbdt_overrides)
        self.assertEqual(imported["schema"], "graphula.ml.ensemble/v1")
        self.assertEqual(imported["provenance"]["max_score_error_bound"], "13/2000000")
        lgbm_imported = client.import_lightgbm(lgbm_model, overrides_path=gbdt_overrides)
        self.assertEqual(lgbm_imported["schema"], "graphula.ml.ensemble/v1")
        self.assertEqual(lgbm_imported["provenance"]["max_score_error_bound"], "7/2000000")

        pairwise = client.audit_ensemble(
            risk_ensemble,
            axis_x="anomaly_score",
            axis_y="burst_count",
        )
        self.assertEqual(pairwise["schema"], "graphula.ml.ensemble_audit/v1")
        self.assertEqual(pairwise["joint_only_verdicts"], ["block"])

        # 2b. Author-time policy-verify cliff sign-off cards
        pv = client.verify_policy(rubric, output="verdict")
        self.assertEqual(pv["schema"], "graphula.ml.policy_signoff/v1")
        self.assertEqual(pv["status"], "ready_for_signoff")
        self.assertGreaterEqual(pv["signoff_card_count"], 1)

        # 3. Conformal prediction + fail_on_overlap guard
        conf = client.conformal(
            rubric,
            calib,
            score_node="reward_score",
            negative_class="fail",
            positive_class="pass",
            alpha="1/10",
            mode="class",
            test_path=test_rows,
            fail_on_overlap=True,
        )
        self.assertEqual(conf["schema"], "graphula.ml.conformal/v1")
        self.assertEqual(conf["leakage_check"]["status"], "clean")
        self.assertEqual(conf["test_evaluation"]["overall_coverage"]["exact"], "1")

        with self.assertRaises(RuntimeError):
            client.conformal(
                rubric,
                calib,
                score_node="reward_score",
                negative_class="fail",
                positive_class="pass",
                test_path=calib,
                fail_on_overlap=True,
            )

        # 4. M9 calibrate_multi, why, and zero-JS viz
        multi = client.calibrate_multi(
            rubric,
            calib,
            params=["weight_correctness", "pass_threshold"],
            output="verdict",
            positive="pass",
            restarts=2,
            max_iters=20,
            held_out=test_rows,
            fail_on_overlap=True,
        )
        self.assertEqual(multi["schema"], "graphula.ml.calibrate_multi/v1")
        self.assertTrue(multi["scope_label"])

        why = client.why(
            rubric,
            output="verdict",
            target="verdict == fail",
            radius="10",
        )
        self.assertEqual(why["schema"], "graphula.ml.why/v1")
        self.assertEqual(why["epistemic_status"], "determined")

        html = client.viz(
            risk_ensemble,
            output="verdict",
            axis_x="anomaly_score",
            axis_y="burst_count",
        )
        self.assertIn("default-src 'none'", html)
        self.assertNotIn("<script", html)
        self.assertIn("<svg ", html)

        # Partial axis_x without axis_y fails closed
        with self.assertRaises(ValueError):
            client.viz(risk_ensemble, output="verdict", axis_x="anomaly_score")

    def test_export_gbdt_ensemble_rejects_cycles_half_leaves_and_maps_multiclass(self) -> None:
        # Cycle fails closed with ValueError (not RecursionError)
        cyclic = SimpleNamespace(
            children_left=[1, 0],
            children_right=[1, 0],
            feature=[0, 0],
            threshold=[1.0, 1.0],
            value=[[[0.0]], [[0.0]]],
        )
        with self.assertRaises(ValueError):
            export_gbdt_ensemble([cyclic], ["x"], {"x": (0, 10, 5)})

        # Half-leaf fails closed (never negative-indexes Python lists)
        half_leaf = SimpleNamespace(
            children_left=[-1, -1],
            children_right=[1, -1],
            feature=[0, -2],
            threshold=[1.0, -2.0],
            value=[[[0.0]], [[1.0]]],
        )
        with self.assertRaises(ValueError):
            export_gbdt_ensemble([half_leaf], ["x"], {"x": (0, 10, 5)})

        # Non-finite leaf rejected fail-closed
        nan_leaf = SimpleNamespace(
            children_left=[-1],
            children_right=[-1],
            feature=[-2],
            threshold=[-2.0],
            value=[[[float("nan")]]],
        )
        with self.assertRaises(ValueError):
            export_gbdt_ensemble([nan_leaf], ["x"], {"x": (0, 10, 5)})

        # Multiclass assigns distinct class_index channels 0, 1, 2
        stump = SimpleNamespace(
            children_left=[-1],
            children_right=[-1],
            feature=[-2],
            threshold=[-2.0],
            value=[[[0.5]]],
        )
        mc = export_gbdt_ensemble(
            [stump, stump, stump],
            ["x"],
            {"x": (0, 10, 5)},
            base=("0", "0", "0"),
            objective="multiclass",
            classes=("a", "b", "c"),
        )
        self.assertEqual([t["class_index"] for t in mc["trees"]], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
