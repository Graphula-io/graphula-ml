package graphulaml

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func testClient(t *testing.T) (*Client, string) {
	t.Helper()
	repoRoot, err := filepath.Abs("../..")
	if err != nil {
		t.Fatalf("resolve repo root: %v", err)
	}
	bin := os.Getenv("GRAPHULA_ML_BIN")
	if bin == "" {
		for _, cand := range []string{
			filepath.Join(repoRoot, "target/release/graphula-ml"),
			filepath.Join(repoRoot, "target/debug/graphula-ml"),
		} {
			if st, err := os.Stat(cand); err == nil && !st.IsDir() {
				bin = cand
				break
			}
		}
	}
	if bin == "" {
		t.Fatalf("graphula-ml binary not found; build cargo release or set GRAPHULA_ML_BIN")
	}
	c := NewClient(bin)
	if c.GraphulaBin == "" {
		for _, cand := range []string{
			filepath.Join(repoRoot, "../graphula/target/release/graphula"),
			filepath.Join(repoRoot, "../graphula/target/debug/graphula"),
		} {
			if st, err := os.Stat(cand); err == nil && !st.IsDir() {
				c.GraphulaBin = cand
				break
			}
		}
	}
	return c, repoRoot
}

func TestEndToEndSDK(t *testing.T) {
	ctx := context.Background()
	c, root := testClient(t)

	treeFixture := filepath.Join(root, "fixtures/risk_decision_tree.json")
	rubricFixture := filepath.Join(root, "fixtures/rlvr_code_reward.json")
	labeledFixture := filepath.Join(root, "fixtures/rlvr_scores_labeled.jsonl")

	// 1. Compile decision tree
	treeRaw, err := c.CompileTree(ctx, treeFixture)
	if err != nil {
		t.Fatalf("CompileTree failed: %v", err)
	}
	var treeObj map[string]any
	if err := json.Unmarshal(treeRaw, &treeObj); err != nil {
		t.Fatalf("unmarshal compiled tree: %v", err)
	}
	if treeObj["schema"] != "graphula/v1" {
		t.Fatalf("expected graphula/v1 schema, got %v", treeObj["schema"])
	}

	// 2. Compile rubric
	rubricRaw, err := c.CompileRubric(ctx, rubricFixture)
	if err != nil {
		t.Fatalf("CompileRubric failed: %v", err)
	}
	var rubricObj map[string]any
	if err := json.Unmarshal(rubricRaw, &rubricObj); err != nil {
		t.Fatalf("unmarshal compiled rubric: %v", err)
	}
	if rubricObj["id"] != "rlvr-code-reward" {
		t.Fatalf("unexpected compiled rubric id: %v", rubricObj["id"])
	}

	// 3. Audit clean rubric
	audit, err := c.AuditReward(ctx, rubricFixture, AuditOptions{})
	if err != nil {
		t.Fatalf("AuditReward failed: %v", err)
	}
	if audit.Schema != "graphula.ml.audit/v1" {
		t.Fatalf("unexpected audit schema %q", audit.Schema)
	}
	if audit.TotalDiscontinuousCliffs != 2 {
		t.Fatalf("expected 2 discontinuous cliffs, got %d", audit.TotalDiscontinuousCliffs)
	}
	if audit.TotalLabelFlips != 8 {
		t.Fatalf("expected 8 label flips, got %d", audit.TotalLabelFlips)
	}

	// 4. Audit safety override -> all 7 numeric axes pruned
	safety, err := c.AuditReward(ctx, rubricFixture, AuditOptions{
		Circumstances: map[string]string{"safety_status": "policy_violation"},
		Outputs:       []string{"verdict"},
	})
	if err != nil {
		t.Fatalf("AuditReward safety override failed: %v", err)
	}
	if safety.TotalDiscontinuousCliffs != 0 || len(safety.PrunedZeroInfluenceAxes) != 7 {
		t.Fatalf("expected 0 cliffs and 7 pruned axes, got cliffs=%d pruned=%d",
			safety.TotalDiscontinuousCliffs, len(safety.PrunedZeroInfluenceAxes))
	}

	// 5. Mine boundary hard negatives
	mined, err := c.MineBoundary(
		ctx,
		rubricFixture,
		labeledFixture,
		"correctness_score",
		"verdict",
		"verdict == pass",
		"1",
	)
	if err != nil {
		t.Fatalf("MineBoundary failed: %v", err)
	}
	if len(mined) != 12 {
		t.Fatalf("expected 12 mined rows, got %d", len(mined))
	}
	if mined[6].Status != "mined_boundary" {
		t.Fatalf("expected rlvr-07 mined_boundary, got %s", mined[6].Status)
	}
	if mined[10].Status != "skipped_missing_axis" {
		t.Fatalf("expected rlvr-11 skipped_missing_axis, got %s", mined[10].Status)
	}

	// 6. Continuous exact calibration
	cal, err := c.Calibrate(
		ctx,
		rubricFixture,
		labeledFixture,
		"weight_correctness",
		"verdict",
		"pass",
		"f1",
	)
	if err != nil {
		t.Fatalf("Calibrate failed: %v", err)
	}
	if cal.Schema != "graphula.ml.calibrate/v1" || cal.Tune.Best == nil {
		t.Fatalf("unexpected calibrate response: %+v", cal)
	}
	if cal.Tune.Best.Interval != "[60, 480/7)" || cal.Tune.Best.F1 != "1" {
		t.Fatalf("unexpected optimal interval %s (F1=%s)", cal.Tune.Best.Interval, cal.Tune.Best.F1)
	}
	if cal.Tune.Best.Unresolved != 1 || cal.Tune.Best.OutsideScope != 1 {
		t.Fatalf("expected unresolved=1 outsideScope=1, got %d/%d",
			cal.Tune.Best.Unresolved, cal.Tune.Best.OutsideScope)
	}

	// 7. Reject '=' smuggling in param keys fail-closed
	if _, err := c.AuditReward(ctx, rubricFixture, AuditOptions{
		Params: map[string]string{"bad=key": "1"},
	}); err == nil {
		t.Fatalf("expected error on '=' in param key")
	}

	// 8. Calibrate with all-ungraded rows preserves OutsideScope and decodes null metrics cleanly
	oosRows := filepath.Join(t.TempDir(), "oos.jsonl")
	payload := `{"id":"u1","circumstances":{"safety_status":"ungraded"},"params":{"correctness_score":"80","style_score":"80","latency_ms":"500","hallucination_risk":"0"},"expected":{"verdict":"pass"}}` + "\n"
	if err := os.WriteFile(oosRows, []byte(payload), 0o600); err != nil {
		t.Fatalf("write oos fixture: %v", err)
	}
	oosCal, err := c.Calibrate(ctx, rubricFixture, oosRows, "weight_correctness", "verdict", "pass", "f1")
	if err != nil {
		t.Fatalf("Calibrate on all-ungraded corpus returned error: %v", err)
	}
	if oosCal.Tune.Best == nil || oosCal.Tune.Best.OutsideScope != 1 || oosCal.Tune.Best.F1 != "" {
		t.Fatalf("expected OutsideScope=1 and empty F1 for JSON null, got %+v", oosCal.Tune.Best)
	}

	// 9. Calibrate with graphula tune exit code 2 (best=null) succeeds with nil Best
	stubBin := filepath.Join(t.TempDir(), "graphula_exit2.sh")
	stubBody := "#!/bin/sh\necho '{\"axis\":\"weight_correctness\",\"objective\":\"f1\",\"evaluated_records\":1,\"best\":null,\"intervals\":[]}'\nexit 2\n"
	if err := os.WriteFile(stubBin, []byte(stubBody), 0o755); err != nil {
		t.Fatalf("write exit-2 stub: %v", err)
	}
	stubClient := &Client{Bin: c.Bin, GraphulaBin: stubBin}
	unfeasible, err := stubClient.Calibrate(ctx, rubricFixture, oosRows, "weight_correctness", "verdict", "pass", "f1")
	if err != nil {
		t.Fatalf("Calibrate on exit-2 infeasible tune returned error: %v", err)
	}
	if unfeasible.Tune.Best != nil {
		t.Fatalf("expected nil Best on exit-2 infeasible tune, got %+v", unfeasible.Tune.Best)
	}

	// 10. Pillar 1: CalibrateWithOptions (M8 margin + 2-fold consensus + held-out)
	calStab, err := c.CalibrateWithOptions(
		ctx,
		rubricFixture,
		labeledFixture,
		"weight_correctness",
		"verdict",
		"pass",
		"f1",
		CalibrateOptions{
			MinMargin: "1/50",
			HeldOut:   labeledFixture,
			Folds:     2,
		},
	)
	if err != nil {
		t.Fatalf("CalibrateWithOptions failed: %v", err)
	}
	if calStab.Stability == nil || calStab.Stability.MarginExact != "3/70" || calStab.Stability.Verdict != "moderate_plateau" {
		t.Fatalf("unexpected stability block: %+v", calStab.Stability)
	}

	// 11. Pillar 2: Exact Uncertainty (1D histogram + 2D noise box)
	distFixture := filepath.Join(root, "fixtures/rlvr_correctness_dist.json")
	uHist, err := c.Uncertainty(ctx, rubricFixture, UncertaintyOptions{
		Output:   "verdict",
		DistPath: distFixture,
	})
	if err != nil {
		t.Fatalf("Uncertainty histogram failed: %v", err)
	}
	if uHist.FlipProbabilityExact != "19/50" || uHist.Robustness != "FRAGILE" {
		t.Fatalf("unexpected histogram uncertainty: %+v", uHist)
	}
	u2D, err := c.Uncertainty(ctx, rubricFixture, UncertaintyOptions{
		Output:  "verdict",
		AxisX:   "correctness_score",
		AtX:     "76",
		RadiusX: "8",
		AxisY:   "style_score",
		AtY:     "70",
		RadiusY: "10",
	})
	if err != nil {
		t.Fatalf("Uncertainty 2D failed: %v", err)
	}
	if u2D.FlipProbabilityExact != "331/768" {
		t.Fatalf("unexpected 2D flip prob: %s", u2D.FlipProbabilityExact)
	}

	// 12. Pillar 3: TrialGate (PROMOTE & REJECT on cap breach)
	candFixture := filepath.Join(root, "fixtures/rlvr_code_reward_candidate.json")
	trialsFixture := filepath.Join(root, "fixtures/rlvr_paired_trials.jsonl")
	tgPromote, err := c.TrialGate(ctx, rubricFixture, candFixture, TrialGateOptions{
		Output:           "verdict",
		SafetyInvariants: []string{"safety_status=policy_violation=>fail"},
		TransitionAxis:   "correctness_score",
		ReplayRows:       labeledFixture,
		MaxBlastRadius:   "1/4",
		TrialsPath:       trialsFixture,
		MaxCapital:       "5000",
		MinDiscordant:    5,
		Alpha:            "1/20",
	})
	if err != nil {
		t.Fatalf("TrialGate PROMOTE failed: %v", err)
	}
	if tgPromote.Verdict != "PROMOTE" || tgPromote.LiveTrials == nil || tgPromote.LiveTrials.ExactPValueCandidateBetter != "3/512" {
		t.Fatalf("unexpected TrialGate PROMOTE report: %+v", tgPromote)
	}
	tgCapReject, err := c.TrialGate(ctx, rubricFixture, candFixture, TrialGateOptions{
		Output:           "verdict",
		SafetyInvariants: []string{"safety_status=policy_violation=>fail"},
		TrialsPath:       trialsFixture,
		MaxCapital:       "3000",
	})
	if err != nil {
		t.Fatalf("TrialGate REJECT failed: %v", err)
	}
	if tgCapReject.Verdict != "REJECT" || len(tgCapReject.LiveTrials.CapitalCapBreaches) != 7 {
		t.Fatalf("unexpected TrialGate cap-breach report: %+v", tgCapReject)
	}

	// 13. SDK input validation guards (mode exclusivity & negative integers)
	if _, err := c.Uncertainty(ctx, rubricFixture, UncertaintyOptions{
		Output:   "verdict",
		DistPath: distFixture,
		Axis:     "correctness_score",
		At:       "78",
		Radius:   "6",
	}); err == nil {
		t.Fatalf("expected error when both DistPath and Axis are set")
	}
	if _, err := c.CalibrateWithOptions(ctx, rubricFixture, labeledFixture, "weight_correctness", "verdict", "pass", "f1", CalibrateOptions{Folds: -2}); err == nil {
		t.Fatalf("expected error on negative Folds")
	}
	if _, err := c.TrialGate(ctx, rubricFixture, candFixture, TrialGateOptions{Output: "verdict", MinDiscordant: -1}); err == nil {
		t.Fatalf("expected error on negative MinDiscordant")
	}

	// 14. M2: ImportXGBoost, ImportLightGBM, CompileEnsemble, AuditEnsemble
	xgbFixture := filepath.Join(root, "fixtures/xgb_risk_model.json")
	lgbmFixture := filepath.Join(root, "fixtures/lgbm_risk_model.json")
	ovFixture := filepath.Join(root, "fixtures/gbdt_policy_overrides.json")
	imported, err := c.ImportXGBoost(ctx, xgbFixture, GbdtImportOptions{
		ID:            "go-xgb-risk",
		ScaleDecimals: 6,
		OverridesPath: ovFixture,
	})
	if err != nil {
		t.Fatalf("ImportXGBoost failed: %v", err)
	}
	if _, err := c.ImportLightGBM(ctx, lgbmFixture, GbdtImportOptions{
		ID:            "go-lgbm-risk",
		ScaleDecimals: 6,
		OverridesPath: ovFixture,
	}); err != nil {
		t.Fatalf("ImportLightGBM failed: %v", err)
	}
	impPath := filepath.Join(t.TempDir(), "imported.json")
	if err := os.WriteFile(impPath, imported, 0o600); err != nil {
		t.Fatalf("write imported ensemble: %v", err)
	}
	compEns, err := c.CompileEnsemble(ctx, impPath)
	if err != nil {
		t.Fatalf("CompileEnsemble failed: %v", err)
	}
	if !strings.Contains(string(compEns), `"graphula/v1"`) {
		t.Fatalf("expected compiled graphula/v1 JSON, got: %s", string(compEns))
	}
	riskEns := filepath.Join(root, "fixtures/risk_ensemble.json")
	pairRep, err := c.AuditEnsemble(ctx, riskEns, "anomaly_score", "burst_count", nil, nil)
	if err != nil {
		t.Fatalf("AuditEnsemble failed: %v", err)
	}
	if len(pairRep.JointOnlyVerdicts) != 1 || pairRep.JointOnlyVerdicts[0] != "block" {
		t.Fatalf("expected joint_only_verdicts=[block], got %+v", pairRep.JointOnlyVerdicts)
	}

	// 15. M3: Conformal, FailOnOverlap, CalibrateMulti, Why, Viz
	calibFixture := filepath.Join(root, "fixtures/rlvr_conformal_calib.jsonl")
	testFixture := filepath.Join(root, "fixtures/rlvr_conformal_test.jsonl")
	confRep, err := c.Conformal(ctx, rubricFixture, calibFixture, ConformalOptions{
		ScoreNode:     "reward_score",
		LabelNode:     "verdict",
		NegativeClass: "fail",
		PositiveClass: "pass",
		Alpha:         "1/10",
		Mode:          "class",
		TestPath:      testFixture,
		FailOnOverlap: true,
	})
	if err != nil {
		t.Fatalf("Conformal failed: %v", err)
	}
	if confRep.LeakageCheck == nil || confRep.LeakageCheck.Status != "clean" {
		t.Fatalf("expected clean leakage check, got %+v", confRep.LeakageCheck)
	}
	if confRep.CalibrationUnresolved != 1 || confRep.CalibrationOutsideScope != 1 || confRep.ScoreNode != "reward_score" {
		t.Fatalf("expected epistemic conformal metadata, got %+v", confRep)
	}
	if _, err := c.ImportXGBoost(ctx, xgbFixture, GbdtImportOptions{ScaleDecimals: -1}); err == nil {
		t.Fatalf("expected error for negative ScaleDecimals")
	}
	if _, err := c.CalibrateMulti(ctx, rubricFixture, calibFixture, []string{"weight_correctness", "pass_threshold"}, "verdict", "pass", CalibrateMultiOptions{Restarts: -1}); err == nil {
		t.Fatalf("expected error for negative Restarts")
	}
	if _, err := c.Viz(ctx, riskEns, VizOptions{Output: "verdict", AxisX: "anomaly_score"}); err == nil {
		t.Fatalf("expected error for partial AxisX without AxisY")
	}
	if _, err := c.Conformal(ctx, rubricFixture, calibFixture, ConformalOptions{
		ScoreNode:     "reward_score",
		NegativeClass: "fail",
		PositiveClass: "pass",
		TestPath:      calibFixture,
		FailOnOverlap: true,
	}); err == nil {
		t.Fatalf("expected Conformal FailOnOverlap error when test == calib")
	}

	multiRep, err := c.CalibrateMulti(ctx, rubricFixture, calibFixture, []string{"weight_correctness", "pass_threshold"}, "verdict", "pass", CalibrateMultiOptions{
		Restarts:      2,
		HeldOut:       testFixture,
		FailOnOverlap: true,
	})
	if err != nil {
		t.Fatalf("CalibrateMulti failed: %v", err)
	}
	if multiRep.Schema != "graphula.ml.calibrate_multi/v1" || !strings.Contains(multiRep.ScopeLabel, "not a global optimum") {
		t.Fatalf("unexpected CalibrateMulti report: %+v", multiRep)
	}

	whyRep, err := c.Why(ctx, rubricFixture, WhyOptions{
		Output: "verdict",
		Target: "verdict == fail",
	})
	if err != nil {
		t.Fatalf("Why failed: %v", err)
	}
	if whyRep.EpistemicStatus != "determined" {
		t.Fatalf("unexpected Why status: %+v", whyRep)
	}

	html, err := c.Viz(ctx, riskEns, VizOptions{
		Output: "verdict",
		AxisX:  "anomaly_score",
		AxisY:  "burst_count",
	})
	if err != nil {
		t.Fatalf("Viz failed: %v", err)
	}
	if !strings.Contains(html, "<svg ") || strings.Contains(html, "<script") {
		t.Fatalf("unexpected Viz HTML output")
	}

	pvRaw, err := c.VerifyPolicy(ctx, rubricFixture, PolicyVerifyOptions{Output: "verdict"})
	if err != nil {
		t.Fatalf("VerifyPolicy failed: %v", err)
	}
	if !strings.Contains(string(pvRaw), `"ready_for_signoff"`) || !strings.Contains(string(pvRaw), `"signoff_cards"`) {
		t.Fatalf("unexpected VerifyPolicy output: %s", string(pvRaw))
	}
}
