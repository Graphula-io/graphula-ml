package graphulaml

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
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
}
