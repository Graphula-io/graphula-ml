// Package graphulaml provides a zero-dependency, CGO_ENABLED=0 Go SDK
// wrapping the graphula-ml CLI for exact ML/RLVR reward auditing,
// decision-tree compilation, boundary mining, stability-first calibration,
// exact uncertainty propagation, and paired live-trial promotion gating.
package graphulaml

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"sort"
	"strconv"
	"strings"
)

// Client invokes the graphula-ml CLI binary and decodes canonical JSON outputs.
type Client struct {
	Bin         string
	GraphulaBin string
}

// NewClient constructs a Client using bin, GRAPHULA_ML_BIN, or "graphula-ml" on PATH.
func NewClient(bin string) *Client {
	resolved := bin
	if resolved == "" {
		resolved = os.Getenv("GRAPHULA_ML_BIN")
	}
	if resolved == "" {
		resolved = "graphula-ml"
	}
	return &Client{
		Bin:         resolved,
		GraphulaBin: os.Getenv("GRAPHULA_BIN"),
	}
}

// AuditOptions configures optional fixed parameters, circumstances, and output filters.
type AuditOptions struct {
	Params        map[string]string
	Circumstances map[string]string
	Outputs       []string
}

// AxisCliffs holds exact cliff and label-flip boundaries along one declared axis.
type AxisCliffs struct {
	Axis          string            `json:"axis"`
	Min           string            `json:"min"`
	Max           string            `json:"max"`
	BoundaryCount int               `json:"boundary_count"`
	Boundaries    []json.RawMessage `json:"boundaries"`
}

// AuditReport is the canonical graphula.ml.audit/v1 payload.
type AuditReport struct {
	Schema                   string          `json:"schema"`
	GraphID                  string          `json:"graph_id"`
	SourceSchema             string          `json:"source_schema"`
	TotalDiscontinuousCliffs int             `json:"total_discontinuous_cliffs"`
	TotalLabelFlips          int             `json:"total_label_flips"`
	PrunedZeroInfluenceAxes  []string        `json:"pruned_zero_influence_axes"`
	AxisCliffs               []AxisCliffs    `json:"axis_cliffs"`
	AxisRanking              json.RawMessage `json:"axis_ranking"`
}

// BoundaryResult is a single graphula.ml.boundary/v1 JSONL row.
type BoundaryResult struct {
	Schema  string          `json:"schema"`
	ID      string          `json:"id"`
	Axis    string          `json:"axis"`
	StartAt string          `json:"start_at,omitempty"`
	Target  string          `json:"target,omitempty"`
	Status  string          `json:"status"`
	Best    json.RawMessage `json:"best,omitempty"`
}

// TuneInterval describes one exact rational optimal interval from graphula tune.
// Rate metrics (F1, Precision, Recall, FPR, Accuracy) decode to "" when undefined (JSON null).
type TuneInterval struct {
	Interval     string `json:"interval"`
	Witness      string `json:"witness"`
	Margin       string `json:"margin,omitempty"`
	F1           string `json:"f1"`
	Precision    string `json:"precision"`
	Recall       string `json:"recall"`
	FPR          string `json:"fpr"`
	Accuracy     string `json:"accuracy"`
	Unresolved   int    `json:"unresolved"`
	OutsideScope int    `json:"outside_scope"`
	Feasible     bool   `json:"feasible"`
}

// TuneSummary captures the primary fields of graphula tune --json.
type TuneSummary struct {
	Axis             string            `json:"axis"`
	Objective        string            `json:"objective"`
	EvaluatedRecords int               `json:"evaluated_records"`
	Best             *TuneInterval     `json:"best"`
	Intervals        []json.RawMessage `json:"intervals"`
	HeldOut          json.RawMessage   `json:"held_out,omitempty"`
	KFold            json.RawMessage   `json:"kfold,omitempty"`
}

// CalibrateStability captures exact margin and cross-fold stability diagnostics.
type CalibrateStability struct {
	HasFeasibleInterval bool   `json:"has_feasible_interval"`
	MarginExact         string `json:"margin_exact,omitempty"`
	MarginDecimal       string `json:"margin_decimal,omitempty"`
	ConsensusNonEmpty   *bool  `json:"consensus_non_empty,omitempty"`
	HeldOutF1           string `json:"held_out_f1,omitempty"`
	Verdict             string `json:"verdict"`
}

// CalibrateOptions configures optional M8 stability, held-out, k-fold, and metric constraints.
type CalibrateOptions struct {
	MinMargin     string
	HeldOut       string
	Folds         int
	MaxFPR        string
	MinPrecision  string
	MinRecall     string
	StrictMissing bool
}

// CalibrateReport is the canonical graphula.ml.calibrate/v1 payload.
type CalibrateReport struct {
	Schema       string              `json:"schema"`
	GraphID      string              `json:"graph_id"`
	SourceSchema string              `json:"source_schema"`
	Stability    *CalibrateStability `json:"stability,omitempty"`
	Tune         TuneSummary         `json:"tune"`
}

// UncertaintyOptions configures a 1D noise box, 1D histogram file, or 2D noise box query.
type UncertaintyOptions struct {
	Output        string
	Axis          string
	At            string
	Radius        string
	DistPath      string
	AxisX         string
	AtX           string
	RadiusX       string
	AxisY         string
	AtY           string
	RadiusY       string
	Params        map[string]string
	Circumstances map[string]string
	StrictMissing bool
}

// VerdictProbability records the exact rational probability of one discrete output outcome.
type VerdictProbability struct {
	Outcome            string `json:"outcome"`
	ProbabilityExact   string `json:"probability_exact"`
	ProbabilityDecimal string `json:"probability_decimal"`
	RegimeCount        int    `json:"regime_count"`
}

// UncertaintyReport is the canonical graphula.ml.uncertainty/v1 payload.
type UncertaintyReport struct {
	Schema                 string               `json:"schema"`
	GraphID                string               `json:"graph_id"`
	SourceSchema           string               `json:"source_schema"`
	Mode                   string               `json:"mode"`
	Output                 string               `json:"output"`
	NominalOutcome         string               `json:"nominal_outcome"`
	BoxClamped             bool                 `json:"box_clamped"`
	Domain                 json.RawMessage      `json:"domain"`
	VerdictProbabilities   []VerdictProbability `json:"verdict_probabilities"`
	FlipProbabilityExact   string               `json:"flip_probability_exact"`
	FlipProbabilityDecimal string               `json:"flip_probability_decimal"`
	ReachableOutcomes      []string             `json:"reachable_outcomes"`
	Robustness             string               `json:"robustness"`
}

// TrialGateOptions configures pre-trial safety invariants, blast-radius diffs, and paired live-trial checks.
type TrialGateOptions struct {
	Output           string
	SafetyInvariants []string // e.g. "safety_status=policy_violation=>fail"
	TransitionAxis   string
	ReplayRows       string
	MaxBlastRadius   string
	TrialsPath       string
	MaxCapital       string
	MinDiscordant    int // 0 leaves CLI default (5)
	Alpha            string
}

// TrialGatePreTrial summarizes deterministic pre-flight checks before live deployment.
type TrialGatePreTrial struct {
	SafetyPassed           bool              `json:"safety_passed"`
	BlastRadiusOK          bool              `json:"blast_radius_ok"`
	IncumbentCliffs        int               `json:"incumbent_cliffs"`
	CandidateCliffs        int               `json:"candidate_cliffs"`
	NewDiscontinuousCliffs int               `json:"new_discontinuous_cliffs"`
	SafetyInvariants       []json.RawMessage `json:"safety_invariants"`
	Transition             json.RawMessage   `json:"transition,omitempty"`
	Replay                 json.RawMessage   `json:"replay,omitempty"`
}

// TrialGateLiveTrials summarizes paired live-trial capital and exact binomial sign-test evidence.
type TrialGateLiveTrials struct {
	TotalTrials                  int               `json:"total_trials"`
	CandidateWinsDiscordant      int               `json:"candidate_wins_discordant"`
	IncumbentWinsDiscordant      int               `json:"incumbent_wins_discordant"`
	Ties                         int               `json:"ties"`
	DiscordantTotal              int               `json:"discordant_total"`
	MinDiscordant                int               `json:"min_discordant"`
	AlphaExact                   string            `json:"alpha_exact"`
	ExactPValueCandidateBetter   string            `json:"exact_p_value_candidate_better"`
	PValueCandidateBetterDecimal string            `json:"p_value_candidate_better_decimal"`
	ExactPValueIncumbentBetter   string            `json:"exact_p_value_incumbent_better"`
	NetOutcomeDeltaExact         string            `json:"net_outcome_delta_exact,omitempty"`
	NetOutcomeDeltaDecimal       string            `json:"net_outcome_delta_decimal,omitempty"`
	MaxCapitalObserved           string            `json:"max_capital_observed"`
	CapitalCapBreaches           []json.RawMessage `json:"capital_cap_breaches"`
}

// TrialGateReport is the canonical graphula.ml.trial_gate/v1 payload.
type TrialGateReport struct {
	Schema      string               `json:"schema"`
	IncumbentID string               `json:"incumbent_id"`
	CandidateID string               `json:"candidate_id"`
	Output      string               `json:"output"`
	Verdict     string               `json:"verdict"`
	Reasons     []string             `json:"reasons"`
	PreTrial    TrialGatePreTrial    `json:"pre_trial"`
	LiveTrials  *TrialGateLiveTrials `json:"live_trials,omitempty"`
}

func (c *Client) run(ctx context.Context, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, c.Bin, args...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg != "" {
			return nil, fmt.Errorf("graphula-ml %s failed: %w: %s", args[0], err, msg)
		}
		return nil, fmt.Errorf("graphula-ml %s failed: %w", args[0], err)
	}
	return stdout.Bytes(), nil
}

func (c *Client) appendGraphulaBin(args []string) []string {
	if c.GraphulaBin != "" {
		return append(args, "--graphula-bin", c.GraphulaBin)
	}
	return args
}

// CompileTree compiles a graphula.ml.tree/v1 file into canonical graphula/v1 JSON.
func (c *Client) CompileTree(ctx context.Context, treePath string) (json.RawMessage, error) {
	out, err := c.run(ctx, "compile-tree", treePath)
	if err != nil {
		return nil, err
	}
	var raw json.RawMessage
	if err := json.Unmarshal(out, &raw); err != nil {
		return nil, fmt.Errorf("decode compile-tree JSON: %w", err)
	}
	return raw, nil
}

// CompileRubric compiles a graphula.ml.rubric/v1 file into canonical graphula/v1 JSON.
func (c *Client) CompileRubric(ctx context.Context, rubricPath string) (json.RawMessage, error) {
	out, err := c.run(ctx, "compile-rubric", rubricPath)
	if err != nil {
		return nil, err
	}
	var raw json.RawMessage
	if err := json.Unmarshal(out, &raw); err != nil {
		return nil, fmt.Errorf("decode compile-rubric JSON: %w", err)
	}
	return raw, nil
}

func validateKey(kind, key string) error {
	if strings.TrimSpace(key) == "" {
		return fmt.Errorf("%s key must not be empty", kind)
	}
	if strings.Contains(key, "=") {
		return fmt.Errorf("%s key %q must not contain '='", kind, key)
	}
	return nil
}

// AuditReward audits a rubric, decision tree, or graphula/v1 graph for reward cliffs and pruned axes.
func (c *Client) AuditReward(ctx context.Context, inputPath string, opts AuditOptions) (*AuditReport, error) {
	args := []string{"audit-reward", inputPath}
	for _, k := range sortedKeys(opts.Params) {
		if err := validateKey("param", k); err != nil {
			return nil, err
		}
		args = append(args, "--param", fmt.Sprintf("%s=%s", k, opts.Params[k]))
	}
	for _, k := range sortedKeys(opts.Circumstances) {
		if err := validateKey("circumstance", k); err != nil {
			return nil, err
		}
		args = append(args, "--circumstance", fmt.Sprintf("%s=%s", k, opts.Circumstances[k]))
	}
	for _, o := range opts.Outputs {
		args = append(args, "--output", o)
	}
	args = c.appendGraphulaBin(args)
	args = append(args, "--json")

	out, err := c.run(ctx, args...)
	if err != nil {
		return nil, err
	}
	var rep AuditReport
	if err := json.Unmarshal(out, &rep); err != nil {
		return nil, fmt.Errorf("decode audit-reward JSON: %w", err)
	}
	return &rep, nil
}

// MineBoundary mines minimal-perturbation boundary examples across JSONL evaluation records.
func (c *Client) MineBoundary(
	ctx context.Context,
	inputPath string,
	rowsPath string,
	axis string,
	outputNode string,
	targetExpr string,
	step string,
) ([]BoundaryResult, error) {
	if err := validateKey("axis", axis); err != nil {
		return nil, err
	}
	args := []string{
		"mine-boundary", inputPath,
		"--input", rowsPath,
		"--axis", axis,
		"--output", outputNode,
		"--target", targetExpr,
	}
	if step != "" {
		args = append(args, "--step", step)
	}
	args = c.appendGraphulaBin(args)
	args = append(args, "--json")

	out, err := c.run(ctx, args...)
	if err != nil {
		return nil, err
	}
	var results []BoundaryResult
	sc := bufio.NewScanner(bytes.NewReader(out))
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var item BoundaryResult
		if err := json.Unmarshal([]byte(line), &item); err != nil {
			return nil, fmt.Errorf("decode mine-boundary JSONL: %w", err)
		}
		results = append(results, item)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("scan mine-boundary JSONL: %w", err)
	}
	return results, nil
}

// Calibrate sweeps a tunable parameter continuously over labeled JSONL records.
func (c *Client) Calibrate(
	ctx context.Context,
	inputPath string,
	rowsPath string,
	param string,
	outputNode string,
	positiveLabel string,
	objective string,
) (*CalibrateReport, error) {
	return c.CalibrateWithOptions(ctx, inputPath, rowsPath, param, outputNode, positiveLabel, objective, CalibrateOptions{})
}

// CalibrateWithOptions runs continuous calibration with optional M8 margin, k-fold consensus,
// held-out evaluation, and metric constraints.
func (c *Client) CalibrateWithOptions(
	ctx context.Context,
	inputPath string,
	rowsPath string,
	param string,
	outputNode string,
	positiveLabel string,
	objective string,
	opts CalibrateOptions,
) (*CalibrateReport, error) {
	if err := validateKey("param", param); err != nil {
		return nil, err
	}
	if objective == "" {
		objective = "f1"
	}
	args := []string{
		"calibrate", inputPath,
		"--input", rowsPath,
		"--param", param,
		"--output", outputNode,
		"--positive", positiveLabel,
		"--objective", objective,
	}
	if opts.MinMargin != "" {
		args = append(args, "--min-margin", opts.MinMargin)
	}
	if opts.HeldOut != "" {
		args = append(args, "--held-out", opts.HeldOut)
	}
	if opts.Folds < 0 {
		return nil, fmt.Errorf("folds must be >= 2 (or 0 to disable), got %d", opts.Folds)
	}
	if opts.Folds > 0 {
		args = append(args, "--folds", strconv.Itoa(opts.Folds))
	}
	if opts.MaxFPR != "" {
		args = append(args, "--max-fpr", opts.MaxFPR)
	}
	if opts.MinPrecision != "" {
		args = append(args, "--min-precision", opts.MinPrecision)
	}
	if opts.MinRecall != "" {
		args = append(args, "--min-recall", opts.MinRecall)
	}
	if opts.StrictMissing {
		args = append(args, "--strict-missing")
	}
	args = c.appendGraphulaBin(args)
	args = append(args, "--json")

	out, err := c.run(ctx, args...)
	if err != nil {
		return nil, err
	}
	var rep CalibrateReport
	if err := json.Unmarshal(out, &rep); err != nil {
		return nil, fmt.Errorf("decode calibrate JSON: %w", err)
	}
	return &rep, nil
}

// Uncertainty computes exact rational verdict probabilities over a 1D noise box,
// 1D rational histogram, or 2D noise box without Monte Carlo sampling.
func (c *Client) Uncertainty(ctx context.Context, inputPath string, opts UncertaintyOptions) (*UncertaintyReport, error) {
	if strings.TrimSpace(opts.Output) == "" {
		return nil, fmt.Errorf("uncertainty requires non-empty Output")
	}
	hasDist := opts.DistPath != ""
	has1D := opts.Axis != "" || opts.At != "" || opts.Radius != ""
	has2D := opts.AxisX != "" || opts.AtX != "" || opts.RadiusX != "" || opts.AxisY != "" || opts.AtY != "" || opts.RadiusY != ""
	modes := 0
	if hasDist {
		modes++
	}
	if has1D {
		modes++
	}
	if has2D {
		modes++
	}
	if modes != 1 {
		return nil, fmt.Errorf("uncertainty requires exactly one mode: DistPath, 1D (Axis/At/Radius), or 2D (AxisX/AxisY)")
	}
	args := []string{"uncertainty", inputPath, "--output", opts.Output}
	if hasDist {
		args = append(args, "--dist", opts.DistPath)
	} else if has1D {
		if err := validateKey("axis", opts.Axis); err != nil {
			return nil, err
		}
		if opts.At == "" || opts.Radius == "" {
			return nil, fmt.Errorf("1D uncertainty requires non-empty At and Radius")
		}
		args = append(args, "--axis", opts.Axis, "--at", opts.At, "--radius", opts.Radius)
	} else {
		if err := validateKey("axis-x", opts.AxisX); err != nil {
			return nil, err
		}
		if err := validateKey("axis-y", opts.AxisY); err != nil {
			return nil, err
		}
		if opts.AtX == "" || opts.RadiusX == "" || opts.AtY == "" || opts.RadiusY == "" {
			return nil, fmt.Errorf("2D uncertainty requires non-empty AtX, RadiusX, AtY, and RadiusY")
		}
		args = append(args,
			"--axis-x", opts.AxisX, "--at-x", opts.AtX, "--radius-x", opts.RadiusX,
			"--axis-y", opts.AxisY, "--at-y", opts.AtY, "--radius-y", opts.RadiusY,
		)
	}
	for _, k := range sortedKeys(opts.Params) {
		if err := validateKey("param", k); err != nil {
			return nil, err
		}
		args = append(args, "--param", fmt.Sprintf("%s=%s", k, opts.Params[k]))
	}
	for _, k := range sortedKeys(opts.Circumstances) {
		if err := validateKey("circumstance", k); err != nil {
			return nil, err
		}
		args = append(args, "--circumstance", fmt.Sprintf("%s=%s", k, opts.Circumstances[k]))
	}
	if opts.StrictMissing {
		args = append(args, "--strict-missing")
	}
	args = c.appendGraphulaBin(args)
	args = append(args, "--json")

	out, err := c.run(ctx, args...)
	if err != nil {
		return nil, err
	}
	var rep UncertaintyReport
	if err := json.Unmarshal(out, &rep); err != nil {
		return nil, fmt.Errorf("decode uncertainty JSON: %w", err)
	}
	return &rep, nil
}

// TrialGate evaluates incumbent vs. candidate across pre-trial safety/blast-radius checks
// and optional paired live-trial records, returning PROMOTE, HOLD, or REJECT.
func (c *Client) TrialGate(ctx context.Context, incumbentPath, candidatePath string, opts TrialGateOptions) (*TrialGateReport, error) {
	if strings.TrimSpace(opts.Output) == "" {
		return nil, fmt.Errorf("trial-gate requires non-empty Output")
	}
	args := []string{"trial-gate", incumbentPath, candidatePath, "--output", opts.Output}
	for _, inv := range opts.SafetyInvariants {
		args = append(args, "--safety-invariant", inv)
	}
	if opts.TransitionAxis != "" {
		if err := validateKey("axis", opts.TransitionAxis); err != nil {
			return nil, err
		}
		args = append(args, "--axis", opts.TransitionAxis)
	}
	if opts.ReplayRows != "" {
		args = append(args, "--replay", opts.ReplayRows)
	}
	if opts.MaxBlastRadius != "" {
		args = append(args, "--max-blast-radius", opts.MaxBlastRadius)
	}
	if opts.TrialsPath != "" {
		args = append(args, "--trials", opts.TrialsPath)
	}
	if opts.MaxCapital != "" {
		args = append(args, "--max-capital", opts.MaxCapital)
	}
	if opts.MinDiscordant < 0 {
		return nil, fmt.Errorf("min_discordant must be >= 0, got %d", opts.MinDiscordant)
	}
	if opts.MinDiscordant > 0 {
		args = append(args, "--min-discordant", strconv.Itoa(opts.MinDiscordant))
	}
	if opts.Alpha != "" {
		args = append(args, "--alpha", opts.Alpha)
	}
	args = c.appendGraphulaBin(args)
	args = append(args, "--json")

	out, err := c.run(ctx, args...)
	if err != nil {
		return nil, err
	}
	var rep TrialGateReport
	if err := json.Unmarshal(out, &rep); err != nil {
		return nil, fmt.Errorf("decode trial-gate JSON: %w", err)
	}
	return &rep, nil
}

func sortedKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
