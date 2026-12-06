// Package graphulaml provides a zero-dependency, CGO_ENABLED=0 Go SDK
// wrapping the graphula-ml CLI for exact ML/RLVR reward auditing,
// decision-tree compilation, boundary mining, and continuous calibration.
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
}

// CalibrateReport is the canonical graphula.ml.calibrate/v1 payload.
type CalibrateReport struct {
	Schema       string      `json:"schema"`
	GraphID      string      `json:"graph_id"`
	SourceSchema string      `json:"source_schema"`
	Tune         TuneSummary `json:"tune"`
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

func sortedKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
