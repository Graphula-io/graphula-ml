# Roadmap

Graphula-ML is an Apache-2.0 ML/LLM evaluation, RLVR reward-auditing, decision-tree & GBDT ensemble compilation, exact conformal calibration, and governance layer built strictly on top of public [Graphula](https://github.com/Graphula-io/graphula) (`graphula/v1`).

| Milestone | Scope | Status | Gate |
|---|---|---|---|
| **M0** | Exact JSON/scalar validation + `graphula.ml.tree/v1` and `graphula.ml.rubric/v1` compilers emitting validated `graphula/v1` graphs | **Done** (verified locally) | `hack/acceptance/m0.sh` |
| **M1** | `audit-reward`, `mine-boundary`, `calibrate` (M8 margin/folds/held-out), `uncertainty` (1D/2D), `trial-gate` + `CGO_ENABLED=0` Go SDK + stdlib Python wrapper | **Done** (verified locally) | `hack/acceptance/m1.sh` |
| **M2** | Multi-tree additive ensemble compiler (`graphula.ml.ensemble/v1`), zero-dependency XGBoost JSON and LightGBM `dump_model()` importers (explicit quantization boundary + provable score error bound + monotone enforcement), and fast exact 2D pairwise interaction auditor (`audit-ensemble`) | **Done** (verified locally) | `hack/acceptance/m2.sh` |
| **M3** | Exact arbitrary-precision split `conformal` (Mondrian & marginal), canonical row-hash `--fail-on-overlap` leakage guard, M9 `calibrate-multi`, unified `why`, zero-JS CSP HTML/SVG `viz`, and zero-dep JSON-RPC 2.0 `mcp` server | **Done** (verified locally) | `hack/acceptance/m3.sh` |

## Non-goals

- Graphula-ML does **not** train neural networks, replace PyTorch/JAX/scikit-learn/XGBoost/LightGBM, or perform floating-point gradient descent.
- Graphula-ML does **not** fork or re-implement Graphula's rational discretization engine; all exact regime partitioning, cliff detection, flipping, tuning, and directional descent execute through the canonical `graphula/v1` contract.

See [docs/PHASES.md](docs/PHASES.md), [docs/DESIGN.md](docs/DESIGN.md), and [docs/design/m2-m3-ensemble-conformal-viz.md](docs/design/m2-m3-ensemble-conformal-viz.md) for milestone evidence and architectural boundaries.
