# Roadmap

Graphula-ML is an Apache-2.0 ML/LLM evaluation, RLVR reward-auditing, decision-tree compilation, and continuous calibration layer built strictly on top of public [Graphula](https://github.com/Graphula-io/graphula) (`graphula/v1`).

| Milestone | Scope | Status | Gate |
|---|---|---|---|
| **M0** | Exact JSON/scalar validation + `graphula.ml.tree/v1` and `graphula.ml.rubric/v1` compilers emitting validated `graphula/v1` graphs | **Done** (verified locally) | `hack/acceptance/m0.sh` |
| **M1** | `audit-reward`, `mine-boundary`, `calibrate` CLI workflows + `CGO_ENABLED=0` Go SDK + stdlib Python wrapper (`export_sklearn_tree`) | **Done** (verified locally) | `hack/acceptance/m1.sh` |
| **M2** | Multi-tree additive ensemble compiler (`graphula.ml.ensemble/v1` for XGBoost / LightGBM / GBDT JSON exports) + pairwise interaction boundary audit | **Planned** (unmet skeleton) | `hack/acceptance/m2.sh` |

## Non-goals

- Graphula-ML does **not** train neural networks, replace PyTorch/JAX/scikit-learn, or perform floating-point gradient descent.
- Graphula-ML does **not** fork or re-implement Graphula's rational discretization engine; all exact regime partitioning, cliff detection, flipping, and tuning execute through the canonical `graphula/v1` contract.

See [docs/PHASES.md](docs/PHASES.md) and [docs/DESIGN.md](docs/DESIGN.md) for milestone evidence and architectural boundaries.
