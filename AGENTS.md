# Agent Guidelines — Graphula-ML

1. **Scope:** Graphula-ML is a public Apache-2.0 ML/LLM evaluation, RLVR reward-auditing, decision-tree compilation, boundary-mining, and continuous-calibration layer built strictly on public `Graphula-io/graphula` (`graphula/v1`). Never bundle training frameworks, third-party crates, or non-public code.
2. **Exactness first:** Reject raw IEEE-754 JSON floats in exact scalar fields (`tree.rs`, `rubric.rs`, `json.rs`). Preserve `unresolved` (missing signals) and `outside_scope` (ungraded/out-of-domain states) explicitly — never silently coerce them to `0` or default labels.
3. **Language hierarchy:** Zero-dependency Rust core & CLI (`crates/`), primary stdlib `CGO_ENABLED=0` Go SDK (`bindings/go/`), thin stdlib Python wrapper (`bindings/python/`).
4. **Gate:** Run `sh hack/ci.sh` before claiming any change is green. Never add `.github/workflows/`.
5. **Commits:** Conventional Commits (≤72 chars, closed type set, no "and"), explicit `git add <paths>`, `git commit -s` (DCO), zero `Co-Authored-By:` trailers.
6. **Synthetic data only:** All fixtures, tests, and README outputs must use 100% synthetic ML/RLVR records with zero private or personal information.
