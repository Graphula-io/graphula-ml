# Security Policy

## Scope

Graphula-ML is a zero-dependency Rust compiler, CLI, Go SDK, and thin Python wrapper that bridges ML/LLM evaluation rubrics and axis-aligned decision trees onto public [Graphula](https://github.com/Graphula-io/graphula) (`graphula/v1`). Security-relevant bugs include:

- Parser panics, stack overflow, unbounded recursion (bypassing `MAX_TREE_DEPTH`), or memory exhaustion on untrusted JSON or JSONL inputs.
- Bypass of exact scalar validation allowing raw IEEE-754 floats, `NaN`/`Inf`, zero denominators, or scientific notation into compiled `graphula/v1` graphs.
- Command injection, unsafe argument construction, or temporary-file leakage when invoking the `graphula` binary.
- Path traversal or unsafe file writes via `--out`.

## Supported versions

Graphula-ML is pre-release (`v0.1.0-alpha.0`, milestones `M0`–`M1`). Security fixes land directly on `main`.

## Reporting a vulnerability

Do **not** open a public issue for a suspected security vulnerability. Report privately via [GitHub Private Vulnerability Reporting](https://github.com/Graphula-io/graphula-ml/security/advisories/new) to `@VeronAImars`. Include a minimal synthetic reproducer (never real user data or proprietary model weights) and the exact command and commit SHA that triggered it.
