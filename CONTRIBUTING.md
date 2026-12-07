# Contributing to Graphula-ML

Thank you for contributing to Graphula-ML. This repository builds an exact, zero-dependency ML/LLM evaluation and calibration bridge on top of public [Graphula](https://github.com/Graphula-io/graphula) (`graphula/v1`).

## Prerequisites

- Rust toolchain (`cargo`, `rustc`, `rustfmt`, `clippy`)
- Go 1.21+ (`CGO_ENABLED=0` stdlib-only SDK)
- Python 3.10+ (stdlib-only wrapper and acceptance checks)
- Compiled `graphula` CLI binary (`v0.1.0+` for core flows; Graphula M8 / `v0.2.0+` for `--min-margin`/`--held-out`/`--folds` exercised by `sh hack/ci.sh`, on `PATH`, via `GRAPHULA_BIN`, or in a sibling `../graphula/target/release/graphula` checkout)

## Local gate

Every change must pass the single repository gate before opening or updating a pull request:

```sh
sh hack/ci.sh
```

There is no `.github/workflows/` CI automation; contributors and maintainers run `sh hack/ci.sh` locally and paste exact verdicts in the PR body.

## Commit grammar and DCO

1. Use [Conventional Commits](https://www.conventionalcommits.org/) with the closed type set (`feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`, `chore`), lowercase imperative subject ≤72 characters, one logical change per commit.
2. Sign off every commit under the [Developer Certificate of Origin](DCO) (`git commit -s`). The `Signed-off-by:` name and email must match the commit author.
3. Do not add `Co-Authored-By:` or AI attribution trailers.
4. Keep all examples and fixtures 100% synthetic — never commit proprietary datasets, customer logs, or real user inputs.

## Pull requests

Fill in every section of [`.github/pull_request_template.md`](.github/pull_request_template.md): Summary, Gate, Merge preconditions, Review, Ledger, and Checklist. Every number in a PR body must come from a command run during that session.
