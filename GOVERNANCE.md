# Governance

> **Status: bootstrapping.** Graphula-ML is in early pre-release development (`v0.1.0-alpha.0`) with a single founding maintainer. This document describes the intended maintainer-council model as the project grows. [MAINTAINERS.md](MAINTAINERS.md) records the current maintainer set.

## Roles

- **Contributor** — anyone who submits a pull request, issue, specification review, or synthetic ML evaluation fixture. Contributions require a [DCO](DCO) sign-off.
- **Reviewer** — a contributor with a track record in a subsystem (`spec`, `graphula-ml-core`, `graphula-ml-cli`, `bindings/go`, `bindings/python`, or fixtures) who provides advisory technical review.
- **Maintainer** — holds merge and release authority, listed in [MAINTAINERS.md](MAINTAINERS.md).

## Decision making

- **Routine changes** proceed by lazy consensus: one maintainer approval, a passing local gate (`sh hack/ci.sh`), and no unresolved objections.
- **Substantial or architectural changes** (schema changes, compiler semantics, ensemble compilation, calibration protocol) require an update to `docs/DESIGN.md` and `spec/graphula-ml-v1.md` reviewed before implementation merges.
- **Disagreements** are resolved through documented technical discussion; if consensus cannot be reached, a simple majority of maintainers decides.

## Changes to governance

Adding or removing a maintainer, or amending this document, requires a two-thirds supermajority of current maintainers.

## Code of Conduct

All participation is governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
