## Summary

<!-- What changed and why (1-3 bullets). -->

## Gate

| Check | Command | Verdict |
|---|---|---|
| Repo gate | `sh hack/ci.sh` | |

## Merge preconditions

- [ ] `sh hack/ci.sh` passes locally
- [ ] All commits follow Conventional Commits and carry matching `Signed-off-by:` DCO trailers

## Review

<!-- Key files, subtle invariants, or design trade-offs for reviewers. -->

## Ledger

| Metric | Value | Source |
|---|---|---|
| | | |

## Checklist

- [ ] No raw IEEE-754 floats introduced in exact schema fixtures or compilers
- [ ] Synthetic data only (zero private or real user records)
- [ ] No `.github/workflows/` added
