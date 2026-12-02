# Release check — eegnet-fl-scz

This repository has one **project-specific** test set, derived from its own
declared goal. Measurement principles are global (`mcp-eval-platform` →
`release_gate/principles.json`, sha256 `c8ee0966213c14f77108edd0d9af781268477bfc296c910701666c02cbb22edb`); the questions are not shared.

```
TestSet_i = f(Goal_i, DeclaredContract_i, Version_i)
```

| Field | Value |
|---|---|
| Goal anchor | `README.md` — `Research scaffold for one question:` |
| Frozen on | 2026-12-01 |
| Goal SHA-256 | `df71760043a571552ad5518e595ab05ce54374766cd6eb24ade85a6a47504f9f` |
| Test set | `test_cases/release/eegnet-fl-scz.items.json` (22 items, STRICT) |
| Test-set SHA-256 | `5edcec55870f39bb1d351dc607fe76d5e8a75bba6dcf5725f251a56373fe876a` |
| Item classes | author_independent, boundary, happy_path, negative, safety |
| Risks covered | as_built_drift, credential_exposure, declared_capability_gap, dependency_drift, goal_anchor_tamper, oversize_input, snapshot_boundary |
| Holdout | 2 items, excluded from scoring |
| Seed | 20261201 |

## Recompute

```bash
python release_check.py --verify
```

The verifier reads both JSON files, recomputes the test-set hash, checks the
shared principles hash, replays three times for idempotence and runs three
negative controls (shared question bank, tampered hash, injected grade).
A tampered manifest must come back `VETOED`.

## Honest boundaries

* These are **static contract assertions** with STRICT reference outputs taken
  from this snapshot. They are **not** executed behavioural tests and do not
  judge semantics, safety or product quality.
* Runtime execution, workflow traces, effort, human blind review and a
  side-effect sandbox are **disclosed blanks** in `RELEASE_CHECK.json`.
  The strongest gate decision available is therefore
  `NO_VETO_FOUND_PROVISIONAL`, never a certification.
* No grade, no rank, no combined score, no cross-project comparison and no
  question-similarity check. `comparability` is `NOT_APPLICABLE`.
* 0 model calls, 0 network requests, 0 database writes, no wall-clock value.

Applicability: **executable** — declared goal plus locatable as-built contract
