# Training Memory Counterfactual Runbook

This is the operator guide for Training Memory v1. Run commands from the repository
root. Every Python command uses the project interpreter explicitly. Do not replace
it with `python`, `py`, an activated environment, or a `$PY` variable.

## A. Environment Preflight

```powershell
.\.venv\Scripts\python.exe -m scripts.run_research_preflight `
  --workflow training-memory `
  --output data/research_state/training_memory_preflight.json
```

The terminal should show only environment, data contract, executable contract,
workflow readiness, and report path. Open the JSON for details. Continue only when
`workflow_ready` is `true`.

The repository dependency declaration is `requirements.txt`. To restore missing
packages in an otherwise valid project `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

This Runbook never installs automatically. If `.venv\Scripts\python.exe` itself
cannot start, recreate that environment with an explicitly selected base Python,
then run the dependency command above. Do not fall back to an arbitrary activated
interpreter.

## B. Input Files

Preflight verifies:

- Dataset and its Baseline metadata signature.
- Baseline OOF, metadata, and summary.
- Frozen executable outcomes, metadata, audit, contract manifest, and market source
  manifest under `month_end_20260731_contract_a`.
- Dataset and OOF dates, keys, target, feature count, timing, and protected hashes.

Do not continue if Dataset, metadata, and full OOF maximum dates differ.

## C. Frozen Contract

The Preflight uses the existing frozen contract validator and validates every
selected market CSV and sidecar manifest hash. For a separate read-only parity
reconciliation, use the real reconciliation CLI:

```powershell
.\.venv\Scripts\python.exe -m scripts.reconcile_executable_outcome_contract `
  --executable-outcomes data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_symbol_outcomes.csv `
  --executable-metadata data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_evaluation_metadata.json `
  --executable-audit data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_data_audit.json `
  --baseline-oof data/ml/evaluation/unified_oof_predictions.csv `
  --output-dir data/ml/label_diagnostics/month_end_20260731_reconciliation
```

Omitting `--market-data` intentionally uses the deterministic source roots frozen
in executable metadata.

## D. Smoke Command

<!-- training-memory-smoke-command -->

```powershell
.\.venv\Scripts\python.exe -m scripts.run_training_memory_counterfactual `
  --mode smoke `
  --smoke-date-count 3 `
  --dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --baseline-oof data/ml/evaluation/unified_oof_predictions.csv `
  --executable-outcomes data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_symbol_outcomes.csv `
  --executable-metadata data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_evaluation_metadata.json `
  --executable-audit data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_data_audit.json `
  --executable-contract-manifest data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_contract_manifest.json `
  --output-dir data/ml/challengers/training_memory_v1_smoke `
  --overwrite
```

No date option is needed: Smoke selects the last three prediction dates from the
validated complete Baseline OOF. `--market-data` is omitted so the frozen metadata
controls source selection.

## E. Smoke Acceptance

Stop unless all are true:

- Outcome parity and frozen contract gate pass.
- Dataset, metadata, and complete OOF freshness agree.
- Smoke has exactly the requested prediction dates and aligned Baseline/Rolling/Exp
  keys with duplicate count zero.
- Training windows show maturity purge before Rolling126 selection.
- Exp63 weights and effective sample-size fields are present.
- Baseline and executable protected hashes are unchanged.

Smoke is a mechanics check, not evidence for model promotion.

The latest Smoke dates may have no mature 5D executable outcomes. This is a legal
calendar state: the run must finish with `evaluation_status=smoke_completed`, the
non-overlapping period must report `insufficient_mature_outcomes`, and variant
acceptance remains `inconclusive`. Pending outcomes are not zero returns or failed
variants.

## F. Full Command

Run once only after Smoke review and explicit approval.

<!-- training-memory-full-command -->

```powershell
.\.venv\Scripts\python.exe -m scripts.run_training_memory_counterfactual `
  --mode full `
  --dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --baseline-oof data/ml/evaluation/unified_oof_predictions.csv `
  --executable-outcomes data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_symbol_outcomes.csv `
  --executable-metadata data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_evaluation_metadata.json `
  --executable-audit data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_data_audit.json `
  --executable-contract-manifest data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_contract_manifest.json `
  --output-dir data/ml/challengers/training_memory_v1
```

Full must not include `--start-date` or `--end-date`; the code rejects truncated
Full scope. It also omits `--market-data` to retain the frozen market contract.

## G. Full Acceptance

Review `training_memory_summary.json`, `training_memory_metadata.json`,
`training_window_audit.csv`, all period/date/week comparisons, and both variant OOF
files. Confirm exact OOF key alignment, parity, historical safety, diagnostic July
improvement, weekly costs, turnover, non-overlapping drawdown, and multi-date
evidence. An eligible result means future dual Shadow research only.

## H. Result Files

Primary files are under `data/ml/challengers/training_memory_v1/`:

- `training_memory_summary.json`
- `training_memory_metadata.json`
- `training_window_audit.csv`
- `baseline_vs_variants_by_period.csv`
- `baseline_vs_variants_by_week.csv`
- `executable_outcome_parity.json`

Use saved files for review. Do not paste complete OOF tables or long logs into the
terminal or chat.

## I. Small ZIP

Package only summaries, contracts, and audits, not large OOF CSVs:

```powershell
Compress-Archive -LiteralPath `
  data/ml/challengers/training_memory_v1/training_memory_summary.json, `
  data/ml/challengers/training_memory_v1/training_memory_metadata.json, `
  data/ml/challengers/training_memory_v1/training_memory_spec.json, `
  data/ml/challengers/training_memory_v1/acceptance_spec.json, `
  data/ml/challengers/training_memory_v1/counterfactual_config_hash.json, `
  data/ml/challengers/training_memory_v1/training_window_audit.csv, `
  data/ml/challengers/training_memory_v1/executable_outcome_parity.json `
  -DestinationPath data/ml/challengers/training_memory_v1_review.zip -Force
```

## J. Common Errors

- `ModuleNotFoundError: sklearn`: the wrong Python is running or the declared
  dependencies are missing. Run Preflight, then use the repository dependency
  command. Never auto-install from the workflow.
- Smoke latest dates have no mature 5D Outcome: this is valid. Expect
  `insufficient_mature_outcomes`, empty selected dates, null executable metrics,
  and `smoke_completed`; it must not crash or produce a promotion decision.
- Project `.venv` check fails: stop; do not use `python`, `py`, or an activated
  environment as a substitute.
- Dataset or OOF date mismatch: advance or restore the unified Baseline line; do
  not hardcode a date override.
- Manifest or market hash mismatch: treat the frozen contract as invalid and
  reconcile a new versioned artifact. Never overwrite the old contract.
- Full outputs already exist: stop. A complete v1 result is one-time and immutable.
- Unknown CLI option: inspect `build_parser()` before editing a command.

## K. Mandatory Stop Conditions

Stop on any environment, file, signature, key, date, feature, target, timing,
manifest, market snapshot, rule, cost, parity, or protected-hash failure. Stop if a
command would train Full before Smoke review, truncate Full dates, overwrite an
existing full result, write production state, or require network access.
