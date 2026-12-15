# Post-July Independent Refresh

This runbook creates a versioned research-only Baseline extension after the
frozen July 2026 research phase. It does not update the frozen Dataset, frozen
Baseline OOF, Executable Contract A, Gate, Shadow, Registry, recommendations,
or positions.

## Preconditions

- The daily working Dataset must already be validated by ML Shadow Daily Ops.
- Its adjacent `.csv.meta.json` Daily Ops sidecar must exist and agree on the
  target date, final feature date, 500-symbol universe, 72 ordered features,
  labels, and cache-only provenance.
- The frozen July Dataset and OOF must still match their recorded SHA256 values.
  Historical training signal-time fields are read from the frozen Dataset. The
  daily working Dataset may contribute only schema-declared labels that changed
  from pending to mature on those same historical keys; dates after the frozen
  Dataset maximum retain their complete working rows.
- Frozen Executable Contract A must validate before any extension is generated.
- The destination `data/ml/post_july_refresh/20260814/` must not already exist.

## Preflight

```powershell
.\.venv\Scripts\python.exe -m scripts.run_research_preflight `
  --workflow post-july-independent-refresh `
  --post-july-target-date 2026-08-14 `
  --post-july-working-dataset data/ml/daily_refresh/ml_research_dataset_liquid500_context_relative_daily_20260814.csv `
  --post-july-output-dir data/ml/post_july_refresh/20260814 `
  --output data/research_state/post_july_independent_refresh_preflight.json
```

Continue only when `workflow_ready=true`. Preflight is read-only and reports the
working Dataset's feature end, cache-derived label observation cutoff, label
frontiers, frozen contracts, and the output-directory guard.

Contract A is checked as immutable July evidence: the Contract manifest and its
outcomes, metadata, audit, Baseline OOF, and source-manifest file must still
match their declared hashes. Its historical source CSV bytes are not compared
with the mutable canonical cache. The current canonical cache is separately
validated as the new extension input by the Post-July snapshot contract.

## Execute Once

```powershell
.\.venv\Scripts\python.exe -m scripts.run_post_july_independent_refresh `
  --mode execute `
  --target-date 2026-08-14 `
  --working-dataset data/ml/daily_refresh/ml_research_dataset_liquid500_context_relative_daily_20260814.csv `
  --frozen-dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --frozen-oof data/ml/evaluation/unified_oof_predictions.csv `
  --frozen-metadata data/ml/evaluation/unified_model_evaluation_metadata.json `
  --frozen-summary data/ml/evaluation/unified_model_evaluation_summary.json `
  --executable-contract-dir data/ml/executable_evaluation_runs/month_end_20260731_contract_a `
  --canonical-cache-dir data/ml/cache/baostock/1d/qfq
```

The command first writes a private sibling staging directory, verifies every
artifact and protected-input hash, then atomically commits only the complete
run to `data/ml/post_july_refresh/20260814/`. It copies the working Dataset into
`dataset/`, keeps the frozen historical OOF as an authoritative direct reference
without replaying it, and fits the same monthly expanding Logistic contract only
for prediction dates after the frozen OOF maximum. It exits rather than
overwriting an existing version directory.

## Read The Checkpoint

Check these fields in `post_july_independent_refresh_summary.json`:

- `frozen_oof_integrity_passed` must be true. The compatibility-named
  `baseline/overlap_parity_report.json` records direct-reference integrity,
  never a historical OOF replay.
- `historical_training_input_parity_passed` must be true. Its report separately
  verifies immutable historical feature parity and the permitted label-transition
  audit for rows that the post-July windows could use.
- `checkpoint_status` is `early_independent_checkpoint` until at least ten fully
  mature 5D prediction dates exist.
- `formal_stability_decision_allowed` must remain false for an early checkpoint.
- `maturity_summary` keeps pending horizons separate from completed horizons.

`dataset/dataset_manifest.json` records two distinct dates: 
`feature_data_end_date` is the final feature row, while
`label_observation_cutoff_date` is derived from the validated canonical-cache
common trading calendar. They are intentionally not assumed equal.

The `analysis/post_july_daily_metrics.csv` file contains every post-July date and
horizon. Pending rows have null performance metrics; they are not zero returns.
The July comparison is descriptive only and cannot restore a rejected Gate or
approve a new model.
