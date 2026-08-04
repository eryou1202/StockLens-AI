# Baseline Failure Mechanism & Opportunity Diagnostics v1.1

This workflow is a read-only post-hoc diagnosis of the frozen Baseline Logistic
OOF and Frozen Executable Outcomes. It does not train a model, alter features or
labels, rerun HGB, change a recommendation count, or create a live gate.

## A. Preflight

```powershell
.\.venv\Scripts\python.exe -m scripts.run_research_preflight `
  --workflow baseline-failure-opportunity-diagnostics `
  --output data/research_state/baseline_failure_opportunity_preflight.json
```

Continue only when `environment_ready`, `data_contract_ready`,
`executable_contract_ready`, `workflow_contract_ready`, and `workflow_ready` are
all `true`. The check requires the original Dataset, Baseline OOF and metadata,
Frozen Executable Outcomes/manifest, `after_close`, the 72 Baseline features,
`validated_rule`, and `no_replacement_cash`.

## B. Diagnostic Command

```powershell
.\.venv\Scripts\python.exe -m scripts.run_baseline_failure_opportunity_diagnostics `
  --dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --baseline-oof data/ml/evaluation/unified_oof_predictions.csv `
  --baseline-metadata data/ml/evaluation/unified_model_evaluation_metadata.json `
  --baseline-summary data/ml/evaluation/unified_model_evaluation_summary.json `
  --executable-dir data/ml/executable_evaluation_runs/month_end_20260731_contract_a `
  --output-dir data/ml/diagnostics/baseline_failure_opportunity_v1
```

The output directory is intentionally single-use. A nonempty directory stops the
command rather than overwriting a v1 diagnosis. Inputs are SHA-256 checked before
and after computation.

Frozen Outcome alignment is strict by
`prediction_date + symbol + prediction_timing + horizon`. Per-horizon row count,
duplicate keys, missing or extra keys, scores, and ranks must match exactly.
`key_order_match` remains in the audit report, but physical CSV row order is
informational only; an order-only difference records
`physical_row_order_differs_but_keyed_alignment_passed` and does not block the
workflow.

## C. Frozen Definitions

- Prediction-time context is explicitly separate from realized outcomes:
  `context_universe_return_5d` comes from Dataset `return_5d`, and
  `context_breadth_up_ratio_5d` comes from Dataset `breadth_up_ratio_5d`.
  These are historical context features visible at prediction time; they are used
  only for fixed historical terciles, historical similarity, distribution shift,
  and ex-ante environment-identifiability analysis.
- Market-good retrospective definitions use realized fixed-Universe OOF outcomes:
  `realized_universe_return_5d > 0` is the equal-weight mean of all rows'
  `future_return_5d` for the prediction date, while
  `realized_universe_up_ratio_5d > 0.50` is the matching positive-return share.
  Neither realized field is a live rule, a training feature, or an input to a
  future recommendation decision.
- Ranking-good definitions: Top20 5D validated-rule net excess above zero, and
  separately daily score Spearman above zero.
- Opportunity groups use the signs of Top20 5D net return and net excess. Zero is
  nonpositive so the four groups remain mutually exclusive.
- `insufficient_opportunity_signal` is true for every mature date with Top20 5D
  net return at or below zero, including
  `absolute_nonpositive_relative_positive`: ranking may still be useful, but
  holding equities was not absolutely profitable.
- `no_failure_detected_signal` applies when mature Top20 net return and net
  excess are both positive. `unknown_structural_change_signal` is reserved for a
  mature negative or anomalous date not captured by the predefined market,
  ranking, execution, or opportunity signals; absence of a failure signal is not
  structural change.
- Continuous context buckets use full-OOF historical terciles. Cutpoints are not
  selected from returns, July results, or later diagnostics.
- Non-overlapping review selects mature 5D dates at positions `0, 5, 10, ...`.
  Drawdown is calculated only on that non-overlapping equity sequence.

The four market/ranking quadrants are retrospective explanations, not real-time
rules. July 2026 is a design and diagnostic period; no opportunity gate can be
validated with July itself. Any future hypothesis needs at least an independent
mature 5D cohort or monthly evidence.

Daily output also keeps separate diagnostic flags for market-level failure,
ranking failure, execution-limited cash, insufficient opportunity, and unknown
structural change. These flags can overlap and are never converted into a live
recommendation rule.

## D. Outputs

`data/ml/diagnostics/baseline_failure_opportunity_v1/` contains:

- `daily_failure_classification.csv`
- `market_ranking_quadrants.csv`
- `opportunity_sufficiency.csv`
- `context_bucket_performance.csv`
- `historical_similarity.csv`
- `distribution_shift.csv`
- `non_overlapping_review.csv`
- `diagnostic_summary.json`
- `diagnostic_metadata.json`

The only possible conclusions are `market_and_ranking_failure_supported`,
`market_bad_but_ranking_still_useful`, `ranking_failure_independent_of_market`,
`insufficient_opportunity_supported`, and `mixed_or_inconclusive`. None permits a
model, Shadow, production, recommendation-count, or cash-weight change.

## E. Mandatory Stops

Stop when an input hash, Dataset/OOF key, frozen outcome key, executable manifest,
72-feature contract, `after_close` timing, `validated_rule` tier, or
`no_replacement_cash` policy fails validation. Do not add thresholds, rerun HGB,
train a new candidate, or treat pending outcomes as losses.
