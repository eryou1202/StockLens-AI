# Current Research State

| Field | Value |
| --- | --- |
| Last updated | 2026-08-03 |
| Data as of | 2026-07-31 |
| Current research stage | Post-July independent Baseline refresh is ready for Preflight |
| Current blocker | The versioned extension must first prove frozen overlap parity; an early checkpoint cannot make a formal stability decision until ten mature 5D dates exist |
| Next executable step | Run the read-only Post-July Independent Refresh Preflight, then one versioned extension only if it passes |

## Data And Baseline

- Research dataset: `data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv`
- Dataset: 188,164 rows, 500 symbols, maximum date 2026-07-31, duplicate key count 0.
- Baseline OOF: `data/ml/evaluation/unified_oof_predictions.csv`
- OOF: 98,530 rows, 199 prediction dates, maximum prediction date 2026-07-31,
  duplicate key count 0.
- Baseline: fixed liquid500, 72 features, `future_top30_5d`, Logistic Regression,
  monthly expanding walk-forward, trading-calendar maturity purge, `after_close`.

## July Failure Diagnostics

- Data drift detected: true; 64 of 72 features drifted.
- Coefficient instability: false; score collapse: false.
- Mature 5D dates: 18; non-overlapping 5D cohorts: 4.
- Failure evidence is broad and persistent rather than one isolated date or stock.

## Frozen June And July Replay

- June pipeline July Top20 average excess: approximately -4.3753%.
- July pipeline July Top20 average excess: approximately -5.5455%.
- Average rank Spearman: approximately 0.9764.
- Average Top20 Jaccard: approximately 0.6492.
- Retraining effect: mixed or inconclusive; retraining is not isolated as the
  primary cause.

## Executable Contract

Frozen directory:
`data/ml/executable_evaluation_runs/month_end_20260731_contract_a`

- Parity replay: passed.
- Outcome contract parity: passed.
- Stored contract replayable: true.
- Market data hash match: true.
- Mismatch row count: 0.
- Counterfactual allowed by data contracts: true.

## Training Memory Date Contract

- Baseline dataset freshness: 2026-07-31.
- Baseline OOF freshness: 2026-07-31.
- Challenger design data end: 2026-07-24.
- Diagnostic July end: 2026-07-24.
- Regime-Interaction v1 retains its archived 2026-07-24 fixed date.

Dataset freshness advances with the validated Baseline. The 2026-07-24 design
boundary remains frozen because later 5D labels were not part of the original
acceptance design.

## Training Memory Result

- `training_memory_hypothesis_status`: `not_supported`.
- Rolling126: `rejected`.
- ExpHalfLife63: `rejected`.
- Next research direction: `nonlinear_same_target_candidate`.

These frozen results are not retried or retuned. Nonlinear Same-Target v1 changes
only the estimator from Baseline Logistic Regression to one fixed-parameter
`HistGradientBoostingClassifier`; features, target, windows, purge, prediction
keys, executable policy, costs, periods, and acceptance safety lines stay fixed.

## Nonlinear Same-Target Result

- HistGradientBoosting candidate status: `rejected`.
- Acceptance: 6 rules passed and 6 failed.
- Diagnostic July full-period Top20 5D net-excess improvement: approximately
  +0.478 percentage points, below the +1.0-point threshold.
- Diagnostic July non-overlapping 5D delta: approximately -0.915 points.
- Pre-July delta: approximately -0.532 points; full-history delta: approximately
  -0.438 points; 2026 Q2 delta: approximately -1.639 points.
- Turnover increase: approximately +0.435.
- Baseline remains unchanged and is still the read-only Champion Baseline.

HGB failure diagnostics are completed with decision
`nonlinear_signal_not_useful`. The current stage is read-only Baseline
failure/opportunity diagnosis. No second nonlinear candidate, retuning, new
feature, new label, or promotion path has been approved. The frozen
Full summary contains an inherited estimator-description error; the independent
`nonlinear_same_target_result_errata.json` records the correction without changing
metrics, summary, metadata, or OOF bytes.

All current challengers are rejected: Regime-Interaction Logistic v1, Rolling126,
ExpHalfLife63, and fixed-parameter HistGradientBoosting v1. Baseline Logistic
remains unchanged.

## Baseline Failure/Opportunity v1.1 Contract

- `context_universe_return_5d` and `context_breadth_up_ratio_5d` are Dataset
  features visible on the prediction date. They are used only for historical
  buckets, similarity, distribution shift, and ex-ante identifiability analysis.
- Primary retrospective market/ranking quadrants use the fixed-Universe OOF
  realized outcomes: equal-weight `future_return_5d` and its positive-return
  ratio across the prediction date's Baseline OOF rows. They are never live
  rules or training features.
- A mature date with Top20 net return at or below zero is an insufficient
  opportunity signal even when its relative net excess is positive. A mature
  date with both positive Top20 net return and net excess is
  `no_failure_detected`, not an unknown structural change.
- Frozen Outcomes alignment is strict by
  `prediction_date + symbol + prediction_timing + horizon`; physical CSV row
  order is informational and cannot block an otherwise exact keyed contract.

## Baseline Failure/Opportunity Result

- Diagnostic status: `completed_read_only`.
- Primary conclusion: `insufficient_opportunity_supported`.
- July mature 5D dates: 18.
- July Top20 absolute net return was nonpositive on 17 of 18 mature dates.
- July market bad + ranking bad occurred on 16 of 18 mature dates.
- July therefore contained both severe opportunity insufficiency and broad
  cross-sectional ranking failure.
- Baseline remains unchanged.
- All current challengers remain rejected.
- No new model, exposure rule, recommendation-count change, cash-weight change,
  Shadow promotion, or production change is approved.
- July remains a design and diagnostic period and cannot serve as independent
  validation for a new rule.

## Opportunity Gate Counterfactual v1

- Full result: `data/ml/exposure_research/opportunity_gate_v1/` with 199 selected
  prediction dates; `candidate_status=rejected`, 13 acceptance rules passed, two
  failed, and none inconclusive.
- Failed safety rules: `pre_july_net_return_safety=-0.004396667773818728`
  versus `-0.003`, and `q2_net_return_safety=-0.010375682982281892` versus
  `-0.005`.
- Frozen parity passed, protected inputs remained unchanged, no training was
  performed, and Baseline ranks remained unchanged.
- The frozen research rule may change total stock exposure among `FULL` (1.00),
  `REDUCED` (0.50), and `CASH` (0.00); it may not change Baseline ranks or selected
  stocks.
- Thresholds use only strictly prior prediction dates with a 60-date warm-up.
- Top20 is primary and Top10 is sensitivity only. Internal stock weights remain
  equal and failed executions remain cash under `no_replacement_cash`.
- Opportunity Gate v1 remains rejected. 13/15 Acceptance passed; the failed
  safeguards are pre-July and Q2 safety.
- Failure Diagnostics completed with status `completed_read_only` and primary
  conclusion `july_specific_protection_not_generalizable`.
- No Shadow, Production, recommendation, position, acceptance, threshold,
  exposure-state, or Gate v2 change is approved.
- Gate v1 research line is closed. The research-only hypothesis is independent
  validation of state-trigger transportability using future independent data;
  it does not restore Gate candidate eligibility.

## Current Restrictions

Do not change Baseline, target, features, Logistic parameters, the frozen nonlinear
parameters, acceptance thresholds, executable policy, or frozen contract. Do not
retry Rolling126, ExpHalfLife63, Regime-Interaction v1, or the rejected HGB Full.
Do not train or design a second nonlinear model from July diagnostics. Do not write
Model Registry, live Shadow, recommendations, or production state.

## Post-July Independent Refresh

The validated Daily Ops working Dataset now provides post-2026-07-31 feature
coverage for an isolated research extension. The extension is not a new model or
an OOF rebuild: it preserves the frozen historical OOF by keyed reference and
fits the same Baseline contract only for later prediction dates. Its Dataset
manifest records the feature-data end separately from the cache-derived future
label observation cutoff. With fewer than ten fully mature post-July 5D dates,
the only permitted result is `early_independent_checkpoint`; no stability,
Gate, Shadow, Registry, recommendation, or Production decision is allowed.

## Immediate Research TODO

| Priority | Task | Exit condition |
| --- | --- | --- |
| 1 | Preserve the completed July research archive | Archive validation remains ready with no hash mismatch and frozen directories are not overwritten |
| 2 | Mark the July investigation phase as completed | Current state records opportunity insufficiency, ranking failure, rejected challengers, and unchanged Baseline |
| 3 | Pause new model experiments | No RandomForest, XGBoost, LightGBM, new weighting scheme, retuning, or July-driven model selection is started |
| 4 | Keep Opportunity Gate v1 closed | The rejected Gate and completed read-only diagnostics remain archived without Shadow, Production, or v2 approval |
| 5 | Wait for future independent data | No state-trigger rule is retuned from July or reused as an approved candidate |
| 6 | Keep Gate v1 rejected | No Shadow, Production, v2, threshold, or exposure change is approved from the completed failure diagnosis |
| 7 | Wait for post-2026-07-31 independent data | At least one newly mature 5D cohort is available for an initial future check |
| 8 | Wait for post-2026-07-31 independent data | At least five new trading days and one newly mature 5D cohort are available |
| 9 | Keep production unchanged | No recommendation-count, cash-weight, exposure, Registry, live Shadow, or formal recommendation change is approved |

## After Five New Trading Days TODO

| Order | Task | Evidence required |
| --- | --- | --- |
| 1 | Refresh canonical market cache and rebuild the approved data line | Coverage, schema, conflict, and manifest checks pass |
| 2 | Advance Dataset and Baseline OOF together | Dataset metadata and full OOF maximum date match |
| 3 | Mature and update outcomes | 1D/3D/5D/10D maturity counts remain separate |
| 4 | Rerun stability and failure diagnostics | Pending rows excluded from completed performance |
| 5 | Compare future independent dual Shadow evidence | No reuse of diagnostic July as independent validation |
