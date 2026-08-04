# Opportunity Sufficiency Gate Counterfactual v1

This is a read-only exposure study on the frozen Baseline OOF and Frozen
Executable Contract A. It preserves every Baseline rank and selected stock. The
only counterfactual is total stock exposure: `FULL=1.00`, `REDUCED=0.50`, or
`CASH=0.00`. Passing historical acceptance permits only later Research Shadow.

## A. Preflight

```powershell
.\.venv\Scripts\python.exe -m scripts.run_research_preflight `
  --workflow opportunity-gate-counterfactual `
  --output data/research_state/opportunity_gate_preflight.json
```

Continue only when environment, Dataset/Baseline, Frozen Executable, source
snapshot, and Gate context mapping contracts all pass. The mapping must resolve
the seven frozen prediction-time concepts from the actual Dataset and OOF
columns. A missing concept blocks the workflow; no alternate field is guessed.

## B. Smoke

```powershell
.\.venv\Scripts\python.exe -m scripts.run_opportunity_gate_counterfactual `
  --mode smoke `
  --smoke-date-count 3 `
  --dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --baseline-oof data/ml/evaluation/unified_oof_predictions.csv `
  --baseline-metadata data/ml/evaluation/unified_model_evaluation_metadata.json `
  --baseline-summary data/ml/evaluation/unified_model_evaluation_summary.json `
  --executable-dir data/ml/executable_evaluation_runs/month_end_20260731_contract_a `
  --output-dir data/ml/exposure_research/opportunity_gate_v1_smoke `
  --overwrite
```

Smoke selects the latest three dates that already have completed validated-rule
5D Outcomes. It does not select the latest three OOF dates when they are pending.
Smoke must finish as `inconclusive`; it cannot grant Shadow eligibility.

## C. Smoke Acceptance

- Frozen Outcomes parity and all protected hashes pass.
- Three mature 5D dates are selected.
- `gate_daily_states.csv` contains values, prior-only thresholds, flags, reasons,
  and exposure states.
- Baseline and Gate use identical selection-rank hashes.
- Net return equals gross return minus turnover-based transaction cost.
- `training_performed=false` and no Registry, Shadow, recommendation, or
  production write is reported.

## D. Full

Run Full once, only after Smoke acceptance and only while the formal output
directory does not exist.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_opportunity_gate_counterfactual `
  --mode full `
  --dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --baseline-oof data/ml/evaluation/unified_oof_predictions.csv `
  --baseline-metadata data/ml/evaluation/unified_model_evaluation_metadata.json `
  --baseline-summary data/ml/evaluation/unified_model_evaluation_summary.json `
  --executable-dir data/ml/executable_evaluation_runs/month_end_20260731_contract_a `
  --output-dir data/ml/exposure_research/opportunity_gate_v1
```

Full does not accept `--overwrite`. Do not add date truncation, threshold search,
alternative exposure levels, hysteresis, score weighting, or July-specific
exceptions.

## E. Frozen Gate Contract

Each date uses expanding quantiles computed from strictly earlier prediction
dates. Before 60 prior dates, or when any required current/threshold value is
missing, the date is ineligible and remains `FULL`.

- Market stress: 10D universe return at prior q10 or below; breadth at prior q20
  or below; HS300 drawdown at prior q10 or below; HS300 volatility at prior q90
  or above.
- Opportunity weakness: score dispersion, Top20-versus-ranks-21-to-50 score gap,
  or consecutive-date Top20 Jaccard at prior q20 or below.
- `CASH`: at least two market-stress and two opportunity-weakness flags.
- `REDUCED`: at least two flags in either family.
- `FULL`: otherwise.

Realized universe returns, future labels, future Top20 outcomes, future excess,
and post-hoc failure classes are prohibited Gate inputs.

## F. Portfolio And Cost Semantics

Top20 is primary and Top10 is sensitivity. Tradable selected stocks receive
`exposure / TopK`; unavailable positions remain cash without replacement. Cash
return is zero. Target-weight changes, including `FULL` to `CASH` and `CASH` to
`FULL`, feed the shared Shadow Portfolio buy/sell/slippage cost contract. Daily
overlapping 5D returns never form a drawdown curve; cumulative return and drawdown
come from period-local non-overlapping 5D cohorts or weekly full-week sequences.

## G. Mandatory Stops

Stop on any input hash, Dataset/OOF key, Frozen manifest, market source, score,
rank, context mapping, `after_close`, `validated_rule`, or
`no_replacement_cash` mismatch. Stop if the Full directory already exists. Do not
interpret July as independent validation and do not connect a historical result
to Shadow or Production in this workflow.
