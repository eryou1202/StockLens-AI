# Opportunity Gate v1 Failure Diagnostics

This is a read-only diagnosis of the frozen, rejected Opportunity Gate v1 Full
artifact. It never reruns the Gate, retrains a model, changes thresholds or
exposure, writes Shadow/Registry/Production state, or creates Gate v2.

## A. Preflight

```powershell
.\.venv\Scripts\python.exe -m scripts.run_research_preflight `
  --workflow opportunity-gate-failure-diagnostics `
  --output data/research_state/opportunity_gate_failure_diagnostics_preflight.json
```

Continue only when `environment_ready`, `data_contract_ready`,
`executable_contract_ready`, `workflow_contract_ready`, and `workflow_ready` are
all `true`. Preflight verifies the frozen Gate v1 output hashes, the exact rejected
Full status and two failed safety rules, Frozen Executable parity, protected source
hashes, July archive boundaries, current-state facts, and that the diagnostic
output directory does not yet exist.

## B. Diagnostic Command

```powershell
.\.venv\Scripts\python.exe -m scripts.run_opportunity_gate_failure_diagnostics `
  --dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --baseline-oof data/ml/evaluation/unified_oof_predictions.csv `
  --baseline-metadata data/ml/evaluation/unified_model_evaluation_metadata.json `
  --baseline-summary data/ml/evaluation/unified_model_evaluation_summary.json `
  --executable-dir data/ml/executable_evaluation_runs/month_end_20260731_contract_a `
  --gate-dir data/ml/exposure_research/opportunity_gate_v1 `
  --archive-manifest data/research_state/july_2026_research_archive_manifest.json `
  --state-document docs/current_research_state.md `
  --output-dir data/ml/exposure_research/opportunity_gate_v1_failure_diagnostics
```

There is deliberately no `--overwrite` argument. The command requires the output
directory to be absent and writes only its new diagnostic artifacts with atomic
writes. It rechecks every input SHA-256 before and after analysis.

## C. Frozen Diagnostic Definitions

- The primary view is Top20; Top10 is sensitivity only. All mature 5D daily rows
  come directly from frozen `baseline_vs_gate_by_date.csv`; pending rows are not
  treated as zero return or failure.
- `gross_return_delta = gate_gross_return - baseline_gross_return`.
  `transaction_cost_delta = gate_total_transaction_cost -
  baseline_total_transaction_cost`. `net_return_delta = gate_net_return -
  baseline_net_return`, with the identity `net = gross - cost` checked per row.
- A beneficial deleveraging date has negative Baseline net return and a higher Gate
  net return; its positive net delta is `avoided_loss`. A harmful deleveraging date
  has positive Baseline net return and a lower Gate net return; its absolute negative
  net delta is `missed_upside`. Other sign combinations remain separate.
- Flag, state, and reason-code results are conditional associations. Frozen
  prediction-time context is used only as recorded in `gate_daily_states.csv`; no
  future return, post-hoc market classification, or new cutoff is used to trigger a
  diagnostic group.
- The report compares full history, pre-July, Q1, Q2, diagnostic July, natural
  months, frozen non-overlapping 5D cohorts, and frozen full weeks. July remains a
  design/diagnostic period, not independent validation.

## D. Outputs And Stops

The new one-time directory
`data/ml/exposure_research/opportunity_gate_v1_failure_diagnostics/` receives
date, period, month, state, transition, flag, reason-code, concentration, harmful
run, July-comparison, Top10 sensitivity, summary, metadata, and before/after hash
artifacts.

Stop immediately if any Gate v1 result hash, frozen contract, archive boundary,
status, failed-rule value, source hash, or output-directory condition fails. The
only possible primary conclusions are frozen diagnostic labels; none approves a
Gate v2, Shadow, Production, recommendation, or exposure change.
