# Five-Trading-Day And Month-End Review

Run this process only after the agreed batch boundary. A calendar month end alone
does not mean every horizon is mature.

## Date Vocabulary

- Signal data maximum date: latest date with features and predictions.
- 1D/3D/5D/10D maturity boundary: latest prediction date whose corresponding exit
  trading day and market data exist.
- Dataset freshness: maximum `as_of_date` covered by the dataset signature.
- Baseline freshness: maximum `prediction_date` in the complete OOF.
- Design cutoff: frozen date used to define an experiment; it does not move with
  data freshness.

`pending` means the required future trading day has not matured. It is not a loss,
missing market data, or model failure. No evaluation may read future labels beyond
the maturity cutoff used by its training or outcome contract.

## Batch Sequence

1. Refresh the canonical market cache through the approved cache-only workflow.
2. Update the research dataset and validate its signature and duplicate keys.
3. Update the Baseline OOF with the same monthly walk-forward and maturity purge.
4. Mature Shadow outcomes without changing historical signal identity.
5. Update Tracking and Feedback with stable IDs and audited dedup contracts.
6. Update Sell Outcomes while preserving signal-time snapshots.
7. Run Temporal Stability for full, recent, monthly, rolling, and weekly scopes.
8. Run Failure Diagnostics for newly mature dates.
9. Run Frozen Replay only under its saved preprocessing and model contract.
10. Reconcile and freeze a new Executable Contract for the advanced Baseline.
11. Compare any Challenger only on the declared independent period and dual
    Shadow evidence.

Each stage consumes the validated artifact from the previous stage. A failed hash,
date, schema, key, source, or maturity check stops downstream work.

## Review Checklist

- [ ] Canonical cache provider, frequency, adjustment, schema, and manifests match.
- [ ] No duplicate market dates or unresolved material source conflicts.
- [ ] Dataset key is unique and metadata signature matches the actual file.
- [ ] Baseline OOF key is unique; Dataset and OOF maximum dates match.
- [ ] Feature order, target, parameters, monthly windows, and purge rule are stable.
- [ ] Horizon maturity counts and pending counts are reported separately.
- [ ] Executable entry is T+1 open and authoritative tier is not permissive.
- [ ] `no_replacement_cash`, turnover costs, and non-overlapping drawdown are used.
- [ ] Frozen outcomes and all input hashes validate before downstream research.
- [ ] Weekly and non-overlapping cohorts use shared dates across comparisons.
- [ ] No known diagnostic period is described as independent future evidence.
- [ ] No historical experiment directory or Baseline artifact was overwritten.
- [ ] Long logs and reports are saved as files; terminal output stays concise.

