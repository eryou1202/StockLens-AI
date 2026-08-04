# StockLens AI Research Contract

## Unified Pipeline

StockLens AI maintains one research-to-production line. Data readers, signatures,
hashes, manifests, evaluation definitions, and model identities are shared across
research workflows. A Challenger is an isolated experiment, not a second
recommendation system.

## Baseline

The read-only Champion Baseline contract is:

- Universe: fixed liquid500, with survivorship and universe look-ahead warnings.
- Features: the ordered 72-feature Baseline set.
- Target: `future_top30_5d`.
- Model: Logistic Regression with the parameters frozen in Baseline metadata.
- Prediction timing: `after_close`.
- Training schedule: monthly expanding walk-forward.
- Label safety: trading-calendar maturity purge before every fit.
- OOF key: `prediction_date + symbol + prediction_timing`.
- Research dataset key: `as_of_date + symbol`.

Baseline OOF, summary, metadata, feature order, model parameters, and hashes must
not be rebuilt or changed by a Challenger. A moving dataset freshness date is not
the same as a frozen Challenger design cutoff.

## Evaluation Contracts

Close-to-close research labels begin at prediction-date close. Executable
evaluation is separate:

- Signal: T after close.
- Entry: T+1 trading-day open.
- Exit: T+1, T+3, T+5, or T+10 close.
- Tradability decision tier: `validated_rule`; permissive results are diagnostic
  only.
- Primary portfolio policy: `no_replacement_cash`; failed or unknown positions
  remain cash without shrinking the TopK denominator.
- Costs: the shared Shadow Portfolio turnover-based buy, sell, slippage, and
  transaction-cost contract.
- Drawdown: only non-overlapping cohort equity or true daily mark-to-market equity.

Pending labels are not failures. An executable result is authoritative only when
its frozen outcomes, metadata, audit, Baseline OOF hash, market snapshot, rule
version, and cost contract all validate.

## Isolation And Promotion

- Research may write only to its versioned research output directory.
- A Challenger may be rejected, inconclusive, or eligible for dual Shadow research.
- Dual Shadow eligibility is not production readiness or Champion replacement.
- Production changes require later independent evidence and a separate explicit
  task.
- No research workflow writes Model Registry, live Shadow, Tracking, Feedback,
  positions, recommendations, or trades.

Regime-Interaction Logistic v1 is rejected and archived. It must not be retuned or
rerun without new independent evidence and a new version.

## Training Memory v1

Only these counterfactuals are allowed:

1. `baseline_expanding_equal_weight`, read from existing Baseline OOF.
2. `rolling_126_equal_weight`, using the latest 126 mature trading dates.
3. `expanding_exponential_half_life_63`, using all mature rows with a 63-trading-day
   half-life.

Features, target, Logistic parameters, TopK, cost model, executable policy,
walk-forward schedule, and purge rule remain unchanged. Do not search alternative
windows, half-lives, thresholds, dates, or parameters from test results.

## Acceptance Principles

Each variant is evaluated independently across full history, pre-July history,
2026 Q2, diagnostic July, recent periods, full weeks, and non-overlapping 5D
cohorts. Eligibility requires July executable improvement plus pre-July,
full-history, Q2, weekly, turnover, and drawdown safety. Improvement must span
multiple mature dates and may not depend on one extreme cohort. The diagnostic
period is known design evidence, not an independent future holdout.

