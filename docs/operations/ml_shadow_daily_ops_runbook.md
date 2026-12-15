# ML Shadow Daily Operations

This runbook advances only the research-only Baseline Logistic Shadow. It does
not change the frozen Baseline, OOF, Executable Contract, Gate outputs, Model
Registry, recommendations, positions, or Production state.

The Python orchestrator preserves the only valid phase order:

```text
Canonical cache -> cache validation -> cache-backed daily dataset
-> Shadow reconciliation -> historical catch-up -> target live Shadow
-> outcome update -> final validation
```

Any failed phase blocks its successors. In particular, a missing daily dataset
or failed signal generation never falls through to an outcomes-only update.

## A. Plan

Plan is read-only with respect to cache, dataset, Shadow, and outcome inputs. It
writes a planning report below `data/data_quality/` and identifies cache,
dataset, history/manifest, latest-pointer, and outcome-maturity blockers.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_ml_shadow_daily_ops `
  --mode plan `
  --target-date 2026-08-11
```

Review `shadow_daily_ops_plan.json`, `cache_state.json`,
`dataset_state_before.json`, and `shadow_state_before.json`. Plan separates
`hard_blockers` from `planned_actions`: missing target cache coverage, a missing
dated dataset, historical replay gaps, a missing target live Shadow, and an
outcome refresh are normal Execute actions. Run Execute only when Plan reports
`workflow_ready=true`; do not continue when a history/manifest mismatch, an
ambiguous same-date operational batch, a reader-contract failure, a missing
frozen source Dataset, or a missing protected artifact is reported. The frozen
source Dataset is the only authoritative fixed-universe definition; dated daily
datasets can never replace it.

## B. Execute

Run only after the Plan has no unresolved blockers. Execute reuses the canonical
cache refresh service, `MLDatasetBuilder(..., use_cache=True)`, the existing
Shadow generator, and the existing outcome tracker. It does not implement a
second downloader or a second outcome formula.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_ml_shadow_daily_ops `
  --mode execute `
  --target-date 2026-08-11
```

The dated working dataset is
`data/ml/daily_refresh/ml_research_dataset_liquid500_context_relative_daily_YYYYMMDD.csv`.
It is seeded from the most recent verified dated dataset, or the frozen July
dataset as a read-only fallback. A bounded recent tail is rebuilt to let newly
mature labels replace prior pending labels; the frozen seed is never overwritten.

Historical gaps are generated chronologically as `historical_replay` with a
pinned `generated_at=YYYY-MM-DDT16:00:00+08:00`; rerunning the same catch-up is
therefore idempotent. The target date alone is generated as `live_shadow`.
Historical replay never rolls `ml_shadow_latest` backward. If a same-date batch
would make the live latest pointer ambiguous, execution blocks rather than
selecting a CSV row by file order.

The dated dataset has two distinct frontiers: feature coverage through the
target trading date, and 1D/3D/5D/10D label maturity. For an existing historical
`as_of_date + symbol` key, every signal-time field is restored from the frozen
source Dataset; only the schema-declared future/outcome label fields may replace
pending values after they mature. Newly introduced dates retain their complete
freshly built rows. Daily Ops derives the
expected label frontier from the validated common canonical-cache trading
calendar, not from wall-clock days. A structurally valid dataset whose labels
are stale is a normal refresh action (`refresh_daily_dataset_labels`), not a
reason to regenerate an already reconciled Shadow batch. The bounded tail is
rebuilt with `use_cache=True`; if the canonical cache cannot support a required
future session, execution blocks with `label_cache_support_incomplete` rather
than fabricating a label.

Maturity keeps the fixed liquid500 membership. Its date/horizon denominator
excludes a symbol only when that symbol's validated canonical BaoStock bar has
an explicit `trade_status=0` for the date. This is reported as confirmed
non-trading and never becomes a zero return. A missing bar or blank/unknown
status remains unknown missing data and blocks maturity. If every validated
fixed-universe cache file is older than the target date and target coverage is
zero, Daily Ops reports `systemic_cache_stale`; it is a cache blocker, not a
batch suspension exception.

## C. Validate

Validate is read-only. It verifies the target cache and dated dataset contracts,
the latest/history/manifest relationship, and separately reports 1D/3D/5D/10D
completion versus pending counts. Pending is not a zero return or a failure.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_ml_shadow_daily_ops `
  --mode validate `
  --target-date 2026-08-11
```

The Streamlit Shadow view is research-only. It displays latest signal date,
history maximum date, per-horizon latest completed outcome date, and pending
counts separately, plus the Dataset's 1D/3D/5D/10D label frontiers. A mismatch
between latest and history requires reconciliation before interpreting the
display. A Dataset maximum date is feature coverage only; it does not imply that
future-return labels at that date are mature.

`--target-date` is normally explicit. Omitting it is allowed only when the
orchestrator can derive a latest date from the validated canonical cache; it
never assumes the wall-clock date is a trading day.
