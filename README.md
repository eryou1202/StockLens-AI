# StockLens AI

StockLens AI is an A-share information, quantitative research, candidate-pool,
position-management, and review toolkit. It is designed for research and human
observation. It does not place orders or trade automatically.

The repository keeps Research, Shadow, and Production workflows separate. A
research result is not a recommendation, a live Shadow approval, a Model Registry
entry, or a production change.

## Current Capabilities

- A-share coarse scanning and rule-based quant baseline.
- AI candidate pool and recommendation analysis.
- Position Manager and Sell Signal Engine.
- Feedback, recommendation tracking, and outcome review.
- Legacy ML Dataset and context-rich ML research Dataset builders.
- Daily cross-sectional ranking and monthly walk-forward evaluation.
- Research-only ML Shadow signals, Shadow outcomes, and historical replay.
- Streamlit Dashboard for local observation and operations.
- Canonical local market cache and cache coverage/refresh tools.
- Research contracts, manifests, archive verification, and closeout verification.

The ML and exposure experiments currently remain research artifacts. The frozen
Baseline is unchanged; current Challengers and Opportunity Gate v1 are rejected.

## Frozen Research State

The current research state is recorded in
`docs/current_research_state.md` and the July archive manifest. The important
boundaries are:

- Baseline: fixed liquid500, 72 features, `future_top30_5d`, Logistic Regression,
  monthly expanding walk-forward, maturity purge, `after_close`.
- Current Challengers are rejected, including Regime Interaction, Training Memory,
  and Nonlinear Same-Target experiments.
- Opportunity Gate v1 is rejected; its Closeout is complete.
- ML has not entered Production. No Shadow, Registry, recommendation, position,
  exposure, or cash-allocation change has been approved.
- Future work must wait for independent mature data after 2026-07-31.

Do not modify frozen Baseline, OOF, Dataset, Executable Contract, Gate outputs, or
archived results to improve a new result. July is a design/diagnostic period, not
independent validation.

## Repository Layout

```text
config/                 Runtime settings and market-rule configuration
data/                   Local datasets, caches, research outputs, and manifests
docs/                   Research contracts, state, reviews, and runbooks
scripts/                CLI entry points for scans, data, research, and reports
src/app/                Streamlit application
src/data/               Providers, cache stores, readers, and data contracts
src/scan/               A-share coarse scanner
src/quant/               Quantitative feature and decision logic
src/recommendation/     Candidate and recommendation domain code
src/portfolio/          Position management
src/tracking/           Recommendation and sell-signal tracking
src/ml/                 Dataset, evaluation, Shadow, and research modules
src/research/           Preflight, archive, and closeout contracts
tests/                  Unit and contract tests
```

## Installation

The project requires Python 3.11 or newer. Use an explicit project virtual
environment on Windows:

```powershell
cd "D:\StockLens AI\StockLens AI"
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` contains pandas, numpy, pydantic, PyYAML, rich, python-dotenv,
scikit-learn, and joblib. Baostock, AKShare, and Streamlit are optional and are
currently commented in that file:

```powershell
.\.venv\Scripts\python.exe -m pip install baostock akshare streamlit
```

There is no `requirements-dev.txt` in this repository. `pyproject.toml` contains
pytest configuration, but pytest is not declared in `requirements.txt`; install
it separately in a development environment when running pytest:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
```

Do not use `pip freeze` to generate or rewrite the project dependency file.

## Common Commands

Run commands from the repository root. The examples use the explicit project
interpreter and reflect the current argparse interfaces.

Start the Dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py
```

Run an A-share rule-based coarse scan:

```powershell
.\.venv\Scripts\python.exe scripts/run_a_share_coarse_scan.py `
  --symbols-file data/universe/liquid500.txt `
  --limit 50 `
  --output-dir data/scans
```

Plan a local market-cache refresh. The default is `dry-run`; `execute` is the
only mode that may fetch data and must be explicitly selected:

```powershell
.\.venv\Scripts\python.exe -m scripts.refresh_local_market_cache `
  --plan data/data_quality/local_market_update_plan.json `
  --oof data/ml/evaluation/unified_oof_predictions.csv `
  --cache-dir data/ml/cache `
  --provider baostock `
  --frequency 1d `
  --adjustment qfq `
  --mode dry-run
```

Build the legacy ML Dataset in its safe raw-row mode:

```powershell
.\.venv\Scripts\python.exe scripts/build_ml_dataset.py --source-row-mode raw
```

Build the context-rich research Dataset. This command requires a symbol source
and an explicit end date:

```powershell
.\.venv\Scripts\python.exe scripts/build_ml_research_dataset.py `
  --symbols-file data/universe/liquid500.txt `
  --end YYYY-MM-DD `
  --include-context-features `
  --output data/ml/ml_research_dataset.csv
```

Generate research-only Shadow signals:

```powershell
.\.venv\Scripts\python.exe scripts/generate_ml_shadow_signals.py `
  --dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --target future_top30_5d `
  --model logistic `
  --output-dir data/ml/shadow_mode `
  --generation-mode live_shadow
```

Update research-only Shadow outcomes:

```powershell
.\.venv\Scripts\python.exe scripts/update_ml_shadow_outcomes.py `
  --history-file data/ml/shadow_mode/ml_shadow_history.csv `
  --dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --output-dir data/ml/shadow_mode
```

Verify the July Research Archive and the Opportunity Gate v1 Closeout:

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_july_2026_research_archive `
  --manifest data/research_state/july_2026_research_archive_manifest.json

.\.venv\Scripts\python.exe -m scripts.verify_opportunity_gate_v1_closeout
```

For any other CLI, inspect its supported options before running it:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_unified_daily_research --help
.\.venv\Scripts\python.exe -m scripts.build_ml_research_dataset --help
```

## Daily Workflow

The ordinary after-close workflow is operational and research data work is
separate from a complete model-evaluation refresh.

1. Inspect or plan the local market cache update. Keep the canonical cache and
   its manifest contract intact.
2. Build or incrementally advance the Dataset only after the local data checks
   pass.
3. Generate research-only Shadow signals with stable batch identity when a
   Shadow run is explicitly intended.
4. Update Shadow outcomes after their horizons mature. Pending outcomes are not
   failures.
5. Review recommendation tracking, feedback, and Sell Signal outcomes separately.
6. Run the relevant read-only reports and contracts before interpreting results.

For a full workflow dry run, the unified orchestrator supports `--profile`,
`--as-of`, `--stages`, `--skip-stages`, `--dry-run`, `--resume`, and
`--output-dir`:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_unified_daily_research `
  --profile offline-research `
  --as-of YYYY-MM-DD `
  --dry-run `
  --output-dir data/workflows/unified_daily_research
```

An ordinary daily update must not be presented as a complete OOF or research
archive refresh. Full OOF, Challenger, archive, and closeout operations have
their own runbooks and frozen-output boundaries.

## Data And Git Rules

The repository `.gitignore` excludes `/data/`, local caches, SQLite databases,
model binaries, virtual environments, logs, and generated build/test folders.
Do not commit market-cache files, large CSVs, databases, credentials, or model
artifacts by accident.

Small contracts and human-maintained documents may be committed deliberately,
including `config/` rules, `docs/`, `AGENTS.md`, `pyproject.toml`, and selected
research manifests or summaries. Because `/data/` is ignored, a data manifest
must be explicitly reviewed before being added; never bulk-add the data tree.

Preserve frozen formal outputs and their hashes. Do not reorder, overwrite, or
edit Baseline, OOF, Dataset, Executable Contract, Shadow history, Gate, or archive
artifacts to fit a later hypothesis. `docs/current_research_state.md` is a live
reference document, not immutable historical evidence; the July Archive verifier
records its original hash and reports later changes as mutable-reference drift.

## Current TODO

- Daily Operations Pipeline.
- News, announcements, and policy information engine.
- Formal buy-ranked list.
- Closed position and sell-outcome loop.
- Automatic outcome attribution.
- Future independent-data stability validation.

## Safety Boundary

This project is for research and human review. It does not constitute investment
advice, does not place orders, and must not be used as an automatic trading
system.
