# StockLens AI Agent Entry

Before any research task, read:

- `docs/research_contract.md`
- `docs/current_research_state.md`
- `docs/five_day_review.md`
- `docs/operations/training_memory_counterfactual_runbook.md`
- `docs/operations/nonlinear_same_target_runbook.md`
- `docs/operations/nonlinear_candidate_failure_diagnostics_runbook.md`
- `docs/operations/baseline_failure_opportunity_diagnostics_runbook.md`
- `docs/operations/opportunity_gate_counterfactual_runbook.md`
- `docs/operations/opportunity_gate_failure_diagnostics_runbook.md`
- `docs/operations/ml_shadow_daily_ops_runbook.md`
- `docs/operations/post_july_independent_refresh_runbook.md`
- `data/research_state/opportunity_gate_v1_closeout_manifest.json`
- `docs/token_saving_protocol.md`

Stable rules:

- Build on the unified research pipeline. Do not create parallel recommendation systems.
- Keep Baseline, Research, Shadow, and Production isolated.
- Never enable automatic trading or overwrite historical experiment artifacts.
- Do not modify the Baseline unless the task explicitly requires it.
- Inspect the real CLI parser before giving commands. Never guess argparse options.
- Do not run Git for the user. The user runs all real workflow commands.
- Final reports describe only the diff, verification, blockers, and next command.
