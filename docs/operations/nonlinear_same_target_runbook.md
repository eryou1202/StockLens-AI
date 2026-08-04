# Nonlinear Same-Target Candidate v1 Runbook

本指南用于唯一的固定参数 HistGradientBoosting 研究候选。所有命令都从仓库根目录
执行，并显式使用项目 `.venv`。不得改用 `python`、`py`、已激活环境或临时解释器。

## A. Preflight

<!-- nonlinear-preflight-command -->

```powershell
.\.venv\Scripts\python.exe -m scripts.run_research_preflight `
  --workflow nonlinear-same-target `
  --output data/research_state/nonlinear_same_target_preflight.json
```

仅当 JSON 中以下字段全部为 `true` 时继续：

- `environment_ready`
- `data_contract_ready`
- `executable_contract_ready`
- `workflow_contract_ready`
- `workflow_ready`

Preflight 只读检查 Python、72 个冻结特征、Dataset/Baseline 日期和签名、Frozen
Executable hashes、market source manifest，以及 `HistGradientBoostingClassifier` 是否
可用。它不联网、不安装包、不训练模型。

当前项目解释器无法启动时应先修复 `.venv`，再按仓库依赖恢复环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## B. 固定候选

唯一候选参数如下，不得按 July 或 Full 结果修改：

```text
loss=log_loss
learning_rate=0.05
max_iter=200
max_leaf_nodes=15
min_samples_leaf=50
l2_regularization=1.0
early_stopping=false
random_state=42
```

Pipeline 固定为原 72 特征顺序、median imputer、StandardScaler、上述
HistGradientBoosting。训练继续使用 monthly expanding walk-forward 和
trading-calendar maturity purge。Baseline 分数直接读取现有 Unified OOF。

## C. Smoke

<!-- nonlinear-smoke-command -->

```powershell
.\.venv\Scripts\python.exe -m scripts.run_nonlinear_same_target_candidate `
  --mode smoke `
  --smoke-date-count 3 `
  --dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --baseline-oof data/ml/evaluation/unified_oof_predictions.csv `
  --executable-outcomes data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_symbol_outcomes.csv `
  --executable-metadata data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_evaluation_metadata.json `
  --executable-audit data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_data_audit.json `
  --executable-contract-manifest data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_contract_manifest.json `
  --output-dir data/ml/challengers/nonlinear_same_target_v1_smoke `
  --overwrite
```

不传 `--market-data`，使 Frozen Executable metadata 决定只读市场来源。Smoke 只取
完整 Baseline OOF 的最后三个预测日期，不改变 Full 范围。最新日期没有成熟 5D
Outcome 属于合法状态，结果必须为 `smoke_completed` / `inconclusive`，不得晋级。

Smoke 验收：

- Frozen Executable parity 和所有 gate 通过。
- 候选 spec、acceptance spec、config hash 在拟合前冻结。
- 每个月度窗口的成熟训练行数与 Baseline metadata 完全一致。
- Baseline 与候选 OOF row count、顺序、唯一键 hash 完全一致，duplicate 为 0。
- Pipeline 参数与固定参数一致，不含新特征、sample weighting 或 Rolling 窗口。
- Baseline、Dataset 和 Frozen Executable hashes 不变。

## D. Full

Smoke 审查通过并获得明确批准后，只运行一次：

<!-- nonlinear-full-command -->

```powershell
.\.venv\Scripts\python.exe -m scripts.run_nonlinear_same_target_candidate `
  --mode full `
  --dataset data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv `
  --baseline-oof data/ml/evaluation/unified_oof_predictions.csv `
  --executable-outcomes data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_symbol_outcomes.csv `
  --executable-metadata data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_evaluation_metadata.json `
  --executable-audit data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_data_audit.json `
  --executable-contract-manifest data/ml/executable_evaluation_runs/month_end_20260731_contract_a/executable_contract_manifest.json `
  --output-dir data/ml/challengers/nonlinear_same_target_v1
```

Full 不得带 `--start-date`、`--end-date`、`--overwrite` 或 `--market-data`。正式目录只
允许上述固定路径；已有完整 Full 结果时程序拒绝重跑或覆盖。

## E. Full 验收

依次检查：

- `nonlinear_candidate_spec.json`
- `acceptance_spec.json`
- `config_hash.json`
- `training_window_audit.csv`
- `baseline_vs_candidate_by_date.csv`
- `baseline_vs_candidate_by_period.csv`
- `baseline_vs_candidate_by_week.csv`
- `nonlinear_same_target_summary.json`
- `nonlinear_same_target_metadata.json`

Acceptance 沿用 Training Memory 的 July 改善、July 非重叠、多日期集中度、
pre-July/full/Q2、weekly、turnover、非重叠 drawdown 和 Executable parity 安全线。
状态只允许 `rejected`、`inconclusive`、`eligible_for_future_dual_shadow`。最后一种仅
表示可进入未来双 Shadow，不能替换 Baseline、写 Model Registry 或生成正式推荐。

## F. 必须停止

以下任一情况立即停止：Python 环境错误、特征数或顺序变化、Dataset/Baseline 日期
或签名不一致、OOF key 不对齐、Frozen Executable parity/hash/rule/cost 失败、固定
参数变化、Full 被截断、正式目录已有结果、需要联网或会写入正式业务状态。
