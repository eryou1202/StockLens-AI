# Nonlinear Candidate Failure Diagnostics v1 Runbook

本指南只分析已经冻结且被拒绝的 HistGradientBoosting Full 结果。它不训练模型、不
重算 OOF、不修改正式候选目录中的既有文件，也不提出或运行第二个候选。

## A. Preflight

<!-- nonlinear-failure-preflight-command -->

```powershell
.\.venv\Scripts\python.exe -m scripts.run_research_preflight `
  --workflow nonlinear-failure-diagnostics `
  --output data/research_state/nonlinear_failure_diagnostics_preflight.json
```

仅当 `environment_ready`、`data_contract_ready`、
`executable_contract_ready`、`workflow_contract_ready` 和 `workflow_ready` 全部为
`true` 时继续。Preflight 验证：

- 正式候选是 `full` 且 `candidate_status=rejected`；
- Baseline 与 HGB OOF key、行数和顺序严格一致；
- 所有训练窗口的模型证据均为 `HistGradientBoostingClassifier`；
- Frozen Executable parity、hash、rule 和 cost 合约有效；
- errata 中的 summary/OOF SHA-256 与冻结文件一致；
- 所有输入只读，未批准训练或晋级。

## B. Diagnostic Command

<!-- nonlinear-failure-diagnostic-command -->

```powershell
.\.venv\Scripts\python.exe -m scripts.run_nonlinear_candidate_failure_diagnostics `
  --baseline-oof data/ml/evaluation/unified_oof_predictions.csv `
  --candidate-dir data/ml/challengers/nonlinear_same_target_v1 `
  --executable-dir data/ml/executable_evaluation_runs/month_end_20260731_contract_a `
  --output-dir data/ml/diagnostics/nonlinear_candidate_failure_v1
```

该命令没有训练、模型、调参、覆盖或网络参数。输出目录非空时会拒绝运行，避免覆盖
v1 诊断。输入文件在计算前后都会重新校验 SHA-256。

## C. Diagnostic Semantics

### Gross To Net

以正式 5D period 输出分解：

`net excess delta = gross excess delta - transaction cost delta`

同时报告 turnover delta 和浮点残差。只有 gross 改善但被新增成本完全吞噬时，才将
高换手判定为主要失败原因；gross 本身为负时明确标记 ranking failure。

### Selection Groups

每天按两套 Top20 排名互斥划分：`overlap`、`baseline_only`、`hgb_only`、
`neither`。尚未成熟或 Outcome 不完整的整日先排除；在成熟日期内，只把 completed
且 validated_rule 的 Frozen Outcome 计入收益，其余仓位为现金 0，分母不缩小。
组别 excess 统一相对同日 `neither`。组别 net return 使用 Frozen Outcome 的
signal-level net return，并在 metadata 明确记录。

### July, Boundary And Score

- July 只统计 2026-07-01 至 2026-07-24 的成熟 5D 日期；
- 月初前 1/3/5 日、月中和月末后三日均按预测交易日位置定义；
- 相邻日 rank Spearman 和各模型自身 Top20 Jaccard 不使用未来收益；
- score dispersion、分位差、Top20/Top50 边界间距和近似并列使用冻结容差；
- 不根据收益调整 score 阈值、TopK 或日期。

## D. Outputs

目录 `data/ml/diagnostics/nonlinear_candidate_failure_v1/` 应包含：

- `diagnostic_spec.json`
- `gross_net_attribution.csv`
- `selection_group_attribution.csv`
- `july_daily_improvement.csv`
- `monthly_stability.csv`
- `boundary_stability.csv`
- `score_stability.csv`
- `diagnostic_summary.json`
- `diagnostic_metadata.json`

决策只允许：`nonlinear_signal_not_useful`、
`useful_signal_but_turnover_unstable`、
`useful_only_as_future_research_feature`、`insufficient_evidence`。任何状态都不表示模型
晋级，也不授权第二个候选。

## E. Errata

`data/ml/challengers/nonlinear_same_target_v1/nonlinear_same_target_result_errata.json`
只纠正 estimator 描述：Baseline 每预测月使用 Logistic，Candidate 每预测月使用
HistGradientBoostingClassifier。正式 summary、metadata、OOF 和所有指标保持原字节。

## F. Mandatory Stops

任一输入 hash、OOF key、candidate status、模型证据、errata、Frozen Executable
contract 或 parity 不一致时立即停止。若诊断目录已有内容、命令需要联网、会调用训练
代码或写入 Model Registry、Shadow、推荐、Baseline、HGB OOF，也必须停止。
