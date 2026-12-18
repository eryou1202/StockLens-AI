# StockLens AI v3 赛前验收与复核

以下命令均从项目根目录运行。仅在全量采集已停止、数据库已关闭、最终采集审计已落盘且输入目录已封存后，才可对全量快照执行。两步均只读采集产物。不要修改 harvest_audit.json 的 tier1 字段。

## 1. 独立证据

研究资格要求一份独立于采集任务和行情分片的 UTF-8 清单，固定位置为 `data/v3_research/qualification/reference.json`。此文件须由独立日历与历史证券母表整理，来源说明应写明机构、版本和原件指纹。以下仅示意字段，日期和记录均为节选，不可用于验收。

```json
{
  "start": "2018-01-01",
  "end": "2026-12-17",
  "calendar_source": "交易所交易日历，归档版本与原件哈希",
  "master_source": "历史在籍及终止上市清单，归档版本与原件哈希",
  "sessions": ["2018-01-02", "2018-01-03"],
  "securities": [
    {"symbol": "000001.SZ", "list_date": "1991-04-03", "delist_date": null}
  ]
}
```

- start、end 与最终采集审计的 shard_range 完全一致。sessions 为其间所有沪深交易日，按升序去重。禁止用五指数的交集替代独立日历，否则会掩盖五指数同时漏日。
- securities 每个代码一条，覆盖期内所有在籍沪深股票，包括后来退市与未建任务者。日期按闭区间使用，delist_date 指最后应覆盖日在内，无终止日为 null。外部若给的是摘牌生效日，先按原件转换。重上市、多段在籍与换码须先核定，遇重复代码程序拒绝发证。
- 验收器核对清单与价格库的差异并绑定清单内容，无法自动证明上游披露真实或来源独立。没有独立证据时保持 engineering_smoke。不得用任务表导出同一母表冒充独立核验。pilot 永不签发正式资格。
- 分母为日历与在籍区间的交集，另扣已标记暂停交易的格。无停牌依据的缺价不扣。覆盖要求原始开高低收有效并有正成交额。年度、板块、年板交集、退市子样本分别列明。缺失任务、日期范围不符、越界行情均拦截。对原始分片验 SHA-256，重放跨源原价和除权核账，再与物化结果逐片比对。
- research_tier1 要求主域逐年至少 98%，重叠原价一致率至少 99%，五指数完整、无日历外待处理事件。无法验证的因子链不进入可投池。final_certified 进一步要求年板至少 99.5%、退市组至少 98%、未解释缺口不超过 0.1%、ST 已知率至少 99%、除权已结案、独立限价证据完整。当前按全部有效价格日检查限价，较仅查已成交日更保守。
- 数据凭证不等于策略认证。开赛时重算整个凭证并逐字段比对，禁止只改 JSON 升级。模拟后复核持仓、退出和成交证据，出现异常会降级本次 run_status，保留问题日期与证券。随机路径的独立异常只影响相应设计诊断。终审仍要求五卷齐、至少四卷过且 A/B/D 必过。F 卷单独密封，本入口不启封。

### 独立生成与原件复核

运行 `scripts/v3_build_reference.py` 不需要行情快照。默认取 2018-01-01 至 2026-12-17。深交所月历逐自然日检查，新浪沪市日历逐日复核。上交所主板、科创板和终止表与深交所两份工作簿独立归档。三份换码实施公告按启用日将同一主体拆为互不重叠的新旧号区间，旧号单列，不把换码算成公司退市。代码 689009.SH 是存托凭证，清单排除，验收时仅从内存研究视图隔离并在凭证留痕。若行情在新号启用前已被回填，验收仍会报告生命周期异常，不得通过挪动启用日放行。

```powershell
.\.venv\Scripts\python.exe -B scripts\v3_build_reference.py --start 2018-01-01 --end 2026-12-17 --out data/v3_research/qualification/reference.json
```

同日重试复用已验证的归档。按取证版本完全离线重建时追加 `--offline 2026-12-18`。每次重建会更新本版本清单、reference_build_report.md 与 reference_manifest.json。原件保存在 raw_sources 的日期子目录。归档截点不得早于请求结束日。新公告导致换码或重新上市时需更新已核定规则，名单接口不提供自动发现所有未来换码的保证。

采集结束并关闭数据库后，若最终 shard_range 已等于清单期间，可直接验收。仅终点变化时以实际日期更新 --end，起点变化也须对齐 --start。先生成独立证据，再重新签发凭证。未通过覆盖、原价和公司行动等门槛时不得直接开赛。

## 2. PowerShell

全量完成后先独立验收。返回 0 才进入第二步。若返回 2，查看 `data/v3_research/qualification/full.json` 的 research_blockers。输入损坏、未封存或无法构建一致日历时直接报错，旧凭证不能绕过启动复验。

```powershell
.\.venv\Scripts\python.exe -B scripts\v3_tournament.py certify --dataset full
```

正式开赛。以下固定四路线、三执行规则、三档资金，主线为 20% 上限。启动前冻结命令，勿按成绩删减 Holm 检验族。

```powershell
.\.venv\Scripts\python.exe -B scripts\v3_tournament.py --dataset full --routes A,B,C,D --experiment all --paired-caps --placebo
```

仅需核对冻结的两份 v2 证据时，独立运行实验 0。它不打开行情库，不重训，不重开盲测。

```powershell
.\.venv\Scripts\python.exe -B scripts\v3_tournament.py exp0
```

采集期间的工程演练只使用以下两条 pilot 命令。

```powershell
.\.venv\Scripts\python.exe -B scripts\v3_tournament.py certify --dataset pilot
.\.venv\Scripts\python.exe -B scripts\v3_tournament.py --dataset pilot --smoke --paired-caps --placebo
```

## 3. 阅读战报

产物位于 `data/v3_research/runs/<批次>/`。最后原子发布 tournament.json，实验 0 单独运行仅生成 exp0.json，不会被识别为最新比赛。

|文件|如何解读|
|---|---|
|qualification.json、holding_review.json|前者为输入资格与快照指纹，后者为本次预测、实际账本的资格复核和去重异常。错误计数含同一缺证日的重复路径|
|exp0.json|固定两份源文件哈希、83 日净值差、回撤、换手及闭合交易胜负。股数、成交价和独立税费凭据不足，明确不可复核|
|scores.parquet|每个交易日 × 路线 × 股票，investable 为基础可投池，eligible 为路线筛选标记。score 为合并评分，A 另存两腿。D 无事件和缺行业分开处理。缺分保留 null，禁止补零。旧 predictions.json 继续保留原有精简下发结构|
|tournament.json 的 research|只取各可用路线 T−1 已拟合的共同交易日，中断后分段重新以现金开局。未成熟路线列入 excluded。短历史卷保留在 stress。不能将多段拼成连续实盘收益|
|各账户 JSON|matched 仍为原目标仓位指数线。actual_matched 用前收实际暴露计隔夜、成交后开盘暴露计日内，缺指数开盘价则留空。idle_fen 加开盘市值等于开盘净资产。缺口 target_gap_fen 可为负，超配单列 over_target_fen。等待卖款按当日卖出金额与未满足需求的较小值归因，其他项收纳剩余约束及应收款。归因为固定顺序估算|
|placebo_summary.json|实验 3、5 各路线 E2 主资金。每组固定 310000–310199 共 200 个种子，冻结收盘意图。先按板块、20 日成交额五分位及可用行业精确匹配，再放宽相邻一档。保留替代仓身份，拒绝成交不重抽。缺行业即降级，成交额不冒充市值。无买入意图不制造 200 条现金成绩。金额匹配低于 95%、实际开盘暴露平均绝对差超过 5 个百分点或核价异常均限制解释。单侧经验概率只用于诊断，正式主检验为实验 5 的 2,000 次配对日期块、20 日主块与 60 日复核和 Holm|
|cap_pairs.json|实验 3、5 全史同一行情和预测重放两档上限。delta 为 25% 减 20%，path 绑定实际资金、持仓、费用和委托。触碰次数可在配置、计划和撮合层重复，不能相加充当交易笔数。只在同实验、同规则、同资金且两档均实际买入的合格路线间检查严格反转。pilot、无资格或无可比对手时 reversal 为 null|
|report.md|主资金中文摘要，完整数据及异常以对应 JSON 为准。禁止用试采净值评选路线或推导参数|
## 4. 隔离的小资金 E2 对照

```powershell
.\.venv\Scripts\python.exe -B scripts\v3_tournament.py --dataset pilot --swap-cost-gate --swap-cost-multiple 2.0
```

此入口仅运行 1.5 万、5 万两档 E2，候选用同一份预测，输出单独的 swap_cost_gate.json。没有 tournament.json 发布标志，不能被 API 当成主线批次。默认关闭。报告仅记录换手、佣金及纪律检查计数，不参与打分。

只对周复核中非强制的弱势换仓启用。止损、硬性风险减仓等不受阻挡。使用 T 日收盘价、已知下一交易日费率、分级申报股数和开盘滑点估算双边费用。预期差由最近 80 个已通过成熟期过滤的历史截面估算，按路线状态和同桶排名档比较 20 日收益中位差，至少 10 个有效日并向零收缩。未达到安全倍数、预算买不足有效手数或缺成熟证据时保留旧仓。实际执行仍受独立账本约束，不会用本次开盘卖款融资。计划门槛是估计值，次日成交价和实际费用可能不同。
