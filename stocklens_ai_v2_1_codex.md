# StockLens AI v2.1｜全自动后端升级、行情源合入与竞赛级算法进化规范

> **适用对象**：Codex / GPT（全自动端到端执行模式）
> **本地建议存放路径**：`D:\StockLens AI\StockLens AI\stocklens_ai_v2_1_codex.md`
> **执行原则**：**研究与算法阶段放开手脚、天马行空发挥竞赛级能力；实盘模拟、行情落盘与风控层谨小慎微、严守底线。**

---

## 0. 最高授权、当前进度与安全底线（Codex 必读）

### 当前进度
- `[已完成]` **任务 1**：FastAPI 标准后端接口层（`src/v2/api/`）与初版契约包（`data/v2/api_export/`）已产出。
- `[立即优先]` **任务 1.5（追加前置）**：合入已联合审查批准的行情升级包 `staging/market_data_upgrade_v2_review_bundle.zip`（必须在任务 2~6 之前完成，避免后续同步再触发 BaoStock 黑名单或耗时过长）。
- `[待执行]` **任务 2 ~ 任务 6**：行业补齐与竞赛级多策略、月度滚动进化训练、三线真实操作模拟回测、明日 Plan A/B 作战卡、DeepSeek 闭环与最终契约刷新。

### 全自动端到端授权
- 授权你直接使用 `.\.venv\Scripts\python.exe` 与 `.\.venv\Scripts\pip.exe` 在本机完成依赖安装（如 `catboost`、`xgboost`、`openai` 等）、解压与合入行情包、数据补齐、特征实验、模型滚动重训、盲测回放、接口自测与单元测试。
- 遇到报错请自行排查修复并重跑，**不要停下来让我手动替你敲 PowerShell 命令**。
- 在任务 2~4 的算法研究层，充分调动你的量化竞赛思维，大胆设计更强的因子体系、多模型融合、市场状态机与动态止盈止损；唯一硬裁判是**无未来泄漏的真实样本外逐日模拟表现（绝对收益、最大回撤、夏普/卡玛比、扣费后超额）**。

### 4 条不可触碰的安全底线
1. 严禁修改或破坏 `data/v2/bars_daily/dev/`（`<= 2026-08-14` 封存开发区）及旧 `data/` 下的 `v1` 历史归档；
2. 严禁执行 Git 写操作（`commit` / `push` / `reset`）；
3. 严禁接入任何自动下单/自动交易功能；
4. 严禁将盘中实时报价写入历史 Parquet 库（日线落盘与实时报价严格隔离）。

---

## 1. 任务 1.5（最高优先 · 立即执行）：合入已批准的行情数据升级包

已联合审查并正式批准 `D:\StockLens AI\StockLens AI\staging\market_data_upgrade_v2_review_bundle.zip` 合入生产代码。请优先完成以下接入并验收通过后，再继续任务 2~6：

1. **解压与迁入**：
   - 检查 `staging/market_data_upgrade_v2/` 是否已存在；若仅有压缩包，先从 `staging/market_data_upgrade_v2_review_bundle.zip` 解压。
   - 将 `staging/market_data_upgrade_v2/providers/` 正式迁入 `src/v2/data_hub/providers/`（规范相对导入，彻底去掉对 `staging` 路径的依赖）。
   - 将其中的 22 项单元测试迁入 `tests/v2/test_market_data_upgrade_v2.py`。
2. **保留一键回滚开关**：
   - 通过环境变量 `MARKET_DATA_UPGRADE_V2` 控制：**默认开启 `1`**；设为 `0` 时立即可回退到原 BaoStock 路径，且**即便回退也强制 `workers=1`** 防止再进黑名单。
3. **更新 `src/v2/data_hub/fetcher.py`**：
   - 保持 `sync(...)` 原有函数签名与返回结构完全兼容；
   - 当 `MARKET_DATA_UPGRADE_V2=1` 时：
     * **最新已收盘日**：走 `TencentQuoteBulkDailyProvider`（主）→ `SinaQuoteBulkDailyProvider`（备）→ `TushareProDailyProvider`（若配置了 `TUSHARE_TOKEN` 则置顶）；
     * **多日历史缺口**（距离本地最后日期 > 1 个交易日）：历史缺口日走多日历史源补齐，最新日走批量快照源；
     * **除权股整股重拉护栏**：命中除权拦截的极少数股票，优先用 `BaoStockSafeClient(workers=1)` 或 Tushare 重拉完整前复权历史（保留完整 `amount/turn/pe_ttm/pb_mrq`）；若 BaoStock 处于熔断状态再降级 `fqkline/get` 并明确打印提示，避免除权股因 `amount=NaN` 被 `features.Panel` 误杀；
   - 所有 BaoStock 路径强制 `workers=1` 并接入黑名单快速熔断。
4. **更新 `scripts/v2_daily_pipeline.py`**：
   - `last_close()` 改为 **15:15 收盘判定规则**（替换旧的 `hour < 18`）；
   - 删除 `workers=6` 传参；
   - 保持盘后日线落盘与盘中实时报价严格隔离。
5. **接入 `RealtimeQuoteService`（TTL 20 秒、主备降级）**：
   - 更新 `src/v2/ui_app/app.py` 与 `src/v2/ui_app/portfolio_store.py`，在候选池与持仓面板展示盘中实时价/涨跌幅与报价时间标识（明确标注“实时报价”还是“收盘快照”）；
   - 同步在 `src/v2/api/` 的 `/api/v2/today` 和 `/api/v2/portfolio` 中**向后兼容地**补充可选实时报价字段（如 `quote_mode`、`quote_time`、`realtime_price`、`realtime_change`，不破坏现有 `openapi.json` 的既有必填字段）。
6. **任务 1.5 阶段验收（全部由你自己运行通过）**：
   - `.\.venv\Scripts\python.exe -m compileall src/v2 scripts tests/v2`
   - `.\.venv\Scripts\python.exe -m pytest tests/v2/ -q -p no:anyio`（确认新旧全部测试含 22 项新增测试全绿）
   - 真实运行一次 `scripts/v2_daily_pipeline.py`：确认同步耗时显著下降、未触发 BaoStock 黑名单、`features.load()` 正常通过、`daily_bundle.json` 成功更新且活跃选股数正常（不为 0）。

---

## 2. 任务 2：补齐真实行业分类 + 竞赛级多策略与市场状态切换引擎

放开手脚升级 `src/v2/alpha_engine/`，打造真正面向实战绝对收益的策略框架：

1. **补齐真实行业与流动性过滤**：
   - 从 AKShare / Tushare / 安全数据源拉取全市场 A 股真实行业分类（申万一级/二级或证监会行业），回填进 `symbol_registry.parquet`，彻底消除 `industry: "Unknown"`；
   - 在特征预处理中正式启用**行业内中性化（Industry-Neutral Rank/Z-Score）**，并强化流动性过滤（减少冷门低成交股进入精选）。
2. **竞赛级特征与多模型融合（放开探索）**：
   - 大胆设计更具区分度的量价微结构、资金流代理、波动率偏度、回撤形态、动量/反转解耦、估值分位与市场风格特征；
   - 对比并融合多种异质模型（如 `Ridge` + `LightGBM LambdaRank/Huber` + `CatBoost` 或 `XGBoost`，做好正则化与早停防过拟合）。
3. **3 态自适应多策略（Regime-Aware Multi-Strategy）**：
   - 根据透明、可解释的大盘状态机，在不同市场环境下自动切换操作策略：
     * **上升/强势态（GREEN）**：启用**趋势动量增强策略**（偏好中期走强、放量突破、相对强弱领先但未短期透支的标的，总仓位上限 60%~80%，引入**移动止盈 Trailing Stop** 让利润奔跑）；
     * **震荡/分化态（YELLOW）**：启用**低估回调/低波防御策略**（偏好低估值、缩量回踩支撑、低波动高流动性的标的，总仓位上限 25%~35%，快进快出严格止盈）；
     * **下跌/弱势态（RED 或模型近 20 日亮 WARNING）**：启用**空仓现金防御模式**（股票目标仓位 0%，不硬买，优先保护本金并收紧存量持仓止损线）。
   - 所有子策略与切换阈值必须在开发期（`<= 2026-08-14`）定型，禁止偷看盲测期反推参数。

---

## 3. 任务 3：模型与时俱进 —— 滚动窗口队列训练与进化机制（Walk-Forward Evolution）

针对“固定老模型 3 个月后在 11–12 月 RankIC 退化为负”的问题，设计并实测**自动滚动进化训练框架**：

1. **系统对比 3 种训练记忆机制**（都在严格的 Trading-Calendar Maturity Purge 下运行，每 20 个交易日约 1 个月滚动重训一次）：
   - **方案 A（滑动队列窗口 Sliding Window）**：固定保留最近 $N$ 个交易日（如 120D / 180D / 250D），新成熟数据加入队列末端，最老数据排出队列头部；
   - **方案 B（全量扩展 + 指数时间衰减 Expanding-Decay）**：保留全部历史防止丢掉熊牛大周期经验，同时给近期样本更高权重（如半衰期 60D / 90D）；
   - **方案 C（双速集成 Fast + Slow）**：长记忆稳健模型 + 短队列敏捷模型融合。
2. **实盘验证与自动晋级**：
   - 在 `2026-08-15` 至最新交易日区间，跑一次**严格模拟真实时间的月度滚动进化回放**（绝无未来泄漏），对比“锁死老模型”与“滚动进化模型”在 11–12 月的表现，择优定型；
   - 实现**模型版本注册表（Model Registry）**：每次月度自动重训保留快照，对比新旧模型近期样本外表现（Champion vs Challenger），通过门槛才自动切换，支持一键回滚。

---

## 4. 任务 4：三线对比真实操作模拟回测引擎

升级 `src/v2/alpha_engine/backtest.py`，将 `/api/v2/backtest` 中的 `operation_status` 从 `pending` 变为真实可用数据：

1. **同时输出 3 条同起点（净值 = 1.0）的日度净值曲线**（存入 `data/v2/reports/three_line_backtest.json` 并接入 `/api/v2/backtest`）：
   - **曲线 1（`benchmark`）**：沪深300 基准线；
   - **曲线 2（`selection`）**：纯选股裸奔线（无择时，每天按固定份数买入 Top10，检验选股 Alpha）；
   - **曲线 3（`operation`）**：**真实操作模拟线（核心）**——严格结合大盘状态机仓位上限 + 多策略切换 + 模型健康度刹车（WARNING 时空仓）+ 真实开盘过滤（高开 > 3.5% 或涨停放弃买入转入 Plan B 候补或留现金）+ T+1/跌停/停牌约束 + 移动止盈与硬止损 + 双边佣金/印花税/滑点。
2. **输出双层指标**：
   - 补齐 `net`、`max_drawdown`、`win_rate`、`cash_ratio`（空仓天数占比）、`profit_loss_ratio`、`daily_turnover`、`sharpe`、`calmar`，以及 `comparison.fixed` vs `comparison.rolling` 对比。

---

## 5. 任务 5：明日可执行作战卡（Plan A + 次级低风险 Plan B）

升级 `daily_bundle.json` 与 `/api/v2/today` 的 `plan_a` / `plan_b`（从 `pending` 变为真实生成数据）：

- **Plan A（主操作方案）**：
  - 仅在 `GREEN` 或 `YELLOW` 且模型健康时激活（`RED` 时状态为 `inactive/cash`，明确提示“明日建议空仓，无主买入方案”）；
  - 精选 1–3 只主标的，每只给出：`conditions`（如“明日开盘涨跌幅在 -2.0% ~ +3.0% 之间且未跌停/停牌才买入”）、`watch`、`stop`、`target`、`trailing_stop`、`hold_days`（如 `[3, 5]` 或 `[5, 10]`）。
- **Plan B（主方案失败时的次级低风险备选方案）**：
  - 明确触发条件（`trigger`）：“若 Plan A 标的明日高开超 3.5%、一字涨停买不进、或早盘快速跌破支撑位导致放弃买入”；
  - 提供两级兜底：1~2 只低波高流动性候补股 + 零风险现金保底动作（留现金 / 场内货币 ETF 如银华日利 `511880` / 国债逆回购）。

---

## 6. 任务 6：接入 DeepSeek（DS）智能反馈闭环 + 刷新接口契约与高手专业模式

在 `src/v2/ai_briefing/` 中正式原生支持 **DeepSeek API**（OpenAI SDK 兼容，`base_url="https://api.deepseek.com"`，默认模型 `deepseek-chat`，通过环境变量 `DEEPSEEK_API_KEY` 读取，同时兼容 `OPENAI_API_KEY`）：

1. **个股消息面深度排雷**：读取 Top 5 候选股及用户持仓股近 7 天新闻与公告标题，输出结构化 JSON（情绪、60 字大白话摘要、利好催化、明确排雷警告如减持/解禁/预亏/问询函）。
2. **每日盘后 1 分钟大白话简报**：填充 `/api/v2/today` 的 `deepseek_briefing`，综合大盘红绿灯、模型状态、Plan A/B 与持仓情况生成 150 字操作备忘录。
3. **交易复盘教练**：在 `/api/v2/portfolio/sell`（`review=true`）平仓时，结合买入/卖出期间的大盘与个股新闻生成 3 句话客观复盘。
4. **优雅降级**：未配置 `DEEPSEEK_API_KEY` 或网络异常时绝不报错，自动降级为硬规则排雷 + 原始公告标题，并在 `/api/v2/health` 中清晰标明状态。
5. **保留并增强高手专业模式**：确保 `/api/v2/pro/overview`（Top50 粗扫、月度 RankIC/ICIR、子策略 KPI、滚动模型版本历史、特征重要性、数据体检与覆盖率）以及 Streamlit 兜底页面的“🌱 新手模式 / 📊 专业研究模式”全部完整可用。

---

## 7. 最终验收与汇报要求

全部任务（任务 1.5 + 任务 2~6）完成后，由你自己运行完整验收：
1. `.\.venv\Scripts\python.exe -m compileall src/v2 scripts tests/v2` 无报错；
2. `.\.venv\Scripts\python.exe -m pytest tests/v2/ -q -p no:anyio` 全部通过；
3. 真实运行一次行业补齐、月度滚动进化回放、三线回测报告生成、`scripts/v2_daily_pipeline.py` 以及 FastAPI 本地冒烟测试（确保 `/api/v2/health`、`/api/v2/today`、`/api/v2/backtest`、`/api/v2/pro/overview`、`/api/v2/portfolio` 均返回 HTTP 200）；
4. 刷新导出最新版的 `data/v2/api_export/`（`openapi.json`、`api_contract.md`、`sample_today.json`、`sample_backtest.json`、`sample_pro.json`）。

最终汇报：
1. **任务 1.5 行情合入验收**：修改文件清单、全部 pytest 结果、本次 `v2_daily_pipeline.py` 真实运行耗时、同步股票数与精选结果状态；
2. **三线回测核心对比表**（沪深300 vs 纯选股裸奔线 vs 真实操作模拟线：绝对收益、最大回撤、空仓天数占比、胜率）；
3. **滚动进化训练结论**（滑动队列窗口 / 时间衰减 / 双速集成哪种最优，11–12 月退化是否改善）；
4. **API 接口与 DeepSeek 就绪状态**（启动 FastAPI 的单条命令 + 配置 `DEEPSEEK_API_KEY` 示例）。