# StockLens AI v3 前端只读接口契约

**冻结版本 3.0.0**　适用于新手模式、专业模式及离线设计联调。所有数据均为历史研究或模拟记录。页面应固定显示数据截止日和“模拟研究”标识。禁止将回放日替换成设备今天的日期。接口不提供下单、改仓、采集或训练操作。

## 联调入口

在项目根目录启动现有服务，原有 /api/v2 路由保留。

```powershell
.\.venv\Scripts\python.exe scripts\launch_v2_api.py
```

本机服务地址为 http://127.0.0.1:8000 。浏览器联调页位于 /docs。沿用已有 localhost 和 127.0.0.1 跨域规则。离线直接使用 [OpenAPI 3.1 定义](samples_v3/openapi.json) 生成类型和 [术语词典](samples_v3/glossary.json) 生成悬停提示。以下五个路径只接受 GET。

|模块|路径|查询参数及默认值|真实离线响应|
|---|---|---|---|
|今日决策|/api/v3/today|route=A|[A 三桶](samples_v3/sample_today.json) · [C 竞争风险](samples_v3/sample_today_c.json)|
|我的账本与纪律|/api/v3/ledger|route=A、execution=E1、capital=200000、price=25、shares=1000、fee_date=回放日|[模拟账本](samples_v3/sample_ledger.json)|
|策略实验室|/api/v3/lab|capital=200000、execution=E1、offset=0、limit=30|[四线对比，limit=10](samples_v3/sample_lab.json)|
|个股透视|/api/v3/stocks/{symbol}|adjust=qfq 或 raw|[600519.SH 前复权](samples_v3/sample_stock.json) · [原价](samples_v3/sample_stock_raw.json)|
|数据中心|/api/v3/data/status|无额外参数|[来源和配置](samples_v3/sample_data_status.json)|

每条路径均接受可选的 run_id，格式为 8 位日期、下划线、6 位时间、下划线、6 位微秒。省略时选择 runs 下编号最新且含 tournament.json 的批次。**首页加载后，其他请求应携带首页返回的 run_id**，防止页面切换途中串批次。若只跑过部分实验，按实际可用性显示，不自动改用其他批次。

### 公共返回与空值

|字段|含义|
|---|---|
|contract / run_id|契约版本和不可变回放批次号。版本号与服务原有 v2 版本独立|
|dataset / as_of|来源数据集和该批次的最后交易日，YYYY-MM-DD，北京交易日|
|research_only / warnings|固定 true 和本批次已知限制。首页至少显示一条醒目的数据风险提示|

- 元是价格和金额单位，股是数量单位。除名称含 bps 的基点字段外，比例和概率均为小数，0.12 表示 12%。百分制考卷分数为 0–100。nav 是账户总资产金额，跨资金曲线宜除以各自的初始资金。
- null 表示缺失或不可计算，空数组表示无记录，数值 0 是已知的零。序列中遇到 null 断开绘制，禁止填零或用未来值补齐。
- 404 表示该批次、证券、路线或明细不存在。405 表示不支持的请求方法。409 表示指纹或时间不符。422 表示参数错误。503 表示未就绪、隔离或快照损坏。错误响应的 detail 可能为字符串或 FastAPI 校验数组。
- 仅接受 A、B、C、D 和 E0、E1、E2。资金为 100000、200000 或 300000 元。证券格式为六位数字加 .SH 或 .SZ。禁止把文件路径当成批次号。
- 接口字段、单位、可空性及枚举以本包 openapi.json 为准。3.0.x 不删除或重命名现有字段，不改变单位及已有枚举语义。新增可选字段时客户端应允许忽略未知字段。破坏性变更另开主版本。

## 1. 今日决策

新手默认展示 weather.message、budget、cards[].reason 和 briefing.text。专业模式展开 professional。市场灯色 GREEN、YELLOW、RED 与参考仓位上限 ceiling 来自历史天气规则。budget 为同批次 A 的状态门控预算，attack、defense、cash 合计为 1，尚未应用波动缩放、整手和成交限制。未运行 A 时整体为 null。卡片的路线可以独立切换。

- 列表上限为五张。action=watch 表示可观察，skip 表示跳过。两者均没有下单含义。state=missing_industry 时显示“当时行业分类不足，路线暂停”，禁止把空列表当作防守成功。no_event 表示未发现扩散机会。
- ruler.low、high 为价格标尺两端，entry、stop、take 为参考价、风险线及目标线。entry_x、stop_x、take_x 是从左到右的归一化坐标，乘以容器宽度得到像素。参考价采用信号日原始收盘价。C 的参考线按下方 2 ATR、上方 3 ATR 计算，实际触发还受成交时点和执行方案影响。其他路线使用同一展示尺度，不替代账本中的真实模拟止损线。
- professional.rank 和 score 只在同日同路线内部比较。bucket 为 attack、defense 或 single。risk_state=prior 或 rule 时只显示规则估计，fitted 才表示已训练。C 给出 horizon、up_probability、down_probability、timeout_probability 和 expected_return。前三个概率相加为 1，含义为在 20 日内按收盘首次越界，超时包括未触及任一界线。实际结算遇跌停、停牌可延迟。预期收益扣参考摩擦，成交时按账本实际费用计。D 给出 industry 和 diffusion，缺少当日行业信息不拼接当前分类。
- briefing.mode 区分 ai、rule、unavailable。仅在批次内存在日期完全一致的 briefing.json 时采用归档 AI 文本，否则返回规则简报。此接口不联网调用模型。规则简报不能展示为已经核查新闻或公告。

## 2. 我的账本与纪律

账本取自实验 5 的指定模拟组合，默认 A / E1 / 20 万元，完全独立于 v2 真实持仓。holdings 内含股数、收盘估值、占比、持仓风险线与 alerts。单票超 20% 提示复核，即使另行跑了 25% 对照也保留 20% 提醒。E0 为五日机械对照，展示的风险线不代表 E0 会提前执行止损。reminders 提醒复核节奏和 T+1。

fees 返回同一报价在三档账户的可买性和费用。price 为假设买卖两边的相同报价，shares 为 100 的正整数倍，fee_date 使用 YYYY-MM-DD。买卖各施加 10 bp 不利滑点并按分取整，再调用撮合账本相同的费用函数。每边万三佣金且不低于 5 元。印花税仅卖方按对应日期计，过户费按买卖两边合计。roundtrip_cost 含滑点、双边佣金、过户费及印花税。affordable 比较初始资金和买入支出，breaches_limit 比较报价总额和 20% 纪律线。此处不判断具体证券的权限、板块最小申报量和当日封板。

checkpoints 只返回 F 卷第 20 和 60 个交易日的状态、日期和摘要指纹。not_enrolled 为未入卷，pending 为尚未到检查点，sealed 为已冻结。读取约定为该批次 F/snapshot_20.json 和 F/snapshot_60.json，不读取逐日密封成绩。不得在前端推算或提前发布终卷表现。

## 3. 策略实验室

按 route 返回 A、B、C、D 四个固定槽位。A 为长期模型加短期纠错，B 为成本约束，C 为竞争风险，D 为同行扩散。对比来自实验 5 同资金同执行规则。state=absent 表示未跑该组合，inactive 表示无有效信号，simulated 表示已回放。停用时不显示净收益排名。不得把未参赛的零成交现金曲线当作跑赢指数。

- curve 按日期升序，包含 nav、drawdown、turnover、exposure。日线为真实模拟持仓收盘账，net 与总 drawdown 按报告口径另计期末预估卖出费用，末值可略有差异。
- papers 始终按 A–E 考卷顺序占位，与路线字母分开。missing 为无样本，unavailable 为停用，diagnostic 为非正式压力结果，graded 为可评卷。failures 展示硬线未过项。小样只会出现 2024 年对应的历史卷，不能替代完整周期。
- replay 包含成交及拒单记录，按路线各自分页。offset 从 0 开始，limit 为 1–500，total_orders 是该路线的完整记录数。拒单时 shares=0、price=null，reason 与 status 要分开展示。费用已经计入净值，前端禁止二次扣除。

## 4. 个股透视

当前只对 pilot 已归档行情开放。raw 为未复权 OHLC，qfq 为用已验证的相对事件因子按末日归一的前复权 OHLC，与供应商直接返回的前复权收盘价口径可能不同。因子链无法核验时价格为空，原价仍可查看。成交量和成交额不复权。events 以原始权益事件为标记，cash_per_share 单位元/股，bonus_per_share 单位新增股/原股，verified 表示通过事件条款与价格核对。

history 与交易日线对齐。scores 始终提供四个路线键。预热期、未入选该日留档名单、路线缺考或暂停时对应键为 null。归档按路线保留候选及备选，并非对所有证券强行生成信号。

## 5. 数据中心

只返回批次摘要、pilot 的已落盘审计和公开配置，不连接任何行情 SQLite。full_status 固定 isolated。非 pilot 批次只可展示 runs 中已有摘要，不到采集目录检查进度。sources[].status 取 ok、partial、tripped、not_probed，分别为成功、部分成功、曾熔断、未请求。rate 是该源每服务秒成功分片数。config 只含公开费率、账户档位、执行规则和门控模式，不返回令牌、用户名或本机文件路径。

## 离线包复现

导出器只接受完成的 pilot 批次，通过应用内 ASGI GET 请求生成真实响应。根目录下执行以下命令，用样例中的 run_id 固定重建批次。

```powershell
$runId = (Get-Content -Raw -Encoding UTF8 docs\samples_v3\sample_today.json | ConvertFrom-Json).run_id
.\.venv\Scripts\python.exe -B -m src.v3.api.export --run-id $runId
```

输出为 docs/samples_v3 下 7 个联调响应、1 份词典及 1 份 OpenAPI 文件。docs/v3_frontend_samples.zip 另含本契约。离线包不含真实账户、API 密钥或密封预测明细。
