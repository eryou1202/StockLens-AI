from .app import app, health
from .views import today, backtest, overview
from ..data_hub.parquet_store import ROOT, save_json, atomic

DOC = """# StockLens AI v2.1 前端接口契约

在项目根目录运行 `.\\.venv\\Scripts\\python.exe scripts\\launch_v2_api.py`。
服务地址为 http://127.0.0.1:8000 ，交互文档在 /docs。允许 HTTP 和 HTTPS 的 localhost、127.0.0.1 任意端口跨域。
本地单用户服务，仅用于研究和记账。使用 UTF-8 JSON。成功时直接返回对象，除异步提交为 202 外均为 200。
错误字段为 detail，校验错误 422 可能为数组，业务错误为字符串。来源不允许返回 403，任务不存在返回 404，数据缺失返回 503。

## 接口

|方法和路径|请求参数|响应与展示|
|---|---|---|
|GET /api/v2/health|无|status 服务状态，date 盘后日期，model 冻结模型 SHA256，deepseek_enabled 是否可用，deepseek_status 区分 unconfigured 未配置、ready 成功和 fallback 降级|
|GET /api/v2/today|无|date、model、weather 市场天气、model_health 模型状态、deepseek_briefing、plan_a、plan_b 和 cards 最多五张体检卡|
|GET /api/v2/backtest|无|start、end、sessions、daily 三线净值序列、benchmark、selection、operation 三组指标和 comparison 固定与滚动对比|
|GET /api/v2/pro/overview|无|date、top50、monthly_rank_ic、strategies、model_history、feature_importance、audit、coverage|
|GET /api/v2/portfolio|无|date 收盘日期、holdings 持仓批次、sales 已卖记录、closed_count 卖出笔数、realized_pnl 已实现盈亏、win_rate 盈利笔数占比|
|POST /api/v2/portfolio/buy|symbol、price 成交单价、qty 股数、date 成交日期|id 买入批次编号，自动生成买入价下方 7% 止损与上方 15% 目标|
|POST /api/v2/portfolio/sell|lot_id 买入批次编号、price、qty、date、可选 review 布尔值默认 false|id 卖出记录编号，review 为可空复盘文本，review_status 为 disabled、unconfigured、fallback 或 ready。部分卖出传实际数量，全部卖出传 remaining|
|POST /api/v2/portfolio/calc|total 总本金、symbol、price 拟买价、stop 止损价|hands 最大手数、value 占用金额、pct 本金占比、loss 触及止损估算损失。结合天气、已有仓位、单股20%及单笔1.5%风险额度|
|POST /api/v2/ops/run-daily|无请求体|job_id、status、progress、logs。正在运行时复用同一任务|
|GET /api/v2/ops/status/{job_id}|路径参数 job_id 字符串|每2秒轮询一次。status 为 running、succeeded、failed，progress 为0至100，logs 为最近100行进度。重启后任务记录失效|

## 字段口径

- 日期按上海本地 YYYY-MM-DD。金额单位元，代码如 000001.SZ。POST 参数放 JSON 对象中，股数为正整数且为100倍数，1手100股。买卖写入本地 SQLite，禁止自动重试以免重复记账。收益率、涨跌幅、回撤和胜率用小数，pct 和以 _pct 结尾的字段为百分数。
- 空值表示暂无数据，禁止按零展示。cash 表示保留现金，active 表示条件观察，standby 表示候补，disabled 表示未启用。空数组表示暂无条目。样例为 GET 原始响应，真实数据日期按各自接口展示。
- weather.signal 为 GREEN / YELLOW / RED，headline 和 reasons 为文案与依据，max_position_pct 为总仓位上限，metrics 为趋势、涨跌宽度与波动，model_20d 为近期统计。model_health 为 HEALTHY / CAUTION / WARNING，独立展示。deepseek_briefing 包含 status、summary。Plan A/B 各有 status、trigger、message 和 items。items 中 conditions 为生效条件，watch、target 为价格上下界，stop 为止损价，trailing_stop 为移动止盈参考，hold_days 为交易日范围。
- cards 中 quote 包含 name、symbol、industry、close、change、observed、stale 和 suspended。Unknown 表示行业缺失。briefing 包含 mode、tags、titles、sentiment、summary、catalysts、risks。watch、stop、target 为现有参考区间与底线，hold 为观察交易日数。精选卡不可当作已激活方案。
- daily 首点为期初净值1，随后为 sessions 个交易日。benchmark 为沪深300，selection 为 v2.1 逐期晋级 Top10 扣费组合，operation 为择时模拟线。operation_status 为 ready 时展示第三线。首点是交易前基准日。comparison.fixed 和 rolling 沿用 KPI 结构。net 累计净收益，max_drawdown 最大回撤，win_rate 平仓胜率，cash_ratio 空仓天数占比，profit_loss_ratio 盈亏比，daily_turnover 日均换手，sharpe 和 calmar 为风险调整指标。
- top50 为当日动态活跃池按冻结分数降序的原始粗排，未套用精选追高过滤。rank 从1开始，score 是模型分数。positive 和 risks 为贡献因子，feature 为键，rank_z 为横截面标准值，contribution 为贡献值，text 为解释。monthly_rank_ic 使用 v2.1 历史顺序回放，month 为年月，horizon 为5或10个交易日，days 为成熟天数，rank_ic 为日均秩相关，icir 为均值除样本标准差，未年化。
- strategies 按策略名映射 KPI，model_history 为版本列表，role 标识当期启用的记忆策略，某状态全空代表没有样本。feature_importance 给出 ridge_coef 线性系数及 tree_gain 树分裂增益。coverage 为非退市标的中当日有收盘价的比例。audit.registry 为分类计数，audit.bars 和 indices 包含日期范围、记录数、缺失百分数，parquet_bytes 包括版本归档。
- holdings 的 id 对应 lot_id，price 为成本，remaining 为剩余股数，current 为最新收盘价，value、pnl、pnl_pct 为市值、浮盈亏和收益百分比。无行情时为空，计算额度按成本估算。days 按本地交易日计，unlocked 为 T+1 日期提示，仍需核实休市与停牌。progress 从止损0到止盈1，color、action 为行动灯与文案。个人记录未扣费用，按卖出批次统计。
- cards 和 holdings 追加 quote_mode（realtime 实时报价或 close 收盘快照）、quote_time、realtime_price 和 realtime_change（小数）。TTL 20 秒，行情断开使用原收盘字段。实时价不参与模型或历史落盘。
- deepseek_briefing 状态 ready 为模型输出，unconfigured 为无密钥，fallback 为调用失败后使用规则。health.deepseek_status 还可能包含 compatible_ 前缀。Plan A/B 的 trailing_stop 为相对持仓高点的回撤比例。现金状态不展示股票计划。
- memory 包含 window 滑动120日、decay 半衰60日、dual 双速、static 新特征冻结、fixed 原模型、rolling 逐期晋级。比较采用相同流动性过滤与交易规则。mode 为当日操作环境。空仓比按收盘计算。回放不包含实时价格。
- 准确字段类型、必填项和嵌套结构见 openapi.json 的 components.schemas。首个专业请求可能需要计算并缓存最新排名，建议预留较长超时。
"""


def export():
    folder = ROOT / "api_export"
    save_json(folder / "openapi.json", app.openapi())
    for key, view in (("today",today),("backtest",backtest),("pro",overview)):
        save_json(folder / f"sample_{key}.json",view().model_dump(mode="json"))
    atomic(folder / "api_contract.md", lambda p: p.write_text(DOC,encoding="utf-8"))

