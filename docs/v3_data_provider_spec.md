# StockLens AI v3 历史行情源维护规范

适用于 DeepSeek 和后续维护者。研究阶段一只采集历史数据。生产目录、交易账户和盘中行情均不可写入或接入。维护时先看 [立项修订](v3_quant_research_proposal.md)、[插件](../src/v3/providers.py)、[采集与状态](../src/v3/harvest.py)、[核账](../src/v3/audit.py) 和 [报告](../src/v3/report.py)。

## 1. 启动、续传与边界

从项目根目录运行。首次验证使用离线单测。已有试采使用 status 或 audit 即可，不要为了验证接口重采全库。

```powershell
Set-Location 'D:\StockLens AI\StockLens AI'
.\.venv\Scripts\python.exe -B -m pytest src/v3/tests tests/v2 -q -p no:anyio -p no:cacheprovider
.\.venv\Scripts\python.exe -m compileall -q src/v3 scripts/v3_data_harvester.py
.\.venv\Scripts\python.exe scripts/v3_data_harvester.py status --dataset pilot
.\.venv\Scripts\python.exe scripts/v3_data_harvester.py audit --dataset pilot
```

- 新环境需 pandas、pyarrow、requests，通达信适配器使用 pytdx 1.72。当前 Python 3.14 虚拟环境已安装。BaoStock 是可选抽检 SDK。
- `pilot` 新建试采清单，`pilot --resume` 恢复。固定 2024 自然年，沪主、深主、创业、科创各 25 只活跃、3 只 ST、2 只后来退市，含 600519.SH。分类按抽样时的注册表，仅用于分层，不能当作 2024 年的状态标签。指数为 000300.SH、000905.SH、000852.SH、000985.SH、000001.SH。
- 仅在用户另行启动全量时运行 `full` 或 `full --resume`，后者也可首次建库。每只股票按自然年切片，2018 年初至建清单时北京时间昨天，截取本地沪深注册表在籍区间。清单落库后固定，续传不会自动延长日期或补入新增证券。北交所、已从注册表消失的股票及未核实的历史退市档案不在该清单内。严禁将其称为交易所全历史母表。
- `status --dataset full` 查看进度，`audit --dataset full` 从已落盘的原始分片重建衍生文件和体检，不访问网络。audit 与采集共用写锁。Ctrl+C 后等待当前有界请求收尾，用相同数据集的 --resume 恢复。不要清空 SQLite 或手改 done。
- 写入仅限 `data/v3_research/{pilot,full}/`，所有输出走 safe、atomic。根目录的 protected_before.json 与 protected_after.json 是阶段一独立的保护核验清单。原注册表和 BaoStock 阻断标志只读。不得写 v1、v2、真实持仓、前端、模型或信号目录。禁止用软链接、目录联接或硬链接绕过校验。

## 2. 插件契约

继承 BaseMarketProvider，提供全局唯一的小写 name、每秒请求上限 rate、同步 fetch(self,j) 和必要的 close()。j 是不可变 Job，包含 symbol、start、end、kind 和 group。日期为交易所时区 ISO 字符串，闭区间。kind 决定 stock 或 index。group 不得作为历史特征。每个源单独串行，通达信两个通道共用工作线程和限速桶。禁止插件自行启动并发或写磁盘。

```python
class Demo(BaseMarketProvider):
    name = "demo"
    rate = 0.5

    def fetch(self, j):
        payload = self.get(self.endpoint, params={"code": j.symbol,
                                                  "start": j.start, "end": j.end})
        if not payload.get("days"):
            raise Empty("no history")
        if payload["symbol"] != j.symbol:
            raise CircuitError("wrong security")
        return [bar(x["date"], x["open"], x["close"], x["high"], x["low"],
                    x["shares"], x.get("yuan"), x.get("turn_pct"))
                for x in payload["days"]]
```

示例只说明返回形状，接入前须核实真实端点、授权、单位和异常。HTTP 通过 self.get 计费和超时，其他协议每次调用前 self.charge()。返回普通字典列表，所有行具有一致键集，缺项为 None。禁止把异常转成空行情。只有事件查询成功且确实无事件时允许空列表。API 密钥只取环境变量，不进 URL、日志或文件。插件注册须同时检查 SOURCES、run 的调度组、fallback、sufficient、merge 的优先序和测试。新增备用源必须用模拟故障证明调度能实际选中。

|字段|单位与约束|
|---|---|
|symbol / date|如 000001.SZ。日期仅取已收盘历史交易日。raw 的证券由 tasks 关联，canonical 显式写入|
|open / high / low / close|未复权元/股，有限正数，开收必须位于高低之间。指数用点。绝不拿前复权替补原价|
|volume / amount / turn|股、元、百分数值。1.2 代表 1.2%。手乘 100，千元乘 1,000，万元乘 10,000。指数成交量按源保留转换结果，仅核价格，不用于股票容量约束|
|qfq_close / adj_factor|供应商前复权收盘价和供应商原生复权因子分别保留。缺因子留空。动态前复权可能包含后续分红，禁止将绝对价或简单前复权/原价比直接用作历史因子|
|event|JSON 字符串。腾讯保留 cqr、FHcontent、fh_sh 等，通达信保留 category 及原始权益字段。events 按来源分行，两个来源的同一事件只能入资金账一次|
|event_factor / ex_reference / ex_check|事件推算的相对因子、理论除权参考价、前复权尺度诊断。与供应商 adj_factor 分列。缺口或不一致会中断因子链|
|is_st|历史当日可核实的布尔值。未知留空。禁用今日名称、注册表现状或限价比例倒推|
|source / sources / verified|首选原价源、全部匹配源、是否至少两源一致。额、换手、前复权等按字段另记来源|

## 3. 源策略与失败处理

- 腾讯的原价 day 与 qfqday 分开请求，拒绝用任一冒充另一。搜狐补原价、额和换手。按股年取数，成交额除以股数应在日内高低价附近，偏离超过 5% 拒绝该片。东方财富直接使用历史接口，AKShare 同源封装不重复计票。新浪只有近端窗口，实际返回日期不足必须披露。
- 通达信参照 [pytdx 标准行情说明](https://pytdx-docs.readthedocs.io/zh-cn/latest/pytdx_hq/)。日线每页最多 800 根，xdxr 单独拉取全事件并在进程内按股缓存、仅保存分片日期内记录。日线解析失败不应停止权益查询。BaoStock 固定 workers=1，只在 pilot 首选两只样本，阻断标志存在时零请求。
- TushareProvider 检测 TUSHARE_TOKEN，只在抽检或补缺时探测 daily、daily_basic、adj_factor 的实际权限。见 [日线](https://tushare.pro/document/2?doc_id=27)、[每日指标](https://tushare.pro/document/2?doc_id=32) 和 [复权因子](https://tushare.pro/document/2?doc_id=28)。不假设 120 或 2,000 积分必然可用。XtQuantProvider 只预留历史行情接口，不加载交易模块。
- HTTP 连接与读取超时分别为 3、7 秒。403、429、滑块及空响应触发熔断，东方财富任何异常立即停源。遵守 Retry-After，不破解、不绕过。普通故障最多尝试两次，按连续失败数以 0.7 秒为基数指数退避。连续三次失败熔断，初始冷却 120 秒，逐级延长至 900 秒，服务端要求更久时从其规定。冷却状态写入 SQLite，后续任务在冷却结束后可再试。已错过的必需源通过 --resume 补采。
- 默认股票任务优先腾讯、搜狐、xdxr。缺失时按能力轮换其他源。只收到一个原价源或没有可核的复权通道时保留 partial。可选探针失败不必重采已完成的必需源。任何源失效都禁止以实时行情、前值填充、零值或伪造停牌补洞。

## 4. 数据与审计

state.sqlite 的 tasks 按证券和日期区间唯一，shards 按任务和来源唯一，保留累计尝试次数、原因、行数和 Parquet 字节 SHA-256。attempts 记录时间、耗时、调用数和重试，circuits 保存熔断，runs 记录批次用时。任务从 pending 经 running 到 done 或 partial。中断后重置未完任务，仅补失败或哈希不符的源。每次提交先在同目录写临时文件再替换，最后以事务提交状态。原始归一化分片位于 raw/<source>/<task>_<sha>.parquet，canonical 与 events 用任务编号关联。禁止把旧版同名报告当作最新批次的完成凭证。

- 每日原价四项逐源比较，单项差异超过 0.01001 元的日期不进入合并行情，记录冲突。指数和个股按类型独立处理。报告区分抓取 done、跨源一致及研究可用三种结果。
- 通达信 category=1 的理论除权价为 (昨原收−每股现金+每股配股数×配股价)/(1+每股送转数+每股配股数)。每十股数据先除以十。腾讯同日公告核对条款，使用此前无事件区间的局部价格变化比例调整前复权尺度。差值超过 0.03 元或变化幅度的 1.5% 两者较大值即待核。只有条款、价格均通过才以昨收/理论价更新相对因子。因子从相对基值 1 起算，不能证明无遗漏。配股、差异化分红、缺昨收或尺度不足均应追档。检查结果不得成为当日预测特征。
- harvest_audit.json 报告按源的尝试、成功分片、耗时、字段完整度、失败原因、原价一致率和除权待核清单。ok_per_second 是成功尝试数除以该源累计服务秒数，含限速等待，不等于整个运行期间的并发速率。xdxr 返回无事件也可成功，另报非空数。分片去重成功率用 ok_shards/requested_shards，熔断跳过不算实测请求。
- 日历暂按沪深 300 取交集范围，空缺待分类。不得把停牌或未上市直接计成网络失败。Tier-1 需全库按年、板块及退市样本验收，详见立项文档。程序不会用小样自动发放资格。

## 5. 合入检查

新增插件至少提供正常、单位换算、错误证券、窗口截断、空包、限流和交叉核验用例。测试全部用合成或脱敏数据，禁止真实网络、改动已有采集证据、删除用户数据或启动 full。交接说明应列出接口限制、源独立性、试采请求数、风险及回退路径。只有经授权的小样运行才能报告实际成功率。
