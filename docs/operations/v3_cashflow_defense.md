# v3 现金流防御实验

本实验默认关闭。输出根目录为 `data/v3_research/pit_financials/`。行业和财报均须显式挂载。实验不改变已有的历史行情与前端接口。

## 离线复核

从项目根目录运行。第一条从本地原件复算财报，逐字节核验四份产物，缺原件即报错。第二条在新目录运行启用组。第三条复核本次封存的两组结果。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/v3_build_pit_financials.py --dataset pilot --offline
.\.venv\Scripts\python.exe -B -X utf8 scripts/v3_tournament.py --dataset pilot --smoke --paired-caps --placebo --pit-meta-dir data/v3_research/pit_meta --cashflow-defense --pit-financials-dir data/v3_research/pit_financials
.\.venv\Scripts\python.exe -B scripts/v3_compare_cashflow.py --off 20261219_130814_900058 --on 20261219_130805_954118 --baseline 20261219_015357_631139
```

关闭组省略 `--cashflow-defense` 和 `--pit-financials-dir`。成对审计要求使用相同的 120 股、样本期、路线、执行规则、档位和 PIT 版本。通过 `tournament.run(args, output_root=ROOT)` 可将关闭组也单独输出到财报目录，其中 ROOT 来自 `src.v3.exam.financial_sources`。比较工具按运行编号校验关闭组全部文件与 PIT 原基线，校验两组配比、截断、资金账及 B/C/D 主实验逐字节一致性。

## 采集与字段

去掉构建命令的 `--offline` 会按需下载缺失分片。请求参数摘要为缓存键，响应原件和请求清单分别存放，已验证原件自动跳过。每批最多 12 只，每次请求间隔至少 1.6 秒。遇 4xx、分页不完整、空包或哈希不符时停止，不将失败解析成低质量。未来需要扩大名单时，构建器的 `--dataset full` 仅从独立母表确定证券与日历，按在籍范围分窗，输出到 `reference_universe/`，不依赖正在采集的行情。该路径未进行全量实测。

`ann_date` 为三表一致的披露日，`effective_date` 为其后首个交易日。不能按这两个字段直接使用当前快照里的数值。必须同时检查 `available_date` 非空且不晚于信号日。若存在晚更新，仅当同股三表一致的另一次披露日可佐证版本时间时才放行，按更晚的时点计算。不同于逐版保存的公告原文，这种口径显著滞后。原件可按各表 SHA-256 在 raw 目录核对。

`cashflow_screen.jsonl` 每行记录信号日、动态行业、同业数、最新财报期、最晚实际可用日、四季现金流、平均总资产、ROE 稳定性分位和防御桶剔除标记。每行的 effective_date 已经合并所有版本限制。仅 A 防御候选排序发生变化。ROE 分位与现金流分位分开，当前只对现金流最低五分位执行筛选。若仅一个行业满足同业数量要求，试验限于工程验证。
