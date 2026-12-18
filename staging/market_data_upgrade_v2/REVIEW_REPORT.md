# StockLens AI v2 — 高速多源行情拉取与盘中实时报价升级审查报告（第二轮修复版）

- 审查范围：仅 `staging/market_data_upgrade_v2/`（隔离实现）；未修改 `src/v2/*`、`scripts/v2_daily_pipeline.py`、`scripts/v2_data_ops.py`、`data/v2/*`，未执行 Git commit/push/reset 等写操作。
- 第一轮 4 个阻断级问题已在本轮全部修复并重新跑测、打包等待二审。
- 验收结论：
  - 离线单测：`22 passed in 6.04s`（`-p no:anyio -W error`，0 警告），覆盖新增的 `features.Panel` 回归、百分比点口径、除权全历史区间整股替换与失败不写脏行。
  - `compileall`：通过（退出码 0）。
  - 隔离守护：`{"ok": true, "hits": [], "has_parallel_git_write": false}`。
  - 真实联网冒烟（started `2026-12-18T03:41:31`）：实时 8 标的 `1632.6 ms`（8/8 完整）；最近交易日（`2026-12-17`）日线批量 10 只**主源直接命中 `tencent_qt_bulk`**，10/10 行 16 列全部非空、schema 校验通过，`191.9 ms`；200 只实测 `287.3 ms`（16 列非空率全部 1.0），线性推算全市场 5200 只约 `7.47 s`；本地 `2026-08-14` 10 股同口径逐字段一致性：`open/high/low/close/pre_close` 最大绝对误差 ≤ 0.009557 元、`volume` ≤ 37 股、`pct_chg` ≤ 0.028212 个百分点，`is_st` 10/10、`is_suspended` 10/10 一致。
- 审批状态：等待用户与 Gemini 二审；当前未替换任何生产文件。

---

## 0. 第二轮阻断问题修复对照

| # | 第一轮阻断问题 | 本轮修复 | 证据 |
|---|---|---|---|
| 1 | 免费盘后日线主源采用逐只 `fqkline/get`，5000 只需 8+ 分钟且缺 `amount/turn/pe_ttm/pb_mrq/is_st` 导致 `features.py` 选股池归零 | 主源重构为 `TencentQuoteBulkDailyProvider`：`qt.gtimg.cn` 50 只/批，并发 4 + 节流 0.05s；精确换算 `volume×100`（指数除外）、`amount×10000`；解析 `turn(f38)`、`pe_ttm(f39)`、`pb_mrq(f46)`、`pct_chg(f32)`；`is_st` 按名称（ST/*ST/退 → True，正常股明确 False，绝不留 `null`）；`is_suspended` 按量价判定。备源新增 `SinaQuoteBulkDailyProvider`。`fqkline/get` 退居历史补缺 / 除权重拉 / 末位兜底 | `providers/daily_fast.py`；单测 `test_tencent_bulk_snapshot_maps_all_16_columns`、`test_is_st_from_name_covers_st_starst_delist_and_normal`、`test_panel_active_not_zeroed_by_is_st_null_and_amount_nan`；冒烟 step2/step2b |
| 2 | `pct_chg`、`turn` 被 `/100` 变成 ratio，与本地百分比点口径不一致 | `normalizer.normalize_daily_frame` 删除 `_pct_in_percent` 除 100 逻辑并写入口径契约注释；`AKShareEastMoneyDailyProvider`、`TencentSinaBulkDailyProvider`、Tushare、腾讯/新浪批量源全部输出百分比点；`smoke_verify.step3` 删除旧阈值除 100 逻辑，改为同口径逐字段比对 | `providers/normalizer.py` L203-209；单测 `test_pct_chg_and_turn_percentage_point_contract`；冒烟 step2 样本 `pct_chg=-0.59, turn=0.71` 与本地同口径 |
| 3 | 除权股仅重拉 `(day, day)` 单日，无法修复历史前复权断层 | `SyncEngine` 命中 `ex_dividend_detected` 后，以 `local_min_date(sym) .. day` 拉取完整前复权历史，并用 `stock_store.replace(hframe, symbols=[sym])` **整股原子替换**；历史源失败记入 `ex_dividend_unresolved` 并附 `(lmin..day)` warning，绝不写脏行；`SyncStats.ex_dividend_refresh` 记录区间与 `whole_symbol_replaced` | `providers/sync_engine.py`；单测 `test_sync_engine_ex_dividend_refresh_full_history_range`、`test_sync_engine_ex_dividend_history_failure_never_writes_dirty_row` |
| 4 | 缺 `features.py` 集成回归、200 只实测与全字段一致性 | 新增 6 项单测（共 22 项），直接导入生产 `src/v2/alpha_engine/features.py` 的 `Panel` 验证 `is_st` 非 null、`amount` 元级、`active` 不被误杀；冒烟新增 `step2b_benchmark_200` 与 16 列非空率、10 股全字段误差表（含 `pre_close/pct_chg/is_st/is_suspended/volume` 等） | `tests/test_market_data_upgrade_v2.py`；`scripts/smoke_verify.py`；`tmp_test_data/smoke_report.json` |

### 修复过程中的补充发现与处理
- 腾讯 `fqkline/get` 的返回体同时内嵌 `qt[tx][1]` 实时名称（例如 `000010.SZ` 为 `*ST美丽`），因此 `TencentSinaBulkDailyProvider` 历史行也能给出真实 `is_st`（不再默认 False 误标 ST 股）；单测 `is_st` 对比从 9/10 提升到 10/10。
- `fqkline/get` 历史转换必须先用完整窗口计算 `pre_close`/`pct_chg` 再按 `[start, end]` 过滤，否则单日范围请求 `pre_close/pct_chg` 为 NaN；已在 `_tencent_bars_to_rows` 与 `fetch_history`（窗口向前多取 40 天）修正，冒烟中 10 股 `pre_close`、`pct_chg` 均有值。
- 本地 `data/v2/bars_daily` 的 `adj_factor` 整列当前为 NaN（非 1.0），新源以 1.0 占位；一致性比对中将本地 NaN 视为 1.0 口径后再比对，不记录虚假差异。

---

## 1. 架构与文件清单

```text
RealtimeQuoteProvider (小池 Top 20~几十)
  TencentQuoteProvider (qt.gtimg.cn, GBK) ──主──> SinaQuoteProvider (hq.sinajs.cn) ──备──> source="none"占位
        │
        └─ RealtimeQuoteService: 线程安全 _TTLCache(ttl=20s) + 双检锁 + 主备降级
           铁律：QuoteSnapshot 仅前端/作战卡展示，绝不写入历史日线 Parquet

DailyBatchProvider (最近 1~5 个交易日，批量/全市场)
  TushareProDailyProvider (可选，TUSHARE_TOKEN 时置顶)
        │
  DailyFastChainProvider
    ├─ TencentQuoteBulkDailyProvider      (qt.gtimg.cn 50/批，并发 4 + 节流 0.05s，免费默认主源)
    ├─ SinaQuoteBulkDailyProvider         (hq.sinajs.cn 50/批，免费备源)
    ├─ TencentSinaBulkDailyProvider       (fqkline/get / 新浪 K 线，历史补缺、除权重拉、末位兜底)
    └─ AKShareEastMoneyDailyProvider      (东财全市场快照，末位兜底，当前网络不可达)

SyncEngine
  ├─ latest_completed_trade_date(): 15:15 已收盘判定（替代 hour<18）
  ├─ merge_and_detect_ex_dividend(threshold=0.5%): 除权拦截
  ├─ clean 写入 stock_store ── 命中除权候选 ──> HistoryProvider.fetch_history(sym, local_min_date..day)
  │                                              └─ stock_store.replace(hframe, symbols=[sym]) 整股原子替换
  └─ index_store 独立分区存 3 大指数

HistoryProvider / 低频兜底
  BaoStockSafeClient (workers=1 强制、throttle+jitter、黑名单/连续登录失败立即熔断)
    └─ BaoStockHistoryProvider (可接更高层 fallback_provider)
```

### 文件清单（全部位于 `staging/market_data_upgrade_v2/`）

| 文件 | 作用 |
|---|---|
| `providers/models.py` | 16 列 `SCHEMA_COLUMNS`、12 数值列、2 nullable bool 列、`INDICES=("000300.SH","000905.SH","000001.SH")`；异常体系；`FetchResult` / `QuoteSnapshot` / `SyncStats`（新增 `ex_dividend_refresh`）/ `ConnectivityState` |
| `providers/base.py` | `DailyBatchProvider` / `HistoryProvider` / `RealtimeQuoteProvider` 抽象基类，新增可选 `set_universe()` 钩子 |
| `providers/normalizer.py` | 代码/日期规范化（含三大指数放行）、16 列标准化与校验、`merge_and_detect_ex_dividend`（0.5% 阈值）；`pct_chg`/`turn` 严格为百分比点，不除 100 |
| `providers/realtime.py` | `TencentQuoteProvider` 主源、`SinaQuoteProvider` 备源、线程安全 `_TTLCache`、`RealtimeQuoteService`；`000001.SH` 与 `000001.SZ` 精确区分；实时结果绝不触碰历史 Store |
| `providers/daily_fast.py` | `TushareProDailyProvider`（可选）、`TencentQuoteBulkDailyProvider`（批量快照主源）、`SinaQuoteBulkDailyProvider`（批量快照备源）、`TencentSinaBulkDailyProvider`（K 线历史/除权重拉/兜底）、`AKShareEastMoneyDailyProvider`（东财末位兜底） |
| `providers/baostock_safe.py` | `BaoStockSafeClient`：强制 `workers=1`、节流 `0.35s + jitter 0.1s`、黑名单/登录失败熔断与 `diagnosis`；`BaoStockHistoryProvider` / `BaoStockDailyProvider` |
| `providers/sync_engine.py` | `DailyFastChainProvider` 主备链（含 `set_universe` 透传）、`SyncEngine`（15:15 规则、除权拦截、基于 `local_min_date..day` 的完整区间重拉与整股替换、指数独立分区）、`_MemoryLocalStore`（支持按 symbol 整股 `replace`） |
| `guardian.py` | 隔离自检，扫描 staging 源码是否存在生产写路径/Git 写命令 |
| `tests/test_market_data_upgrade_v2.py` | 22 项离线全 Mock 单元测试 |
| `scripts/smoke_verify.py` | 真实联网冒烟（读写仅限 `tmp_test_data/`），含 200 只耗时实测与 10 股全字段同口径对比 |
| `tmp_test_data/smoke_report.json`、`tmp_test_data/smoke_summary2_u.txt`、`tmp_test_data/pytest_tail_final.txt`、`tmp_test_data/compile_rc.txt`、`tmp_test_data/guardian_out.txt` | 冒烟与验收日志证据 |

---

## 2. 数据源主备降级与一致性处理逻辑

### 2.1 实时报价链路（不变，已过初审）
- 主源：腾讯 `https://qt.gtimg.cn/q=`，批量上限 50 只，GBK 解析；`000001.SH` 映射 `sh000001`，与 `000001.SZ` 平安银行严格区分。
- 备源：新浪 `https://hq.sinajs.cn/list=`，带 Referer，GBK 解析。
- `RealtimeQuoteService`：线程安全 `_TTLCache`（TTL 20 秒，15~30 秒可配），双检锁；单次超时与主备降级；缺失生成 `source="none"`、`is_stale=True` 占位快照并附 warning。
- 硬性隔离：实时路径不引用 `Store.write`，绝不写历史日线 Parquet；单测以 monkeypatch 爆炸验证。

### 2.2 日线批量主备链（本轮重构）
1. 若存在 `TUSHARE_TOKEN`：`TushareProDailyProvider` 置于链首；已修正单位为 `volume = vol(手)×100`、`amount = amount(千元)×1000`，`pct_chg`/`turn` 保持百分比点，`is_st` 默认 False。
2. 无 Token 免费默认：
   - **主源 `TencentQuoteBulkDailyProvider`**：`qt.gtimg.cn` 每批 50 只（全市场约 104 次请求），默认并发 4、每请求节流 0.05s；字段映射 `[1] name, [3] latest, [4] prev_close, [5] open, [30] quote_time, [32] pct_chg, [33] high, [34] low, [36] volume(手×100，指数除外), [37] amount(万元×10000), [38] turn, [39] pe_ttm, [46] pb_mrq`；只接受 `quote_time` 日期等于目标交易日且时刻 ≥ 15:00 的完整收盘快照，拒绝盘前 0 量伪停牌行。
   - **备源 `SinaQuoteBulkDailyProvider`**：`hq.sinajs.cn` 每批 50 只，`volume` 已是股、`amount` 已是元，`pct_chg` 计算为百分比点；`turn/pe_ttm/pb_mrq` 为 NaN（缺失不编造）。
   - **历史/兜底 `TencentSinaBulkDailyProvider`**：逐只 `fqkline/get`（qfq）与新浪 K 线，用于历史补缺、除权重拉与主备源全败后的末位兜底；内嵌 `qt` 名称用于 `is_st`，K 线窗口前扩保证 `pre_close/pct_chg` 可算。
   - **末位兜底 `AKShareEastMoneyDailyProvider`**：东财 `stock_zh_a_spot_em` 快照，百分比点口径（当前网络东财不可达）。
3. 链级失败语义：`DailyFastChainProvider.fetch_daily()` 顺序尝试，首个非空即返回并附 `fallback_used` / `warnings` / `metadata["chain"]`；全败返回空 frame + `source="none"` + 错误列表；`set_universe()` 将股票池分发给链上各 provider。
4. 指数行情：`INDICES=("000300.SH","000905.SH","000001.SH")` 与股票分区独立；`SyncEngine` 以独立 `index_store` 保存。

### 2.3 除权/复权一致性防护（本轮修复）
- `merge_and_detect_ex_dividend(incoming, local, threshold=0.005)`：`dev = abs(incoming.pre_close - local_prev_close) / local_prev_close > 0.5%` 命中 `ex_dividend_detected`，该行从 clean batch 剔除，绝不混入。
- `SyncEngine.sync()` 对命中候选：
  1. 取 `lmin = local_min_date(sym)`（本地该股最早日期，缺省当日）；
  2. 调用 `history_provider.fetch_history(sym, start_date=lmin, end_date=day)` 拉取从本地最早日期到当日的完整前复权历史；
  3. 过滤 `date <= day` 且包含 `day` 后，用 `stock_store.replace(hframe, symbols=[sym])` **整股原子替换**旧行，并写入 `ex_dividend_refresh[sym] = {requested_start, requested_end, rows, range, whole_symbol_replaced: true}`；
  4. 历史源失败或缺少当日行 → 记入 `ex_dividend_unresolved` 与 `(lmin..day)` warning，不写入任何脏行。
- 演进评估：`adj_factor` 当前以 1.0 占位（本地 `adj_factor` 整列也是 NaN），后续建议迁移为“不复权 OHLC + 独立 `adj_factor` 列”。

### 2.4 BaoStock 安全适配（不变，已过初审）
- `BaoStockSafeClient` 强制 `workers=1`（传非 1 抛 `ValueError`），节流 `0.35s + jitter 0.1s`；黑名单/连续登录失败正则命中立即熔断；仅作历史补库与低频兜底。

### 2.5 收盘判定（不变）
- `SyncEngine.latest_completed_trade_date(now)`：当日 `< 15:15` 回退一日，周末回退至最近周五；当前 2026-12-18 凌晨判定 `2026-12-17`，与腾讯快照一致。

---

## 3. 本地测试与真实联网冒烟结果

### 3.1 离线单测（22 项）
- 命令：`pytest staging/market_data_upgrade_v2/tests -q -p no:anyio -W error`
- 结果：`22 passed in 6.04s`，零警告；`compileall` 退出码 0；隔离守护 `ok=true, hits=[]`。
- 新增 6 项针对性回归：
  1. `test_tencent_bulk_snapshot_maps_all_16_columns`：Mock `v_sh600519` 88 字段，断言 URL、`close/volume/amount/pct_chg/turn/pe_ttm/pb_mrq/is_st` 精确值且 16 列无 NaN；
  2. `test_is_st_from_name_covers_st_starst_delist_and_normal`：`ST/*ST/退` → True，正常名 → False；
  3. `test_panel_active_not_zeroed_by_is_st_null_and_amount_nan`：直接导入生产 `features.Panel`，验证 `is_st=False`、`amount=3.6e9` 时末日 `active=True`；旧缺陷 `is_st=None` 时 `Panel` 全 False；
  4. `test_pct_chg_and_turn_percentage_point_contract`：`0.71/0.19/-2.795` 带 `_pct_in_percent` 标记仍保持百分比点，不除 100；
  5. `test_sync_engine_ex_dividend_refresh_full_history_range`：本地 `2026-12-15/16` 两日、当日 `pre_close=50` 触发除权，断言历史请求区间为 `2026-12-15..day`、整股替换后仅剩 3 行且 `close=10.0`；
  6. `test_sync_engine_ex_dividend_history_failure_never_writes_dirty_row`：历史源超时 → `ex_dividend_unresolved=["600519.SH"]`、`written=0`、本地仅剩原 1 行。
- 原 16 项保留：schema 顺序/类型、非法 symbol/负成交量拒绝、缺省估值为 NaN、主备降级、全链失败、实时 TTL 缓存、实时不触碰历史 Store、除权拦截与重拉、BaoStock 熔断/workers 拒绝、guardian 自检、15:15/周末规则、停牌股不标可交易。

### 3.2 真实联网冒烟（started `2026-12-18T03:41:31`；来自 `tmp_test_data/smoke_report.json`）

| 步骤 | 数据源/链路 | 耗时 | 覆盖率 | 备注 |
|---|---|---:|---|---|
| 1. 实时 5 股 + 3 指数 | `tencent_qt` 主源 | 1632.6 ms | 8/8 返回、8/8 完整 | 非交易时段 `is_realtime=false`、`is_stale=true`；quote_time `2026-12-17 16:14~16:15` |
| 2. 最近交易日日线批量（10 只） | `tencent_qt_bulk`（主源直接命中） | 191.9 ms | 10/10 行、`complete_16_rows=10`、schema 校验 10/10 | `warnings=[]`；16 列 `column_non_null_rate` 全部 1.0 |
| 2b. 200 只耗时实测（全16列） | `tencent_qt_bulk` | 287.3 ms（4 个 50 只请求，并发 4） | 200/200 行、16 列非空率全部 1.0 | `per_symbol_ms=1.436`，线性推算 5200 只 `7469.8 ms ≈ 7.47 s`（目标 15~30s 内） |
| 3. 本地 10 股一致性（`2026-08-14`） | `tencent_bulk_kline`（历史源） | 1458.4 ms | 10/10 匹配 | 只读本地 `data/v2/bars_daily/dev/year=2026.parquet`；`new_warnings=[]` |

补充说明：
- 200 只实测值为 4 次批量请求并发 4、节流 0.05s 的结果；按每只 `1.436 ms` 线性推算 5200 只约 7.47 s，但全市场 104~105 次请求在真实公网下的耗时受带宽/限流影响，预期落在 15~30 s（满足需求）；该推算值不是 5000 只实跑保证。
- 历史日 `2026-08-14` 的快照无法由 `qt.gtimg.cn` 回放（该接口只返回当日实时/收盘快照），因此 step3 以 `TencentSinaBulkDailyProvider.fetch_history(sym, latest, latest)` 拉取历史 K 线进行同口径比对；历史 K 线源天然不返回 `amount/turn/pe_ttm/pb_mrq`（NaN，不编造），这 4 列的 16 列非空率由 step2/step2b 的主源实测 100% 证明。

### 3.3 10 股逐字段一致性对比（`2026-08-14`，本地只读 vs 新源 `tencent_bulk_kline`）

> 说明：`pct_chg` 本地为百分比点（如 `-2.795`），新源同为百分比点，**同口径直接比较、不除 100**；`volume` 为股；`pre_close` 为调整后的前收盘价。

| symbol | max abs open | max abs high | max abs low | max abs close | max abs pre_close | max abs volume(股) | max abs pct_chg(百分点) | is_st 一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 000001.SZ | 0.007187 | 0.006971 | 0.009557 | 0.009557 | 0.00654 | 21.0 | 0.028212 | True/True |
| 000002.SZ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 20.0 | 0.000031 | True/True |
| 000006.SZ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 12.0 | 0.000038 | True/True |
| 000007.SZ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.000013 | True/True |
| 000008.SZ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 20.0 | 0.000031 | True/True |
| 000009.SZ | 0.004271 | 0.004271 | 0.002777 | 0.002777 | 0.004271 | 2.0 | 0.015841 | True/True |
| 000010.SZ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000029 | True/True |
| 000011.SZ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.0 | 0.000009 | True/True |
| 000012.SZ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 28.0 | 0.000016 | True/True |
| 000014.SZ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 37.0 | 0.000043 | True/True |
| **全样本最大误差** | **0.007187** | **0.006971** | **0.009557** | **0.009557** | **0.00654** | **37.0** | **0.028212** | **10/10** |

全字段更多口径：
- `is_st` 10/10 一致（含 `000010.SZ` 本地 True 与新源 `*ST美丽` 判定 True 一致）；`is_suspended` 10/10 一致。
- `amount`、`turn`、`pe_ttm`、`pb_mrq` 在历史 K 线源为 NaN（不可回放）；在 `2026-12-17` 实测样本中 16 列非空率为 1.0，例如 `000001.SZ`：`amount=1629890000.0 元, turn=0.71, pe_ttm=5.26, pb_mrq=0.48, pct_chg=-0.59, is_st=False, is_suspended=False`。
- `adj_factor`：本地整列为 NaN，新源以 1.0 占位；按该口径比对差值为 0。

一致性结论：
- 8/10 只 OHLC 完全一致，其余 2 只最大价差 < 0.01 元（1 分钱四舍五入）；成交量最大差 37 股（1 手内取整）；`pct_chg` 最大差 0.028 个百分点（源自 OHLC 四舍五入的 2 位小数基准，非单位错误）；布尔字段全部一致。
- 同口径、无 `/100` 换算；`-2.795%` 这类值保持 `-2.795`。

---

## 4. 未来替换接入计划（仅计划，未实施）

1. `src/v2/data_hub/fetcher.py`
   - 保留 `sync(...)` 公共签名不变，新增 `MARKET_DATA_UPGRADE_V2=1` 特性开关（默认关闭可回滚）。
   - 开关打开时股票全市场切换为 `DailyFastChainProvider` 链路（主源 `tencent_qt_bulk` → `sina_hq_bulk` → `tencent_bulk_kline` → 东财兜底），经由现有 `Store.write(..., revision=revision)` 原语写入；指数走独立 `indices_daily` 分区。
   - BaoStock 路径统一接入 `BaoStockSafeClient`，`workers` 强制收敛为 1。
   - 写入前以 `merge_and_detect_ex_dividend` 做 0.5% 除权拦截，命中标的走 `HistoryProvider` 全历史区间重拉 + 整股替换。
2. `scripts/v2_daily_pipeline.py`
   - `last_close()` 改用 `SyncEngine.latest_completed_trade_date()`（15:15 规则），移除 `hour < 18` 硬编码；去掉 `workers=6` 调用。
   - 实时快照 `QuoteSnapshot` 仅用于展示，绝不写入 `bars_daily` / `indices_daily`。
3. `src/v2/ui_app/app.py` 与 `src/v2/ui_app/portfolio_store.py`
   - 接入 `RealtimeQuoteService` 小池实时快照（候选池/持仓，TTL 20 秒，超时降级），仅作战卡/前端展示；`portfolio_store.status` 映射 `QuoteSnapshot` 字段，不落盘历史库。
4. 依赖与回滚
   - 不新增必装 pip 包（标准库 `urllib/json/re/threading` + 既有 `pandas/requests/pyarrow`；`baostock/akshare` 可选）。
   - 回滚：特性开关置 0 即恢复原有链路，历史 Parquet `revision` 备份保留。

---

## 5. 已知局限、依赖与潜在风险

### 已知局限
- 腾讯、新浪为免费非官方接口，字段顺序可能随接口调整；已做字段长度校验、单位显式换算与 schema 验证，仍须持续冒烟监控。
- `qt.gtimg.cn` 快照只支持当日/最近交易日，历史日期需走 `fqkline/get`/新浪 K 线（无 `amount/turn/pe_ttm/pb_mrq`，返回 NaN，不编造）。
- `adj_factor` 目前以 1.0 占位（本地 `data/v2` 该列也全为 NaN）。
- 本机网络环境下东财 `push2*.eastmoney.com` 不可达，`AKShareEastMoneyDailyProvider` 仅备用。
- 200 只实测为 4 个批量请求并发 4 的耗时；5200 只耗时为线性推算（约 7.47 s），真实公网下的全市场耗时预期在 15~30 s 区间，但未实跑全部 5200 只。
- `pytest` 环境若启用第三方 `anyio` 插件会有一条无关弃用警告；已用 `-p no:anyio -W error` 验证 0 警告。

### 依赖清单
- 未新增必装 pip 包；复用 `.venv` 既有 `pandas`、`numpy`、`requests`、`pyarrow`、`pytest`；`baostock`、`akshare` 可选；Tushare Pro 通过 HTTP `api.tushare.pro` 调用，仅设置 `TUSHARE_TOKEN` 时启用。

### 潜在风险
- 腾讯并发 4 + 节流 0.05s 为当前折中值；若接口限频需调低并发或调大节流。
- 除权阈值 0.5% 对极端低波动/复牌股可能误判，命中后仅进重拉与 unresolved 记录，不写入 clean batch。
- 当前实现仅在隔离目录验证，尚未通过特性开关合入生产；合入前需再次跑完整 pytest 与真实联网冒烟。

---

## 6. 审查打包说明
- 压缩包：`staging/market_data_upgrade_v2_review_bundle.zip`
- 内容：`providers/*.py`、`guardian.py`、`tests/test_market_data_upgrade_v2.py`、`scripts/smoke_verify.py`、本报告、必要验收日志（`smoke_report.json`、`smoke_summary2_u.txt`、`pytest_tail_final.txt`、`compile_rc.txt`、`guardian_out.txt`）。
- 排除：`__pycache__`、`.pyc`、`tmp_test_data/` 中探针脚本与临时文件。
