# 黑茶渥堆发酵数值对齐工程规范

## 1. 领域数据模型

### 1.1 探针读数（`ProbeReading`）
| 字段 | 类型 | 物理含义与约束 |
| --- | --- | --- |
| `cellar_room` | `str` | 发酵窖编号，如 `room-east-01` |
| `pile_id` | `str` | 茶堆编号，如 `pile-anhua-04` |
| `turn_cycle` | `int` | 翻堆轮次（`>= 0`） |
| `layer_depth_cm` | `int` | 探针埋深（厘米，如 15/45/80） |
| `probe_id` | `str` | 探针唯一编码 |
| `sample_seq` | `int` | 探针内采样序号 |
| `timestamp_s` | `float` | 采样时间戳（秒），按 `[start_ts, end_ts)` 过滤 |
| `core_temp_c` | `float` | 堆心温度（有效区间 `10.0..85.0` °C） |
| `leaf_moisture` | `float` | 叶面含水率（有效区间 `0.05..0.90`） |
| `polyphenol_pct` | `float` | 茶多酚占比（有效区间 `0.01..0.45`） |
| `microbial_load` | `float` | 微生物菌群丰度（`>= 0.0`，缩放阶段执行对数限幅） |
| `observed_theabrownin` | `float` | 化验观测茶褐素转化度（`0.0..1.0`） |
| `valid_mask` | `bool` | 有效标记，`False` 表示空探针填充槽 |

### 1.2 规则版本（`RuleVersionRecord`）
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `rule_version` | `str` | 规则版本号，如 `v1.0.0` |
| `status` | `str` | `ACTIVE` / `SUPERSEDED` / `ROLLED_BACK` |
| `temp_baseline_c` | `float` | 温度参考基准 |
| `moisture_baseline` | `float` | 含水率参考基准 |
| `polyphenol_baseline` | `float` | 茶多酚参考基准 |
| `microbial_cap` | `float` | 菌群丰度限幅上限 |
| `variance_floor` | `float` | 零方差保护阈值（默认 `1e-10`） |
| `grad_clip_norm` | `float` | 梯度 L2 范数裁剪阈值 |
| `base_lr` | `float` | 初始步长 |
| `decay_rate` | `float` | 翻堆轮次步长衰减系数 |

### 1.3 堆位检查点（`PileCheckpoint`）
记录单茶堆的当前 `rule_version`、乐观锁版本号 `revision`、累积步数 `step_count`、已处理有效样本总数 `total_valid_samples`、五维线性参数（`temp_coeff`、`moisture_coeff`、`polyphenol_coeff`、`microbial_coeff`、`bias`）、当前估计转化指数 `theabrownin_idx` 与状态校验摘要 `state_digest`。

## 2. 数值不变式与验收基线

1. **窗口边界不变式**：任意 `timestamp_s < start_ts` 或 `timestamp_s >= end_ts` 的探针读数被严格排除在当前翻堆切片之外。
2. **空槽零贡献不变式**：向任意分片追加任意数量 `valid_mask=False` 填充槽（即使内部数值为极大值或 `NaN`），归约梯度向量与检查点参数保持逐位不变。
3. **防抵消与零方差不变式**：对高基线微幅波动样本（例如 `58.00001..58.00005`）和常数序列（方差 `<= variance_floor`），归一化输出有限且无 `NaN`/`Inf`。
4. **五态等价不变式**：同一批探针数据以逐条、微批、整批、乱序、带空槽多分片五种方式送入流水线，归约均值梯度最大绝对差不超过 `1e-12`，最终参数最大绝对差不超过 `1e-12`。
5. **微批裁剪与轮次调度不变式**：单逻辑步的多个微批合并后执行统一 L2 裁剪与按 `turn_cycle` 衰减的学习率更新，结果与整批更新对齐。
6. **异常防护与可逆撤回不变式**：
   - 温度超过烧堆阈值或梯度范数异常的分片被降权或隔离入 `quarantined_shards`；
   - 漂移裁决为 `BLOCK`（含茶褐素转化度跳变超阈）的批次不修改堆位检查点，其精确应用增量以 `PENDING_REVIEW` 状态入台账并持久化裁决，交班对账不得将其计为正常入账；
   - 跳变待核期间，后续翻堆仍基于已确认的检查点走势正常提交；迟到独立读数印证升温加快后，待核批次提升为 `CORROBORATED`，并按规范顺序从基线重建检查点，使同一规则版本下不早于该轮次的已出翻堆结果一并校正，走势与对账保持平衡；
   - 迟到化验单撤回通过台账记录的精确应用增量逆向抵消，恢复检查点一致性；
   - 规则版本回滚后，携带已回滚版本号的批次被拒绝或隔离，无法修改活动检查点。
7. **幂等与乐观锁不变式**：重复提交同 `batch_id` 同内容幂等返回原结果（含原漂移裁决）；同 `batch_id` 不同内容抛出冲突错误；同批并发重试经逐批串行化只入账一次并读到同一裁决；过期 `expected_revision` 触发乐观锁拒绝。

## 3. CLI 与 HTTP 协议

### 3.1 CLI 命令
- `python3 -m darktea_pile.cli demo [--db-path <path>]`
- `python3 -m darktea_pile.cli bench --items <N> --batch-size <B>`
- `python3 -m darktea_pile.cli fault-replay`
- `python3 -m darktea_pile.cli serve --host 0.0.0.0 --port 18603 [--db-path <path>]`

### 3.2 HTTP 端点
- `GET /healthz`：返回 `{"status": "ok", "active_version": "...", "wal_mode": "..."}`
- `GET /routes`：返回已注册端点列表
- `POST /api/piles/batches`：提交微批探针数据，返回批处理回执、漂移裁决、隔离标记与检查点摘要
- `GET /api/piles/state?pile_id=<id>`：查询指定茶堆或全车间堆位状态
- `POST /api/piles/versions/rollback`：输入 `{"target_version": "...", "reason": "..."}`，执行版本回滚并返回受隔离的陈旧版本列表
- `GET /api/piles/pending?pile_id=<id>`：列出漂移门控持留的 `PENDING_REVIEW` 批次及其持久化裁决
- `POST /api/piles/corroborate`：输入 `{"batch_id": "...", "late_readings": [...], "reason": "..."}`，用迟到独立读数裁决持留跳变；印证通过则提升并回溯校正，返回校正报告与对账摘要
- `POST /api/piles/audit`：输入 `{"mode": "reconcile" | "replay", "pile_id": "..."}`，返回对账摘要或五态等价报告

## 4. 后续版本扩展规划

- 计划在下一阶段支持按发酵窖湿度传感器实时动态调整 `moisture_baseline` 并接入跨窖批次对账报告导出。
- 计划增加只读指标快照端点以支持长周期翻堆温湿度历史对比，不改变现有核心数据契约。
