# 黑茶渥堆发酵数值对齐引擎架构设计

## 1. 业务背景与问题定义

黑茶渥堆发酵车间通常按发酵窖（`cellar_room`）组织多个并行茶堆（`pile_id`），每个茶堆在表层、中层、堆心埋设温湿与生化探针，周期性回传 `core_temp_c`（堆心温度）、`leaf_moisture`（叶面含水率）、`polyphenol_pct`（茶多酚残余占比）和 `microbial_load`（微生物菌群丰度）。工程目标是依据翻堆轮次（`turn_cycle`）持续估计并更新茶褐素转化指数（`theabrownin_idx`）线性响应权重，使线上流式单条到达、边缘网关微批汇总、离线整批重算、乱序重传及空探针补齐分片五种输入形态下的梯度与模型参数保持严格数值一致。

## 2. 模块依赖拓扑（严格有向无环图）

系统划分为七个独立子包，位于 `src/darktea_pile/` 下，跨子包仅允许引用公共 `contracts.py` 与 `service.py` 门面，禁止跨子包直接访问内部计算内核文件：

```text
cellar_store (WAL 规则版本 / 堆位检查点 / 幂等台账)
      ▲             ▲              ▲             ▲
      │             │              │             │
polyphenol_norm     │       moisture_accum ◀── aroma_sentinel
      ▲             │              ▲             ▲
      │             │              │             │
heap_sampler ──▶ ferment_reduce ───┴─────────────┘
      ▲             ▲              ▲             ▲
      └─────────────┴────── brew_probe ──────────┘
```

各子包职责边界：
1. `cellar_store`：零上游依赖，负责 SQLite WAL 持久化、规则版本生命周期（`ACTIVE` / `SUPERSEDED` / `ROLLED_BACK`）、茶堆检查点乐观锁（`revision`）、批次幂等防重（`batch_id` + `payload_hash`）、异常隔离分片表与迟到撤回表。
2. `heap_sampler`：零上游依赖，负责探针读数规范键排序、翻堆时段半开区间 `[start_ts, end_ts)` 切分、固定槽位掩码填充与分片组织。
3. `polyphenol_norm`：依赖 `heap_sampler.contracts` 与 `cellar_store.contracts`，执行中心偏移方差计算、零方差护栏、哨兵探针剔除、填充空槽零贡献保障以及菌群对数限幅。
4. `ferment_reduce`：依赖 `heap_sampler.contracts`、`polyphenol_norm.contracts` 与 `polyphenol_norm.service`，执行规范键排序下的扩展精度补偿求和与分片统计量无偏合并，生成确定性梯度与校验摘要。
5. `moisture_accum`：依赖 `ferment_reduce` 与 `cellar_store`，实现微批梯度精确累积、步长 L2 裁剪、翻堆轮次学习率衰减调度与规则版本前置核验。
6. `aroma_sentinel`：依赖 `ferment_reduce.contracts`、`moisture_accum` 与 `cellar_store`，完成批间漂移裁决、烧堆异常分片降权隔离、迟到化验单逆向撤回以及回滚后脏批次拦截。
7. `brew_probe`：汇聚全部上游门面，提供批前后数值对账摘要、五态等价对拍回放与线性复杂度压测。

## 3. 核心数值稳定性与状态一致性机制

### 3.1 边界切分与空槽零贡献
- 翻堆窗口采用左闭右开 `[start_ts, end_ts)`，位于 `end_ts` 及之后的样本归属下一翻堆窗口，防止同一探针在翻堆切换点被重复计入两个窗口。
- 固定槽位分片填充的空探针槽带有 `valid_mask = False`，无论槽位内部携带何种占位数值，缩放与归约阶段均严格不参与计数、均值、方差与梯度求和。

### 3.2 防抵消缩放与极端值护栏
- 当同一茶堆堆心温度长期围绕 `58.0001°C` 窄幅波动时，直接展开平方和易丢失有效精度。特征缩放先选取首个有效读数作为中心锚点偏移 `d = x - anchor`，再在偏移域累计一阶和二阶中心矩，并对近恒定特征施加 `variance_floor` 零方差护栏。
- 对传感器断线哨兵值（如 `-999.0`、`NaN`、`Inf` 或超出物理上下限的读数）显式置为无效并记入故障统计；对 `microbial_load` 采用 `log1p` 限幅映射，避免高丰度爆发导致梯度溢出。

### 3.3 五态确定性归约与微批对齐
- 所有有效样本在归约前均按 `(turn_cycle, cellar_room, pile_id, layer_depth_cm, probe_id, sample_seq)` 排序，使用 Python 标准库 `math.fsum`（精确浮点补偿求和）累加样本贡献与梯度分量，并对归约向量按固定量化精度生成 SHA-256 摘要。
- 在同一逻辑更新步内，按微批切分后逐批累加并除以有效总样本数，与整批一次性归约得到的均值梯度和步长裁剪结果完全一致。

### 3.4 持久化版本隔离与幂等控制
- `cellar_store` 在提交规则版本回滚时，将高版本号标记为 `ROLLED_BACK`，恢复目标版本号为 `ACTIVE` 并可回退对应茶堆检查点基线；后续所有带有已回滚或非活动版本号的微批在进入缩放或累积前被直接隔离，不会污染活动权重。
- 同一 `batch_id` 重复提交时，若 `payload_hash` 一致则幂等返回原回执；若哈希不同则拒绝覆盖；并发更新通过检查点 `revision` 乐观锁保护。

## 4. 二期演进扩展预留

当前实现聚焦单车间 SQLite WAL 本地一致性与标准库零依赖部署，为二期演进预留了自然扩展点：
- 多车间联邦对账适配器：可在不改动 `ferment_reduce` 归约契约的前提下，将跨窖分片摘要通过异步消息队列汇总。
- 自适应温湿耦合曲线：可在 `AssayRuleConfig` 中追加分段非线性温湿交叉项版本配置，借助现有版本回滚机制平滑灰度切换。
- 冷温历史检查点归档：可在 `cellar_store` 增加按翻堆周期滚动压缩的只读历史快照表，用于跨季度黑茶批次溯源。
