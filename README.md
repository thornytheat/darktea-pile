> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 黑茶渥堆发酵车间茶褐素转化度微批梯度累积与数值对齐

`darktea_pile` 是面向黑茶渥堆发酵车间的数值对齐与微批梯度累积引擎，仅依赖 Python 3.11 标准库运行。系统采集不同发酵窖（`cellar_room`）、茶堆（`pile_id`）及堆层探针的堆心温度（`core_temp_c`）、叶面含水率（`leaf_moisture`）、茶多酚占比（`polyphenol_pct`）与微生物菌群丰度（`microbial_load`），在翻堆轮次（`turn_cycle`）窗口边界内完成防抵消缩放、空探针零贡献掩码、多堆分片确定性归约、茶褐素转化指数（`theabrownin_idx`）微批步进更新、烧堆异常分片隔离、迟到化验单撤回与规则版本回滚。

## 本地纯 Python 快速运行与验证

确保本机已安装 Python 3.11 及以上版本，在项目根目录执行单元测试与命令行工具：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若环境已安装 `pytest`，也可直接运行：

```bash
pytest -q
```

内置四条 CLI 子命令，均不依赖外部数据库或第三方库：

```bash
# 运行完整发酵车间演示流水线并输出 JSON 诊断摘要
PYTHONPATH=src python3 -m darktea_pile.cli demo

# 运行 O(N) 吞吐与内存峰值线性基准测试
PYTHONPATH=src python3 -m darktea_pile.cli bench --items 1000 --batch-size 32

# 运行五态数值等价对拍与规则版本回滚脏批隔离验证
PYTHONPATH=src python3 -m darktea_pile.cli fault-replay

# 启动本地 HTTP API 服务（默认监听 18603 端口）
PYTHONPATH=src python3 -m darktea_pile.cli serve --host 127.0.0.1 --port 18603
```

## 领域流水线与模块架构

项目采用单向无环子包分层，全部位于 `src/darktea_pile/` 下，跨子包只通过公共契约（`contracts.py`）与服务门面（`service.py`）通信：

- `cellar_store`：基于 SQLite WAL 的发酵车间规则版本库、堆位检查点（带乐观锁 `revision`）、幂等批次台账、烧堆隔离清单与迟到撤回表。
- `heap_sampler`：多探针采样规范键排序、翻堆时段半开区间 `[start_ts, end_ts)` 严格切分、分片分组与空槽显式掩码填充。
- `polyphenol_norm`：堆心温度/含水率/茶多酚中心偏移防抵消缩放、零方差保护、异常探针哨兵隔离与菌群对数限幅稳定化。
- `ferment_reduce`：规范键排序与扩展精度补偿求和归约，使逐条、微批、合批、乱序与带空槽多分片五种输入形态输出一致梯度与校验摘要。
- `moisture_accum`：茶褐素转化度微批梯度步进累积、L2 范数步长裁剪、翻堆轮次学习率衰减调度与规则版本一致性拦截。
- `aroma_sentinel`：批间参数漂移裁决与门控持留（茶褐素跳变 `BLOCK` 入 `PENDING_REVIEW` 而不污染检查点）、高温烧堆分片降权隔离、迟到化验单精确逆向撤回、迟到独立读数印证后的回溯校正与回滚后陈旧版本批次隔离。
- `brew_probe`：批前后台账数值对账摘要（区分待核/已印证批次）、五态等价对拍与线性复杂度压测。

详细架构与接口规范见 [docs/DESIGN.md](docs/DESIGN.md) 和 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 接口与核心数据对象

服务启动后暴露标准 JSON 接口，支持单窖或跨窖批次提交流转与审计：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务与 SQLite WAL 存储健康检查 |
| `GET` | `/routes` | 返回全部已注册 HTTP 路由清单 |
| `POST` | `/api/piles/batches` | 提交发酵堆探针微批数据，执行缩放、归约、漂移裁决与检查点落库 |
| `GET` | `/api/piles/state` | 查询指定 `pile_id` 或全部茶堆当前参数权重、`theabrownin_idx` 与活动规则版本 |
| `POST` | `/api/piles/versions/rollback` | 回滚活动规则版本并自动隔离旧版本在途脏批次 |
| `GET` | `/api/piles/pending` | 查询漂移门控持留的 `PENDING_REVIEW` 批次与原始裁决 |
| `POST` | `/api/piles/corroborate` | 用迟到独立读数印证持留跳变，通过则提升并回溯校正已出翻堆 |
| `POST` | `/api/piles/audit` | 执行批前后对账或触发五态数值等价回放 |

## 可选容器化部署

若需在隔离容器中运行 HTTP 服务，可使用仓库根目录的容器编排配置（端口 `18603`）：

```bash
docker compose up -d --build
```

查看服务状态后，可通过如下命令停止并清理容器资源：

```bash
docker compose down --remove-orphans
```
