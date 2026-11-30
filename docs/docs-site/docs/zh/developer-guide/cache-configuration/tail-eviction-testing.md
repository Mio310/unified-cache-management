# DRAM 尾部淘汰测试

本页用于在测试环境中验证 Cache Store 的 DRAM 尾部淘汰。功能面向 vLLM 的 Direct 和 Layerwise 路径，包含 MLA；当前不支持 CP、PP、Mamba、Lite 和混合缓存专用 connector。GPU 和 NPU 上的端到端行为需要分别实测，不能仅凭 CPU 单测推断。

## 准备环境和配置

在目标设备的 vLLM 或 vLLM-Ascend 环境中，从包含该功能的同一源码版本**完整重建并安装** UCM：Pipeline 扩展和所有参与的 Store 动态库必须来自同一次构建。建议使用干净的源码检出，按[源码构建说明](../build_from_source.md)设置对应的 `PLATFORM` 后执行 `python -m pip install -v -e . --no-build-isolation`。不要将旧的 Pipeline、Cache 或 Posix 动态库与新版本混用。记录源码提交、设备、驱动、推理框架版本和构建日志。

准备独立、可写的 Posix 缓存目录，并保存以下 YAML：

```yaml
# 根级 Connector 开关，省略时为 false。
enable_dram_tail_eviction: true
use_layerwise: true
enable_metrics: true

ucm_connectors:
  - ucm_connector_name: UcmPipelineStore
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/mnt/ucm-tail-test"
      cache_buffer_capacity_gb: 4
```

`cache_buffer_capacity_gb: 4` 只是压测起点，不保证满足所有模型的最小 shard 容量；初始化提示容量不足时按提示增大，并确认宿主机内存及 `/dev/shm` 足够。不要用生产缓存目录。按[快速开始](../../user-guide/quick_start/index.md)通过 `kv_connector_extra_config.UCM_CONFIG_FILE` 指定该文件，并将 vLLM 的 pipeline、prefill context 和 decode context 并行度都设为 1。`enable_dram_tail_eviction` 必须位于 YAML 根级，不放在 `ucm_connector_config` 内。

尾部元数据按共享域定容。若域内共有 `D` 个 DRAM 槽，则 shard 表容量为 `D`，关系节点表容量为 `D + cache_tail_max_batch_blocks × cache_tail_max_inflight_batches`。两项可在 `ucm_connector_config` 配置：

| 配置项 | 含义 | vLLM 默认值 |
| --- | --- | --- |
| `cache_tail_max_batch_blocks` | 单次 Load 或 Dump 的去重关系键上限。配置值需覆盖最长 Load，如果 Dump 会合批，也需覆盖合批后的峰值。 | 8192 和最长序列所需 Store 块数中较大者 |
| `cache_tail_max_inflight_batches` | 域内所有 rank 共用的 Load 和 Dump 在途批次上限，引用释放后归还名额。 | 16 和本地 rank 数两倍中较大者 |

启动日志会打印两项上限和实际分配字节数。元数据需求超过 256 MiB 时初始化失败。批次超过块数上限时返回 `NoSpace`。没有空闲批次名额时，提交会在 `timeout_ms` 期限内等待。

## 最小验证流程

1. **对照组**：用 `enable_dram_tail_eviction: false` 启动服务，记录模型、并行度、DRAM 容量和配置；先发送一批固定的长前缀请求，再重复相同请求。记录输出、日志、命中和内存指标。
2. **实验组**：停止对照组的所有进程，使用独立的空缓存目录和相同的模型、容量、并行度、请求顺序及生成参数，设置开关为 `true` 后重新启动并重放同一批请求。启动或任务报错应作为测试失败记录，不应视为自动回退到旧策略。
3. **命中验证**：确认重复请求确实经过外部 Store 加载，并检查 DRAM 命中指标有变化。如果请求直接命中了设备侧 KV Cache，不能用它证明 DRAM 命中；需要安排其他请求使目标前缀离开设备缓存，再次请求并确认发生外部加载。
4. **容量压力**：使用多个共享长前缀、各自带不同尾部的请求，再持续加入新前缀直到 DRAM 使用量接近容量并出现淘汰字节增量。重复访问早期前缀，记录命中率、淘汰量、错误和延迟，并与对照组比较。固定生成参数，对比缓存复用前后的输出，检查数据正确性。

命中率和淘汰字节只能证明加载或回收活动，不能单独证明具体叶子选择、跨 rank 的完整 block 回收或并发安全。需要验证这些性质时，应结合专门的集成测试或可定位到 block 的调试记录；对不同设备分别执行测试。

## 观察和失败处理

默认配置下可使用项目内置指标集，Prometheus 和 Grafana 的接入见[指标监控](../../user-guide/observability/metrics.md)。可导入 `examples/metrics/grafana_store.json`，重点观察：

| 指标 | 含义 |
| --- | --- |
| `ucm:cache_dram_hit_shards_total` / `ucm:cache_dram_load_shards_total` | 成功加载的 shard 中，来自 DRAM 的比例；分母为零时无命中率。 |
| `ucm:cache_dram_used_bytes` / `ucm:cache_dram_capacity_bytes` | DRAM 缓冲占用和容量。 |
| `ucm:cache_dram_evicted_bytes_total` | 被回收的 ready shard 字节累计量，不能作为完整 block 数量。 |
| `ucm:cache_dram_tail_metadata_used_bytes` / `ucm:cache_dram_tail_metadata_capacity_bytes` | 尾部元数据已用量和分配容量。 |
| `ucm:cache_dram_tail_metadata_gc_total` | 元数据记录 GC 累计量。 |

查看 worker 的 `cache_dram_stats` 日志：每 60 秒输出一次该 worker 的命中和加载 shard 聚合，窗口内没有成功加载时命中率为 `N/A`。`cache_dram_tail_metadata` 日志包含元数据使用量、容量、节点、shard、GC 和容量不足累计数。使用自定义 `metrics_config_path` 时，只有文件中定义的指标才会导出；先确认其中包含所需指标。

设备异步传输的同步失败若导致无法确认 DMA 已结束，worker 会终止以避免继续复用可能仍在使用的内存。发生进程异常退出后，停止并重启**整个共享 Cache 域**的相关进程，确保旧域不再被任何进程使用后再重新创建；不要只重启单个 worker 并继续复用异常域。保留失败前后的日志、配置和指标供分析。


## 在 Cache|Posix 比较 A/B/C/D

下面是对现有 vLLM 配置的增量示例。顶层打开 Prefix 关系传递，在已有的
`ucm_connector_config` 内指定策略和预算。部署时按同一提交重编 Cache 插件和
Pipeline Python 扩展，共享域中的 scheduler 和 worker 一起重启。

```yaml
enable_dram_tail_eviction: true
ucm_connectors:
  - ucm_connector_name: UcmPipelineStore
    ucm_connector_config:
      store_pipeline: Cache|Posix
      cache_leaf_policy: scope_d
      cache_session_entries: 65536
      cache_cross_decay_seconds: 1800
      cache_shared_threshold: 1
```

| 配置值 | 压力下的叶节点选择 |
| --- | --- |
| `leaf_lru`（A） | 按最近访问次序选择最旧的可释放叶节点 |
| `session_leaf_lru`（B） | 优先零引用，再选单 Session 和多 Session 引用 |
| `ended_private_tail`（C） | 在 B 的基础上，优先选择最后一个 Session 已结束的叶节点 |
| `scope_d`（D） | 给历史跨 Session 热点提供保护，再按层级和 LRU 选择 |
| `leaf_clock` | 使用已有的叶节点 Clock，也是仅打开尾部淘汰开关时的默认值 |

C 只使用当前引用和结束事件。D 在新的不同 Session 到达时将上次热度按
`exp(-间隔 / cache_cross_decay_seconds)` 衰减，第二次及以后的不同 Session 到达各加一。
热度达到 `cache_shared_threshold` 时进入共享保护层，达到其一半时进入普通层。
持续四个衰减周期未访问且热度低于保护阈值的无引用记录进入冷层。活动 Session
提供相对优先级，容量不足时其可释放叶节点也能被选中。

原生选择器每次最多考察 256 个节点，在这个窗口内按等级和 LRU 排序。
未找到候选时继续扫描，抢占失败的候选有短暂退避。新的四种策略要求一个 Ready
Block 的全部驻留 shard 都有成功的后端读写凭据。后端写入失败时，已经 Ready 的
DRAM 内容会保留，后续成功重写可使其恢复淘汰资格。空间不足会经已有超时路径返回。

### Serving 端的 Session 生命周期

通过 vLLM 服务提交多轮请求时，在每轮的 `kv_transfer_params` 中携带同一
`ucm_session_id`，最后一轮再传 `ucm_session_complete: true`。例如，使用
OpenAI 兼容客户端时，可给两轮请求分别传入以下 `extra_body`：

```python
first_turn = {"kv_transfer_params": {"ucm_session_id": "chat-42"}}
final_turn = {"kv_transfer_params": {
    "ucm_session_id": "chat-42", "ucm_session_complete": True,
}}
```

同一会话的请求需路由到同一个 scheduler。可并发提交前序请求，但须在它们进入
scheduler 后再提交最后一轮。最后一轮进入后停止接收该会话的新请求，等到已登记请求
全部结束、异步写出完成后释放活动引用。每轮普通请求结束时可以继续复用该会话。
新会话使用新的业务 ID。省略会话字段仍可使用缓存。

对于直接管理原生 token 的应用，在共享域所属的 scheduler 进程中，通过 `UCMConnector.open_session()` 获取一个
整数 token。业务应用为每个会话或 Agent 任务保存一个 token，其所有请求复用该值。
vLLM 请求将其放在 `kv_transfer_params["ucm_session_token"]` 中。业务确认 Session
结束后，在同一域调用 `complete_session(token)`。直接调用 `UcmPipelineStore`
的应用可用 `observe_session(token, store_block_ids)` 登记真实的 Store key。

```python
token = connector.open_session()
try:
    for prompt in prompts_from_one_session:
        submit_and_wait(prompt, kv_transfer_params={"ucm_session_token": token})
finally:
    connector.complete_session(token)
```

示例中的 `submit_and_wait` 代表业务已有的提交与等待函数。并发请求应在同一业务
Session 结束时统一调用 completion。重复完成幂等，旧 token 的迟到访问会被忽略。
token 作用域是当前运行中的 Cache 共享域，重启后重新分配。缺少 token 的请求按普通
无引用候选处理。每个域可容纳的同时活动 Session 数、历史 Block 数和活动
Session–Block 关联总数分别受 `cache_session_entries` 限制。活动关联占满时返回
NoSpace；保留历史已满时回收最早归零的记录。整块共享元数据受已有 256 MiB 上限约束。

### Logical Trace 与在线 Shadow

在 `ucm_connector_config` 中增加 `cache_policy_trace`，值为 rank 0 可写的新文件路径。
每个 Cache 域使用独立路径。可以使用 `leaf_clock` 作为实际策略并接入 Session 事件。
工作线程向共享环形缓冲区投递，rank 0 后台线程写盘。停止工作负载，等待所有任务完成，
再正常关闭 rank 0 以刷新尾记录。写入冲突或容量溢出会计入 dropped，回放在尾记录缺失
或 dropped 非零时报告失败。文件中包括域标识、单调时间、事件序号、实际 Store key、
Prefix 关系、分片大小和索引，以及任务到请求摘要和 Session 的映射。

在仓库根目录执行下面的命令。对于运行中的 Trace 增加 `--follow`，即可边采集边运行
四套独立的虚拟缓存。它们仅消费需求和生命周期事件，物理命中和淘汰只进入校准计数。

```shell
python benchmarks/scope_d_replay.py /tmp/ucm-scope.trace --capacity-bytes 1073741824 --victims
```

回放输出每种策略的命中率、模拟 SSD 读取字节、淘汰后重载、已结束私有驻留字节及容量等待。
Intra/Cross 命中率比较该 shard 前后两次有 Session 信息的读取，缺少样本时返回 null。
在线阶段输出临时统计，正常收尾后按任务和 rank 关联请求，重新计算最终报告。
该模型以 shard 计容量、以整个叶 Block 淘汰，首次读取外部已有的 key 时假设 SSD 可读。
理想化模型把一次成功的填充视为同步完成，在域总容量内搜索全部可释放叶节点。
原生执行还受 rank 配额、保留槽、并发 pin、扫描窗口和 I/O 延迟影响。模型的 SSD
读取字节适用于同一 Trace 的策略对比，真实后端读取量和 TTFT 需要在部署环境采集。

### 原生观测与验收

`connector.policy_snapshot()` 返回域级访问、完成、候选扫描、选中、回滚及提交计数，
也包含三档跨 Session 热度、当前驻留分类、每节点字节、元数据总分配和 Session 索引字节。
分类按每批 128 个节点读取，适用于采样。相邻快照中
`scope_d_selection_seconds_total / scope_d_selection_calls` 和
`scope_d_update_seconds_total / scope_d_update_calls` 各自的**增量之比**给出相关操作
的平均锁内处理时间。采样应在管理或实验路径执行。

在同一模型、并行度、容量和请求序列下分别测量 A/B/C/D。覆盖短 Session 的大量私有尾部、
零引用后重用的共享前缀、热点切换、长会话和 HBM 已过滤公共前缀五类负载。按真实的
Posix 读取量、重复请求的输出一致性和 P95/P99 TTFT 作最终比较。回退到现有叶节点
Clock 时设 `cache_leaf_policy: leaf_clock`；回退到默认 shard Clock 时同时关闭顶层
`enable_dram_tail_eviction` 并移除 Trace 配置。
