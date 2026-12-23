# SPLI 多请求并发

`examples/spli/serve.py` 支持 `--max-num-seqs` 和 `--max-num-batched-tokens`，直接透传 vLLM 原生参数。不填写时采用当前 vLLM 的默认值；设置 `--max-num-seqs 1` 可复现串行引擎配置。客户端并发、引擎同时调度的 sequence 数、TP 卡数是三个独立参数。

## 请求与缓存链路

1. 客户端仍只提供请求、session_id 和可选 Close。请求 ID、prompt token、块哈希沿用 vLLM/UCM 原生信息。
2. scheduler 使用原生 `get_num_new_matched_tokens` 接口检查 SPLI 保护容量。同一 session 的后续请求或容量暂时不足的请求返回 `(None, False)`，由 vLLM 原生调度器延后处理，不修改 vLLM scheduler。
3. 可用槽数、每块 shard 数和共享 rank 数由 worker 原生 cache audit 经 `KVConnectorWorkerMetadata` 返回。首次收到这些信息之前只准入一个请求；之后按真实容量准入。准入预算保守地累加完整 prompt 路径，不预先扣除请求间共享前缀，以免过量保护导致无块可淘汰。
4. scheduler 的请求事实经 `UCMConnectorMetadata` 进入 worker。不同 session 可以同时 Begin；同一 session 保持一个活动请求。所有活动请求的物理保护取并集并维护引用计数，结束一个请求不会解除另一个请求的保护。
5. Direct 和 LayerWise 都沿用原生 store、布局、加载、保存、事件及 TP 分工。SPLI 将批量 dump 按请求归属提交，使原生任务回执能够归属于各自请求；LayerWise 还区分 shard。普通 UCM 仍批量提交。
6. End 仅等待本请求 I/O，允许 B 比 A 更早结束；Close 只关闭对应 session。新 Begin 前结算已有 dump，保证 TP 各 rank 的 DRAM 来源快照一致。这个 I/O 边界不要求等待所有活动请求结束。
7. vLLM 原生抢占后重新调度时，恢复相同 request ID 和 Begin 序号，清理已结算的上次尝试回执，重新统计本次加载；不产生新的算法轮次。TP 仍使用既有 CPU 通信组同步生命周期边界。

## 统计语义

- Begin 序号表示原生调度接入顺序，completed_requests 表示实际成功结束数；并发时二者不必相等。
- WRD 时间线按 Begin 推进，同 session 串行保证轮次顺序；成功 End 才发布该请求的样本。
- Ghost 只读取连续完成的 Begin 前缀。乱序结束事件及 Close 先缓冲，前面的请求成功结束后再有序发布。
- I/O 任务、DRAM/Posix token 来源及历史前缀命中均按请求结算，不用全局计数差推断。TP token 不跨 rank 求和。
- 开启 `cache_run_summary` 时，`batch.request_ids` 来自 vLLM 的实际 `num_scheduled_tokens`，包含纯解码请求，仅在 batch 请求数达到新峰值时写日志；`audit.max_active_requests` 则记录策略同时活动请求数。两项含义不同。

## 配置示例

在已安装目标平台 UCM wheel 和匹配 vLLM 的环境中执行，路径替换为本机位置：

```bash
# CUDA：双卡 TP，最多同时调度 4 个请求，单步 token 预算 4096。
CUDA_VISIBLE_DEVICES=0,1 python -I examples/spli/serve.py \
  --model /path/to/model --cache-dir /path/to/new-cache \
  --tensor-parallel-size 2 --max-num-seqs 4 \
  --max-num-batched-tokens 4096 --dram-gib 30
```

加 `--layerwise` 切换逐层模式。昇腾使用 `ASCEND_RT_VISIBLE_DEVICES` 和目标后端支持的物理块大小，例如 `--block-size 128`；昇腾并发尚需在目标 NPU 环境验收。未指定的并发/token 预算由 vLLM 决定，无强制并发 1。需要重现旧实验时显式设置 `--max-num-seqs 1` 及原来的其他预算。

HBM、DRAM 与模型上下文要足以支持目标负载；单条完整受保护路径超过 DRAM 预算时会报错，不会无限排队。同 session 的请求必须保持已提交 prompt 前缀不变或向后扩展。Close 后再次使用该 session ID 会开启新的生命周期。

请求异步预取继续关闭。DP、PP、跨节点 TP、上下文并行和 KV 压缩仍不在 SPLI 支持范围。取消或 I/O 失败仍使当前策略 epoch 失效，需要重建服务；本次并发适配不承诺失败请求的独立恢复。

## 验收

在新服务实例上启用测试用 `VLLM_SERVER_DEV_MODE=1`，保留上述并发参数。另一个终端执行：

```bash
python -I test/spli/concurrent_requests.py \
  --base-url http://127.0.0.1:8000 --cache-dir /path/to/new-cache \
  --concurrency 4 --tensor-parallel-size 2
```

验收包含不同 session 同时发送、共享前缀、DRAM/Posix 回读、Close、同 session 同时提交后排队、输出一致性、逐 rank token 守恒和无遗留保护/I/O。必须观察到实际多请求 batch 才算通过。测试客户端需要读取服务的 settlement 文件；使用全新缓存目录，避免混入旧记录。

C++ `spli_concurrency` / `spli_shared_cache` 另外覆盖乱序 End、引用计数、缓冲 Ghost、每请求回执及恢复同一观察序号。Python 测试覆盖容量准入、原生延期信号、单 rank 容量回传及抢占 metadata。硬件验证结果见 [验证记录](../test/spli/VALIDATION.md)。历史 3379 命中率均来自 `max_num_seqs=1` 的独立快照，不能当作多并发性能结果。

低 HBM 抢占验收可给客户端增加 `--nested-prompts --max-tokens 256 --require-preemption`，并按模型调低服务的 `--kv-cache-mib`、配置原生 `--max-num-batched-tokens`；`--require-preemption` 要求实际出现恢复事件，不能以未触发抢占的成功运行代替。小型 GQA Llama 的已测组合是 4 MiB KV、4 并发、单步 256 token。生产模型应按实际 KV 大小选择预算，不能直接沿用 4 MiB。
