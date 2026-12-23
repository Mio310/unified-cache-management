# SPLI 完整源码验证记录

交付版本：`1.0.0+spli.3`。原版基线：`8e03c9d85fba6e803fae3824b89444c703066113`。

## 本地并发适配验证

本次修改保留在本地；并发只增加 SPLI 必需的请求状态、保护引用、统计和元数据接入。CUDA/Ascend/simu 原生传输、Cache2 共享布局、vLLM 调度器与 TP 通信组继续复用。

| 验证 | 结果 |
| --- | --- |
| CUDA 原生核心构建与 CTest | 4/4 通过，包括乱序 End、共享保护、Close，以及前序请求未结束而后续 500 轮已完成时的 Ghost/评分一致性 |
| simu CTest | 5/5 通过，包括共享分区、逐请求 I/O、同一请求抢占恢复不新增轮次 |
| Python 测试 | 29/29 通过（另含 23 个 subtest），包括原生延期信号、TP 容量回传、生成 token 不混入恢复时的 prompt、Indexer LayerWise hook |
| CUDA 单卡 max_num_seqs=1 回归 | Direct / LayerWise 均通过，保留串行实验配置 |
| CUDA 原生共享 MLA 字节回读 | 2 rank × 1/3 shard，逐字节比较通过，合计驻留 32/96 KiB；原生 audit 验证容量与 pin，无重复副本 |
| CUDA Tiny Llama GQA，TP=1，max_num_seqs=2 | Direct / LayerWise 各 9 请求，真实 batch 达到 2；两种模式均通过 |
| CUDA Tiny Llama GQA，TP=2，max_num_seqs=4 | Direct / LayerWise 各 15 请求，每个 rank 的真实 batch 均达到 4；两种模式均通过 |

低 HBM 抢占压力另使用 4 MiB 设备 KV、max_num_seqs=4、max_num_batched_tokens=256、256-token 输出及嵌套前缀：Direct / LayerWise 各 15 请求，实际 batch 均达到 4，分别观察到 7 / 4 次恢复，输出和逐请求结算均通过。恢复沿用原序号，prompt 事实不包含已经生成的 token。该数值只描述小模型功能压力测试，不代表生产吞吐。

另一个混合 prompt 的 256-token 输出测试出现全文不一致，没有计为通过。关闭 UCM 的原生 vLLM 对照也复现了其中一个 prompt 的长输出差异（即使启用 VLLM_BATCH_INVARIANT）；这说明随机小模型的长文本逐字相等不能单独作为缓存正确性的判据。上述原生字节回读、32-token 多会话推理及嵌套前缀压力用例分别提供数据路径、批次和恢复验证。

真实推理检查了共享前缀、DRAM/Posix 回读、不同 session 并发、同 session 排队、Close、缓存与重算的生成结果一致、逐请求 token 守恒、全部 End 后活动请求和待结算任务归零。测试模型是小型 GQA Llama；不能仅据小模型验证声称 GLM 或昇腾真机已经验收；GLM 后续实测见下方，昇腾仍未真机验证。

新参数复用 vLLM 的 `max_num_seqs` / `max_num_batched_tokens`；未指定时采用原生默认值。同 session 和受保护容量不足的请求使用原生 `(None, False)` 延期接口。请求异步预取仍关闭；失败/取消仍沿用 cache epoch 失效边界。具体语义及复现命令见 [并发说明](../../docs/spli-concurrency.md)。

历史 3379 对照结果均来自 max_num_seqs=1 的独立快照，该记录为当时状态；当前已补充下述八组实测。

## 共享缓存修复阶段记录（并发适配前）

该阶段恢复 UCM 原生缓存域、总 DRAM 预算、MLA 物理 key 及按块分工写入；SPLI 物理账本和淘汰改为适配原生 rank 分区。CUDA、昇腾和模拟传输实现已恢复基线；之前的通用 CUDA 批量搬运及配套模拟后端修改不再包含在当前代码中。

| 验证 | 结果 |
| --- | --- |
| 默认 CUDA / simu wheel 编译、安装 | 通过 |
| CUDA CTest | 3/3 通过 |
| simu CTest | 4/4 通过，新增共享分区、跨 rank 读取、容量压力淘汰、共享会话 Close 验证 |
| Python 既有测试 | 21/21 通过 |
| 新增 connector 配置回归 | 2/2 通过；MLA/GQA × TP=1/2/4，原生容量与缓存域配置一致，MLA 非零起点分工无遗漏或重复 |
| simu 单 rank 原生回读 | CLOCK/SPLI × 1/3 shard，4 组通过 |
| simu MLA 多进程原生回读 | 2/4 rank × 1/3 shard，4 组通过，包含 DRAM、Posix、请求来源统计和 Close |
| simu GQA 多进程原生回读 | 2 rank × 1/3 shard，2 组通过，保留 rank 独立物理 key |
| 修复后 CUDA 多卡回读、真实模型推理、3379 性能 | 此阶段尚未完成；后续共享缓存 Direct 3379 已完成，并发验证见上方 |

多进程测试使用编译后的原生 `UcmPipelineStore`、Cache2 共享内存及 Posix 后端，不以 mock 替代缓存数据路径。配置总容量 1 GiB；MLA 的 8 个物理块在 2/4 rank 下合计均为 32 KiB（1 shard）或 96 KiB（3 shard），没有按 rank 重复驻留。GQA 2 rank 对应两份不同 KV 分片，分别为 64/192 KiB。所有 rank 的请求来源回执一致，Close 后本地驻留和 pin 归零。

容量压力测试另用 32 个小槽，两个 rank 各 16 槽、各保留 2 槽：单请求使用 24 槽，超过任一分区单独的正常容量、但小于全域正常容量；验证能够写入，之后填满、淘汰、保留共享前缀并最终全部释放。

### 原生内容审查

- 恢复：共享缓存域与预算、MLA key/dump/metadata 聚合、原生 CUDA/Ascend/simu 传输、Cache2 CopyStream、Ascend CMake 默认路径和检查。
- 保留的 SPLI 接口改动：请求生命周期和 TP 边界同步、物理驻留/代际回执、分区内淘汰、异步 I/O 完成后再 End/Close、Indexer 先于 MLA 读取时的 LayerWise 等待 hook。它们用于请求语义和数据安全，不另建原生传输路径。
- 保留交付构建能力：本地 third_party 依赖、源码归档构建、显式选择 Cache2、传入 SDK/架构及构建并行参数。默认平台后端和 A5 的原版 cc 默认值保留；SPLI 选择 Cache2。
- 启动示例的 DRAM 改为固定总预算（默认 2 GiB），移除旧方案每 rank 至少 1 GiB 的限制。请求异步预取仍关闭；此阶段尚限制 `max_num_seqs=1`；上方并发适配已解除该限制，DP/PP 仍不支持。
- 各 rank 仍有策略实例：MLA 共享逻辑请求历史与总策略预算，物理驻留和候选淘汰只覆盖本地原生分区。不能据此保证与单卡相同的淘汰顺序或命中率，也不能沿用旧批量搬运版本的性能数字。

复现入口：`shared_cache_roundtrip.py --device cpu --ranks 2`（另测 `--ranks 4`、`--layout gqa`）、`gpu_roundtrip.py --device cpu`、`test_connector_configuration.py` 和根目录 README 的 CTest/Python 命令。CPU 测试需安装 simu wheel；CUDA/NPU 回读需对应 wheel 和空闲设备。未完成的硬件测试不能用模拟结果替代。

## 共享缓存修复前的历史验证

以下结果来自旧交付版本，保留作历史记录，**不代表当前共享缓存修复已通过真机验证**。

| 验证 | 结果 |
| --- | --- |
| 完整源码默认 CUDA 模块 wheel 构建、安装 | 通过；Python 3.12、GCC 13、CUDA 12.8 |
| 默认模拟后端 wheel 构建、安装 | 通过；独立 Python 环境 |
| CUDA CTest | 3/3：生命周期、LayerWise、评分/淘汰合并回归 |
| 模拟后端 CTest | 4/4：上述三项及异步地址数组生命周期回归 |
| Python 单元测试 | 21/21：请求元数据、Indexer hook、TP 协调和平台构建配置 |
| CUDA 原生 KV dump/load/Close | CLOCK/SPLI × 1/3 shard，共 4 组通过 |
| CPU 模拟原生 KV dump/load/Close | CLOCK/SPLI × 1/3 shard，共 4 组通过 |
| GLM-5.2-FP8-14L，MLA，CUDA TP=2，Direct | 每 rank 4 请求；DRAM 回读 1024 token，Posix 回读 1024 token，Close 后占用归零 |
| GLM-5.2-FP8-14L，MLA，CUDA TP=2，LayerWise | 同上，两 rank 均通过 |
| Tiny Llama GQA，CUDA TP=2，Direct | 可移植验收入口通过，含 `vllm_xargs.session_id` 兼容链路 |
| Tiny Llama GQA，CUDA TP=1，LayerWise | 可移植验收入口通过，含 `vllm_xargs.session_id` 兼容链路 |

CUDA 模型验证使用本机 vLLM 0.28.0 / torch 2.13.0。每次模型验证包含新会话、清除 HBM 前缀后的 DRAM 回读、Close、再次清除 HBM 后新会话的 Posix 回读及 Close；检查各 rank 的生成输出、请求结算和无遗留占用。未对请求 token 数跨 rank 求和。

当时模拟后端验证发现新增批量回读路径会使用已失效的地址数组，因此曾增加配套修复。本次撤回该批量路径后，也撤回配套模拟传输修改及专属测试；当前原生逐块路径已经重新通过上述回读验证。

## 硬件边界

- 本机无 CANN/NPU，**未进行昇腾实际编译、ACL 运行或昇腾多卡推理**。平台配置测试使用临时占位 SDK 文件检查 CMake 分支，不编译这些文件，不代表 SDK ABI 或硬件兼容验证。
- 配置测试覆盖 `ascend`、`ascend-a3` 的默认 Cache2，以及 `ascend-a5` 的原版 cc 默认值和显式 Cache2；保留对应原生传输源码选择。
- 四卡及更多 TP、其他模型和推理运行时版本尚未实测。
- 此前 Tiny GQA 的 TP=2 LayerWise 验收曾因 GPU 被占用而未完成；本次已在空闲双卡上通过并发 4 的验收。GLM 的 TP=2 LayerWise 曾在旧版本成功完成，本次 GLM 并发尚未验证。
- 以上是功能、构建和回归验证，不是性能基准，也未重新运行 3379/5W 数据集。

目标昇腾环境的编译、原生 NPU 搬运和多卡模型验收命令见根目录 `README.spli.md`。验收脚本输出逐模式 `report.json`、请求日志、服务日志和逐 rank settlement 日志。

## 当前交付版 3379 验证

NVIDIA L20X 双卡 TP=2、总 DRAM 30 GiB、每卡设备 KV 4 GiB、并发 1/4、Direct/LayerWise、SPLI/CLOCK 八组各 3379 请求全部成功，双 rank 校验通过。仅两个旧 DRAM 命中率及配置随包保存在 `experiments/`，不包含其他实验指标。
