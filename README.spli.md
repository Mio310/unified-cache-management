# UCM + SPLI 完整源码交付

本目录以 UCM 原版 commit `8e03c9d85fba6e803fae3824b89444c703066113` 为基线，在完整源码上叠加 SPLI；保留原版的构建系统、昇腾/CUDA 等后端、其他集成、文档和测试。包版本为 `1.0.0+spli.3`。

默认构建所需的四份 C++ 依赖源码放在 `third_party/`，无需原开发目录、原虚拟环境或外部依赖源码缓存。编译器、Python 依赖和所选硬件平台的 SDK 仍需由目标环境提供。

## 基线与改动范围

相对上述 UCM 基线，交付内容新增 SPLI 算法及其单机 TP 接入，并补充构建配置和验收入口。使用 Git 源码检出时，可查看相对基线的全部修改：

```bash
git diff 8e03c9d85fba6e803fae3824b89444c703066113 --stat
git diff 8e03c9d85fba6e803fae3824b89444c703066113 -- ucm
```

主要修改位置：

| 位置 | 内容 |
| --- | --- |
| `ucm/shared/spli/` | 算法、请求生命周期、评分、淘汰及 ghost 历史 |
| `ucm/store/cache/v2/` | 原生 Cache2 请求控制、分层 I/O 回执、占用和释放 |
| `ucm/store/pipeline/`、`ucm/store/detail/` | 控制接口、Python 绑定及任务元数据 |
| `ucm/integration/vllm/` | 请求→scheduler metadata→worker、Direct/LayerWise、TP 一致性 |
| CMake、`setup.py`、`third_party/` | 保留原版后端选择，补充本地依赖、Cache2 显式选择和构建参数透传 |
| `examples/spli/`、`test/spli/` | 服务启动、请求示例、原生和多卡验收 |

CUDA、昇腾和模拟传输实现均沿用上述 UCM 基线，已撤回之前添加的通用 CUDA 批量搬运及其模拟后端配套修改。TP 协调使用 vLLM 已创建的 TP CPU 通信组，不另建 CUDA 专用通信路径。Cache2 中新增的策略接入负责请求保护、驻留回执、淘汰和安全释放；默认策略仍为原生 CLOCK。

## 支持范围与验证边界

SPLI 支持 Direct 和 LayerWise 两种模式，支持单卡与单机张量并行（同一个模型分到多张卡）。`--tensor-parallel-size` 默认为 1，可设为 2、4 等满足模型、内存和运行时要求的值，代码没有双卡上限。支持多个不同 session 并发；不支持 SPLI 的 PP、DP、跨节点 TP、上下文并行和 KV 压缩组合。

启动入口提供 `--max-num-seqs` 和 `--max-num-batched-tokens`，直接透传 vLLM 原生参数；不填写时采用 vLLM 默认值，不强制并发为 1。SPLI 按请求维护生命周期、保护引用与 I/O 结算；同一 session 的多轮请求按序执行，保护容量不足时通过原生 scheduler 接口延期。配置及统计语义见 [多请求并发说明](docs/spli-concurrency.md)。复现既有串行实验时显式设置 `--max-num-seqs 1`。

请求异步预取默认关闭（`use_request_async_load=False`）；LayerWise 使用 UCM 原生逐层加载和等待接口。

MLA 恢复 UCM 原生共享缓存域、相同物理 key 和按块分工写入：各 rank 管理一个物理分区，但同一份 KV 在主机 DRAM 中只保存一份，各 rank 可读共享数据。`cache_buffer_capacity_gb=30`、TP=2 表示总计约 30 GiB 的共享容量，两个约 15 GiB 的分区各存不同块；扣除对齐和保留槽后可用，不再因完整副本重复而只容纳约 15 GiB 的唯一 KV。GQA 继续使用原生各 rank 独立 key 的 KV 分片。

SPLI 在各 rank 同步请求和会话历史，以 MLA 总共享容量计算策略；物理驻留账本、候选淘汰和释放只操作本 rank 拥有的原生分区。这里没有新增跨进程中央策略服务，分区和执行时序仍可能让 TP=1、TP=2 的淘汰次序及命中率不同。

| 项目 | 本交付版本的验证状态 |
| --- | --- |
| CUDA 全量默认模块编译、安装 | 已通过，Python 3.12 / CUDA 12.8 / GCC 13 |
| SPLI C++ 与 Python 测试 | 已通过；具体结果见 `test/spli/VALIDATION.md` |
| CUDA 多请求并发，Tiny Llama GQA | TP=1 / max_num_seqs=2、TP=2 / max_num_seqs=4，Direct/LayerWise 均通过；实际 batch 分别达到 2/4 |
| CUDA GLM MLA | 共享缓存修复后已完成 TP=2 Direct 的 3379 串行实验；本版本已完成 TP=2、并发 1/4、Direct/LayerWise、SPLI/CLOCK 八组 3379 实验，全部请求成功 |
| CPU 模拟后端 | 5 项 CTest、单 rank CLOCK/SPLI 回读、MLA 2/4 rank 及 GQA 2 rank 进程间回读通过，不代表 NPU 验证 |
| 昇腾 `ascend` / `ascend-a3` / `ascend-a5` | 已保留原生实现并检查构建分支；未在 CANN/NPU 环境编译和推理 |
| 四卡及更多 TP | 参数和 rank 逻辑支持，尚未实机验收 |

本机 CUDA 验证使用 vLLM 0.28.0；这只证明已测试模型和配置可用。原版 `version.ini` 的发布矩阵仍为 vLLM 0.30/0.31、vllm-ascend 0.30，不能将本机结果扩展为任意版本兼容保证。昇腾应使用原版 UCM 支持的、彼此匹配的 CANN、torch-npu、vLLM 和 vllm-ascend 环境，再运行下列验收。不同平台需分别编译 wheel。

## 编译与安装

在本目录执行。先准备目标平台可用的推理环境，以及 C/C++17 编译器、CMake >= 3.18、Python >= 3.10。不要在已有昇腾环境中安装 CUDA 版 torch/vLLM。

```bash
python -m pip install 'setuptools>=64' wheel 'cmake>=3.18'
python -m pip install -r requirements-spli.txt
```

`requirements-spli.txt` 只列通用 Python 依赖，torch/vLLM/torch-npu/vllm-ascend 由目标平台环境提供。离线环境需预先安装这些依赖。

选择一个平台构建：

| `PLATFORM` | 原版传输分支 | `UCM_CACHE_CORE=auto` |
| --- | --- | --- |
| `cuda` | CUDA | Cache2 |
| `ascend` | 原版 ACL + I/O aggregation | Cache2 |
| `ascend-a3` | 原版 ACL + SDMA direct | Cache2 |
| `ascend-a5` | 原版 ACL stream | cc |
| `simu` | CPU 模拟传输 | Cache2 |

A5 的原版默认值仍为 cc。**启用 SPLI 时必须选 Cache2**；下方构建命令对所有平台显式设置 `-DUCM_CACHE_CORE=v2`。误装 cc 版本会在 SPLI connector 初始化时给出重编译提示。Cache2 在 A5 的实际 SDK/设备组合仍待真机验证。

CUDA 示例：

```bash
export PLATFORM=cuda
export CMAKE_BUILD_PARALLEL_LEVEL=8
export CMAKE_ARGS='-DUCM_CACHE_CORE=v2 -DBUILD_SPLI_TESTS=ON'
# 非默认 CUDA 路径或目标架构可追加 -DCUDA_ROOT=...、-DCMAKE_CUDA_ARCHITECTURES=...
python -m pip install --force-reinstall --no-build-isolation --no-deps .
```

昇腾示例（按原版 UCM 平台分类选择 `ascend`、`ascend-a3` 或 `ascend-a5`）：

```bash
# 先加载该机器 CANN 的 set_env.sh，并激活对应 Python 环境。
export PLATFORM=ascend-a3
export ASCEND_ROOT=/usr/local/Ascend/ascend-toolkit/latest
export CMAKE_BUILD_PARALLEL_LEVEL=8
export CMAKE_ARGS='-DUCM_CACHE_CORE=v2 -DBUILD_SPLI_TESTS=ON'
python -m pip install --force-reinstall --no-build-isolation --no-deps .
```

`ASCEND_ROOT` 可改为实际 SDK 路径；`setup.py` 默认按主机 CPU 架构选择子目录，可通过 `CMAKE_ARGS` 追加 `-DASCEND_ARCH_DIR=/实际路径` 覆盖。直接使用 CMake 时沿用原版目录默认值。原版 register-pin 选项要求 CANN >= 8.5；若所选原版平台配置要求关闭该优化，可追加 `-DASCEND_SUPPORTS_REGISTER_PIN=OFF`，其他 SDK 能力要求仍以原版实现为准。

默认构建保留 UCM 原版默认模块；稀疏算子、ASU、MindIE 等可选模块继续使用原版开关及额外依赖。`BUILD_SPLI_TESTS` 仅启用 SPLI C++ 测试；`BUILD_UNIT_TESTS` 是原版完整单元测试集，可能另需 GoogleTest 等依赖。`UCM_USE_BUNDLED_DEPS=OFF` 可恢复原版依赖获取方式。切换硬件平台时使用独立源码解压目录或独立构建目录，避免沿用另一平台的 CMake 缓存。

## 单卡、双卡和四卡启动

同一个启动入口支持两种后端；设备选择使用各后端原生环境变量。将模型路径、缓存路径换成目标机器上的实际位置。

```bash
# CUDA 双卡，Direct
CUDA_VISIBLE_DEVICES=0,1 python -I examples/spli/serve.py \
  --model /path/to/model --cache-dir /path/to/new-cache \
  --tensor-parallel-size 2 --max-num-seqs 4 --max-num-batched-tokens 4096

# 昇腾双卡，LayerWise
ASCEND_RT_VISIBLE_DEVICES=0,1 python -I examples/spli/serve.py \
  --model /path/to/model --cache-dir /path/to/new-cache \
  --tensor-parallel-size 2 --block-size 128 --layerwise \
  --max-num-seqs 4 --max-num-batched-tokens 4096
```

四卡改为设备 `0,1,2,3` 和 `--tensor-parallel-size 4`；单卡设为 1。去掉 `--layerwise` 使用 Direct。示例默认 eager 模式、64-token 物理块、256-token SPLI 逻辑块、512 MiB/rank 的设备 KV 缓存；可用 `--block-size 128` 配置原版 UCM 示例常用的块大小；物理块大小必须整除 256，模型和后端必须支持所选设置。`--dram-gib` 是所有 TP rank 的总 DRAM 预算，默认总计 2 GiB，不随 TP 自动增加，也不再要求每 rank 至少 1 GiB。实际预算须容纳受保护的请求路径及保留槽。不同服务实例应使用独立缓存目录。

发送请求：

```bash
python -I examples/spli/request_smoke.py --base-url http://127.0.0.1:8000
```

请求中的 `session_id` 是会话标识，`vllm_xargs.close_event` 可选、默认 false。示例根据服务 OpenAPI 自动选择原生 `session_id` 或 `vllm_xargs.session_id`；也可用 `--session-field native|extra-args` 指定。两处同时提供不同 session_id 会报错。

请求链路为：客户端请求 → vLLM `Request` / `sampling_params.extra_args` → scheduler 的 `UCMConnectorMetadata` → worker 的 `WorkerBridge` → 原生 Cache2/SPLI。`request_id` 使用引擎标识；prompt token 与长度由引擎实际请求读取；物理块路径来自 UCM 原生哈希和布局；轮次、生命周期、长度变化及评分状态由算法计算。客户端不通过 KV transfer 配置填写派生算法状态。

## 验收

以下测试使用已安装的 UCM；`-I` 避免误加载当前目录里的未安装 Python 包。

```bash
python -I -m unittest discover -s test/spli -p 'test_*.py' -v
```

C++ 测试可独立在模拟后端构建，无需 CUDA/CANN：

```bash
cmake -S . -B build-spli-check -DRUNTIME_ENVIRONMENT=simu \
  -DUCM_CACHE_CORE=v2 -DBUILD_SPLI_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-spli-check --parallel 8
ctest --test-dir build-spli-check --output-on-failure
```

原生 KV 搬运及 Close 验证：

```bash
# 必须与已安装 wheel 的构建平台匹配。
CUDA_VISIBLE_DEVICES=0 python -I test/spli/gpu_roundtrip.py --device cuda
ASCEND_RT_VISIBLE_DEVICES=0 python -I test/spli/gpu_roundtrip.py --device npu
# PLATFORM=simu 构建使用 --device cpu。
```

共享容量、跨进程回读和请求来源统计回归（包括单 shard 和逐层多 shard）：

```bash
# 已安装 PLATFORM=simu wheel 时，无需 GPU。
python -I test/spli/shared_cache_roundtrip.py --device cpu --ranks 2
python -I test/spli/shared_cache_roundtrip.py --device cpu --ranks 4
python -I test/spli/shared_cache_roundtrip.py --device cpu --ranks 2 --layout gqa
# CUDA/NPU wheel 分别使用 --device cuda / npu，并选择足够数量的空闲设备。
```

真实模型多卡验收（默认依次测试 Direct 和 LayerWise）：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 python -I test/spli/inference_smoke.py \
  --model /path/to/model --output /path/to/new-validation-dir \
  --tensor-parallel-size 2 --block-size 128
```

CUDA 使用 `CUDA_VISIBLE_DEVICES`。输出目录必须不存在。验收脚本只对其启动的本地服务启用 vLLM 开发模式以重置 HBM 前缀缓存，检查每个 rank 的 DRAM 回读、Posix 回读、生成结果一致性、Close 和剩余占用，并保存 `report.json`、服务日志和 settlement 日志。它会关闭自己启动的服务。可用 `--modes direct` 单独检查一种模式；TP=4 使用相同入口。

`settlement.tpN.jsonl` 是每个 rank 的独立结果。各 rank 的 token 命中数不能相加当作用户请求命中数。此测试是功能验收，不是吞吐或延迟基准。

审计中的 `capacity_bytes`、`ready_resident_bytes` 是本 rank 物理分区的容量和驻留量，可跨 rank 求和；`policy_capacity_bytes` 是策略使用的容量，MLA 共享模式下为总容量，不能再求和。`cache_rank`、`cache_rank_count`、`shared_cache` 用于核对实际缓存域。共享 MLA 请求的 SPLI 来源统计以所有 rank 开始 I/O 前的 Ready 快照为准，防止某 rank 刚从 Posix 加载的数据被另一个 rank 误记成请求开始前的 DRAM 命中；原生传输指标仍反映实际 I/O，二者统计口径不同。

## 随包实验

[3379 实验入口及两个旧 DRAM 指标](experiments/README.md)，支持可配置容量、TP、并发和八组矩阵。交付完整性校验及使用入口见 [README.delivery.md](README.delivery.md)。
