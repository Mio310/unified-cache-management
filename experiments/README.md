# 3379 实验：仅输出两个旧 DRAM 命中率

先按根目录 `README.spli.md` 编译安装本包，并安装：

```bash
python -m pip install -r experiments/requirements.txt
```

## 数据及模型

`data/3379/` 包含 3379 条请求、100 个会话、100 个 Close、294,912,444 个输入 token；最长输入 121939 token。100 个 `.u32` 文件为小端 uint32 token 数组，各请求按索引长度截取所在会话的前缀。保持原始请求顺序和会话依赖，每请求生成 1 token，不将生成结果拼入后续 prompt。

这些是已经分词的数据。目标模型必须使用相同词表；脚本校验 `tokenizer.json` 与数据校验信息一致，并校验全部 token 文件和请求索引。直接发送 token ID，不重新应用 chat template。不得直接换为不同 tokenizer 的模型。参考模型为 GLM-5.2-FP8-14L；模型权重需使用者自行准备。不同模型层数、KV 布局、物理块或运行时版本可能改变命中率，即便 tokenizer 相同也不代表可直接对照参考结果。

默认数据路径相对脚本文件定位，工作目录可任意改变。`--dataset` 可显式指定包含相同格式及校验信息的数据目录。

## 单组运行

下列命令在包根目录执行，替换模型和输出路径。输出目录必须不存在，确保每组都以全新缓存开始。

```bash
# 只检查数据、tokenizer 和已安装 UCM，不启动服务、不占用设备。
python -I experiments/run.py --model /path/to/model \
  --output /path/to/new-run --check-only

# CUDA 双卡，SPLI / Direct / 单发 1。
CUDA_VISIBLE_DEVICES=0,1 python -I experiments/run.py \
  --model /path/to/GLM-5.2-FP8-14L --output /path/to/new-run \
  --tensor-parallel-size 2 --dram-gib 30 --hbm-gib 4 --disk-gib 135 \
  --policy spli --mode direct --concurrency 1 \
  -- --dtype bfloat16 --kv-cache-dtype auto --linear-backend deep_gemm
```

- `--policy spli|clock` 选择策略；`--mode direct|layerwise` 选择 connector 模式。
- `--concurrency` 同时设置客户端在途请求上限与 vLLM 原生 `max_num_seqs`，可设 1、4 或其他正整数；实际 batch 由原生 scheduler 和可用容量决定。
- `--tensor-parallel-size` 可设 1、2、4 等，设备由 `CUDA_VISIBLE_DEVICES` 或 `ASCEND_RT_VISIBLE_DEVICES` 选择；脚本不自动抢占其他服务。
- `--dram-gib` 为所有 TP rank 的总主机 DRAM 预算；`--hbm-gib` 为每卡设备 KV 预算，不含模型权重、工作区；`--disk-gib` 为 Posix 容量预算。
- 默认 `--block-size 64`、`--max-num-batched-tokens 8192`、`--max-model-len 200000`，均可设置；物理块大小必须整除 256。
- 请求异步预取关闭，启用 eager、原生前缀缓存与分块 prefill。正式请求前进行不写外部缓存的模型预热并清空 HBM 前缀缓存。
- `--` 后可传递额外原生 vLLM 参数；模型、TP、缓存和并发等由上述入口参数统一设置。
- `--request-limit 64` 仅用于短验收，会标记为非完整数据集；不能作为完整 3379 的实验结果。

昇腾例子（先在目标机器加载 CANN 环境并按对应平台编译 Cache2）：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 python -I experiments/run.py \
  --model /path/to/compatible-ascend-model --output /path/to/new-npu-run \
  --tensor-parallel-size 2 --dram-gib 30 --hbm-gib 4 \
  --block-size 128 --policy spli --mode layerwise --concurrency 4
```

这里不传 CUDA 专用的 `--linear-backend deep_gemm`。模型的量化格式、长上下文和块大小必须受所用 Ascend/vLLM 组合支持，并满足上述相同词表约束。本包没有 NPU 真机实测结果，目标机器应先运行 `test/spli` 验收和短请求前缀。换物理块大小后不应将结果直接等同于随包的 64-token 参考设置。

## 运行

```bash
CUDA_VISIBLE_DEVICES=0,1 python -I experiments/run.py \
  --model /path/to/GLM-5.2-FP8-14L --output /path/to/new-matrix \
  --tensor-parallel-size 2 --dram-gib 30 --hbm-gib 4 --disk-gib 135 \
  --matrix -- --dtype bfloat16 --kv-cache-dtype auto --linear-backend deep_gemm
```

依次运行并发 4 的 Direct/SPLI、Direct/CLOCK、LayerWise/SPLI、LayerWise/CLOCK，再以并发 1 重复，每组一轮。每组启动独立服务、使用全新缓存；成功后关闭该服务并删除自己生成的 Posix KV 文件，保留结果和诊断日志。`--keep-cache` 可保留这些 KV 文件。任一组失败即停止，不把失败或不完整请求汇总成成功命中率；已完成结果保留。

## 输出与统计定义

控制台每组输出一个对象，含组名与以下两个指标；每组的 `result.json` 仅有这两个键，根目录 `results.json` 汇总各组。

| 输出字段 | 名称 | 定义 |
| --- | --- | --- |
| `dram_token_hit_rate` | 旧 DRAM token 命中率 | 所有请求的 `R` 之和 / 所有请求的 `T` 之和 |
| `dram_full_request_hit_rate` | 旧 DRAM 完整请求命中率 | 满足 `T>0` 且 `R=T` 的请求数 / 全部成功请求数 |

`T` 为历史目标长度：会话首请求取 `floor(prompt_tokens/256)*256`；同会话后续请求取上一轮成功提交的完整逻辑块长度。本轮新增 prompt 不进入后续请求的历史目标。首请求纳入分母，冷缓存时计为未命中。

`R` 为本次请求第一次 Begin 前，DRAM 从历史开头起连续 Ready 的完整逻辑块前缀长度，上限为 `T`。中间缺块即截断；它不是本次实际从 DRAM 搬运的 token 数。抢占恢复仍按同一个请求统计，并保留首次 Begin 的驻留快照。总历史目标为零时 token 指标为 `null`，零历史请求不算完整命中。

统计直接读取 UCM 原生 worker 输出的历史字段。验证各 rank 都完成了同一组请求且逐请求 `T/R` 一致，只计算一份逻辑请求，不将 TP rank 的 token 数相加。缺少结算、请求失败、会话乱序、rank 不一致或待处理 I/O 未归零都会拒绝输出结果。

`configuration.json` 保存配置；`requests.jsonl` 仅记录请求 ID 与成功状态；`server.log` 和 `settlement.tp*.jsonl`（单卡为 `settlement.jsonl`）是原生日志，供排错和重算。
