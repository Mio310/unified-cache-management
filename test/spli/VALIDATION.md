# SPLI 完整源码验证记录

交付版本：`1.0.0+spli.3`。原版基线：`8e03c9d85fba6e803fae3824b89444c703066113`。

## 已完成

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

模拟后端验证发现原版异步 H2D 数组重载保留调用方地址数组，在新增批量回读路径下会访问已失效的描述符。已改为提交时逐项捕获地址，加入阻塞后台执行后复用数组的确定性回归测试，并重新通过四组原生回读验证。

## 边界与未完成项

- 本机无 CANN/NPU，**未进行昇腾实际编译、ACL 运行或昇腾多卡推理**。平台配置测试使用临时占位 SDK 文件检查 CMake 分支，不编译这些文件，不代表 SDK ABI 或硬件兼容验证。
- 配置测试覆盖 `ascend`、`ascend-a3` 的默认 Cache2，以及 `ascend-a5` 的原版 cc 默认值和显式 Cache2；保留对应原生传输源码选择。
- 四卡及更多 TP、其他模型和推理运行时版本尚未实测。
- Tiny GQA 的额外 TP=2 LayerWise 验收因另一任务占用 GPU 导致启动时显存检查失败，未计为通过；使用空闲单卡完成了该验收入口的 LayerWise 验证。GLM 的 TP=2 LayerWise 已在此前成功完成。
- 以上是功能、构建和回归验证，不是性能基准，也未重新运行 3379/5W 数据集。

目标昇腾环境的编译、原生 NPU 搬运和多卡模型验收命令见根目录 `README.spli.md`。验收脚本输出逐模式 `report.json`、请求日志、服务日志和逐 rank settlement 日志。
