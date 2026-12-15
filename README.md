# UCM SPLI 独立源码包

本包可以放到任意目录编译、安装和测试，不依赖原工程、实验脚本、数据集或预编译 `.so`。提供 CUDA 上的 Cache/Posix、SPLI 与 CLOCK、vLLM Direct 和 LayerWise；不是包含全部后端的原版 UCM 发行包。多卡、Ascend、压缩及其他后端不在本包验证范围内。

## 1. 包含什么

- `ucm/`：Python/C++/CUDA 源码及模块 CMake。
- 根 `CMakeLists.txt`、`cmake/`：独立原生构建入口。
- `setup.py`、`pyproject.toml`、`MANIFEST.in`、`version.ini`、`ucm_patch.pth`：Python wheel 构建和安装。
- `third_party/`：fmt、spdlog、pybind11、zlib 的固定版本源码归档，包含上游许可证并校验 SHA256；C++ 构建不需要联网下载依赖。
- `test/`：原生算法、请求 metadata、Indexer 等待顺序和真实 GPU KV 往返测试。
- `examples/`：参数化 vLLM 服务与 HTTP 请求示例。
- `SOURCE.json`：原始 UCM 和 SPLI 代码的来源提交；`VALIDATION.md`：本包的实际验证结果。

## 2. 环境与安装

已验证环境为 Linux x86_64、Python 3.12、GCC 13、CUDA toolkit 12.8、vLLM 0.28.0、torch 2.13.0。需要 NVIDIA 驱动、CUDA toolkit（包含 nvcc）、C/C++ 编译器、Python 开发头文件。GPU 测试需要 CUDA GPU 和至少约 2 GiB 可用主机内存；模型推理的显存需求由模型决定。Python 依赖通过 pip 安装，离线机器须自行准备对应 wheel；模型权重和 CUDA 不随包附带。

解压后在包根目录操作，使用独立 Python 环境，避免与其他 UCM 安装混用：

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-build.txt -r requirements-test.txt
export CUDA_HOME=/usr/local/cuda   # 改成接收方本机 CUDA toolkit 目录
export CMAKE_BUILD_PARALLEL_LEVEL=4
python -m pip wheel . --no-build-isolation --no-deps --wheel-dir dist
python -m pip install --no-deps dist/uc_manager-*.whl
python -I -c 'import ucm; print(ucm.__file__)'
```

最后一条应指向环境的 `site-packages/ucm/`。默认生成 GPU 架构 75、80、86、89、90 的代码。需要调整时，在构建前设置例如 `CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=89"`；实际架构必须与对方 GPU 和 toolkit 相容。

根 CMake 可单独使用，不依赖 Python 安装脚本：

```sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCUDA_ROOT="$CUDA_HOME" -DPython_EXECUTABLE="$(command -v python)"
cmake --build build/native --parallel 4
ctest --test-dir build/native --output-on-failure
```

`cmake --install build/native --prefix /your/install/prefix --component ucm` 可安装原生库和 Python 源码到指定前缀。用于 vLLM 时优先安装上述 wheel，确保 `ucm_patch.pth` 被 Python 正常加载。

## 3. 不需要模型和数据集的测试

完成 wheel 安装后执行：

```sh
python -I -m unittest discover -s test -p 'test_*.py' -v
CUDA_VISIBLE_DEVICES=0 UCM_CUDA_BATCH_H2D=1 python -I test/gpu_roundtrip.py
```

Python 测试检查请求信息到调度 metadata 的传递、生命周期输入和 Indexer 加载等待顺序。GPU 测试直接调用安装后的 UCM 原生库，分别验证 CLOCK/SPLI、单分片/三层分片的 Dump→Load 字节一致性、任务结算和 Close。多分片原生测试不等同于完整模型的 LayerWise 推理。GPU 不可用时 GPU 测试明确失败，不会静默跳过。

`ctest` 中的三项原生测试无需加载模型或使用 GPU，但本项目配置阶段仍需安装 CUDA toolkit。Release 构建也会保留这些测试的断言。

命令中的 `-I` 避免当前源码目录遮蔽已安装包；不要手工把原工程路径加入 `PYTHONPATH`，也不要使用 `python -O` 跳过测试断言。

## 4. 使用自己的模型做 Direct / LayerWise 测试

先启动单卡服务，模型和缓存目录都由接收方指定。每次独立测试使用新的缓存目录。

```sh
CUDA_VISIBLE_DEVICES=0 python -I examples/serve.py \
  --model /your/model --cache-dir /your/cache/direct --port 8000
```

另一个终端使用同一 Python 环境发送测试请求：

```sh
python -I examples/request_smoke.py --base-url http://127.0.0.1:8000
```

停止前一服务后，增加 `--layerwise` 验证逐层模式：

```sh
CUDA_VISIBLE_DEVICES=0 python -I examples/serve.py \
  --model /your/model --cache-dir /your/cache/layerwise --port 8000 --layerwise
python -I examples/request_smoke.py --base-url http://127.0.0.1:8000
```

服务默认 Direct、单 GPU、`max_num_seqs=1`、eager 模式、64-token 原生块和 256-token SPLI 逻辑块；启用必要的 UCM vLLM 补丁。默认 GPU KV 512 MiB、DRAM 2 GiB、磁盘容量配置 2 GiB，可用 `--kv-cache-mib`、`--dram-gib`、`--disk-gib` 调整；大 KV 模型可能需要增加预算或降低 `--max-model-len`。示例使用 buffered Posix I/O，不要求文件系统支持 O_DIRECT；小容量烟测通过原生 `data_dir_shard_bytes=1` 减少磁盘目录分片，保留 GC。容量过小时原生校验会给出最低配置要求。

请求级异步加载和 Posix hotness 均关闭。LayerWise 保留 UCM 原生下一层加载与当前层计算的流水线。GLM Shared Indexer 在读取 KV 前等待对应层就绪。

请求示例依次发送首次请求、相同 prompt 和显式 Close；使用 vLLM 原生 `session_id`，仅在关闭时发送 `vllm_xargs.close_event=1`。实际 prompt、请求 ID、块布局由引擎提供，轮次等由原生生命周期推导。`settlement.jsonl` 位于所选缓存目录，可用于检查请求结算。样例不是性能基准，也不保证任意模型都支持当前 Connector；已验证模型见 `VALIDATION.md`。

## 5. 来源

原始 UCM 提交：`8e03c9d85fba6e803fae3824b89444c703066113`。
