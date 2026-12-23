# UCM + SPLI 独立源码交付包

阅读顺序：本文件 → [编译与安装](README.spli.md) → [3379 实验](experiments/README.md)。

UCM 原版基线：`8e03c9d85fba6e803fae3824b89444c703066113`。本包保留完整 UCM 源码、CMake、CUDA/昇腾后端和必要的第三方源码，叠加当前 SPLI 实现。

## 包含内容

- UCM 全部源码和原有构建、文档、示例、测试；支持 Direct / LayerWise，以及单卡和单机 TP。
- `third_party/`：默认原生构建所需的四份第三方源码及其许可证。
- `experiments/data/3379/`：3379 请求索引、100 个会话 token 文件及校验信息。
- `experiments/run.py`：单组或八组运行入口，参数指定模型、并发、模式、策略、TP 和容量。
- `experiments/reference_results.json`：八组参考结果，仅含旧 DRAM token 命中率和旧 DRAM 完整请求命中率。
- `UCM_BASELINE`、`SOURCE_MANIFEST.sha256`：原版基线与交付文件完整性校验。
- `UCM_CORE_CHANGES.patch`：当前 `ucm/` 相对上述原版基线的源码差异。

## 最短使用步骤

在已配置好目标平台 torch/vLLM（昇腾另需 torch-npu/vllm-ascend）的环境中：

```bash
cd /path/to/ucm_spli_delivery
sha256sum -c SOURCE_MANIFEST.sha256
python -m pip install 'setuptools>=64' wheel 'cmake>=3.18'
python -m pip install -r requirements-spli.txt -r experiments/requirements.txt

# CUDA。昇腾按机器平台改为 ascend、ascend-a3 或 ascend-a5，见 README.spli.md。
export PLATFORM=cuda
export CMAKE_BUILD_PARALLEL_LEVEL=8
export CMAKE_ARGS='-DUCM_CACHE_CORE=v2 -DBUILD_SPLI_TESTS=ON'
python -m pip install --force-reinstall --no-build-isolation --no-deps .
python -I -m unittest discover -s experiments -p 'test_*.py' -v

CUDA_VISIBLE_DEVICES=0,1 python -I experiments/run.py \
  --model /path/to/GLM-5.2-FP8-14L --output /path/to/new-experiment \
  --tensor-parallel-size 2 --dram-gib 30 --hbm-gib 4 \
  --policy spli --mode direct --concurrency 1 \
  -- --dtype bfloat16 --kv-cache-dtype auto --linear-backend deep_gemm
```
