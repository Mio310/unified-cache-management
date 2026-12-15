"""Start a single-GPU vLLM server using the installed UCM SPLI package."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model directory or model ID")
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--layerwise", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dram-gib", type=int, default=2)
    parser.add_argument("--disk-gib", type=int, default=2)
    parser.add_argument("--kv-cache-mib", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args()
    if min(args.dram_gib, args.disk_gib, args.kv_cache_mib, args.max_model_len) <= 0:
        parser.error("Cache budgets and max-model-len must be positive")
    cache = args.cache_dir.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    config = dict(use_layerwise=args.layerwise, use_request_async_load=False,
                  cache_eviction_policy="spli", spli_logical_block_tokens=256,
                  cache_request_control=True, enable_metrics=False,
                  cache_run_summary=str(cache / "settlement.jsonl"),
                  ucm_connectors=[dict(ucm_connector_name="UcmPipelineStore",
                      ucm_connector_config=dict(store_pipeline="Cache|Posix",
                          storage_backends=str(cache), cache_buffer_capacity_gb=args.dram_gib,
                          cache_load_exclusive_buffer_number=16, posix_capacity_gb=args.disk_gib,
                          posix_io_engine="psync", io_direct=False,
                          posix_data_trans_concurrency=2, data_dir_shard_bytes=1,
                          posix_hotness_enable=False))])
    transfer = dict(kv_connector="UCMConnector",
                    kv_connector_module_path="ucm.integration.vllm.ucm_connector",
                    kv_role="kv_both", kv_load_failure_policy="fail",
                    kv_connector_extra_config=config)
    command = [sys.executable, "-I", "-m", "vllm.entrypoints.openai.api_server",
               "--model", args.model, "--served-model-name", "ucm-spli-model",
               "--host", "127.0.0.1", "--port", str(args.port),
               "--tensor-parallel-size", "1", "--max-num-seqs", "1",
               "--max-model-len", str(args.max_model_len),
               "--max-num-batched-tokens", "512", "--block-size", "64",
               "--kv-cache-memory-bytes", str(args.kv_cache_mib * 1024 * 1024),
               "--enable-prefix-caching", "--enable-chunked-prefill", "--enforce-eager",
               "--generation-config", "vllm", "--enable-prompt-tokens-details",
               "--kv-transfer-config", json.dumps(transfer)]
    environment = dict(os.environ, ENABLE_UCM_PATCH="1", ENABLE_SPARSE="0")
    environment.setdefault("UCM_CUDA_BATCH_H2D", "1")
    raise SystemExit(subprocess.call(command, env=environment))


if __name__ == "__main__":
    main()
