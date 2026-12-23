"""Check SPLI uses native Cache2 budgets, domains and MLA dump ownership.

Requires an installed Cache2 wheel and its compatible vLLM environment.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ucm.integration.vllm import ucm_connector as connector
from ucm.integration.vllm.spli_request_bridge import BlockGeometry
from ucm.store.cache.capabilities import uses_partitioned_cache


@unittest.skipUnless(uses_partitioned_cache(), "Requires an installed Cache2 wheel")
class ConnectorConfigurationTests(unittest.TestCase):
    def make_connector(self, mla, ranks, rank, enabled):
        instance = object.__new__(connector.UCMDirectConnector)
        instance.is_mla = mla
        instance.tp_size, instance.tp_rank = ranks, rank
        instance.device_id = rank
        instance.blocks_per_chunk = 1
        instance.unique_id = "native-domain"
        instance._role = connector.KVConnectorRole.WORKER
        instance._vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=ranks,
                world_size=ranks,
                local_world_size=ranks,
                data_parallel_rank=0,
                data_parallel_size_local=1,
            )
        )
        instance.connector_configs = [
            dict(
                ucm_connector_name="UcmPipelineStore",
                ucm_connector_config=dict(
                    store_pipeline="Cache|Posix",
                    storage_backends="/tmp/cache-config-test",
                    cache_buffer_capacity_gb=30,
                ),
            )
        ]
        instance.spli_control_enabled = enabled
        instance.launch_config = (
            dict(cache_eviction_policy="spli", cache_request_control=True)
            if enabled
            else {}
        )
        instance.spli_block_geometry = BlockGeometry(64, 256)
        # No device allocation or scheduler rendezvous is needed to inspect config.
        instance._configure_numa_placement = lambda config: None
        instance._publish_block_size = lambda size: None
        return instance

    def test_spli_preserves_native_store_configuration(self):
        layout = SimpleNamespace(
            tensor_size_list=[4096],
            shard_size=4096,
            block_size=4096,
            base_ptrs=np.array([4096]),
            buffer_sizes=np.array([8192]),
        )
        spli_options = {
            "cache_eviction_policy",
            "cache_request_control",
            "spli_control_audit",
            "spli_logical_block_bytes",
        }
        with patch.object(
            connector.UcmConnectorFactoryV1,
            "create_connector",
            side_effect=lambda name, config, module: config,
        ):
            for mla in (True, False):
                for ranks in (1, 2, 4):
                    for rank in range(ranks):
                        with self.subTest(mla=mla, ranks=ranks, rank=rank):
                            native = self.make_connector(mla, ranks, rank, False)
                            spli = self.make_connector(mla, ranks, rank, True)
                            expected = native._create_store(layout)
                            actual = spli._create_store(layout)
                            self.assertEqual(
                                {
                                    k: v
                                    for k, v in actual.items()
                                    if k not in spli_options
                                },
                                expected,
                            )
                            self.assertEqual(actual["cache_buffer_capacity_gb"], 30)
                            self.assertEqual(actual["local_rank_size"], ranks)
                            self.assertEqual(actual["share_buffer_enable"], mla)
                            self.assertEqual(actual["unique_id"], "native-domain")

    def test_preemption_keeps_generated_tokens_out_of_request_facts(self):
        instance = self.make_connector(False, 1, 0, True)
        instance.block_size = 64
        instance._pending_async_load_dispatches = {}
        instance._async_load_req_ids = set()
        instance.requests_meta = {}
        keys = [bytes([i]) * 16 for i in range(10)]
        instance.request_block_hasher = lambda request: keys
        instance.spli_scheduler = Mock()
        instance.spli_scheduler.admit.return_value = True
        instance.spli_scheduler.capture.side_effect = RuntimeError("capture checkpoint")
        request = SimpleNamespace(
            request_id="resumed",
            status=connector.RequestStatus.PREEMPTED,
            prompt_token_ids=list(range(512)),
            all_token_ids=list(range(640)),
            sampling_params=SimpleNamespace(extra_args={}),
        )
        with self.assertRaisesRegex(RuntimeError, "capture checkpoint"):
            instance.get_num_new_matched_tokens(request, 576)
        instance.spli_scheduler.capture.assert_called_once_with(request, keys[:8], 512)

    def test_deferred_lookup_preserves_native_scheduler_signal(self):
        instance = object.__new__(connector.UCMConnector)
        instance.connector = Mock()
        instance.connector.get_num_new_matched_tokens.return_value = (None, False)
        instance._record_prefix_cache_token_metrics = Mock()
        self.assertEqual(
            instance.get_num_new_matched_tokens(object(), 0), (None, False)
        )
        instance._record_prefix_cache_token_metrics.assert_not_called()

    def test_single_rank_publishes_policy_capacity_without_rank_consistency(self):
        instance = object.__new__(connector.UCMDirectConnector)
        instance.spli_worker = SimpleNamespace(shard_sizes=[4096, 4096])
        instance._rank_consistency = Mock(enabled=False)
        instance._connector_worker_meta = connector.UCMWorkerMetadata()
        instance.store = Mock()
        instance.store.policy_audit.return_value = dict(
            normal_capacity_bytes=40960,
            slot_bytes=4096,
            shared_cache=False,
            cache_rank_count=1,
        )
        metadata = instance.build_connector_worker_meta()
        self.assertEqual(metadata.spli_capacity, (10, 2, 1))
        self.assertEqual(
            instance.build_connector_worker_meta().spli_capacity, (10, 2, 1)
        )
        instance.store.policy_audit.assert_called_once_with(False)

    def test_mla_dump_slices_cover_blocks_once_with_nonzero_start(self):
        keys = [bytes([i]) * 16 for i in range(9)]
        blocks = list(range(len(keys)))
        for ranks in (1, 2, 4):
            for start in (0, 1, 3, 7):
                selected = []
                for rank in range(ranks):
                    instance = self.make_connector(True, ranks, rank, True)
                    rank_keys, rank_blocks = instance._get_rank_dump_blocks(
                        SimpleNamespace(
                            dump_block_ids=(keys, blocks), dump_block_start=start
                        )
                    )
                    self.assertEqual(rank_keys, [keys[i] for i in rank_blocks])
                    self.assertTrue(
                        all((i + start) % ranks == rank for i in rank_blocks)
                    )
                    selected.extend(rank_blocks)
                self.assertEqual(sorted(selected), blocks)


if __name__ == "__main__":
    unittest.main()
