"""The Indexer must not read a layer before its native load has settled."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


class IndexerHookTests(unittest.TestCase):
    def hook(self, events, wait=None):
        source = (
            Path(__file__).resolve().parents[2]
            / "ucm/integration/vllm/patch/v0300/mamba_layer_hooks_patch.py"
        )
        names = {
            "_glm_mla_layer_name",
            "_wrap_gdn_forward",
            "_patch_module_classes",
            "_patch_deepseek_mla",
        }
        nodes = [
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        for node in nodes:
            node.decorator_list = []
        connector = SimpleNamespace(
            wait_for_layer_load=wait or (lambda name: events.append(("wait", name))),
            save_kv_layer=lambda name, *args: events.append(("save", name)),
        )
        namespace = dict(
            torch=SimpleNamespace(compiler=SimpleNamespace(is_compiling=lambda: False)),
            _active_connector=lambda: connector,
            _current_attn_metadata=lambda name: None,
            _HOOK_FLAG="_patched",
            logger=Mock(),
        )
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                str(source),
                "exec",
            ),
            namespace,
        )

        class Attention:
            mla_attn = SimpleNamespace(
                mla_attn=SimpleNamespace(layer_name="model.layers.2.self_attn.attn")
            )

            def forward(self):
                events.append(("indexer",))
                events.append(("attention",))
                return "output"

        namespace["_patch_deepseek_mla"](
            SimpleNamespace(DeepseekV2MLAAttention=Attention)
        )
        return Attention(), namespace

    def test_wait_precedes_indexer_and_duplicate_install_is_noop(self):
        events = []
        attention, namespace = self.hook(events)
        namespace["_patch_deepseek_mla"](
            SimpleNamespace(DeepseekV2MLAAttention=type(attention))
        )
        self.assertEqual(attention.forward(), "output")
        self.assertEqual(
            [e[0] for e in events], ["wait", "indexer", "attention", "save"]
        )
        self.assertEqual(events[0][1], "model.layers.2.self_attn.attn")

    def test_wait_failure_prevents_indexer_read(self):
        events = []
        attention, _ = self.hook(events, Mock(side_effect=RuntimeError("load failed")))
        with self.assertRaisesRegex(RuntimeError, "load failed"):
            attention.forward()
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
