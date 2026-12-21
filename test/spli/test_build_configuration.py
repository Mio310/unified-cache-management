"""Check real CMake backend selection; fixture SDK files are never compiled.

These tests inspect configuration only. They do not certify CANN ABI or NPU execution.
"""

import json
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class PlatformBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="ucm-platform-config-")
        cls.directory = Path(cls.temporary.name)
        cls.sdk = cls.directory / "cann"
        cls.arch = cls.sdk / f"{platform.machine()}-linux"
        for name in ("include/acl/acl.h", "lib64/libascendcl.so"):
            path = cls.sdk / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        for name in (
            "lib64/libruntime.so",
            "pkg_inc/runtime/rt_external_ffts.h",
            "pkg_inc/toolchain/prof_api.h",
            "pkg_inc/profiling/prof_common.h",
        ):
            path = cls.arch / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def configure(self, platform, core="auto", sdk=None):
        build = (
            self.directory / f"{platform}-{core}-{len(list(self.directory.iterdir()))}"
        )
        result = subprocess.run(
            [
                "cmake",
                "-S",
                str(ROOT),
                "-B",
                str(build),
                f"-DRUNTIME_ENVIRONMENT={platform}",
                f"-DUCM_CACHE_CORE={core}",
                f"-DASCEND_ROOT={sdk or self.sdk}",
                f"-DPython_EXECUTABLE={sys.executable}",
                "-DBUILD_SPLI_TESTS=ON",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return build, result

    def test_ascend_family_preserves_native_transport_and_cache_selection(self):
        for platform, core, expected_core, transport in (
            ("ascend", "auto", "v2", "ascend_io_aggregation_stream.cc"),
            ("ascend-a3", "auto", "v2", "ascend_sdma_direct_stream.cc"),
            ("ascend-a5", "auto", "cc", "ascend_stream.cc"),
            ("ascend-a5", "v2", "v2", "ascend_stream.cc"),
        ):
            with self.subTest(platform=platform, core=core):
                build, result = self.configure(platform, core)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                commands = json.loads((build / "compile_commands.json").read_text())
                paths = [entry["file"] for entry in commands]
                self.assertTrue(
                    any(
                        path.endswith(f"/cache/{expected_core}/cache_store.cc")
                        for path in paths
                    )
                )
                self.assertTrue(any(path.endswith("/" + transport) for path in paths))
                self.assertFalse(any(path.endswith("cuda_stream.cc") for path in paths))
                if platform != "ascend-a5":
                    self.assertIn(
                        str(self.arch), (build / "CMakeCache.txt").read_text()
                    )

    def test_missing_cann_reports_actionable_error(self):
        _, result = self.configure("ascend", sdk=self.directory / "missing-sdk")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Ascend build requires CANN", result.stdout + result.stderr)

    def test_invalid_cache_core_is_rejected(self):
        _, result = self.configure("simu", core="invalid")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "UCM_CACHE_CORE must be auto, cc, or v2", result.stdout + result.stderr
        )


if __name__ == "__main__":
    unittest.main()
