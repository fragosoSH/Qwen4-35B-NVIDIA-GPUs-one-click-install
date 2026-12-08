"""Tests for multi-GPU detection, planning, tensor-parallel resolution, and VRAM capping."""

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import profiles  # noqa: E402
import win_start  # noqa: E402

try:
    import aiohttp  # noqa: F401
except ImportError:
    aiohttp_stub = types.ModuleType("aiohttp")
    aiohttp_stub.web = types.ModuleType("aiohttp.web")
    sys.modules["aiohttp"] = aiohttp_stub

import serve_openai  # noqa: E402


class MultiGpuProfilesTest(unittest.TestCase):
    def test_detect_dual_4090_aggregates_and_splits_budgets(self):
        smi_out = (
            "NVIDIA GeForce RTX 4090, 24564, 8.9, 595.112.07\n"
            "NVIDIA GeForce RTX 4090, 24564, 8.9, 595.112.07\n"
        )
        completed = mock.Mock(returncode=0, stdout=smi_out)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with mock.patch("subprocess.run", return_value=completed):
                g = profiles.detect_gpu()
        self.assertEqual(g.count, 2)
        self.assertEqual(g.name, "2x NVIDIA GeForce RTX 4090")
        self.assertAlmostEqual(g.total_gib, 2 * (24564 / 1024), places=2)
        self.assertEqual(g.cc, 8.9)
        self.assertEqual(g.driver, "595.112.07")
        self.assertEqual(g.split_budget_str(), "22.1,22.1")

        budget, options = profiles.plan(g.total_gib, want_vision=True, per_gpu_gib=g.per_gpu_gib)
        self.assertEqual(budget, 44.2)
        q4 = next(o for o in options if o["quant"] == "4.0")
        self.assertEqual(q4["ctx"], profiles.NATIVE_CTX)
        self.assertTrue(q4["vision"])
        self.assertTrue(q4["recommended"])

        upd = profiles.env_updates(q4, g.name, gpu=g)
        self.assertEqual(upd["GPU_MEM_GB"], "22.1,22.1")
        self.assertEqual(upd["TENSOR_PARALLEL"], "auto")
        self.assertEqual(upd["CONTEXT_SIZE"], str(profiles.NATIVE_CTX))
        self.assertEqual(upd["VISION"], "auto")

    def test_detect_heterogeneous_gpus_and_cuda_visible_devices(self):
        smi_out = (
            "NVIDIA GeForce RTX 4090, 24564, 8.9, 595.112.07\n"
            "NVIDIA GeForce RTX 3090, 24576, 8.6, 595.112.07\n"
        )
        completed = mock.Mock(returncode=0, stdout=smi_out)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with mock.patch("subprocess.run", return_value=completed):
                g = profiles.detect_gpu()
        self.assertEqual(g.count, 2)
        self.assertEqual(g.name, "NVIDIA GeForce RTX 4090 + NVIDIA GeForce RTX 3090")
        self.assertEqual(g.cc, 8.6)

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}, clear=False):
            with mock.patch("subprocess.run", return_value=completed):
                g1 = profiles.detect_gpu()
        self.assertEqual(g1.count, 1)
        self.assertEqual(g1.name, "NVIDIA GeForce RTX 3090")
        self.assertEqual(g1.cc, 8.6)


class ServeOpenaiMultiGpuTest(unittest.TestCase):
    def test_parse_grid_size(self):
        self.assertIsNone(serve_openai.parse_grid_size("auto"))
        self.assertIsNone(serve_openai.parse_grid_size(""))
        self.assertEqual(serve_openai.parse_grid_size(14.7), [14.7])
        self.assertEqual(serve_openai.parse_grid_size("22.1"), [22.1])
        self.assertEqual(serve_openai.parse_grid_size("22.1, 22.1"), [22.1, 22.1])
        self.assertEqual(serve_openai.parse_grid_size("22.1,0"), [22.1, 0.0])
        with self.assertRaises(ValueError):
            serve_openai.parse_grid_size("0,0")
        with self.assertRaises(ValueError):
            serve_openai.parse_grid_size("-1,22")
        with self.assertRaises(ValueError):
            serve_openai.parse_grid_size("abc")

    def test_resolve_tensor_parallel(self):
        self.assertEqual(serve_openai.resolve_tensor_parallel("auto", [22.1, 22.1], 2), (True, [0, 1]))
        self.assertEqual(serve_openai.resolve_tensor_parallel("auto", [22.1], 2), (False, [0]))
        self.assertEqual(serve_openai.resolve_tensor_parallel("auto", [22.1, 0.0], 2), (False, [0]))
        self.assertEqual(serve_openai.resolve_tensor_parallel("auto", None, 2), (True, [0, 1]))
        self.assertEqual(serve_openai.resolve_tensor_parallel("off", [22.1, 22.1], 2), (False, [0, 1]))
        self.assertEqual(serve_openai.resolve_tensor_parallel("no", [22.1, 22.1], 2), (False, [0, 1]))
        self.assertEqual(serve_openai.resolve_tensor_parallel("on", [22.1, 22.1], 2), (True, [0, 1]))
        # Requested on, but only 1 active GPU -> safely falls back to False
        self.assertEqual(serve_openai.resolve_tensor_parallel("on", [22.1], 2), (False, [0]))

    def test_cap_process_vram_multi_gpu(self):
        pinned = []
        fake_cuda = types.SimpleNamespace(
            init=lambda: None,
            device_count=lambda: 2,
            get_device_properties=lambda i: types.SimpleNamespace(total_memory=int(24 * 1024**3)),
            set_per_process_memory_fraction=lambda frac, device=0: pinned.append((device, round(frac, 4))),
        )
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = fake_cuda

        fake_mem = types.ModuleType("exllamav3.util.memory")
        fake_util = types.ModuleType("exllamav3.util")
        fake_util.memory = fake_mem
        fake_exl3 = types.ModuleType("exllamav3")
        fake_exl3.util = fake_util

        with mock.patch.dict(sys.modules, {
            "torch": fake_torch,
            "exllamav3": fake_exl3,
            "exllamav3.util": fake_util,
            "exllamav3.util.memory": fake_mem,
        }):
            splits = serve_openai._cap_process_vram("22.1,22.1")
            self.assertEqual(splits, [22.1, 22.1])
            self.assertEqual(pinned, [(0, round(22.1 / 24.0, 4)), (1, round(22.1 / 24.0, 4))])
            # Monkey-patched memory helpers return an integer byte cap
            ret0 = fake_mem.set_memory_fraction_use(10**9, 0)
            ret1 = fake_mem.set_memory_fraction_reserve(10**8, 1)
            self.assertIsInstance(ret0, int)
            self.assertIsInstance(ret1, int)
            self.assertGreater(ret0, 20 * 1024**3)
            self.assertGreater(ret1, 20 * 1024**3)


class WinStartMultiGpuPreflightTest(unittest.TestCase):
    def test_vram_preflight_multi_gpu_passes(self):
        with mock.patch("win_start.nvidia_all_mem_mib", return_value=[(100, 24000, 24564), (100, 24000, 24564)]):
            with mock.patch("win_start.step_ok") as ok_mock:
                win_start.vram_preflight("22.1,22.1")
        ok_mock.assert_called_once()
        self.assertIn("GPU 0", ok_mock.call_args[0][0])
        self.assertIn("GPU 1", ok_mock.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
