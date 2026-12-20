import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vram_fit import (arch_from_hf_config, estimate, kv_bytes_per_token,
                      kv_gib, weights_gib, QUANTS)

ROOT = Path(__file__).resolve().parent.parent


class WeightsMath(unittest.TestCase):
    def test_fp16_is_two_bytes_per_param(self):
        # 8B params * 2 bytes = 16 GB decimal = 14.90 GiB
        self.assertAlmostEqual(weights_gib(8, 16.0), 16e9 / 1024**3, places=6)

    def test_int4_floor_is_half_byte_per_param(self):
        self.assertAlmostEqual(weights_gib(8, 4.0), 4e9 / 1024**3, places=6)

    def test_q4_k_m_matches_llama_cpp_published_size(self):
        # llama.cpp quantize README: Llama 3.1 8B Q4_K_M is 4.58 GiB
        # at 4.8944 bits/weight. 8.03B params reproduces it.
        self.assertAlmostEqual(
            weights_gib(8.03, QUANTS["q4_k_m"][0]), 4.58, delta=0.02)

    def test_q8_0_matches_llama_cpp_published_size(self):
        # Same table: Q8_0 is 7.95 GiB at 8.5008 bits/weight.
        self.assertAlmostEqual(
            weights_gib(8.03, QUANTS["q8_0"][0]), 7.95, delta=0.02)


class KvMath(unittest.TestCase):
    def test_llama31_8b_kv_per_token(self):
        # 2 * 32 layers * 8 KV heads * 128 head dim * 2 bytes
        self.assertEqual(kv_bytes_per_token(32, 8, 128, 2.0), 131072)

    def test_kv_scales_linearly_with_context_and_batch(self):
        base = kv_gib(32, 8, 128, 4096)
        self.assertAlmostEqual(kv_gib(32, 8, 128, 8192), 2 * base)
        self.assertAlmostEqual(kv_gib(32, 8, 128, 4096, batch=4), 4 * base)

    def test_fp8_kv_halves_cache(self):
        self.assertAlmostEqual(kv_gib(32, 8, 128, 4096, kv_bytes=1.0),
                               kv_gib(32, 8, 128, 4096, kv_bytes=2.0) / 2)

    def test_128k_context_kv_alone_exceeds_8gib(self):
        # The headline trap: max context on the model card is not free.
        self.assertGreater(kv_gib(32, 8, 128, 131072), 8.0)


class Verdicts(unittest.TestCase):
    def test_8b_q4_fits_8gib_at_8k_context(self):
        e = estimate(8.03, "q4_k_m", context=8192, gpu_gib=8.0)
        self.assertEqual(e.verdict, "fits")

    def test_8b_q8_does_not_fit_8gib_once_kv_added(self):
        e = estimate(8.03, "q8_0", context=4096, gpu_gib=8.0)
        self.assertEqual(e.verdict, "does not fit")

    def test_14b_q4_does_not_fit_8gib(self):
        e = estimate(14, "q4_k_m", context=4096, gpu_gib=8.0)
        self.assertEqual(e.verdict, "does not fit")

    def test_max_context_is_consistent(self):
        e = estimate(8.03, "q4_k_m", context=4096, gpu_gib=8.0)
        at_max = estimate(8.03, "q4_k_m", context=e.max_context_fitting,
                          gpu_gib=8.0)
        self.assertLessEqual(at_max.total_gib, 8.0 + 0.001)
        over = estimate(8.03, "q4_k_m",
                        context=e.max_context_fitting + 1024, gpu_gib=8.0)
        self.assertEqual(over.verdict, "does not fit")

    def test_unknown_quant_rejected(self):
        with self.assertRaises(ValueError):
            estimate(8, "q9_magic")


class ConfigParsing(unittest.TestCase):
    def test_llama_style_config(self):
        cfg = {"num_hidden_layers": 32, "num_attention_heads": 32,
               "num_key_value_heads": 8, "hidden_size": 4096}
        self.assertEqual(arch_from_hf_config(cfg),
                         {"layers": 32, "kv_heads": 8, "head_dim": 128})

    def test_missing_kv_heads_falls_back_to_attention_heads(self):
        cfg = {"num_hidden_layers": 12, "num_attention_heads": 12,
               "hidden_size": 768}
        self.assertEqual(arch_from_hf_config(cfg)["kv_heads"], 12)


class Cli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "vram_fit.py"), *args],
                              capture_output=True, text=True)

    def test_preset_json(self):
        r = self.run_cli("--preset", "llama-3.1-8b", "--context", "8192",
                         "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertEqual(data["verdict"], "fits")
        self.assertAlmostEqual(data["weights_gib"], 4.58, delta=0.02)
        self.assertAlmostEqual(data["kv_gib"], 1.0, delta=0.01)

    def test_exit_code_1_when_it_does_not_fit(self):
        r = self.run_cli("--params", "14", "--quant", "fp16")
        self.assertEqual(r.returncode, 1)
        self.assertIn("does not fit", r.stdout)

    def test_table_mode(self):
        r = self.run_cli("--table")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("14B", r.stdout)


if __name__ == "__main__":
    unittest.main()
