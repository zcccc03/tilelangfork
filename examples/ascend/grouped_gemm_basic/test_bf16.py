"""CPU contract checks for the BF16 migration, without tensor/device imports."""

import ast
from pathlib import Path
import unittest

from benchmark_metrics import nominal_compute_peak
from check_l0b import check_l0b_bounds
import run

ROOT = Path(__file__).resolve().parent


class BF16Contract(unittest.TestCase):
    def test_all_storage_and_casts_are_bf16_or_fp32(self):
        tree = ast.parse((ROOT / "grouped_gemm.py").read_text())
        types = [
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in ("float16", "bfloat16", "float32")
        ]
        self.assertNotIn("float16", types)
        self.assertIn("bfloat16", types)
        self.assertIn("float32", types)
        self.assertEqual(list(run.CASES), ["F01", "F02", "F03", "F04", "F05", "F06", "F07"])
        self.assertEqual(run.CANDIDATE_ID, "group3-v010-bf16")

    def test_runner_reference_matches_bf16_output(self):
        tree = ast.parse((ROOT / "run.py").read_text())
        names = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
        self.assertNotIn("half", names)
        self.assertNotIn("float16", names)
        self.assertIn("bfloat16", names)
        self.assertIn("to", names)
        self.assertIn("BF16", nominal_compute_peak("Ascend950PR_9579", 28)["scope"])

    def test_bfloat_l0b_bounds_and_overflow(self):
        code = "__cb__ bfloat16_t *b = (__cb__ bfloat16_t *)0;\nasc_copy_l12l0b_transpose(((__cb__ bfloat16_t*)b + ((counter & 1) * 16384)), src, 0);"
        self.assertEqual(check_l0b_bounds(code)["regions"][0]["max_end_bytes"], 65536)
        with self.assertRaisesRegex(ValueError, "out of bounds"):
            check_l0b_bounds(code.replace("* 16384", "* 32768"))


if __name__ == "__main__":
    unittest.main()
