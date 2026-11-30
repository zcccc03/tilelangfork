"""CPU checks of new panel boundaries, task permutation and unchanged contracts."""

import ast
from collections import Counter
from pathlib import Path
import unittest

from tile_plan import make_group_plans, make_tile_segments, panel_schedule, resolve_core_count, rotate_task

ROOT = Path(__file__).resolve().parent
CASES = {"F01": [64], "F02": [64, 128, 256], "F03": [63], "F04": [100, 200, 300, 400], "F05": [63, 77, 111, 280]}


def decode(task, sizes, n_blocks=32):
    plans = make_group_plans(sizes, 256, n_blocks)
    segments = make_tile_segments(sizes, 256)
    (plan,) = [p for p in plans if p.task_begin <= task < p.task_end]
    local = task - plan.task_begin
    panel = plan.m_tile_begin + local % plan.m_tiles
    (seg,) = [s for s in segments if s.group == plan.group and s.tile_begin <= panel < s.tile_end]
    return plan.group, local // plan.m_tiles, seg.row_start + (panel - seg.tile_begin) * 256, seg.valid_m


class PlanChecks(unittest.TestCase):
    def test_full_and_tail_panels_cover_independent_row_n_reference(self):
        for sizes in [*CASES.values(), [1, 127, 128, 129, 255, 256, 257, 399, 400, 511, 512, 513]]:
            n_blocks = 3
            schedule = panel_schedule(sizes, 28, n_blocks=n_blocks)
            seen = Counter()
            for core in schedule["per_core"]:
                for task in core["tasks"]:
                    group, n, row, valid = decode(task, sizes, n_blocks)
                    start = sum(sizes[:group])
                    self.assertTrue(start <= row < row + valid <= start + sizes[group])
                    # Split M and N exactly as the two-by-two logical C panel.
                    for m in range(0, valid, 128):
                        for nh in range(2):
                            seen.update((n * 2 + nh, r) for r in range(row + m, row + min(m + 128, valid)))
            self.assertEqual(seen, Counter({(n, r): 1 for n in range(n_blocks * 2) for r in range(sum(sizes))}))

    def test_wave_rotation_is_a_bijection_for_all_partial_wave_lengths(self):
        for cores in (1, 2, 7, 28):
            for tail in range(1, cores + 1):
                total = 2 * cores + tail
                for rotation in range(cores):
                    actual = [rotate_task(t, total, cores, rotation) for t in range(total)]
                    self.assertEqual(sorted(actual), list(range(total)))
                    self.assertTrue(all(a // cores == b // cores for a, b in enumerate(actual)))

    def test_balanced_schedule_never_worsens_static_input_objective(self):
        for sizes in CASES.values():
            selected = panel_schedule(sizes)
            linear = panel_schedule(sizes, order="linear")
            self.assertLessEqual(selected["modeled_max_input_row_units"], linear["modeled_max_input_row_units"])
            self.assertEqual(sorted(t for core in selected["per_core"] for t in core["tasks"]), list(range(selected["total_tasks"])))
            for c in selected["per_core"]:
                valid = sum(decode(t, sizes)[3] for t in c["tasks"])
                self.assertEqual(c["input_row_units"], valid + 256 * len(c["tasks"]))
        f04 = panel_schedule(CASES["F04"])
        self.assertLess(f04["modeled_max_input_row_units"], f04["linear_max_input_row_units"])

    def test_static_panel_tails_and_two_compact_m_halves(self):
        expected = {"F01": [64], "F02": [64, 128], "F03": [63], "F04": [100, 200, 44, 144], "F05": [63, 77, 111, 24]}
        for case, sizes in CASES.items():
            self.assertEqual([s.valid_m for s in make_tile_segments(sizes, 256) if s.valid_m < 256], expected[case])
            for seg in make_tile_segments(sizes, 256):
                halves = [min(seg.valid_m, 128), max(0, seg.valid_m - 128)]
                self.assertEqual(sum(halves), seg.valid_m)
                self.assertTrue(all(0 <= ((m + 15) // 16) * 16 <= 128 for m in halves))

    def test_b_panel_is_shared_across_m_and_a_across_n(self):
        for sizes in CASES.values():
            schedule = panel_schedule(sizes)
            tasks = [decode(t, sizes) for t in range(schedule["total_tasks"])]
            self.assertEqual(sum(x[3] for x in tasks), sum(sizes) * 32)
            self.assertEqual(len(tasks), sum((m + 255) // 256 for m in sizes) * 32)
        # F04: A=500 MiB, B=768 MiB, independent of task rotation.
        self.assertEqual(sum(CASES["F04"]) * 8192 * 2 * 32, 500 * 1024**2)
        self.assertEqual(panel_schedule(CASES["F04"])["total_tasks"] * 8192 * 256 * 2, 768 * 1024**2)

    def test_all_accumulators_cover_full_k_and_clear_once(self):
        module = ast.parse((ROOT / "grouped_gemm.py").read_text())
        (loop,) = [x for x in ast.walk(module) if isinstance(x, ast.For) and isinstance(x.target, ast.Name) and x.target.id == "kt"]
        count = eval(compile(ast.Expression(loop.iter.args[0]), "<K>", "eval"), {}, {"K": 8192, "l1_K": 128})
        self.assertEqual(count, 64)
        self.assertEqual([k for kt in range(count) for k in range(kt * 128, (kt + 1) * 128)], list(range(8192)))
        clears = [
            kw.value
            for x in ast.walk(module)
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "gemm"
            for kw in x.keywords
            if kw.arg == "clear_accum"
        ]
        self.assertGreaterEqual(len(clears), 4)
        for clear in clears:
            self.assertEqual([kt for kt in range(count) if eval(compile(ast.Expression(clear), "<clear>", "eval"), {}, {"kt": kt})], [0])

    def test_case_and_reference_tolerances_are_unchanged(self):
        module = ast.parse((ROOT / "run.py").read_text())
        (cases,) = [
            ast.literal_eval(n.value)
            for n in module.body
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CASES" for t in n.targets)
        ]
        self.assertEqual({k: list(v) for k, v in cases.items()}, CASES)
        calls = [
            x for x in ast.walk(module) if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "assert_close"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual({k.arg: ast.literal_eval(k.value) for k in calls[0].keywords}, {"rtol": 0.01, "atol": 0.01})

    def test_invalid_metadata_and_core_limits(self):
        for sizes in ([], [0], [-1], [True], [1.5]):
            with self.assertRaises(ValueError):
                panel_schedule(sizes)
        for cores in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                panel_schedule([128], cores)
        self.assertEqual(resolve_core_count(28, 28), (28, 28))
        with self.assertRaises(ValueError):
            resolve_core_count(29, 28)


if __name__ == "__main__":
    unittest.main(verbosity=2)
