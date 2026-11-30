"""CPU ownership and K-split regressions; no TileLang/Torch import or NPU."""

import ast
from collections import Counter
from pathlib import Path
import unittest

from tile_plan import make_group_plans, make_tile_segments, resolve_core_count

ROOT = Path(__file__).resolve().parent
CASES = {"F01": [64], "F02": [64, 128, 256], "F03": [63], "F04": [100, 200, 300, 400], "F05": [63, 77, 111, 280]}


def decode(task, plans, segments):
    (plan,) = [p for p in plans if p.task_begin <= task < p.task_end]
    local = task - plan.task_begin
    m_tile = plan.m_tile_begin + local % plan.m_tiles
    n = local // plan.m_tiles
    (segment,) = [s for s in segments if s.group == plan.group and s.tile_begin <= m_tile < s.tile_end]
    row = segment.row_start + (m_tile - segment.tile_begin) * 128
    return plan.group, n, row, segment.valid_m


class PlanChecks(unittest.TestCase):
    def test_five_cases_and_boundary_shapes_cover_each_output_row_once(self):
        for sizes in [*CASES.values(), [1, 127, 128, 129, 255, 256, 257]]:
            plans, segments = make_group_plans(sizes), make_tile_segments(sizes, 128)
            seen = Counter()
            for task in range(plans[-1].task_end):
                group, n, row, valid = decode(task, plans, segments)
                start = sum(sizes[:group])
                self.assertTrue(start <= row < row + valid <= start + sizes[group])
                seen.update((n, r) for r in range(row, row + valid))
            self.assertEqual(len(seen), sum(sizes) * 64)
            self.assertEqual(set(seen.values()), {1})

    def test_tasks_follow_independent_group_n_m_enumeration(self):
        for sizes in CASES.values():
            expected = []
            begin = 0
            for group, size in enumerate(sizes):
                for n in range(64):
                    expected.extend((group, n, begin + row, min(128, size - row)) for row in range(0, size, 128))
                begin += size
            plans, segments = make_group_plans(sizes), make_tile_segments(sizes, 128)
            actual = [decode(t, plans, segments) for t in range(plans[-1].task_end)]
            self.assertEqual(actual, expected)

    def test_28_core_persistent_assignment_has_no_duplicates_or_gaps(self):
        for sizes in CASES.values():
            total = make_group_plans(sizes)[-1].task_end
            tasks = [t for core in range(28) for t in range(core, total, 28)]
            self.assertEqual(sorted(tasks), list(range(total)))
            self.assertEqual(len(tasks), len(set(tasks)))
        self.assertEqual(resolve_core_count(28, 28), (28, 28))
        with self.assertRaises(ValueError):
            resolve_core_count(29, 28)

    def test_static_tail_heights_and_compact_pitches(self):
        expected = {"F01": [64], "F02": [64], "F03": [63], "F04": [100, 72, 44, 16], "F05": [63, 77, 111, 24]}
        for case, sizes in CASES.items():
            tails = [s.valid_m for s in make_tile_segments(sizes, 128) if s.valid_m < 128]
            self.assertEqual(tails, expected[case])
            for m in tails:
                self.assertLessEqual(((m + 15) // 16) * 16, 128)

    def test_invalid_metadata_rejected(self):
        for sizes in ([], [0], [-1], [True], [1.5]):
            with self.assertRaises(ValueError):
                make_group_plans(sizes)
        for n in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                make_group_plans([128], n_blocks=n)

    def test_kernel_k_split_covers_k_once_and_only_first_mad_clears(self):
        module = ast.parse((ROOT / "grouped_gemm.py").read_text())
        loops = {n.target.id: n for n in ast.walk(module) if isinstance(n, ast.For) and isinstance(n.target, ast.Name)}
        scope = {"K": 8192, "l1_K": 256, "block_K": 128}
        outer = eval(compile(ast.Expression(loops["kt"].iter.args[0]), "<outer>", "eval"), {}, scope)
        inner = eval(compile(ast.Expression(loops["sub_k"].iter.args[0]), "<inner>", "eval"), {}, scope)
        self.assertEqual((outer, inner), (32, 2))
        (clear,) = [
            kw.value
            for n in ast.walk(module)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "gemm"
            for kw in n.keywords
            if kw.arg == "clear_accum"
        ]
        work, clears = [], []
        for kt in range(outer):
            for sub_k in range(inner):
                work.extend(range(kt * 256 + sub_k * 128, kt * 256 + (sub_k + 1) * 128))
                if eval(compile(ast.Expression(clear), "<clear>", "eval"), {}, {"kt": kt, "sub_k": sub_k}):
                    clears.append((kt, sub_k))
        self.assertEqual(work, list(range(8192)))
        self.assertEqual(clears, [(0, 0)])

    def test_case_and_assert_close_contract(self):
        module = ast.parse((ROOT / "run.py").read_text())
        (cases,) = [
            ast.literal_eval(n.value)
            for n in module.body
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CASES" for t in n.targets)
        ]
        self.assertEqual({k: list(v) for k, v in cases.items()}, CASES)
        calls = [
            n for n in ast.walk(module) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "assert_close"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual({kw.arg: ast.literal_eval(kw.value) for kw in calls[0].keywords}, {"rtol": 0.01, "atol": 0.01})


if __name__ == "__main__":
    unittest.main(verbosity=2)
