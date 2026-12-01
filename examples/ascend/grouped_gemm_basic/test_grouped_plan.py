"""CPU checks of new panel boundaries, task permutation and unchanged contracts."""

import ast
from collections import Counter
from pathlib import Path
import unittest

from tile_plan import (
    kernel_configuration,
    kernel_schedule,
    make_group_plans,
    make_tile_segments,
    panel_schedule,
    resolve_core_count,
    rotate_task,
    tail_wave_schedule,
)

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
        (module,) = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "_grouped_gemm_panel256"]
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
        self.assertEqual({k: list(v) for k, v in cases.items()}, {**CASES, "F06": [256, 256], "F07": [128] * 32})
        calls = [
            x for x in ast.walk(module) if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "assert_close"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual({k.arg: ast.literal_eval(k.value) for k in calls[0].keywords}, {"rtol": 0.01, "atol": 0.01})

    def test_auto_route_boundary_and_multi_group_policy(self):
        for m in (1, 63, 64, 127, 128):
            cfg = kernel_configuration((m,))
            self.assertEqual((cfg["route"], cfg["l1_m"], cfg["l1_n"], cfg["l1_k"]), ("small128-v005", 128, 128, 256))
        for sizes in ((129,), (256,), (64, 64)):
            self.assertEqual(kernel_configuration(sizes)["route"], "panel256-v006")
        self.assertEqual(kernel_configuration((64, 128, 256))["route"], "panel256-tail-v009")
        self.assertEqual(kernel_configuration((64, 128, 256), "v007")["route"], "panel256-v006")
        self.assertEqual(kernel_configuration((64,), "panel256")["l1_n"], 256)
        with self.assertRaises(ValueError):
            kernel_configuration((64,), "unknown")

    def test_selected_schedule_has_expected_task_counts_and_no_duplicates(self):
        expected = {"F01": 64, "F02": 108, "F03": 64, "F04": 192, "F05": 160}
        for case, sizes in CASES.items():
            cfg = kernel_configuration(sizes)
            schedule = kernel_schedule(sizes)
            self.assertEqual(schedule["total_tasks"], expected[case])
            self.assertEqual(sorted(t for c in schedule["per_core"] for t in c["tasks"]), list(range(expected[case])))
            self.assertEqual(
                make_group_plans(sizes, cfg["l1_m"], 8192 // cfg["l1_n"])[-1].task_end, 96 if case == "F02" else expected[case]
            )
        self.assertEqual(kernel_schedule((64,), route_policy="panel256")["total_tasks"], 32)
        self.assertEqual(kernel_schedule((64,))["modeled_max_input_row_units"], 576)

    def test_small_route_covers_k_and_only_first_subtile_clears(self):
        module = ast.parse((ROOT / "grouped_gemm.py").read_text())
        (fn,) = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "_grouped_gemm_small128"]
        loops = {n.target.id: n for n in ast.walk(fn) if isinstance(n, ast.For) and isinstance(n.target, ast.Name)}
        scope = {"K": 8192, "l1_K": 256, "block_K": 128}
        outer = eval(compile(ast.Expression(loops["kt"].iter.args[0]), "<outer>", "eval"), {}, scope)
        inner = eval(compile(ast.Expression(loops["sub_k"].iter.args[0]), "<inner>", "eval"), {}, scope)
        self.assertEqual((outer, inner), (32, 2))
        (clear,) = [
            kw.value
            for n in ast.walk(fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "gemm"
            for kw in n.keywords
            if kw.arg == "clear_accum"
        ]
        self.assertEqual([kt * 2 + sub_k for kt in range(outer) for sub_k in range(inner)], list(range(64)))
        self.assertEqual(
            [
                (kt, sub_k)
                for kt in range(outer)
                for sub_k in range(inner)
                if eval(compile(ast.Expression(clear), "<clear>", "eval"), {}, {"kt": kt, "sub_k": sub_k})
            ],
            [(0, 0)],
        )

    def test_tail_wave_all_core_counts_cover_output_once(self):
        sizes = (64, 128, 256)
        expected = Counter({(r, n): 1 for r in range(sum(sizes)) for n in range(64)})
        for cores in range(1, 29):
            for order in ("balanced", "linear"):
                schedule = tail_wave_schedule(sizes, cores, order)
                seen = Counter()
                ids = [t for c in schedule["per_core"] for t in c["tasks"]]
                self.assertEqual(sorted(ids), list(range(schedule["total_tasks"])))
                for t in ids:
                    desc = schedule["tasks"][t]
                    group, row, valid = desc["group"], desc["row_start"], desc["valid_m"]
                    self.assertTrue(sum(sizes[:group]) <= row < row + valid <= sum(sizes[: group + 1]))
                    self.assertTrue(0 <= desc["n_start"] < desc["n_start"] + desc["n_width"] <= 8192)
                    seen.update(
                        (r, n)
                        for r in range(row, row + valid)
                        for n in range(desc["n_start"] // 128, (desc["n_start"] + desc["n_width"]) // 128)
                    )
                    # Independently match the runtime ticket-to-parent mapping.
                    start = schedule["tail_start"]
                    self.assertEqual(desc["base_task"], t if t < start else start + (t - start) // 2)
                self.assertEqual(seen, expected)
                if schedule["tail_split_enabled"]:
                    self.assertLessEqual(schedule["total_tasks"] - schedule["tail_start"], cores)

    def test_tail_wave_preserves_b_and_quantifies_extra_a(self):
        schedule = tail_wave_schedule((64, 128, 256))
        self.assertEqual((schedule["base_total_tasks"], schedule["tail_start"], schedule["total_tasks"]), (96, 84, 108))
        self.assertEqual(Counter(x["n_width"] for x in schedule["tasks"]), {256: 84, 128: 24})
        self.assertTrue(all(x["group"] == 2 and x["valid_m"] == 256 for x in schedule["tasks"][84:]))
        a = sum(x["valid_m"] * 8192 * 2 for x in schedule["tasks"])
        b = sum(x["n_width"] * 8192 * 2 for x in schedule["tasks"])
        self.assertEqual((a, b), (272 * 1024**2, 384 * 1024**2))
        self.assertEqual(sum(x["valid_m"] * x["n_width"] * 8192 * 2 for x in schedule["tasks"]), 2 * 448 * 8192**2)
        self.assertLess(schedule["modeled_max_input_row_units"], panel_schedule((64, 128, 256))["modeled_max_input_row_units"])

    def test_f02_actual_l1_depth_and_parent_control(self):
        sizes = (64, 128, 256)
        cfg = kernel_configuration(sizes)
        self.assertEqual((cfg["l1_buffer_versions"], cfg["k_pipeline_stages"]), (3, 3))
        parent = kernel_configuration(sizes, "v008")
        self.assertEqual((parent["route"], parent["l1_buffer_versions"], parent["k_pipeline_stages"]), ("panel256-tail-v008", 2, 2))
        serial = kernel_configuration(sizes, stages=1)
        self.assertEqual((serial["l1_buffer_versions"], serial["k_pipeline_stages"]), (3, 1))
        self.assertEqual(kernel_schedule(sizes), kernel_schedule(sizes, route_policy="v008"))

    def test_l1_metadata_matches_core_count_fallback(self):
        for cores in range(1, 29):
            split = tail_wave_schedule((64, 128, 256), cores)["tail_split_enabled"]
            actual = kernel_configuration((64, 128, 256), cores=cores)
            self.assertEqual(actual["l1_buffer_versions"], 3 if split else 2)
        for name, sizes in CASES.items():
            if name != "F02":
                self.assertEqual(kernel_configuration(sizes), kernel_configuration(sizes, "v008"))

    def test_v007_control_and_non_f02_routes_unchanged(self):
        for name, sizes in CASES.items():
            if name != "F02":
                self.assertEqual(kernel_configuration(sizes), kernel_configuration(sizes, "v007"))
                self.assertEqual(kernel_schedule(sizes), kernel_schedule(sizes, route_policy="v007"))
        self.assertEqual(kernel_schedule((64, 128, 256), route_policy="v007")["total_tasks"], 96)
        self.assertEqual(kernel_configuration((64, 128, 256), n=4096)["route"], "panel256-v006")

    def test_tail_factory_accumulators_clear_only_first_k(self):
        tree = ast.parse((ROOT / "grouped_gemm.py").read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_grouped_gemm_tail256")
        clears = [
            kw.value
            for n in ast.walk(fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "gemm"
            for kw in n.keywords
            if kw.arg == "clear_accum"
        ]
        self.assertEqual(len(clears), 6)
        for clear in clears:
            self.assertEqual([kt for kt in range(64) if eval(compile(ast.Expression(clear), "<clear>", "eval"), {}, {"kt": kt})], [0])

    def test_user_f06_shape_route_and_output_ownership(self):
        import run as runner

        self.assertEqual(list(runner.CASES), [*CASES, "F06", "F07"])
        self.assertEqual(runner.CASES["F06"], (256, 256))
        self.assertEqual(runner.CASE_DIMENSIONS["F06"], {"K": 256, "N": 4})
        for name in CASES:
            self.assertEqual(runner.CASE_DIMENSIONS[name], {"K": 8192, "N": 8192})
        for policy in ("auto", "panel256"):
            cfg = kernel_configuration((256, 256), policy, k=256, n=4)
            self.assertEqual((cfg["route"], cfg["block_m"], cfg["block_n"], cfg["l0_k"]), ("n4-cube-ub", 16, 16, 128))
            schedule = kernel_schedule((256, 256), route_policy=policy, k=256, n=4)
            self.assertEqual((schedule["total_tasks"], schedule["launch_cores"]), (32, 28))
            seen = Counter()
            for core in schedule["per_core"]:
                for task in core["tasks"]:
                    group = task // 16
                    self.assertLess(group, 2)
                    self.assertLessEqual(task * 16 + 16, (group + 1) * 256)
                    seen.update((r, c) for sid in range(2) for r in range(task * 16 + sid * 8, task * 16 + sid * 8 + 8) for c in range(4))
            self.assertEqual(seen, Counter({(r, c): 1 for r in range(512) for c in range(4)}))
        for sizes, k, n in (((256,), 256, 4), ((256, 256), 128, 4), ((256, 256), 256, 8)):
            with self.assertRaises(ValueError):
                kernel_configuration(sizes, k=k, n=n)

    def test_f07_expert_dimensions_and_group_n_coverage(self):
        import run as runner

        self.assertEqual(runner.CASES["F07"], (128,) * 32)
        self.assertEqual(runner.CASE_DIMENSIONS["F07"], {"K": 7168, "N": 4096})
        for policy in ("auto", "v008", "v007", "panel256"):
            cfg = kernel_configuration((128,) * 32, policy, k=7168, n=4096)
            self.assertEqual(cfg["route"], "uniform128-f07")
            self.assertEqual((cfg["l1_m"], cfg["l1_n"], cfg["l1_k"]), (128, 256, 128))
            plan = kernel_schedule((128,) * 32, 28, policy, n=4096, k=7168)
            self.assertEqual((plan["total_tasks"], plan["launch_cores"]), (512, 28))
            seen = Counter()
            for core in plan["per_core"]:
                for task in core["tasks"]:
                    group, n_panel = divmod(task, 16)
                    self.assertTrue(0 <= group < 32)
                    # Each owns exactly M128 and two adjacent N128 output regions.
                    seen.update((group, n_panel * 2 + half) for half in (0, 1))
            self.assertEqual(seen, Counter({(g, n): 1 for g in range(32) for n in range(32)}))
        self.assertEqual([k for tile in range(56) for k in range(tile * 128, (tile + 1) * 128)], list(range(7168)))

    def test_f07_no_static_expert_body_expansion(self):
        module = ast.parse((ROOT / "grouped_gemm.py").read_text())
        fn = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "_grouped_gemm_uniform_f07")
        loops = {n.target.id: n for n in ast.walk(fn) if isinstance(n, ast.For) and isinstance(n.target, ast.Name)}
        self.assertEqual(set(loops), {"task", "kt", "nh"})
        self.assertEqual(ast.literal_eval(loops["kt"].iter.args[0]), 56)
        names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        self.assertNotIn("a_bottom", names)
        self.assertNotIn("bodies", names)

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
