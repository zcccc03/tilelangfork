"""CPU-only regression checks for the Ascend 960 drivers."""
import os
import unittest
from unittest.mock import patch

from bench_960 import main_duration, require_960
from bench_group import route
from bench_many import make_row
from group_scaled_gemm import schedule
from sg_plan import M, PROJECTIONS, launch_grid


class Bench960(unittest.TestCase):
    def test_target(self):
        with patch.dict(os.environ, ASCEND_NPU_ARCH="test-arch"):
            self.assertEqual(require_960("Ascend 960_test", 48), "test-arch")
            for name, cores in [("Ascend950PR_9589", 28), ("Ascend960", 0)]:
                with self.assertRaises(RuntimeError):
                    require_960(name, cores)
        for arch in ("", "dav-3510"):
            with patch.dict(os.environ, ASCEND_NPU_ARCH=arch), self.assertRaises(RuntimeError):
                require_960("Ascend960", 48)

    def test_cases(self):
        sizes = route(28, 1214, 1, M)
        self.assertEqual(sum(sizes), 52067)
        self.assertEqual(len(PROJECTIONS), 9)
        self.assertNotEqual(sizes, route(28, 1215, 1, M))
        for key, (_, n, k) in PROJECTIONS.items():
            row = make_row("group", key, sizes, 1214)
            self.assertEqual(row["shape"], [sum(sizes), n, k])
            self.assertEqual(launch_grid(48, n, sizes),
                             min(48, len(schedule(sizes)[1]) * (n // 256)))
            self.assertEqual(make_row("batch", key, [M]*28, 1214)["shape"], [28, M, n, k])

    def test_limits(self):
        for low, high in [(-1, 1), (0, 0), (5, 4)]:
            with self.assertRaises(ValueError):
                route(28, 1214, low, high)
        self.assertEqual(launch_grid(48, 512, [0, 257, 1]), 6)
        self.assertEqual(launch_grid(48, 512, [M]), 28)
        self.assertEqual(launch_grid(48, 512, [M]*28), 48)

    def test_profiler(self):
        for name in ("dense_1214", "batch_1214", "group_1214"):
            tasks = [{"Name": name + "_kernel", "Block Num": "48", "Duration(us)": t}
                     for t in (10, 20, 60, 30, 40)]
            self.assertEqual(main_duration(tasks, name, 48), 30)
            for sample, grid in ((tasks, 28), (tasks[:-1], 48)):
                with self.assertRaises(ValueError):
                    main_duration(sample, name, grid)
            tasks[0]["Duration(us)"] = "nan"
            with self.assertRaises(ValueError):
                main_duration(tasks, name, 48)


if __name__ == "__main__":
    unittest.main()
