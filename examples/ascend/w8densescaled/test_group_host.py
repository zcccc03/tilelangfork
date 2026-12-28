"""Routing, zero counts, tail and reference checks without a device."""
import random
import unittest
import numpy as np
from group_scaled_gemm import schedule
from sg_plan import FIXED, PROJECTIONS
from sim_group_p0 import CASES, counts


class GroupHost(unittest.TestCase):
    def test_compact_schedule(self):
        rng = random.Random(1214)
        for sizes in ([0, 0], [1, 255, 0, 256, 257, 0], [rng.randrange(570) for _ in range(28)]):
            lengths, work = schedule(sizes)
            expected = np.repeat(np.arange(len(sizes)), sizes)
            result = np.full(sum(lengths), -1)
            for g, start, count in work:
                self.assertTrue(0 < count <= FIXED.bm)
                self.assertTrue((result[start:start+count] == -1).all())
                result[start:start+count] = g
            np.testing.assert_array_equal(result, expected)
            for _, n, k in PROJECTIONS.values():
                cols = n // FIXED.bn
                total = cols * len(work)
                for cores in (1, 3, 28):
                    grid = min(total, cores)
                    blocks = [idx for core in range(grid) for idx in range(core, total, grid)]
                    self.assertEqual(sorted(blocks), list(range(total)))
        self.assertEqual(schedule([0, 0])[1], [])

    def test_random_routes(self):
        for seed in range(50):
            for name in CASES:
                sizes = counts(name, seed)
                _, work = schedule(sizes)
                by_group = [[] for _ in sizes]
                for expert, start, valid in work:
                    by_group[expert].extend(range(start, start + valid))
                offset = 0
                for rows, count in zip(by_group, sizes):
                    self.assertEqual(rows, list(range(offset, offset + count)))
                    offset += count

    def test_invalid(self):
        for sizes in ([], [1, -2], [2**31], [1.5]):
            with self.assertRaises((ValueError, TypeError)):
                schedule(sizes)

    def test_grouped_oracle(self):
        rng = np.random.default_rng(1214)
        for name, (n, _, _, _) in CASES.items():
            sizes, work = schedule(counts(name, 1214))
            # Keep all M and N tiles; use a compact K for CPU-only routing tests.
            k = 64
            a = rng.integers(-2, 3, (sum(sizes), k), dtype=np.int32)
            b = rng.integers(-2, 3, (len(sizes), n, k), dtype=np.int32)
            sa = rng.integers(1, 4, (sum(sizes), k//32), dtype=np.int32)
            sb = rng.integers(1, 4, (len(sizes), n//32,k//32), dtype=np.int32)
            af = a * sa.repeat(32, 1)
            bf = b * sb.repeat(32, 1).repeat(32, 2)
            ref = np.concatenate([x @ w.T for x, w in zip(np.split(af, np.cumsum(sizes)[:-1]), bf)])
            y = np.zeros_like(ref)
            for g, start, length in work:
                r = slice(start, start+length)
                for col in range(0, n, FIXED.bn):
                    c = slice(col, col + FIXED.bn)
                    for j in range(k//32):
                        sl = slice(j*32,j*32+32)
                        y[r,c] += (a[r,sl] @ b[g,c,sl].T)*sa[r,j, None]*sb[g,col//32:(col + FIXED.bn)//32,j].repeat(32)
            np.testing.assert_array_equal(y, ref)


if __name__ == "__main__":
    unittest.main()
