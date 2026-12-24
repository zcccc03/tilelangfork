"""Run without NPU, PyTorch or the compiler. Does not execute TileLang."""
import ast
from pathlib import Path
import unittest

import numpy as np
from sg_plan import CASES, SMOKE, SHAPES, plan


class Host(unittest.TestCase):
    def test_sources(self):
        for file in Path(__file__).parent.glob("*.py"):
            ast.parse(file.read_text(encoding="utf8"))

    def test_grid(self):
        self.assertEqual(len(set(CASES)), 112)
        for _, m, n, k in CASES + [("tail", m, n, k) for n, k in SHAPES.values()
                                   for m in (3, 17, 31, 33, 127, 129, 259)]:
            for cores in (1, 9, 28):
                p = plan(m, n, k, cores)
                self.assertLessEqual(p.cores, cores)
                self.assertLessEqual(p.l1(k), 512 * 1024)
                self.assertLessEqual(p.bm * p.bn * 4, 128 * 1024)
                self.assertLessEqual(max(p.bm, p.bn) * 128 * 2, 65536)
                self.assertEqual(n % p.bn, 0)
                self.assertEqual(k % 256, 0)
                self.assertTrue(not p.resident or m <= p.bm)
                total = ((m+p.bm-1)//p.bm) * (n//p.bn)
                ids = [i*p.cores+c for c in range(p.cores)
                       for i in range(total//p.cores + (c < total % p.cores))]
                self.assertEqual(sorted(ids), list(range(total)))
                self.assertFalse(plan(m, n, k, cores, False).resident)

    def test_packing_and_dot(self):
        rng = np.random.default_rng(1214)
        for _, m, n, k in [SMOKE, ("tail", 3, 512, 5120), ("single", 1, 32768, 1280)]:
            a = rng.integers(-4, 5, (m, k), dtype=np.int8).astype("f")
            b = rng.integers(-4, 5, (n, k), dtype=np.int8).astype("f")
            sa = rng.integers(126, 129, (m, k//32), dtype=np.uint8)
            sb = rng.integers(126, 129, (n//32, k//32), dtype=np.uint8)
            pa = sa.view("<i2").T.copy()
            pb = sb.view("<i2").T.repeat(32, axis=1)
            # Probe rows across group, pair and tile boundaries.
            cols = [0, 15, 16, 31, 32, 63, 64, 127, 128, n-1]
            ref_a = a * np.exp2(sa.astype("f")-127).repeat(32, axis=1)
            ref_b = b[cols] * np.exp2(sb[np.array(cols)//32].astype("f")-127).repeat(32, axis=1)
            y = np.zeros((m, len(cols)), dtype="f")
            for kk in range(k//256):
                for j in range(2):
                    for t in range(4):
                        pair = kk*4 + j*2 + t//2
                        shift = 8 * (t % 2)
                        s = slice(pair*64 + t%2*32, pair*64 + t%2*32 + 32)
                        ea = ((pa[pair].astype("i") >> shift) & 255) - 127
                        eb = ((pb[pair, cols].astype("i") >> shift) & 255) - 127
                        y += np.ldexp(a[:, s] @ b[cols, s].T, ea[:, None] + eb)
            np.testing.assert_array_equal(y, ref_a @ ref_b.T)

    def test_cancellation(self):
        # Two dots cancel before scaling but yield -32 after the required scales.
        x = np.ones(64, dtype="f")
        w = np.r_[x[:32], -x[:32]]
        self.assertEqual(x @ w, 0)
        self.assertEqual(x @ (w * np.repeat([1., 2.], 32)), -32)


if __name__ == "__main__":
    unittest.main()
