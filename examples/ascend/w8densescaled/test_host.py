"""Host-only checks for the fixed SG01 schedule and scale addressing."""
import ast
from pathlib import Path
import unittest

import numpy as np
from sg_plan import CASES, FIXED as p, M, N, K, PROJECTIONS, SUPPORTED


def gather(bits, repeat):
    src = bits.view("<u2").reshape(-1, 128 // repeat, 80)
    idx = (np.arange(128) // repeat) * 80
    offsets = idx[None, :] + np.arange(80)[:, None]
    values = src.reshape(len(src), -1)[:, offsets]
    return values.transpose(1, 0, 2).reshape(80, -1)


class Host(unittest.TestCase):
    def test_sources(self):
        for file in Path(__file__).parent.glob("*.py"):
            code = file.read_text(encoding="utf8")
            ast.parse(code)
            if file.name in ("sg_kernel.py", "scaled_gemm.py", "sg_scale.py"):
                self.assertNotIn("deepgemm", code)
                self.assertNotIn("deep_gemm", code)

    def test_grid(self):
        self.assertEqual(CASES, [("SG01", 3584, 2304, 5120)])
        self.assertEqual((p.bm, p.bn, p.bk, p.mad_m, p.mad_n, p.mad_k), (256,256,256,256,256,128))
        self.assertEqual((p.num_l1_stages, p.num_l0_stages, p.num_sf_stages, p.sf_k_blocks), (2,2,2,4))
        tiles = M // p.bm * (N // p.bn)
        ids = [i*p.cores+c for c in range(p.cores)
               for i in range(tiles//p.cores + (c < tiles % p.cores))]
        self.assertEqual((M % p.bm, N % p.bn), (0, 0))
        self.assertEqual((p.cores, tiles), (28, 126))
        self.assertEqual(sorted(ids), list(range(126)))
        self.assertEqual(np.bincount(np.array(ids) % p.cores).tolist(), [5] * 14 + [4] * 14)

    def test_nk_matrix(self):
        self.assertEqual(len(SUPPORTED), 9)
        rng = np.random.default_rng(1214)
        for key, (_, n, k) in PROJECTIONS.items():
            with self.subTest(case=key):
                self.assertEqual((n % p.bn, k % p.bk), (0, 0))
                pairs = k // 64
                pitch = (pairs + 15) // 16 * 16
                self.assertLess(127*pitch + pairs - 1, 65536)
                for rows, repeat in ((M, 1), (n, 32)):
                    raw = rng.integers(0, 65536, (rows//repeat, pairs), dtype=np.uint16)
                    ub = np.pad(raw, ((0, 0), (0, pitch-pairs))).reshape(rows//128, -1)
                    idx = (np.arange(128)//repeat)*pitch
                    actual = ub[:, idx[:, None]+np.arange(pairs)].reshape(rows, pairs)
                    np.testing.assert_array_equal(actual, raw.repeat(repeat, axis=0))
                consumed = []
                for kk in range(k//p.bk):
                    if kk % 4 == 0:
                        loaded = range(kk*4, min(kk*4+16, pairs))
                    consumed.extend(loaded[(kk%4)*4:(kk%4+1)*4])
                self.assertEqual(consumed, list(range(pairs)))
                tiles = (M//p.bm)*(n//p.bn)
                self.assertEqual(sorted(i*p.cores+c for c in range(p.cores)
                                        for i in range(tiles//p.cores + (c < tiles%p.cores))), list(range(tiles)))

    def test_buffer_budget(self):
        data = (p.bm + p.bn) * p.bk * p.num_l1_stages
        scales = (p.bm + p.bn) * (p.sf_k_blocks * p.bk // 64) * 2 * p.num_sf_stages
        self.assertEqual((data, scales), (256 * 1024, 32 * 1024))
        self.assertLessEqual(data + scales, 512 * 1024)
        for rows in (p.mad_m, p.mad_n):
            self.assertEqual(rows * p.mad_k * p.num_l0_stages, 64 * 1024)
        self.assertEqual(p.bm * p.bn * 4, 256 * 1024)

    def test_all_scale_bytes(self):
        rng = np.random.default_rng(1214)
        for rows, repeat in ((M,1), (N,32)):
            bits = rng.integers(0, 255, (rows//repeat, K//32), dtype=np.uint8)
            actual = gather(bits, repeat).T.copy().view(np.uint8)
            np.testing.assert_array_equal(actual, bits.repeat(repeat, axis=0))

    def test_chunks_and_dot(self):
        rng = np.random.default_rng(1214)
        sa = rng.integers(126,129,(M,160),dtype=np.uint8)
        sb = rng.integers(126,129,(N//32,160),dtype=np.uint8)
        rows, cols = [0,127,128,255,256,M-1], [0,31,32,127,128,255,256,N-1]
        a = rng.integers(-4,5,(len(rows),K)).astype("f")
        b = rng.integers(-4,5,(len(cols),K)).astype("f")
        ref_a = a * np.exp2(sa[rows].astype("f")-127).repeat(32,axis=1)
        ref_b = b * np.exp2(sb[np.array(cols)//32].astype("f")-127).repeat(32,axis=1)
        pa, pb = gather(sa,1)[:,rows], gather(sb,32)[:,cols]
        y = np.zeros((len(rows),len(cols)),dtype="f")
        loads, consumed = [], []
        for kk in range(K // p.bk):
            if kk % p.sf_k_blocks == 0:
                start = kk*4
                loads.append(start)
                fa, fb = pa[start:start+16], pb[start:start+16]
            for j in range(2):
                for t in range(4):
                    q = (kk % 4)*4 + j*2 + t//2
                    consumed.append(2*(start+q)+t%2)
                    begin = kk*256 + j*128 + t*32
                    s = slice(begin,begin+32)
                    ea = ((fa[q].astype("i") >> (8*(t%2))) & 255)-127
                    eb = ((fb[q].astype("i") >> (8*(t%2))) & 255)-127
                    y += np.ldexp(a[:,s] @ b[:,s].T, ea[:,None]+eb)
        self.assertEqual(loads, [0,16,32,48,64])
        self.assertEqual(consumed, list(range(160)))
        np.testing.assert_array_equal(y, ref_a @ ref_b.T)


if __name__ == "__main__":
    unittest.main()
