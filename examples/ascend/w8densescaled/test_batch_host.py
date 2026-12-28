"""Check batch routing and the actual kernel index expressions without an NPU."""
import ast
from pathlib import Path
import unittest
import numpy as np
from sg_plan import FIXED as p, M, PROJECTIONS


def code(name):
    return ast.parse(Path(__file__).with_name(name).read_text(encoding="utf-8"))


class BatchHost(unittest.TestCase):
    def test_schedule(self):
        tree = code("sg_batch_kernel.py")
        # Verify device formulas directly, including a residual wave for odd G.
        names = {"per_batch", "tiles", "linear", "g", "tile", "mi", "ni"}
        formula = {node.targets[0].id: node.value for node in ast.walk(tree)
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in names}
        self.assertEqual(set(formula), names)
        self.assertEqual(ast.unparse(formula["g"]), "T.cast(linear // per_batch, 'int64')")
        for _, n, k in PROJECTIONS.values():
            for batches in (1, 3, 28, 29):
                count = batches * (M // p.bm) * (n // p.bn)
                idx = np.arange(count)
                env = dict(G=batches, M=M, bm=p.bm, bn=p.bn, nt=n//p.bn, grid=p.cores,
                           task=idx//p.cores, core=idx%p.cores)
                for key in ("per_batch", "tiles", "linear", "g", "tile", "mi", "ni"):
                    expr = formula[key].args[0] if key == "g" else formula[key]
                    env[key] = eval(compile(ast.Expression(expr), "<index>", "eval"), {"__builtins__": {}}, env)
                self.assertEqual(env["tiles"], count)
                coords = np.unravel_index(idx, (batches, M//p.bm, n//p.bn))
                for key, target in zip(("g", "mi", "ni"), (coords[0], coords[1]*p.bm, coords[2]*p.bn)):
                    np.testing.assert_array_equal(env[key], target)
                if batches == 28:
                    self.assertEqual(count % p.cores, 0)
        seen = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                name = node.value.id
                if name in {"a", "b", "sa", "sb", "c"}:
                    self.assertEqual(ast.unparse(node.slice.elts[0]), "g")
                    seen.add(name)
        self.assertEqual(seen, {"a", "b", "sa", "sb", "c"})

    def test_scale_addressing(self):
        rng = np.random.default_rng(1214)
        for _, n, k in PROJECTIONS.values():
            pairs = k // 64
            pitch = (pairs+15)//16*16
            for rows, repeat in ((M, 1), (n, 32)):
                blocks = rows//128
                self.assertLess((127//repeat)*pitch + pairs-1, 65536)
                # Check both sides of each batch boundary, including the final row.
                raw = rng.integers(0, 255, (3, rows//repeat, pairs*2), dtype=np.uint8)
                for core in (0, blocks-1, blocks, 2*blocks-1, 2*blocks, 3*blocks-1):
                    group, block = divmod(core, blocks)
                    first = core*(128//repeat)
                    ub = np.zeros((128//repeat, pitch), dtype="<u2")
                    ub[:, :pairs] = raw.view("<u2").reshape(-1, pairs)[first:first+128//repeat]
                    idx = (np.arange(128)//repeat)*pitch
                    actual = ub.ravel()[idx[:, None]+np.arange(pairs)].view(np.uint8)
                    expected = raw[group, (block*128+np.arange(128))//repeat]
                    np.testing.assert_array_equal(actual, expected)

    def test_sources(self):
        for file in ("batch_scaled_gemm.py", "sg_batch_kernel.py", "bench_batch.py", "sg_scale.py"):
            code(file)


if __name__ == "__main__":
    unittest.main()
