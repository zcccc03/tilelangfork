"""Standalone W8 P0 simulator regression. Run python -B sim_w8_p0.py [--list | --self-test | case ...].
Each case runs in a fresh zcc process. Logs and metrics remain under its printed /tmp path.
Tests actual pack and GEMM kernels, not public API dispatch or hardware performance.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple


class Case(NamedTuple):
    op: str
    g: int
    m: int
    n: int
    k: int
    tile: int
    cores: int
    pattern: str


CASES = {
    "04": Case("dense", 1, 128, 128, 3072, 128, 1, "random"),
    "07": Case("batch", 3, 256, 256, 3072, 256, 3, "random"),
}
for op, g in (("dense", 1), ("batch", 3)):
    CASES[op + "-int"] = Case(op, g, 256, 256, 1024, 256, 1, "int")
    CASES[op + "-tailA"] = Case(op, g, 256, 256, 1280, 256, 1, "scaleA")
    CASES[op + "-tailB"] = Case(op, g, 256, 256, 2304, 256, 1, "scaleB")
    CASES[op + "-tiles"] = Case(op, g, 512, 512, 3072, 256, 1, "both")


def exact_data(spec, i):
    """All products and partial sums are exact FP32 integers (K*2*2*4*4 < 2**24)."""
    import numpy as np
    _, _, m, n, k, _, _, pattern = spec
    rng = np.random.default_rng(1214 + i)
    a, b = [rng.integers(-2, 3, (rows, k), dtype=np.int8) for rows in (m, n)]
    # Add distinct markers at the start of each K group.
    if pattern != "int":
        q = np.arange(k // 32)
        a[:, ::32] = 1 + (q % 2)
        b[:, ::32] = 1 + ((q // 2 + i) % 2)

    def scale(rows, side):
        bits = np.full((rows, k // 32), 127, dtype=np.uint8)
        if pattern in (side, "both"):
            r = np.arange(rows)[:, None]
            j = np.arange(k // 32)[None, :]
            # Different adjacent bytes, rows, N32 groups, batches and 1024-wide chunks.
            bits += ((r + i + (1 if side == "scaleA" else 2) * (j % 32)
                      + j // 32) % 3).astype(np.uint8)
        return bits

    return a, b, scale(m, "scaleA"), scale(n // 32, "scaleB")


def self_test():
    """Host-only generator checks; never report these as simulator passes."""
    import numpy as np
    for name, spec in CASES.items():
        _, g, m, n, k, tile, cores, pattern = spec
        assert m % tile == n % tile == k % 256 == 0
        assert cores <= g * (m // tile) * (n // tile)
        if pattern == "random":
            continue
        signatures = set()
        for i in range(g):
            a, b, sa, sb = exact_data(spec, i)
            assert a.shape == (m, k) and b.shape == (n, k)
            for sf, rows, side in ((sa, m, "scaleA"), (sb, n // 32, "scaleB")):
                assert sf.shape == (rows, k // 32)
                assert sf.min() == 127 and sf.max() <= 129
                if pattern in (side, "both"):
                    assert np.all(sf[:, ::2] != sf[:, 1::2])
                    for offset in (32, 64):
                        if sf.shape[1] > offset:
                            assert np.all(sf[:, :-offset] != sf[:, offset:])
                else:
                    assert np.all(sf == 127)
            x = a[::tile].astype(np.int64) << (sa[::tile] - 127).repeat(32, 1)
            y = b[::tile].astype(np.int64) << (sb[::tile//32] - 127).repeat(32, 1)
            sig = x @ y.T
            assert np.any(sig != x[:, :-256] @ y[:, :-256].T)
            signatures.add(sig.tobytes())
        assert len(signatures) == g
    print("Host generator checks passed. No simulator launched.")


ROOT = "/workspace/code/w8densescaled/examples/ascend/w8densescaled"


def worker(case):
    sys.path.insert(0, ROOT)
    import torch
    import torch_npu
    import sg_plan
    import verify

    spec = CASES[case]
    op, g, m, n, k, tile, cores, pattern = spec
    if verify.DIFF_THRESHOLD != 1e-5:
        raise RuntimeError("Unexpected verify threshold")
    # Private process only. Specialize before the JIT modules import the plan.
    sg_plan.M = m
    sg_plan.FIXED = replace(sg_plan.FIXED, bm=tile, bn=tile, mad_m=tile, mad_n=tile, cores=cores)
    from sg_scale import build_scale
    from sg_kernel import build_dense
    from sg_batch_kernel import build_batch

    torch.npu.set_device(0)
    soc = torch.npu.get_device_name(0)
    print(case, soc, sg_plan.FIXED, flush=True)
    if "950PR" not in soc:
        raise RuntimeError(f"Expected 950PR simulator, got {soc}")
    import tilelang
    print("compiler", tilelang.__file__, flush=True)
    def sample(i):
        if pattern == "random":
            return verify.inputs(m, n, k, 1214 + i, "cpu")[0]
        a, b, sa, sb = map(torch.from_numpy, exact_data(spec, i))
        return (a.float().to(torch.float8_e4m3fn), b.float().to(torch.float8_e4m3fn),
                sa.view(torch.float8_e8m0fnu), sb.view(torch.float8_e8m0fnu))

    samples = [sample(i) for i in range(g)]
    refs = [verify.reference(sample) for sample in samples]
    a, b, sa, sb = [torch.stack([x.view(torch.uint8) for x in xs]) for xs in zip(*samples)]

    def pack(raw, rows, is_a):
        pairs = k // 64
        src = raw.view(torch.int16).reshape(-1, pairs).npu()
        dst = torch.zeros((g * pairs, rows), dtype=torch.int16).npu()
        build_scale(is_a, rows, k, g)(src, dst)
        expected = raw.repeat_interleave(1 if is_a else 32, dim=1).view(torch.int16)
        packed = dst.view(g, pairs, rows)
        if not torch.equal(packed.cpu(), expected.transpose(1, 2)):
            raise AssertionError(f"scale bytes mismatch: is_a={is_a}")
        print("Scale", "A" if is_a else "B", "byte check PASS", tuple(packed.shape), flush=True)
        return packed

    pa, pb = pack(sa, m, True), pack(sb, n, False)
    a, b = (x.npu().view(torch.float8_e4m3fn) for x in (a, b))
    out = torch.full((g, m, n), float("nan"), dtype=torch.bfloat16).npu()
    if op == "dense":
        build_dense(n, k)(a[0], b[0], pa[0], pb[0], out[0])
    else:
        build_batch(g, n, k)(a, b, pa, pb, out)
    torch.npu.synchronize()
    checks = {str(i): verify.metrics(out[i], ref) for i, ref in enumerate(refs)}
    result = json.dumps(dict(case=case, soc=soc, shape=[g, m, n, k], spec=spec._asdict(), scale_bytes="pass",
                             rule="diff<1e-5" if pattern == "random" else "exact BF16", batches=checks))
    print(result, flush=True)
    Path("metrics.json").write_text(result + "\n")
    if pattern == "random":
        verify.check_accuracy(checks)
    else:
        for i, ref in enumerate(refs):
            got = out[i].cpu()
            if checks[str(i)]["nonfinite"]:
                raise AssertionError(f"{case} batch {i}: nonfinite output")
            torch.testing.assert_close(got, ref, rtol=0, atol=0, msg=lambda msg: f"{case}[{i}] {msg}")
    print("PASS", case, flush=True)
    Path("passed").write_text(case)


def launch(case):
    prefix = ["wsl.exe", "--exec"] if sys.platform == "win32" else []
    command = """
set -e
source /root/.tilelang_env.sh
set_sim
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
cd "$(mktemp -d /tmp/w8-p0-XXXXXX)"
echo "case $1: $PWD"
cat > run.py
sha256sum /workspace/code/w8densescaled/examples/ascend/w8densescaled/{sg_plan,sg_kernel,sg_batch_kernel,sg_scale,verify}.py
set -o pipefail
python -B -u run.py --worker "$1" 2>&1 | tee direct.log | grep --line-buffered -Ev '^\\[(DRVSTUB_LOG|info|INFO)\\]'
test "$(cat passed)" = "$1"
"""
    return subprocess.run(prefix + ["docker", "exec", "-i", "zcc", "bash", "-lc",
                                    command, "w8", case], input=Path(__file__).read_bytes()).returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    if args.list:
        for name, spec in CASES.items():
            print(name, spec)
    elif args.self_test:
        self_test()
    elif args.worker:
        worker(args.worker)
    else:
        if set(args.cases) - CASES.keys():
            parser.error("unknown case, see --list")
        results = {case: launch(case) for case in args.cases or CASES}
        print("exit codes", results)
        sys.exit(int(any(results.values())))
