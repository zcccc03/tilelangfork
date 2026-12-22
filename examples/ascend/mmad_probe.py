"""Opt-in Ascend MMAD probes. Listing cases requires only Python."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

E4, E5 = "float8_e4m3fn", "float8_e5m2"
F4 = "float4_e2m1fn"
PAIRS = {"44": (E4, E4), "45": (E4, E5), "55": (E5, E5), "54": (E5, E4)}
BASE = {name: (dtype, dtype) for name, dtype in [
    ("fp16", "float16"), ("bf16", "bfloat16"), ("fp32", "float32"), ("s8", "int8"), ("control44", E4)
]}
PLAIN = {**BASE, **{key: pair for key, pair in PAIRS.items() if key != "44"}}
MX = {**PAIRS, "fp4": (F4, F4)}
CASES = {f"{level}-{key}": pair for level in ("l0", "l1") for key, pair in PLAIN.items()}
# Keep the original mx-* names for explicit L0 probes.
CASES.update({f"{level}-{key}": pair for level in ("mx", "l1-mx") for key, pair in MX.items()})


def make_l1_gemm(m, n, k, da, db):
    import tilelang.ascend.language as T

    dc = "int32" if da == "int8" else "float32"

    @T.prim_func
    def l1_gemm(
        a: T.Tensor((m, k), da),
        b: T.Tensor((n, k), db),
        c: T.Tensor((m, n), dc),
    ):
        with T.Kernel(1):
            x = T.alloc_l1((m, k), da)
            y = T.alloc_l1((n, k), db)
            z = T.alloc_l0c((m, n), dc)
            T.copy(a, x)
            T.copy(b, y)
            T.gemm(x, y, z, transpose_B=True, clear_accum=True)
            T.copy(z, c)

    return l1_gemm


def make_l1_block_gemm(m, n, k, da, db):
    import tilelang.ascend.language as T

    cols = k // 64

    @T.prim_func
    def l1_block_gemm(
        a: T.Tensor((m, k), da),
        b: T.Tensor((n, k), db),
        sa: T.Tensor((cols, m), "uint16"),
        sb: T.Tensor((cols, n), "uint16"),
        c: T.Tensor((m, n), "float32"),
    ):
        with T.Kernel(1):
            x = T.alloc_l1((m, k), da)
            y = T.alloc_l1((n, k), db)
            sx = T.alloc_l1((m, cols), "uint16")
            sy = T.alloc_l1((n, cols), "uint16")
            z = T.alloc_l0c((m, n), "float32")
            T.copy(a, x)
            T.copy(b, y)
            T.copy(sa, sx, transpose=True)
            T.copy(sb, sy, transpose=True)
            T.gemm_blockscaled(x, y, z, sx, sy, transpose_B=True, clear_accum=True)
            T.copy(z, c)

    return l1_block_gemm


def make_l0_gemm(m, n, k, da, db):
    import tilelang.ascend.language as T

    dc = "int32" if da == "int8" else "float32"

    @T.prim_func
    def l0_gemm(
        a: T.Tensor((m, k), da),
        b: T.Tensor((n, k), db),
        c: T.Tensor((m, n), dc),
    ):
        with T.Kernel(1):
            x = T.alloc_l1((m, k), da)
            y = T.alloc_l1((n, k), db)
            u = T.alloc_l0a((m, k), da)
            v = T.alloc_l0b((n, k), db)
            z = T.alloc_l0c((m, n), dc)
            T.copy(a, x)
            T.copy(b, y)
            T.copy(x, u)
            T.copy(y, v)
            T.gemm(u, v, z, transpose_B=True, clear_accum=True)
            T.copy(z, c)

    return l0_gemm


def make_l0_block_gemm(m, n, k, da, db):
    import tilelang.ascend.language as T

    cols = k // 64

    @T.prim_func
    def l0_block_gemm(
        a: T.Tensor((m, k), da),
        b: T.Tensor((n, k), db),
        sa: T.Tensor((cols, m), "uint16"),
        sb: T.Tensor((cols, n), "uint16"),
        c: T.Tensor((m, n), "float32"),
    ):
        with T.Kernel(1):
            x = T.alloc_l1((m, k), da)
            y = T.alloc_l1((n, k), db)
            sx = T.alloc_l1((m, cols), "uint16")
            sy = T.alloc_l1((n, cols), "uint16")
            u = T.alloc_l0a((m, k), da)
            v = T.alloc_l0b((n, k), db)
            su = T.alloc_l0a_sf(u, sf_shape=(m, cols))
            sv = T.alloc_l0b_sf(v, sf_shape=(n, cols))
            z = T.alloc_l0c((m, n), "float32")
            T.copy(a, x)
            T.copy(b, y)
            T.copy(sa, sx, transpose=True)
            T.copy(sb, sy, transpose=True)
            T.copy(x, u)
            T.copy(sx, su)
            T.copy(y, v)
            T.copy(sy, sv)
            T.gemm_blockscaled(u, v, z, su, sv, transpose_B=True, clear_accum=True)
            T.copy(z, c)

    return l0_block_gemm


BUILDERS = {
    "l0": make_l0_gemm,
    "l1": make_l1_gemm,
    "mx": make_l0_block_gemm,
    "l1-mx": make_l1_block_gemm,
}


def operand(torch, rows, k, dtype, mx, gen):
    if dtype == F4:
        codes = torch.randint(0, 16, (rows, k), dtype=torch.uint8, generator=gen)
        lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
        ref = lut[codes.long()]
        data = (codes[:, ::2] | (codes[:, 1::2] << 4)).view(torch.float4_e2m1fn_x2)
    else:
        values = torch.randint(-8, 9, (rows, k), generator=gen)
        data = (values if dtype == "int8" else values / 8).to(getattr(torch, dtype))
        ref = data.float()
    sf = None
    if mx:
        scales = torch.randint(125, 130, (rows, k // 32), dtype=torch.uint8, generator=gen)
        ref = ref * torch.pow(2.0, scales.float() - 127).repeat_interleave(32, dim=1)
        sf = scales.view(torch.uint16).T.contiguous()
    return data, ref, sf


def run(name, out, record):
    import torch
    import torch_npu
    import tilelang

    da, db = CASES[name]
    path = name.rsplit("-", 1)[0]
    mx = path in ("mx", "l1-mx")
    m, n, k = record["mnk"]
    record.update(torch=torch.__version__, torch_npu=getattr(torch_npu, "__version__", "unknown"), tilelang=tilelang.__file__,
                  device=torch.npu.get_device_name(torch.npu.current_device()), cann=os.getenv("ASCEND_HOME_PATH"))
    record["stage"] = "compile"
    kernel = tilelang.compile(BUILDERS[path](m, n, k, da, db), target="ascend", out_idx=-1)
    (out / "kernel.cpp").write_text(kernel.get_kernel_source(), encoding="utf-8")
    record["stage"] = "inputs"
    gen = torch.Generator().manual_seed(42)
    a, ar, sa = operand(torch, m, k, da, mx, gen)
    b, br, sb = operand(torch, n, k, db, mx, gen)
    expected = ar @ br.T
    if da == "int8":
        expected = expected.int()
    args = [x.npu() for x in ([a, b, sa, sb] if mx else [a, b])]
    record["stage"] = "correctness"
    actual = kernel(*args).cpu()
    if not torch.isfinite(actual).all():
        raise AssertionError("Non-finite kernel output")
    record["max_abs"] = (actual.float() - expected.float()).abs().max().item()
    torch.testing.assert_close(actual, expected, atol=record["atol"], rtol=record["rtol"])
    record["correctness"] = "passed"
    record["stage"] = "timing"
    for _ in range(3):
        kernel(*args)
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(100):
            kernel(*args)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 10)  # ms per 100 calls -> us per call
    record.update(stage="passed", us=samples, median_us=statistics.median(samples), stdev_us=statistics.pstdev(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=[*CASES, "all"])
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    if not opts.case:
        for name, pair in CASES.items():
            print(name, *pair)
        return
    if not opts.out:
        parser.error("provide a fresh --out directory for each attempt")
    opts.out.mkdir(parents=True, exist_ok=False)
    case = opts.case
    if case == "all":
        # Isolate compiler and device state, and retain later results after a failure.
        summary = {}
        for name in CASES:
            directory = opts.out / name
            print(f"Running {name}", flush=True)
            with (opts.out / f"{name}.log").open("w") as log:
                result = subprocess.run([sys.executable, __file__, name, "--out", str(directory)], stdout=log, stderr=subprocess.STDOUT)
            summary[name] = result.returncode
            (opts.out / "summary.json").write_text(json.dumps(summary, indent=2))
        failed = [name for name, code in summary.items() if code]
        print(f"{len(summary) - len(failed)}/{len(summary)} passed. Failed cases: {failed}")
        raise SystemExit(int(bool(failed)))

    record = dict(case=case, inputs=CASES[case], mnk=[32, 64, 256 if case.endswith("-fp4") else 128], stage="environment")
    tol = 0 if CASES[case][0] == "int8" else 1e-2
    record.update(atol=tol, rtol=tol, kernel=BUILDERS[case.rsplit("-", 1)[0]].__name__.removeprefix("make_"))
    receipt = opts.out / "result.json"
    try:
        record["revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
        receipt.write_text(json.dumps(record, indent=2))
        run(case, opts.out, record)
    except Exception:
        record["error"] = traceback.format_exc()
        raise
    finally:
        receipt.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
