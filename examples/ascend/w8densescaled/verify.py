"""NPU correctness driver, with an independent CPU FP32 reference."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

from sg_plan import CASES, SMOKE, FIXED, launch_grid
from bench_960 import require_960


def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=20)
    except Exception as e:
        return str(e)


def cpu_inputs(m, n, k, seed):
    import torch
    rng = torch.Generator().manual_seed(seed)

    def operand(rows):
        # Uniform finite E4M3FN encodings, skipping both NaNs (0x7f and 0xff).
        raw = torch.randint(0, 254, (rows, k), generator=rng, dtype=torch.uint8)
        raw += (raw >= 0x7f).to(torch.uint8)
        return raw.view(torch.float8_e4m3fn)

    def scale(rows):
        # E8M0 bytes for DeepGEMM-Ascend's 2^-9, 2^-8 and 2^-7.
        bits = torch.randint(118, 121, (rows, k // 32), generator=rng, dtype=torch.uint8)
        return bits.view(torch.float8_e8m0fnu)

    return operand(m), operand(n), scale(m), scale(n // 32)


def inputs(m, n, k, seed, device):
    import torch
    cpu = cpu_inputs(m, n, k, seed)
    # Byte transport does not require an NPU cast kernel for E8M0.
    return cpu, tuple(x.view(torch.uint8).to(device).view(x.dtype) for x in cpu)


def reference(cpu):
    import torch
    a, b, sa, sb = cpu
    m, k = a.shape
    n = b.shape[0]
    af = (a.float().reshape(m, -1, 32) * sa.float()[:, :, None]).reshape(m, k)
    ref = torch.empty((m, n), dtype=torch.bfloat16)
    for start in range(0, n, 1024):
        w = b[start:start+1024].float().reshape(-1, 32, k // 32, 32)
        sf = sb[start//32:(start+1024)//32].float()
        bf = (w * sf[:, None, :, None]).reshape(-1, k)
        ref[:, start:start+1024] = (af @ bf.t()).bfloat16()
    return ref


DIFF_THRESHOLD = 1e-5


def calc_diff(x, y):
    x, y = x.float(), y.float()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        return 0.0
    return (1 - 2 * (x * y).sum() / denominator).item()


def check_accuracy(errors):
    failed = [name for name, e in errors.items()
              if e["nonfinite"] or not e["calc_diff"] < DIFF_THRESHOLD]
    if failed:
        raise AssertionError(f"expected finite output and calc_diff < {DIFF_THRESHOLD} for {failed}")


def metrics(out, ref):
    import torch
    out = out.cpu()
    bad = nonfinite = 0
    err2 = norm2 = peak = 0.
    for start in range(0, len(ref), 128):
        x = out[start:start+128].float()
        y = ref[start:start+128].float()
        bad += (x != y).sum().item()
        nonfinite += (~torch.isfinite(x)).sum().item()
        delta = (x - y).nan_to_num(nan=0., posinf=0., neginf=0.)
        peak = max(peak, delta.abs().max().item())
        err2 += delta.square().sum().item()
        norm2 += y.square().sum().item()
    return dict(calc_diff=None if nonfinite else calc_diff(out, ref),
                mismatches=bad, nonfinite=nonfinite, max_abs=peak,
                rel_l2=(err2 / max(norm2, 1e-30)) ** .5)


def operations(impl, tensors, out):
    from scaled_gemm import (RAW, PACKED, PreparedB, launch, pairs, scaled_gemm, transform)
    a, b, sa, sb = tensors
    m, k = a.shape
    n = len(b)
    if impl == "candidate":
        fa = lambda: transform(sa, True)
        fb = lambda: transform(sb, False)
        pa, pb = fa(), fb()
        # Validate every byte, independently of GEMM and the candidate pair view.
        import torch
        for packed, raw, count in ((pa, sa, 1), (pb, sb, 32)):
            actual = packed.cpu().contiguous().view(torch.uint8)
            expected = raw.view(torch.uint8).cpu().repeat_interleave(count, dim=0)
            if not torch.equal(actual, expected):
                raise AssertionError(f"scale conversion mismatch (repeat={count})")
        cache = PreparedB(pb, n, k)
        full = lambda: scaled_gemm(a, b, sa, sb, out=out)
        cached = lambda: scaled_gemm(a, b, sa, cache, out=out)
        main = lambda: launch(a, b, pa, pb, out)
    else:
        if impl == "tile":
            from examples.ascend.deepgemm.api import fp8_gemm_nt as fn
            from examples.ascend.deepgemm.api import _transform_sf_into_required_layout as convert
        else:
            from deep_gemm import fp8_fp4_gemm_nt as fn
            from deep_gemm import transform_sf_into_required_layout as convert
        fa = lambda: convert(pairs(sa), m, k, RAW, is_sfa=True)
        fb = lambda: convert(pairs(sb), n, k, RAW, is_sfa=False)
        pa, pb = fa(), fb()
        full = lambda: fn((a, pairs(sa)), (b, pairs(sb)), out, recipe=RAW)
        cached = lambda: fn((a, pairs(sa)), (b, pb), out, recipe=PACKED)
        main = lambda: fn((a, pa), (b, pb), out, recipe=PACKED)
    return dict(full=full, cached=cached, main=main, sfa=fa, sfb=fb)


def run(bench=None, cases=CASES):
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="compatibility alias, only SG01 M3584")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1214)
    parser.add_argument("--impl", nargs="+", choices=["candidate", "tile", "deep"],
                        default=["candidate", "tile", "deep"] if bench else ["candidate"])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for case in cases:
            print(*case)
        return
    root = args.results / (("bench-" if bench else "check-") + str(time.time_ns()))
    root.mkdir(parents=True)
    print(root, flush=True)
    info = dict(command=sys.argv, python=sys.version, host=platform.platform(),
                cases=cases, implementations=args.impl, seed=args.seed,
                smi=command("npu-smi", "info"), compiler=command("bisheng", "--version"),
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in Path(__file__).parent.glob("*.py")})
    env = root / "env.json"
    env.write_text(json.dumps(info, indent=2))
    import torch
    import torch_npu
    torch.npu.set_device(args.device)
    import tilelang
    device = torch.device("npu", args.device)
    props = torch.npu.get_device_properties(args.device)
    name = torch.npu.get_device_name(args.device)
    cores = int(props.cube_core_num)
    info.update(name=name, cores=cores, props=str(props), torch=torch.__version__,
                torch_npu=torch_npu.__version__, tilelang=tilelang.__file__, operator=str(Path(__file__).resolve()))
    for key, path in (("tile", tilelang.__file__), ("deep", None)):
        if key == "deep":
            if "deep" not in args.impl:
                continue
            try:
                import deep_gemm
                path = deep_gemm.__file__
                info["deep_sms"] = deep_gemm.get_num_sms()
            except Exception:
                info["deep_error"] = traceback.format_exc()
                continue
        info[key] = dict(path=path, commit=command("git", "-C", str(Path(path).parent), "rev-parse", "HEAD"),
                         status=command("git", "-C", str(Path(path).parent), "status", "--short"))
    try:
        info["arch"] = require_960(name, cores)
    except RuntimeError as exc:
        info["device_error"] = str(exc)
        env.write_text(json.dumps(info, indent=2, default=str))
        raise
    env.write_text(json.dumps(info, indent=2, default=str))
    failures = 0
    enabled = set(args.impl)
    for case in cases:
        ident, m, n, k = case
        key = f"{ident}_M{m}"
        seed = args.seed
        if not enabled:
            break
        try:
            cpu, data = inputs(m, n, k, seed, device)
            ref = reference(cpu)
            del cpu
            out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        except Exception:
            (root / (key + ".error")).write_text(traceback.format_exc())
            raise
        for impl in args.impl:
            if impl not in enabled:
                continue
            folder = root / key / impl
            folder.mkdir(parents=True)
            row = dict(case=key, seed=seed, impl=impl, shape=[m, n, k], status="failed",
                       diff_threshold=DIFF_THRESHOLD, errors={})
            if impl == "candidate":
                row["plan"] = dict(vars(FIXED), cores=launch_grid(cores, n, (m,)))
            ops = None
            try:
                if impl == "deep" and int(info.get("deep_sms", -1)) != cores:
                    raise RuntimeError("DeepGEMM missing or SMS mismatch; inspect env.json")
                ops = operations(impl, data, out)
                for scope in ("full", "cached", "main"):
                    out.fill_(float("nan"))
                    ops[scope]()
                    torch.npu.synchronize()
                    row["errors"][scope] = metrics(out, ref)
                check_accuracy(row["errors"])
                row["accuracy"] = "pass"
                if bench:
                    bench(ops, folder, row)
                row["status"] = "pass"
            except Exception:
                row["exception"] = traceback.format_exc()
                failures += 1
                if case == SMOKE:
                    enabled.discard(impl)
            finally:
                ops = None
                (folder / "result.json").write_text(json.dumps(row, indent=2))
                print(key, impl, row["status"], row.get("exception", ""), flush=True)
        del data, out, ref
    if failures:
        raise SystemExit(f"{failures} failures; inspect {root}")


if __name__ == "__main__":
    run()
