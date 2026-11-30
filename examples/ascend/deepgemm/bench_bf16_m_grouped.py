"""Run the BF16 M-grouped builder directly; validate, time and report useful MFU.

Device timing uses NPU events, not host wall time. Simulator mode only checks
correctness: simulator event time is never reported as measured device MFU.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback


CASES = {"F01": (64,), "F02": (64, 128, 256), "F03": (63,), "F04": (100, 200, 300, 400), "F05": (63, 77, 111, 280)}


def group_layout(sizes, alignment=256):
    """Return starts, logical end offsets, and the full padded allocation."""
    starts, ends, cursor = [], [], 0
    for size in sizes:
        if type(size) is not int or size <= 0:
            raise ValueError("group sizes must be positive integers")
        starts.append(cursor)
        ends.append(cursor + size)
        cursor = (cursor + size + alignment - 1) // alignment * alignment
    if not starts:
        raise ValueError("at least one group is required")
    return starts, ends, cursor


def performance(sizes, n, k, latency_ms, peak_tflops):
    if not math.isfinite(latency_ms) or latency_ms <= 0 or not math.isfinite(peak_tflops) or peak_tflops <= 0:
        raise ValueError("latency and nominal peak must be finite and positive")
    flops = 2 * sum(sizes) * n * k
    useful_tflops = flops / (latency_ms * 1e9)
    return {"useful_flops": flops, "useful_tflops": useful_tflops, "mfu_nominal_percent": useful_tflops / peak_tflops * 100}


def save(path, report):
    temporary = path.with_suffix(".pending.json")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    shapes = parser.add_mutually_exclusive_group()
    shapes.add_argument("--case", choices=[*CASES, "all"], default="F01")
    shapes.add_argument("--batch-sizes", help="comma-separated positive group sizes; overrides --case")
    parser.add_argument("--K", type=int, default=8192)
    parser.add_argument("--N", type=int, default=8192)
    parser.add_argument("--cores", type=int, default=28)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--mode", choices=["device", "simulator-check"], default="device")
    parser.add_argument("--peak-tflops", type=float, help="whole-chip BF16 Cube peak; default 378 only for Ascend950PR_9579 with 28 cores")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--inner-repeat", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, help="new directory; existing directories are rejected")
    parser.add_argument("--list-cases", action="store_true", help="list selected shapes without loading torch or TileLang")
    args = parser.parse_args()
    if min(args.K, args.N, args.cores, args.repeat, args.inner_repeat) <= 0 or args.device < 0 or args.warmup < 0:
        parser.error("dimensions/cores/repeats must be positive; device/warmup must be nonnegative")
    if args.peak_tflops is not None and (not math.isfinite(args.peak_tflops) or args.peak_tflops <= 0):
        parser.error("--peak-tflops must be finite and positive")
    try:
        cases = (
            {"custom": tuple(int(item.strip()) for item in args.batch_sizes.split(","))}
            if args.batch_sizes
            else (CASES if args.case == "all" else {args.case: CASES[args.case]})
        )
        for sizes in cases.values():
            group_layout(sizes)
    except ValueError as error:
        parser.error(str(error))
    if args.list_cases:
        for name, sizes in cases.items():
            print(f"{name}: sizes={list(sizes)}, logical_M={sum(sizes)}, physical_M={group_layout(sizes)[2]}, N={args.N}, K={args.K}, BF16")
        return 0

    output = (args.output or Path("artifacts") / f"deepgemm-bf16-{time.time_ns()}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["TILELANG_CACHE_DIR"] = str(output / "cache")
    os.environ.setdefault("TILELANG_DEFAULT_TARGET", "ascend")
    # Import the installed/compiler package before making repository examples visible.
    # With an unbuilt checkout, run python -P and put site-packages first in PYTHONPATH.
    report = {
        "schema": "deepgemm/bf16-mgroup-benchmark@1",
        "status": "running",
        "mode": args.mode,
        "cases": [],
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "timing_scope": "NPU event batch interval / inner-repeat; includes possible host submission gaps; warm cache",
        "mfu_definition": "2 * sum(logical_group_M) * N * K / event_seconds / (whole_chip_BF16_Cube_peak_TFLOPS * 1e12)",
        "mfu_scope": "nominal whole-chip useful MFU; allocation padding excluded from FLOPs; no frequency normalization",
    }
    path = output / "result.json"
    save(path, report)
    try:
        import torch
        import torch_npu  # noqa: F401
        import tilelang

        sys.path.append(str(Path(__file__).resolve().parents[3]))
        from examples.ascend.deepgemm.config import GemmDesc, GemmType, Major, execution_config, select_gemm_config
        from examples.ascend.deepgemm.kernels.bf16_gemm import build_bf16_m_grouped_gemm
        from examples.ascend.deepgemm.kernels.common import MK_ALIGNMENT

        simulation_environment = any(
            token in (os.environ.get("LD_PRELOAD", "") + os.environ.get("LD_LIBRARY_PATH", "")).lower() for token in ("camodel", "cannsim")
        )
        if args.mode == "device" and simulation_environment:
            raise RuntimeError("Simulator libraries detected: use --mode simulator-check; measured device MFU is unavailable here")
        torch.npu.set_device(args.device)
        if not torch.npu.is_available():
            raise RuntimeError("NPU runtime unavailable; use B hardware, or simulator-check under the simulator launcher")
        device = torch.device("npu", args.device)
        name = torch.npu.get_device_name(args.device)
        detected = getattr(torch.npu.get_device_properties(args.device), "cube_core_num", None)
        detected = int(detected) if detected is not None else None
        if detected is not None and args.cores > detected:
            raise ValueError(f"requested {args.cores} cores exceeds detected {detected}")
        peak = args.peak_tflops
        if args.mode == "device" and peak is None:
            if "950PR_9579" not in name or detected != 28:
                raise ValueError("Default 378 TFLOPS requires verified Ascend950PR_9579/28 cores; specify --peak-tflops for this device")
            peak = 378.0
        report["environment"] = {
            "device": name,
            "detected_cube_cores": detected,
            "requested_cores": args.cores,
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "tilelang": tilelang.__version__,
            "tilelang_file": tilelang.__file__,
            "peak_tflops": peak if args.mode == "device" else None,
        }
        folder = Path(__file__).resolve().parent
        source_paths = [Path(__file__).resolve(), folder / "config.py", *sorted((folder / "kernels").glob("*.py"))]
        report["source_sha256"] = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
        torch.npu.matmul.allow_hf32 = False
        save(path, report)

        for case, sizes in cases.items():
            starts, ends, physical_m = group_layout(sizes, MK_ALIGNMENT)
            row = {
                "case": case,
                "sizes": list(sizes),
                "logical_M": sum(sizes),
                "physical_M": physical_m,
                "N": args.N,
                "K": args.K,
                "group_starts": starts,
                "grouped_layout": ends,
                "dtype": "bfloat16",
                "reference": "FP32 per-group matmul, HF32 disabled, converted to BF16",
                "status": "running",
                "phase": "prepare",
            }
            report["cases"].append(row)
            save(path, report)
            row["seed"] = args.seed + (list(CASES).index(case) if case in CASES else 0)
            generator = torch.Generator().manual_seed(row["seed"])
            host_a = torch.randint(-2, 3, (physical_m, args.K), generator=generator).to(torch.bfloat16)
            for start, end, size in zip(starts, ends, sizes):
                host_a[end : start + (size + MK_ALIGNMENT - 1) // MK_ALIGNMENT * MK_ALIGNMENT] = 0
            host_b = torch.randint(-2, 3, (len(sizes), args.N, args.K), generator=generator).to(torch.bfloat16)
            a, b = host_a.to(device), host_b.to(device)
            del host_a, host_b
            d = torch.full((physical_m, args.N), float("nan"), device=device, dtype=torch.bfloat16)
            layout = torch.tensor(ends, device=device, dtype=torch.int32)
            desc = GemmDesc(
                physical_m,
                args.N,
                args.K,
                "bfloat16",
                "bfloat16",
                "bfloat16",
                major_a=Major.K,
                major_b=Major.K,
                gemm_type=GemmType.MGroupedContiguousWithPsumLayout,
                num_groups=len(sizes),
                expected_m=physical_m // len(sizes),
                expected_k=args.K,
                num_cores=args.cores,
                outer_stride_a=args.K,
                outer_stride_b=args.K,
                outer_stride_d=args.N,
                output_alignment=d.data_ptr() % 32,
            )
            config = execution_config(desc, select_gemm_config(desc))
            row["config"] = asdict(config)
            row["phase"] = "compile"
            save(path, report)
            # Static N/K and runtime physical M, matching the public API's default.
            kernel = build_bf16_m_grouped_gemm(None, args.N, args.K, Major.K, "bfloat16", config)
            (output / f"{case}-kernel.txt").write_text(kernel.get_kernel_source(), encoding="utf-8")
            row["phase"] = "accuracy"
            save(path, report)
            kernel(a, b, d, layout)
            torch.npu.synchronize()
            errors = []
            for group, (start, count) in enumerate(zip(starts, sizes)):
                actual = d[start : start + count]
                reference = (a[start : start + count].float() @ b[group].float().T).bfloat16()
                if not torch.isfinite(actual).all().item():
                    raise AssertionError(f"{case} group {group}: NaN/Inf or unwritten output")
                errors.append({"group": group, "max_abs": (actual.float() - reference.float()).abs().max().item()})
                row["errors"] = errors
                save(path, report)
                torch.testing.assert_close(actual, reference, rtol=1e-2, atol=1e-2)
                del actual, reference
            row["accuracy"] = "passed"
            if args.mode == "device":
                row["phase"] = "timing"
                save(path, report)
                for _ in range(args.warmup):
                    kernel(a, b, d, layout)
                torch.npu.synchronize()
                samples = []
                row["latency_ms_samples"] = samples
                for _ in range(args.repeat):
                    begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                    begin.record()
                    for _ in range(args.inner_repeat):
                        kernel(a, b, d, layout)
                    end.record()
                    torch.npu.synchronize()
                    sample = begin.elapsed_time(end) / args.inner_repeat
                    if not math.isfinite(sample) or sample <= 0:
                        raise RuntimeError("Invalid NPU event latency")
                    samples.append(sample)
                    save(path, report)
                median = statistics.median(samples)
                row.update(
                    {
                        "latency_ms_median": median,
                        "latency_ms_mean": statistics.mean(samples),
                        **performance(sizes, args.N, args.K, median, peak),
                    }
                )
                print(
                    f"{case}: {median * 1000:.3f} us, {row['useful_tflops']:.3f} TFLOPS, nominal MFU={row['mfu_nominal_percent']:.2f}%",
                    flush=True,
                )
            else:
                row.update({"latency_ms_median": None, "mfu_nominal_percent": None})
                print(f"{case}: simulator accuracy passed; hardware latency/MFU not measured", flush=True)
            row.update({"status": "completed", "phase": "completed"})
            save(path, report)
            del a, b, d, layout, kernel
        report["status"] = "completed"
        save(path, report)
        print(f"Result: {path}", flush=True)
        return 0
    except Exception:
        report["status"] = "failed"
        report["traceback"] = traceback.format_exc()
        if report["cases"] and report["cases"][-1]["status"] == "running":
            report["cases"][-1]["status"] = "failed"
        save(path, report)
        print(report["traceback"], file=sys.stderr)
        print(f"Saved failure: {path}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
