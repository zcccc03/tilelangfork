"""Validate five upstream cases plus user F06/F07, then optionally time on NPU."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

from tile_plan import kernel_configuration, kernel_schedule, make_group_plans, make_tile_segments, resolve_core_count, run_configuration_id
from check_l0b import check_l0b_bounds
from collect_profile import add_profile_arguments, collect_profiles
from benchmark_metrics import nominal_compute_peak, timing_metrics, timing_summary

CASES = {
    "F01": (64,),
    "F02": (64, 128, 256),
    "F03": (63,),
    "F04": (100, 200, 300, 400),
    "F05": (63, 77, 111, 280),
    "F06": (256, 256),
    "F07": (
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
    ),
}
CASE_DIMENSIONS = {name: {"K": 8192, "N": 8192} for name in CASES}
CASE_DIMENSIONS["F06"] = {"K": 256, "N": 4}
CASE_DIMENSIONS["F07"] = {"K": 7168, "N": 4096}
CANDIDATE_ID = "group3-v010-bf16"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_report(path, report):
    temporary = path.with_suffix(".pending.json")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def git_revision(directory):
    try:
        return subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-cases", action="store_true", help="list shapes without importing TileLang/torch")
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--output", type=Path, help="new result directory; existing directories are rejected")
    parser.add_argument("--bench", action="store_true", help="time only after every selected case passes accuracy")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cores", type=int, default=28)
    parser.add_argument("--stages", type=int, choices=[1, 2], default=2)
    parser.add_argument("--l0-slots", type=int, choices=[1, 2], default=2, help="2: v009; 1: same-source control")
    parser.add_argument(
        "--route-policy",
        choices=["auto", "v008", "v007", "panel256"],
        default="auto",
        help="auto: F02 L1 three-slot prefetch; v008: two-slot tail control; v007: no tail split; panel256: force v006 for wide-N; F06/F07 retain specialized routes",
    )
    parser.add_argument(
        "--task-order",
        choices=["balanced", "linear"],
        default="balanced",
        help="wave rotation from static input-work model; linear is a same-tile control",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--inner-repeat", type=int, default=10)
    add_profile_arguments(parser)
    args = parser.parse_args()
    selected = list(CASES) if args.case == "all" else [args.case]
    case_configs = {
        name: kernel_configuration(
            CASES[name],
            args.route_policy,
            args.task_order,
            k=CASE_DIMENSIONS[name]["K"],
            n=CASE_DIMENSIONS[name]["N"],
            cores=args.cores,
            stages=args.stages,
        )
        for name in selected
    }
    if args.list_cases:
        print("case | G | M_g | M_total | K | N | dtype | route | L1 M/N/K")
        for name in selected:
            cfg = case_configs[name]
            K, N = CASE_DIMENSIONS[name]["K"], CASE_DIMENSIONS[name]["N"]
            print(
                f"{name} | {len(CASES[name])} | {list(CASES[name])} | {sum(CASES[name])} | {K} | {N} | bfloat16 | {cfg['route']} | {cfg['l1_m']}/{cfg['l1_n']}/{cfg['l1_k']}"
            )
        return 0
    if args.cores <= 0 or args.device < 0 or args.warmup < 0 or args.repeat <= 0 or args.inner_repeat <= 0:
        parser.error("invalid device/cores or timing counts")
    if args.profile_plan_only and args.profile == "none":
        parser.error("--profile-plan-only requires --profile device or simulator")
    if args.profile != "none" and args.bench:
        parser.error("profiling and --bench are separate runs; profile overhead is not benchmark latency")
    if not 1 <= args.profile_launch_count <= 5000 or not 1 <= args.sim_timeout <= 2880:
        parser.error("invalid profiler launch count or simulator timeout")

    output = args.output or Path("group3-results") / f"{CANDIDATE_ID}-{time.time_ns()}"
    output = output.resolve()
    if args.profile != "none":
        return collect_profiles(
            args, {name: {"sizes": CASES[name], **CASE_DIMENSIONS[name]} for name in selected}, output, Path(__file__), CANDIDATE_ID
        )
    output.mkdir(parents=True, exist_ok=False)
    # Set before importing TileLang. Keep every run's mutable JIT cache private.
    os.environ["TILELANG_CACHE_DIR"] = str(output / "cache")
    report = {
        "schema": "group3/manual-device-result@1",
        "candidate_id": CANDIDATE_ID,
        "configuration_id": run_configuration_id(CANDIDATE_ID, args.route_policy, args.task_order, args.l0_slots, args.stages, args.cores),
        "parent_candidate_id": "group3-v009",
        "kernel_candidate_id": "group3-v010-bf16",
        "reporting_revision": "mfu-output-r1",
        "kernel_configuration": {"route_policy": args.route_policy, "per_case": case_configs},
        "source_sha256": {
            p: digest(Path(__file__).with_name(p))
            for p in ("grouped_gemm.py", "run.py", "tile_plan.py", "check_l0b.py", "collect_profile.py", "benchmark_metrics.py")
        },
        "upstream_base": "20f39b93c48fd98b930fac68adfe2b2ccbebebe9",
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "python": sys.version,
        "host": platform.node(),
        "timing": "NPU event batch elapsed / inner-repeat; may include host submission gaps; no reference/allocation/compilation",
        "timing_comparison": "cross-run descriptive only; controlled paired measurements needed for optimization claims",
        "row_mismatch_diagnostic": "FP32 abs diff > atol + rtol * abs(reference); assert_close is authoritative",
        "status": "running",
        "cases": [],
    }
    report_path = output / "result.json"
    save_report(report_path, report)
    try:
        import torch
        import torch_npu
        import tilelang
        from grouped_gemm import grouped_gemm

        torch.npu.set_device(args.device)
        if not torch.npu.is_available():
            raise RuntimeError("Ascend NPU is unavailable")
        if "950" not in torch.npu.get_device_name(args.device):
            raise RuntimeError("This candidate is intended for Ascend 950; check the selected device")
        # The independent reference must accumulate in FP32 without HF32.
        torch.npu.matmul.allow_hf32 = False
        properties = torch.npu.get_device_properties(args.device)
        detected_cores = getattr(properties, "cube_core_num", None)
        if detected_cores is not None:
            detected_cores = int(detected_cores)
        report["environment"] = {
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "tilelang": getattr(tilelang, "__version__", "unknown"),
            "tilelang_file": str(Path(tilelang.__file__).resolve()),
            "tilelang_git_head": git_revision(Path(tilelang.__file__).resolve().parent),
            "runner_git_head": git_revision(Path(__file__).parent),
            "device_name": torch.npu.get_device_name(args.device),
            "ASCEND_HOME_PATH": os.environ.get("ASCEND_HOME_PATH", "unknown"),
            "ASCEND_OPP_PATH": os.environ.get("ASCEND_OPP_PATH", "unknown"),
            "TILELANG_DEFAULT_TARGET": os.environ.get("TILELANG_DEFAULT_TARGET", "default"),
            "allow_hf32": torch.npu.matmul.allow_hf32,
            "requested_cube_cores": args.cores,
            "detected_cube_cores": detected_cores,
            "user_reported_cube_cores": 28,
            "core_limit_source": "device_properties" if detected_cores is not None else "user_report",
            "driver_cann_exact_versions": "not_auto_detected; attach npu-smi and CANN version with results",
        }
        save_report(report_path, report)
        requested_cores, core_limit = resolve_core_count(args.cores, detected_cores)
        report["environment"]["effective_core_limit"] = core_limit
        report["compute_peak"] = nominal_compute_peak(report["environment"]["device_name"], core_limit)
        report["compute_peak"]["physical_core_count_source"] = report["environment"]["core_limit_source"]
        kernels = {}

        def inputs(name):
            # Per-case seed is independent of the selected case subset/order.
            seed = args.seed + list(CASES).index(name)
            torch.manual_seed(seed)
            torch.npu.manual_seed_all(seed)
            K, N = CASE_DIMENSIONS[name]["K"], CASE_DIMENSIONS[name]["N"]
            a = torch.randn(sum(CASES[name]), K, device="npu", dtype=torch.bfloat16)
            b = torch.randn(len(CASES[name]), K, N, device="npu", dtype=torch.bfloat16)
            c = torch.full((sum(CASES[name]), N), float("nan"), device="npu", dtype=torch.bfloat16)
            return a, b, c

        # Finish all required accuracy checks before the first timing sample.
        for name in selected:
            config = case_configs[name]
            K, N = CASE_DIMENSIONS[name]["K"], CASE_DIMENSIONS[name]["N"]
            record = {
                "case": name,
                "sizes": list(CASES[name]),
                "K": K,
                "N": N,
                "dtype": "bfloat16",
                "compilation": "running",
                "execution": "not_run",
                "accuracy": "not_run",
                "kernel_configuration": config,
                "launch_cube_cores": min(
                    requested_cores, make_group_plans(CASES[name], config["l1_m"], (N + config["l1_n"] - 1) // config["l1_n"])[-1].task_end
                ),
                "static_segments": [segment._asdict() for segment in make_tile_segments(CASES[name], config["l1_m"])],
                "group_plans": [
                    plan._asdict() for plan in make_group_plans(CASES[name], config["l1_m"], (N + config["l1_n"] - 1) // config["l1_n"])
                ],
                "panel_schedule": kernel_schedule(CASES[name], requested_cores, args.route_policy, args.task_order, N, K),
            }
            if config["route"] in ("panel256-tail-v008", "panel256-tail-v009"):
                record["base_group_plans"] = record.pop("group_plans")
                record["launch_cube_cores"] = record["panel_schedule"]["launch_cores"]
            report["cases"].append(record)
            save_report(report_path, report)
            program = grouped_gemm(
                CASES[name],
                K,
                N,
                block_M=config["block_m"],
                block_N=config["block_n"],
                block_K=config["l0_k"],
                num_cores=args.cores,
                num_stages=args.stages,
                l0_slots=args.l0_slots,
                l1_M=config["l1_m"],
                l1_N=config["l1_n"],
                l1_K=config["l1_k"],
                task_order=args.task_order,
                route_policy=args.route_policy,
            )
            if config["route"] == "n4-cube-ub":
                with tilelang.tvm.target.Target("ascend"):
                    kernel = tilelang.compile(program, target="ascend", out_idx=None)
            else:
                kernel = tilelang.compile(program, out_idx=None)
            record["compilation"] = "passed"
            kernels[name] = kernel
            # Keep available generated device source alongside its input hashes.
            source = kernel.get_kernel_source()
            (output / f"{name}-kernel.txt").write_text(source, encoding="utf-8")
            record["generated_source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
            record["l0b_resource_check"] = "running"
            save_report(report_path, report)
            record["l0b_address_bounds"] = check_l0b_bounds(source, block_k=config["l0_k"], block_n=config["block_n"])
            record["l0b_resource_check"] = "passed"
            a, b, c = inputs(name)
            record["execution"] = "running"
            save_report(report_path, report)
            kernel(a, b, c)
            torch.npu.synchronize()
            record["execution"] = "passed"
            record["accuracy"] = "running"
            save_report(report_path, report)
            if not torch.isfinite(c).all().item():
                raise AssertionError(f"{name}: output contains NaN/Inf (including unwritten sentinel)")
            start = 0
            errors = []
            for g, count in enumerate(CASES[name]):
                reference = (a[start : start + count].float() @ b[g].float()).to(dtype=c.dtype)
                actual = c[start : start + count]
                delta = (actual.float() - reference.float()).abs()
                worst = int(delta.argmax().item())
                errors.append({"group": g, "max_abs": delta.max().item(), "row": worst // N, "col": worst % N})
                errors[-1]["actual_at_worst"] = actual[worst // N, worst % N].item()
                errors[-1]["reference_at_worst"] = reference[worst // N, worst % N].item()
                mismatch = delta > (1e-2 + 1e-2 * reference.float().abs())
                errors[-1]["mismatched_elements_by_row"] = mismatch.sum(dim=1).cpu().tolist()
                record["errors"] = errors
                save_report(report_path, report)
                torch.testing.assert_close(actual, reference, rtol=1e-2, atol=1e-2)
                start += count
                del reference, actual, delta, mismatch
            record["accuracy"] = "passed"
            save_report(report_path, report)
            print(f"{name}: accuracy passed; max_abs={max(e['max_abs'] for e in errors):.6g}", flush=True)
            del a, b, c

        if args.bench:
            import statistics

            for name in selected:
                K, N = CASE_DIMENSIONS[name]["K"], CASE_DIMENSIONS[name]["N"]
                kernel = kernels[name]
                a, b, c = inputs(name)
                for _ in range(args.warmup):
                    kernel(a, b, c)
                torch.npu.synchronize()
                samples = []
                record = next(item for item in report["cases"] if item["case"] == name)
                record["latency_ms_samples"] = samples
                for _ in range(args.repeat):
                    begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                    begin.record()
                    for _ in range(args.inner_repeat):
                        kernel(a, b, c)
                    end.record()
                    torch.npu.synchronize()
                    elapsed = begin.elapsed_time(end) / args.inner_repeat
                    if not math.isfinite(elapsed) or elapsed <= 0:
                        raise RuntimeError("nonfinite or nonpositive event duration; timing is invalid")
                    samples.append(elapsed)
                    save_report(report_path, report)
                record["latency_ms_median"] = statistics.median(samples)
                record["latency_ms_mean"] = statistics.mean(samples)
                metrics = timing_metrics(CASES[name], K, N, record["latency_ms_median"], record["latency_ms_mean"], report["compute_peak"])
                record.update(metrics)
                # Persist latency and derived metrics together before printing.
                save_report(report_path, report)
                print(timing_summary(name, record["latency_ms_median"], metrics), flush=True)
                del a, b, c
        report["status"] = "completed"
        save_report(report_path, report)
        print(f"Result: {report_path}", flush=True)
        return 0
    except Exception:
        report["status"] = "failed"
        report["traceback"] = traceback.format_exc()
        for record in report["cases"]:
            if record.get("l0b_resource_check") == "running":
                record["l0b_resource_check"] = "failed"
            if record["compilation"] == "running":
                record["compilation"] = "failed"
            if record.get("execution") == "running":
                record["execution"] = "failed"
            if record["accuracy"] == "running":
                record["accuracy"] = "failed"
        save_report(report_path, report)
        print(report["traceback"], file=sys.stderr, flush=True)
        print(f"Saved failure: {report_path}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
