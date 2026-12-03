"""Separate profiler processes with durable, per-case raw output and receipts."""

import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import traceback
from tile_plan import kernel_configuration, kernel_schedule, run_configuration_id

DEVICE_METRICS = "Default,PipeTimeline,Occupancy,Roofline,Memory"
SIMULATOR_METRICS = "PipeUtilization,ResourceConflictRatio"


def add_profile_arguments(parser):
    parser.add_argument("--profile", choices=["none", "device", "simulator"], default="none")
    parser.add_argument("--profile-plan-only", action="store_true", help="write commands only; no tool/device imports or execution")
    parser.add_argument("--profiler-command", choices=["msprof", "msopprof"], default="msprof")
    parser.add_argument("--kernel-name", default="main_kernel", help="real generated entry name; tool may prefix-match")
    parser.add_argument("--profile-launch-count", type=int, default=1)
    parser.add_argument("--soc-version", default="Ascend950PR_9579", help="simulator model; check installed models")
    parser.add_argument("--sim-timeout", type=int, default=60, help="simulator application timeout in minutes")


def write_json(path, data):
    temporary = path.with_suffix(".pending.json")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def tool_prefix(args):
    prefix = [args.profiler_command]
    if args.profiler_command == "msprof":
        prefix.append("op")
    if args.profile == "simulator":
        prefix.append("simulator")
    return prefix


def profile_command(args, case, folder, runner):
    metrics = DEVICE_METRICS if args.profile == "device" else SIMULATOR_METRICS
    command = tool_prefix(args) + [
        f"--aic-metrics={metrics}",
        f"--kernel-name={args.kernel_name}",
        f"--launch-count={args.profile_launch_count}",
        f"--output={folder / 'tool'}",
    ]
    if args.profile == "device":
        command += ["--replay-mode=kernel", "--warm-up=0"]
    else:
        command += [f"--soc-version={args.soc_version}", "--dump=true", f"--timeout={args.sim_timeout}"]
    # A fresh process runs exactly one case and no benchmark/warmup loop.
    # Random input/NaN fill precede the target, and FP32 references follow it.
    # Kernel-name filtering selects the generated target, not those helpers.
    return command + [
        sys.executable,
        str(runner.resolve()),
        "--case",
        case,
        "--output",
        str(folder / "validation"),
        "--cores",
        str(args.cores),
        "--stages",
        str(args.stages),
        "--l0-slots",
        str(args.l0_slots),
        "--seed",
        str(args.seed),
        "--device",
        str(args.device),
        "--task-order",
        args.task_order,
        "--route-policy",
        args.route_policy,
    ]


def check_capabilities(help_text, args):
    required = ["--kernel-name", "--aic-metrics", "--launch-count", "--output"]
    metrics = DEVICE_METRICS if args.profile == "device" else SIMULATOR_METRICS
    required += metrics.split(",")
    required += ["--replay-mode", "--warm-up"] if args.profile == "device" else ["--soc-version", "--dump", "--timeout"]
    missing = [token for token in required if not re.search(r"(?<![\w-])" + re.escape(token) + r"(?![\w-])", help_text)]
    if missing:
        raise RuntimeError(
            "profiler help does not advertise required features: "
            + ", ".join(missing)
            + "; requested metrics were preserved. Check/install a compatible tool; no reduced-metric fallback was run."
        )


def inventory(root):
    result = []
    if not root.exists():
        return result
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            result.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    return result


def collect_profiles(args, cases, output, runner, candidate):
    output.mkdir(parents=True, exist_ok=False)
    source_hashes = {
        name: hashlib.sha256(runner.with_name(name).read_bytes()).hexdigest()
        for name in ("grouped_gemm.py", "run.py", "tile_plan.py", "check_l0b.py", "collect_profile.py", "benchmark_metrics.py")
    }
    report = {
        "schema": "group3/profile-collection@1",
        "candidate_id": candidate,
        "configuration_id": run_configuration_id(candidate, args.route_policy, args.task_order, args.l0_slots, args.stages, args.cores),
        "kernel_configuration": {
            "route_policy": args.route_policy,
            "per_case": {
                case: kernel_configuration(
                    spec["sizes"], args.route_policy, args.task_order, k=spec["K"], n=spec["N"], cores=args.cores, stages=args.stages
                )
                for case, spec in cases.items()
            },
        },
        "mode": args.profile,
        "source_sha256": source_hashes,
        "plan_only": args.profile_plan_only,
        "status": "planning",
        "cases": [],
        "scope": "diagnostic replay; not benchmark latency; file presence does not prove metric/target coverage",
        "launch_selection": "kernel prefix filter; first matching target; inspect actual captured kernel and core coverage",
    }
    report_path = output / "collection.json"
    for case in cases:
        folder = output / "profiles" / args.profile / case
        folder.mkdir(parents=True)
        argv = profile_command(args, case, folder, runner)
        record = {
            "case": case,
            "dtype": "bfloat16",
            "sizes": list(cases[case]["sizes"]),
            "K": cases[case]["K"],
            "N": cases[case]["N"],
            "kernel_configuration": report["kernel_configuration"]["per_case"][case],
            "task_schedule": kernel_schedule(
                cases[case]["sizes"], args.cores, args.route_policy, args.task_order, cases[case]["N"], cases[case]["K"]
            ),
            "argv": argv,
            "shell_display": shlex.join(argv),
            "status": "planned",
        }
        report["cases"].append(record)
        write_json(folder / "command.json", record)
        print(record["shell_display"], flush=True)
    write_json(report_path, report)
    if args.profile_plan_only:
        report["status"] = "planned_not_run"
        write_json(report_path, report)
        return 0
    try:
        if not shutil.which(args.profiler_command):
            raise FileNotFoundError(f"profiler not found: {args.profiler_command}")
        help_run = subprocess.run(tool_prefix(args) + ["--help"], capture_output=True, text=True, timeout=30)
        help_text = help_run.stdout + help_run.stderr
        (output / "profiler-help.txt").write_text(help_text, encoding="utf-8")
        if help_run.returncode:
            raise RuntimeError(f"profiler --help failed: {help_run.returncode}")
        check_capabilities(help_text, args)
        version = subprocess.run(tool_prefix(args) + ["--version"], capture_output=True, text=True, timeout=30)
        (output / "profiler-version.txt").write_text(version.stdout + version.stderr, encoding="utf-8")
        report["tool_version_exit_code"] = version.returncode
        report["status"] = "running"
        write_json(report_path, report)
        for record in report["cases"]:
            folder = output / "profiles" / args.profile / record["case"]
            record["status"] = "running"
            write_json(report_path, report)
            with (folder / "profiler.log").open("w", encoding="utf-8") as log:
                done = subprocess.run(record["argv"], stdout=log, stderr=subprocess.STDOUT)
            record["exit_code"] = done.returncode
            record["raw_files"] = inventory(folder / "tool")
            validation = folder / "validation/result.json"
            if validation.exists():
                child = json.loads(validation.read_text(encoding="utf-8"))
                if child.get("source_sha256") != source_hashes:
                    raise RuntimeError("profile worker source changed during collection")
                if child.get("configuration_id") != report["configuration_id"]:
                    raise RuntimeError("profile worker configuration does not match the collection plan")
                if len(child.get("cases", [])) != 1 or child["cases"][0].get("case") != record["case"]:
                    raise RuntimeError("profile worker case does not match the requested target")
                if any(child["cases"][0].get(key) != record[key] for key in ("sizes", "K", "N", "dtype")):
                    raise RuntimeError("profile worker dimensions do not match the collection plan")
                actual = child["cases"][0].get("kernel_configuration")
                declared = child.get("kernel_configuration", {}).get("per_case", {}).get(record["case"])
                if actual != record["kernel_configuration"] or declared != actual:
                    raise RuntimeError("profile worker shape route does not match the collection plan")
                if child["cases"][0].get("panel_schedule") != record["task_schedule"]:
                    raise RuntimeError("profile worker task schedule does not match the collection plan")
                if child["cases"][0].get("accuracy") != "passed":
                    raise RuntimeError("profile worker did not pass accuracy")
                record["validation_status"] = child["status"]
                record["validation_cases"] = [
                    {k: c.get(k) for k in ("case", "compilation", "execution", "accuracy")} for c in child.get("cases", [])
                ]
            if done.returncode:
                raise RuntimeError(f"{record['case']}: profiler failed ({done.returncode}); see {folder / 'profiler.log'}")
            if record.get("validation_status") != "completed" or not record["raw_files"]:
                raise RuntimeError(f"{record['case']}: missing successful validation or profiler output")
            record["status"] = "files_saved_pending_review"
            write_json(report_path, report)
        report["status"] = "files_saved_pending_review"
        write_json(report_path, report)
        return 0
    except Exception:
        report["status"] = "failed"
        report["traceback"] = traceback.format_exc()
        for record in report["cases"]:
            if record["status"] == "running":
                record["status"] = "failed"
        write_json(report_path, report)
        print(report["traceback"], file=sys.stderr, flush=True)
        return 1
