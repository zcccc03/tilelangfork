"""Shared Ascend 960 batch/group runner. One process per projection."""
import argparse
import csv
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

from bench_960 import main_duration, require_960
from sg_plan import FIXED, M, PROJECTIONS, launch_grid
from verify import DIFF_THRESHOLD, check_accuracy, command, cpu_inputs, metrics, reference


def allocate(sizes, n, k, seed, dev, grouped):
    import torch
    g, total = len(sizes), sum(sizes)
    prefix = (total,) if grouped else (g, M)
    a, b, sa, sb = tensors = (
        torch.empty((*prefix, k), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((g, n, k), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((*prefix, k//32), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((g, n//32, k//32), device=dev, dtype=torch.float8_e8m0fnu),
    )
    out = torch.empty((*prefix, n), device=dev, dtype=torch.bfloat16)
    refs, offset = [], 0
    for i, m in enumerate(sizes):
        cpu = cpu_inputs(m, n, k, seed + i)
        rows = slice(offset, offset + m) if grouped else i
        for dst, idx, src in zip(tensors, (rows, i, rows, i), cpu):
            dst.view(torch.uint8)[idx].copy_(src.view(torch.uint8))
        if m:
            refs.append((i, rows, reference(cpu)))
        offset += m
        del cpu, src
    return tensors, out, refs


def check_scale(packed, raw, repeat):
    import torch
    for i in range(len(raw)):
        got = packed[i].cpu().t().contiguous().view(torch.uint8)
        expected = raw.view(torch.uint8)[i].cpu().repeat_interleave(repeat, dim=0)
        if not torch.equal(got, expected):
            raise AssertionError(f"scale mismatch at index {i}, repeat={repeat}")


def execute(args, folder, row, operations):
    import torch
    import torch_npu
    torch.npu.set_device(args.device)
    import tilelang
    dev = torch.device("npu", args.device)
    sizes, n, k = row["sizes"], row["n"], row["k"]
    name = torch.npu.get_device_name(args.device)
    cores = int(torch.npu.get_device_properties(args.device).cube_core_num)
    row.update(device=name, cores=cores, torch=torch.__version__, torch_npu=torch_npu.__version__,
               tilelang=tilelang.__file__, free_bytes=int(torch.npu.mem_get_info()[0]))
    row["arch"] = require_960(name, cores)
    grid = launch_grid(cores, n, sizes)
    row["plan"] = dict(vars(FIXED), cores=grid)
    tensors, out, refs = allocate(sizes, n, k, args.seed, dev, row["kind"] == "group")
    ops = operations(*tensors, out, sizes, grid)
    row["scale_bytes"] = "pass"
    checks = {}
    for scope in ("full", "cached", "main"):
        out.fill_(float("nan"))
        ops[scope]()
        torch.npu.synchronize()
        errors = [dict(index=i, **metrics(out[rows], ref)) for i, rows, ref in refs]
        row["errors" if scope == "full" else f"{scope}_errors"] = errors
        checks.update({f"{scope}[{e['index']}]": e for e in errors})
    del refs
    check_accuracy(checks)
    row["accuracy"] = "pass"
    if args.bench:
        from benchmark import measure
        measure(ops, folder, row)
        tasks = json.loads((folder / "main/tasks.json").read_text())
        us = main_duration(tasks, row["kind"] + "_1214", grid)
        row.update(main_us=us, main_tflops=2*sum(sizes)*n*k/(us*1e6))


def make_row(kind, key, sizes, seed):
    name, n, k = PROJECTIONS[key]
    shape = [len(sizes), M, n, k] if kind == "batch" else [sum(sizes), n, k]
    return dict(kind=kind, case=key, module=name, shape=shape, g=len(sizes), sizes=sizes,
                total_m=sum(sizes), n=n, k=k, seed=seed, diff_threshold=DIFF_THRESHOLD,
                status="failed")


def worker(args, folder, row, operations):
    row.update(command=sys.argv, commit=command("git", "rev-parse", "HEAD").strip(),
               smi=command("npu-smi", "info"), compiler=command("bisheng", "--version"))
    try:
        execute(args, folder, row, operations)
        row["status"] = "pass"
    except Exception:
        row["exception"] = traceback.format_exc()
        raise
    finally:
        (folder / "result.json").write_text(json.dumps(row, indent=2, default=str))


def run(kind, operations, route=None):
    parser = argparse.ArgumentParser(description=f"Ascend 960 {kind} scaled GEMM")
    parser.add_argument("--cases", "--case", nargs="+", choices=PROJECTIONS,
                        default=list(PROJECTIONS) if route else ["SG01"])
    parser.add_argument("--g", type=int, default=28)
    parser.add_argument("--seed", type=int, default=1214)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    if route:
        parser.add_argument("--m-min", type=int, default=1)
        parser.add_argument("--m-max", type=int, default=M)
    args = parser.parse_args()
    if args.g <= 0:
        parser.error("G must be positive")
    try:
        sizes = route(args.g, args.seed, args.m_min, args.m_max) if route else [M]*args.g
    except ValueError as exc:
        parser.error(str(exc))
    keys = list(dict.fromkeys(args.cases))
    rows = [make_row(kind, key, sizes, args.seed) for key in keys]
    if args.worker:
        worker(args, args.worker, rows[0], operations)
        return 0
    print(f"G={args.g} sizes={sizes} total_m={sum(sizes)}", flush=True)
    if args.list:
        for row in rows:
            print(row["case"], row["module"], "N K", row["n"], row["k"])
        return 0
    root = args.results.resolve() / f"{kind}-G{args.g}-{time.time_ns()}"
    root.mkdir(parents=True)
    print(root, flush=True)
    passed = 0
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as fp:
        fields = ["case", "g", "total_m", "n", "k", "status", "accuracy", "main_us", "main_tflops",
                  "full_event_us", "cached_event_us", "sfa_event_us", "sfb_event_us", "exit"]
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            key = row["case"]
            folder = root / key
            folder.mkdir()
            cmd = [sys.executable, "-B", str(Path(sys.argv[0]).resolve()), "--worker", str(folder),
                   "--case", key, "--g", str(args.g), "--device", str(args.device), "--seed", str(args.seed)]
            if route:
                cmd.extend(["--m-min", str(args.m_min), "--m-max", str(args.m_max)])
            if args.bench:
                cmd.append("--bench")
            print(key, "running", flush=True)
            with (folder / "run.log").open("w") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            (folder / "exit.txt").write_text(str(rc))
            row["exit"] = rc
            result = folder / "result.json"
            if result.is_file():
                row.update(json.loads(result.read_text()))
            if (rc or row.get("accuracy") != "pass" or row["sizes"] != sizes
                    or row["case"] != key or (args.bench and "main_us" not in row)):
                row["status"] = "failed"
            for scope, item in row.get("timing", {}).items():
                if "median_us" in item:
                    row[scope + "_event_us"] = item["median_us"]
            passed += row["status"] == "pass"
            writer.writerow(row)
            fp.flush()
            print(key, row["status"], row.get("main_tflops", ""), folder / "run.log", flush=True)
    print(f"{passed}/{len(rows)} passed", root / "summary.csv")
    return int(passed != len(rows))
