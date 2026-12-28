"""Run all 1214 dense A8W8 projections. Usage: python bench_nk.py --device 0"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from bench_960 import main_duration
from sg_plan import M, PROJECTIONS


def worker():
    from benchmark import measure
    from verify import run
    key = sys.argv[2]
    _, n, k = PROJECTIONS[key]
    del sys.argv[1:3]
    accuracy = "--accuracy-only" in sys.argv
    if accuracy:
        sys.argv.remove("--accuracy-only")
    run(None if accuracy else measure, cases=[(key, M, n, k)])


def aggregate(root, keys, accuracy=False):
    rows = []
    for key in keys:
        name, n, k = PROJECTIONS[key]
        row = dict(case=key, module=name, M=M, N=n, K=k, status="failed",
                   accuracy="", max_abs="", rel_l2="", main_us="", main_tflops="",
                   full_event_us="", cached_event_us="", sfa_event_us="", sfb_event_us="",
                   error="", log=f"{key}/run.log")
        try:
            folder = root / key
            files = list(folder.glob(("check-" if accuracy else "bench-") + "*/*/candidate/result.json"))
            if len(files) != 1:
                raise ValueError("expected one result.json, see run.log")
            result = json.loads(files[0].read_text())
            row["accuracy"] = result.get("accuracy", "unverified")
            if result["errors"]:
                for field in ("max_abs", "rel_l2"):
                    row[field] = max(err[field] for err in result["errors"].values())
            if result["status"] != "pass":
                raise RuntimeError(result.get("exception", "failed").strip().splitlines()[-1])
            if (folder / "exit.txt").read_text().strip() != "0":
                raise RuntimeError("worker exited abnormally")
            if result["shape"] != [M, n, k] or row["accuracy"] != "pass":
                raise ValueError("shape or accuracy mismatch")
            if accuracy:
                row["status"] = "pass"
                rows.append(row)
                continue
            tasks = json.loads((files[0].parent / "main/tasks.json").read_text())
            us = main_duration(tasks, "dense_1214", result["plan"]["cores"])
            for scope in ("full", "cached", "sfa", "sfb"):
                row[scope + "_event_us"] = result["timing"][scope]["median_us"]
            row.update(status="pass", main_us=us, main_tflops=round(2*M*n*k/(us*1e6), 3))
        except Exception as exc:
            row["error"] = str(exc)
        rows.append(row)
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1214)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--cases", nargs="+", choices=PROJECTIONS, default=list(PROJECTIONS))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--accuracy-only", action="store_true")
    args = parser.parse_args()
    keys = list(dict.fromkeys(args.cases))
    if args.list:
        for key in keys:
            name, n, k = PROJECTIONS[key]
            print(key, name, M, n, k, "SFA", (M, k//32), "SFB", (n//32, k//32))
        return
    root = args.results.resolve() / f"nk-{time.time_ns()}"
    root.mkdir(parents=True)
    print(root, flush=True)
    for i, key in enumerate(keys):
        folder = root / key
        folder.mkdir()
        print(f"[{i+1}/{len(keys)}] {key} {PROJECTIONS[key]}", flush=True)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", key,
               "--device", str(args.device), "--seed", str(args.seed),
               "--impl", "candidate", "--results", str(folder)]
        if args.accuracy_only:
            cmd.append("--accuracy-only")
        with (folder / "run.log").open("w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        (folder / "exit.txt").write_text(str(rc))
        rows = aggregate(root, keys[:i+1], args.accuracy_only)
        r = rows[-1]
        print(r["status"], "accuracy only" if args.accuracy_only else f"{r['main_us']} us {r['main_tflops']} TFLOPS",
              r["error"], flush=True)
    passed = sum(r["status"] == "pass" for r in rows)
    print(f"{passed}/{len(keys)} passed", root / "summary.csv")
    return int(passed != len(keys))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker()
    else:
        sys.exit(main())
