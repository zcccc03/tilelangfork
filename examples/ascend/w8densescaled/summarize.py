"""Pair passing implementations within a single timed run only."""
import argparse
import csv
import json
import math
from pathlib import Path


def summarize(root):
    rows = [json.loads(p.read_text()) for p in sorted(root.glob("*/*/result.json"))]
    passed = {(r["case"], r["impl"]): r for r in rows
              if r["status"] == "pass" and r.get("accuracy") == "pass" and r.get("timing")}
    report = []
    for (key, impl), r in passed.items():
        if impl != "candidate":
            continue
        for other in ("tile", "deep", "stream"):
            base = passed.get((key, other))
            if base is None:
                continue
            for scope in ("full", "cached", "main"):
                a, b = (item["timing"][scope] for item in (r, base))
                if any(len(t["samples_us"]) != 5 or not t["task_count"] for t in (a, b)):
                    continue
                report.append((key, other, scope, a["median_us"], b["median_us"],
                               b["median_us"] / a["median_us"], 2*math.prod(r["shape"])/a["median_us"]/1e6))
    with (root / "pairs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "baseline", "scope", "candidate_us", "baseline_us",
                         "speedup", "candidate_effective_tflops"])
        writer.writerows(report)
    print("recorded", len(rows), "passed and timed", len(passed), "paired scopes", len(report))
    for impl, scope in sorted({(r[1], r[2]) for r in report}):
        values = [(r[5], r[0]) for r in report if r[1:3] == (impl, scope)]
        print(impl, scope, len(values), "geomean", math.exp(sum(math.log(x) for x, _ in values)/len(values)),
              "worst", min(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    summarize(parser.parse_args().run)
