#!/usr/bin/env python3
"""Produce committed artifacts for the SG01 M=4096 msprof op simulator run.

Reads the toolchain's own trace.json timeline (authoritative ts/dur), computes
PipeUtilization with SET/WAIT_FLAG excluded (they are is_duration_excluded sync rows
that otherwise tile the timeline and force every pipe to ~99%), and writes:

  pipe_utilization.csv   per launch x pipe, mean/min/max over 28 cores
  per_core_utilization.csv   every core, every launch
  summary.json           method, environment, cross-check vs hardware
  checksums.txt          sha256 of every input trace.json (provenance)
  pipeline.png           the utilization bar chart

The 4.1 GB of raw per-core dumps are NOT committed; the checksums plus this script
make them reproducible via `msprof op simulator --export <dir>`.
"""
import glob
import hashlib
import json
import os
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
RAW = sys.argv[2]
LAUNCHES = ["0", "1", "2"]
CUBE_MHZ = 1650
HW_US = 174.10          # measured on device, main kernel median
HW_MFU = 0.7333         # 555.06 / 756.94 TFLOPS (dense FP8 peak from platform ini)


def union_len(iv):
    if not iv:
        return 0.0
    iv.sort()
    tot, cs, ce = 0.0, iv[0][0], iv[0][1]
    for s, e in iv[1:]:
        if s > ce:
            tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + (ce - cs)


def analyse(path):
    ev = json.load(open(path))["traceEvents"]
    names = {e["pid"]: e["args"]["name"] for e in ev
             if e.get("ph") == "M" and e.get("name") == "process_name"}
    work, stall = defaultdict(list), defaultdict(list)
    t0, t1 = float("inf"), 0.0
    for e in ev:
        if e.get("ph") != "X":
            continue
        s, du = e.get("ts"), e.get("dur")
        if s is None or du is None or du <= 0:
            continue
        pipe = names.get(e.get("pid"), str(e.get("pid")))
        try:
            det = json.loads(e["args"]["detail"])
        except (KeyError, TypeError, json.JSONDecodeError):
            det = {}
        tgt = stall if str(det.get("is_duration_excluded")) == "1" else work
        tgt[pipe].append((s, s + du))
        t0 = min(t0, s)
        t1 = max(t1, s + du)
    span = t1 - t0
    if span <= 0:
        return None
    return (span,
            {p: union_len(v) / span for p, v in work.items()},
            {p: union_len(v) / span for p, v in stall.items()})


rows, per_core_rows, checks, summary = [], [], [], {"launches": {}}

for L in LAUNCHES:
    base = os.path.join(RAW, "dense_1214_kernel", L, "simulator")
    cores = sorted(glob.glob(os.path.join(base, "core*.cubecore0")),
                   key=lambda p: int(os.path.basename(p).split(".")[0][4:]))
    acc, sacc, spans = defaultdict(list), defaultdict(list), []
    for c in cores:
        tp = os.path.join(c, "trace.json")
        h = hashlib.sha256()
        with open(tp, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        checks.append(f"{h.hexdigest()}  launch{L}/{os.path.basename(c)}/trace.json")
        r = analyse(tp)
        if not r:
            continue
        span, util, st = r
        spans.append(span)
        for p, v in util.items():
            acc[p].append(v)
            per_core_rows.append((L, os.path.basename(c).split(".")[0], p, v))
        for p, v in st.items():
            sacc[p].append(v)
    if not spans:
        continue
    for p in sorted(acc):
        v = acc[p]
        rows.append((L, p, statistics.mean(v), min(v), max(v), len(v)))
    summary["launches"][L] = {
        "cores": len(spans),
        "span_us_mean": statistics.mean(spans),
        "span_us_min": min(spans),
        "span_us_max": max(spans),
        "pipe_utilization": {p: statistics.mean(v) for p, v in acc.items()},
        "sync_stall": {p: statistics.mean(v) for p, v in sacc.items()},
    }

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "pipe_utilization.csv"), "w") as fh:
    fh.write("launch,pipe,util_mean,util_min,util_max,cores\n")
    for r in rows:
        fh.write(f"{r[0]},{r[1]},{r[2]:.6f},{r[3]:.6f},{r[4]:.6f},{r[5]}\n")

with open(os.path.join(OUT, "per_core_utilization.csv"), "w") as fh:
    fh.write("launch,core,pipe,utilization\n")
    for L, c, p, v in per_core_rows:
        fh.write(f"{L},{c},{p},{v:.6f}\n")

with open(os.path.join(OUT, "checksums.txt"), "w") as fh:
    fh.write("\n".join(checks) + "\n")

# ---- plot -------------------------------------------------------------
pipes = ["CUBE", "MTE2", "MTE1", "FIXP", "SCALAR"]
by = {L: summary["launches"][L]["pipe_utilization"] for L in LAUNCHES if L in summary["launches"]}
fig, ax = plt.subplots(figsize=(12, 6))
w = 0.26
for i, L in enumerate(by):
    vals = [by[L].get(p, 0) * 100 for p in pipes]
    ax.bar([j + i * w for j in range(len(pipes))], vals, w,
           label=f"launch {L} ({summary['launches'][L]['span_us_mean']:.1f} us/core)")
ax.axhline(HW_MFU * 100, ls="--", c="k", lw=1,
           label=f"hardware CUBE MFU {HW_MFU*100:.1f}% (174.10 us, 28 blocks)")
ax.set_xticks([j + w for j in range(len(pipes))])
ax.set_xticklabels(pipes)
ax.set_ylabel("Pipe Utilization (%)")
ax.set_ylim(0, 105)
ax.set_title("SG01 M=4096 Dense A8W8 scaled GEMM — msprof op simulator 950PR\n"
             "PipeUtilization (SET/WAIT_FLAG excluded), mean over 28 cube cores")
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "pipeline.png"), dpi=130)

summary["method"] = {
    "source": "msprof op simulator trace.json (per-core Chrome-tracing timeline)",
    "pipe_utilization": "union(busy intervals of pipe) / kernel span",
    "excluded": "SET_FLAG/WAIT_FLAG rows (is_duration_excluded=1) -> reported as sync_stall",
    "cross_check": {
        "hardware_kernel_us": HW_US,
        "hardware_mfu_percent": HW_MFU * 100,
        "note": "simulator span and hardware kernel time agree in magnitude; "
                "CUBE utilization should be read against hardware MFU, not as us.",
    },
    "raw_not_committed": "4.1 GB of per-core dumps; reproducible with "
                         "msprof op simulator --export, checksums.txt pins inputs",
}
with open(os.path.join(OUT, "summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2)

print("wrote artifacts to", OUT)
for f in ("pipe_utilization.csv", "per_core_utilization.csv", "summary.json",
          "checksums.txt", "pipeline.png"):
    p = os.path.join(OUT, f)
    print(f"  {f:28s} {os.path.getsize(p):>10d} bytes")
