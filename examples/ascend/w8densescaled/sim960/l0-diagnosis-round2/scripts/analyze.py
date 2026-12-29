"""Build summary.csv / analysis/*.md for the round-2 L0 diagnosis from the experiment artefacts."""
import csv
import glob
import json
import os
import re

R2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # this file lives in <round2>/shim/
EXPS = [e for e in ("B2", "A1", "S2", "baseline-L0-2", "baseline-L0-1") if os.path.isdir(f"{R2}/{e}/runs")]
os.makedirs(f"{R2}/analysis", exist_ok=True)


def load_diag(e):
    p = f"{R2}/{e}/diag.json"
    return json.load(open(p)) if os.path.exists(p) else None


def load_bench(e):
    s = sorted(glob.glob(f"{R2}/{e}/runs/group-G2-*/summary.csv"))
    if not s:
        return None
    rows = list(csv.DictReader(open(s[-1])))
    r = rows[-1]
    out = dict(status=r.get("status"), accuracy=r.get("accuracy"), exit=r.get("exit"), path=os.path.dirname(s[-1]))
    rj = os.path.join(os.path.dirname(s[-1]), "SG05", "result.json")
    if os.path.exists(rj):
        d = json.load(open(rj))
        out["device"] = d.get("device")
        out["cores"] = d.get("cores")
        out["scale_bytes"] = d.get("scale_bytes")
        out["scopes"] = {k: d.get(k) for k in ("errors", "cached_errors", "main_errors")}
        ex = d.get("exception")
        out["exception_tail"] = ex.strip().splitlines()[-1][:200] if ex else None
    return out


def src_constants(e):
    p = sorted(glob.glob(f"{R2}/{e}/src/*group_1214_kernel.asc"))
    if not p:
        return {}
    t = open(p[-1]).read()
    c = {}
    m = re.search(r"\(\(__ca__ fp8_e4_t\*\)la \+ \(j \* (\d+)\)\)", t) or re.search(r"asc_copy_l12l0a\(\(\(__ca__ fp8_e4_t\*\)la\)", t)
    c["j_off"] = int(m.group(1)) if (m and m.lastindex) else 0
    m = re.search(r"__ca__ fp8_e4_t \*la = \(__ca__ fp8_e4_t \*\)(\d+);", t)
    c["la_base"] = int(m.group(1)) if m else 0
    c["l1_sf"] = [int(v) for x in re.findall(r"fa_version_counter_1 & \(int64_t\)1\)\) \* (\d+)\) \+ (\d+)\)", t) for v in x]
    m = re.search(r"asc_mmad_mx\(.*?, (\d+), (\d+), (\d+), 0, 1, 0,", t)
    c["mmad"] = (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    c["has_sync_pipe"] = "asc_sync_pipe(PIPE_M)" in t
    c["serial_event"] = "asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2))" in t
    m = re.search(r"__cc__ float \*acc", t); c["acc0"] = bool(m)
    return c


def warnings(e):
    hits = {}
    for f in [f"{R2}/{e}/diag.txt", f"{R2}/{e}/bench.txt"]:
        if not os.path.exists(f):
            continue
        for line in open(f, errors="replace"):
            if "DRVSTUB_LOG" in line:
                continue
            for k in ("underflow", "overflow", "illegal", "Checkpoint", "fault", "ERR9999"):
                if k.lower() in line.lower():
                    hits[k] = hits.get(k, 0) + 1
    return hits


def trace_overlap(e):
    p = f"{R2}/{e}/trace_overlap.txt"
    if not os.path.exists(p):
        return "n/a"
    m = re.search(r"MTE1 overlapping MMAD: ([0-9.]+)us \(([0-9.]+)% of MTE1", open(p).read())
    return f"{m.group(2)}% ({m.group(1)}us)" if m else "n/a"


def rule_of(exp_entry):
    if exp_entry is None:
        return "n/a"
    md = exp_entry.get("models", {})
    if md.get("correct", {}).get("bit_exact_vs_device"):
        return "correct"
    for name in ("model_2", "model_1"):
        if md.get(name, {}).get("bit_exact_vs_device"):
            return name
    best = max(md, key=lambda k: md[k]["equal_ratio"])
    return f"other(closest {best} {md[best]['equal_ratio']:.3f})"


def pat(d, name, eid="expert0"):
    if not d or name not in d:
        return None
    return d[name].get(eid)


def fmt_pat(p):
    if p is None:
        return "n/a"
    tag = "PASS(bit-exact)" if p["mismatches"] == 0 and p["nonfinite"] == 0 else "FAIL"
    return f"{tag} exact={p['exact_bf16_ratio']:.4f} mism={p['mismatches']} calc_diff={p['calc_diff']:.5g} max_abs={p['max_abs']:.6g}"


rows, lines = [], []
for e in EXPS:
    d, b, c, w = load_diag(e), load_bench(e), src_constants(e), warnings(e)
    plan = d["info"]["plan"] if d else {}
    grid = d["info"]["grid"] if d else (b or {}).get("cores")
    tasks = d["info"]["tasks"] if d else None
    i0, k0, kd0 = pat(d, "int"), pat(d, "kA"), pat(d, "kdiag")
    kdob = d["kdiag"].get("expert0", {}).get("kdiag") if d and "kdiag" in d else None
    rand = "n/a"
    if b:
        sc = b.get("scopes") or {}
        e0 = (sc.get("errors") or [{}])[0]
        if b.get("status") == "pass":
            rand = f"PASS (status={b['status']}, exit={b['exit']})"
        else:
            rand = f"FAIL (status={b['status']}, calc_diff={e0.get('calc_diff', float('nan')):.5f}, mism={e0.get('mismatches')}, nonfinite={e0.get('nonfinite')})"
    vals = [p["max_abs"] for p in (i0, k0, kd0) if p]
    if b:
        vals += [y.get("max_abs", 0) or 0 for y in ((b.get("scopes") or {}).get("errors") or [])]
    maxabs = max(vals) if vals else None
    row = dict(experiment=e,
               tile=f"{plan.get('bm')}x{plan.get('bn')} (mad {plan.get('mad_m')}x{plan.get('mad_n')}x{plan.get('mad_k')})" if plan else "n/a",
               l0_stages=plan.get("num_l0_stages"), data_offset=(f"{c.get('la_base')} + j*{c.get('j_off')}" if c else "n/a"),
               pipeline=("serialised via explicit M->MTE1 event 2" if c.get("serial_event") else ("serialised via pipe_barrier(PIPE_M) [not honoured by npusim]" if c.get("has_sync_pipe") else ("original (double-buffered, overlapped)" if plan.get("num_l0_stages") == 2 else "single-buffer (serial by construction)"))),
               mte1_mmad_overlap=trace_overlap(e),
               grid=grid, tasks=tasks,
               compile="3/3 OK" if os.path.exists(f"{R2}/{e}/.precompiled") and b"x" else "see log",
               int_result="PASS" if i0 and i0["mismatches"] == 0 else ("FAIL" if i0 else "n/a"),
               kA_result=("PASS" if k0 and k0["mismatches"] == 0 else "FAIL") if k0 else "n/a",
               kA_rule=rule_of(k0),
               kdiag_result=(f"wrong {kdob['n_wrong']}/{kdob['n_probed']}" if kdob else "n/a"),
               kdiag_rule=rule_of(kd0), random_precision=rand, max_abs=maxabs,
               warnings=("none" if not w else json.dumps(w)))
    rows.append(row)
    lines.append(f"## {e}\n```json\n{json.dumps(row, indent=1, ensure_ascii=False)}\n```")
    if d:
        for pn in ("int", "kA", "kdiag"):
            for eid in (f"expert{i}" for i in (0, 1)):
                lines.append(f"- {pn}/{eid}: {fmt_pat(pat(d, pn, eid))}  rule={rule_of(pat(d, pn, eid))}")
        if kd0 and "kdiag" in kd0:
            t = kd0["kdiag"]["table"]
            lines.append("- kdiag table (expert0): " + ", ".join(f"q{x['q']}:{x['applied_exp']:+.2f}->{x['applied_exp_round']} (exp {x['expected_exp']})" for x in t))
    if b:
        lines.append(f"- bench: {rand}; device={b.get('device')} cores={b.get('cores')} scale_bytes={b.get('scale_bytes')}")
        for k, v in (b.get("scopes") or {}).items():
            lines.append(f"    {k}: " + "; ".join(f"idx{y['index']} calc_diff={y['calc_diff']:.5f} mism={y['mismatches']} max_abs={y['max_abs']}" for y in v))
        for f in glob.glob(f"{R2}/{e}/runs/group-G2-*/SG05/run.log"):
            lines.append("    first AssertionError: " + next((l.strip()[:200] for l in open(f, errors='replace') if "AssertionError" in l), "none"))

with open(f"{R2}/summary.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    wr.writeheader(); wr.writerows(rows)
md = "# Round-2 summary\n\n| experiment | tile | L0 stages | L0A/L0B data offset | pipeline | MTE1/MMAD overlap (trace) | int | kA | kA rule | kdiag | kdiag rule | random FP8 | warnings |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(
    f"| {r['experiment']} | {r['tile']} | {r['l0_stages']} | {r['data_offset']} | {r['pipeline']} | {r['mte1_mmad_overlap']} | {r['int_result']} | {r['kA_result']} | {r['kA_rule']} | {r['kdiag_result']} | {r['kdiag_rule']} | {r['random_precision']} | {r['warnings']} |"
    for r in rows)
open(f"{R2}/analysis/summary.md", "w").write(md + "\n\n" + "\n".join(lines) + "\n")
print(md)
