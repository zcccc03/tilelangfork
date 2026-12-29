"""Pipe-overlap evidence from an npusim trace_core0.json.
Reports, per kernel launch (split at long idle gaps on the cube pipe):
  MMAD_MX total time, MTE1 LOAD_2Dv2 / LOAD_MX_2Dv2 total time, and how much MTE1 LOAD time
  overlaps an MMAD_MX interval (double-buffered L0 => MTE1 loads for buffer j+1 run under MMAD j)."""
import json
import sys
from collections import defaultdict

path = sys.argv[1]
ev = [e for e in json.load(open(path))["traceEvents"] if e.get("ph") == "X"]
pool = defaultdict(list)
for e in ev:                      # X events carry the slot name as tid, e.g. CUBE_SLOT00 / MTE1_SLOT03
    g = str(e.get("tid", "?")).split("_")[0]
    if g in ("CUBE", "MTE1", "MTE2", "MTE3", "FIX"):
        pool["AIC_" + g].append((e["ts"], e["ts"] + e["dur"], e["name"], e.get("args", {})))

print("pipe   events   total_time(us)")
for g, L in sorted(pool.items()):
    print(f"{g:9s} {len(L):6d}  {sum(b - a for a, b, _, _ in L):10.2f}")

mmad = sorted(x for x in pool["AIC_CUBE"] if x[2] == "MMAD_MX")
mte1 = sorted(x for x in pool["AIC_MTE1"] if x[2] in ("LOAD_2Dv2", "LOAD_MX_2Dv2"))
if not mmad or not mte1:
    print("no MMAD_MX / MTE1 LOAD events"); sys.exit(0)


def overlap(A, B):
    """total overlapped time and number of B intervals that overlap any A interval"""
    tot, nb, pairs = 0.0, 0, 0
    j = 0
    for bs, be, bn, _ in B:
        hit = False
        while j < len(A) and A[j][1] <= bs:
            j += 1
        k = j
        while k < len(A) and A[k][0] < be:
            s, e = max(bs, A[k][0]), min(be, A[k][1])
            if e > s:
                tot += e - s; hit = True; pairs += 1
            k += 1
        nb += hit
    return tot, nb, pairs


# split launches by gaps > 50us between consecutive MMADs
launches, cur = [], [mmad[0]]
for m in mmad[1:]:
    if m[0] - cur[-1][1] > 50:
        launches.append(cur); cur = []
    cur.append(m)
launches.append(cur)
print(f"kernel launches on this core: {len(launches)}  (MMAD per launch: {[len(l) for l in launches]})")
mx = [x for x in mte1 if x[2] == "LOAD_MX_2Dv2"]
ld = [x for x in mte1 if x[2] == "LOAD_2Dv2"]
for i, L in enumerate(launches):
    lo, hi = L[0][0] - 20, L[-1][1] + 20
    m1 = [x for x in mte1 if lo <= x[0] <= hi]
    t_all, n_all, p_all = overlap(L, m1)
    t_mx, n_mx, _ = overlap(L, [x for x in m1 if x[2] == "LOAD_MX_2Dv2"])
    t_ld, n_ld, _ = overlap(L, [x for x in m1 if x[2] == "LOAD_2Dv2"])
    mte1_tot = sum(b - a for a, b, _, _ in m1)
    print(f"launch {i}: MMAD_MX time={sum(b - a for a, b, _, _ in L):.2f}us  MTE1 LOAD time={mte1_tot:.2f}us  "
          f"MTE1 overlapping MMAD: {t_all:.2f}us ({100 * t_all / max(mte1_tot, 1e-9):.1f}% of MTE1, {n_all}/{len(m1)} events)  "
          f"data(LOAD_2Dv2) {t_ld:.2f}us/{n_ld}  scale(LOAD_MX_2Dv2) {t_mx:.2f}us/{n_mx}")
print("sample MMAD_MX args     :", mmad[0][3])
print("sample LOAD_2Dv2 args   :", (ld or mx or mte1)[0][3])
print("sample LOAD_MX args     :", (mx or mte1)[0][3])
# first 6 MMADs and the MTE1 loads around them (chronological)
timeline = sorted([(x[0], x[1], x[2]) for x in mmad + mte1])[:14]
print("first events:", [(n, round(b - a, 3)) for a, b, n in timeline])
