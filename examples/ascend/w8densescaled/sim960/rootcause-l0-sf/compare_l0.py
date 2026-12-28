#!/usr/bin/env python3
"""Compare kdiag between L0 stages = 2 (repo default) and 1 (patched)."""
import json

CASES = {
    "L0=2 (repo default)": "/home/z00957486/workspace/a6-demo/manual-verify/diag_kdiag.json",
    "L0=1 (patched)":      "/home/z00957486/workspace/a6-demo/kdiagL01/diag_kdiag.json",
}

tables = {}
for label, f in CASES.items():
    d = json.load(open(f))
    tables[label] = {int(k): v[1] for k, v in d["kdiag"]["expert0"]["table"].items()}

labels = list(tables)
hdr = f"{'block':>6}{'j%8':>6}" + "".join(f"{lb:>22}" for lb in labels) + f"{'verdict':>14}"
print(hdr)
print("-" * len(hdr))

bad = {lb: 0 for lb in labels}
for j in sorted(tables[labels[0]]):
    exp = j % 8
    cells = []
    for lb in labels:
        got = tables[lb][j]
        ok = got == exp
        if not ok:
            bad[lb] += 1
        cells.append(f"{got:>10}{' ok' if ok else ' WRONG':>12}")
    verdict = "both ok" if all(tables[lb][j] == exp for lb in labels) else (
        "L0=1 fixes it" if tables[labels[1]][j] == exp and tables[labels[0]][j] != exp else "still wrong")
    print(f"{j:>6}{exp:>6}" + "".join(cells) + f"{verdict:>22}")

print()
print(f"{'wrong blocks':>14}: " + ", ".join(f"{lb} = {bad[lb]}/25" for lb in labels))
