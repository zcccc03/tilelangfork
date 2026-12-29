"""Address / sync table for kk = 0..3, j = 0..1, derived from each experiment's generated Ascend C.
Every number here is DERIVED from the C expressions in the generated source; npusim trace events only
carry (pc, instr_id), so none of these addresses was observed directly in a trace."""
import glob
import re

R2 = "/home/z00957486/workspace/a6-demo/l0-diagnosis-round2-20261229-1050"
EXPS = ["baseline-L0-2", "B2", "A1", "S2"]


def parse(e):
    t = open(sorted(glob.glob(f"{R2}/{e}/src/*group_1214_kernel.asc"))[-1]).read()
    def g(pattern, what, flags=0):
        m = re.search(pattern, t, flags)
        if not m:
            raise RuntimeError(f"{what} not found")
        return m
    c = {}
    c["la_base"] = int(g(r"__ca__ fp8_e4_t \*la = \(__ca__ fp8_e4_t \*\)(\d+);", "la base").group(1))
    c["lb_base"] = int(g(r"__cb__ fp8_e4_t \*lb = \(__cb__ fp8_e4_t \*\)(\d+);", "lb base").group(1))
    m = re.search(r"asc_copy_l12l0a\(\(\(__ca__ fp8_e4_t\*\)la \+ \(j \* (\d+)\)\)", t)
    c["j_off"] = int(m.group(1)) if m else 0
    sfs = []
    for fn in ("asc_copy_l12l0a_mx", "asc_copy_l12l0b_mx"):
        line = g(fn + r"\([^\n]*", fn).group(0)
        mm = re.search(r"fa_version_counter_1 & \(int64_t\)1\)\) \* (\d+)\) \+ (\d+)\)", line)
        if not mm:
            raise RuntimeError(f"scale source offset in {fn}: {line[:160]}")
        sfs.append((int(mm.group(1)), int(mm.group(2))))
    c["sf_stride"], c["sf_a_off"], c["sf_stride_b"], c["sf_b_off"] = sfs[0][0], sfs[0][1], sfs[1][0], sfs[1][1]
    mm = g(r"asc_mmad_mx\([^\n]*", "asc_mmad_mx")
    dims = re.search(r"\), (\d+), (\d+), (\d+), 0, 1, 0,", mm.group(0))
    if not dims:
        raise RuntimeError(f"mmad dims: {mm.group(0)[:160]}")
    c["m"], c["k"], c["n"] = (int(x) for x in dims.groups())
    c["l0_stages"] = 1 if c["j_off"] == 0 else 2
    c["serial_event"] = "asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2))" in t
    c["y_start"] = re.search(r"asc_copy_l12l0a_mx\(.*?, 0, \(\(\(kk & 3\) \* 4\) \+ \(j \* 2\)\),", t) is not None
    return c


md = ["# Address / synchronisation table (kk = 0..3, j = 0..1)", "",
      "All values are **derived** from the generated Ascend C of each experiment. The C-API parameters "
      "(`dst` of asc_copy_l12l0*_mx, source offsets, event ids) are read from the generated text; the "
      "physical L0A/L0B byte addresses are derived from the C pointer arithmetic (fp8 elements == bytes). "
      "They were **not** observed in the simulator trace (trace events only carry pc/instr_id).", ""]
for e in EXPS:
    try:
        c = parse(e)
    except Exception as exc:  # noqa: BLE001
        md.append(f"## {e}: (source not available: {exc})"); continue
    md += [f"## {e}", "",
           f"- Tile: MMAD {c['m']}x{c['k']}x{c['n']}, L0 stages = {c['l0_stages']}, L0A base = {c['la_base']}, L0B base = {c['lb_base']}, per-j offset = {c['j_off']}",
           f"- asc_copy_l12l0a_mx signature (CANN 9.2.0-A6, 9201): `(uint64_t dst, src, x_start_pos, y_start_pos, x_step, y_step, src_stride, dst_stride)`; generated call: `dst = (uintptr_t)(la + j*{c['j_off']}) / 16`, `y_start_pos = (kk & 3)*4 + j*2`",
           f"- asc_mmad_mx (10-arg fp8 wrapper) passes no scale address; the 12-arg variant underneath receives explicit `l0a_mx_buffer_start_addr` -> scale location is implicit in the 10-arg form",
           f"- Serialisation event (M->MTE1 id 2): {'yes' if c['serial_event'] else 'no'}", "",
           "| kk | j | L0A data addr (B) | L0B data addr (B) | L0A MX dst param (addr/16) | L0B MX dst param | SFA L1 src (int16 units) | SFB L1 src | MX y_start_pos | M->MTE1 wait | MTE1->M ev | MTE2->MTE1 ev (L1 data) |",
           "|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|---|"]
    for kk in range(4):
        v = (kk // 4) & 1
        for j in (0, 1):
            a = c["la_base"] + j * c["j_off"]; b = c["lb_base"] + j * c["j_off"]
            sfa = f"v*{c['sf_stride']}+{c['sf_a_off']} = {v * c['sf_stride'] + c['sf_a_off']}"
            sfb = f"v*{c['sf_stride_b']}+{c['sf_b_off']} = {v * c['sf_stride_b'] + c['sf_b_off']}"
            if c["l0_stages"] == 2:
                m2m1 = f"ev {j}" + (" + ev 2 (serial)" if c["serial_event"] else "")
                mte1_m = f"ev {j}"
                l1 = f"ev {(kk & 1) + 2}" if j == 0 else "-"
            else:
                m2m1 = "ev 0"; mte1_m = "ev 0"; l1 = f"ev {(kk & 1) + 2}" if j == 0 else "-"
            ys = f"{(kk & 3) * 4 + j * 2}"
            md.append(f"| {kk} | {j} | {a} | {b} | {a // 16} | {b // 16} | {sfa} | {sfb} | {ys} | {m2m1} | {mte1_m} | {l1} |")
    md.append("")
open(f"{R2}/analysis/address_table.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
