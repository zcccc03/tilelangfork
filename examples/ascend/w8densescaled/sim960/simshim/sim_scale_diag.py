"""Scale-path diagnosis for the w8densescaled grouped A8W8 GEMM on the Ascend 960 simulator.

Reuses the repo's own pieces (sim_w8_p0.exact_data, verify.reference / metrics, group_scaled_gemm)
with SHAPES ALREADY PRECOMPILED (SG05: N=512, K=5120, G=2, sizes=(71,31) -> cores=4), so this runs
entirely from the tilelang cache. Operands are small integers in [-2,2] (exact in E4M3) and
K*2*2*4*4 < 2**24, so every product/partial sum is an exact FP32 integer: the device output must
equal the CPU reference BIT-EXACTLY. Scale bytes 127/128/129 mean 2^0/2^1/2^2.

Patterns (A scales sa[m, K/32] per (row, 32-wide K block); B scales sb[N/32, K/32] per (32 rows of B, K block)):
  int    : all scales 2^0                      -> validates loads, MX matmul, store (no scale effect)
  scaleA : sa varies per row and K block        (authors' pattern)
  scaleB : sb varies per 32-row group and K block
  rowA   : sa = 2^(row % 3), constant along K   -> ratio out/ref per row isolates the ROW index of A scales
  kA     : sa = 2^(kblock % 3), constant over rows -> isolates the K-BLOCK index of A scales
Row A scales are per row (no 32-row grouping), so a correct device gives ratio == 1 everywhere.
"""
import json
import os
import sys

import numpy as np

# <repo>/examples/ascend/w8densescaled  (override with W8_EXAMPLE_DIR)
EXAMPLE = os.environ.get("W8_EXAMPLE_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, EXAMPLE)

import torch  # noqa: E402
import torch_npu  # noqa: E402
import verify  # noqa: E402
from group_scaled_gemm import group_scaled_gemm  # noqa: E402
from sg_plan import launch_grid  # noqa: E402
from sim_w8_p0 import Case, exact_data  # noqa: E402

N, K = 512, 5120
SIZES = [71, 31]
KB = K // 32
PATTERNS = tuple(os.environ.get("DIAG_PATTERNS", "int,rowA,kA,scaleA,scaleB,kdiag").split(","))
KDIAG_PERIOD = int(os.environ.get("KDIAG_PERIOD", "4"))                 # scale exponent per K block = j % PERIOD
KDIAG_BLOCKS = [int(x) for x in os.environ.get(
    "KDIAG_BLOCKS", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,17,20,24,28,32,40,64,128,159").split(",")]


def make_data(pattern, i, m):
    rng = np.random.default_rng(1214 + i)
    a = rng.integers(-2, 3, (m, K), dtype=np.int8)
    b = rng.integers(-2, 3, (N, K), dtype=np.int8)
    sa = np.full((m, KB), 127, dtype=np.uint8)
    sb = np.full((N // 32, KB), 127, dtype=np.uint8)
    if pattern == "rowA":
        sa += (np.arange(m)[:, None] % 3).astype(np.uint8)
    elif pattern == "kA":
        sa += (np.arange(KB)[None, :] % 3).astype(np.uint8)
    elif pattern in ("scaleA", "scaleB"):
        spec = Case("dense", 1, m, N, K, 256, 4, pattern)
        a, b, sa, sb = exact_data(spec, i)
    elif pattern == "kdiag":
        # A non-zero only inside a few K blocks; scale exponent per K block = j % 4.
        # Then out/ref for a probed block j is exactly 2^(applied_exp(j) - (j % 4)).
        a[:] = 0
        for j in KDIAG_BLOCKS:
            a[:, j * 32:(j + 1) * 32] = rng.integers(-2, 3, (m, 32), dtype=np.int8)
        sa += (np.arange(KB) % KDIAG_PERIOD).astype(np.uint8)
    # operands: int -> float -> E4M3 (raw int8 bytes are NOT valid E4M3 encodings); scales: raw E8M0 bytes
    op = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().to(torch.float8_e4m3fn)  # noqa: E731
    sc = lambda x: torch.from_numpy(np.ascontiguousarray(x)).view(torch.uint8).view(torch.float8_e8m0fnu)  # noqa: E731
    return (op(a), op(b), sc(sa), sc(sb))


def ratio_report(pattern, got, ref, start):
    g, r = got.float(), ref.float()
    mask = r != 0
    q = torch.ones_like(g)
    q[mask] = g[mask] / r[mask]
    finite = torch.isfinite(q) & (q > 0)
    l2 = torch.log2(q[finite])
    exact_int = (l2 - l2.round()).abs() < 1e-3
    vals, cnts = l2.round().unique(return_counts=True)
    hist = {int(v): int(c) for v, c in zip(vals, cnts)}
    out = dict(exact_pow2_ratio=float(exact_int.float().mean()) if finite.any() else 0.0,
               ratio_hist=hist, frac_ratio1=float((q[finite] == 1).float().mean()) if finite.any() else 0.0)
    if pattern == "rowA":
        # per-row median log2 ratio vs hypotheses: correct(0), ignored (-(r%3)), row shift d: ((r+d)%3 - r%3)
        rows = []
        for r_ in range(min(12, got.shape[0])):
            sel = finite[r_] & mask[r_]
            v = torch.log2(q[r_][sel]).median().item() if sel.any() else float("nan")
            rows.append(round(v, 3))
        out["rows_log2_ratio_first12"] = rows
        candidates = {}
        for d in range(-40, 41):
            pred = [float(((r_ + d) % 3) - (r_ % 3)) for r_ in range(got.shape[0])]
            err = 0.0
            for r_ in range(got.shape[0]):
                sel = finite[r_] & mask[r_]
                if sel.any():
                    err += abs(float(torch.log2(q[r_][sel]).median().item()) - pred[r_])
            candidates[d] = round(err, 2)
        best = sorted(candidates.items(), key=lambda kv: kv[1])[:3]
        out["row_shift_fit_best3 (shift,total_abs_err)"] = best
    if pattern == "kA":
        cols = []
        for kb in range(min(8, KB)):
            sel_cols = slice(kb * 32, kb * 32 + 32)
            sub = finite[:, sel_cols] & mask[:, sel_cols]
            qs = q[:, sel_cols][sub]
            cols.append(round(torch.log2(qs).median().item(), 3) if qs.numel() else None)
        out["kblock_log2_ratio_cols_first8blocks"] = cols
    return out


def main():
    torch.npu.set_device(0)
    soc = torch.npu.get_device_name(0)
    cores = launch_grid(int(torch.npu.get_device_properties(0).cube_core_num), N, SIZES)
    print(f"[diag] soc={soc} grid={cores} N={N} K={K} sizes={SIZES}", flush=True)
    if "960" not in soc.upper():
        raise RuntimeError(f"expected the Ascend 960 simulator, got {soc}")
    results = {}
    for pattern in PATTERNS:
        data = [make_data(pattern, i, m) for i, m in enumerate(SIZES)]
        refs = [verify.reference(x) if m else None for x, m in zip(data, SIZES)]
        cpu = [(torch.cat if j in (0, 2) else torch.stack)([t.view(torch.uint8) for t in values])
               for j, values in enumerate(zip(*data))]
        args = [x.npu().view(t.dtype) for x, t in zip(cpu, data[0])]
        out = torch.full((sum(SIZES), N), float("nan"), dtype=torch.bfloat16).npu()
        group_scaled_gemm(*args, SIZES, out=out, cores=cores)
        torch.npu.synchronize()
        result = out.cpu()
        if pattern == "kdiag":
            # Solve c_j: out(r,c) = sum_j c_j * P_j(r,c), with P_j = exact FP32 partial sum of block j.
            # With 14 unknowns and many (r,c) equations, least squares in float64 recovers each c_j = 2^(e_app(j)-e_ref(j)).
            perExp = {}
            for i, m in enumerate(SIZES):
                if not m:
                    continue
                rows = slice(sum(SIZES[:i]), sum(SIZES[:i]) + m)
                a_i = data[i][0].float().double()
                b_i = data[i][1].float().double()
                P = torch.stack([a_i[:, j * 32:(j + 1) * 32] @ b_i[:, j * 32:(j + 1) * 32].T for j in KDIAG_BLOCKS])  # [J, m, N]
                A = P.reshape(len(KDIAG_BLOCKS), -1).T                                   # [m*N, J]
                y = result[rows].float().double().reshape(-1)                         # [m*N]
                sol = torch.linalg.lstsq(A, y.unsqueeze(1)).solution.squeeze(1)
                resid = float((A @ sol - y).norm() / y.norm().clamp_min(1e-30))
                # c_j IS the scale the hardware applied to block j: applied exponent = log2(c_j)
                exps = torch.log2(sol.abs().clamp_min(1e-30)).round().to(torch.int64)
                table = {int(j): (float(sol[k]), int(exps[k])) for k, j in enumerate(KDIAG_BLOCKS)}
                perExp[f"expert{i}"] = dict(residual=resid, table=table)
            wrong = {j: (e, j % KDIAG_PERIOD) for j, (r, e) in perExp["expert0"]["table"].items() if e != j % KDIAG_PERIOD}
            print(f"        kdiag: K-block -> scale exponent APPLIED (expected = j % {KDIAG_PERIOD}); "
                  f"wrong blocks: {len(wrong)}/{len(KDIAG_BLOCKS)}", flush=True)
            print(f"        kdiag applied-vs-expected scale exponent per K block (block: (ratio, applied_exp)):", flush=True)
            for k, t in perExp.items():
                print(f"        {k}: lstsq_residual={t['residual']:.3g}  " + ", ".join(f"{j}:({r:.3f},e{e})" for j, (r, e) in t["table"].items()), flush=True)
            for j, (e, exp) in wrong.items():
                print(f"        WRONG block {j}: applied exponent {e}, expected {exp}", flush=True)
            print(f"        expected exponent = j % 4 -> " + ", ".join(f"{j}:{j % 4}" for j in KDIAG_BLOCKS), flush=True)
            results[pattern] = dict(kdiag=perExp)
            with open(f"diag_{pattern}.json", "w") as fh:
                json.dump(results[pattern], fh, indent=1, default=str)
            continue
        rep, start = {}, 0
        for i, m in enumerate(SIZES):
            if m:
                got, ref = result[start:start + m], refs[i]
                met = verify.metrics(got, ref)
                e = dict(m=m, exact_bf16_ratio=float((got == ref).float().mean()), **{k: met[k] for k in ("mismatches", "nonfinite", "calc_diff", "max_abs")})
                try:
                    e.update(ratio_report(pattern, got, ref, start))
                except Exception as exc:  # analysis must never abort the simulator run
                    import traceback
                    e["ratio_analysis_error"] = traceback.format_exc()[-800:]
                rep[f"expert{i}"] = e
            start += m
        ok = all(e["nonfinite"] == 0 and e["mismatches"] == 0 for e in rep.values())
        results[pattern] = dict(bit_exact=ok, experts=rep)
        with open(f"diag_{pattern}.json", "w") as fh:   # persist immediately
            json.dump(results[pattern], fh, indent=1, default=str)
        print(f"[diag] pattern={pattern:7s} bit_exact={ok}", flush=True)
        for k, e in rep.items():
            print(f"        {k}: exact_bf16={e['exact_bf16_ratio']:.4f} mismatches={e['mismatches']} nonfinite={e['nonfinite']} "
                  f"calc_diff={e['calc_diff']}", flush=True)
            for kk in ("frac_ratio1", "exact_pow2_ratio", "ratio_hist", "rows_log2_ratio_first12",
                       "row_shift_fit_best3 (shift,total_abs_err)", "kblock_log2_ratio_cols_first8blocks"):
                if kk in e:
                    print(f"        {k}: {kk} = {e[kk]}", flush=True)
    print("DIAG " + json.dumps(results), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
