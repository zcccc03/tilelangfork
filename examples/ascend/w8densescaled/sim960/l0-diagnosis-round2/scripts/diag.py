"""Round-2 precision diagnosis for the w8densescaled grouped A8W8 GEMM (independent test copy).

Runs on the Ascend 960 simulator (CANN 9.2.0-A6 npusim -s Ascend960) with kernels taken from the
TILELANG_CACHE_DIR of the experiment, so it exercises exactly the binary compiled for that experiment.

Fixed case: SG05 group, G=2, sizes=(71, 31), N=512, K=5120, seed 1214.
Operands are small integers in [-2,2] (exact in E4M3); scales are powers of two with exponent
q % PERIOD for K-block q. All products and partial sums are exact FP32 integers, so a correct
device must equal the CPU reference BIT-EXACTLY (same exact integer -> same BF16 rounding).

Modes (DIAG_PATTERNS, comma separated):
  int    : all scales 2^0
  kA     : A scales vary along K only: 2^(q % P)           (P = DIAG_PERIOD, default 7)
  kdiag  : like kA but A is non-zero only in DIAG_BLOCKS; the scale applied to each probed K-block
           is recovered by least squares (coefficient c_q, residual) and the device output is
           compared against two CPU fault models:
             model_1: applied(q) = s[q % 4]                      (first four scales reused globally)
             model_2: applied(q) = s[(q // 8) * 8 + q % 4]        (second mad_k of every BK reuses
                                                                 the first mad_k's four scales)
For every pattern and expert: mismatches, nonfinite, max_abs, rel_l2, calc_diff (verify.metrics).
Results: JSON at $DIAG_JSON (default ./diag_result.json) and stdout lines "[diag] ...".
"""
import json
import os
import sys

import numpy as np
import torch
import torch_npu  # noqa: F401  (registers the npu backend)

EX = os.environ.get("W8_EXAMPLE_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, EX)
import verify  # noqa: E402
from group_scaled_gemm import group_scaled_gemm, schedule  # noqa: E402
from sg_plan import FIXED, launch_grid  # noqa: E402

N, K = 512, 5120
SIZES = [71, 31]
KB = K // 32                                    # 160 K-blocks of 32
P = int(os.environ.get("DIAG_PERIOD", "7"))      # scale exponent period (7 is coprime to BK/32 = 8)
BLOCKS = [int(x) for x in os.environ.get("DIAG_BLOCKS", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,17,20,24,28,31,32,40,64,128,159").split(",")]


def op(x):
    return torch.from_numpy(np.ascontiguousarray(x)).float().to(torch.float8_e4m3fn)


def sc(x):
    return torch.from_numpy(np.ascontiguousarray(x)).view(torch.uint8).view(torch.float8_e8m0fnu)


def make_data(pattern, i, m):
    rng = np.random.default_rng(1214 + i)                 # same seeds as the random bench (seed + i)
    a = rng.integers(-2, 3, (m, K), dtype=np.int8)
    b = rng.integers(-2, 3, (N, K), dtype=np.int8)
    sa = np.full((m, KB), 127, dtype=np.uint8)            # E8M0 127 == 2^0
    sb = np.full((N // 32, KB), 127, dtype=np.uint8)      # B scales stay 2^0 in every mode
    if pattern in ("kA", "kdiag"):
        sa += (np.arange(KB) % P).astype(np.uint8)
    if pattern == "kdiag":
        a[:] = 0
        for q in BLOCKS:
            a[:, q * 32:(q + 1) * 32] = rng.integers(-2, 3, (m, 32), dtype=np.int8)
    return op(a), op(b), sc(sa), sc(sb)


def eval_expert(got, ref):
    met = verify.metrics(got, ref)
    return dict(exact_bf16_ratio=float((got == ref).float().mean()), **{k: met[k] for k in (
        "mismatches", "nonfinite", "calc_diff", "max_abs", "rel_l2")})


def bf16(x):
    return x.float().bfloat16()


def main():
    torch.npu.set_device(0)
    soc = torch.npu.get_device_name(0)
    grid = launch_grid(int(torch.npu.get_device_properties(0).cube_core_num), N, SIZES)
    plan = {k: getattr(FIXED, k) for k in ("bm", "bn", "bk", "mad_m", "mad_n", "mad_k", "num_l0_stages", "num_sf_stages", "sf_k_blocks")}
    lengths, work = schedule(SIZES)
    info = dict(soc=soc, cube_cores=int(torch.npu.get_device_properties(0).cube_core_num), grid=grid,
                tasks=len(work), work=work, plan=plan, period=P, blocks=BLOCKS, N=N, K=K, sizes=SIZES)
    print("[diag] " + json.dumps(info), flush=True)
    if "960" not in soc.upper():
        raise RuntimeError(f"expected the Ascend 960 simulator, got {soc}")
    import tilelang
    print(f"[diag] tilelang={tilelang.__file__}", flush=True)
    results = dict(info=info)
    for pattern in os.environ.get("DIAG_PATTERNS", "int,kA,kdiag").split(","):
        data = [make_data(pattern, i, m) for i, m in enumerate(SIZES)]
        refs = [verify.reference(x) if m else None for x, m in zip(data, SIZES)]
        cpu = [(torch.cat if j in (0, 2) else torch.stack)([t.view(torch.uint8) for t in values])
               for j, values in enumerate(zip(*data))]
        args = [x.npu().view(t.dtype) for x, t in zip(cpu, data[0])]
        out = torch.full((sum(SIZES), N), float("nan"), dtype=torch.bfloat16).npu()
        group_scaled_gemm(*args, SIZES, out=out, cores=grid)
        torch.npu.synchronize()
        result = out.cpu()
        rep, start = {}, 0
        for i, m in enumerate(SIZES):
            if not m:
                continue
            got, ref = result[start:start + m], refs[i]
            e = eval_expert(got, ref)
            # CPU fault models (need exact per-K-block partial sums)
            a_i = data[i][0].float().double()
            b_i = data[i][1].float().double()
            sa_i = data[i][2].view(torch.uint8).int() - 127          # exponent per (row, K-block)
            sb_i = data[i][3].view(torch.uint8).int() - 127
            y = got.float().double()
            models = {}
            for name, fn in (("correct", lambda q: q), ("model_1", lambda q: q % 4),
                             ("model_2", lambda q: (q // 8) * 8 + q % 4)):
                acc = torch.zeros((m, N), dtype=torch.float64)
                for q in range(KB):
                    blk = a_i[:, q * 32:(q + 1) * 32] @ b_i[:, q * 32:(q + 1) * 32].T   # [m, N]
                    exp_a = sa_i[:, fn(q)].double()                                    # applied A exponent per row
                    exp_b = sb_i[:, fn(q)].double()                                    # [N/32]
                    scale = torch.pow(torch.tensor(2.0, dtype=torch.float64), exp_a[:, None] + exp_b.repeat_interleave(32, 0)[None, :])
                    acc += scale * blk
                pred = bf16(acc)
                models[name] = dict(bit_exact_vs_device=bool(torch.equal(pred, got)),
                                    equal_ratio=float((pred == got).float().mean()),
                                    max_abs_diff=float((pred.float() - y).abs().max()),
                                    vs_reference=eval_expert(pred, ref))
            e["models"] = models
            if pattern == "kdiag":
                cols_ok = [q for q in BLOCKS if q < KB]
                A = torch.stack([a_i[:, q * 32:(q + 1) * 32] @ b_i[:, q * 32:(q + 1) * 32].T for q in cols_ok])  # [Q, m, N]
                Amat = A.reshape(len(cols_ok), -1).T
                sol = torch.linalg.lstsq(Amat, y.reshape(-1, 1)).solution.squeeze(1)
                resid = float((Amat @ sol - y.reshape(-1)).norm() / y.reshape(-1).norm().clamp_min(1e-30))
                # the B side has unit scales, so c_q is exactly the A scale the device applied
                applied = torch.log2(sol.abs().clamp_min(1e-30))
                table = [dict(q=int(q), coef=float(sol[k]), applied_exp=float(applied[k]),
                              applied_exp_round=int(applied[k].round()), expected_exp=int(q % P),
                              wrong=bool(int(applied[k].round()) != q % P)) for k, q in enumerate(cols_ok)]
                e["kdiag"] = dict(lstsq_residual=resid, n_probed=len(cols_ok),
                                  n_wrong=sum(t["wrong"] for t in table), table=table)
            rep[f"expert{i}"] = e
            start += m
        results[pattern] = rep
        line = f"[diag] pattern={pattern:6s} " + " | ".join(
            f"{k}: exact={e['exact_bf16_ratio']:.4f} mism={e['mismatches']} nonfin={e['nonfinite']} "
            f"max_abs={e['max_abs']} calc_diff={e['calc_diff']} " +
            " ".join(f"{mn}={'EXACT' if mm['bit_exact_vs_device'] else f'{mm['equal_ratio']:.4f}'}" for mn, mm in e["models"].items())
            for k, e in rep.items())
        print(line, flush=True)
        for k, e in rep.items():
            if "kdiag" in e:
                kd = e["kdiag"]
                print(f"[diag]   {k} kdiag: wrong={kd['n_wrong']}/{kd['n_probed']} residual={kd['lstsq_residual']:.3g} "
                      + " ".join(f"q{t['q']}:{t['applied_exp']:+.3f}->{t['applied_exp_round']}(exp {t['expected_exp']})" for t in kd["table"]), flush=True)
    path = os.environ.get("DIAG_JSON", "diag_result.json")
    with open(path, "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print(f"[diag] results -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
