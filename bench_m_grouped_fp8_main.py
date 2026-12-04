# 
"""Standalone Ascend M-grouped FP8 GEMM entry point.
python bench_m_grouped_fp8_main.py \
  --tokens 1024 --groups 64 --num-cores 28 \
  --peak-tflops <FP8峰值算力> --check
Run from the matching TileLang repository root (or pass --repo-root).
T and G are explicit because the workload does not specify them. Routing here
means synthetic per-group row counts, not distinct-expert top-k selection.
The sum of valid rows is T * TopK; physical padding is excluded from MFU.
--peak-tflops must be the matching device's dense FP8 Cube peak, not BF16 peak.
--num-cores controls the GEMM heuristic and launched Cube cores (default: 28).
MFU is normalized to --peak-tflops as supplied; changing core count does not
silently rescale this denominator.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from unittest.mock import patch


def make_routing(tokens: int, topk: int, groups: int, seed: int):
    """Random bounded integer counts with an exact sum, plus aligned ends."""
    if min(tokens, topk, groups) <= 0:
        raise ValueError("T, TopK and G must be positive")
    total = tokens * topk
    # Exact integer ceil(0.9 * mean), floor(1.1 * mean), without float error.
    lower = (9 * total + 10 * groups - 1) // (10 * groups)
    upper = 11 * total // (10 * groups)
    if not groups * lower <= total <= groups * upper:
        raise ValueError("No integer routing fits mean +/-10%; increase T or change G")
    rng = random.Random(seed)
    counts = [rng.randint(lower, upper) for _ in range(groups)]
    delta = total - sum(counts)
    order = list(range(groups))
    rng.shuffle(order)
    for i in order:
        if delta > 0:
            change = min(delta, upper - counts[i])
        else:
            change = -min(-delta, counts[i] - lower)
        counts[i] += change
        delta -= change
    assert delta == 0 and sum(counts) == total
    rng.shuffle(counts)
    starts, ends = [], []
    allocated = 0
    for count in counts:
        starts.append(allocated)
        ends.append(allocated + count)
        allocated = (allocated + count + 255) // 256 * 256
    return counts, starts, ends, allocated


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", "--t", type=int, required=True, help="T: input token count")
    parser.add_argument("--groups", "--g", type=int, required=True, help="G: number of GEMM groups")
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=1536)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=int, default=0, help="NPU device index")
    parser.add_argument("--num-cores", "--cores", type=int, default=28,
                        help="Number of Cube cores used by the GEMM kernel (default: 28)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--peak-tflops", type=float, help="Matching dense FP8 Cube peak in TFLOPS")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(), help="Matching TileLang repository root")
    parser.add_argument("--check", action="store_true", help="Check first/middle/last valid row of every group")
    parser.add_argument("--dry-run", action="store_true", help="Print routing and shapes without importing torch or using NPU")
    args = parser.parse_args()
    if args.n <= 0 or args.k <= 0 or args.k % 64:
        parser.error("N must be positive; K must be a positive multiple of 64")
    if not 1 <= args.groups < 128:
        parser.error("This handoff supports 1 <= G < 128")
    if args.tokens <= 0 or args.topk <= 0:
        parser.error("T and TopK must be positive")
    if args.num_cores <= 0:
        parser.error("--num-cores must be positive")
    if args.device < 0 or args.warmup <= 0 or args.repeat <= 0:
        parser.error("device must be nonnegative; warmup/repeat must be positive")
    if args.peak_tflops is not None and (not math.isfinite(args.peak_tflops) or args.peak_tflops <= 0):
        parser.error("--peak-tflops must be finite and positive")
    if not args.dry_run and args.peak_tflops is None:
        parser.error("Supply --peak-tflops for your device's dense FP8 Cube configuration")
    return args


def main():
    args = parse_args()
    counts, starts, ends, m_alloc = make_routing(args.tokens, args.topk, args.groups, args.seed)
    if not 0 < m_alloc < 1048576:
        raise ValueError("This handoff requires 0 < M_alloc < 1048576")
    total_m = args.tokens * args.topk
    useful_flops = 2 * total_m * args.n * args.k
    print(json.dumps({
        "T": args.tokens, "TopK": args.topk, "G": args.groups,
        "N": args.n, "K": args.k, "M_total_valid": total_m,
        "kernel_num_cores": args.num_cores,
        "M_mean": total_m / args.groups, "M_per_group": counts,
        "M_alloc": m_alloc, "group_starts": starts, "grouped_layout": ends,
        "A_shape": [m_alloc, args.k], "B_shape": [args.groups, args.n, args.k],
        "D_shape": [m_alloc, args.n], "useful_flops": useful_flops,
        "scale": "prepacked INT16 UE8M0 unit scales, recipe=(1,1,32)",
        "warmup": args.warmup, "repeat": args.repeat,
        "peak_fp8_tflops": args.peak_tflops,
        "mfu_normalization": "--peak-tflops as supplied; no automatic scaling by core count",
        "timing": "msprof_detail device kernel duration; resident inputs; profiler flushes L2 per repeat",
        "setup_launches": "one explicit compile launch plus profiler initialization/estimate launches",
        "routing": "synthetic row counts within mean +/-10%; no token-level expert deduplication",
    }, indent=2), flush=True)
    if args.dry_run:
        return

    sys.path.insert(0, str(args.repo_root.resolve()))
    import torch
    import torch_npu  # noqa: F401 -- register the NPU backend
    from examples.ascend.deepgemm import api
    from tilelang.profiler import do_bench

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    available_cores = int(torch.npu.get_device_properties(args.device).cube_core_num)
    if args.num_cores > available_cores:
        raise ValueError(f"Requested {args.num_cores} Cube cores, but device exposes {available_cores}")
    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)
    print(f"Device: {torch.npu.get_device_name(args.device)}; API: {api.__file__}", flush=True)
    print(f"Kernel Cube cores: {args.num_cores} / available {available_cores}", flush=True)
    layout = torch.tensor(ends, dtype=torch.int32, device=device)
    a = torch.empty((m_alloc, args.k), dtype=torch.float8_e4m3fn, device=device)
    b = torch.empty((args.groups, args.n, args.k), dtype=torch.float8_e4m3fn, device=device)
    # Allocate in chunks to avoid a full-size FP32 temporary for the weights.
    for first in range(0, m_alloc, 1024):
        chunk = torch.randint(-2, 3, (min(1024, m_alloc - first), args.k), device=device)
        a[first:first + chunk.shape[0]].copy_(chunk.float().to(torch.float8_e4m3fn))
    for group in range(args.groups):
        chunk = torch.randint(-2, 3, (args.n, args.k), device=device)
        b[group].copy_(chunk.float().to(torch.float8_e4m3fn))
    # Zero physical padding explicitly; correctness checks only use valid rows.
    for end, next_start in zip(ends, starts[1:] + [m_alloc]):
        if next_start > end:
            a[end:next_start].copy_(torch.zeros((next_start - end, args.k), device=device).to(torch.float8_e4m3fn))

    # Physical MN-major storage, logical shapes [M,K/64] and [G,N,K/64].
    # 0x7f7f packs two UE8M0 exponents encoding scales (1.0, 1.0).
    sfa = torch.full((args.k // 64, m_alloc), 0x7F7F, dtype=torch.int16, device=device).T
    sfb = torch.full((args.groups, args.k // 64, args.n), 0x7F7F,
                     dtype=torch.int16, device=device).transpose(-2, -1)
    d = torch.empty((m_alloc, args.n), dtype=torch.bfloat16, device=device)
    gemm = api._make_m_grouped_fp8_gemm_contiguous(api.BindingLayout.NT)

    def run():
        # The current API has no num_cores argument: its descriptor obtains the
        # count through _num_cores. Override only for this synchronous host
        # launch, so heuristic selection and config.num_blocks use this value.
        # Packed scales avoid launching a separate scale conversion kernel.
        with patch.object(api, "_num_cores", return_value=args.num_cores):
            gemm((a, sfa), (b, sfb), d, layout, recipe=(1, 1, 32),
                 compiled_dims="nk", use_psum_layout=True)

    # Compile and initialize before profiling.
    run()
    torch.npu.synchronize()
    if args.check:
        for group, (start, end) in enumerate(zip(starts, ends)):
            if start == end:
                continue
            rows = sorted({start, (start + end - 1) // 2, end - 1})
            a_ref = torch.stack([a[row].cpu().float() for row in rows])
            b_ref = b[group].cpu().float()
            expected = (a_ref @ b_ref.T).to(torch.bfloat16)
            actual = torch.stack([d[row].cpu() for row in rows])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print("Correctness: PASS (sampled first/middle/last valid rows per group)", flush=True)
    else:
        print("Correctness: not checked (pass --check for sampled validation)", flush=True)

    profile = do_bench(run, backend="msprof_detail",
                       _n_warmup=args.warmup, _n_repeat=args.repeat,
                       early_stop_baseline=None)
    device_us = float(profile.dur_us)
    if not math.isfinite(device_us) or device_us <= 0:
        raise RuntimeError(f"Invalid device timing: {device_us}")
    actual_tflops = useful_flops / (device_us * 1e-6) / 1e12
    mfu = actual_tflops / args.peak_tflops * 100
    print(f"Device GEMM time: {device_us:.3f} us/iter")
    print(f"Effective throughput: {actual_tflops:.3f} TFLOPS")
    print(f"MFU: {mfu:.3f}% (FP8 Cube peak = {args.peak_tflops:g} TFLOPS)")
    print("MFU = 2 * (T * TopK) * N * K / (device_us * 1e-6 * peak_TFLOPS * 1e12)")
    print("Padding excluded from useful FLOPs; timing excludes input generation and scale packing.")


if __name__ == "__main__":
    main()
