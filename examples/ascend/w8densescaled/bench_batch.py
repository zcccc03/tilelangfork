"""Batched accuracy and optional profiler. Default SG01, G=28."""
import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

from sg_plan import FIXED, M, PROJECTIONS
from verify import command, inputs, metrics, reference


def execute(args, folder, row):
    import torch
    import torch_npu
    torch.npu.set_device(args.device)
    import tilelang
    from batch_scaled_gemm import (batch_scaled_gemm, launch_batch, prepare_batch_sfb,
                                   transform_batch, validate)

    dev = torch.device("npu", args.device)
    g, m, n, k = row["shape"]
    name = torch.npu.get_device_name(args.device)
    row.update(device=name, cores=int(torch.npu.get_device_properties(args.device).cube_core_num),
               torch=torch.__version__, torch_npu=torch_npu.__version__, tilelang=tilelang.__file__,
               free_bytes=int(torch.npu.mem_get_info()[0]))
    if "950PR" not in name.upper().replace(" ", "").replace("-", "").replace("_", ""):
        raise RuntimeError(f"expected 950PR, got {name}")
    validate(g, n, k, dev)
    # Allocate once. Fill by byte copy, without device-side float8 casts or a second full batch.
    a, b, sa, sb = tensors = tuple(
        torch.empty((g, rows, cols), device=dev, dtype=dtype)
        for rows, cols, dtype in ((m, k, torch.float8_e4m3fn), (n, k, torch.float8_e4m3fn),
                                  (m, k//32, torch.float8_e8m0fnu), (n//32, k//32, torch.float8_e8m0fnu)))
    for i in range(g):
        cpu, sample = inputs(m, n, k, args.seed + i, dev)
        for dst, src in zip(tensors, sample):
            dst.view(torch.uint8)[i].copy_(src.view(torch.uint8))
        del cpu, sample, dst, src
    out = torch.empty((g, m, n), device=dev, dtype=torch.bfloat16)
    fa = lambda: transform_batch(sa, True)
    fb = lambda: transform_batch(sb, False)
    pa = fa()
    cached_b = prepare_batch_sfb(sb)
    pb = cached_b.data
    for tag, packed, raw, repeat in (("a", pa, sa, 1), ("b", pb, sb, 32)):
        for i in range(g):
            got = packed[i].cpu().t().contiguous().view(torch.uint8)
            expected = raw.view(torch.uint8)[i].cpu().repeat_interleave(repeat, dim=0)
            if not torch.equal(got, expected):
                raise AssertionError(f"scale {tag} mismatch in batch {i}")
    row["scale_bytes"] = "pass"
    ops = dict(full=lambda: batch_scaled_gemm(a, b, sa, sb, out=out),
               cached=lambda: batch_scaled_gemm(a, b, sa, cached_b, out=out),
               main=lambda: launch_batch(a, b, pa, pb, out),
               sfa=fa, sfb=fb)
    # Check one independent FP32 reference per batch. Compare cached and prepacked
    # paths to the verified full result, retaining only one extra BF16 device tensor.
    out.fill_(float("nan"))
    ops["full"]()
    torch.npu.synchronize()
    row["errors"] = []
    for i in range(g):
        cpu = tuple(x.view(torch.uint8)[i].cpu().view(x.dtype) for x in tensors)
        row["errors"].append(metrics(out[i], reference(cpu)))
    if any(e["mismatches"] for e in row["errors"]):
        raise AssertionError("batch GEMM mismatch, see per-batch errors")
    verified = out.clone()
    for scope in ("cached", "main"):
        out.fill_(float("nan"))
        ops[scope]()
        torch.npu.synchronize()
        for i in range(g):
            if not torch.equal(out[i].cpu(), verified[i].cpu()):
                raise AssertionError(f"{scope} mismatch in batch {i}")
    del verified
    row["accuracy"] = "pass"
    if args.bench:
        from benchmark import measure
        measure(ops, folder, row)
        tasks = json.loads((folder / "main/tasks.json").read_text())
        if len(tasks) != 5 or any("batch_1214" not in x["Name"] or int(x["Block Num"]) != FIXED.cores
                                  for x in tasks):
            raise RuntimeError("unexpected main kernel name, count or grid")
        us = statistics.median(float(x["Duration(us)"]) for x in tasks)
        if not 0 < us < float("inf"):
            raise ValueError("invalid main kernel duration")
        row.update(main_us=us, main_tflops=2*g*m*n*k/(us*1e6))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=PROJECTIONS, default="SG01")
    parser.add_argument("--g", type=int, default=28)
    parser.add_argument("--seed", type=int, default=1214)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.g <= 0:
        parser.error("G must be positive")
    _, n, k = PROJECTIONS[args.case]
    shape = [args.g, M, n, k]
    print(args.case, "G M N K", *shape, flush=True)
    if args.list:
        return
    folder = args.results / f"batch-{args.case}-G{args.g}-{time.time_ns()}"
    folder.mkdir(parents=True)
    print(folder, flush=True)
    row = dict(command=sys.argv, case=args.case, shape=shape, plan=vars(FIXED), seed=args.seed,
               commit=command("git", "rev-parse", "HEAD").strip(), smi=command("npu-smi", "info"),
               status="failed")
    try:
        execute(args, folder, row)
        row["status"] = "pass"
        print("pass", row.get("main_tflops", "accuracy only"))
    except Exception:
        row["exception"] = traceback.format_exc()
        raise
    finally:
        (folder / "result.json").write_text(json.dumps(row, indent=2, default=str))


if __name__ == "__main__":
    main()
