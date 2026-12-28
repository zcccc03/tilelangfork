"""Ascend 960 grouped NT. Default: G=28, SG01–SG09, random M per expert."""
import random
import sys

from bench_many import check_scale, run
from group_scaled_gemm import _kernels, group_scaled_gemm, schedule, transform_group_a


def route(g, seed, low, high):
    if g < 1 or not 0 <= low <= high:
        raise ValueError("require G > 0 and 0 <= m-min <= m-max")
    rng = random.Random(seed)
    sizes = [rng.randint(low, high) for _ in range(g)]
    if not 0 < sum(sizes) < 2**31:
        raise ValueError("benchmark requires 0 < sum(M) < 2**31")
    return sizes


def operations(a, b, sa, sb, out, sizes, grid):
    import torch
    from batch_scaled_gemm import prepare_batch_sfb, transform_batch

    g, n, k = b.shape
    _, work = schedule(sizes)
    meta = torch.tensor(work, dtype=torch.int32, device="cpu").to(a.device)
    pack_a, gemm = _kernels(g, n, k, grid, a.device)
    fa = lambda: transform_group_a(sa, pack_a)
    fb = lambda: transform_batch(sb, False)
    pa = fa()
    cache = prepare_batch_sfb(sb)
    pb = cache.data
    check_scale(pa.unsqueeze(0), sa.unsqueeze(0), 1)
    check_scale(pb, sb, 32)
    return dict(full=lambda: group_scaled_gemm(a, b, sa, sb, sizes, out=out, cores=grid),
                cached=lambda: group_scaled_gemm(a, b, sa, cache, sizes, out=out, cores=grid),
                main=lambda: gemm(a, b, pa, pb, meta, out), sfa=fa, sfb=fb)


if __name__ == "__main__":
    sys.exit(run("group", operations, route))
