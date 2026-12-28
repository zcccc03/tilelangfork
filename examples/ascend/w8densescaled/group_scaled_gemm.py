"""M-grouped NT, compact expert-major A and C, no inter-group padding."""
from functools import lru_cache
from operator import index

from sg_plan import FIXED, launch_grid


def schedule(sizes):
    lengths = tuple(index(m) for m in sizes)
    if not lengths or min(lengths) < 0 or sum(lengths) >= 2**31:
        raise ValueError("expected nonnegative expert counts with total < 2**31")
    start, work = 0, []
    for expert, m in enumerate(lengths):
        for off in range(0, m, FIXED.bm):
            work.append((expert, start + off, min(m - off, FIXED.bm)))
        start += m
    return lengths, work


@lru_cache(maxsize=32)
def _kernels(g, n, k, cores, device):
    from sg_group_kernel import build_group, build_group_sfa
    return build_group_sfa(k), build_group(g, n, k, cores)


def transform_group_a(sfa, pack_a):
    import torch
    from scaled_gemm import pairs
    rows, groups = sfa.shape
    pa = torch.empty((groups // 2, rows), dtype=torch.int16, device=sfa.device)
    pack_a(pairs(sfa), pa)
    return pa


def group_scaled_gemm(a, b, sfa, sfb, sizes, *, out=None, cores=28, _inspect=None):
    """sizes is a host sequence of token counts in B expert order, including zeros."""
    import torch
    from scaled_gemm import check
    from batch_scaled_gemm import transform_batch, BatchSFB

    cores = index(cores)
    lengths, work = schedule(sizes)
    g, m = len(lengths), sum(lengths)
    _, n, k = b.shape
    dev = a.device
    if dev.type != "npu" or dev.index != torch.npu.current_device():
        raise ValueError("inputs must be on current NPU")
    if n <= 0 or n % FIXED.bn or not 0 < k <= 15360 or k % FIXED.bk or cores < 1:
        raise ValueError("require N,K multiples of 256, 0<K<=15360 and positive cores")
    check(a, (m, k), torch.float8_e4m3fn, dev)
    check(b, (g, n, k), torch.float8_e4m3fn, dev)
    check(sfa, (m, k//32), torch.float8_e8m0fnu, dev)
    cached = isinstance(sfb, BatchSFB)
    src = sfb.data if cached else sfb
    if cached:
        check(src, (g, k//64, n), torch.int16, dev)
    else:
        check(src, (g, n//32, k//32), torch.float8_e8m0fnu, dev)
    if out is None:
        out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
    check(out, (m, n), torch.bfloat16, dev)
    if not work:
        return out
    if any(out.data_ptr() == x.data_ptr() for x in (a, b, sfa, src)):
        raise ValueError("out aliases input")
    grid = launch_grid(cores, n, lengths)
    if grid > int(torch.npu.get_device_properties(dev.index).cube_core_num):
        raise ValueError("requested grid exceeds device Cube count")
    pack_a, gemm = _kernels(g, n, k, grid, dev)
    meta = torch.tensor(work, dtype=torch.int32, device="cpu").to(dev)
    pa = transform_group_a(sfa, pack_a)
    pb = src if cached else transform_batch(src, False)
    if _inspect is not None:
        _inspect(pa, pb)
    gemm(a, b, pa, pb, meta, out)
    return out
