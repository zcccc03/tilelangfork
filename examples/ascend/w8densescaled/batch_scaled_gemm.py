"""Dense strided batch A8W8 NT, with independent raw scales per batch."""
from dataclasses import dataclass
from functools import lru_cache

import torch
from scaled_gemm import check, pairs
from sg_plan import FIXED, M, SUPPORTED


@dataclass(frozen=True)
class BatchSFB:
    data: torch.Tensor  # contiguous [G, K/64, N] int16 snapshot


def validate(g, n, k, dev):
    if g < 1 or (n, k) not in SUPPORTED or dev.type != "npu" or dev.index != torch.npu.current_device():
        raise ValueError("expected positive G, supported N/K and current NPU")
    if torch.npu.get_device_properties(dev.index).cube_core_num != FIXED.cores:
        raise RuntimeError("batch 1214 requires 28 Cube cores")


@lru_cache(maxsize=32)
def _scale_kernel(device, is_a, rows, k, g):
    from sg_scale import build_scale
    return build_scale(is_a, rows, k, g)


def transform_batch(x, is_a):
    g, source_rows, groups_k = x.shape
    rows = source_rows if is_a else source_rows * 32
    k = groups_k * 32
    packed = torch.empty((g, k // 64, rows), dtype=torch.int16, device=x.device)
    _scale_kernel(x.device, is_a, rows, k, g)(
        pairs(x).view(g * source_rows, k // 64), packed.view(g * (k // 64), rows))
    return packed


def prepare_batch_sfb(sfb):
    g, nr, kr = sfb.shape
    validate(g, nr * 32, kr * 32, sfb.device)
    check(sfb, (g, nr, kr), torch.float8_e8m0fnu, sfb.device)
    return BatchSFB(transform_batch(sfb, False))


@lru_cache(maxsize=16)
def _compiled(device, g, n, k):
    from sg_batch_kernel import build_batch
    return build_batch(g, n, k)


def launch_batch(a, b, pa, pb, out):
    g, _, k = a.shape
    _compiled(a.device, g, b.shape[1], k)(a, b, pa, pb, out)
    return out


def batch_scaled_gemm(a, b, sfa, sfb, *, out=None):
    """Infer G from A. B and SFB have the same G, without implicit broadcasting."""
    g, m, k = a.shape
    _, n, _ = b.shape
    dev = a.device
    validate(g, n, k, dev)
    if m != M:
        raise ValueError(f"expected M={M}")
    check(a, (g, M, k), torch.float8_e4m3fn, dev)
    check(b, (g, n, k), torch.float8_e4m3fn, dev)
    check(sfa, (g, M, k // 32), torch.float8_e8m0fnu, dev)
    if isinstance(sfb, BatchSFB):
        src = sfb.data
        check(src, (g, k // 64, n), torch.int16, dev)
    else:
        src = sfb
        check(src, (g, n // 32, k // 32), torch.float8_e8m0fnu, dev)
    if out is None:
        out = torch.empty((g, M, n), dtype=torch.bfloat16, device=dev)
    check(out, (g, M, n), torch.bfloat16, dev)
    if any(out.data_ptr() == x.data_ptr() for x in (a, b, sfa, src)):
        raise ValueError("out must not alias input")
    pb = src if isinstance(sfb, BatchSFB) else transform_batch(src, False)
    return launch_batch(a, b, transform_batch(sfa, True), pb, out)
