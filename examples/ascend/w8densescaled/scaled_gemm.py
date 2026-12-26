"""Raw E8M0 public API. Keep the TileLang checkout on PYTHONPATH."""
import sys
from dataclasses import dataclass
from functools import lru_cache

import torch
from sg_plan import FIXED, M, SUPPORTED

RAW = (1, 32, 32)
PACKED = (1, 1, 32)


def check(x, shape, dtype, device):
    if (tuple(x.shape) != shape or x.dtype != dtype or x.device != device
            or not x.is_contiguous() or x.storage_offset() != 0):
        raise ValueError(f"expected contiguous offset-zero {shape} {dtype} on {device}")


def pairs(x):
    if sys.byteorder != "little":
        raise RuntimeError("MX pair layout requires little-endian")
    return x.view(torch.int16)


@lru_cache(maxsize=8)
def scale_kernel(device, is_a, rows, k):
    from sg_scale import build_scale
    return build_scale(is_a, rows, k)


def transform(x, is_a):
    rows = M if is_a else x.shape[0] * 32
    k = x.shape[1] * 32
    output = torch.empty((k // 64, rows), device=x.device, dtype=torch.int16)
    scale_kernel(x.device, is_a, rows, k)(pairs(x), output)
    return output.t()


@dataclass(frozen=True)
class PreparedB:
    # Explicit snapshot, owned by caller. No data_ptr cache or mutable global weights.
    data: torch.Tensor
    n: int
    k: int


def prepare_sfb(sfb):
    n, k = (d * 32 for d in sfb.shape)
    if (n, k) not in SUPPORTED or sfb.device.type != "npu" or sfb.device.index != torch.npu.current_device():
        raise ValueError("expected 1214 E8M0 weight scales on NPU")
    check(sfb, (n // 32, k // 32), torch.float8_e8m0fnu, sfb.device)
    return PreparedB(transform(sfb, False), n, k)


@lru_cache(maxsize=4)
def compiled(device, n, k):
    from sg_kernel import build_dense
    if torch.npu.get_device_properties(device.index).cube_core_num != FIXED.cores:
        raise RuntimeError("fixed 1214 requires 28 Cube cores")
    return build_dense(n, k)


def launch(a, b, pa, pb, out):
    compiled(a.device, b.shape[0], a.shape[1])(a, b, pa.t(), pb.t(), out)
    return out


def scaled_gemm(a, b, sfa, sfb, *, out=None):
    """C = dequant(A) @ dequant(B).T. sfb may be raw or prepare_sfb(raw)."""
    m, k = a.shape
    n = b.shape[0]
    dev = a.device
    if m != M or (n, k) not in SUPPORTED or dev.type != "npu" or dev.index != torch.npu.current_device():
        raise ValueError("expected supported 1214 M3584 shape on current NPU")
    check(a, (m, k), torch.float8_e4m3fn, dev)
    check(b, (n, k), torch.float8_e4m3fn, dev)
    check(sfa, (m, k // 32), torch.float8_e8m0fnu, dev)
    if out is None:
        out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
    check(out, (m, n), torch.bfloat16, dev)
    if isinstance(sfb, PreparedB):
        if (sfb.n, sfb.k) != (n, k):
            raise ValueError("prepared scale shape mismatch")
        check(sfb.data.t(), (k // 64, n), torch.int16, dev)
        src = sfb.data
    else:
        check(sfb, (n // 32, k // 32), torch.float8_e8m0fnu, dev)
        src = sfb
    if any(out.data_ptr() == x.data_ptr() for x in (a, b, sfa, src)):
        raise ValueError("out must not alias input")
    pb = src if isinstance(sfb, PreparedB) else transform(src, False)
    return launch(a, b, transform(sfa, True), pb, out)
