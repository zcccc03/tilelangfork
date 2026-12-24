"""Raw E8M0 public API. Keep the TileLang checkout on PYTHONPATH."""
import sys
from dataclasses import dataclass
from functools import lru_cache

import torch
from sg_plan import SHAPES, plan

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


def transform(x, rows, k, is_a, impl="candidate"):
    raw = pairs(x)
    if impl == "candidate" and is_a and rows == 1:
        return raw.as_strided((1, k // 64), (1, 1))
    if impl == "deep":
        from deep_gemm import transform_sf_into_required_layout as convert
    else:
        from examples.ascend.deepgemm.api import _transform_sf_into_required_layout as convert
    return convert(raw, rows, k, RAW, is_sfa=is_a)


@dataclass(frozen=True)
class PreparedB:
    # Explicit snapshot, owned by caller. No data_ptr cache or mutable global weights.
    data: torch.Tensor
    n: int
    k: int


def prepare_sfb(sfb):
    n, k = (d * 32 for d in sfb.shape)
    if (n, k) not in SHAPES.values() or sfb.device.type != "npu":
        raise ValueError("expected 1214 E8M0 weight scales on NPU")
    check(sfb, (n // 32, k // 32), torch.float8_e8m0fnu, sfb.device)
    return PreparedB(transform(sfb, n, k, False), n, k)


@lru_cache(maxsize=128)
def compiled(device, n, k, config):
    from sg_kernel import build_dense
    return build_dense(n, k, config)


def launch(a, b, pa, pb, out, reuse=True):
    m, k = a.shape
    n = b.shape[0]
    available = torch.npu.get_device_properties(a.device.index).cube_core_num
    cfg = plan(m, n, k, available, reuse)
    compiled(a.device, n, k, cfg)(a, b, pa.t(), pb.t(), out)
    return out


def scaled_gemm(a, b, sfa, sfb, *, out=None, reuse=True):
    """C = dequant(A) @ dequant(B).T. sfb may be raw or prepare_sfb(raw)."""
    m, k = a.shape
    n = b.shape[0]
    dev = a.device
    if (n, k) not in SHAPES.values() or dev.type != "npu" or dev.index != torch.npu.current_device():
        raise ValueError("expected 1214 shape on current NPU")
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
    if not m:
        return out
    if any(out.data_ptr() == x.data_ptr() for x in (a, b, sfa, src)):
        raise ValueError("out must not alias input")
    pb = src if isinstance(sfb, PreparedB) else transform(src, n, k, False)
    return launch(a, b, transform(sfa, m, k, True), pb, out, reuse)
