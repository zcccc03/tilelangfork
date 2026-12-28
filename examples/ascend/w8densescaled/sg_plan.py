"""Shared static tiling. Device benchmarks specialize the launch grid separately."""
from dataclasses import dataclass

M, N, K = 3584, 2304, 5120
SMOKE = ("SG01", M, N, K)
CASES = [SMOKE]


@dataclass(frozen=True)
class Plan:
    bm: int = 256
    bn: int = 256
    bk: int = 256
    mad_m: int = 256
    mad_n: int = 256
    mad_k: int = 128
    num_l1_stages: int = 2
    num_l0_stages: int = 2
    num_sf_stages: int = 2
    sf_k_blocks: int = 4
    cores: int = 28


FIXED = Plan()

# One run per distinct (N,K). Gate and Up share the same projection shape.
PROJECTIONS = {
    "SG01": ("Shared Gate / Up", 2304, 5120),
    "SG02": ("Shared Down", 5120, 2304),
    "SG03": ("Attention WQ_A", 1280, 5120),
    "SG04": ("Attention WQ_B", 32768, 1280),
    "SG05": ("Attention WKV", 512, 5120),
    "SG06": ("Attention WO_B", 5120, 8192),
    "SG07": ("Indexer WQ_B", 4096, 1280),
    "SG08": ("Engram WKV", 25600, 6144),
    "SG09": ("DSpark Main Projection", 5120, 15360),
}
SUPPORTED = frozenset((n, k) for _, n, k in PROJECTIONS.values())


def launch_grid(cores, n, sizes):
    """One work item per (expert, M tile, N tile), skipping empty experts."""
    if cores <= 0:
        raise RuntimeError(f"invalid cube_core_num={cores}")
    blocks = sum((m + FIXED.bm - 1) // FIXED.bm for m in sizes)
    return min(cores, blocks * (n // FIXED.bn))


def device_grid(device, n, sizes):
    import torch
    cores = int(torch.npu.get_device_properties(device.index).cube_core_num)
    return launch_grid(cores, n, sizes)
