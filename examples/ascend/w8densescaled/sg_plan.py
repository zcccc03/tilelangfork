"""One static 950PR experiment. No search or runtime shape heuristics."""
from dataclasses import dataclass

M, N, K = 4096, 2304, 5120
SMOKE = ("SG01", M, N, K)
CASES = [SMOKE]


@dataclass(frozen=True)
class Plan:
    bm: int = 128
    bn: int = 128
    bk: int = 256
    mad_m: int = 128
    mad_n: int = 128
    mad_k: int = 128
    num_l1_stages: int = 3
    num_l0_stages: int = 2
    num_sf_stages: int = 2
    sf_k_blocks: int = 4
    cores: int = 28


FIXED = Plan()
