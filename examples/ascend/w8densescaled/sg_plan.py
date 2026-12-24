"""Static 1214 shape set and deterministic 950PR tile selection (no device imports)."""
from dataclasses import dataclass

SHAPES = dict(zip(("SG%02d" % i for i in range(1, 9)), (
    (2304, 5120), (5120, 2304), (1280, 5120), (32768, 1280),
    (512, 5120), (5120, 8192), (4096, 1280), (25600, 6144))))
MS = tuple(1 << i for i in range(14))
SMOKE = ("SG01", 128, 2304, 5120)
CASES = [(name, m, n, k) for name, (n, k) in SHAPES.items() for m in MS]


@dataclass(frozen=True)
class Plan:
    bm: int
    bn: int
    cores: int
    resident: bool
    stages: int = 3

    def l1(self, k):
        # 2 scale banks, each with K/64 int16 pairs per row, rounded to 16.
        a = self.bm * (k if self.resident else 256 * self.stages)
        b = self.bn * 256 * self.stages
        return a + b + 4 * (self.bm + self.bn) * ((k // 64 + 15) // 16 * 16)


def plan(m, n, k, available, reuse=True):
    if (n, k) not in SHAPES.values() or m < 1 or available < 1:
        raise ValueError((m, n, k, available))
    cap = min(28, available)
    bm = min(128, max(16, 1 << (m - 1).bit_length()))
    rows = (m + bm - 1) // bm
    # Avoid N16 strips. In SG05 one M tile therefore launches only 16 Cubes.
    bn = next((b for b in (128, 64) if rows * (n // b) >= cap), 32)
    tiles = rows * (n // bn)
    p = Plan(bm, bn, min(tiles, cap), False)
    r = Plan(bm, bn, p.cores, True)
    if reuse and rows == 1 and tiles > cap and m <= 32 and r.l1(k) <= 480 * 1024:
        return r
    return p
