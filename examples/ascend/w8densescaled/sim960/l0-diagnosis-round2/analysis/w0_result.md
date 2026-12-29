# W0 - double-buffered DATA addresses + scales always written to the base slot + strict serialisation
# (executed 2026-12-29 15:22-15:37)

Base: default double-buffered kernel (L0=2, tile 256x256, data addresses 0 / 32768 kept).
Changes (external shim only, `W0/src_vs_baseline.diff`):
  1) both `asc_copy_l12l0{a,b}_mx` dst arguments -> constant 0 (base slot) instead of (data address)/16;
  2) the S2 serialisation protocol (explicit M->MTE1 event 2: wait before each j-iteration's copies,
     notify after each MMAD), so a scale write can never overwrite the slot under a running MMAD.
Separate cache dir; 0 cache files modified and 0 compiles during the runs; GEMM kernel.aibin differs
from the baseline's.

| test | baseline-L0-2 | S2 (serial, dst=addr/16) | M8 (dst=addr/8) | **W0 (serial, dst=0)** |
|---|---|---|---|---|
| int | bit-exact | bit-exact | bit-exact | bit-exact |
| kA | FAIL model_2 | FAIL model_2 | FAIL model_2 | **bit-exact (correct EXACT)** |
| kdiag (period 7) | 12/26 wrong | 12/26 wrong | 12/26 wrong | **0/26 wrong** |
| random FP8 bench | FAIL 0/1 | FAIL 0/1 | FAIL 0/1 | **PASS 1/1**, calc_diff 0, mismatches 141/69 (BF16 rounding, max_abs 0.25/0.125) |
| random bench mismatches identical to the passing L0=1 baseline (141/69) | - | - | - | yes |

=> On this npusim the 10-arg asc_mmad_mx consumes the MX scales from the BASE slot regardless of the
L0A/L0B data address of the tile it multiplies, and LOAD_MX_2Dv2 copies with a non-zero `dst` never
reach that slot (M8 / S2 / B2: j=1 sees the still-resident j=0 scales = model_2; A1: base slot never
written = all-zero output; W0: base slot refreshed before every MMAD = correct).

Caveat: W0 is a diagnosis, not a hardware fix. The CANN dav_9201 basic API writes scales to
data_address / 8, i.e. for real hardware the association is by data address; W0's "dst=0 for both
buffers" would then be wrong on hardware (both buffers' scales would land in one slot). Any
workaround chosen for production must be validated on a real Ascend 960; on the simulator, W0 shows
that data double-buffering itself is harmless once every MMAD sees fresh scales.
