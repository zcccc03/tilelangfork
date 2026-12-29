# M8 - MX scale destination mapping /16 -> /8 (executed 2026-12-29 14:48-14:56)

Base: default double-buffered kernel (L0=2, tile 256x256, offsets 0/32768, original pipeline).
Only change: the two `asc_copy_l12l0{a,b}_mx` dst arguments emit `(uintptr_t)(la|lb + j*32768) / 8`
instead of `/ 16` (CANN 9.2.0-A6 dav_9201 basic API: `MX_BUFFER_SCALE = 8`). External shim only,
no backend change; `M8/src_vs_baseline.diff` is exactly those two lines. Separate cache dir; no file in
the cache changed and no compile happened during the runs.

| test | baseline-L0-2 (/16) | M8 (/8) |
|---|---|---|
| int | bit-exact | bit-exact |
| kA | FAIL, model_2 bit-exact | FAIL, model_2 bit-exact (identical numbers) |
| kdiag (period 7) | 12/26 wrong | 12/26 wrong, same per-block table |
| random FP8 bench | FAIL, calc_diff 0.199274 / 0.195963 | FAIL, calc_diff 0.199274 / 0.195963 (identical) |

=> On this npusim the value of the MX copy `dst` parameter (2048 vs 4096 for j=1; 16384/16 vs 16384/8
would be 1024 vs 2048 in B2) has NO observable effect: the device output is bit-identical for /16 and /8.

Consequences
* The /16 vs /8 discrepancy between tilelang and the CANN dav_9201 basic API cannot be confirmed
  dynamically on this simulator, and it does not explain the simulator failure.
* If both sides of the MX scale path followed the header contract (write slot = data_addr / 8, MMAD
  reads the slot of its data tile), M8 would have passed. It fails identically -> the simulator does
  not model the MX scale slot selection for non-zero L0 data addresses according to that contract.
  Which side (LOAD_MX_2Dv2 dst handling, MMAD implicit lookup, or both) is not observable here.
* The /8-vs-/16 codegen question is still a real header-level discrepancy for 9201/9202/DAV310R6 and
  should be judged on real hardware, not on this simulator.
