# Ascend 960 simulator precision: root cause of the MX scale misalignment

Status: **root-caused and fixed (verified in simulator)**. A6 has no real hardware
here, so every run uses the CANN 9.2.0-A6 `npusim -s Ascend960`.

## Symptom (inherited from the previous session)

`bench_group.py` on SG05, G=2, M∈[1,128] failed: `0/1 passed`, `calc_diff≈0.20`,
`rel_l2≈0.63`, all three scopes (`full`/`cached`/`main`), `nonfinite=0`,
`scale_bytes=pass`. The `kdiag` probe showed the applied MX scale exponent following
`j mod 4` instead of the correct `j mod 8`, with `11/25` blocks "wrong".

## What the sweep ruled out first

`opt_sweep.log` (the job the previous session launched and was killed before reading):
`-O0` and `-O1` **both** fail, with the identical `j mod 4` signature. So this is not
a bisheng optimisation-level miscompile.

## The decisive experiment

Single-variable change: `Plan.num_l0_stages` 2 → 1, everything else untouched.

```
wrong blocks:   L0=2 (repo default) = 11/25      L0=1 (patched) = 0/25
```

Full accuracy case, same patched build:

```
SG05,2,102,512,5120,pass,pass,...     <- 1/1 passed, Simulation SUCCESS
```

## Why this is the whole story, not a coincidence

Of the 25 probed blocks, only **11 discriminate** between the `j%8` (correct) and
`j%4` (wrapped) hypotheses — the other 14 satisfy `j%8 == j%4` and carry no
information either way. All 11 discriminating blocks showed `j%4` under L0=2, and
all 11 move to `j%8` under L0=1. Zero exceptions in both directions.

| block | discriminates | correct (j%8) | L0=2 | L0=1 |
|---|---|---|---|---|
| 4,5,6,7 | yes | 4,5,6,7 | 0,1,2,3 ✗ | 4,5,6,7 ✓ |
| 12,13,14,15 | yes | 4,5,6,7 | 0,1,2,3 ✗ | 4,5,6,7 ✓ |
| 20, 28 | yes | 4 | 0 ✗ | 4 ✓ |
| 159 | yes | 7 | 3 ✗ | 7 ✓ |
| 0,1,2,3,8..11,17,24,32,40,64,128 | no | — | — | — |

## Root cause

MX scale slots are keyed to the **data tile's own address**
(`alloc_l0a_sf` docstring: *"the hardware keys a tile's scale slots to the tile's
own address"*). With `num_l0_stages=2` the generated code double-buffers the L0A/L0B
tile by offsetting every access:

```c
// L0=2 (default, WRONG)                      // L0=1 (patched, CORRECT)
asc_copy_l12l0a_mx(la + j*32768, ...)         asc_copy_l12l0a_mx(la, ...)
asc_mmad_mx(..., la + j*32768, ...)           asc_mmad_mx(..., la, ...)
```

`la` is a 256×128 fp8 tile = 32768 B, so `la + j*32768` re-keys the scale slot on
every inner `j`. Meanwhile the scale source advances by only `j*2` int16 pairs
(= 4 scales = 128 K) per `j`, and each `gemm_blockscaled` call consumes
`mk=128` K = **4** MX K-blocks while the block stride seen by the probe is 1 block
per 32 K. The two advance rates disagree, so the applied exponent wraps with
period 4 — exactly the observed `j%4`.

With `num_l0_stages=1` the tile address is constant across `j`, the slot stays
keyed to the base address, and the mapping is correct.

## Caveat on scope

This is a **simulator-verified** finding. Whether the real Ascend 960 hardware
re-keys scale slots across a double-buffered L0 offset it is not possible to
confirm without hardware; the codegen pattern above is the plausible mechanism and
it reproduces deterministically on Ascend960. Treat "L0=2 is wrong" as established
for this toolchain and "needs an upstream codegen fix" as the recommended follow-up.

## Reproduce

The repo is **not modified** — the override is injected at import time by an
appended copy of `simshim` (`a6-demo/shim_l0/sitecustomize.py` reads
`W8_L0_STAGES`) so the checked-in files stay pristine.

```bash
# 1) full accuracy case with L0 single-buffered
bash a6-demo/full_l01.sh      # -> 1/1 passed, Simulation SUCCESS

# 2) kdiag only, ~12 min
L0_STAGES=1 bash a6-demo/exp_l0c.sh
python3 a6-demo/compare_l0.py # -> 11/25 vs 0/25 table above
```

Artifacts kept under `/home/z00957486/workspace/a6-demo/`:
`kdiagL01/diag_kdiag.json` (L0=1), `manual-verify/diag_kdiag.json` (L0=2),
`fullL01/group-G2-*/summary.csv`, `opt_sweep.log`, `manual-verify.log`.
