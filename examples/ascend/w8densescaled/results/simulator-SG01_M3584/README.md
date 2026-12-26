# SG01 M=3584 — msprof op simulator pipeline (Ascend 950PR)

Performance + hardware pipeline test of the Dense A8W8 scaled GEMM
(`dense_1214_kernel`) at **M,N,K = 3584, 2304, 5120**, on the current
`w8densescaled` tip `5989b0ae` — the commit that moved SG01 to 256-cubed tiles
with double buffering:

```
bm=256 bn=256 bk=256  mad 256/256/128  l1_stages=2 l0_stages=2
sf_stages=2 sf_k_blocks=4 cores=28
```

Both the on-device timing and the simulator run were made from this exact commit
(`git rev-parse --short HEAD` printed `5989b0ae` at run time).

## Commands

Performance on device (device 0, `zccmlir`):

```bash
source /root/env_zcc.sh 0 && cd $SG_DIR
python -B -c "
import sg_plan, verify, benchmark, sys
sys.argv = ['benchmark.py','--device','0','--impl','candidate']
verify.run(benchmark.measure)"
```

Hardware pipeline (literal form, as specified):

```bash
msprof op simulator \
  --aic-metrics=PipeUtilization,ResourceConflictRatio \
  --kernel-name="dense_1214_kernel" \
  --launch-count=7 \
  --soc-version=Ascend950PR_9579 \
  --output=/home/z00957486/workspace/tilelang_w8/msopprof_out_m3584 \
  --application="$PY /root/_w8/run_sg01_sim.py"
```

`--application` takes a single executable, so the operator program is a small
driver that sets `sys.argv` and calls the example's own `verify.run()`.
**No operator source was modified.** `--kernel-name` matched the device symbol
exactly (`extern "C" __global__ __cube__ void dense_1214_kernel(...)`).
`--launch-count=7` was requested; **3 launches were actually captured** (the tool
stops when the application finishes).

## On-device performance

| metric | value |
|---|---|
| main kernel `dense_1214_kernel` | **127.24 us** (median of 5) |
| 5 samples | 127.347 / 127.158 / 127.207 / 127.424 / 127.241 us — **spread 0.21 %** |
| FLOPs (2MNK) | 84.557 GFLOP |
| **achieved** | **664.54 TFLOPS** |
| peak dense FP8 (28 Cube × 16×32×16 MAC × 1.65 GHz) | 756.94 TFLOPS |
| **MFU** | **87.79 % ▲** |
| Block Num | **28** (all cube cores) |
| accuracy | **PASS** — full/cached/main all `mismatches=0, max_abs=0.0, rel_l2=0.0` |

End-to-end (steady-state median, first cold sample dropped):

| scope | steady median | kernel time |
|---|---|---|
| full (input layout conversion included) | 132.15 us | 3.22 us |
| cached (B pre-packed) | 165.23 us | 65.32 us |
| main (both sides pre-packed) | **127.61 us** | **127.24 us** |
| sfa | 72.78 us | 3.07 us |
| sfb | 67.15 us | 1.37 us |

## Pipeline (mean over 28 cube cores)

| pipe | launch 0 | launch 1 | launch 2 |
|---|---|---|---|
| **CUBE** | **97.25 %** | **97.91 %** | **98.02 %** |
| MTE2 | 93.20 % | 75.59 % | 73.18 % |
| MTE1 | 44.90 % | 41.58 % | 41.49 % |
| FIXP | 21.12 % | 22.23 % | 22.28 % |
| SCALAR | 3.22 % | 2.87 % | 2.88 % |
| core span | 115.35 us | 114.59 us | 114.46 us |

![pipeline](pipeline.png)

## Reading: the 256-cubed change moved the bottleneck onto the cube

Comparing against the earlier M=4096 / 128-cubed run committed in
`results/simulator-SG01_M4096`:

| | M=4096, 128-cubed, l1=3 | **M=3584, 256-cubed, l1=2** |
|---|---|---|
| CUBE util | 84–90 % | **97–98 %** |
| MTE2 util | **99.1–99.6 % (pinned)** | 73–93 % |
| MFU (hardware) | 73.3 % | **87.8 %** |

* The 128-cubed kernel was **memory-bound**: MTE2 saturated and the cube starved.
  With 256-cubed tiles the arithmetic intensity per L1 load roughly doubles, and
  **CUBE is now the limiting pipe at 97–98 %**, i.e. the kernel is close to
  compute-bound.
* `FIXP` (~22 %) and `SCALAR` (~3 %) are well off the critical path.
* The hardware MFU (87.8 %) and simulator CUBE util (~98 %) still use different
  denominators (wall-clock vs per-core simulated span), so they are not expected
  to be identical; both point the same way — little head-room left on the cube.
* Remaining gap to the 756.94 TFLOPS peak is now mostly the cube's own
  occupancy/efficiency, not data supply.

## Method notes (same verified reduction as the M=4096 run)

* Source of truth: `dense_1214_kernel/<launch>/simulator/core<N>.cubecore0/trace.json`
  — one "process" per pipe, `ph='X'` events with real `ts` / `dur` (us).
* `PipeUtilization(p) = union(busy intervals of p) / kernel span`.
* `SET_FLAG` / `WAIT_FLAG` carry `is_duration_excluded=1` and tile the whole
  timeline; counting them makes every pipe read ~99 %. They are excluded from
  occupancy and reported as `sync_stall`.
* The per-instruction `cycles` column is **not** used: it is a cross-call total
  whose time base does not match the 1650 MHz cube clock.
* This CANN build does not emit `op_summary.csv` for `op simulator`; the numbers
  come from the tool's own timeline via `make_artifacts.py`.

## Provenance

Raw dump is multi-GB and is **not** committed. `checksums.txt` pins the sha256 of
every input `trace.json`, and `make_artifacts.py` reproduces the reduction offline:

```bash
python3 make_artifacts.py <out_dir> <OPPROF_dir>
```

| file | contents |
|---|---|
| `pipe_utilization.csv` | per launch × pipe: mean / min / max over 28 cores |
| `per_core_utilization.csv` | every core, every launch, every pipe |
| `summary.json` | method, spans, sync-stall, hardware cross-check |
| `checksums.txt` | sha256 of each input trace.json |
| `pipeline.png` | utilization chart with hardware MFU reference |
| `make_artifacts.py` | reduction script (no device access needed) |
