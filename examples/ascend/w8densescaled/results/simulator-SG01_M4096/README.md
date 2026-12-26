# SG01 M=4096 — msprof op simulator pipeline (Ascend 950PR)

Hardware pipeline data for the Dense A8W8 scaled GEMM (`dense_1214_kernel`) on
`Ascend950PR_9579`, produced by **`msprof op simulator`** inside the
`zccmlir` container — the same kernel and shape whose timing was committed
in `results/bench-.../SG01_M4096` (174.10 us, 555.06 TFLOPS, MFU 73.3 %).

## Command

The exact command used (literal form, as specified):

```bash
msprof op simulator \
  --aic-metrics=PipeUtilization,ResourceConflictRatio \
  --kernel-name="dense_1214_kernel" \
  --launch-count=7 \
  --soc-version=Ascend950PR_9579 \
  --output=/home/z00957486/workspace/tilelang_w8/msopprof_out \
  --application="$PY /root/_w8/run_sg01_sim.py"
```

Two facts established on this toolchain:

* `--application` accepts a **single executable**, not a command line with
  arguments. The operator program is therefore a small driver script
  (`run_sg01_sim.py`) that sets `sys.argv` and calls the example's own
  `verify.run()` — **no source file of the operator was modified**.
* `--kernel-name` matches the device symbol, confirmed in the generated code
  (`extern "C" __global__ __cube__ void dense_1214_kernel(...)`) and in the
  hardware profiler (`kernel_details.csv`). Matching is exact, not fuzzy.

`--aic-metrics` was accepted, but this CANN build does **not** emit
`op_summary.csv` / a pipe-utilization table for `op simulator`; it leaves the
per-instruction dump and per-core `trace.json`. The utilization figures here are
therefore computed from the tool's own timeline, by `make_artifacts.py`.

**Note on `--launch-count`:** the flag was passed as `7`, but the tool collected
**3** launches (it stops once the application finishes; the driver only issues a
bounded number of kernel launches inside the profiled window). The three launches
below are what was actually captured — the committed data is not padded or
re-indexed to look like seven.

## Method

Source of truth: `dense_1214_kernel/<launch>/simulator/core<N>.cubecore0/trace.json`
— a Chrome-tracing timeline with one "process" per pipe (SCALAR / CUBE / MTE1 /
MTE2 / FIXP / FLOWCTRL) and `ph='X'` events carrying real `ts` and `dur` (us).

```
PipeUtilization(p) = union(busy intervals of pipe p) / kernel span
kernel span        = max(end) - min(start) over that core's timeline
```

Correctness details that materially change the answer:

| Issue | Effect if ignored | Handling |
|---|---|---|
| `SET_FLAG` / `WAIT_FLAG` carry `is_duration_excluded=1, is_sync=1` and tile the whole timeline | **every** pipe reads ~99 %, looking saturated | excluded from occupancy, reported separately as `sync_stall` |
| `MOV_SPR_XN` is a scalar→SPR write billed under MTE1/MTE2/FIXP | overstates DMA occupancy | noted; work rows kept, sync rows dropped |
| The CSV `detail` column has broken CSV quoting (splits into ~19 fields) | metadata silently reads empty | timeline JSON used instead; CSV parser re-wraps the payload |

The old per-instruction `cycles` column was **not** used: it is a cross-call total
whose time base does not match the 1650 MHz cube clock (`cycles/us ≈ 5e3`), so any
summation over it is meaningless. Using the timeline avoids that entirely.

## Results (mean over 28 cube cores)

| pipe | launch 0 | launch 1 | launch 2 |
|---|---|---|---|
| **CUBE** | 84.01 % | 90.02 % | 89.60 % |
| **MTE2** | **99.10 %** | **99.32 %** | **99.61 %** |
| MTE1 | 74.03 % | 83.94 % | 82.82 % |
| FIXP | 19.79 % | 20.91 % | 19.06 % |
| SCALAR | 10.82 % | 11.37 % | 11.59 % |
| core span | 181.38 us | 170.04 us | 81.49 us |

![pipeline](pipeline.png)

## Reading

* **MTE2 is the bottleneck at ~99 %** across all three launches: the kernel is
  limited by HBM/L2→L1 data movement, not by cube arithmetic. `CUBE` topping out
  at 84–90 % while MTE2 is pinned is the classic signature of a memory-bound
  steady state.
* `FIXP` ~20 % and `SCALAR` ~11 % are not on the critical path.
* The hardware main kernel runs 174.10 us with 28 blocks (1 block/core). The
  simulator's per-core spans (181.4 / 170.0 / 81.5 us) are the same order of
  magnitude; CUBE utilization here is a **ratio inside the dump**, and should be
  compared against the hardware MFU (73.3 %), not read as microseconds.
* Why CUBE shows ~90 % here but hardware MFU is 73.3 %: MFU is measured against
  the dense-FP8 peak over wall time, while PipeUtil is CUBE busy time over the
  core's own simulated span. They are different denominators and are not expected
  to be equal. Closing that gap is what `ResourceConflictRatio` and tuning
  MTE2-side reuse would address.

## Provenance

The raw simulator dump is **4.1 GB** (28 cores × 3 launches, ~19 MB `trace.json`
each) and is deliberately **not** committed. Reproduce it with the command above,
or re-parse an existing dump with:

```bash
python3 make_artifacts.py <out_dir> <OPPROF_dir>
```

`checksums.txt` pins the sha256 of every input `trace.json` used for the numbers in
this directory, so a re-run can be verified byte-for-byte.

## Artifacts

| file | contents |
|---|---|
| `pipe_utilization.csv` | per launch × pipe: mean / min / max over 28 cores |
| `per_core_utilization.csv` | every core, every launch, every pipe (verbatim) |
| `summary.json` | method, per-launch spans, sync-stall, hardware cross-check |
| `checksums.txt` | sha256 of each input trace.json (84 files) |
| `pipeline.png` | utilization chart with hardware MFU reference line |
| `make_artifacts.py` | the reduction script (no device access needed) |
