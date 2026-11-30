# Basic Group GEMM on Ascend 950

`grouped_gemm.py` implements packed, static-shape FP16 forward Group GEMM:
`C_g = A_g @ B_g`, with A `[sum(M_g), K]`, B `[G, K, N]`, C `[sum(M_g), N]`.
It uses one persistent Cube kernel, explicit L0 operands for NN GEMM, FP32
accumulation, and partial M regions. It does not use the DeepGEMM API.

This is candidate **group3-v003**, prepared for manual device validation.
It has not yet been compiled or run on an Ascend device.

Compared with v002, all full/tail macro bodies share one per-core L1/L0
workspace. This removes per-segment L0B allocations that exceeded 64 KiB
in the previous F02 generated code. Static M, compact L0A/FIXP pitch and
per-K-iteration L1 padding initialization are retained. Packed A/B/C and
the FP16 numerical contract are unchanged. Deploy all four Python files:
`grouped_gemm.py`, `run.py`, `tile_plan.py`, and `check_l0b.py`.

Before any kernel call, the runner checks the generated FP16 L1-to-L0B
destination ranges against the total 64 KiB L0B capacity. Unsafe or unknown
address syntax stops the run and is recorded in `result.json`. This check
does not establish other resource bounds, synchronization or correctness.

| Case | Per-group M | Total M | K | N |
| --- | --- | --- | --- | --- |
| F01 | 64 | 64 | 8192 | 8192 |
| F02 | 64, 128, 256 | 448 | 8192 | 8192 |
| F03 | 63 | 63 | 8192 | 8192 |
| F04 | 100, 200, 300, 400 | 1000 | 8192 | 8192 |
| F05 | 63, 77, 111, 280 | 531 | 8192 | 8192 |

These are the five cases in `examples/grouped_gemm/example_grouped_gemm_fwd.py`.
The logical input/output shapes and FP16 dtype are retained; the Ascend tile
is 64x128x128, independently of the original GPU tile.

## Run on machine B

Use an environment with a build of this TileLang revision that supports
Ascend 950, plus compatible torch, torch_npu and CANN. Copy this directory
into the matching checkout or use the installed matching package. Run from
the TileLang repository root. Do not change a shared installation for this test.

Inspect shapes without loading device dependencies:

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --list-cases
```

First validate the previously failing F02 with 28 cores, without timing:

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --output group3-results/v003-f02-check
```

Then validate all five cases:

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --cores 28 --output group3-results/v003-check
```

Validate and then benchmark all cases, with explicit timing counts:

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --cores 28 --bench --warmup 5 --repeat 30 --inner-repeat 10 --output group3-results/v003-bench
```

Output directories must be new so earlier results cannot be overwritten.
To capture the terminal log as well, create its parent separately and use
`2>&1 | tee group3-v003.log` with `set -o pipefail` in Bash.
`--case F03` selects one diagnostic case; it is not full-suite validation.
`--cores` defaults to 28, matching the user's reported machine. The runner
records `cube_core_num` when available and rejects requests above the detected
limit, or above the reported 28-core limit if the property is unavailable.
Every case records its actual launch count and static segment plan.
`--stages 1` is available to diagnose pipeline issues;
report any change because it changes the compiled configuration.

All selected accuracy checks complete before timing begins. The runner checks
every logical output element against independent FP32 per-group matmul with
HF32 disabled, cast to FP16, using rtol=atol=0.01. Output starts as NaN.
The runner records errors and failures incrementally in `result.json`.
It also saves per-row mismatch counts for diagnosis; the existing
`assert_close` comparison and its tolerances remain authoritative.

For F04, inspect the generated M=36 tail: compact pitch must be 3 fractals
and FIXP source stride 48 rows, consistently with the MAD. The 8/44/16-row
tails similarly use 1/3/1 fractals. This is an inspection target, not a claim
that v003 has passed device validation.
First compare using the same B-machine compiler as v002 (reported revision
`de7cb70e...`), and report its actual loaded path/revision. Changing the compiler
and the candidate together prevents isolating the effect of this patch.

Timing uses NPU events around batches of `inner-repeat` calls and saves every
sample, median and mean. Compilation, reference calculations and allocations
are excluded. Event intervals can include host submission gaps; they are not
identical to msprof kernel durations. Cross-run differences alone are not
controlled optimization speedups.

Return `result.json`, generated `Fxx-kernel.txt` files, and the complete console
log. Attach the CANN/driver versions and `npu-smi info` output as available.
On a failure, return the traceback and saved JSON before modifying the source.
The JSON identifies source hashes, actual package paths, versions, case subset,
device and launch/timing options. CANN/driver exact versions are not inferred
from environment path names. No measured result is claimed by this delivery.
