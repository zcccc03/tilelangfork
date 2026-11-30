# Basic Group GEMM on Ascend 950

`grouped_gemm.py` implements packed, static-shape FP16 forward Group GEMM:
`C_g = A_g @ B_g`, with A `[sum(M_g), K]`, B `[G, K, N]`, C `[sum(M_g), N]`.
It uses one persistent Cube kernel, explicit L0 operands for NN GEMM, FP32
accumulation, and partial M regions. It does not use the DeepGEMM API.

This is candidate **group3-v001**, prepared for manual device validation.
It has not yet been compiled or run on an Ascend device.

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

Validate all cases:

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --output group3-results/v001-check
```

Validate and then benchmark all cases, with explicit timing counts:

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --bench --warmup 5 --repeat 30 --inner-repeat 10 --output group3-results/v001-bench
```

Output directories must be new so earlier results cannot be overwritten.
To capture the terminal log as well, create its parent separately and use
`2>&1 | tee group3-v001.log` with `set -o pipefail` in Bash.
`--case F03` selects one diagnostic case; it is not full-suite validation.
`--cores` defaults to 32. `--stages 1` is available to diagnose pipeline issues;
report any change because it changes the compiled configuration.

All selected accuracy checks complete before timing begins. The runner checks
every logical output element against independent FP32 per-group matmul with
HF32 disabled, cast to FP16, using rtol=atol=0.01. Output starts as NaN.
The runner records errors and failures incrementally in `result.json`.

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
