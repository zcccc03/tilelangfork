# Round-2 L0 diagnosis of the Ascend 960 simulator MX scale error (B2 / A1 / S2)

Start with **REPORT.md** (Chinese). A6 (Ascend 960) has no real hardware on the test host;
every run uses the CANN 9.2.0-A6 `npusim -s Ascend960`. Tested commit: `2f18856f`.

| Path | Content |
|---|---|
| `REPORT.md` | environment, implementation differences, address table, real results, ruled-out / open causes, root-cause inference, next experiments |
| `summary.csv`, `analysis/summary.md` | per-experiment table (incl. per-expert metrics and kdiag tables) |
| `analysis/address_table.md` | kk = 0..3 / j = 0,1 addresses, MX scale `dst` parameters and event ids (derived from the generated C) |
| `scripts/` | external shim used for the round (plan override, bisheng option injection, on-disk source patch, diag, trace overlap, tables) |
| `evidence/<exp>/` | `diag.json`, `trace_overlap.txt`, `binary_sha256.txt`, `precompile.summary`, `cache_integrity.txt`, and the exact `group_1214_kernel` Ascend C + bisheng command that produced each binary |

The 682 MB of kernel caches, npusim logs and traces are kept on the host at
`/home/z00957486/workspace/a6-demo/l0-diagnosis-round2-20261229-1050/` (paths inside the scripts and
REPORT.md refer to that host layout). Nothing in this directory changes the kernels or the backend.
