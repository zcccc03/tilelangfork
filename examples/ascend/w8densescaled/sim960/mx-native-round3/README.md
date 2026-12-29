# Round 3 - native Ascend C probe for MX scale addressing (dav-9201)

> No real Ascend 960 hardware was available: every dynamic result here comes from the CANN 9.2.0-A6
> simulator (`npusim -s Ascend960`, device `Ascend960DT_968B7`). Static evidence from the CANN headers agrees.

Hand-written Ascend C kernels (CANN C-API only, no TileLang codegen) launched through a plain AscendCL host
program, to settle where MX scales are written and which ones the MMAD consumes.

- `REPORT.md`      full report: N (control), T (markers at two MX destinations), E (explicit scale start
                   addresses), I (instruction encoding via a controlled `.text` comparison)
- `src/`            `mx_probe.asc` (kernel), `mx_host.cpp` (host launcher)
- `scripts/`        build + run scripts used on the simulator host
- `evidence/`       `results.txt` (one line per run), `bindiff.txt` (I group), `manifest.txt` (SHA256)

Headline: the 10-argument `asc_mmad_mx` carries no scale address (it compiles to the same code as an
explicit scale start of 0), so it always consumes the scales at MX address 0, while tilelang writes them to
`data_address / 16`; with the 12-argument form and a consistent address the result is correct. See REPORT.md.
