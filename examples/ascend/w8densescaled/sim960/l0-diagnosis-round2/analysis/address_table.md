# Address / synchronisation table (kk = 0..3, j = 0..1)

All values are **derived** from the generated Ascend C of each experiment. The C-API parameters (`dst` of asc_copy_l12l0*_mx, source offsets, event ids) are read from the generated text; the physical L0A/L0B byte addresses are derived from the C pointer arithmetic (fp8 elements == bytes). They were **not** observed in the simulator trace (trace events only carry pc/instr_id).

## baseline-L0-2

- Tile: MMAD 256x128x256, L0 stages = 2, L0A base = 0, L0B base = 0, per-j offset = 32768
- asc_copy_l12l0a_mx signature (CANN 9.2.0-A6, 9201): `(uint64_t dst, src, x_start_pos, y_start_pos, x_step, y_step, src_stride, dst_stride)`; generated call: `dst = (uintptr_t)(la + j*32768) / 16`, `y_start_pos = (kk & 3)*4 + j*2`
- asc_mmad_mx (10-arg fp8 wrapper) passes no scale address; the 12-arg variant underneath receives explicit `l0a_mx_buffer_start_addr` -> scale location is implicit in the 10-arg form
- Serialisation event (M->MTE1 id 2): no

| kk | j | L0A data addr (B) | L0B data addr (B) | L0A MX dst param (addr/16) | L0B MX dst param | SFA L1 src (int16 units) | SFB L1 src | MX y_start_pos | M->MTE1 wait | MTE1->M ev | MTE2->MTE1 ev (L1 data) |
|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 0 | ev 0 | ev 0 | ev 2 |
| 0 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 2 | ev 1 | ev 1 | - |
| 1 | 0 | 0 | 0 | 0 | 0 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 4 | ev 0 | ev 0 | ev 3 |
| 1 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 6 | ev 1 | ev 1 | - |
| 2 | 0 | 0 | 0 | 0 | 0 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 8 | ev 0 | ev 0 | ev 2 |
| 2 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 10 | ev 1 | ev 1 | - |
| 3 | 0 | 0 | 0 | 0 | 0 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 12 | ev 0 | ev 0 | ev 3 |
| 3 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 14 | ev 1 | ev 1 | - |

## B2

- Tile: MMAD 128x128x128, L0 stages = 2, L0A base = 0, L0B base = 0, per-j offset = 16384
- asc_copy_l12l0a_mx signature (CANN 9.2.0-A6, 9201): `(uint64_t dst, src, x_start_pos, y_start_pos, x_step, y_step, src_stride, dst_stride)`; generated call: `dst = (uintptr_t)(la + j*16384) / 16`, `y_start_pos = (kk & 3)*4 + j*2`
- asc_mmad_mx (10-arg fp8 wrapper) passes no scale address; the 12-arg variant underneath receives explicit `l0a_mx_buffer_start_addr` -> scale location is implicit in the 10-arg form
- Serialisation event (M->MTE1 id 2): no

| kk | j | L0A data addr (B) | L0B data addr (B) | L0A MX dst param (addr/16) | L0B MX dst param | SFA L1 src (int16 units) | SFB L1 src | MX y_start_pos | M->MTE1 wait | MTE1->M ev | MTE2->MTE1 ev (L1 data) |
|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | v*2048+65536 = 65536 | v*2048+69632 = 69632 | 0 | ev 0 | ev 0 | ev 2 |
| 0 | 1 | 16384 | 16384 | 1024 | 1024 | v*2048+65536 = 65536 | v*2048+69632 = 69632 | 2 | ev 1 | ev 1 | - |
| 1 | 0 | 0 | 0 | 0 | 0 | v*2048+65536 = 65536 | v*2048+69632 = 69632 | 4 | ev 0 | ev 0 | ev 3 |
| 1 | 1 | 16384 | 16384 | 1024 | 1024 | v*2048+65536 = 65536 | v*2048+69632 = 69632 | 6 | ev 1 | ev 1 | - |
| 2 | 0 | 0 | 0 | 0 | 0 | v*2048+65536 = 65536 | v*2048+69632 = 69632 | 8 | ev 0 | ev 0 | ev 2 |
| 2 | 1 | 16384 | 16384 | 1024 | 1024 | v*2048+65536 = 65536 | v*2048+69632 = 69632 | 10 | ev 1 | ev 1 | - |
| 3 | 0 | 0 | 0 | 0 | 0 | v*2048+65536 = 65536 | v*2048+69632 = 69632 | 12 | ev 0 | ev 0 | ev 3 |
| 3 | 1 | 16384 | 16384 | 1024 | 1024 | v*2048+65536 = 65536 | v*2048+69632 = 69632 | 14 | ev 1 | ev 1 | - |

## A1

- Tile: MMAD 256x128x256, L0 stages = 1, L0A base = 32768, L0B base = 32768, per-j offset = 0
- asc_copy_l12l0a_mx signature (CANN 9.2.0-A6, 9201): `(uint64_t dst, src, x_start_pos, y_start_pos, x_step, y_step, src_stride, dst_stride)`; generated call: `dst = (uintptr_t)(la + j*0) / 16`, `y_start_pos = (kk & 3)*4 + j*2`
- asc_mmad_mx (10-arg fp8 wrapper) passes no scale address; the 12-arg variant underneath receives explicit `l0a_mx_buffer_start_addr` -> scale location is implicit in the 10-arg form
- Serialisation event (M->MTE1 id 2): no

| kk | j | L0A data addr (B) | L0B data addr (B) | L0A MX dst param (addr/16) | L0B MX dst param | SFA L1 src (int16 units) | SFB L1 src | MX y_start_pos | M->MTE1 wait | MTE1->M ev | MTE2->MTE1 ev (L1 data) |
|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|---|
| 0 | 0 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 0 | ev 0 | ev 0 | ev 2 |
| 0 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 2 | ev 0 | ev 0 | - |
| 1 | 0 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 4 | ev 0 | ev 0 | ev 3 |
| 1 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 6 | ev 0 | ev 0 | - |
| 2 | 0 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 8 | ev 0 | ev 0 | ev 2 |
| 2 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 10 | ev 0 | ev 0 | - |
| 3 | 0 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 12 | ev 0 | ev 0 | ev 3 |
| 3 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 14 | ev 0 | ev 0 | - |

## S2

- Tile: MMAD 256x128x256, L0 stages = 2, L0A base = 0, L0B base = 0, per-j offset = 32768
- asc_copy_l12l0a_mx signature (CANN 9.2.0-A6, 9201): `(uint64_t dst, src, x_start_pos, y_start_pos, x_step, y_step, src_stride, dst_stride)`; generated call: `dst = (uintptr_t)(la + j*32768) / 16`, `y_start_pos = (kk & 3)*4 + j*2`
- asc_mmad_mx (10-arg fp8 wrapper) passes no scale address; the 12-arg variant underneath receives explicit `l0a_mx_buffer_start_addr` -> scale location is implicit in the 10-arg form
- Serialisation event (M->MTE1 id 2): yes

| kk | j | L0A data addr (B) | L0B data addr (B) | L0A MX dst param (addr/16) | L0B MX dst param | SFA L1 src (int16 units) | SFB L1 src | MX y_start_pos | M->MTE1 wait | MTE1->M ev | MTE2->MTE1 ev (L1 data) |
|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 0 | ev 0 + ev 2 (serial) | ev 0 | ev 2 |
| 0 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 2 | ev 1 + ev 2 (serial) | ev 1 | - |
| 1 | 0 | 0 | 0 | 0 | 0 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 4 | ev 0 + ev 2 (serial) | ev 0 | ev 3 |
| 1 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 6 | ev 1 + ev 2 (serial) | ev 1 | - |
| 2 | 0 | 0 | 0 | 0 | 0 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 8 | ev 0 + ev 2 (serial) | ev 0 | ev 2 |
| 2 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 10 | ev 1 + ev 2 (serial) | ev 1 | - |
| 3 | 0 | 0 | 0 | 0 | 0 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 12 | ev 0 + ev 2 (serial) | ev 0 | ev 3 |
| 3 | 1 | 32768 | 32768 | 2048 | 2048 | v*4096+131072 = 131072 | v*4096+139264 = 139264 | 14 | ev 1 + ev 2 (serial) | ev 1 | - |

