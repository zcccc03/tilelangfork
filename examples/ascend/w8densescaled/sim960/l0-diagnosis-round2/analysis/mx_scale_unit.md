# MX Scale address mapping in the A6 CANN package: 8-byte units (not 16)

Checked on 2026-12-29 in CANN 9.2.0-A6 (`/home/z00957486/workspace/Ascend_a6/cann-9.2.0`), and compared
with `cann-9.3.0-cmc-20261125` (newer build). Static reading of the AscendC basic API that feeds the
`load_cbuf_to_ca_mx` / `load_cbuf_to_cb_mx` intrinsics (the same intrinsics that
`asc_copy_l12l0a_mx` / `asc_copy_l12l0b_mx` call).

## Evidence

`x86_64-linux/asc/impl/basic_api/dav_9201/kernel_operator_mm_impl.h` (dav-9201 = Ascend 960), lines 341-355
(identical logic for L0B at lines 393-407, and in 5 further MX paths at 486/546/595/624/679):

```cpp
constexpr uint32_t MX_BUFFER_SCALE = 8; // mx buffer size is 8KB
...
uint64_t mxDstAddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)) / MX_BUFFER_SCALE;
load_cbuf_to_ca_mx(mxDstAddr, static_cast<__cbuf__ void*>(src1), loadMxDataParams.xStartPosition, ...);
```

`dst` is the L0A **data** tile address, so on dav-9201 the MX destination parameter is the data tile's
byte address divided by **8** (8-byte units; MX buffer is 8 KB).

`x86_64-linux/asc/impl/basic_api/dav_3510/kernel_operator_mm_impl.h` (950 family), lines 338-343:

```cpp
#if defined(__DAV_310R6__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))
constexpr uint32_t MX_BUFFER_SCALE = 8; // mx buffer size is 8KB in DAV310R6 or NPU9201
#else
constexpr uint32_t MX_BUFFER_SCALE = 16;
#endif
```

=> 16-byte units only for the 950 variants that are neither DAV310R6 nor NPU9201/9202.

`cann-9.3.0-cmc-20261125/.../dav_9201/kernel_operator_mm_impl.h`: every occurrence is
`MX_BUFFER_SCALE = 8` (lines 409, 460, 558, 608, 647, 676, 721, 773, 795, 811, 834) - unchanged in the newer build.

## TileLang side (the checkout under test)

`src/ascend/codegen/codegen_ascend.cc`, `EmitMxSfLoad_`:

```cpp
// The MX destination is the DATA tile's address in 16-byte units; the
// scale source must be viewed in its physical E8M0 representation.
EmitCApiCall_(is_l0a ? "asc_copy_l12l0a_mx" : "asc_copy_l12l0b_mx",
              {{op->args[0], "(uint64_t)(uintptr_t)(", ") / 16"}, ...
```
(unconditional `/ 16`, introduced with the Ascend 950 backend in e5a02f9a.)

## Consequence for dav-9201

`/ 16` and `/ 8` agree only when the data tile address is 0. For any non-zero L0A/L0B data address the
scale copy targets the wrong MX slot (half the expected index: 32768 -> 2048 instead of 4096, 16384 ->
1024 instead of 2048), while the MMAD, which locates scales from the data tile address, looks at the
correct one. This is consistent with every round-2 observation: L0=1 / address 0 passes, L0=2 (j=1 at
32768) fails with model_2, B2 (16384) fails identically, A1 (only 32768) yields all-zero output.

Not shown by these headers: the exact read-side behaviour of the 10-arg `asc_mmad_mx` (scale address is
implicit). Dynamic confirmation = replace `/ 16` by `/ 8` in the generated kernel on the simulator.
