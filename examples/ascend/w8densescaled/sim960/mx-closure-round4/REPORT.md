# Round 4 — MX Scale 寻址代码级证据 + A5/A6 双向实证 + SG05 双缓冲闭环

日期：2026-12-30
基线：仓库 `b2ab530ca`（分支 `w8densescaled`）。本轮**未修改任何后端源码、生产算子、默认 Plan
或历史实验目录**；改动全部为本目录下的新增文件。
实验目录（仓库内）：`examples/ascend/w8densescaled/sim960/mx-closure-round4/`
原始运行目录（含 caches / npusim report，未入库）：`/home/z00957486/workspace/a6-demo/mx-closure-round4-20261230-102512/`

## 证据来源标注（全文严格遵守）

| 标记 | 含义 |
|---|---|
| `[静态]` | 头文件 / TableGen / 机器码原文，可逐字复核 |
| `[A5真机]` | **Ascend950PR 真机**（`zccmlir`，CANN 9.3.0，8 卡） |
| `[A6仿真]` | `npusim -s Ascend960` 仿真器（`zccA6`，CANN 9.2.0-A6）。**本环境无 Ascend960 真机，仿真通过 ≠ 960 真机通过** |

---

## 0. 结论速览

| 问题 | 答案 | 依据 |
|---|---|---|
| 10 参 / 12 参 `asc_mmad_mx` 是否发射不同 opcode？ | **否。同一个 LLVM intrinsic、同一个 opcode，仅高 32 位填什么由调用者决定** | `[静态]` |
| A5 是否"硬件隐式推导 scale 位置"？ | **不是按 `data/16` 推导。A5 读的就是基址槽 0** | `[A5真机]` |
| A6 是否消费高 32 位？ | **是。CANN 的 A6 路径全部显式传 `data/8`** | `[静态]` |
| A5/A6 差异是硬件/ISA 语义变化还是上层 API 变化？ | **ISA 相同，是上层 API 约定不同**（CANN 9.3.0 中 9201 只有带 scale 的重载，3510 只有不带的） | `[静态]` |
| 修复后 SG05 双缓冲能否跑通？ | **能，A6 仿真全绿**：diag `int/kA/kdiag` 两专家 `exact=1.0`，bench `pass`，重叠 96.6% | `[A6仿真]` |

---

## 1. 代码级与反汇编证据

### 1.1 `MMAD_MX` 宏与底层 builtin —— 6 个重载不产生不同指令

文件：`cann-9.2.0/tools/bisheng_compiler/lib/clang/15.0.5/include/__clang_cce_aicore_functions.h`

`MMAD_MX(CCTYPE, CATYPE, CBTYPE)` 宏定义在 **2417–2498 行**（`[静态]`）。
（注：`b2ab530ca` 文档写的是 2500 行，这是 `MMAD_MX(float, float8_e4m3_t, float8_e4m3_t);` 实例化语句所在行，宏体本身从 2417 开始。）

宏体内六个重载，**全部**以 `CCE_SCALAR(mad_mx)` 结尾（2425/2435/2450/2462/2479/2493 行），例如 10 参形式：

```c
2419:      __cc__ CCTYPE *matrixC, uint64_t BTAddr, __ca__ CATYPE *matrixA,
2420:      __cb__ CBTYPE *matrixB, uint16_t M, uint16_t K, uint16_t N,
2421:      uint8_t unit_flag_ctrl, bool gemv_ctrl, bool BTbuf_ctrl,
2422:      bool zero_Cmatrix_ctrl) {
2423:    uint64_t xd = ((uint64_t)matrixC) & 0xffffffffULL |
2424:                  ((BTAddr & 0xffffffffULL) << 32);
2425:    CCE_SCALAR(mad_mx)
2426:    ((__cc__ CCTYPE *)xd, matrixA, matrixB, M, K, N, unit_flag_ctrl,
2427:     gemv_ctrl, BTbuf_ctrl, zero_Cmatrix_ctrl);
```

`CCE_SCALAR(FUNC)` = `__cce_scalar::FUNC`（同文件 27 行）。
`__cce_scalar::mad_mx` 是 builtin 别名（`cce_aicore_intrinsics.h:1467`）：

```c
1467: __attribute__((clang_builtin_alias(__builtin_cce_mad_mx))) void mad_mx(...);
```

**变参声明 `(...)`，只有一个 builtin。**

后端 TableGen 同样只有一个 opcode（`BiSheng-CCE-master/llvm/lib/Target/HiIPU/HiIPUGenIntrinsics.td`）：

```tablegen
1007: defm MMAD_MX_e4m3e4m3 : MMAD_MX_CFG<"mad_mx", "vf*5m*3m*4ULi", "e4m3e4m3", 0b00100,
                                         "dav-c310|dav-c310-cube|dav-920r1|dav-920r1-cube">;
```

`MMAD_MX_CFG` 的 `ArgNames`（999 行）只声明 10 个逻辑参数，而操作数 `$arg0/$arg1/$arg2` 是**三个 64 位寄存器**，其余位域由 `$arg3..$arg9`（971–978 行）拼装。

> **回答**：2 个不带 scale 的重载**没有**发射不同的 opcode 或"隐式模式开关"。它们与显式重载调**同一条指令**，区别只在于**调用者如何构造那三个 64 位字** —— 不带 scale 时高 32 位就是 `0`。

### 1.2 CANN 9.2.0-A6：写侧 `/8`，读侧 `/8` 且 13 参

文件：`cann-9.2.0/x86_64-linux/asc/impl/basic_api/dav_9201/kernel_operator_mm_impl.h`

**写侧**（341–355 行，`[静态]`）：

```cpp
341:  constexpr uint32_t MX_BUFFER_SCALE = 8; // mx buffer size is 8KB
350:  uint64_t mxDstAddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)) / MX_BUFFER_SCALE;
352:  load_cbuf_to_ca_mx(mxDstAddr, static_cast<__cbuf__ void*>(src1), ...);
```

**读侧 MmadImpl**（485–494 行，`[静态]`）：

```cpp
486:  constexpr uint32_t MX_BUFFER_SCALE = 8;
489:  uint64_t l0aMxBufferStartAddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(a)) / MX_BUFFER_SCALE;
490:  uint64_t l0bMxBufferStartAddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b)) / MX_BUFFER_SCALE;
491:  mad_mx(
492:      c, 0, (__ca__ AType*)a, l0aMxBufferStartAddr, (__cb__ BType*)b, l0bMxBufferStartAddr, mmadParams.m,
493:      mmadParams.k, mmadParams.n, mmadParams.unitFlag, mmadParams.disableGemv, mmadParams.cmatrixSource,
494:      cmatrixInitVal);
```

**读侧全部显式计算 `a/8`、`b/8` 并调用 13 参 `mad_mx`。** 同一文件中 595–599、624–628、679–683 行是同样的写法。

**C-API 层**（`instr_impl/npu_arch_9201/cube_compute_impl/asc_mmad_mx_impl.h`，`[静态]`）：

```cpp
255: __aicore__ inline void asc_mmad_mx_impl(          // 10 参（无 scale）
256:     ... __ca__ fp8_e4m3fn_t* a_matrix, __cb__ fp8_e4m3fn_t* b_matrix, ...
263:         mad_mx(
264:             c_matrix, a_matrix_tmp, b_matrix_tmp, left_height, n_dim, right_width, unit_flag, disable_gemv,
265:             c_matrix_source, c_matrix_init_val);   // <- 10 参

269: __aicore__ inline void asc_mmad_mx_impl(          // 12 参（带 scale）
277:         uint64_t l0a_mx_buffer_start_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(scale_a_matrix));
278:         uint64_t l0b_mx_buffer_start_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(scale_b_matrix));
279:         mad_mx(
280:             c_matrix, 0, a_matrix_tmp, l0a_mx_buffer_start_addr, b_matrix_tmp, l0b_mx_buffer_start_addr, ...
```

> **勘误**：`b2ab530ca` 第 2 节称 10 参版本"调用 9 参数 `mad_mx`" —— **错**，是 10 参。

**datamove 调用链**（`[静态]`）：

```
asc_copy_l12l0a_mx                         instr_impl/npu_arch_9201/cube_datamove_impl.h:234
  └─ asc_copy_l12l0a_mx_impl               .../cube_datamove_impl/asc_copy_l12l0a_mx_impl.h:33,50
       └─ load_cbuf_to_ca_mx(dst, ...)     （同一行）
```

### 1.3 `dav_3510` 的读侧：MX 分支只对 9201/9202 生效

文件：`cann-9.2.0/x86_64-linux/asc/impl/basic_api/dav_3510/kernel_operator_mm_impl.h`

**写侧**（339–343 行，`[静态]`）：

```cpp
339: #if defined(__DAV_310R6__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))
340:     constexpr uint32_t MX_BUFFER_SCALE = 8; // mx buffer size is 8KB in DAV310R6 or NPU9201
341: #else
342:     constexpr uint32_t MX_BUFFER_SCALE = 16;   // <- A5 (dav-3510)
343: #endif
```

**读侧**（491–507 行，`[静态]`）：

```cpp
491:  if constexpr (isMx) {
492:      constexpr uint32_t MX_BUFFER_SCALE = 8;
495:      uint64_t l0aMxBufferStartAddr = ... (a) / MX_BUFFER_SCALE;
496:      uint64_t l0bMxBufferStartAddr = ... (b) / MX_BUFFER_SCALE;
497: #if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
498:      mad_mx(c, 0, (__ca__ AType*)a, l0aMxBufferStartAddr, ...,   // 13 参
502: #elif defined(__NPU_ARCH__) && __NPU_ARCH__ == 9202
503:      mad_mx(...);                                                // 15 参
507: #endif
```

> **关键**：`dav_3510` 文件里 MX 读侧**被 `#if __NPU_ARCH__ == 9201/9202` 完全包住**。真正编译成 `dav-3510`（A5）时两条分支都不成立，`isMx` 路径**不产生任何 `mad_mx` 调用**。
> 这与 1.5 的 TableGen 对应：`MMAD_MX_e4m3e4m3` 的 feature 列表是 `dav-c310|dav-920r1`，**不含 `dav-3510`**。

### 1.4 CANN 9.3.0：9201 只剩带 scale 的重载，3510 只剩不带的

解析 `reg_base_impl/npu_arch_{9201,3510}/cube_compute_intf_impl.h` 全部 `asc_mmad_mx` 定义（`[静态]`，见 `evidence/t12b_argcount.txt`）：

| 架构 | 定义数 | 带 scale | 不带 scale | 参数个数 |
|---|---:|---:|---:|---|
| **npu_arch_9201（A6）** | 30 | **30** | **0** | 11, 12 |
| **npu_arch_3510（A5）** | 24 | **0** | **24** | 9, 10 |

**9.2.0-A6 与 9.3.0 在 12 参签名上的确切差异**（`[静态]`）：

| | CANN 9.2.0-A6 (9201) | CANN 9.3.0 (9201) |
|---|---|---|
| scale 参数类型 | `__ca__ fp8_e8m0_t*` / `__cb__ fp8_e8m0_t*` | **`uint64_t`** |
| unit_flag 类型 | `uint8_t` | **`asc_unit_flag_mode`** |

9.2.0：`asc_mmad_mx_impl.h:270` `__ca__ fp8_e8m0_t* scale_a_matrix`
9.3.0：`cube_compute_intf_impl.h:275` `__ca__ fp8_e4m3fn_t* a_matrix, uint64_t scale_a_matrix`

> 对 TileLang 后端的影响：若同时兼容两个 CANN 版本，必须用**地址值**（`uint64_t`）而非指针类型调用，或写两个重载分支。

### 1.5 各层 API 如何按 A5/A6 区分

| 层 | A5（dav-3510） | A6（dav-9201） |
|---|---|---|
| **pto** | `pto/npu/a5/TMatmulCommon.hpp:38-48`：`TMatmulMx(TileRes, TileLeft, TileRight, m,k,n)` → `mad_mx(c,a,b,m,k,n,...)` **10 参，无 scale** | `pto/npu/a6/TMatmul.hpp:165`：`TMatmulMX` 模板带 **`TileLeftScale` / `TileRightScale`**，scale 是一等参数 |
| **tensor_api** | `impl/tensor_api/arch/cube/mmad/mmad_impl/instruction.h:106-122`：`mmad_mx_instr` → `asc_mmad_mx(dst, fm, filter, m,k,n, unit_flag, ...)` **10 参** | 同上文件不适用于 9201（9.3.0 的 9201 无 10 参重载） |
| **C-API** | 只有 9/10 参 | 只有 11/12 参 |
| **basic_api** | `dav_3510/...`：写 `/16`，读侧 MX 分支仅 9201/9202 | `dav_9201/...`：写 `/8`，读 `/8` 且 13 参 |

### 1.6 `ASC_DEPRECATED` 的真实方向（勘误）

宏定义（`asc/include/c_api/defs/macro.h:14-16`，`[静态]`）：

```c
14: #define ASC_DEPRECATED(version, removal_date, replacement)
15:     [[deprecated("Deprecated since " #version ", Will be removed after " removal_date ", Use " #replacement
16:                  " instead.")]]
```

第三个参数是**替代方案**。实际标注（`asc/include/c_api/composite/cube_compute_composite.h:91-95`，`[静态]`）：

```cpp
91: ASC_DEPRECATED(9.2.0, "2027/09/07", asc_mmad_mx and asc_sync)
92: __aicore__ inline void asc_mmad_mx_sync(
```

> **即 `asc_mmad_mx_sync` 被弃用，应改用 `asc_mmad_mx` + `asc_sync`。**
> **`b2ab530ca` 第 3.2 节写反了**（原文写成"`asc_mmad_mx`+`asc_sync` 被弃用、改用 `asc_mmad_mx_sync`"）。

### 1.7 反汇编（含 32 位指令字）

**Z10 / Z12_0 / Z12_4096**（`[静态]`，9.3.0 `llvm-objdump -D`）：

| 变体 | 偏移 | 指令字 | 汇编 | A/B 寄存器来源 |
|---|---|---|---|---|
| **Z10**（10 参） | `0x1c8` | **`f30e4200`** | `MMAD_MX.e4m3e4m3 [X7],[X4],[X4],X0` | `X4` = `#32768` |
| **Z12_0**（12 参，scale=0） | `0x1c8` | **`f30e4200`** | **与 Z10 完全相同** | `X4` = `#32768` |
| **Z12_4096**（12 参，scale=4096） | `0x1d0` | **`f30e2100`** | `MMAD_MX [X7],[X2],[X2],X0` | `X2` = `32768 + (4096<<32)` |

Z10 与 Z12_0 的 `.text` 逐字节相同（SHA256 均为 `5db704684c409cdcf7541984620f2bf1eb0e6f414c02dea017841d9c3a61e9d4`）。
Z12_4096 多两条 `MOVI X2,#32768` / `MOVK X2,#4096,#2`，opcode 高半字 `f30e` 不变，仅寄存器号不同。

> **`evidence/bindiff.txt` 勘误**：该文件写 `Z12_4096 ... identical to Z10: True`，**实际应为 False**（`Z12_0` 才是 True）。脚本 `s14_bindiff.sh` 中 `s40`/`s0` 变量与打印标签混淆。结论不受影响。

**A5（dav-3510）vs A6（dav-9201）baseline-L0-2**（`[静态]`）：

```asm
; A5  j=0                                             A6  j=0
388: 76229214 LOAD_L1_TO_L0A_MX_2DV2 [X17],[X9],X4,X5   3c8: 761bf08c LOAD_L1_TO_L0A_MX_2DV2 [X13],[X31],X1,X3
38c: 7623b215 LOAD_L1_TO_L0B_MX_2DV2 [X17],[X27],X4,X5  3cc: 761ab08d LOAD_L1_TO_L0B_MX_2DV2 [X13],[X11],X1,X3
3a8: f30cb590 MMAD_MX.e4m3e4m3 [X6],[X11],[X11],X4      3e8: f31ad684 MMAD_MX [X13],[X13],[X13],X1

; 稳态                                     （A5 j=1 / A6 j=1 同理）
5e4: 760c9c94 LOAD_L1_TO_L0A_MX [X6],[X9],X25,X5        618: 761bf78c LOAD_L1_TO_L0A_MX [X13],[X31],X15,X3
5e8: 760dbc95 LOAD_L1_TO_L0B_MX [X6],[X27],X25,X5       620: 761ab78d LOAD_L1_TO_L0B_MX [X13],[X11],X15,X3
620: f30c6364 MMAD_MX [X6],[X6],[X6],X25                654: f31ad6bc MMAD_MX [X13],[X13],[X13],X15
```

两边 `MMAD_MX` 的**操作数是同一个寄存器**（A5 `X6`、A6 `X13` 既做 A 又做 B），高 32 位为 **0**（隐式形式）。opcode 高半字 `f30c`/`f31a` 差异来自寄存器编号编码，不是语义差异。**唯一的实质差异是 `LOAD_L1_TO_L0{A,B}_MX` 的 dst：A5 用 `/16`，A6 用 `/8`。**

**Round-2 `A1` 的 `[cube_invld_input]`**（未截断 `run.log`，共 480 行）：

```
[error] ... [cube_invld_input] (PC: 0x9000b1166c) CUBE : (Binary: 0xf31b6b5c) (ID: 030027)
        MMAD_MX dtype:E4M3E4M3 XD:0x0 XN:0x8000 XM:0x8000 XT:0xa000000100080100 id: 30027
```

两种模式：`XD:0x0 XN:0x8000 XM:0x8000`，`XT` 分别是 `0x2000000100080100`（468 次）和 `0xa000000100080100`（12 次）。

> **必须如实说明**：`cube_invld_input` **只在 A1 出现（480 次）**；`B2 / S2 / baseline-L0-2 / baseline-L0-1` 全部为 **0 次**。
> 因此它反映的是 A1 特有的非法输入（数据被搬到 32768 而 L0 只按单缓冲分配，地址越界），**不能作为 baseline 错位机制的通用证据**。

---

## 2. A5 真机原生探针 `[A5真机]`

环境：`zccmlir`，CANN 9.3.0 weekly，`--npu-arch=dav-3510`，Ascend950PR。
内核：`src/mx_probe_a5b.asc`（10 参 `asc_mmad_mx`，scale 写在 `DATA_ADDR/16 + offset`），M=256 K=128 N=256，FP8 E4M3 全 1.0，单次串行 MMAD。
完整输出：`evidence/t2_a5_probe.txt`

### 2.1 环境适配（必须记录的两处）

1. **`DATA_ADDR=32768` 在 A5 上非法**：L0A = 64 KiB（`asc/include/utils/base/sys_constants.h:42 ASC_L0A_SIZE = 64*1024`），`32768 + 32768` 越界。
   实测报错 `errcode 263,131: The address of the LOAD2D instruction to write L0A/L0B is out of bounds`。
   → 改用 **`DATA_ADDR=8192`**（8192 + 32768 = 40960 < 65536）。
2. **`asc_copy_l0c2gm` 签名**：探针原为 9201 写的 14 参形式在 A5 上可用（与 tl 生成的 A5 内核逐字一致），但需要正确的 `asc_quant_mode` 等枚举。

### 2.2 干净的单写测试（无别名干扰）

| 用例 | 写入 | 期望 | **实测** | 判定 |
|---|---|---|---|---|
| `ONLY_BASE` | data@8192，**只写基址** e=1 | 若读基址 → 全 512 | **全 512**（65536/65536） | **读基址** |
| `ONLY_N` | data@8192，**只写 base+256** e=1 | 若读 base+256 → 256 | 49152 个 **131072**（=128×2^(1+9)，说明 A 侧仍是未写的 e=0，B 侧不受控） | **未读 base+256** |
| `ONLY_0_ADDR` | data@0，只写基址 e=1 | 全 512 | **全 512** | 对照，一致 |

### 2.3 判别组（基址与非零槽都写）

| 用例 | 配置 | 结果（count） |
|---|---|---|
| `A5N` | data@0，只写基址 e=0 | 128×65536 |
| `A5T1` | data@8192，base=e0，DSTN(+256)=e1 | 128×16384，256×49152 |
| `A5T2` | data@8192，base=e1，DSTN(+256)=e0 | 256×16384，128×49152 |
| `A5T3` | 同 T1，但 **DSTN 先写** | **128×65536** |
| `A5CN` | data@8192，基址**不写**，DSTN=e1 | 128×31904（近似），256×49152 |
| `A5M8` | data@8192，base=e0，DSTN(+512)=e1 | 128×32768，256×32768 |

> **T1 与 T3 只差写入顺序，结果却完全不同**（T1 混合 / T3 全 128）。
> 说明非零槽的写入**存在覆盖/别名**，无法用"混合命中"去证明"消费槽 2048"。
> 因此**唯一可信的是 2.2 的单写测试**。

### 2.4 反汇编：A5 的 MMAD 高 32 位确实是 0

```
  e8:  07142000  MOVI X10, #8192                 ; X10 = 0x2000，高 32 位 = 0
 144:  6c146410  LOAD_L1_TO_L0A_2DV2.b8 [X10], [X6], X8, X4, #0
 148:  6c142411  LOAD_L1_TO_L0B_2DV2.b8 [X10], [X2], X8, X4, #0
 1c8:  f30ca504  MMAD_MX.e4m3e4m3 [X6], [X10], [X10], X1   ; A/B 操作数 = X10
```

`X10` 是完整的 64 位 `0x2000`，**高 32 位为 0**；`X1` 是形状/控制字。

### 2.5 对任务假说的判定

任务给出的判据是：*若 T1/T2/T3/CN 全部命中 2048 且 M8 不命中 4096，即证明 A5 按 `data/16` 隐式推导*。

**实测不满足该判据**：
- `ONLY_BASE` 证明 **A5 读的是基址槽 0**，不是 `data/16 = 512`。
- `ONLY_N` 证明**没有**到 `data/16 + 256` 去读。
- 非零槽存在写入别名（T1 vs T3 不一致），无法支撑"命中 2048"。

> **结论**：**A5 硬件同样消费"高 32 位 = 0 所指的基址槽"**，未按 `data_addr/16` 自动推导。
> `b2ab530ca` 第 6 节"A5 把地址对齐到 0 附近"的**猜测不成立**；但也**不能**据此说 A5 有隐式推导 —— 实测是"读基址 0"。

---

## 3. A6 仿真 SG05 双缓冲闭环 `[A6仿真]`

### 3.1 变体构造（外部 shim 改写磁盘上的 `.asc`，各用独立缓存）

基线：`num_l0_stages=2`、`BM=BN=BK=256`、`mad_k=128`，L0 数据偏移 `0 / 32768`，**原始异步双缓冲流水，未加任何 S2/PIPE_M 串行事件**。

**`E8-full`（主候选）** — 只改三行：

```diff
-  asc_copy_l12l0a_mx((uint64_t)(uintptr_t)(((__ca__ fp8_e4_t*)la + (j * 32768))) / 16, ...)
+  asc_copy_l12l0a_mx((uint64_t)(uintptr_t)(((__ca__ fp8_e4_t*)la + (j * 32768))) / 8, ...)
-  asc_copy_l12l0b_mx((uint64_t)(uintptr_t)(((__cb__ fp8_e4_t*)lb + (j * 32768))) / 16, ...)
+  asc_copy_l12l0b_mx((uint64_t)(uintptr_t)(((__cb__ fp8_e4_t*)lb + (j * 32768))) / 8, ...)
-  asc_mmad_mx(acc, la+(j*32768), lb+(j*32768), 256,128,256, 0,1,0, ((kk==0)&&(j==0)));
+  asc_mmad_mx(acc, la+(j*32768), (__ca__ fp8_e8m0_t*)((uintptr_t)(la+(j*32768))/8),
+                   lb+(j*32768), (__cb__ fp8_e8m0_t*)((uintptr_t)(lb+(j*32768))/8),
+              256,128,256, 0,1,0, ((kk==0)&&(j==0)));
```

**`E16-full`（对照）**：写侧保持 `/16`，MMAD 改 12 参显式传 `data/16`（只改 MMAD 一行）。

### 3.2 结果

| 变体 | diag `int` | diag `kA` | diag `kdiag` | bench SG05 | `cube_invld_input` | 重叠率 |
|---|---|---|---|---|---|---|
| `E8-full` | **e0/e1 `exact=1.0`, mism=0, calc_diff=0.0** | **同左** | **同左** | **pass (1/1)** | **0 次** | **96.6%**（87.11/90.19 us，468/480） |
| `E16-full` | 见 §3.3 | | | | | |

`E8-full` 的 `kdiag`（周期 7）错位数：**0/26**。

`cache_integrity.txt`：
```
files_modified_after_precompile=0
compile_in_diag=0 compile_in_bench=0
```

### 3.3 `E16-full` 结果

**全绿，与 `E8-full` 完全等价**：

| 项 | 结果 |
|---|---|
| diag `int` / `kA` / `kdiag`（e0/e1） | `exact=1.0`, `mismatches=0`, `calc_diff=0.0`（6 项全同） |
| bench SG05 | **pass (`1/1 passed`)** |
| `cube_invld_input` | **0 次** |
| 重叠率 | **96.6%**（87.11/90.19 us，468/480），与 E8 逐位相同 |
| 缓存完整性 | `files_modified_after_precompile=0`，运行期 0 编译 |

**结论**：仿真器上只要**写侧与读侧使用同一个单位**，`/8`、`/16` 都能通过。这说明错位的**根因是写读不一致**，而非"单位必须是某个值"。但 **CANN 的 dav_9201 约定是 `/8`**，上 960 真机仍必须按 `/8`。

### 3.3a 逐指令机器码对照（两个变体唯一的实质差异）

`[静态]`，A6 内核 `kernel.aibin` 在 j=0 处的 MMAD 前序列，**前 11 条指令逐字相同**：

```asm
3e0: 07148000  MOVI  X10, #32768          ; 数据地址 0x8000
3e4: 761d910d  LOAD_L1_TO_L0B_MX_2DV2 [X14],[X25],X2,X3
3e8: 07040000  MOVI  X2, #0
3ec: 07450004  MOVK  X2, #4, #1
3f0: 40a20d1c  SET_FLAG.MTE1.M   X7
3f4: 002d6101  ADD.s64 X22, X22, X2
3f8: 07040100  MOVI  X2, #256
3fc: 40c20d1c  WAIT_FLAG.MTE1.M  X7
400: 07450008  MOVK  X2, #8, #1
404: 07850001  MOVK  X2, #1, #2
408: 07c52000  MOVK  X2, #8192, #3
--- 唯一差异 ---
40c: 07951000  MOVK  X10, #4096, #2       ; E8FULL  : 32768 / 8  = 4096
40c: 07950800  MOVK  X10, #2048, #2       ; E16FULL : 32768 / 16 = 2048
---
414: f31aa508  MMAD_MX.e4m3e4m3 [X13], [X10], [X10], X2   ; 两者指令字完全相同
```

> **这是"硬件不推导"的最直接证据**：MMAD 指令本身一模一样（`f31aa508`），scale 地址**完全由上层一条 `MOVK` 立即数决定**。
> 也解释了 A5 探针为何"读基址"：隐式形式不生成这条 `MOVK`，高 32 位保持 0。

### 3.4 与历史变体对照

| 变体 | 写侧 | 读侧 | SG05 |
|---|---|---|---|
| `baseline-L0-2` | `/16` | 隐式（高 32 位 0） | **FAIL** `calc_diff≈0.199` |
| `baseline-L0-1` | `/16` | 隐式 | PASS（写读恰好都在 0） |
| `A1` | `/16`，数据搬到 32768 | 隐式 | FAIL `calc_diff=1.0` |
| `S2` | `/16`，串行化 | 隐式 | FAIL |
| `W0` | 恒写 0 | 隐式 | 见历史 |
| `M8` | `/8` | 隐式 | 见历史 |
| **`E8-full`** | **`/8`** | **显式 `data/8`** | **PASS（全绿）** |
| **`E16-full`** | **`/16`** | **显式 `data/16`** | **PASS（全绿）** |

---

## 4. 文档勘误清单

| # | 位置 | 原文 | 事实 |
|---|---|---|---|
| 1 | `b2ab530ca` §6 | "A5 把地址对齐到 0 附近" | **A5 实测读基址槽 0**（`[A5真机]` `ONLY_BASE`/`ONLY_N`）。表述应改为"A5 与 A6 一样消费高 32 位所指的基址，未按 data/16 推导" |
| 2 | `b2ab530ca` §2 | "隐式：调用不带 scale 地址的 **9 参数** `mad_mx`" | 是 **10 参数** `mad_mx`（`asc_mmad_mx_impl.h:263-265`） |
| 3 | `b2ab530ca` §2 | "`MMAD_MX` 宏…… 设 6 个重载（`...:2500`）" | 宏体在 **2417–2498**；2500 是 `MMAD_MX(float, float8_e4m3_t, float8_e4m3_t);` 实例化行 |
| 4 | `b2ab530ca` §3.2 | "`asc_mmad_mx`+`asc_sync` 被弃用、改用 `asc_mmad_mx_sync`" | **方向相反**：`asc_mmad_mx_sync` 被弃用，改用 `asc_mmad_mx` + `asc_sync`（`ASC_DEPRECATED(9.2.0, "2027/09/07", asc_mmad_mx and asc_sync)`） |
| 5 | `mx-native-round3/evidence/bindiff.txt` | `Z12_4096 ... identical to Z10: True` | **False**；相同的是 `Z12_0`（SHA256 `5db70468…`）。脚本 `s14_bindiff.sh` 的 `s40`/`s0` 与标签混淆 |

---

## 5. 给 TileLang 后端修改的精确输入清单

### 5.1 需要改动的位置

| 文件 | 函数 / 位置 | 改什么 |
|---|---|---|
| `tilelang/language/ascend/gemm.h`（或生成 `asc_copy_l12l0{a,b}_mx` 的位置） | `kSFAddrDiv = 16` | 按 arch 分支：`dav-9201/9202/DAV310R6 → 8`，其余（3510）`→ 16`，与 `kernel_operator_mm_impl.h:339-343` 一致 |
| `src/target/codegen_ascend.cc` | `EmitMad_()`（约 1699 行） | 10 参 `asc_mmad_mx` → **12 参显式**，第二/第四个 scale 参数传 `(uintptr_t)(l0_addr) / kSFAddrDiv` |
| 同上 | scale 地址计算 | 必须与 `asc_copy_l12l0{a,b}_mx` 的 dst 用**同一个** `kSFAddrDiv` 和**同一个**基地址表达式 |

### 5.2 `dav-3510` vs `dav-9201` 分支策略

依据 CANN 的实际约定：

| | dav-3510 (A5) | dav-9201 / 9202 (A6) |
|---|---|---|
| 写侧 `MX_BUFFER_SCALE` | **16** | **8** |
| 读侧可用重载 | 只有 9/10 参（**无 scale 参数**） | 只有 11/12 参（**必须传 scale**） |
| 建议 | 保持 10 参隐式，写侧 `/16`；**但必须保证 L0 数据基址为 0**（否则同 A6 一样错位，见 Round-2 `A1`） | 写 `/8` + 12 参显式传 `data/8`（即 `E8-full`） |

> 注意：A5 上"隐式"**不是**"自动推导"，而是"读基址 0"。因此 **A5 也只有在 L0 数据基址为 0 时才正确**。若 A5 未来启用 L0 双缓冲非零基址，必须同样改为显式传地址。

### 5.3 CANN 9.2 vs 9.3 签名兼容注意点

| 差异 | 9.2.0-A6 | 9.3.0 |
|---|---|---|
| scale 参数类型 | `__ca__ fp8_e8m0_t*` / `__cb__ fp8_e8m0_t*` | **`uint64_t`** |
| unit_flag 类型 | `uint8_t` | **`asc_unit_flag_mode`** |
| 9201 是否保留 10 参 | **保留** | **已删除** |

→ 后端应**用 `uint64_t` 形式的地址值**传参（可隐式转 `fp8_e8m0_t*` 也能转 `uint64_t`，但**指针转换在 9.3.0 会不匹配**）。
**推荐写法**：生成 `(__ca__ fp8_e8m0_t*)(uint64_t)(addr)` 仅在 ≤9.2 使用；跨版本时改为按 `__NPU_ARCH__` 与 CANN 版本双分支，或用 9.3.0 引入的 `asc_mmad_mx_sync` 之外的稳定入口。

### 5.4 必须在 Ascend 960 真机最终验收的事项

1. `E8-full` 的 SG05（G=2, M∈[1,128]）在真机上 `calc_diff < 1e-5`、`nonfinite=0`、`scale_bytes=pass`。
2. 真机上 `MX_BUFFER_SCALE` 确为 **8**（dav-9201 约定）—— 仿真器通过不代表真机一致。
3. A5（Ascend950PR）在 **L0 数据基址非零** 的场景下，现行 `/16` + 隐式形式是否仍错位（Round-2 `A1` 在仿真器上已失败）。
4. 960 真机上 `LOAD_L1_TO_L0{A,B}_MX` 的目标地址单位是否为 8 字节。

---

## 6. 复现

本目录自带可复现材料：`shim/`（外部 shim，含 `sitecustomize.py` 的 E8/E16 改写、`inc/`、`cube_capi_bridge_9201.h`）、`src/`（A5 探针源码）、`a5_probe.sh`。

```bash
R=examples/ascend/w8densescaled/sim960/mx-closure-round4
OUT=/tmp/round4-out            # 结果与缓存写到这里，不进仓库

# --- A6 仿真（zccA6，CANN 9.2.0-A6 + npusim）---
EXP=E8FULL  DIR=$OUT bash $R/shim/run_exp.sh
EXP=E16FULL DIR=$OUT bash $R/shim/run_exp.sh

# --- A5 真机（zccmlir，CANN 9.3.0 + Ascend950PR）---
DIR=/tmp/round4-a5 bash $R/a5_probe.sh
```

`run_exp.sh` 用 `HERE` 定位同目录的 shim，因此从仓库内运行即可；`W8_CODE_PATCH` 由脚本内部设置。

**已核验可复现**：在干净目录用本目录的 `shim/` 重跑 E8FULL 预编译，产出的 group kernel
`kernel.aibin` SHA256 为 `3462c5a3ad1780aa…`，与原始实验逐位一致。

入库证据（本目录）：

| 路径 | 内容 |
|---|---|
| `REPORT.md` / `summary.csv` | 本报告与变体汇总 |
| `evidence/t11_macro_and_builtin.txt` | `MMAD_MX` 宏 6 重载 + 唯一 builtin |
| `evidence/t12_cann920_chain.txt` | CANN 9.2.0 读写侧与 C-API 调用链 |
| `evidence/t12_cann930_compare.txt` | 9.3.0 的 3510/9201 对照、`ASC_DEPRECATED` |
| `evidence/t12b_argcount.txt` | 9.3.0 按架构统计的重载个数 |
| `evidence/t13_disasm.txt` | Z10/Z12 与 A5/A6 反汇编 |
| `evidence/t2_a5_probe.txt` | A5 真机探针全部输出 |
| `evidence/t3_final_verify.txt` | E8/E16 汇总与重叠率 |
| `evidence/E8FULL/`、`evidence/E16FULL/` | 各自 `src/`、`diag.json`、`bench.txt`、`src_vs_baseline.diff`、`binary_sha256.txt`、`cache_integrity.txt` 等 |

未入库（体积大、可重生成）：`cache/`、`runs/npusim-*/`、`report/…/trace_core0.json`（3 MB）。
