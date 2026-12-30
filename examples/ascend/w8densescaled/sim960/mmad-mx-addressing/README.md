# 调查记录：mmad_mx 的 MX scale 地址机制（A5/A6、CANN 9.2.0 vs 9.3.0）

日期：2026-12-29 ~ 12-30
调查者：接手会话（在原会话 f7111799 第 7 轮中断后继续）

> **本文件同时是更正记录。** 本人在 2026-12-29 的初步调查曾得出"这是 Ascend960
> 仿真器缺陷"的结论，该结论**已被 round-3 的原生 Ascend C 实验推翻**。第 6 节说明错在哪里。

---

## 1. 问题

`w8densescaled` 的 MXFP8 分块缩放 GEMM 在 Ascend 960 仿真器上精度不通过
（SG05，G=2，M∈[1,128]）：`0/1 passed`，`calc_diff≈0.20`，`rel_l2≈0.63`，
`scale_bytes=pass`，`nonfinite=0`。kdiag 显示 K 方向各块的 scale 指数错位。

需要回答：`mmad_mx` 是否支持按 L0A/L0B 数据地址自动推导 MX scale 地址？
9.2.0 与 9.3.0 有何差异？A5 与 A6 的机器码是否不同？A5 真机是否有精度问题？

---

## 2. mmad_mx 的 scale 地址：两种模式并存

`BiSheng-CCE/clang/lib/Headers/__clang_cce_aicore_functions.h:2500`（`MMAD_MX` 宏）
定义 6 个 `mad_mx` 重载：

| # | 签名 | scale 地址 |
|---|---|---|
| 1 | `mad_mx(C, BTAddr, A, B, M, K, N, ...)` | 隐式（字段为 0） |
| 2 | `mad_mx(C, BTAddr, A, B, shape_cfg, control_cfg)` | 隐式（字段为 0） |
| 3 | `mad_mx(C, A, scaleMatrixA, B, scaleMatrixB, M, K, N, ...)` | 显式 |
| 4 | `mad_mx(C, A, scaleMatrixA, B, scaleMatrixB, shape_cfg, control_cfg)` | 显式 |
| 5 | `mad_mx(C, BTAddr, A, scaleMatrixA, B, scaleMatrixB, M, K, N, ...)` | 显式 |
| 6 | `mad_mx(C, BTAddr, A, scaleMatrixA, B, scaleMatrixB, shape_cfg, control_cfg)` | 显式 |

**关键**：A/B 操作数是 64 位字，低 32 位 = 数据地址，高 32 位 = scale 起始地址。
重载 1/2 **不接收 scale 指针**，所以高 32 位为 **0** —— 这不是"由硬件按数据地址
自动推导"，而是**固定读基地址 0**。

CANN 9.2.0 的实现印证（`impl/c_api/instr_impl/npu_arch_9201/cube_compute_impl/asc_mmad_mx_impl.h`）：

```cpp
// 隐式：无 scale 指针 -> 调用不带 scale 地址的 9 参数 mad_mx
asc_mmad_mx_impl(c, a, b, ...) {
    mad_mx(c, a_tmp, b_tmp, left_height, n_dim, right_width, ...);
}
// 显式：scale 指针直接进高 32 位
asc_mmad_mx_impl(c, a, scale_a, b, scale_b, ...) {
    uint64_t l0a_mx_addr = (uintptr_t)scale_a;
    mad_mx(c, 0, a_tmp, l0a_mx_addr, b_tmp, l0b_mx_addr, ...);
}
```

TileLang 用的是**隐式重载**：`codegen_ascend.cc:1699 EmitMad_()` 透传 10 个参数，
生成的源码形如：

```c
asc_mmad_mx(acc, la + j*32768, lb + j*32768, 256, 128, 256, 0, 1, 0, ...)
```

即：**scale 写到了非零位置（`la + j*32768` 对应的槽），MMAD 却从基地址 0 读。**

### 2.1 Scale 地址映射单位：dav-9201 是 /8，不是 /16

`x86_64-linux/asc/impl/basic_api/dav_9201/kernel_operator_mm_impl.h:341`：

```cpp
constexpr uint32_t MX_BUFFER_SCALE = 8; // mx buffer size is 8KB
uint64_t mxDstAddr = (uintptr_t)dst / MX_BUFFER_SCALE;
```

`dav_3510/kernel_operator_mm_impl.h:338` 显式区分：

```cpp
#if defined(__DAV_310R6__) || (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
constexpr uint32_t MX_BUFFER_SCALE = 8;   // 9201/9202
#else
constexpr uint32_t MX_BUFFER_SCALE = 16;  // 950 其余情况
#endif
```

TileLang 的 `gemm.h` 里用的是 `kSFAddrDiv = 16` —— **在 dav-9201 上不符合 CANN 约定**。
（仿真器上 /16 写入与 /16 读取一致时仍能工作，见 round-3 E16；但 /8 才是 CANN 实现。）

---

## 3. CANN 9.2.0 与 9.3.0 weekly 的差异

### 3.1 `MMAD_MX` 宏：完全一致

两个包的头文件 `MMAD_MX` 区块（84 行）md5 相同：`3e68b644293e018fade4059b13c0634b`。
整个头文件只有无关差异（新增 `__NPU_ARCH__` 5162/5163/5165 分支、`ceil32` 换行格式）。

### 3.2 内部结构：重构，语义不变

| | 9.2.0 (zccA6) | 9.3.0 weekly (zccmlir) |
|---|---|---|
| API 布局 | `impl/c_api/instr_impl/npu_arch_*` | `impl/c_api/reg_base_impl/` + `composite/` |
| npu_arch 目录 | 2201, 3510, **9201**, **9202** | 3510, **9201** |
| `asc_mmad_mx` 声明数 | 136（60 带 scale） | 54（30 带 scale） |
| 弃用策略 | — | `asc_mmad_mx` + `asc_sync` → `asc_mmad_mx_sync`，标 `ASC_DEPRECATED(9.2.0, "2027/09/07")` |

**结论：两个版本在 MX scale 地址机制上没有任何语义差异。**

---

## 4. A5 与 A6 的机器码对比

### 4.1 前置障碍

9.2.0 自带的 `llvm-objdump` **无法解码 dav-9201**（678 条指令全部 `<not available>`）。
必须用 **9.3.0 的 llvm-objdump** 才能解出 A6 二进制 —— 说明两边指令编码兼容。

### 4.2 生成的 C 源码：完全一致

A5（dav-3510, 9.3.0）与 A6（dav-9201, 9.2.0）的 `device_kernel.asc` 中 MX 相关行
逐字相同，都是 `la + j*32768` 与 10 参数 `asc_mmad_mx`。

### 4.3 机器码

```asm
; A5 (dav-3510) 首迭代              ; A6 (dav-9201) 首迭代
388: LOAD_L1_TO_L0A_MX [X17],[X9]   3c8: LOAD_L1_TO_L0A_MX [X13],[X31]
38c: LOAD_L1_TO_L0B_MX [X17],[X27]  3cc: LOAD_L1_TO_L0B_MX [X13],[X11]
3a8: MMAD_MX [X6],[X11],[X11],X4    3e8: MMAD_MX [X13],[X13],[X13],X1

; A5 稳态循环                        ; A6 第二处
5e4: LOAD_L1_TO_L0A_MX [X6],[X9]    618: LOAD_L1_TO_L0A_MX [X13],[X31]
5e8: LOAD_L1_TO_L0B_MX [X6],[X27]   620: LOAD_L1_TO_L0B_MX [X13],[X11]
620: MMAD_MX [X6],[X6],[X6],X25     654: MMAD_MX [X13],[X13],[X13],X15
```

差异仅为**寄存器分配**（A5 首迭代把数据与 SF 目标分到不同寄存器），不是编码语义差异。
两边 MMAD 的 scale 地址字段**都是 0**（隐式重载）。

---

## 5. A5 真机运行该算子：无精度问题

环境：zccmlir 容器，CANN 9.3.0 weekly，8× Ascend950PR（`Ascend950PR_9579`）。
内核：`tilelang_w8` 的 `group_scaled_gemm`（SG05：N=512, K=5120, G=2, sizes=[71,31]）。
参考：FP32 CPU 反量化 + torch matmul（不用 NPU matmul 定义期望值）。

| L0 stages | ref_mag | bit_exact_bf16 | 结果 |
|---|---|---|---|
| **2（仓库默认）** | 268.7 | **1.0000** | 正确 |
| **1（`2f18856f` 的补丁）** | 268.7 | **1.0000** | 正确，与 L0=2 相同 |

对照组（恒定 scale）：两者同样 `bit_exact=1.0000`。

**A5 真机上该算子正确，`num_l0_stages` 不影响结果。**

### 5.1 两次无效尝试（记录，避免复用）

| 尝试 | 问题 |
|---|---|
| 第 1 次 | venv 的 `ScikitBuildRedirectingFinder` 强制导入 `tilelang-a6`，测的不是本仓库。已加 assert 保护。 |
| 第 2 次 | 用 `exponent = j%8` 导致参考值下溢到 `2e-34`（denormal），`rel=3.8e-7` 是噪声，无区分力。 |

---

## 6. 更正：我上一轮的结论是错的

**错误结论**：A6 的错位是 Ascend960 仿真器自身行为，不是 tilelang 缺陷。

**为什么错**：我对比了 A5 与 A6 的**行为差异**（A5 对、A6 错），又确认两者机器码
结构相同，就推断"同一份代码在两个平台上行为不同 ⇒ 仿真器有问题"。
这个推理**缺少关键一步**：没有验证 MMAD 实际读取的是哪个 scale 地址。
A5 之所以正确，很可能是它的硬件/工具链在某处把地址对齐到了 0 附近的可用槽，
而不是"硬件按数据地址推导"。

**round-3 原生 Ascend C 实验推翻了它**（本仓库
`sim960/mx-native-round3/REPORT.md`，已独立复核）：

- 10 参数 `asc_mmad_mx` 编译出的 `.text` 与「显式指定 scale 起始地址 0」**逐字节相同**
  （本人复核：`Z10.aibin` 与 `Z12_0.aibin` SHA256 均为
  `5db704684c409cdcf7541984620f2bf1eb0e6f414c02dea017841d9c3a61e9d4`，`.text` 均 544 B）。
- 因此 MMAD 的 scale 地址字段就是 **0**，与数据地址无关。
- 探针实验 T1/T2/T3：scale 写到 2048 或 4096（数据地址 32768 的 /16 与 /8），
  MMAD 读到的始终是**基地址**处的值。

> **`mx-native-round3/evidence/bindiff.txt` 中有一行标注写反了**：该文件写
> `Z12_4096 ... identical to Z10: True`，实际应为 **False**（`Z12_0` 才是 True）。
> 脚本 `s14_bindiff.sh` 里 `s40`/`s0` 的变量与打印标签混淆。结论本身不受影响。

**正确结论**：**根因在 TileLang 的 C-API 用法，不在仿真器。**

两处缺陷缺一不可：
1. 使用 10 参数 `asc_mmad_mx`，scale 地址字段为 0，MMAD 恒从基地址读；
2. scale 写入用的是数据地址 `/16`，把 scale 放到了非零位置（而 dav-9201 约定是 `/8`）。

`2f18856f` 的 `num_l0_stages=1` 补丁只是让**写入位置恰好等于读取地址**（基地址 0）的
回避手段，并非对双缓冲的修复 —— 这也解释了为什么 round-2 的 A1
（L0=1 但 offset=`32768 + j*0`）仍然失败：它把数据搬到了非零地址，于是 scale 也跟着
挪到非零处，而 MMAD 仍读 0。

---

## 7. 对修复的含义

- 需要同时：① 用 12 参数 `asc_mmad_mx` 显式传入与数据地址对应的 scale 起始地址；
  ② scale 写入映射改用 `/8`（与 CANN dav_9201 一致）。
- `num_l0_stages=1` 只是回避，不应作为正式修复合入。
- 任何修复必须在真实 960 上验证：本仓库的动态证据全部来自仿真器。

---

## 8. 未验证项

- **Ascend 960 真机**：本环境只有 Ascend950PR，无法确认 960 实机行为。
- 9.3.0 的 `asc_mmad_mx_sync` 组合式 API 是否已内置正确的地址语义，未验证。
