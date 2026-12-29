# Ascend A6（960）仿真环境 MX Scale 精度错误 —— L0 诊断第二轮报告（B2 / A1 / S2）

> ## ⚠️ 声明
> **A6（Ascend 960）没有真机。本报告全部结果来自 CANN 9.2.0-A6 的仿真器 `npusim -s Ascend960`**
> （仿真设备上报 `Ascend960DT_968B7`，64 个 Cube 核）。仿真结论是否适用于实机，必须由实机实验判别（见第 8 节）。
> 本报告严格区分「已证明的事实」（第 4、5 节，均有实测数据）与「推断」（第 7 节）。

- 仓库：`https://github.com/zcccc03/tilelangfork` 分支 `w8densescaled`
- **实际测试 commit：`2f18856f099a3d0e961702a952cafde14a9b33d6`**（本地 HEAD 与 fork 远端一致；`sg_plan.py`、`sg_group_kernel.py`、`group_scaled_gemm.py` 与 HEAD 逐字节相同，SHA256 见 `baseline/operator_sha256.txt`）
- 本轮**未修改** TileLang 后端、原始算子和默认 Tiling；未提交、未推送任何修改。
- 实验目录：`/home/z00957486/workspace/a6-demo/l0-diagnosis-round2-20261229-1050/`

---

## 0. 结论汇总表

| 实验 | **B2** | **A1** | **S2** |
|---|---|---|---|
| Tile | 128×128（MMAD M×K×N = 128×128×128） | 256×256（256×128×256） | 256×256（256×128×256） |
| L0 级数 | 2 | 1 | 2 |
| L0A/L0B 数据偏移 | 0 / 16384 交替 | 32768 固定 | 0 / 32768 交替 |
| 流水 | 原始（双缓冲，MTE1 与 MMAD 重叠 72.4%） | 单缓冲（本身串行） | **强制串行**（显式事件，轨迹验证重叠 0.0%） |
| 编译结果 | 3/3 OK | 3/3 OK（目标内核已改写） | 3/3 OK（目标内核已改写） |
| int 结果 | **PASS**（逐位精确） | **FAIL**（输出全 0） | **PASS**（逐位精确） |
| kA 结果 | FAIL，与 model_2 逐位一致 | FAIL（输出全 0） | FAIL，与 model_2 逐位一致 |
| kdiag 结果（周期 7） | 12/26 块错，规律 = model_2 | 26/26（系数≈0，即输出全 0） | 12/26 块错，规律 = model_2 |
| 随机精度 | FAIL（calc_diff 0.19927 / 0.19596） | FAIL（calc_diff 1.0，全部不匹配） | FAIL（calc_diff 0.19927 / 0.19596） |
| 最大误差（随机 FP8，max_abs） | 55.375 / 53.5 | 94.5 / 79.5 | 55.375 / 53.5 |
| 错误规律 | 每个 BK 内第二个 mad_k 复用第一个 mad_k 的 4 个 Scale（A、B 两侧） | 设备输出恒为 0 | 同 B2，与基线逐位相同 |
| 是否存在异常告警 | 无（仅已知的非致命 DDR checkpoint 配置告警） | 无 | 无 |

对照基线（同目录 `baseline-L0-2` / `baseline-L0-1`）：L0=2 原始版本结果与 S2/B2 逐位相同（失败）；L0=1 原始版本 int/kA/kdiag 全部逐位精确、随机精度 **1/1 passed**。

按第 10 节判定原则，三者组合为「B2 失败、A1 失败、S2 失败」→ **排查方向指向非零地址对应的 MX Scale 寻址问题**，而不是 L0 容量、Tile 几何或流水同步。

---

## 1. 执行环境及实际版本

| 项 | 值 |
|---|---|
| 主机 / 容器 | 内网 x86_64 开发机；容器 `zccA6`（镜像 `quay.io/celenewyear/tilelang-ascend:cann9.3.0-weekly.20260930-ubuntu22.04-py3.12`）。**物理 NPU 为 8×Ascend950PR，无 960 真机** |
| CANN（实际使用） | 9.2.0-A6：`/home/z00957486/workspace/Ascend_a6/cann-9.2.0` |
| 仿真器 | `npusim record "..." -s Ascend960`；设备 `Ascend960DT_968B7`，`cube_core_num=64` |
| 平台配置（A1 合法性依据） | `Ascend960DT_968B7.ini`：`l0_a_size=65536`、`l0_b_size=65536`、`l0_c_size=262144` → A1 使用的 `[32768, 65536)` 在 L0A/L0B 容量内；该区间也是基线双缓冲 j=1 实际使用的区间（基线 int 用例逐位精确，说明数据搬运算术在该区间可用），不与 `acc`（L0C 地址 0）等其他区域重叠 |
| 编译器 | bisheng（CANN 9.2.0-A6）`clang version 15.0.5`（2026-10-20），`--npu-arch=dav-9201`，`-O2` |
| 头文件路径 | 顺序：`<round2>/shim/inc`（PR#47 等价影子头，`-D__BISHENG_CCEC__`）→ `<repo>/src`；另有 `-include <round2>/shim/cube_capi_bridge_9201.h`（9.2.0-A6 缺的 4 个 Cube C-API 桥接，函数体逐字取自 CANN 9.3.0） |
| Python / 框架 | Python 3.12.14，torch 2.10.0+cpu，torch_npu 2.10.0.post1.dev20261215 |
| TileLang 实际导入路径 | `/home/z00957486/workspace/tilelang_w8/tilelang/__init__.py`（仓库自带版本，本轮未修改其后端） |
| 编译缓存 | 每个实验独立 `TILELANG_CACHE_DIR=<round2>/<实验>/cache` |

**缓存与二进制一致性（已证明）**：5 个实验的运行阶段（diag、bench、A1 探测）期间，缓存目录被修改的文件数为 0、日志中 `begins to compile` 次数为 0 → 运行的就是各自预编译并由 bisheng 真实读取的那份设备二进制。每个实验的设备二进制与宿主侧 `executable.so` 的 SHA256 在 `<实验>/binary_sha256.txt`。注意：tilelang 的缓存键不含本轮对磁盘源码的改写（A1 与基线 L0=1 的缓存目录名相同但 `kernel.aibin` 哈希不同），**因此必须使用独立缓存目录**。

---

## 2. 三组实验的实现差异

所有实验的共同点：固定用例 SG05 grouped（G=2，sizes=[71,31]，total_m=102，N=512，K=5120，seed=1214）；除各实验明确改变的变量外，输入数据、环境、编译选项（`-O2` 等）完全一致；MX Scale 的 `/16` 映射、MMAD_MX 接口与参数语义、精度阈值（`calc_diff < 1e-5`；小整数用例 `rtol=atol=0`）均未改动。

| 实验 | 实现方式 | 相对基线（L0=2 原始）的唯一差异 |
|---|---|---|
| **B2** | 通过外部 shim 的 Plan 注入（`import sg_plan` 后 `dataclasses.replace(sg_plan.FIXED, bm=128, bn=128, mad_m=128, mad_n=128, num_l0_stages=2)`，发生在导入 `sg_group_kernel` 之前） | Tile 128×128；L0A/L0B 单级 16 KiB、双级 32 KiB，L0C 64 KiB；L1 各偏移相应减半；任务调度与 grid 随之变化（任务数 2，启动核数 8） |
| **A1** | 基于已验证通过的 L0=1 单缓冲版本，在 bisheng 读取之前改写磁盘上的 `tl_kernel.asc`（`W8_CODE_PATCH=A1`，每条替换必须恰好匹配 1 次） | 仅 `la`、`lb` 基址由 0 改为 32768；`asc_copy_l12l0a/_l0b/_l0a_mx/_l0b_mx/asc_mmad_mx` 均符号引用 `la/lb`，自动同步（已逐项校验各出现 1 次）；L1 基址与 `acc` 不变；同步逻辑沿用单缓冲版本 |
| **S2** | 基于 L0=2 原始版本改写磁盘上的 `tl_kernel.asc`（`W8_CODE_PATCH=S2`） | 仅增加 4 行：序言 `asc_sync_notify(PIPE_M, PIPE_MTE1, 2)`；每个 j 迭代开头 `asc_sync_wait(PIPE_M, PIPE_MTE1, 2)`；每次 MMAD 后追加 `asc_sync_notify(PIPE_M, PIPE_MTE1, 2)`；结尾 `asc_sync_wait(PIPE_M, PIPE_MTE1, 2)` 排空。原有全部事件收发保留，L0A/L0B 地址（0/32768 交替）与 Scale `/16` 映射不变 |

S2 的实现说明（区分同流水 barrier 与跨流水同步）：
- 同流水 barrier `asc_sync_pipe(PIPE_M)`（= `pipe_barrier(PIPE_M)`）是本实验的**第一次尝试**（产物保留在 `S2-pipebarrier/`）：指令确实进入了对象文件（对象 4408 B，比基线多 8 B = 2 条指令），但 npusim 轨迹显示 MTE1 搬运与 MMAD 仍有 97% 重叠——**仿真器未把它当作阻塞后续发射的屏障**，该版本不构成串行化，已作废。
- 最终 S2 采用的是**跨流水事件**：事件号 2 在 M→MTE1 这一对流水上原本空闲（原代码只用 0/1）。事件配对：置位 = 序言 1 次 + 每次 MMAD 后 1 次；等待 = 每个 j 迭代 1 次 + 结尾 1 次，数量严格匹配，不存在重复消费、未初始化或死锁。
- 串行化生效的验证（npusim 轨迹 `trace_core0.json`，core_0，`MMAD_MX` vs MTE1 `LOAD_2Dv2`/`LOAD_MX_2Dv2` 时间区间）：

| 版本 | MTE1 搬运与 MMAD 重叠 |
|---|---|
| baseline-L0-2（原始双缓冲） | 88.08 µs，**97.0%**（468/480 个事件） |
| **S2（显式事件串行）** | **0.00 µs，0.0%（0/480）**，事件顺序为 4 次搬运 → MMAD → 4 次搬运 → MMAD |
| baseline-L0-1（单缓冲） | 0.0% |
| B2（128×128 双缓冲） | 72.4% |

---

## 3. 生成的源码和地址对照

每个实验实际送入 bisheng 的完整 Ascend C（`<实验>/src/02_group_1214_kernel.asc`）、实际编译命令（`.cmd`）、以及 S2/A1 相对基线的完整 diff（`S2/src_vs_baseline.diff`，A1 的 diff 即第 2 节所述两行）均已保存。生成代码的变化**已通过检查实际 C 确认**，不是仅凭 Python 参数判断：

- B2：`asc_copy_l12l0a(((__ca__ fp8_e4_t*)la + (j * 16384)), ...)`、`asc_mmad_mx(acc, la + (j*16384), lb + (j*16384), 128, 128, 128, ...)`、`valid = min(128, ...)`、L1 偏移 `(kk & 1) * 32768`。
- A1：`__ca__ fp8_e4_t *la = (__ca__ fp8_e4_t *)32768;`、`__cb__ fp8_e4_t *lb = (__cb__ fp8_e4_t *)32768;`，其余指令文本不变。
- S2：与基线只差上述 4 行同步，6 处 `j * 32768` 全部保留。

地址对照表（kk = 0..3，每个 kk 的 j = 0/1）的完整表格见 `analysis/address_table.md`。要点（所有数值均为**由生成 C 推导**，C-API 参数来自生成文本；轨迹事件只带 pc/instr_id，**未直接观测到物理地址**）：

| 实验 | L0A/L0B 数据地址（j=0 / j=1） | MX Scale 目标参数（`dst`=地址/16） | L1 Scale 源偏移（int16 单元，v=(kk/4)&1） |
|---|---|---|---|
| baseline-L0-2 / S2 | 0 / 32768 | 0 / 2048 | SFA: v×4096+131072；SFB: v×4096+139264 |
| B2 | 0 / 16384 | 0 / 1024 | SFA: v×2048+65536；SFB: v×2048+69632 |
| A1 | 32768 / 32768 | 2048 / 2048 | 同基线 |

- `asc_copy_l12l0a_mx` 在 CANN 9.2.0-A6（9201）中的签名为 `(uint64_t dst, src, x_start_pos, y_start_pos, x_step, y_step, src_stride, dst_stride)`；生成调用中 `y_start_pos = (kk & 3)*4 + j*2`（每个 j 前进 2 = 4 个 K 块 = 128 个 K），`dst = 数据地址 / 16`。
- 10 参数版 `asc_mmad_mx`（fp8）**不传 Scale 地址**；同头文件中的 12 参数变体才会把 `l0a_mx_buffer_start_addr` 显式传给底层 `mad_mx`。即在本算子使用的形式里，MMAD 读取哪一组 Scale 由硬件/模型按数据地址隐式决定——这一点是**头文件推导**。

---

## 4. 每组实验的真实结果（均为实测）

诊断方法：小整数精确法——操作数取 {−2..2}（E4M3 精确可表示），Scale 取 2^(q mod 7)（q 为 K 块索引，周期 7 与 BK/32=8 互质，可区分两种错误模型），所有乘积与累加和为精确 FP32 整数，正确设备应与 CPU 参考逐位相同。kdiag 另用最小二乘恢复每个探测 K 块实际施加的 Scale 系数（同时记录残差与期望值），并把设备输出与两种 CPU 错误模型比较：
- model_1：`applied(q) = s[q % 4]`（全局复用前 4 个 Scale）
- model_2：`applied(q) = s[(q // 8) * 8 + q % 4]`（每个 BK 内第二个 mad_k 复用第一个 mad_k 的 4 个 Scale）

B、A 两位专家的全部逐项数据在 `<实验>/diag.json`；下表为 expert0（expert1 结论完全相同）。

**B2**（int：两位专家均逐位精确）

| 用例 | mismatches | calc_diff | 与设备输出逐位一致的模型 |
|---|---:|---:|---|
| kA | 36293 / 36384 | 0.40516 | **model_2**（model_1 仅 0.04% 吻合） |
| kdiag | 36319 | 0.72316 | **model_2**；26 个探测块中 12 块错，实际施加指数与 model_2 预测**逐块相同**，例如 q=8→1（model_1 预测 0）、q=12→1（0）、q=40→5（0）、q=159→1（3）；最小二乘残差 0.17% |

**A1**（单缓冲、基址 32768）

| 用例 | mismatches | calc_diff | max_abs | 说明 |
|---|---:|---:|---:|---|
| int | 36259 / 36384 | 1.0 | 608 | 设备输出**全为 0**（探测直接测得：52224 个元素全部为 0，无非有限值；参考只有 129 个 0） |
| kA | 36347 | 1.0 | 16640 | 全 0 |
| kdiag | 36345 | 1.0 | 7424 | 最小二乘系数全部≈0、残差 0（右端向量为零向量），26/26 块"错" |

**S2**（轨迹验证重叠 0.0%）：int 两位专家逐位精确；kA/kdiag 结果与 B2、与基线 L0=2 **逐位相同**（kA mismatches 36293、calc_diff 0.40516，model_2 逐位一致，kdiag 12/26 错且与 model_2 逐块相同）。

**随机 FP8 精度测试**（仓库自带 `bench_group.py --case SG05 --g 2 --m-min 1 --m-max 128`，full/cached/main 三个范围）

| 实验 | status | expert0 / expert1 calc_diff | mismatches | nonfinite | scale_bytes |
|---|---|---:|---|---:|---|
| B2 | failed | 0.199274 / 0.195963 | 36263 / 15826 | 0 | pass |
| A1 | failed | 1.000000 / 1.000000 | 36352 / 15872（全部） | 0 | pass |
| S2 | failed | 0.199274 / 0.195963 | 36263 / 15826 | 0 | pass |
| baseline-L0-2 | failed | 0.199274 / 0.195963 | 36263 / 15826 | 0 | pass |
| baseline-L0-1 | **pass** | 0 / 0 | 141 / 69（BF16 舍入级，max_abs 0.25/0.125） | 0 | pass |

编译与运行告警：用记录的命令对保存的源码重跑 bisheng，5 个实验的三个内核全部 rc=0、无警告；仿真日志无 underflow / overflow / 非法访问告警，仅有已知的非致命 `Warning! Fail read configuration file for DDR checkpoint`。

---

## 5. 能够排除的候选原因（已证明，限本仿真环境）

1. **L0 Buffer 容量、Tile 几何或「偏移量 32768 本身」（H1）**：B2 把单级 Buffer 缩到 16 KiB、第二级偏移缩到 16384（MX 目标参数由 2048 变为 1024），错误规律不变、随机精度统计与基线逐位相同。排除。
2. **L0 双缓冲的流水重叠、同步事件或时序（H3）**：S2 在轨迹证实完全串行（MTE1 与 MMAD 重叠 0%）的前提下，错误与基线逐位相同。排除。
3. 编译器优化级别：上一轮 `-O0/-O1/-O2` 均为同一规律（`a6-demo/opt_sweep.log`）。排除。
4. Scale 的打包与字节转换：随机测试 `scale_bytes=pass`，int 用例在 B2/S2 逐位精确。排除。
5. 数据搬运 / MMAD / 写回的基本算术：int 用例在任意非零偏移的双缓冲版本中逐位精确。就「数据通路本身」而言排除。
6. 「全局只复用最前面 4 个 Scale」这一旧说法：周期 7 的 kdiag 在 14 个探测块上与 model_1 不符、与 model_2 逐块一致。**纠正**：准确规律是每个 BK 内第二个 mad_k 复用第一个 mad_k 的 4 个 Scale。

---

## 6. 尚未排除的候选原因

1. **MX Scale 的"写入槽位"与 MMAD 的"读取槽位"在数据地址非零时不一致**（见第 7 节）。究竟是
   (a) npusim 对 `LOAD_MX_2Dv2`（dst≠0）或 MMAD_MX 隐式 Scale 寻址的建模限制，
   (b) dav-9201 代码生成违反了硬件对非零 L0 地址的使用约定（例如此处应使用显式传 Scale 地址的 12 参数 `mad_mx` 形式，或 MX 拷贝的 `dst` 语义并非「数据地址/16」），
   (c) 实机硬件本身也如此——**本仿真环境无法区分**。背景信息「A5 真机运行当前算子正确」倾向于 (a) 或 (b)，但不构成对 960 实机的证明。
2. A1 输出全 0 的直接机制（见第 7 节的推断）尚未通过读取 L0 MX Scale 存储内容直接观测（轨迹不含该信息）。

---

## 7. 最可能的根因及依据（推断）

**推断**：在本仿真环境中，`asc_copy_l12l0a_mx/_mx` 按「数据地址 / 16」选择 Scale 槽位写入，而 `asc_mmad_mx`（10 参数形式，不显式传 Scale 地址）读取 Scale 时**并不跟随数据 tile 的非零地址偏移**——它使用的始终是基地址（地址 0）对应的槽位。

一个模型即可同时解释全部三组实测：

| 观测 | 推断的解释 |
|---|---|
| 双缓冲（基线、B2、S2）：MMAD(j=1) 作用于地址 32768/16384 的数据 tile，但施加的是**同一 kk 内 j=0 的 4 个 Scale**（model_2 逐位一致） | 写往 `dst=2048/1024` 的 Scale 没有被该 MMAD 读到；MMAD 读到的是 j=0 写入基地址槽位、尚未被覆盖的 Scale |
| int 用例在任何双缓冲版本都逐位精确 | 全 1 的 Scale 无论读哪一组都正确 |
| **A1：单缓冲且数据固定在 32768 → 输出恒为 0（连 int 都失败）** | 该程序从未向基地址槽位写过 Scale，MMAD 读到的是未初始化的 0 字节；E8M0 字节 0 表示 2⁻¹²⁷，A、B 两侧相乘得 2⁻²⁵⁴，在 FP32 中下溢为 0 → 输出全 0 |
| L0=1 且地址为 0 → 全部正确 | 写入槽位与读取槽位一致 |

依据强度：三组实验的方向性结论（非容量、非流水、与非零地址相关）是**实测证明**的；上面的「写入/读取槽位不一致」及其对 A1 全 0 的解释是与全部数据相容的**推断**，尚未直接观测 Scale 存储。责任层（仿真器建模 / 代码生成约定 / 实机行为）**不能由本轮实验定性**。

---

## 8. 下一步建议开展的最小判别实验（仅供决策，本轮未执行）

1. **真机判别（最小、最直接）**：在真实 Ascend 960 上用 L0=2（原始代码）跑同一随机精度用例与 kdiag。通过 → 问题限于仿真器对非零 L0 地址下 MX Scale 的建模；失败 → 代码生成/硬件约定问题，需要改代码生成。
2. **Scale 写入槽位映射实验**：保持数据地址非零（双缓冲 0/32768），仅改变 MX Scale 拷贝的 `dst`（例如固定写基地址槽位，或换用 /8 等其他映射），观察 MMAD(j=1) 施加的 Scale 是否随之改变。可直接证实「读侧固定在基地址槽位」并给出仿真环境下的规避写法。（你此前提到需确认后再开展的 `/8` 映射实验即属此类。）
3. **显式 Scale 地址形式**：用 12 参数 `mad_mx`（显式传 `l0a_mx_buffer_start_addr`）替代 10 参数封装做一次对比（需改代码生成，超出本轮约束）。
4. 向 CANN/npusim 负责人确认 `LOAD_MX_2Dv2` 在 dst≠0 时仿真模型是否完整，以及 dav-9201 上非零 L0 tile 地址对应 Scale 槽位的硬件规定。

---

## 9. 全部原始证据位置（容器 `zccA6` 内，相对 `/home/z00957486/workspace/a6-demo/l0-diagnosis-round2-20261229-1050/`）

| 内容 | 路径 |
|---|---|
| 分支与 commit 记录、算子文件 SHA256 | `baseline/git_state.txt`、`baseline/operator_sha256.txt` |
| 公共环境脚本 | `_env.sh`；实验执行脚本 `run_exp.sh` |
| 外部 shim（Plan 注入、bisheng 命令注入、源码改写、诊断、轨迹分析） | `shim/sitecustomize.py`、`shim/diag.py`、`shim/a1_probe.py`、`shim/trace_overlap.py`、`shim/cube_capi_bridge_9201.h`、`shim/address_table.py`、`shim/analyze.py` |
| 各实验预编译日志、工具链、二进制 SHA256 | `<实验>/precompile.log`、`<实验>/toolchain.txt`、`<实验>/binary_sha256.txt` |
| 实际送入 bisheng 的源码 / 编译命令 / 元数据 | `<实验>/src/{00_group_sfa_kernel,01_pack_1214_kernel,02_group_1214_kernel}.{asc,cmd,meta}`；重跑日志 `*.rerun.log` |
| S2 相对基线的完整 diff | `S2/src_vs_baseline.diff`（A1 的 diff 为 `la`/`lb` 基址两行，见 `A1/src/02_group_1214_kernel.asc` 第 6–7 行） |
| 诊断结果（逐专家、模型比对、逐 K 块表） | `<实验>/diag.json`、`<实验>/diag.txt` |
| 随机 FP8 精度结果 | `<实验>/bench.txt`、`<实验>/runs/group-G2-*/summary.csv`、`.../SG05/{result.json,run.log}` |
| 缓存完整性 | `<实验>/cache_integrity.txt` |
| 轨迹与重叠分析 | `<实验>/trace_overlap.txt`；轨迹 `<实验>/runs/npusim-bench/npusim_*/report/results/kernel_0000_kernel_reports/core_0/trace_core0.json` |
| A1 输出全 0 的直接探测 | `A1/a1probe.txt`、`A1/a1probe.log` |
| 作废的 S2 第一版（pipe_barrier） | `S2-pipebarrier/`（含 `NOTE.txt`、反汇编、轨迹分析） |
| C-API 签名摘录（sync / `asc_copy_l12l0*_mx` / `asc_mmad_mx`） | `baseline/cann_api_notes.txt` |
| 地址与同步对照表 | `analysis/address_table.md` |
| 汇总表 | `summary.csv`、`analysis/summary.md` |

---

## 10. 本轮执行记录与注意事项

- 三个实验的诊断阶段第一次运行时因诊断脚本的一处顺序错误（在导入 tilelang 前读取其路径）而失败，修正后全部重跑；本报告数据均来自重跑结果。
- 并行运行 3 个 npusim 时单个用例耗时 8–20 分钟（单跑约 5 分钟），仿真耗时不用于任何性能判断。
- 历史实验目录（`a6-demo/*`、仓库 `sim960/`）均未覆盖；仓库无新增改动。

**本轮到此停止，等待你决定下一步。**

---

## 11. 补充实验 M8：Scale 目标映射 `/16` → `/8`（2026-12-29 14:48–14:56 执行）

**起因（静态证据）**：A6 的 CANN 包（9.2.0-A6）里，喂给同一条 intrinsic `load_cbuf_to_ca_mx` 的 AscendC 基础算子实现按架构选择 Scale 目标地址的单位：

- `.../cann-9.2.0/x86_64-linux/asc/impl/basic_api/dav_9201/kernel_operator_mm_impl.h`（第 341–355 行等 7 处）：`MX_BUFFER_SCALE = 8`，即 `mxDstAddr = 数据 tile 地址 / 8`（注释：mx buffer size is 8KB）。
- `.../dav_3510/kernel_operator_mm_impl.h`（第 338–343 行）：`#if defined(__DAV_310R6__) || __NPU_ARCH__ == 9201 || 9202` → `8`，否则 → `16`。
- 即 **A6（9201/9202）用 8，其余大部分 950 变体用 16**；`cann-9.3.0-cmc-20261125` 的 dav_9201 文件里也全部为 8。
- TileLang 的 `src/ascend/codegen/codegen_ascend.cc`（`EmitMxSfLoad_`）无条件生成 `/ 16`（注释写 "16-byte units"，随 Ascend 950 后端引入）。

摘录与文件 SHA256 见 `analysis/mx_scale_unit.md`。

**实验（动态证据）**：保持基线 L0=2 双缓冲不变，仅经外部 shim 把生成内核中两处 `asc_copy_l12l0{a,b}_mx` 的 `dst` 由 `/ 16` 改为 `/ 8`（`M8/src_vs_baseline.diff` 恰好这两行；独立缓存；GEMM 内核 `kernel.aibin` 哈希与基线不同；运行期间缓存零修改、零编译）。

| 测试 | baseline-L0-2（/16） | **M8（/8）** |
|---|---|---|
| int | 逐位精确 | 逐位精确 |
| kA | FAIL，与 model_2 逐位一致 | FAIL，与 model_2 逐位一致（数值相同） |
| kdiag（周期 7） | 12/26 块错 | 12/26 块错，逐块表相同 |
| 随机 FP8 | FAIL，calc_diff 0.199274 / 0.195963 | FAIL，calc_diff 0.199274 / 0.195963（相同） |

**结论（已证明，限本仿真器）**：Scale 搬运 `dst` 参数取 2048 还是 4096（j=1 时）对结果**没有任何可观测影响**，`/16` 与 `/8` 的设备输出逐位相同。因此：

1. TileLang 的 `/16` 与 CANN dav_9201 的 `/8` 之间的差异，**不能**解释仿真器上的失败，也无法在本仿真器上动态验证。
2. 如果写入侧与 MMAD 读取侧都按头文件约定工作（写入槽位 = 数据地址/8，MMAD 读取其数据 tile 对应的槽位），M8 应当通过；它却与基线逐位相同 → **npusim 没有按该约定建模非零 L0 数据地址下的 MX Scale 槽位选择**（具体是 `LOAD_MX_2Dv2` 的 `dst` 被忽略、MMAD 的隐式查找不随地址变化，还是两者皆有，本实验无法区分）。这使「仿真器建模限制」成为仿真器失败的**首要候选**。
3. 代码生成层面 `/16` vs `/8` 对 9201/9202/DAV310R6 仍是一个与 CANN 头文件不一致的真实问题，但它的对错应以**真机**为准，不能以本仿真器为准。

产物：`M8/`（`src/`、`diag.json`、`bench.txt`、`trace`、`binary_sha256.txt`、`src_vs_baseline.diff`）、`analysis/m8_result.md`。

---

## 12. 补充实验 W0：数据地址双缓冲不变 + Scale 固定写入基地址槽位 + 严格串行（2026-12-29 15:22–15:37 执行）

**目的**：直接检验第 7 节的推断——MMAD 是否无论自身数据地址为何，都从基地址槽位读取 MX Scale。

**实现**：在基线双缓冲内核上仅做两处改动（`W0/src_vs_baseline.diff`；外部 shim，不改后端）：① 两处 `asc_copy_l12l0{a,b}_mx` 的 `dst` 由「数据地址/16」改为常量 `0`，数据地址仍按 0/32768 交替；② 采用 S2 的显式事件串行协议，保证每次 MMAD 完成前不会有新的 Scale 写入覆盖槽位。独立缓存，运行期缓存零修改、零编译；GEMM 内核 `kernel.aibin`（`1de5d10a…`）与其他实验均不同；轨迹显示 MTE1 与 MMAD 重叠 0%。

| 测试 | baseline-L0-2 | S2（串行，dst=地址/16） | M8（dst=地址/8） | **W0（串行，dst=0）** |
|---|---|---|---|---|
| int | 逐位精确 | 逐位精确 | 逐位精确 | 逐位精确 |
| kA | FAIL，model_2 | FAIL，model_2 | FAIL，model_2 | **逐位精确（与"正确"模型一致）** |
| kdiag（周期 7） | 12/26 错 | 12/26 错 | 12/26 错 | **0/26 错**（两位专家） |
| 随机 FP8 精度 | FAIL 0/1 | FAIL 0/1 | FAIL 0/1 | **PASS 1/1**，calc_diff 0，mismatches 141/69（BF16 舍入级，与通过的 L0=1 基线完全相同），`Simulation SUCCESS` |

**结论（已证明，限本仿真器）**：在这台 npusim 上，10 参数形式的 `asc_mmad_mx` **始终从基地址槽位读取 MX Scale，与其数据 tile 的 L0A/L0B 地址无关**；而 `dst` 非零的 Scale 搬运不会进入这个槽位。全部实验由此统一解释：

| 实验 | 现象 | 解释 |
---|---|---|
| L0=1（地址 0） | 通过 | 写入与读取都是基地址槽位 |
| baseline / S2 / B2 / M8（dst=2048 或 1024 或 4096） | j=1 施加 j=0 的 Scale（model_2） | j=1 的写入未进入基地址槽位，MMAD 读到仍驻留的 j=0 Scale |
| A1（单缓冲、地址 32768，dst=2048） | 输出全 0 | 基地址槽位从未写入 |
| **W0（dst=0 + 串行）** | **全部正确** | 每次 MMAD 之前基地址槽位都被刷新为该次 MMAD 的 Scale |

**边界与警示**：
1. 这是**仿真器行为**的结论。CANN dav_9201 基础算子把 Scale 写到「数据地址/8」，即官方约定是按数据地址关联；若实机遵循该约定，W0 的"两个缓冲区都写槽位 0"在实机上反而是错的。因此 **W0 是诊断，不能直接当作上机修复**。
2. 在仿真器上，数据双缓冲本身并非问题所在——只要每次 MMAD 读到新鲜的 Scale 即可正确。
3. 第 7 节的推断现已由 W0 证实（仿真器范围）；第 6 节 (a)「npusim 建模限制」成为仿真器失败的**已证实**结论。实机行为、以及代码生成 `/16` 对 `/8` 的取舍，仍只能由真机判定。

产物：`W0/`（`src/`、`diag.json`、`bench.txt`、`trace_overlap.txt`、`binary_sha256.txt`、`src_vs_baseline.diff`）、`analysis/w0_result.md`。
