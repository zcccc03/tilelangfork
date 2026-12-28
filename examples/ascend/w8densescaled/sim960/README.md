# Ascend 960 仿真器精度问题排查报告 —— w8densescaled A8W8 Scaled GEMM

> ## ⚠️ 重要声明：A6（Ascend 960）没有真机，本报告的所有运行结果均来自**仿真器**（npusim，`-s Ascend960`）
> 测试所用主机上的 8 张物理卡全是 Ascend950PR，不是 960。仿真器上报的设备名 `Ascend960DT_968B7`、64 个 Cube 核均为仿真配置。
> 本报告中的任何耗时、核数**不代表实机**；精度结论是否适用于实机，取决于第 6 节的判别实验。

**对象**：`examples/ascend/w8densescaled`（A8W8 NT Scaled GEMM，MX E8M0 缩放）
**被测代码**：本仓库 `tilelang/`（候选实现）+ 上述算子，commit 见提交记录（首次记录于 `836763d8` 之上）
**日期**：2026-12-28
**本目录内容**：本报告、`sim_precision.sh`（驱动）、`sim_precompile.py`（预编译）、`manual_repro.sh`（一键复现）、`simshim/`（编译期桥接与诊断脚本）。

---

## 1. 一句话结论

算子在 960 仿真器上**精度不达标**。矩阵乘本身逐位精确，错误出在 **MX 缩放因子按 K 块（每 32 个 K）索引**：
**硬件对第 j 个 K 块施加的是第 `j mod 4` 个 K 块的 Scale**——只有最前面 4 个 K 块（第一个 `mad_k=128` 分块）的 Scale 生效并被复用到全部后续 K 块；A、B 两侧表现一致；Scale 的行索引正确。

根因有三种可能（codegen / 仿真器 / C-API 语义差异），**仅凭仿真器无法区分**，判别方法见第 6 节。

---

## 2. 环境

| 项 | 值 |
|---|---|
| 主机 / 容器 | 内网 x86_64 开发机（物理 NPU：8 × **Ascend950PR**，非 960）；容器 `zccA6`，镜像 `quay.io/celenewyear/tilelang-ascend:cann9.3.0-weekly.20260930-ubuntu22.04-py3.12` |
| CANN（实际使用） | **9.2.0-A6**（toolkit 9.2.0 + 960dt-ops 9.2.0），安装在工作区 `Ascend_a6/cann-9.2.0` |
| 仿真器 | `npusim record "..." -s Ascend960`。注意：镜像自带 CANN 9.3.0 与 `cann-9.3.0-cmc-20261125` 的 npusim **只支持 Ascend950 系列**，960 仿真只有 9.2.0-A6 提供 |
| 仿真设备上报 | `device_name=Ascend960DT_968B7`，`cube_core_num=64`，`total_memory=98304MB` |
| 编译器 | bisheng（CANN 9.2.0-A6）`clang version 15.0.5`，构建 `2026-10-20`，`--npu-arch=dav-9201` |
| Python / 框架 | Python 3.12（venv），torch `2.10.0+cpu`，torch_npu `2.10.0.post1.dev20261215`（A6 PTA） |
| 内核编译缓存 | 工作区下 `.tilelang-cache-a6-hybrid` |

脚本默认按上述布局定位（`W8_WORKSPACE=/home/z00957486/workspace`，其中含 `venv_a6/`、`env_a6.sh`），可用环境变量覆盖（见 `sim_precision.sh` 头部注释）。构建 960 仿真环境的方法见《TileLang A6 安装手册》（CANN 9.2.0 + 960dt-ops + A6 PTA torch_npu 2.10）。

---

## 3. 现象

### 3.1 仓库自带 bench 用例（随机数据）失败

命令见第 7 节：`bench_group.py --case SG05 --g 2 --m-min 1 --m-max 128`
形状：N=512，K=5120，G=2，sizes=(71, 31)，total_m=102，启动网格 cores=4；仿真耗时约 300–360 秒；`Simulation FAILED`，`0/1 passed`。

`result.json` 关键字段：`device=Ascend960DT_968B7 cores=64 arch=dav-9201 scale_bytes=pass status=failed`

| 范围 | 组 | calc_diff | max_abs | rel_l2 | mismatches | nonfinite |
|---|---|---:|---:|---:|---:|---:|
| full | 0 (71×512) | 0.19927 | 55.375 | 0.6297 | 36263 / 36384 | 0 |
| full | 1 (31×512) | 0.19596 | 53.5 | 0.6231 | 15826 / 15872 | 0 |
| cached | 0 / 1 | 0.19927 / 0.19596 | 同上 | 同上 | 同上 | 0 |
| main | 0 / 1 | 0.19927 / 0.19596 | 同上 | 同上 | 同上 | 0 |

断言：`AssertionError: expected finite output and calc_diff < 1e-05 for ['full[0]', 'full[1]', 'cached[0]', 'cached[1]', 'main[0]', 'main[1]']`（`bench_many.execute` → `verify.check_accuracy`）

观察：
- 输出全部**有限**（nonfinite=0），近 100% 元素与参考不同；
- **full / cached / main 三条路径的误差完全相同** → 问题不在 Scale 的打包/转换（Scale 逐字节比对已通过）；
- `calc_diff≈0.2`（而非 1.0）说明输出与参考强相关，但被乘上了随位置变化的 2 的幂——典型的 Scale 错用特征。

### 3.2 精确定位：小整数精确法（`simshim/sim_scale_diag.py`）

方法沿用 `sim_w8_p0.exact_data` 的思路：操作数取 {−2..2} 的小整数（E4M3 精确可表示），Scale 取 2 的整数幂；于是所有乘积与累加和都是精确的 FP32 整数（上界 K·2·2·4·4 < 2²⁴），**硬件输出必须与 CPU FP32 参考逐位相同**（两边对同一精确整数做同样的 BF16 舍入）。
在 SG05 形状上做 grouped GEMM（G=2，sizes=(71,31)，cores=4，复用已编译内核），每次只改变 Scale 的变化方式：

| 模式 | Scale 设置 | 结果 | 说明 |
|---|---|---|---|
| `int` | A、B 全部 2⁰ | **逐位精确**（mismatches=0，calc_diff=0.0） | 取数、MX 矩乘、累加、写回全部正确 |
| `rowA` | A 随行变化 2^(row%3)，沿 K 不变 | **逐位精确** | A 侧 Scale 的**行索引正确** |
| `kA` | A 只沿 K 块变化 2^(j%3)，各行相同 | 失败：精确率 0.31% / 0.39%，calc_diff 0.1669 / 0.1666 | **K 块索引错误** |
| `scaleA` | 作者 tailA 模式（A 随行、K 块变化） | 失败：精确率 0.94% / 0.98%，calc_diff 0.0271 / 0.0273 | |
| `scaleB` | 作者 tailB 模式（B 随 32 行组、K 块变化） | 失败：精确率 0.89% / 0.93%，calc_diff 0.0272 / 0.0271 | 与 scaleA 统计几乎相同 → **B 侧同样错误** |
| `kdiag`（周期 4） | A = 2^(j%4)，A 仅在 14 个探测 K 块非零 | 14 个块全部"正确" | 周期 4 的模式会与下述 bug 巧合一致 |
| `kdiag`（周期 8） | A = 2^(j%8)，A 仅在 25 个探测 K 块非零 | **施加的指数 = j mod 4**（11/25 块错） | 最小二乘拟合残差 0.17%，"K 块各用一个 Scale"模型成立 |

`kdiag` 周期 8 的逐块结果（期望指数 = j % 8）：

| K 块 j | 期望指数 | 实际施加指数 | 结论 |
|---:|---:|---:|---|
| 0,1,2,3 | 0,1,2,3 | 0,1,2,3 | 巧合一致 |
| 4,5,6,7 | 4,5,6,7 | **0,1,2,3** | = j mod 4 |
| 8,9,10,11 | 0,1,2,3 | 0,1,2,3 | 巧合一致 |
| 12,13,14,15 | 4,5,6,7 | **0,1,2,3** | = j mod 4 |
| 20, 28 | 4 | **0** | = j mod 4 |
| 159（最后一块） | 7 | **3** | = j mod 4，覆盖全部 20 个 K 迭代 |

即：**对每个 K 块 j，实际生效的 Scale 是第 (j mod 4) 块的**，规律在整个 K 范围内严格成立。该结果已用 `manual_repro.sh` 独立复现两次，数值完全一致。

### 3.3 与生成代码的对应关系（供排查）

生成内核（`group_1214_kernel`）的 K 循环：`for kk in 0..19`（bk=256），内层 `for j in 0..1`（mad_k=128，每个 j 处理 4 个 K 块）。Scale 相关调用（让 `bisheng.py` 的 `_run_command` 打印源码即可看到完整内核）：

```c
// Scale 从 GM 搬到 L1（每次 K 迭代搬入双缓冲的一格，地址随 fa_version_counter_1 交替）
asc_copy_gm2l1_nd2nz((__cbuf__ int16_t*)buf_dyn_l1 + ((fa_version_counter_1 & 1) * 4096) + 131072,
                     &(sa[((kk * total_m * 4) + mi)]), (total_m * 2), (asc_load_l2_cache_mode)0,
                     min(16, (80 - (kk * 4))), min(min((total_m - mi), valid), 256), 0, 0);
// L1 -> L0 的 MX Scale 槽位，槽位偏移 = ((kk & 3) * 4 + j * 2)
asc_copy_l12l0a_mx((uint64_t)(uintptr_t)la / 16,
                   (__cbuf__ fp8_e8m0_t*)((__cbuf__ int16_t*)buf_dyn_l1 + ((fa_version_counter_1 & 1) * 4096) + 131072),
                   0, ((kk & 3) * 4 + j * 2), 16, 2, 16, 2);
asc_copy_l12l0b_mx(..., buf_dyn_l1 + ((fa_version_counter_1 & 1) * 4096) + 139264, 0, ((kk & 3) * 4 + j * 2), 16, 2, 16, 2);
// 10 参数版 asc_mmad_mx：不显式传 Scale 地址
asc_mmad_mx((__cc__ float*)acc, (__ca__ fp8_e4_t*)la + (j * 32768), (__cb__ fp8_e4_t*)lb + (j * 32768),
            256, 128, 256, 0, 1, 0, ((kk == 0) && (j == 0)));
```

"j mod 4" 的规律与「只使用了 `(kk & 3) * 4 + j * 2` 中 **kk=0 那一组槽位**（或第一个 mad_k 分块的 4 个 Scale），后续迭代写入的槽位没有被 `asc_mmad_mx` 读到」高度吻合；但这是推断，未经实机证实。

---

## 4. 已排除的因素

| 候选 | 证据 |
|---|---|
| Scale 打包/字节转换错误 | `scale_bytes: pass`（bench），`int` 模式逐位精确 |
| 数据搬运 / 矩阵 / 写回路径 | `int`、`rowA` 模式逐位精确（这些路径全部经过同样的指令） |
| 输出非有限 / NaN 传播 | 所有失败用例 nonfinite=0 |
| 桥接编译头（第 5 节）改变了语义 | `int` 模式逐位精确，而取数与写回均经过桥接函数；桥接函数体逐字取自 CANN 9.3.0 实现，并按 9.2.0-A6 内建的调用约定转发（已逐项核对 9.2.0-A6 自身封装的参数） |
| 设备门槛放行 | `require_960()` 原样通过（设备名 `Ascend960DT_968B7` 满足正则），未做任何绕过 |
| 算子源码被修改 | 本目录之外的仓库文件没有任何改动 |

---

## 5. 为了在仿真器上编译运行所做的适配（全部在本目录内，不改仓库其他文件、不改 CANN）

960 仿真器只有 CANN 9.2.0-A6 提供，但 tilelang 为 `dav-9201` 生成的代码比它的 C-API 新，且模板缺少 tilelang-asc PR#47 的 A6 兼容修复。全部通过 **`simshim/sitecustomize.py` 向 tilelang 的 bisheng 命令注入编译选项** 解决（`PYTHONSAFEPATH=1` + `PYTHONPATH` 首位为 `simshim/`），仅在预编译阶段且 `SIM92_960_HACKS=bridge92` 时生效：

1. `-include simshim/cube_capi_bridge_9201.h`：补 4 个新版 Cube C-API 符号（`asc_set_l0c_copy_nz_para` → `set_loop3_para`；4 参数 `asc_set_gm2l1_nz_para` → `set_mte2_nz_para`；`int16_t*` 重载的 `asc_copy_gm2l1_nd2nz` → `copy_gm_to_cbuf_multi_nd2nz`；14 参数 `asc_copy_l0c2gm` → `copy_matrix_cc_to_gm`）及 3 个枚举/4 个默认常量。函数体逐字取自 CANN 9.3.0-weekly 的实现（`asc/impl/c_api/reg_base_impl/cube_datamove_intf_impl.h`、`c_api/defs/enum.h`）。
2. `-I simshim/inc`（前置）：影子 `tl_templates/ascend/common.h`（把 `acl/acl.h` 放到 `simt_api/*` 之后）与 `debug.h`（`block_idx` 转整型），由 `sim_precompile.py` **从仓库原件自动生成**（不纳入版本库），与 PR#47 等价。
3. `-D__BISHENG_CCEC__`（本仓库 `tilelang/contrib/bisheng.py` 不会自动加，A6 手册要求手动加）。
4. 删除 `--cce-disable-device-cvlink-mmap`（9.2.0 bisheng 报 unsupported option，与 A6 手册作者的处理一致）。
5. `W8_USE_REPO_TILELANG=1`：移除 venv 中其他 editable tilelang 的 import finder，使 `import tilelang` 解析到本仓库版本。

为何不用其他工具链（已逐一实测）：CANN 9.2.0-A6 单独编不过（缺上述 4 个符号）；镜像 9.3.0-weekly 缺 9201 的 SIMT FP8 与 `hif4x2_t`；`cann-9.3.0-cmc-20261125` 的 `asc_mmad_mx` 已改签名（链接期 undefined symbol）；两套 9.3.0 的 npusim 均不支持 `-s Ascend960`。

预编译结果：`sim_precompile.py --kind group --cases SG05 --g 2 --m-min 1 --m-max 128 --cores 64 --tilelang-from-repo` → 3/3 内核 OK。运行阶段命中缓存、不再编译。

---

## 6. 根因候选与判别方法（给下一位排查者）

| # | 假设 | 如何验证 |
|---|---|---|
| H1 | tilelang（本仓库版本）对 dav-9201 的代码生成问题：L0 MX Scale 槽位在 K 迭代间未正确刷新/读取（`asc_copy_l12l0{a,b}_mx` 的槽位 `(kk&3)*4 + j*2` 与 10 参数 `asc_mmad_mx` 的读取不匹配） | 检查 `src/ascend/codegen/codegen_ascend.cc` 中 MX Scale 的发射逻辑；确认 `mad_k=128` 下每 4 个 K 块的 Scale 是否应随 kk 重新装载；对照 CANN 中 10 参数 `asc_mmad_mx` 的实现如何定位 Scale |
| H2 | CANN 9.2.0-A6 的 npusim 对 960 MX Scale 刷新建模不完整（A6 安装手册只验证过 SIMD 的 vadd） | 在**真实 960** 上运行第 7 节同一诊断：通过则为仿真器限制，算子本身无问题 |
| H3 | 9.2.0-A6 的 `asc_mmad_mx` / `asc_copy_l12l0*_mx` 语义与作者开发所用 CANN 不同 | 比较两套头文件中 10 参数 `asc_mmad_mx` 的实现；或在作者环境重跑诊断 |

**最小判别实验**：在真机运行 `sim_scale_diag.py` 的 `kA` 与 `kdiag`（周期 8）两个模式（真机需改用对应 CANN 直接编译运行，不走本目录的编译桥接）。

---

## 7. 复现命令

### 7.1 一键脚本（推荐；已端到端验证两次，结果与第 3 节一致）

```bash
# 在装有 CANN 9.2.0-A6 + npusim 的环境中，先激活工作区变量（或传入 W8_WORKSPACE 等覆盖）
cd examples/ascend/w8densescaled/sim960
bash sim_precision.sh 960 group SG05 2 1 128        # 预编译(首次约 15 秒) + 失败用例仿真，约 6 分钟
bash manual_repro.sh case                           # 仅失败用例，约 6 分钟
bash manual_repro.sh diag                           # 全部诊断模式，约 11 分钟
DIAG_PATTERNS=kdiag KDIAG_PERIOD=8 bash manual_repro.sh diag   # 只看逐 K 块解码，约 3 分钟
DIAG_PATTERNS=kA bash sim_precision.sh 960 diag                # 或经驱动脚本运行诊断
```

### 7.2 展开的手动命令（与脚本等价，便于单步调试）

```bash
cd examples/ascend/w8densescaled
W=${W8_WORKSPACE:-/home/z00957486/workspace}; PY=$W/venv_a6/bin/python; EX=$PWD
# ---- 环境（每个新 shell 都要执行）----
source $W/env_a6.sh                                        # CANN 9.2.0-A6 + venv
export ASCEND_NPU_ARCH=dav-9201
export TILELANG_CACHE_DIR=$W/.tilelang-cache-a6-hybrid    # 已预编译内核
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$PWD/sim960/simshim:$PWD${PYTHONPATH:+:$PYTHONPATH}   # 必须追加：npusim 自身依赖 set_env.sh 的 PYTHONPATH
export W8_EXAMPLE_DIR=$EX W8_REPO_DIR=$(cd $EX/../../.. && pwd) W8_USE_REPO_TILELANG=1
OUT=$W/sim960-manual-$(date +%Y%m%d-%H%M%S); mkdir -p $OUT; cd $OUT

# ---- 失败用例：grouped SG05，G=2，每组 M∈[1,128]（仓库自带 bench，随机数据）----
npusim record "$PY -B $EX/bench_group.py --device 0 --case SG05 --g 2 --seed 1214 --m-min 1 --m-max 128 --results $OUT" \
    -o $OUT/npusim-case -s Ascend960 2>&1 | tee $OUT/npusim-case.txt | grep -E "passed|Simulation"
cat $OUT/group-G2-*/summary.csv                              # 预期 SG05,...,failed,...,1
$PY -c "import json,glob; r=json.load(open(glob.glob('$OUT/group-G2-*/SG05/result.json')[0])); [print(k, e) for k in ('errors','cached_errors','main_errors') for e in r[k]]"

# ---- 定位诊断：kA（沿 K 变化）与 kdiag（逐块解码），硬件输出应与 CPU 参考逐位相同 ----
DIAG_PATTERNS=kdiag KDIAG_PERIOD=8 \
npusim record "$PY -B $EX/sim960/simshim/sim_scale_diag.py" -o $OUT/npusim-kdiag -s Ascend960 2>&1 \
    | grep -E "WRONG block|kdiag:"
# kdiag（周期 8）预期：11 条 "WRONG block N: applied exponent E, expected F"，E == N mod 4（如 WRONG block 4: applied exponent 0, expected 4）
```

### 7.3 其他形状

`sim_precision.sh 960 dense SG05` / `960 batch SG05 2` / `960 group SG01 28 1 128` 等会先为对应形状预编译再仿真。dense/batch（M=3584）在仿真器上耗时会很长，尚未实跑；grouped 仅验证了 SG05 的小形状。

---

## 8. 结果文件索引

脚本默认把结果写到 `$OUT`（`sim960-out-<时间戳>` / `sim960-manual-<时间戳>`）：

| 内容 | 路径（相对 $OUT） |
|---|---|
| bench 失败：逐组误差 | `group-G2-*/SG05/result.json`（`errors` / `cached_errors` / `main_errors`） |
| bench 失败：worker 日志（含断言堆栈） | `group-G2-*/SG05/run.log`，汇总 `group-G2-*/summary.csv` |
| bench 仿真输出 | `npusim-case.txt` / `<tag>.npusim.txt`，归档 `npusim-*/npusim_*/npusim.log` |
| 诊断各模式数据 | `diag_{int,rowA,kA,scaleA,scaleB,kdiag}.json` |
| 诊断仿真日志 | `npusim-diag.txt`、`npusim-diag/npusim_*/npusim.log` |
| 预编译日志 | `<tag>.precompile.txt`（预期 `3/3 kernels ok`） |

---

## 9. 局限与注意

- 全部结论来自**仿真器**（A6 无真机）；仿真耗时（小用例约 5 分钟/次）与 64 核配置不代表实机。
- 仅验证了 grouped 路径（SG05 形状，G=2）；dense（M=3584）与 batch 的同一算术路径预期表现相同，但因仿真耗时未跑完。
- 测试数据为随机/精确整数构造；bench 的随机 Scale 取 2⁻⁹..2⁻⁷，诊断用 2⁰..2⁷，规律一致。
