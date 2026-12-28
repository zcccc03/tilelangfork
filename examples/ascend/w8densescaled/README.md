# Ascend A8W8 Dense、Batch 与 Group Scaled GEMM

**[960 实机测试交接与完整命令](RUN_960.md)** · 三个实机入口均校验 960 和编译目标，按可用 Cube 数与任务数特化主核。下方 950PR P0 是独立仿真记录。

## Dense 与 Batch P0 基础功能回归（WSL Docker 仿真）

[93ee2cc7](https://github.com/zcccc03/tilelangfork/commit/93ee2cc70328444dbc9febbbb6343aaf5f1cdbfa) 在 `Ascend950PR_9589` CA Model 上通过 **10/10 例、20/20 个 batch**。两侧 Scale 打包均逐字节一致，所有输出均有限。4 个随机批次通过误差阈值，16 个确定性批次的 BF16 输出与 CPU 参考逐元素一致。

- [逐例验收表](results/p0-93ee2cc7/cases.csv) · [逐批精度](results/p0-93ee2cc7/precision.csv) · [源码哈希、退出码和详细指标](results/p0-93ee2cc7/audit.json)
- [原始证据包](results/p0-93ee2cc7/evidence.zip) 包含总日志、脚本快照和各例的 `direct.log`、`metrics.json`、`passed`。包内 audit.py 仅记录该次本地归档过程，复跑请使用本目录的 [sim_w8_p0.py](sim_w8_p0.py)。

### 运行方法

在 Windows PowerShell 或 WSL 进入本目录。主机使用 Python 3，生成器自检需 NumPy。仿真要求 WSL 内 Docker 容器 `zcc` 已启动，仓库挂载至 `/workspace/code/w8densescaled`。脚本通过标准输入传入测试程序，实际加载的内核来自该挂载目录，复跑前应确认它对应待测版本。容器需具备 `/root/.tilelang_env.sh` 中的 `set_sim`、CANN CA Model、TileLang Ascend、torch_npu、支持 E4M3FN 和 E8M0 的 PyTorch 及 NumPy。

```bash
python -B sim_w8_p0.py --list
python -B sim_w8_p0.py --self-test
python -B sim_w8_p0.py
python -B sim_w8_p0.py dense-tailA batch-tiles
```

前两条只列出用例和检查生成器。第三条串行执行全部 10 例，第四条演示指定用例复跑，名称区分大小写。每例启动独立进程，打印容器目录 `/tmp/w8-p0-XXXXXX`。先看末尾的 `exit codes`，再按目录核对日志、指标和成功标记。任一用例失败时脚本返回非零。容器临时文件不会自动写回仓库，留存新结果时请复制到新的版本目录。

| Dense 用例 | Batch 用例 | M×N×K | 检查重点 |
|---|---|---|---|
| 04 | 07 | 128×128×3072 / 256×256×3072 | 有限 E4M3FN 随机输入，07 启动 3 核 |
| dense-int | batch-int | 256×256×1024 | 整数输入、单位 Scale、完整 4 个 BK |
| dense-tailA | batch-tailA | 256×256×1280 | 仅 A Scale 变化，末批剩 1 个 BK |
| dense-tailB | batch-tailB | 256×256×2304 | 仅 B Scale 变化，检查 N32 广播和末批 |
| dense-tiles | batch-tiles | 512×512×3072 | 两侧 Scale 变化，单核连续处理 4 或 12 个输出块 |

Dense 的 G=1，Batch 的 G=3。除 07 外均使用 1 核。脚本仅在子进程内特化尺寸、分块与核数，保留 BK=256、MAD_K=128、每批 4 个 BK 的 Scale 加载和双缓冲。直接调用 `build_scale` 和 `build_dense` 或 `build_batch`，覆盖打包、计算及批次索引。生产尺寸、公开 API、缓存路径和实机性能需另行验证。

### 验收规则

每批种子为 1214 加从 0 开始的批次号。CPU 独立解量化后用 FP32 矩阵乘并转 BF16。每例均先核验 SFA 和 SFB 的实际打包字节，逐批拒绝非有限输出。

- 04 和 07 按 FP32 `calc_diff < 1e-5` 判定。输入覆盖有限 E4M3FN 编码，Scale 从 2⁻⁹、2⁻⁸、2⁻⁷ 取值。本次 4 批的 calc_diff 均为 0，最大绝对误差均为 0.125。FP32 指标舍入到 0 仍可能有逐元素差异，详见 precision.csv 的 mismatches 和 rel_l2。
- 其余 8 例采用 BF16 零容差（`rtol=0, atol=0`），任何不一致元素均失败。

## 固定 M3584 多组 N/K 测试

在本目录及已配置的 960 环境执行 `python -B bench_nk.py --device 0`。脚本复用同目录的内核和验证模块，需拉取整个分支。只需候选算子环境，无需 DeepGEMM。先运行 `python -B bench_nk.py --list` 查看清单。仅测尾批用 `--cases SG02 SG04 SG07`。

每组独立进程，固定种子 1214。9 组不同 N/K 覆盖 10 个投影，Gate/Up 同形共测一次，含 DSpark。先逐字节检查两侧 Scale，完整调用、缓存 B 和预排主核分别与 CPU FP32 参考转 BF16 对照。通过后每项预热 3 次、测量 5 次。每组更新 results/nk-*/summary.csv，保留 run.log 和原始 profiler 记录。main_us 是 5 次主核硬件时长中位数，main_tflops 按 2MNK 计算，其他时间为设备事件区间。任何失败均返回非零。不要将失败行纳入性能统计。原 verify.py、benchmark.py 仍默认只测 SG01。

K=1280 和 2304 最后只加载 4 对 Scale，AIV 输入 UB 行按 16 对向上对齐，GM 保持原尺寸。其他规格沿用完整 16 对。主核固定参数不变。

## SG01 · 固定分块 A8W8 Dense Scaled GEMM

单例默认测试 Ascend 960、TP=1、M=3584、N=2304、K=5120。旧版 M128 和 M4096 的结果留在 results 中，本版尚待上机。

- A[3584,5120]、B[2304,5120] 为连续 E4M3FN，NT。SFA[3584,160]、SFB[72,160] 为 E8M0 反量化乘数。每 K32 沿 A 单行和 B 32 行共享 scale。FP32 累加，最终输出 BF16，无 bias、无旧 C。接口只接受当前 NPU 上零偏移的连续输入。
- sg_plan.py 只有固定参数。参考 [example_gemm.py](../example_gemm.py) 的 FP8 分块和两级流水。BM/BN/BK 为 256/256/256。MX 路径显式设置 MAD 为 256/256/128，L1 数据、L0A/B、Scale 均为双缓冲。14×9 共 126 个输出块，按实际启动核数轮转。
- sg_scale.py 独立实现 AIV 转换。相邻指数按小端 int16 位视图成对，A 每核读 128 行、B 每核读 4 行。每个向量收集 128 个值，B 的 lane 右移 5 位选行，合并转置和广播。写 GM [80,3584] 和 [80,2304]。缓存 SFB 占 360 KiB，原始为 11.25 KiB。缓存随权重 Scale 变化重新生成。
- sg_kernel.py 在 kk=0、4、8、12、16 搬运双方 Scale。每侧一次搬 16×256 个 int16（8 KiB），转置入 L1，覆盖 4 个 BK、8 次 MAD。每次 MAD 取 2 对指数，局部偏移为 (kk%4)*4+j*2。L1 数据 256 KiB，双方 Scale 共 32 KiB。L0A 和 L0B 数据各占 64 KiB，L0C 单缓冲占 256 KiB。容量按声明计算，实际分配和流水待编译验证。

```python
from scaled_gemm import scaled_gemm, prepare_sfb
c = scaled_gemm(a, b, sfa, sfb)
cached_b = prepare_sfb(sfb)
scaled_gemm(a, b, sfa, cached_b, out=c)
```

### Dense 实机验收

在本目录运行。使用已加载 CANN 的 960 环境，匹配仓库的 TileLang Ascend、torch_npu 及支持 E8M0 的 PyTorch。候选核不依赖两个 DeepGEMM 转换实现。对标另需构建 tilelang_deepgemm_heuristics 并安装 deep_gemm。原版 tile 和 deep 的转换只用于各自的基线。

```bash
export TL_ROOT="$(git rev-parse --show-toplevel)"
export PYTHONPATH="$TL_ROOT:$TL_ROOT/build:$PYTHONPATH"
python -B test_host.py -v
npu-smi info
python -B verify.py --device 0 --impl candidate
python -B benchmark.py --device 0 --impl candidate
python -B benchmark.py --device 0 --impl candidate tile deep
python -B summarize.py results/bench-实际运行编号
```

--all 兼容旧命令，也只执行 SG01 M3584。主机测试核验所有 Scale 字节、分核及跨批点积。设备验证先独立核对两侧转换的每个字节，再用独立 CPU FP32 解量化 matmul 转 BF16 校验 full、cached 和 main。默认种子 1214，输入和 Scale 采样同 P0 随机用例，三条路径各自要求输出有限且 `calc_diff < 1e-5`。每个计时范围预热 3 次、采样 5 次，记录设备事件微秒和 profiler 任务。sfa、sfb 为独立转换，full 已包含两项，cached 缓存 B，main 预排双方。保留失败和实际任务信息，核对硬件、启动数和原始记录后再评估收益。

## Batch Scaled GEMM

与 Dense 共用 M=3584、SG01–SG09 的 N/K、分块和独立 Scale 转换。默认 SG01 为 G=28、N=2304、K=5120。接口按输入推断正整数 G，每个 G 单独编译。每个 batch 独立执行 NT，A[G,M,K]、B[G,N,K] 为 E4M3FN，SFA[G,M,K/32]、SFB[G,N/32,K/32] 为 E8M0，C[G,M,N] 为 BF16。所有张量连续、零存储偏移。无 batch 间广播或累加。

```python
from batch_scaled_gemm import batch_scaled_gemm, prepare_batch_sfb
c = batch_scaled_gemm(a, b, sfa, sfb)
packed_b = prepare_batch_sfb(sfb)
batch_scaled_gemm(a, b, sfa, packed_b, out=c)
```

sg_batch_kernel.py 将 G 和每批的二维输出块合并调度。每个块独立初始化累加器，按实机 Cube 核数轮转。默认总计 3528 块。两侧 Scale 各启动一次 AIV，输出连续 [G,K/64,M] 和 [G,K/64,N] 的 int16 指数对。主核一次启动覆盖所有 batch。缓存随 SFB 变化重新准备。宽投影可能占用数 GiB，尤其 SG08，运行前检查可用内存。

```bash
python -B test_batch_host.py -v
python -B bench_batch.py --device 0
python -B bench_batch.py --device 0 --bench
python -B bench_batch.py --device 0 --case SG02 --g 3 --bench
```

逐批使用 seed+g（g 从 0 起），完成两侧 Scale 字节校验和 CPU FP32 参考对照。full、cached 和 main 分别对照每批独立的 CPU 参考结果，逐批要求输出有限且 `calc_diff < 1e-5`。--bench 在通过后按 Dense 的 3 次预热、5 次采样采集性能。结果写入独立 results/batch-* 目录下的逐例子目录，主核有效吞吐按 2GMNK 计算。主机检查只验证调度和索引，Batch 设备编译、正确性及性能待测。

## Group Scaled GEMM（MoE 按专家拼接）

`sizes[g]` 是主机侧给出的第 g 个专家的行数，可以为零。令 R 为所有行数之和。调用前按专家顺序排好 A 和 SFA，B 和 SFB 保留空专家的槽位。输出按相同顺序紧凑拼接，不插入填充行。路由排序、恢复原 token 顺序和 top-k 加权由调用方负责。

```python
from group_scaled_gemm import group_scaled_gemm

sizes = [274, 0, 21]
c = group_scaled_gemm(a, b, sfa, sfb, sizes)
# c[:274] 使用 b[0]，c[274:295] 使用 b[2]
```

- 当前 NPU 上的连续张量，存储偏移为零。A[R,K]、B[G,N,K] 为 E4M3FN，SFA[R,K/32]、SFB[G,N/32,K/32] 为 E8M0 反量化乘数。C[R,N] 为 BF16。G 由 sizes 长度确定，R 小于 2³¹。
- 各组共用 N 和 K，均为 256 的正整数倍，K ≤ 15360。NT、K32 缩放与 Dense 相同。每组权重和 Scale 独立。传入原始 SFB 时复用 Batch 的转换，也可传入对应的 BatchSFB 快照。
- 主机按每组 256 行切块，上传每块三个 int32 值，依次为专家编号、绝对起始行和有效行数。空组不分配任务，全空直接返回。每个任务只属于一个专家。主核按输出块轮转。接口默认最多 28 核，960 实机脚本显式传入根据设备和任务数计算的核数。
- AIV 将紧凑 SFA 转为 [K/64,R]，SFB 转为 [G,K/64,N]。Cube 只读取有效输入行，在片上执行完整的 256×256 分块，写回保持 L0C 全块步长，仅写有效行。短组会增加无效计算。

### Group 960 实机测试

```bash
python -B bench_group.py --list
python -B bench_group.py --device 0 --case SG01
python -B bench_group.py --device 0 --g 28 --bench
```

默认九组 N/K 共用一份随机路由。其他参数、输出和验收见 [RUN_960.md](RUN_960.md)。

### Group P0 回归

沿用上文 zcc 容器、工作树挂载和 CA Model 环境。从本目录运行以下命令。

```bash
python -B -m unittest test_host test_batch_host test_group_host
python -B sim_group_p0.py --list
python -B sim_group_p0.py
python -B sim_group_p0.py --seed 1214 tiles
```

各例用固定种子随机生成分组行数。逐字节核对两侧打包结果，并按专家切分输出，对照独立 CPU FP32 解量化矩阵乘转 BF16。所有输出必须有限。

| 用例 | 各组 M | N / K | 核数 | 验收标准 |
|---|---|---|---|---|
| short | 36, 16, 12 | 256 / 256 | 2 | 每组 calc_diff < 1e-5，任务数不能整除核数 |
| random | 36, 16, 12 | 256 / 1024 | 3 | 每组 calc_diff < 1e-5，完整 Scale 窗口 |
| tailA | 0, 5, 0, 58, 0 | 256 / 1280 | 1 | 仅 A Scale 变化，BF16 逐元素一致 |
| tailB | 0, 5, 0, 58, 0 | 256 / 2304 | 1 | 仅 B Scale 变化，BF16 逐元素一致 |
| tiles | 274, 0, 21 | 512 / 512 | 2 | 双侧 Scale 变化，跨 M/N 块，BF16 逐元素一致 |

主机测试另覆盖全空、负数、28 组和 50 个种子的路由。仿真覆盖原始 Scale 接口。缓存 SFB、全空返回路径、生产形状和物理设备性能未做本次仿真验证。

**Ascend950PR_9589 CA Model，seed 1214** 通过 5/5 例、12/12 个非空组。6 个随机组的最大 `calc_diff` 为 5.96e-8，合计 100 个 BF16 元素与参考不同。其余 6 组逐元素一致。两侧 Scale 全部逐字节通过。见[逐组指标和源码哈希](results/group-p0-tail-fix/audit.json)与[原始日志和脚本快照](results/group-p0-tail-fix/evidence.zip)。

### 尾块下溢排查与回归

[修复前的记录](results/group-p0-1214/audit.json)中，`tiles` 有 19,786 条 Cube 下溢日志。该用例的有效输入是小整数，Scale 为 1、2 或 4，有效点积的非零结果不会小到发生 FP32 下溢。

每核依次处理 256、18、21 行。K=512 时两个 BK 各占一个 A 的 L1 缓冲槽，下一任务复用这两个槽。原实现只更新有效行，Scale 按独立的写入计数轮换。MMAD 仍消费完整 256 行，旧的非零 A 会与无效行上的 Scale 一起参与计算。写回只取有效行，因此旧版输出校验也能通过。

现在在每个 BK 的 A 搬运任务中对 `xa[valid:256, :]` 清零。完整块跳过清零。对照两版生成的 `tiles` 指令，仅增加了带条件的 `asc_fill_l1`，没有修改输入、Scale、MMAD 或写回范围。仿真脚本在进程退出后检查完整 `direct.log`，若有 `setUnderflowReg` 或 `instr data underflow` 则用例失败，不生成 `passed`。

修复后同配置复跑五例，Cube 下溢告警全部为 0，12 组误差指标与历史记录逐项一致。证据包中的 `tiles/device_kernel.diff` 保存了生成指令差异。仿真器仍报告无法打开 PMU 目录 `./log_ca/`，本轮只验功能。
