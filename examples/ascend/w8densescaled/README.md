## 固定 M3584 多组 N/K 测试

在本目录及已配置的 950PR 28 Cube 环境执行 `python -B bench_nk.py --device 0`。脚本复用同目录的内核和验证模块，需拉取整个分支。只需候选算子环境，无需 DeepGEMM。先运行 `python -B bench_nk.py --list` 查看清单。仅测尾批用 `--cases SG02 SG04 SG07`。

每组独立进程，固定种子 1214。9 组不同 N/K 覆盖 10 个投影，Gate/Up 同形共测一次，含 DSpark。先逐字节检查两侧 Scale，完整调用、缓存 B 和预排主核分别与 CPU FP32 参考转 BF16 对照。通过后每项预热 3 次、测量 5 次。每组更新 results/nk-*/summary.csv，保留 run.log 和原始 profiler 记录。main_us 是 5 次主核硬件时长中位数，main_tflops 按 2MNK 计算，其他时间为设备事件区间。任何失败均返回非零。不要将失败行纳入性能统计。原 verify.py、benchmark.py 仍默认只测 SG01。

K=1280 和 2304 最后只加载 4 对 Scale，AIV 输入 UB 行按 16 对向上对齐，GM 保持原尺寸。其他规格沿用完整 16 对。主核固定参数不变。

# SG01 · 固定分块 A8W8 Dense Scaled GEMM

单例默认测试 Ascend 950PR 28 Cube、TP=1、M=3584、N=2304、K=5120。旧版 M128 和 M4096 的结果留在 results 中，本版尚待上机。

- A[3584,5120]、B[2304,5120] 为连续 E4M3FN，NT。SFA[3584,160]、SFB[72,160] 为 E8M0 反量化乘数。每 K32 沿 A 单行和 B 32 行共享 scale。FP32 累加，最终输出 BF16，无 bias、无旧 C。接口只接受当前 NPU 上零偏移的连续输入。
- sg_plan.py 只有固定参数。参考 [example_gemm.py](../example_gemm.py) 的 FP8 分块和两级流水。BM/BN/BK 为 256/256/256。MX 路径显式设置 MAD 为 256/256/128，L1 数据、L0A/B、Scale 均为双缓冲。保留 28 核及原轮转顺序。14×9 共 126 个输出块，前 14 核各 5 块，其余 14 核各 4 块。
- sg_scale.py 独立实现 AIV 转换。相邻指数按小端 int16 位视图成对，A 每核读 128 行、B 每核读 4 行。每个向量收集 128 个值，B 的 lane 右移 5 位选行，合并转置和广播。写 GM [80,3584] 和 [80,2304]。缓存 SFB 占 360 KiB，原始为 11.25 KiB。缓存随权重 Scale 变化重新生成。
- sg_kernel.py 在 kk=0、4、8、12、16 搬运双方 Scale。每侧一次搬 16×256 个 int16（8 KiB），转置入 L1，覆盖 4 个 BK、8 次 MAD。每次 MAD 取 2 对指数，局部偏移为 (kk%4)*4+j*2。L1 数据 256 KiB，双方 Scale 共 32 KiB。L0A 和 L0B 数据各占 64 KiB，L0C 单缓冲占 256 KiB。容量按声明计算，实际分配和流水待编译验证。

```python
from scaled_gemm import scaled_gemm, prepare_sfb
c = scaled_gemm(a, b, sfa, sfb)
cached_b = prepare_sfb(sfb)
scaled_gemm(a, b, sfa, cached_b, out=c)
```

## 验收

在本目录运行。使用已加载 CANN 的 950PR 环境，匹配仓库的 TileLang Ascend、torch_npu 及支持 E8M0 的 PyTorch。候选核不依赖两个 DeepGEMM 转换实现。对标另需构建 tilelang_deepgemm_heuristics 并安装 deep_gemm。原版 tile 和 deep 的转换只用于各自的基线。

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

--all 兼容旧命令，也只执行 SG01 M3584。主机测试核验所有 Scale 字节、分核及跨批点积。设备验证先独立核对两侧转换的每个字节，再用独立 CPU FP32 解量化 matmul 转 BF16 校验 full、cached 和 main。固定种子 1214，指数取 126–128，输入整数取 -4 到 4，因此要求精确匹配。每个计时范围预热 3 次、采样 5 次，记录设备事件微秒和 profiler 任务。sfa、sfb 为独立转换，full 已包含两项，cached 缓存 B，main 预排双方。保留失败和实际任务信息，核对硬件、启动数和原始记录后再评估收益。

## Batch Scaled GEMM

与 Dense 共用 M=3584、SG01–SG09 的 N/K、分块和独立 Scale 转换。默认 SG01 为 G=28、N=2304、K=5120。接口按输入推断正整数 G，每个 G 单独编译。每个 batch 独立执行 NT，A[G,M,K]、B[G,N,K] 为 E4M3FN，SFA[G,M,K/32]、SFB[G,N/32,K/32] 为 E8M0，C[G,M,N] 为 BF16。所有张量连续、零存储偏移。无 batch 间广播或累加。

```python
from batch_scaled_gemm import batch_scaled_gemm, prepare_batch_sfb
c = batch_scaled_gemm(a, b, sfa, sfb)
packed_b = prepare_batch_sfb(sfb)
batch_scaled_gemm(a, b, sfa, packed_b, out=c)
```

sg_batch_kernel.py 将 G 和每批的二维输出块合并调度。每个块独立初始化累加器，28 个 Cube 轮转。默认总计 3528 块，每核 126 块。两侧 Scale 各启动一次 AIV，输出连续 [G,K/64,M] 和 [G,K/64,N] 的 int16 指数对。主核一次启动覆盖所有 batch。缓存随 SFB 变化重新准备。宽投影可能占用数 GiB，尤其 SG08，运行前检查可用内存。

```bash
python -B test_batch_host.py -v
python -B bench_batch.py --device 0
python -B bench_batch.py --device 0 --bench
python -B bench_batch.py --device 0 --case SG02 --g 3 --bench
```

逐批使用 seed+g（g 从 0 起），完成两侧 Scale 字节校验和 CPU FP32 参考对照。缓存和预排结果与已验证输出逐元素比较。--bench 在通过后按 Dense 的 3 次预热、5 次采样采集性能。结果写入独立 results/batch-* 目录，主核有效吞吐按 2GMNK 计算。主机检查只验证调度和索引，Batch 设备编译、正确性及性能待测。
