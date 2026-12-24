# 1214 Dense A8W8 · Ascend 950PR 28 Cube

首版候选。已在无 NPU 主机验证分核、容量估算、成对打包与抽样点积。尚未进行 Ascend 编译、设备精度或测速。旧版报告与上游基线没有修改。

## 设备运行

在已授权、空闲的 950PR 上加载 CANN 环境，使用带 torch_npu、E8M0 和 torch_npu.profiler 的 PyTorch 环境。TileLang Ascend 参考提交 a7192ebc8c84e4f1daecd41bf9b805a66199a910，需已构建 tilelang_deepgemm_heuristics，源码 examples 目录必须可导入。DeepGEMM-Ascend 参考提交 fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7，需已安装含 _C 的 deep_gemm。将本目录放到设备主机，进入该目录。TL_ROOT 指向实际 TileLang 源码根目录。

```bash
export TL_ROOT=/path/to/tilelang
export PYTHONPATH="$TL_ROOT:$TL_ROOT/build:$PYTHONPATH"
npu-smi info
python -B test_host.py -v
python -B verify.py --all --list
python -B verify.py --device 0 --impl candidate tile deep
python -B benchmark.py --device 0
```

默认仅 SG01 M128。先核对 env.json 的设备、实际库路径与版本，查看各 result.json 和 profiler 任务名称、Block Dim。仅在独占或获得相同配额时比较。首次 JIT 不计入稳态。通过后运行全量，输出目录每轮自动创建，保留原始文件。

```bash
python -B verify.py --device 0 --all --impl candidate tile deep
python -B benchmark.py --device 0 --all
python -B summarize.py results/bench-实际运行编号
```

只测目标用 --impl candidate。单变量对照 --impl candidate stream 禁用后者的 A 常驻，其他设置相同。--all 将冒烟排在第一位且不重复，冒烟失败的实现不继续后续用例。独立用例错误保留 traceback，任何失败均使进程非零退出。出现设备异常或资源冲突时停止该轮。全量 profiler 会生成大量目录，需预留磁盘空间。最大输出 512 MiB，CPU 参考每次只解量化 1024 个权重行，建议保留数 GiB 主机和设备可用内存，另计编译和 profiler 消耗。

## 接口

```python
from scaled_gemm import scaled_gemm, prepare_sfb
c = scaled_gemm(a, b, sfa, sfb)
packed = prepare_sfb(sfb)  # 静态权重加载时执行一次
scaled_gemm(a, b, sfa, packed, out=c)
```

输入须在当前 NPU，连续、零存储偏移，且输出不与输入重叠。A[M,K]、B[N,K] 为 torch.float8_e4m3fn，SFA[M,K/32]、SFB[N/32,K/32] 为 torch.float8_e8m0fnu 正有限反量化乘数。M 可变，N、K 限 sg_plan.SHAPES 的八对值。计算 NT，无 bias、无旧 C、alpha=1。M=0 返回空输出。缓存为显式快照，权重 scale 改变时重新调用 prepare_sfb。跨流使用需调用者同步。

## 数据流和取舍

- 每两个相邻 K32 的 E8M0 字节直接 view 为 int16，低字节在前。复用 TileLang transform_sf 向量核做转置和 SFB 32 行广播。实际 GM 为 [K/64,M]、[K/64,N]。M=1 的 SFA 只变更视图。SFB 原始 NK/1024 字节，展开后 NK/32 字节，是权重字节数的 3.125%。SG08 从 150 KiB 增至 4.6875 MiB。缓存省掉重复展开和写回，主核仍读取展开布局。
- sg_kernel.py 使用独立 TileLang Cube 计算路径。每个核按 grid 步长取输出块，BM 16–128，BN 32–128，BK 256，K 静态整除。M 尾块仅写有效行。每个 tile 一次加载整段 Scale 到 L1，两个 K128 的 L0 操作分别消费两对指数。T.gemm_blockscaled 每 32 项应用一次乘数，L0C 保持 FP32，末尾直接写 BF16。无分段 GM 部分和，无 split-K。
- A/B 流式搬运用 3 级 L1、2 级 L0。M≤32 且单个核可复用 A、容量允许时将整行 A 和 SFA 提前加载，跨 N 块复用。在 28 Cube 的 112 组中有 42 组命中。L1 数据及 scale 环形缓冲的保守估算峰值 432 KiB，不含编译器额外开销。SG05 单 M 块时只有 16 个 N 块。实际流水、寄存器和核数以生成代码及 profiler 为准。
- tile 基线调用原版 fp8_gemm_nt，deep 基线调用 fp8_fp4_gemm_nt。csrc/apis/gemm.hpp 的 dispatch_fp8_fp4_gemm 对双 E4M3 分派 launch_fp8_gemm。full 使用 (1,32,32)，预展开后 cached/main 使用等价物理 (1,1,32)。两基线均保留各自布局转换及原调度。未接可选 ops-nn。

## 验收口径

每例固定 CPU 随机源，A/B 取 -4 到 4 的整数，scale 为 0.5、1、2，行和 K 分组均变化。CPU 独立解量化后做 FP32 matmul 再转 BF16。所有项以 1/4 为单位，最坏绝对部分和小于 2^24 个单位，因此对此输入要求逐元素相等。记录不一致数、非有限值、最大绝对误差、相对 L2。该测试不代表已覆盖 FP8 极值或真实激活分布。

full、cached 和 main 复用同一输出分配，分别验算。full 包括输入布局转换，cached 只预排 B，main 两侧均预排。sfa、sfb 是独立转换。每项预热 3 次、采样 5 次，samples_us 为设备事件区间，包含提交间隙。原始 profiler 的 kernel_details 和 tasks.json 用于逐核时间、名称和网格核对。主核采样必须恰好 5 个任务。转换分项不可再加到 full。summarize.py 按同一运行中通过验算且有计时的配对计算中位数比和有效吞吐。报告收益前核对主核名称、启动数、版本、配额和任务重叠。
