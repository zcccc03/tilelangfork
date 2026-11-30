# Ascend 950 基础 Group GEMM：v005 + MFU输出

当前交付 **group3-v005-mfu**，仅为已实测数学内核group3-v005增加计时指标报告。v005按用户选择合并三项优化：

1. M块64→128，减少同组B随M块重复搬入L1。
2. 任务顺序group→N面板→M块，让消费同一B面板的M任务相邻，尝试改善L2复用。
3. L1一次搬入K256，拆成两次L0 K128计算，外层K搬入32轮、内层计算64个K128片。

v005已由用户在B机完成五case精度与事件计时：[性能/MFU与访存分析](V005_FEEDBACK_ANALYSIS.md)。本轮仅修改报告并做CPU验证，未新上板/仿真。三项组合同时改变，跨轮整体变化不能单独归因某一项。

固定五case、K=N=8192、28核、packed A/C与B[G,K,N]、FP16输入输出/FP32累加、原参考/容差不变。L0 M/N/K=128/128/128，L1 K256；完整/尾块静态M和compact pitch仍分开，padding每个L1 K轮初始化。L0A/B双槽，各64KiB；L0C64KiB；A离线L1占192～256KiB，容量512KiB。详情见[规格](IMPLEMENTATION_SPEC.md)及[V005实现与检查](V005_IMPLEMENTATION.md)。

部署六份运行Python：grouped_gemm.py、run.py、tile_plan.py、check_l0b.py、collect_profile.py、benchmark_metrics.py。三个test_*.py为纯CPU测试。--l0-slots1、--stages1仅是同源码诊断控制，仍保留三项新机制，不等于历史v004。

## 用户B机运行

从仓库根目录运行；每次使用全新输出目录，已有目录会拒绝覆盖。

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --list-cases
python3 examples/ascend/grouped_gemm_basic/run.py --cores 28 --output group3-results/v005-mfu-check-001
python3 examples/ascend/grouped_gemm_basic/run.py --cores 28 --bench --warmup 5 --repeat 30 --inner-repeat 10 --output group3-results/v005-mfu-bench-001
```

所有所选case精度通过后才计时。参考逐组FP32 matmul关闭HF32再转FP16，rtol=atol=0.01，输出先填NaN。原始输入形状和seed不变。JSON分开记录编译、L0B范围、设备执行和精度，并保存六源码hash、静态M分段、group任务计划、实际核数和完整kernel配置。

事件耗时为每批10次调用平均，取30样本中位数，可能含host提交间隙；编译/分配/参考排除。可按需要指定warmup，包括0。正式父子比较应在同工具链/设备/频率与同批AB/BA下进行；v005实测见反馈报告，本轮报告修订没有新的设备测量。

## 上板详细流水

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --profile device --case F02 --cores 28 --kernel-name main_kernel --output group3-results/v005-profile-f02
python3 examples/ascend/grouped_gemm_basic/run.py --profile device --case F04 --cores 28 --kernel-name main_kernel --output group3-results/v005-profile-f04
```

外层命令保留`msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel --launch-count=1 --replay-mode=kernel --warm-up=0`。每case独立子进程，只调用一次目标而不跑benchmark；初始化与参考仍有辅助算子，依赖真实kernel名过滤。--case all会分别采五项；launch-count是最大匹配数，不是PMU重放次数。

工具帮助/版本在运行端检查，缺必需指标时保留错误并停止，不删减指标。B机父版已用msopprof26.2支持完整组合；仍以本次运行版本为准。可显式--profiler-command msopprof选择别名入口。

## 仿真或只生成计划

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --profile simulator --case F01 --kernel-name main_kernel --soc-version Ascend950PR_9579 --sim-timeout 60 --output group3-results/v005-simulator
python3 examples/ascend/grouped_gemm_basic/run.py --profile device --profile-plan-only --case F02 --output group3-results/v005-plan-device
```

仿真使用`msprof op simulator --aic-metrics=PipeUtilization,ResourceConflictRatio --soc-version=Ascend950PR_9579 --dump=true`，不传上板五指标。需要匹配模型/runtime/编译环境，开关交付不代表已验证仿真；完整case可能很慢，timeout单位分钟。计划模式只写命令/JSON，不调用工具、Torch、NPU或仿真。--profile与--bench互斥。

## 统一输出与回传

```text
RUN/
  collection.json
  profiler-help.txt
  profiler-version.txt
  profiles/device/F02/             # 或simulator/F01
    command.json
    profiler.log
    tool/                         # 原始CSV/bin/trace全部保留
    validation/result.json
    validation/F02-kernel.txt
    validation/cache/
```

文件有SHA256清单；失败保留退出码、traceback和部分数据，成功生成文件只标pending_review。目标命中、指标覆盖、全核流水、Insight/GET-RLS增强不由文件存在自动证明。既有v004采集PMU覆盖28核、PipeTimeline只覆盖6核，后续仍须核对。

回传整个RUN和普通benchmark目录。仓库已为group3-results的bin/aibin/o设置binary，并放行CSV、profiler.log及dump/aicore_binary.o，避免旧回传的换行损坏/漏传；不要重写清单来隐藏哈希变化。不要把采集重放/插桩时延或模拟周期当正式性能。

CPU测试：

```bash
python3 -m unittest discover -s examples/ascend/grouped_gemm_basic -p 'test_*.py'
```

A离线编译器9630aad8在F04/F05仍有reverse-order告警，最终flag范围/容量/pitch已检查，不能据此证明无竞争或死锁；B需重新编译并验证全部五case。本轮没有执行设备二进制编译、上板或仿真。

## 最新实测与 MFU 输出（015）

v005五case精度通过、事件计时与MFU已记录于[V005_FEEDBACK_ANALYSIS.md](V005_FEEDBACK_ANALYSIS.md)和[performance-v005.json](performance-v005.json)。前文v005“待B机验证”为013历史交付状态。当前`group3-v005-mfu`仅改报告：`kernel_candidate_id=group3-v005`，数学内核不变；报告代码22项CPU回归/Ruff通过，没有进行新的上板或仿真。

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case all --bench --cores 28 --warmup 5 --repeat 30 --inner-repeat 10 --output group3-results/v005-mfu-bench-001
```

输出示例（用已回传F02时间离线重放，非新测量）：

```text
F02: median=352.924 us; effective=170.38 TFLOPS; MFU=45.07% (nominal peak=378 TFLOPS/chip)
```

result.json在每case完成计时后原子保存`latency_ms_median/mean`和`useful_flops`、`effective_tflops_median/mean`、`mfu_percent_median/mean`、`mfu_peak_tflops`、公式/计时范围；全局`compute_peak`注明SKU、物理核数来源、标称峰值和不按launch缩放。`F=2*sum(M_g)*K*N`排除padding，`TFLOPS=F/(latency_ms*1e9)`，`MFU%=TFLOPS/378*100`。只在9579/28核身份匹配时采用已核实白皮书分母；其他身份输出有效TFLOPS，MFU为N/A/null。未探到物理核数时沿用既有用户确认28核并明确来源。不作频率修正、不截断>100%的结果，拒绝非有限/非正事件耗时。未加--bench时没有时间或MFU，profile保持独立诊断口径。

运行时新增`benchmark_metrics.py`，需与其他五个运行Python文件一起部署，父采集与worker的源码哈希包含它；建议拉取完整分支。输出必须用新目录。本轮额外补`dump/timeline.bin.*`二进制Git属性，保护后续流水回传；不会恢复已损坏的F02历史原始timeline。下一轮内核计划见反馈报告，尚未实现。
