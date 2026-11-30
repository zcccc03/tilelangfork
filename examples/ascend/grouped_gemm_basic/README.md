# Ascend 950 基础 Group GEMM：v006

当前候选 **group3-v006**：L1 M/N/K=256/256/128，L0=128/128/128，28核，L1与L0A/B双版本，四个FP32 C子块单版本。每份L0B服务两个M128消费者；A在两个N128子块间于L1复用。默认逐轮旋转任务以平衡完整块与尾块，保留linear同分块控制。

固定五case、K=N=8192、FP16输入输出/FP32累加、packed输入、静态组长、原参考/容差均不变。v006已由用户B机完成五case精度与计时：[v006实测/MFU及知识库分析](V006_FEEDBACK_ANALYSIS.md)。F02/F04/F05更快，F01/F03退化；[v005记录](V005_FEEDBACK_ANALYSIS.md)保留。详见[规格表](IMPLEMENTATION_SPEC.md)、[v006实现/验证/调度与风险](V006_IMPLEMENTATION.md)、[硬件记录](HARDWARE_950PR_9579.md)。

六份运行Python须一起部署：grouped_gemm.py、run.py、tile_plan.py、check_l0b.py、collect_profile.py、benchmark_metrics.py。三个test_*.py为CPU测试。每次输出目录必须全新。

## B机验证与计时

从仓库根目录运行；--bench在所有所选case精度通过之后才计时，默认warmup5/repeat30/inner-repeat10，可显式调整（warmup可为0）：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --list-cases
python3 examples/ascend/grouped_gemm_basic/run.py --case all --cores 28 --bench --task-order balanced --output group3-results/v006-bench
```

控制台直接显示`median=... us; effective=... TFLOPS; MFU=...%`，result.json逐case同步保存原始样本、median/mean及有效TFLOPS/MFU、核数/峰值来源、源码/配置身份和完整panel_schedule。有效F=2×ΣM×K×N，TFLOPS=F/(latency_ms×10^9)，MFU%=TFLOPS/378×100。378为已匹配Ascend950PR_9579整28核FP16 Cube标称峰值，不按launch缩小，不作频率修正；未知身份输出TFLOPS与MFU=N/A/null，不截断>100%。

计时排除编译/分配/参考，事件均摊可能含host提交间隙。参考逐组FP32 matmul关闭HF32再转FP16，rtol=atol=0.01，C预填NaN；所有精度先完成，不改容差迎合候选。跨轮数值变化只作描述，正式比较用同批AB/BA。

## 同分块调度控制与上板流水

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F04 --cores 28 --bench --task-order linear --output group3-results/v006-f04-linear-bench
python3 examples/ascend/grouped_gemm_basic/run.py --case F04 --cores 28 --profile device --task-order balanced --kernel-name main_kernel --output group3-results/v006-f04-profile-device
```

上板使用`msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel --launch-count=1 --replay-mode=kernel --warm-up=0`，另起单case worker；--task-order/cores/stages/slots/seed/device均传给worker，不运行bench。工具帮助若缺必需指标则报错保留数据，不静默减指标。可显式--profiler-command msopprof。

诊断控制--l0-slots 1和--stages 1保留，仍是同一v006大面板，不等于历史v005。--profile与--bench互斥；profiling重放时延不能填正式事件性能。可生成命令计划而不运行任何工具/设备：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F04 --profile device --profile-plan-only --output group3-results/v006-plan-device
python3 examples/ascend/grouped_gemm_basic/run.py --case F01 --profile simulator --profile-plan-only --soc-version Ascend950PR_9579 --output group3-results/v006-plan-simulator
```

仿真开关仍使用独立指标PipeUtilization,ResourceConflictRatio及dump=true/SoC/timeout，非上板五指标，本轮未实际执行。profile输出根保存collection.json、工具版本/帮助；profiles/device/F04（或simulator/F01）保存command.json、profiler.log、tool/全部CSV/bin/trace及validation/result.json/kernel/cache。文件有SHA256清单；成功保存只标pending_review，退出0或文件存在不证明指标/28核trace覆盖。既有PipeTimeline仅6核，PMU28核，需单独核对。

回传整个benchmark与profile目录，保留CSV/profiler.log和binary文件；Git已保护bin/aibin/o及dump/timeline.bin.*。v005 F02历史原始timeline少4B未恢复，不重写清单掩盖损坏。

## 离线检查与未测边界

24项CPU、Ruff9文件、五case Ascend C/IR与L0容量/地址/padding/四C K覆盖/B槽释放检查通过；F04 linear、F02单槽/单stage另行lower通过。实际L1最多256KiB、L0A/B各64KiB、L0C最多256KiB，详V006_OFFLINE_CHECK.json。CPU测试：

```bash
python3 -m unittest discover -s examples/ascend/grouped_gemm_basic -p 'test_*.py'
```

A旧编译器F02/F05仍有MTE2↔MTE1 reverse-order loose警告；最终flag合法不证明无竞争/死锁。F01/F03仅32个大面板任务，28核存在尾波，小case可能退化，必须重验五case。静态逻辑流量/负载下降均不是实测收益。所有上板和仿真由用户自行执行。

## 017最新回传分析

v006数学内核已通过五case精度，事件中位μs90.330/334.377/86.292/533.809/446.761，标称MFU25.16/47.57/25.92/66.52/42.20%。本轮只更新文档/分析，不修改运行代码。63原始hash匹配，但三采集均有InstrProf丢包，PMU28核与6核partial trace分列。小case退化和任务张数尾波需后续独立候选解决，知识库建议见反馈报告。前文016的“未验证/未上板”按历史离线交付状态理解，新反馈不伪写成agent自行上板。
