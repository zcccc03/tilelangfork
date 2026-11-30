# v005 实测反馈、MFU 与下一轮计划

核对日期：2026-11-30。源码候选`group3-v005`，源码提交8718b41cea97436c08c742960648d3fa6498c266，结果固定提交[4baa9798](https://github.com/zcccc03/tilelangfork/commit/4baa9798b8b3872be44640cf2afdc493da722492)。计时输入`group3-results/v005-bench/result.json`，采集输入`V005f02-profile-device`、`V005f04-profile-device`、`V005f05-profile-device`。完整重算数据见performance-v005.json；本地014保存分析程序、精确schema解码JSON及原始哈希审计。

## 规格与计时性能

五case均K=N=8192，FP16输入/输出、FP32累加与独立FP32参考再转FP16；packed输入、静态组长度、28核、BM/BN/L0K=128/128/128、L1K=256、双L0槽、stages2。源码五文件与回传哈希一致，五case编译/执行/L0B检查/精度通过，逐行容差外元素为0。每case30样本，共150，均有限且为正；中位/均值从样本重算一致。

| Case | 每组 M | v004 μs | v005 μs | 有效 TFLOPS | 标称 MFU | 耗时下降 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| F01 | [64] | 87.018 | 76.939 | 111.65 | 29.54% | 11.58% |
| F02 | [64, 128, 256] | 586.383 | 352.924 | 170.38 | 45.07% | 39.81% |
| F03 | [63] | 90.529 | 77.440 | 109.19 | 28.89% | 14.46% |
| F04 | [100, 200, 300, 400] | 1390.343 | 657.790 | 204.04 | 53.98% | 52.69% |
| F05 | [63, 77, 111, 280] | 819.338 | 465.030 | 153.26 | 40.54% | 43.24% |

F_useful=2×ΣM_g×K×N，FMA计2；有效TFLOPS=F_useful/(median_ms×10^9)，MFU%=有效TFLOPS/378×100。分母为整芯片28核Ascend950PR_9579的FP16 Cube白皮书标称378 TFLOPS，依据HARDWARE_950PR_9579.md。排除M padding，不乘核数/双槽，不用Cube活跃时间作分母，不按launch核数缩小峰值；不作频率修正，也不截断超过100%的值。

时间为NPU Event包围inner-repeat10批次后均摊，warmup5、repeat30、seed2026；排除编译/参考/分配，可能含host提交间隙。与v004协议相同但不是同批AB/BA，下降百分比仅跨轮描述；v005合并三机制，不能逐项归因。F04范围655.780–768.077 μs，均值671.096 μs，有一个较慢样本，保留全部原始数据，不删点。

B环境torch2.10.0+cpu / torch_npu2.10.0 / TileLang0.1.16+git9e9acb73，device_name和探针均确认9579/28核。采集频率cur/rated均1650 MHz；不能代表整个benchmark的连续频率。B CANN/驱动确切版本仍未附。

## 上板采集与瓶颈

msprof op实际msopprof26.2.0，commit922e6372df0590231e75fa6ee9104543d4204da7；指定完整Default,PipeTimeline,Occupancy,Roofline,Memory及main_kernel。28核PMU、6核PipeTimeline；采集worker源码/配置/生成核哈希与bench相同，独立worker精度通过。Task Duration是诊断重放数据，与上表事件中位时间分开。

| Case | 独立 Task μs | Cube 活跃率中位 | MTE1 中位 | MTE2 中位 | L2 读加权命中 | 工具判断 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| F02 | 351.423 | 48.29% | 37.59% | 99.51% | 58.87% | latency bound:memory caused |
| F04 | 656.336 | 62.10% | 53.68% | 98.91% | 73.21% | memory bound |
| F05 | 462.950 | 43.66% | 41.24% | 99.02% | 58.85% | latency bound:memory caused |

三组MTE2仍约99%活跃；F02/F05工具判断memory-caused latency，F04转为memory bound。F02/F04 L2加权读命中从v004约43.49/44.19%提高到58.87/73.21%，Cube活跃率提高；这是组合方案后观察，不能单独归功于任务顺序。F04工具GM roof ratio=97.42%、MTE2 ratio=81.84%，提示更接近工具的主存模型屋顶；F02/F05 GM ratio为NA，MTE2 ratio=64.36/66.11%。这些是工具自身执行量/带宽模型，未完成独立主存流量计数/单位对账，不宣布实测HBM BWU。F04/F05执行量包含M16对齐冗余，工具吞吐不能直接用作有效MFU。

## 数据完整性边界

三次采集清单共63文件：62项字节数与SHA256全部匹配。唯一不匹配为F02 `dump/timeline.bin.0`：记录12582960 B，当前Git/文件为12582956 B。原始内容不据猜测恢复；RAW_MANIFEST.json保留期望和实际哈希。F02的8张CSV、DeviceProf1–6、visualize_data.bin、trace.json以及F04/F05全部文件通过审计，所以可做上述PMU与已导出trace分析，不能称全部原始采集完好或从损坏timeline重新解码。

`*.bin`不覆盖`timeline.bin.0`，已为`group3-results/**/dump/timeline.bin.*`补binary属性以保护后续回传。当前损坏文件不改写；B仍保存原文件时，可在拉取新属性后强制重新stage原timeline并推送以补齐。属性本身不恢复已经损坏的Git blob。历史原提交保留。

合入4baa9798前，本地未跟踪deepgemm同名py阻挡合入，先保留双份：原目录`.py.pre-v005-local-backup`和014/user-local-bench_bf16_m_grouped.py，SHA256均5574b8c687179750fe018d37e5f048591c6c09a3b5a04d49795a8b5b35d1068c。其余未跟踪md/artifacts保留，无关deepgemm结果本轮不混入FP16比较。

## 下一轮计划（尚未修改内核）

优先实验`two-m-tiles-share-b-panel`：同一group/N任务由一个核处理相邻两个M128块；L1的B K256面板只搬一次，拆两次L0 K128，在每片上依次服务两个M块及各自累加器。保持L0 MAD形状M128/N128/K128、现有双L0槽、packed外部布局、原K累加顺序，不引入host预转置或额外kernel。F01/F03单M块及奇数尾panel保留安全路径。

| 项目 | v005 | 下一实验的上限预算/模型 |
| --- | --- | --- |
| L1同时存活 | 五case最多256 KiB | 两M块A与共用B，两版本：2×(256×256×2 + 256×128×2)=384 KiB ≤512 KiB |
| L0A | 两槽64 KiB | 保持128×128 FP16双槽，总64 KiB |
| L0B | 两槽64 KiB | 保持128×128 FP16双槽，总64 KiB；一个K片被两M消费后才能释放 |
| L0C | 64 KiB | 两个独立128×128 FP32累加器，共128 KiB ≤256 KiB |
| F02 B逻辑读 | 4×128 MiB | 3×128 MiB，减少25% |
| F04 B逻辑读 | 10×128 MiB | 6×128 MiB，减少40% |
| F05 B逻辑读 | 6×128 MiB | 5×128 MiB，减少16.67% |

这里A逻辑读不减少，整个GM→L1有效载荷下降只有F02/F04/F05约13.33/22.46/9.85%；B字节下降不等于实际HBM字节下降或耗时加速。BM不直接扩至256，避免改变L0A双槽容量与MAD形状；L1逻辑面板跨两个独立M128。

主要风险：L0B必须等两个消费者结束才能覆写，L0A槽时钟与L0B不同；两个C累加器的清零、尾M compact pitch、L1生存期、全部物理分配/flag需逐项复查。不能仅把现有内层循环套两次。先静态检查生成C/IR与L1/L0上界；用户B机全五case精度后，配对测v005/新候选，并独立采F02/F04/F05。验收关注有效MFU、真实GM→L1读量、MTE2活跃时间和Cube空泡，而非单个活跃率；精度失败、容量越界或显著性能退化则不晋升。

第二优先是在上述收益验证后调整group/N面板的core分配与L2复用距离，特别F02/F05约59%命中；每次一个机制。搬运粒度L1K256已在v005实现，继续扩大K粒度优先级较低：两M面板下K512双版本会需768 KiB L1，超过512 KiB，不能直接叠加。

本轮只完成计划与MFU报告接入，未实现此数学内核优化，未运行设备或仿真。
