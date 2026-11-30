# Ascend 950 基础 Group GEMM：v008

v007用户回传六case精度通过，新增F06为5.903μs；完整逐case性能/MFU见下表。当前v008只优化F02尾波粒度，其他五case生成C与v007一致；36CPU、Ruff9、六case离线和四控制通过，新版设备精度/性能由用户B机验证，本机未上板或仿真。

| Case | G | 每组 M | K | N有效 | L1 M/N/K（逻辑消费范围） | L0 M/N/K | 28核任务数 |
| --- | ---: | --- | ---: | ---: | --- | --- | ---: |
| F01 | 1 | [64] | 8192 | 8192 | 128/128/256 | 128/128/128 | 64 |
| F02 | 3 | [64,128,256] | 8192 | 8192 | 前84张≤256/256/128；尾24张256/128/128 | 128/128/128 | 108 |
| F03 | 1 | [63] | 8192 | 8192 | 128/128/256 | 128/128/128 | 64 |
| F04 | 4 | [100,200,300,400] | 8192 | 8192 | 256/256/128 | 128/128/128 | 192 |
| F05 | 4 | [63,77,111,280] | 8192 | 8192 | 256/256/128 | 128/128/128 | 160 |
| F06 | 2 | [256,256] | 256 | 4 | 16/16/256（物理N16） | 16/16/128 | 32 |

六case均FP16输入/输出、FP32累加与参考、trans_b=False、packed连续布局。F06外部A[512,256]/B[2,256,4]/C[512,4]，片上N16 padding不计有效FLOPs，单MIX写回无GM工作区。

## B机执行

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --list-cases
python3 examples/ascend/grouped_gemm_basic/run.py --case all --cores 28 --bench --output group3-results/v008-bench
```

所有所选精度完成后才计时；FP32逐组参考关闭HF32后转FP16，rtol=atol=0.01、NaN哨兵、原seed不变。默认warmup5/repeat30/inner-repeat10，可显式调整；事件不包含编译/分配/参考。输出有效TFLOPS/MFU及全部样本，F=2ΣMKN，TFLOPS=F/(median_ms×10^9)，MFU%=TFLOPS/378×100；378为9579整28核FP16 Cube标称峰值，不按launch缩小，无实际频率修正，未知SKU不给猜测值。

六Python共同部署：grouped_gemm/run/tile_plan/check_l0b/collect_profile/benchmark_metrics，无新依赖。目录必须全新。仅F02 auto尾拆分；--route-policy v007恢复父版全case路线，可做同批AB/BA；--route-policy panel256仍强制宽N走旧v006，F06不变。--task-order balanced/linear、--l0-slots1/--stages1保留诊断意义。详细配对命令和容量说明见[V008_IMPLEMENTATION.md](V008_IMPLEMENTATION.md)。

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy v007 --output group3-results/v008-f02-v007-bench
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --profile device --profile-plan-only --output group3-results/v008-f02-plan
```

去掉--profile-plan-only才真实采集。完整msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel保持，可--profiler-command msopprof。profile与bench互斥，父子源码/配置/shape/route/实际task_schedule核对，计划包含宽窄N任务。原始目录/日志/源码/缓存规则不变；仿真开关保持独立指标/SoC/dump/timeout，仅由用户执行。保存文件标pending_review，必须核对目标/PMU/指令覆盖和hash，不能把重放Task时长当事件性能。

## 已测父版本v007

| Case | 每组 M | K | N | 事件中位 μs | 有效 TFLOPS | 标称 MFU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| F01 | [64] | 8192 | 8192 | 77.025750 | 111.520 | 29.503% |
| F02 | [64, 128, 256] | 8192 | 8192 | 334.814143 | 179.591 | 47.511% |
| F03 | [63] | 8192 | 8192 | 77.339751 | 109.332 | 28.924% |
| F04 | [100, 200, 300, 400] | 8192 | 8192 | 533.540750 | 251.560 | 66.550% |
| F05 | [63, 77, 111, 280] | 8192 | 8192 | 446.173000 | 159.735 | 42.258% |
| F06 | [256, 256] | 256 | 4 | 5.903000 | 0.178 | 0.047% |

来源c5d95a69，当前v008尚无实测数据。v007三profile的63raw hash全匹配，PMU28核、trace6核；F02/F04有明确data loss，F05本次未见该警告，仍不构成全核完整时序。详[V007_FEEDBACK_ANALYSIS.md](V007_FEEDBACK_ANALYSIS.md)。

```bash
python3 -m unittest discover -s examples/ascend/grouped_gemm_basic -p 'test_*.py'
```

静态地址/资源检查不替代设备精度或异步正确性。请回传六case result.json/生成物与所选profile目录。后续记录新耗时/MFU和优化结论；[完整规格](IMPLEMENTATION_SPEC.md)、历史v005/v006/v007证据保留。
