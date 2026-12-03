# Ascend 950 Group GEMM：v010 BF16

当前七个 case 已切换 **BF16 输入/权重/输出、FP32 累加**，候选 `group3-v010-bf16`。48 项 CPU 和 11 个配置离线 C/IR 检查通过；BF16 上板精度/耗时/MFU 待用户验证。完整规格及迁移检查见 [BF16_MIGRATION.md](BF16_MIGRATION.md)。分块与调度不变，route-policy 控制也全部使用 BF16。

以下 v008/v009 测量与流水图均为迁移前 **FP16 历史结果**，不能作为 BF16 实测。

最新v009已收到用户结果：六case精度通过；F02为305.439μs/MFU52.080%，本批尚未优于v008双槽。后续每轮所有含trace的case均独立出可缩放HTML和PNG，按版本/case/capture保留历史，回复逐项给链接，然后继续分析优化。规则见[WORKFLOW.md](WORKFLOW.md)。

| Case | 独立可缩放 HTML | PNG 总览 |
| --- | --- | --- |
| F02 | [HTML](analysis/v009/F02/capture-23eee2d6f61c/pipeline.html) | [PNG](analysis/v009/F02/capture-23eee2d6f61c/overview.png) |
| F04 | [HTML](analysis/v009/F04/capture-123e74c60d8f/pipeline.html) | [PNG](analysis/v009/F04/capture-123e74c60d8f/overview.png) |
| F05 | [HTML](analysis/v009/F05/capture-1ae3685edb41/pipeline.html) | [PNG](analysis/v009/F05/capture-1ae3685edb41/overview.png) |

[v009历史索引](analysis/v009/index.md) · [v008历史索引](analysis/v008/index.md) · [最新分析](V009_FEEDBACK_ANALYSIS.md)

v008六case精度通过，F02事件302.441μs/MFU52.596%，跨轮较v007耗时降9.67%。已从原始trace导出流水图。v009只试验F02三槽L1预取，其余五case生成C不变。当前六case设备精度已通过，三槽收益需同批对照；本轮新增离线出图工具，42CPU/Ruff11通过，六数学Python未修改。

| Case | G | 每组 M | K | N有效 | L1 M/N/K | L1版本/物理KiB | L0 M/N/K | 任务数 |
| --- | ---: | --- | ---: | ---: | --- | --- | --- | ---: |
| F01 | 1 | [64] | 8192 | 8192 | 128/128/256 | 2 / 192 | 128/128/128 | 64 |
| F02 | 3 | [64,128,256] | 8192 | 8192 | ≤256/256/128；尾N128 | 3 / 384 | 128/128/128 | 108 |
| F03 | 1 | [63] | 8192 | 8192 | 128/128/256 | 2 / 192 | 128/128/128 | 64 |
| F04 | 4 | [100,200,300,400] | 8192 | 8192 | 256/256/128 | 2 / 256 | 128/128/128 | 192 |
| F05 | 4 | [63,77,111,280] | 8192 | 8192 | 256/256/128 | 2 / 256 | 128/128/128 | 160 |
| F06 | 2 | [256,256] | 256 | 4 | 16/16/256（N16物理） | 1 / 16 | 16/16/128 | 32 |
| F07 | 32 | [128] × 32 | 7168 | 4096 | 128/256/128 | 2 / 192 | 128/128/128 | 512 |

当前七case均BF16输入输出/FP32累加及独立参考、trans_b=False、packed连续。F06外部A[512,256]/B[2,256,4]/C[512,4]，片上N16补零不计有效FLOPs，无GM工作区。HF32关闭/NaN哨兵/容差1e-2/seed/所有精度先计时不变，六运行Python一起pull，无新增依赖。

## 运行

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --list-cases
python3 examples/ascend/grouped_gemm_basic/run.py --case all --cores 28 --bench --output group3-results/v010-bf16-bench
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy v008 --output group3-results/v010-bf16-f02-v008-bench
```

auto仅F02三L1版本/K预算3，v008为双槽父路线同源码对照，v007保留无尾拆分，panel256保留旧宽N强制控制；F06不变。--stages1是K串行诊断，正常--stages2的F02内部M/N预算2、K caller实际3，版本/预算均存实际配置；小核数无尾拆分时记录实际2版本。--l0-slots1/--task-order linear诊断保留。

默认warmup5/repeat30/inner-repeat10，目录必须全新；事件不含编译/分配/参考，可能含提交间隙。完整事件/原始样本/median-mean TFLOPS/MFU继续打印保存，F=2ΣMKN，TFLOPS=F/(latency_ms×10^9)，MFU%=TFLOPS/378×100。378为9579整28核BF16 Cube标称峰值，不按launch缩小，未知SKU不给猜测值。F06仅计有效N4、完整MIX时间。配对AB/BA命令与物理容量/同步风险见[V009_IMPLEMENTATION.md](V009_IMPLEMENTATION.md)。

## 已测v008与流水（历史FP16）

| Case | 每组 M | K | N | v008事件中位 μs | 有效 TFLOPS | 标称 MFU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| F01 | [64] | 8192 | 8192 | 75.984150 | 113.049 | 29.9072% |
| F02 | [64, 128, 256] | 8192 | 8192 | 302.441061 | 198.814 | 52.5963% |
| F03 | [63] | 8192 | 8192 | 75.855902 | 111.471 | 29.4896% |
| F04 | [100, 200, 300, 400] | 8192 | 8192 | 534.922481 | 250.911 | 66.3785% |
| F05 | [63, 77, 111, 280] | 8192 | 8192 | 443.663406 | 160.639 | 42.4971% |
| F06 | [256, 256] | 256 | 4 | 6.878450 | 0.152 | 0.0403% |

来源26a08acf。F02三槽v009尚未测；F06本次较v007慢16.52%，生成C相同，需同批复测而非归因F02。PMU28核与trace6核分开重放，F02未见loss日志，F04/F05有丢包，不估算精确可回收空泡。

[F02可缩放HTML](analysis/v008/F02-pipeline.html) · [F02图](analysis/v008/F02-pipeline.png) · [F04图](analysis/v008/F04-pipeline.png) · [F05图](analysis/v008/F05-pipeline.png) · [详细分析](V008_TRACE_ANALYSIS.md)

## 独立采集和检查

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --profile device --profile-plan-only --output group3-results/v010-bf16-f02-plan
python3 -m unittest discover -s examples/ascend/grouped_gemm_basic -p 'test_*.py'
```

去掉--profile-plan-only才真实调用工具。msprof op完整--aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel保持，可--profiler-command msopprof。profile/bench互斥；父子源码/shape/route/实际槽数/task_schedule核对，失败保留数据，文件保存标pending_review。仿真独立指标/SoC/dump/timeout开关保留，仅用户执行；本机未上板或仿真。输出目录/日志/raw/validation/cache规则不变。

三槽会触发flag高水位11，实际RewriteFlagToBuf使用GET/RLS，最终flag0..7、buf0..5。离线地址和计数不证明异步正确性。[完整规格](IMPLEMENTATION_SPEC.md)与历史报告保留；回传全部result.json/生成物和所需采集目录后继续记录。


## 新增F07（待B机验证）

32个专家，各M128，K7168/N4096；A[4096,7168]、B[32,7168,4096]、C[4096,4096]。使用共享计算体uniform128-f07，按task计算组号，避免32组静态分支编译膨胀；原六case的设备验证记录只对应原六项。--case all覆盖七项；单测命令：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F07 --cores 28 --bench --output group3-results/v009-f07-bench
```


F07编译停滞修复已完成A离线检查，默认C/IR生成约1.09秒，B机仍需重新验证；见[F07_COMPILE_FIX.md](F07_COMPILE_FIX.md)。


## 官方实现参考与迁移评估

[aclnnGroupedMatmulV5 源码解读](ACLNN_GROUPED_MATMUL_V5_REVIEW.md)：固定ops-transformer 6a038b4f，对照本地68c05088七case，优先建议F07 L1 K256单实验；本轮只评估，未改数学内核或执行设备。
