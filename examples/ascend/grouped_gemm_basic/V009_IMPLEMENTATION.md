# Group3 v009：F02 L1三槽预取实验

日期2026-11-30。父源码fc59ca00，用户结果26a08acf，021分析基于已有trace.json/PMU。用户要求更新数据、先查看流水图并继续迭代，本轮仅实现P2供数提前量，不运行NPU或仿真；结果见V008_TRACE_ANALYSIS.md，图在analysis/v008/。

## 当前六case规格

| Case | G | 每组 M | K | N有效 | L1 M/N/K | L1版本/物理KiB | L0 M/N/K | 任务数 |
| --- | ---: | --- | ---: | ---: | --- | --- | --- | ---: |
| F01 | 1 | [64] | 8192 | 8192 | 128/128/256 | 2 / 192 | 128/128/128 | 64 |
| F02 | 3 | [64,128,256] | 8192 | 8192 | ≤256/256/128；尾N128 | 3 / 384 | 128/128/128 | 108 |
| F03 | 1 | [63] | 8192 | 8192 | 128/128/256 | 2 / 192 | 128/128/128 | 64 |
| F04 | 4 | [100,200,300,400] | 8192 | 8192 | 256/256/128 | 2 / 256 | 128/128/128 | 192 |
| F05 | 4 | [63,77,111,280] | 8192 | 8192 | 256/256/128 | 2 / 256 | 128/128/128 | 160 |
| F06 | 2 | [256,256] | 256 | 4 | 16/16/256（N16物理） | 1 / 16 | 16/16/128 | 32 |

六case维度/顺序/静态分组、FP16输入输出/FP32 Cube累加及独立参考、trans_b=False、packed连续布局、seed/NaN哨兵/rtol=atol1e-2/HF32关闭均保持。F06外部A[512,256] B[2,256,4] C[512,4]，有效N4不包含padding。无GM workspace、额外kernel、输入host运算或AICPU。

## 唯一实验机制与控制

F02保持v008的前84张N256+尾24张N128、rotation8与两M128共享B。A_top/A_bottom/B的L1 counter版本2→3，正常K caller预算3；内部N/M循环仍num_stages2，L0A/B两槽，四C单版本。--stages1诊断令K caller预算1（L1仍按3版本分配）；--l0-slots1保持独立诊断。其余五case生成C完全不变。

auto选新F02；--route-policy v008选旧双槽F02且保留108任务，最终生成C逐字等同020默认。v007旧无尾拆分、panel256旧强制宽N控制均保留，F06不随策略变化。kernel_configuration记录l1_buffer_versions/k_pipeline_stages；cores使尾波不启用时实际返回父工厂并记录2版本，不以请求值冒充实际值。六运行Python一起部署，无新运行依赖。

| F02资源/载荷 | v008对照 | v009 auto |
| --- | ---: | ---: |
| L1 | 256 KiB / 2版本 | 384 KiB / 3版本 |
| L0A / L0B | 各64 KiB / 2槽 | 各64 KiB / 2槽 |
| L0C | 256 KiB / 4单版本C | 相同 |
| GM→L1 A/B逻辑载荷 | 272 / 384 MiB | 相同 |
| 任务/有效FLOPs | 108 / 2×448×8192² | 相同 |

假设是增加GM→L1提前量，若MTE2串行资源已限制或额外同步/取模成本抵消，可能无收益/回退。本轮不改变task轮转、不减A/B字节，不以多一个slot或静态Cube间隔预测速度。

## 真实生成物和检查边界

38 CPU、Ruff9通过，六默认case及F02 v008/slots1/stages1/cores16四控制离线通过。A为现有Docker zcc、site-packages TileLang0.1.15+cpu.git9630aad8，host_codegen/device_compile=False，未安装/改编译器。五个未改默认C与F02-v008对照C分别逐字同020；三历史父工厂AST不变。完整C/IR/输入与源码hash保存在022。

F02实际L1池393216B、C262144B、L0A/B各65536B，L1地址版本使用mod3、L0仍mod2。实际IR静态整数地址/producer枚举28核，448×8192输出各写一次，A/B组/行/N和K配对正确，64片K128仅首片清C，MAD16384/Fixpipe256次；272/384MiB逻辑输入量与父版相同。宽/窄owner、K跨任务counter模3覆盖均参与检查。

三槽引入普通flag高水位11告警（slots1控制10），后端RewriteFlagToBuf实际把超额同步改为GET/RLS。最终普通flag范围0..7，GET/RLS的buf ID为0..5，blocking/non-blocking模式分别保留；与普通flag命名空间分开，不把11直接写作最终event ID，也不隐藏新增同步成本。GET/RLS只做实际IR调用计数配平，没有模拟硬件token时序；本次没有给旧trace补入这些新内核事件。

A F05/部分控制原reverse-order loose警告保留；离线成功、地址检查和数量配平都不证明无异步竞争。静态检查器首次未识别新GET/RLS，按真实IR两方向/两模式扩展元数据处理后通过，没有改候选同步或参考容差。v009设备二进制编译、数值精度、耗时、MFU和仿真全部not_run，不把v008已测数字继承成v009。

## B机运行与反馈

先全六case精度及计时（输出目录必须全新）：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case all --cores 28 --bench --output group3-results/v009-bench
```

同源码F02配对A/B/BA，建议同设备同批、记录温度/频率/背景负载，保留所有样本：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy auto --output group3-results/v009-f02-a1
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy v008 --output group3-results/v009-f02-b1
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy v008 --output group3-results/v009-f02-b2
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy auto --output group3-results/v009-f02-a2
```

默认warmup5/repeat30/inner-repeat10，全部所选精度先于计时。完整事件耗时/TFLOPS/MFU继续输出，F=2ΣMKN、MFU=TFLOPS/378×100，整28核FP16 Cube标称分母，F06只计N4；没有基于profile频率冒充benchmark频率修正。

F02已有v008三profile数据足够本轮离线分析；新版若需验证流水，独立运行：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --profile device --output group3-results/v009-f02-profile-device
```

仍包含msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel。可先加--profile-plan-only只看方案；真实采集由用户执行，与bench分开。父子源码/route/实际槽数和task_schedule核验，输出仍标files_saved_pending_review，后续核对原始hash、核/PIPE覆盖和丢包。

F06本轮v008为6.878μs，较v007多16.52%，生成C相同；保留该退化，后续需同批复测而非归因F02。本轮先验证P2，未叠加L0A驻留或窄N改写。若新版精度/性能/采集有问题，回传完整result/日志/生成物，记录为新run，不覆盖旧结果。
