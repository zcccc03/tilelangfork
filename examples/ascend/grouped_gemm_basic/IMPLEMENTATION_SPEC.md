# Ascend 950 基础 Group GEMM 规格 r10（v006实测与知识库优化建议）

用户决定：采用上游 `examples/grouped_gemm/example_grouped_gemm_fwd.py::test_grouped_gemm()` 的五个case作为初版规格；仅编写，B机由用户运行，后续逐轮反馈、分析、记录。

固定上游：20f39b93c48fd98b930fac68adfe2b2ccbebebe9。下表中的上游源码行号基于该版本。

## 基础case表

| case | G | 每组M | 总M | K | N | A shape | B shape | C shape | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F01 | 1 | [64] | 64 | 8192 | 8192 | [64,8192] | [1,8192,8192] | [64,8192] | example_grouped_gemm_fwd.py:181 |
| F02 | 3 | [64,128,256] | 448 | 8192 | 8192 | [448,8192] | [3,8192,8192] | [448,8192] | example_grouped_gemm_fwd.py:182 |
| F03 | 1 | [63] | 63 | 8192 | 8192 | [63,8192] | [1,8192,8192] | [63,8192] | example_grouped_gemm_fwd.py:183 |
| F04 | 4 | [100,200,300,400] | 1000 | 8192 | 8192 | [1000,8192] | [4,8192,8192] | [1000,8192] | example_grouped_gemm_fwd.py:184 |
| F05 | 4 | [63,77,111,280] | 531 | 8192 | 8192 | [531,8192] | [4,8192,8192] | [531,8192] | example_grouped_gemm_fwd.py:185 |

## 语义与实现边界

| 项目 | 规格 |
| --- | --- |
| 目标 | Ascend 950，TileLang Ascend dialect |
| 语义 | start_g=sum(M_i,i<g)；C[start_g:start_g+M_g]=A[start_g:start_g+M_g] @ B[g] |
| dtype | 保留上游runner的FP16输入/权重/输出，FP32累加；本轮不扩展BF16/FP8/FP4 |
| layout | A/C连续拼接，B连续[G,K,N]，trans_b=False；不要求调用方给每组M做256行padding |
| 动静态 | sizes/G/N/K均编译专化；本轮不要求同一二进制覆盖不同分组 |
| 当前tile | v006 L1 M/N/K=256/256/128，L0=128/128/128；v005历史L1=128/128/256。tile不是业务shape |
| launch | 默认28个Cube核（可指定cores），不得超出探测核数；探针缺失时按用户报告28核限制。persistent遍历各组M tile与N tile；一次kernel调用 |
| 搬运与计算 | GM→L1→显式L0A/L0B→FP32 L0C→FP16 GM；使用NN L0 GEMM，保持原始B布局 |
| 流水 | v005外层K256搬入32轮、内层两个K128 epoch，默认2 stages；L1在两次读取结束前保持，L0每子片推进counter；可用--stages 1诊断 |
| L0版本 | 默认L0A/L0B各2个counter版本；--l0-slots 1为同源码诊断配置，configuration_id分开记录；v005 L0C单份64KiB |
| 尾块 | 每组完整块与尾块拆成独立静态M分支，所有分支共用每核一套L1/L0工作区；显式统一L0A/FIXP compact pitch，K每轮清零L1物理M padding；N/K只支持整tile |
| 编译后保护 | 首次kernel调用前检查当前FP16 L1→L0B目的地址范围不超过64KiB；未知表达式停止。仅检查此路径，不能替代设备正确性 |
| 不包含 | backward、MoE routing/activation、运行时组长、量化、性能启发式、AICPU/host矩阵计算回退 |

## 精度与测量协议 r1

- 独立参考：NPU上逐组FP32 matmul，关闭HF32，输出转FP16；容差rtol=atol=1e-2，沿用上游阈值，参考累加明确使用FP32。
- 输入按case固定seed，输出先填NaN哨兵；逐组检查所有元素、有限值与误差；错误保留case/group/坐标、seed及traceback。
- 所选全部case精度通过后才能开始计时；默认运行全部五项。--case仅用于诊断，不代表完整覆盖。
- --bench显式启用计时；默认warmup=5、repeat=30、inner-repeat=10，均可通过参数指定，报告保留实际计数。编译、输入分配、参考计算不计入kernel计时。
- NPU Event记录每批inner-repeat次调用的总时长，再除以次数，保存原始样本与median/mean。事件区间可能包含host提交间隙；不得与msprof kernel duration混作同一指标。
- 初次运行作为v001测量起点；正式优化收益需要同环境、同协议、同批父/子候选AB/BA配对与设备频率信息。仅跨轮数字变化标记为描述性比较。
- 当前尚无性能目标与最快适用标杆。v003已获得首个完整五case性能记录，可报告事件计时口径的有效吞吐及标称峰值MFU；父版本无有效计时，不能报告相对加速比。

## 交付及后续反馈

源码：`D:/tilang/work/code/group3/examples/ascend/grouped_gemm_basic/`。每轮运行用新的结果目录，保留result.json、生成kernel源码及完整终端日志。用户带回B机结果后，新增独立run记录，更新EXPERIMENTS与STATE；旧候选快照、TASK、结果不覆盖。编译失败、设备执行失败、精度失败、测量无效、有效但退化分别记录。

首轮B机观察见ENVIRONMENT.md：实际加载TileLang0b970c39，用户报告28核；旧v001请求32核且F04失败。v002默认28核，首先用同一B机工具链验证修复；CANN/驱动确切版本仍未知。代码对应本项目固定main，不把工作区HEAD当作实际import版本。

## r2修复修订

r1已冻结于runs/001-code-only/snapshots/及runs/003-v002-tail-fix/snapshots/。r2保持所有case、FP16输入输出、FP32参考与rtol/atol=1e-2、计时统计方式；新增静态分支、物理padding初始化、显式pitch及核数探针，不声称性能提升。

| case | 尾块静态M（64行完整块省略） | 对应16行fractal pitch | 已验证v003设备状态 |
| --- | --- | --- | --- |
| F01 | 无 | 完整块4 | v003精度通过 |
| F02 | 无 | 完整块4 | v003精度通过 |
| F03 | 63 | 4 | v003精度通过 |
| F04 | 36、8、44、16 | 3、1、3、1 | v003精度通过 |
| F05 | 63、13、47、24 | 4、1、3、2 | v003精度通过 |

v002源码多了tile_plan.py，必须与其他两个Python文件一起部署。每次回传包含三份源码SHA256、静态分段、请求/探测/实际launch核数、实际加载包身份、生成代码及逐行误差诊断。逐行mask以FP32公式提供诊断，正式判定仍是原assert_close。

## r3共享工作区修订

v002结果见005：F01通过、F02执行异常，生成代码第三份L0B超出64KiB。v003取消分支内分配，在kernel内统一声明，静态M/pitch与五case、容差保持不变。新增check_l0b.py，现须四份Python文件共同部署；JSON增加L0B检查及execution状态，将设备异常和数值比较分开记录。

A机现有0.1.15+cpu.git9630aad8离线lowering五case通过；每case实际IR仅一个L1动态池80KiB、L0A16KiB、L0B32KiB、L0C32KiB，静态pitch检查通过。B机上轮为0.1.16+gitde7cb70e，需重新编译核验，A机结果不替代设备验证。先F02，再完整五case；大L1/双槽优化仍为后续独立实验，未计性能或MFU。

## r4 B机实测性能

结果提交[d42ec933](https://github.com/zcccc03/tilelangfork/commit/d42ec9336522bc2bfe12fb92fc9de5119733148f)，候选源码9b742cd4。`v003-f02-check`、`v003-check`、`v003-bench`三次运行均completed；四Python文件SHA256与006冻结候选一致。五case编译、L0B边界、设备执行和完整精度均通过，全部逐行诊断不匹配计数为0，各case最大绝对误差0.25；正式判定仍采用原rtol=atol=0.01。

| case | G | 每组 M | 总 M | K=N | 精度 | 中位耗时 μs | 均值 μs | 有效 TFLOPS | 标称峰值 MFU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F01 | 1 | 64 | 64 | 8192 | 通过 | 93.129 | 93.190 | 92.24 | 24.40% |
| F02 | 3 | 64,128,256 | 448 | 8192 | 通过 | 609.479 | 609.416 | 98.66 | 26.10% |
| F03 | 1 | 63 | 63 | 8192 | 通过 | 93.381 | 93.482 | 90.55 | 23.96% |
| F04 | 4 | 100,200,300,400 | 1000 | 8192 | 通过 | 1449.145 | 1448.901 | 92.62 | 24.50% |
| F05 | 4 | 63,77,111,280 | 531 | 8192 | 通过 | 836.003 | 835.690 | 85.25 | 22.55% |

- 硬件：Ascend950PR_9579，探测/请求/实际launch均28 Cube核；FP16输入/输出、FP32累加，tile64×128×128、stages2、seed2026。
- 实际runner与TileLang源码HEAD均9b742cd488b2721e0b4a505ceb792e29e802db88，包版本0.1.16+git9b742cd4；torch2.10.0+cpu、torch_npu2.10.0，HF32关闭。CANN/驱动确切版本仍未提供。
- 计时：warmup5、repeat30、inner_repeat10；每个样本为NPU Event包围10次调用所得平均耗时，表中取30个样本中位数。编译、输入分配及参考计算排除；事件区间可能含host提交间隙，不等同msprof纯kernel duration。
- 有效计算量`F=2*sum(M_g)*8192*8192`，不计padding；有效TFLOPS=`F/(中位耗时秒*1e12)`，MFU=`有效TFLOPS/378*100%`。378TFLOPS为28核PR的FP16 Cube标称峰值，来源见HARDWARE_950PR_9579.md；未采实际频率，MFU未作频率修正。
- 本轮是首个完整正确且有有效计时的项目记录；v001/v002没有可比性能样本，不能计算修复加速比，也没有与最快适用标杆比较。未启用大L1/双L0槽优化。
- 用户确认008的507015来自忘记拉取分支，不计为v003失败；旧日志原样保留。新结果不覆盖历史失败或006离线快照。

原始性能来源：[v003-bench/result.json](https://github.com/zcccc03/tilelangfork/blob/d42ec9336522bc2bfe12fb92fc9de5119733148f/group3-results/v003-bench/result.json)。本地核验及可复算输出：`runs/009-v003-results/analyze.py`、`performance.json`、`FETCHED_ARTIFACTS.json`；14个原始文本的Git blob、源码/生成代码SHA256和30项计时样本均已核验。

## r5 单轮优化与采集契约

r5交付候选group3-v004，父候选v003；当时为离线状态，现已由r6完整上板验证。按010分析，本轮只固定L0A/L0B双版本，尝试解除下一K轮MTE1装载与当前Cube消费共用单槽的限制。tile、K/N、核数、静态尾M、显式pitch、padding清零、输入输出、参考及容差不变；不同时增加L1块或改变M/N分块。

| 资源/状态 | v003已记录 | v004本轮离线观察 |
| --- | --- | --- |
| 每核L1动态池 | 80KiB（A IR） | 80KiB，容量512KiB |
| 每核L0A | 16KiB、单槽 | 32KiB、双槽，容量64KiB |
| 每核L0B | 32KiB、单槽 | 64KiB、双槽，恰达容量64KiB |
| 每核L0C | 32KiB | 32KiB，容量256KiB |
| 全五case尾pitch/容量 | 已核验，B精度通过 | A五case IR/C静态检查通过；slots1另检F02，L0B32KiB |
| 设备编译、执行、精度、性能 | r4已记录 | r6回传五case全部通过并有完整计时 |

v004 A离线编译器仍为9630aad8，B已验证父版编译器9b742cd4，两者不同。A对F04/F05部分跨轮同步环报告reverse ordering/malformed及flag高水位警告；最终生成C的事件编号已静态检查在[0,8)，双槽偏移及尾pitch一致，但这不证明无竞争/死锁或B编译器行为相同，须用户重新编译核验。本轮未生成设备二进制、执行NPU或仿真，不报告v004收益。

采集入口run.py新增--profile device/simulator、--profile-plan-only和--kernel-name。上板保留完整`msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel`，仿真使用`msprof op simulator --aic-metrics=PipeUtilization,ResourceConflictRatio --soc-version=Ascend950PR_9579 --dump=true`。可显式--profiler-command msopprof；A帮助未列上板PipeTimeline/Occupancy，运行端检查必需选项，不静默减少指标。

每次新RUN统一保存collection.json、工具帮助/版本、每case命令/日志、profiles/{device|simulator}/Fxx/tool原始数据及validation/结果/源码/cache；工具文件有SHA256清单。采集子进程单case单目标调用、不跑benchmark；profile与--bench互斥。成功生成文件仅标files_saved_pending_review，目标命中、全核覆盖、指标完整性及Insight仍需核查。模拟结果和正式NPU Event时延分开，不将多轮重放合成表当作单次同步观测。

必须共同部署五份运行Python文件（新增collect_profile.py），JSON记录五源码hash及slots/stages/cores配置身份。先运行五case精度，再做同工具链slots1/2 AB/BA计时并采代表case。具体命令见README；本轮交付后停止，等用户运行反馈再分析，不自动继续下一轮。


## r6 v004实测及访存分析

最新结果183195e2，候选源码676d3c23，五case编译/边界/执行/精度全部通过，源码hash与011冻结一致。协议仍为FP16、FP32累加、28核、tile64×128×128、stages2、L0双槽、warmup5/repeat30/inner_repeat10。

| Case | v004中位μs | 有效TFLOPS | 标称MFU | 相对v003时延下降（跨轮描述） |
| --- | --- | --- | --- | --- |
| F01 | 87.018 | 98.71 | 26.12% | 6.56% |
| F02 | 586.383 | 102.54 | 27.13% | 3.79% |
| F03 | 90.529 | 93.40 | 24.71% | 3.05% |
| F04 | 1390.343 | 96.54 | 25.54% | 4.06% |
| F05 | 819.338 | 86.98 | 23.01% | 1.99% |

MFU用有效2*sum(M)*8192²和标称378TFLOPS，不计padding；事件批次均摊样本中位数，含可能的host提交间隙。跨轮下降仅描述，不是同批AB/BA的因果收益。

F02/F04工具标签均latency bound:memory caused，28核MTE2活跃率中位99.83%/99.48%，Cube活跃率26.92%/26.00%，加权L2读命中43.49%/44.19%；MTE2模型屋顶利用率52.59%/54.86%。PipeTimeline只覆盖6核，PMU覆盖28核。采集Task Duration602.109/1418.946μs与正式事件耗时分开；F04工具执行量含padding，不直接当有效MFU。

当前已验证实现为v004。建议下一轮先单独试BM128减少B重复进入L1，F02/F04模型B字节分别下降42.86%/44.44%，不等于实测HBM流量或加速；再独立比较L2友好的任务顺序、L1 K256粒度及更宽N面板布局。当前内核没有实施这些方案。完整证据、资源预算、原始文件缺失与二进制恢复见V004_FEEDBACK_ANALYSIS.md及012记录。

## r7 用户选定三项组合：v005

用户随后明确使用012建议的1/2/3，覆盖先拆开实验的建议。v005同时采用BM128、group→N→M任务顺序、L1 K256拆两次L0 K128。仍只有一份待上板候选，三项收益不能单独归因；更宽N面板/额外GM预转置未实现。

| case | 每组M（不变） | BM128全局任务数 | 静态尾M | compact pitch | v005精度/性能 |
| --- | --- | --- | --- | --- | --- |
| F01 | 64 | 64 | 64 | 4 | 待用户运行 |
| F02 | 64,128,256 | 256 | 64 | 4，完整块8 | 待用户运行 |
| F03 | 63 | 64 | 63 | 4 | 待用户运行 |
| F04 | 100,200,300,400 | 640 | 100,72,44,16 | 7,5,3,1 | 待用户运行 |
| F05 | 63,77,111,280 | 384 | 63,77,111,24 | 4,5,7,2 | 待用户运行 |

M内层任务在同一group/N面板内相邻，但各任务仍各自搬B进入L1；该顺序只提供L2复用机会，不谎称片上跨任务共享B。BM128减少B逻辑请求，L1 K256减少外层copy发射；A的连续K读取宽度从256B增至512B，B的N连续宽度仍256B，payload不因K粒度变化自动再下降。

A实际9630aad8离线生成五case：F01/F03 L1池192KiB，其余256KiB；L0A双槽64KiB、L0B双槽64KiB、L0C64KiB。IR单池、最大地址、尾pitch、32×2 K覆盖、不同L1/L0 owner时钟、首子片等待/末子片释放及最终flag [0,8)检查通过；这不是设备正确性证明。A对F04/F05仍有reverse-order告警，B需用实际编译器重验。

15项CPU调度/K分片/采集回归与现有Ruff通过，slots1及stages1的F02诊断配置额外离线通过。本轮未编设备二进制、执行NPU/仿真或采集；v004实测表不覆盖，v005耗时/MFU/收益均未测。新的配置身份包含bm128-l1k256-gnm，runner记录group计划与静态分段；采集worker必须匹配源码和配置身份。

具体命令和输出沿用README采集入口，新目录使用v005前缀；说明见V005_IMPLEMENTATION.md、项目013-v005-combined。用户先全五case精度，后正式计时与F02/F04独立采集；回传后新增下一run，不自动再优化。

## 014：v005 回传性能与015报告接入（2026-11-30）

| Case | 每组 M | v004 μs | v005 μs | 有效 TFLOPS | 标称 MFU | 耗时下降 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| F01 | [64] | 87.018 | 76.939 | 111.65 | 29.54% | 11.58% |
| F02 | [64, 128, 256] | 586.383 | 352.924 | 170.38 | 45.07% | 39.81% |
| F03 | [63] | 90.529 | 77.440 | 109.19 | 28.89% | 14.46% |
| F04 | [100, 200, 300, 400] | 1390.343 | 657.790 | 204.04 | 53.98% | 52.69% |
| F05 | [63, 77, 111, 280] | 819.338 | 465.030 | 153.26 | 40.54% | 43.24% |

全部五case精度通过；指标口径378 TFLOPS整芯片FP16 Cube、有效2ΣMKN、事件中位时间，与v004跨轮描述。F02/F04/F05采集分别判为memory-caused latency / memory bound / memory-caused latency，MTE2约99%。原始63项中F02 timeline.bin.0少4B，其余62匹配；CSV/visualize/trace可核验。完整证据与下一轮两M128共享B方案见V005_FEEDBACK_ANALYSIS.md。

015仅修改runner/helper报告，候选group3-v005-mfu，kernel_candidate_id仍v005；已验证数学内核哈希不变。--bench每case计时后输出有效TFLOPS/MFU，并存入result.json。报告改动仅CPU验证，无新设备性能测量。读取前文013“待验证”时按当时历史状态理解，当前数学候选v005已获用户B机验证。

## 016：v006 面板复用与逐轮任务置换（code-only）

| Case | 每组 M | M256 面板数 | N256任务数 | 轮转步长 | B逻辑读下降 | A+B逻辑读下降 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| F01 | [64] | 1 | 32 | 0 | 0.00% | 16.67% |
| F02 | [64, 128, 256] | 3 | 96 | 26 | 25.00% | 36.67% |
| F03 | [63] | 1 | 32 | 0 | 0.00% | 16.49% |
| F04 | [100, 200, 300, 400] | 6 | 192 | 19 | 40.00% | 44.39% |
| F05 | [63, 77, 111, 280] | 5 | 160 | 9 | 16.67% | 30.29% |

上表为相对v005的静态逻辑搬运模型，不是速度提升。L1=256×256×128、L0=128³；每个B N128子块服务两个M消费者；四C单版本跨K常驻，尾M静态pitch/逐K清零。F04新M面板[1,1,2,2]后使用轮内一一置换，最后不满轮按实际width取模；默认balanced，linear同源码控制。完整方案/命令/已知小case尾波风险见V006_IMPLEMENTATION.md。

| Case | L1 KiB | L0A双槽 KiB | L0B双槽 KiB | L0C KiB | 最终event范围 |
| --- | ---: | ---: | ---: | ---: | --- |
| F01 | 192 | 64 | 64 | 128 | [0, 1] |
| F02 | 256 | 64 | 64 | 256 | [0, 6] |
| F03 | 192 | 64 | 64 | 128 | [0, 1] |
| F04 | 256 | 64 | 64 | 256 | [0, 7] |
| F05 | 256 | 64 | 64 | 256 | [0, 6] |

24 CPU、Ruff9、五case lower/独立生成C检查及三个诊断控制通过。F02/F05有旧A编译器reverse-order loose警告，编号合法不是设备时序证明。无设备二进制/精度/性能/MFU或仿真测量，当前已验证数学候选仍v005。v006性能表待用户B回传，历史已测数值不覆盖。

## 017：v006用户B回传结果（2026-11-30）

| Case | 每组 M | v005 μs | v006 μs | 有效 TFLOPS | 标称 MFU | 耗时变化 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| F01 | [64] | 76.939 | 90.330 | 95.10 | 25.16% | 增加17.40% |
| F02 | [64, 128, 256] | 352.924 | 334.377 | 179.83 | 47.57% | 减少5.26% |
| F03 | [63] | 77.440 | 86.292 | 97.99 | 25.92% | 增加11.43% |
| F04 | [100, 200, 300, 400] | 657.790 | 533.809 | 251.43 | 66.52% | 减少18.85% |
| F05 | [63, 77, 111, 280] | 465.030 | 446.761 | 159.53 | 42.20% | 减少3.93% |

六运行源码/配置与d072fb36一致；五case精度及150样本、所有median/mean TFLOPS/MFU核验通过。378TFLOPS整28核FP16 Cube标称口径。v006正确但非全shape性能赢家，小casev005更快。相对v005仅跨轮描述，无linear/ABBA因果对照。

| Case | 独立Task μs | Cube活跃率中位 | MTE2活跃率中位 | 28核时长范围 μs | 极差 μs |
| --- | ---: | ---: | ---: | --- | ---: |
| F02 | 334.737 | 54.79% | 98.31% | 252.863–333.876 | 81.013 |
| F04 | 525.255 | 73.77% | 93.42% | 436.099–524.010 | 87.910 |
| F05 | 438.177 | 47.33% | 96.96% | 356.196–437.187 | 80.990 |

63原始文件hash全匹配，28核PMU可分析；但InstrProf F02 core0/3/5、F04 core0、F05 core2/3/4有明确丢包，6核trace不能作为完整时序证明。GM→L1量下降与模型一致，L2命中率降低需结合绝对非命中数，F04非命中下降10.18%。详V006_FEEDBACK_ANALYSIS与performance-v006.json。参考用户指定MLIR-HARNESS/harness a729d83，纯参考未改库。下一轮优先小case路径、尾波细化，再单独评估L1三槽或L0A驻留；均未实施，不改变本规格现有kernel。
