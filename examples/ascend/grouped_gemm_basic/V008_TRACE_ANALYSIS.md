# v008返回数据与trace流水分析

输入26a08acfde26e1d58054e41cf8d0cfe781c5f18e，实际runner/compiler fc59ca00、950PR_9579探针28核、HF32关闭。六运行文件SHA与发布一致，六case编译/执行/精度通过，180个正有限事件样本、median/mean和有效MFU复算通过。三profile共63原始文件长度/hash全匹配，独立worker精度和生成C身份一致。证据analysis.json/RAW_MANIFEST.json/analyze.py。

| Case | v007 μs | v008 μs | 有效 TFLOPS | 标称 MFU | 耗时变化（跨轮描述） |
| --- | ---: | ---: | ---: | ---: | ---: |
| F01 | 77.026 | 75.984 | 113.049 | 29.907% | -1.35% |
| F02 | 334.814 | 302.441 | 198.814 | 52.596% | -9.67% |
| F03 | 77.340 | 75.856 | 111.471 | 29.490% | -1.92% |
| F04 | 533.541 | 534.922 | 250.911 | 66.378% | +0.26% |
| F05 | 446.173 | 443.663 | 160.639 | 42.497% | -0.56% |
| F06 | 5.903 | 6.878 | 0.152 | 0.0403% | +16.52% |

F=2ΣMKN、TFLOPS=F/(median_ms*1e9)、MFU%=TFLOPS/378*100，整28核FP16 Cube标称峰值，F06有效N4/1048576FLOPs、完整MIX事件。没有benchmark连续频率或同批AB/BA；不把跨轮差异当纯因果加速。F01/F03/F04/F05/F06生成C哈希与v007完全一致。尤其F06慢16.52%没有被隐藏，不能归因为未执行的F02分支；保留待同批重复，未改其参考/容差或筛掉样本。

## 流水与核间分布

| Case | 独立PMU Task μs | 28核最短–最长 μs | 极差 μs | Cube活跃中位 | MTE2活跃中位 |
| --- | ---: | --- | ---: | ---: | ---: |
| F02 | 307.908 | 256.351–306.979 | 50.628 | 54.22% | 98.91% |
| F04 | 527.065 | 438.985–525.888 | 86.904 | 73.48% | 93.28% |
| F05 | 438.329 | 357.671–437.415 | 79.744 | 47.04% | 96.94% |

精确PMU值以analysis.json为准，表中小数仅展示。F02尾拆分96→108后的最长核与差距均下降，极差v00780.547→50.628μs。GM→L1工具KB622599→671751（包含固定7KB小量）与源码608→656MiB载荷一致，B不变/A重复48MiB的代价真实存在。它支持尾波粒度的机制解释，不是单因素因果证明。F02仍MTE2高活跃且活跃带宽未满，继续供数延迟/并行请求实验合理，不宣布HBM饱和。

已有trace.json按原字节读取，未插入GET/RLS或额外锚点，未新仿真。msopprof26.2.0/922e6372与012已核实单位来源相同，ts/dur是cycles/MHz得到μs，displayTimeUnit=ns只是显示偏好。PMU覆盖28核，指令trace只6核，属于不同重放；F02无data loss日志不等于证明全量采集，F04/F05各2条data loss。未把thread_state_iowait颜色当作同步等待。

F02 core0所采Cube首末跨度403.679μs，指令并集198.298μs，指令未覆盖区间205.382μs；其中204.988μs与MTE2区间重叠。该trace跨度明显不同于独立PMU Task307.908μs，因此这些区间既不是PMU空闲，也不是可回收205μs收益。所采图像支持“搬运期间Cube指令呈间歇”的观测，没有PC/依赖映射时不能精确归因某个buffer等待。

本地021/figures/保存F02/F04/F05 PNG、SVG及独立可缩放HTML，trace-summary.json保存源路径/hash、逐核PIPE并集与限制。已人工查看F02图，图中分开PMU28核柱状、指令6核总览和代表12μs窗口。harness-analysis/scripts/profile_summary.py使用三份明确manifest分别解析trace/PipeUtilization/OpBasicInfo，全部exit0/parsed；保留每来源记录/哈希/作用域，不跨pass合并。首次绝对路径清单被解析器拒绝，原输出保留；改为hash一致的独立相对目录快照后v2通过，没有改解析器或数据。

## 下一轮：F02 L1三槽（独立P2实验）

知识来源：harness-analysis上板文件分析、ascend950-simulation已有trace/时钟/覆盖规则、ascend-roofline有效工作口径、GEMM Playbook、cv-explicit-ring-pipeline及tilelang-ascend-generation tiled-pipeline。借鉴的是预取提前量/所有权和物理存储预算，不套用Attention性能数字或手工flag协议。

接收v008六case正确结果为本轮父候选，保留F06退化/跨轮限制；只在F02继续P2。保留M256/N256/K128主体及N128尾、108任务/rotation8、A/B逻辑载荷和两M消费B；A_top/A_bottom/B三个L1流由2版本增3，对应K调用者流水预算3，内部NH/MH和L0A/B仍双槽。最大L1=384KiB≤512KiB，L0A/B64KiB、C256KiB不变。v008策略提供双槽同源码对照，其余五case生成C必须不变。

预期是增加GM→L1供数提前量，若MTE2已串行限制或新增同步/取模成本抵消，可能无收益/回退，不能仅凭多一个slot宣称流水优化成功。新增自动同步可能超普通flag容量，须检查后端RewriteFlagToBuf的真实产物/释放，未测风险留给B验证；这属于三槽机制的编译后果而非已证实故障。新任务022仅code-only，默认/stages1/slots1/cores16/v008控制静态检查，用户B精度后配对计时。三槽之外的L0A驻留与F06路径优化留后续独立实验。


## 流水图入口

[交互F02（起点/窗口可调）](analysis/v008/F02-pipeline.html)，[F02 PNG](analysis/v008/F02-pipeline.png)，[F04 PNG](analysis/v008/F04-pipeline.png)，[F05 PNG](analysis/v008/F05-pipeline.png)。原始trace在group3-results/V008*对应OPPROF目录，未更改。

![F02 PMU与流水（不同重放分图）](analysis/v008/F02-pipeline.png)
