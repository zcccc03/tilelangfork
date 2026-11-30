# v004上板结果、MFU与访存优化分析

候选源码676d3c23，最新结果183195e2005891944d132cfceedb142bc298473b（包含d74474af）。最新提交只增加结果，没有修改内核。五份运行Python源码hash与011冻结候选一致，实际runner/TileLang均676d3c23、28核Ascend950PR_9579。五case编译、L0B检查、执行及精度全部通过；每case30项事件样本，共150项，统计复算吻合。全部原始新文件92份已在012/raw冻结并保留SHA256。

## 正式事件计时与有效MFU

| Case | v004中位μs | 有效TFLOPS | 标称MFU | 相对v003时延下降（跨轮描述） |
| --- | --- | --- | --- | --- |
| F01 | 87.018 | 98.71 | 26.12% | 6.56% |
| F02 | 586.383 | 102.54 | 27.13% | 3.79% |
| F03 | 90.529 | 93.40 | 24.71% | 3.05% |
| F04 | 1390.343 | 96.54 | 25.54% | 4.06% |
| F05 | 819.338 | 86.98 | 23.01% | 1.99% |

F_useful=2*sum(M)*8192²，不计padding；有效TFLOPS=F_useful/(T秒*1e12)，MFU=有效TFLOPS/378*100%。378TFLOPS沿用28核PR FP16 Cube白皮书标称值。warmup5/repeat30/inner_repeat10、stages2、l0_slots2、seed2026，FP16输入/输出、FP32累加与参考、HF32关闭、原容差均不变。

上表时间为NPU Event包围批次后均摊，可能含host提交间隙；不是详细采集的Task Duration。v003/v004核心src/tilelang/3rdparty的Git差异为空，但没有同批AB/BA和benchmark频率记录，因此下降百分比仅为跨轮描述，不证明全部收益由双L0槽导致。F02/F04详细采集报告当前/额定频率均1650MHz，仅约束对应采集，不冒充benchmark连续频率监测。

## memory bound应定位到哪条通路

按实际msopprof26.2.0的精确源码commit922e6372读取visualize容器，导出原始OpBasicInfo、ComputeLoad、StorageAccess、Occupancy、RoofLine与Trace JSON；没有使用A机不同版本重新计算PMU。schema/源blob/输入sha见012/SCHEMA_PROVENANCE.json、decoded/*/manifest.json。

| 指标 | F02 | F04 |
| --- | --- | --- |
| 采集Task Duration μs | 602.109 | 1418.946 |
| 有效MFU（采集任务时间，标称378） | 26.42% | 25.02% |
| Cube活跃率中位数（28核） | 26.92% | 26.00% |
| MTE2活跃率中位数（28核） | 99.83% | 99.48% |
| MTE1活跃率中位数（28核） | 27.93% | 29.60% |
| L2读命中率（按请求计数加权） | 43.49% | 44.19% |
| MTE2模型屋顶利用率 | 52.59% | 54.86% |
| 工具Roofline建议 | latency bound:memory caused | latency bound:memory caused |
| PMU / PipeTimeline覆盖 | 28核 / 仅core0–5 | 28核 / 仅core0–5 |

结论：访存供数效率是合理的主要优化方向。工具具体标签是“访存导致的延迟受限”；MTE2长期活跃、Cube约四分之一活跃、L2读命中约44%，支持优先核查GM/L2→L1供数、复用距离和搬运效率。不能把MTE2活跃率99%当作带宽利用率99%。MTE1模型仍在计算屋顶一侧、忙碌率约28%–30%，暂不支持首先继续扩大L0槽数；L0B双槽已恰好64KiB，也没有第三槽容量。

GM Roofline的ratio为NA，而由其点/带宽推导出的比率超过100%，说明该模型/计数口径需核查，不能宣布主存带宽已打满。MTE2约53%–55%的模型屋顶利用率，也不等于该比例的HBM BWU。GM是地址空间，命中L2的数据不应再次当作主存读取。

F04尤其要区分有效与执行量：工具Roofline的约96.86TFLOPS包含M按16行补齐的执行工作；有效M总和1000，执行M补齐总和1024。按采集Task Duration计算，有效MFU约25.02%，工具executed计算利用率约25.59%（工具峰值378.4704），不可混称。正式事件表仍使用有效工作量和标称378。

采集有范围限制：PMU/Occupancy覆盖28核，PipeTimeline只有6核；trace中的cname只是显示颜色，thread_state_iowait不能直接当作MTE1等待标记。该版本ts/dur由cycles/MHz生成，单位是μs，displayTimeUnit=ns只是显示偏好。不同PMU重放组与流水插桩不是同一次同时观测，不跨pass拼成精确因果图或宣称全核完整流水。

## 优化优先级与可证伪实验

1. **先减少重复搬运：尝试block_M从64增至128，保留静态尾M。** 当前一个M块独立遍历全K，同组B随每个M块重新进入L1。增大M块可以直接减少B的GM→L1逻辑payload，而不只是让同样的字节更早到达。

| case | 原M块数 | BM128块数 | B读取MiB：原→模型 | B逻辑量下降 | 总global payload模型下降 |
| --- | --- | --- | --- | --- | --- |
| F01 | 1 | 1 | 128→128 | 0.00% | 0.00% |
| F02 | 7 | 4 | 896→512 | 42.86% | 28.42% |
| F03 | 1 | 1 | 128→128 | 0.00% | 0.00% |
| F04 | 18 | 10 | 2304→1280 | 44.44% | 30.85% |
| F05 | 10 | 6 | 1280→768 | 40.00% | 28.14% |

模型按当前循环逐项计：A读取=2*sum(M)*K*(N/128)，B读取=2*sum(ceil(M/64))*K*N，C写出=2*sum(M)*N。F02的B读取896→512MiB，F04为2304→1280MiB；F01/F03没有复用量收益，应单独防回退。以上不是实测HBM字节或速度承诺。若保留K=Ntile128与两L0槽，BM128预算为L0A64KiB、L0B64KiB、L0C64KiB；L1若A/B均双版本上界128KiB，容量可行但仍须实际lowering/布局/尾块核验。

2. **独立试验任务顺序，缩短B的L2复用距离。** 当前N块优先，同一组的不同M块之间会重新扫过整张B；每组B有128MiB，是否驻留不能只凭容量推断。可按组/小N条带把邻近M块排近，检查L2读命中与慢核差异。此方案减少的首先是L2 miss/主存访问，不一定减少逻辑GM→L1字节，也不能为静态负载均衡破坏局部性。不要与BM128同时改，便于归因。

3. **再试L1搬运粒度K128→256，拆成两次L0 K128。** 8192维K的外层GM搬入从64轮降为32轮，理想上减少相关copy/config/同步发射次数，但K维MAD总工作和B payload不变。对B[K,N]，K增大增加行数，单行连续宽度仍为128*2=256B；它不是自动加宽连续访问。BM128/K256的A+B L1双版本预算256KiB，L0仍各双槽64KiB，作为后续单独机制可行，需检查owner、布局、流水及初始化。

4. **布局/连续宽度有针对性地调。** 当前已有GM ND→L1 NZ、L1→L0B转置装载，不是完全未做布局转换。B的N=8192带来16KiB源行距，当前每行只取256B；可研究L1更宽N面板后拆L0 N128，提高连续宽度并复用A。直接把L0 block_N加到256会使B双槽128KiB，超64KiB容量，必须保留L0子块或改变版本策略。不要在接口外先转置/预打包B再漏算成本；输入仍须接受[G,K,N]。

更激进方案是一个K片的B在L1/L0供多个M子块、为多个C块保留累加器；F02 B逻辑量可从7份降至3份、F04从18份降至4份，但增加L0C驻留和所有权/调度复杂度，建议BM128和顺序实验之后再做，不作为本轮已实现优化。

推荐下一轮只做BM128，验证所有五case及静态尾pitch；同环境同批AB/BA比较时延，再对F02/F04采相同指标。预期B请求/GM→L1逻辑量下降，L2与MTE2等待改善；若payload未降或小case回退，按实际生成代码/测量回退或调整。此报告不修改数学内核，也未执行上板或仿真。

## 回传完整性修复

清单中的8种CSV和dump/aicore_binary.o没有提交，profiler.log亦未回传；本次已利用原始visualize容器导出对应JSON视图，缺失项仍明列，不能称所有原始文件齐备。

仓库全局`* text eol=lf`还将F04的dump/DeviceProf2.bin从3712字节变成3711字节。已遍历单CR补回位置，仅有offset1104的一处候选SHA256精确等于采集清单fda692bc…，因此可证明恢复原始字节。损坏版固定于183195e2及012/raw，恢复件另存012/recovered与PMU_RECOVERY.json；当前路径恢复，未篡改历史提交。

新增仅作用于group3-results的bin/aibin/o binary属性，并为该目录CSV、profiler.log和dump/aicore_binary.o设置ignore例外，防止下一次回传重现。没有宣称恢复未提交CSV，也不修改或重采现有测量。用户后续git add时即可纳入仍在B机的这些表格。

依据：harness-analysis、ascend-roofline，GEMM Playbook及L2局部性模式；实际工具schema和Roofline实现固定于[msopprof922e6372](https://github.com/Ascend/msopprof/tree/922e6372df0590231e75fa6ee9104543d4204da7)。原始基准见[183195e2/v004-bench/result.json](https://github.com/zcccc03/tilelangfork/blob/183195e2005891944d132cfceedb142bc298473b/group3-results/v004-bench/result.json)，机器可读数值见performance-v004.json。所有建议是有预算的待验证方案，不能把理论字节下降当作已测加速。
