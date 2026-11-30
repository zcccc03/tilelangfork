# 选定方案：L0A/L0B双版本，保持其他分块不变

- contract: operator-harness/node-result@4
- project_id: group3
- run_id: 010-v004-analysis
- node: analysis
- status: completed
- plan_id: l0-double-buffer-01
- candidate: group3-v003
- next: 011-v004-double-l0，code-only
- simulation: not_run，用户明确无需执行

五case全部精度通过，事件计时中位数93.129/609.479/93.381/1449.145/836.003μs，标称MFU约22.55%–26.10%。低MFU本身不能证明带宽或同步瓶颈；尚无PMU/流水采集，也没有最快适用标杆，不做加速比承诺。

生成代码/IR可见L1的B双版本，但L0A/L0B各一份：MTE1装载操作数前等待Cube释放同一槽，之后Cube消费。单槽是可直接核对的所有权限制，可能减少MTE1供数与Cube计算重叠。该因果收益仍需实卡和流水证伪，不能从静态代码声称已测空泡。

按tilelang-ascend-generation与目标checkout同步参考，选高级接口+自动调度，使用T.annotate_buffer_versions固定L0A/L0B两个物理版本，计数模式counter适配互斥group/tail宏的活动epoch。保留共享kernel级工作区、静态M及显式pitch、K128、tile64×128×128、28核和FP16/FP32契约。不开额外手工前导slot维度，以免与自动版本叠加；不同时改大L1或M/N分块。

每核预算：L0A双版本32KiB≤64KiB，L0B双版本64KiB=64KiB，L0C一份32KiB≤256KiB；L1由lowering实际分配验证≤512KiB。L0B已用满，禁止额外独立B临时区。所有完整/尾分支共用，避免复现v002按组累加分配错误。

验证：一轮候选v004，先CPU不变契约与边界回归、五case离线lowering；检查实际L0版本/最大地址/尾pitch及相邻K epoch槽轮换、生产消费事件。无NPU/仿真。用户先全case精度，后在相同编译器/协议下用--l0-slots 1与2作AB/BA对照，另采完整指标。未验证前v003仍为已验证起点，不能用v003时延填v004。

采集入口保留用户要求的msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name。仿真指标使用本机help所示PipeUtilization,ResourceConflictRatio和dump=true，分别保存；仅生成计划/帮助查询与离线测试，不运行采集。完整五指标不是simulator的同名能力，不合并两类结果。

依据：知识库foundations/writing-paradigms.md、patterns/cv-explicit-ring-pipeline.md、families/gemm/PLAYBOOK.md；目标checkout .agents/skills/tilelang-ascend/references/synchronization.md的Buffer versions and offsets；harness-develop/references/onboard-diagnostics.md。官方采集语义见https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_user_guide.md及msopprof_simulator_user_guide.md。本机A的msprof op帮助未列PipeTimeline/Occupancy，B工具未知，运行前检查并明确失败，不删除指标假装完整。


# v004离线检查与生命周期审阅

输入契约见inputs/：PROJECT r6、规格r4、ENVIRONMENT；父分析010/plan l0-double-buffer-01。project.json active，owner核对后写入用户指定外部worktree。code-only，禁止NPU/仿真执行；本轮无设备或仿真作业。

## 已完成检查

- 10项CPU几何/边界/比较器/CLI与真实v002越界回归通过，static-check.log。五case、原assert_close及FP32参考不变。
- 8项采集CPU回归通过，profile-tests.log：完整上板五指标、独立仿真指标和dump、旧help不降级、无设备plan-only、profile/bench互斥、失败退出码/原始部分文件保留、成功文件不冒充指标完整、旧目录拒绝。
- 6个Python文件的现有Docker Ruff0.14.14 lint/format通过。计划模式实际生成device F02和simulator F01的command/collection，但未运行profiler应用。
- 五case在A实际0.1.15+cpu.git9630aad8（site-packages路径见offline/result.json）离线lowering通过，enable_host_codegen=False、enable_device_compile=False；未产生设备二进制、张量或NPU调用。
- inspect_lowered.py核查每scope仅一个物理池：L1动态81920B、L0A32768B、L0B65536B、L0C32768B，均在512/64/64/256KiB容量内；所有尾分支L0A/MAD/FIXP pitch一致，lowered-inspection.json。
- check_slots.py核查五case生成C的A/B双槽偏移分别8192/16384 half、L0B上界65536B、最终硬件event范围[0,8)，slot-and-flag-check.json。相邻活动K epoch i=0/1/2使用0/1/0槽。
- 同源码slots1对照另外离线lower F02通过，L0B上界32768B，control-offline/。不宣称它与历史v003二进制相同。

## 所有权与同步

所有完整/尾segment共享同一套buffer；仅活跃segment推进counter。MTE2写L1，MTE1等L1就绪且对应L0槽由Cube释放后写A/B，Cube等待同epoch的MTE1就绪再MAD并通知释放；acc为K循环携带单份状态，仅kt0清零，FIXP在最终MAD完成后读acc。生成代码包含两槽初始释放通知、按counter&1配对的M↔MTE1事件，以及跨segment/persistent的FIX→M依赖和尾部等待。

L1 A仍单槽，B仍双版本。逐K padding填充保留在owner循环，不能只初始化其中一个自动版本。此轮不改任务覆盖或FP16/FP32顺序，不引入host数值计算、packing、多kernel或AICPU。

**未决项**：A旧编译器在F04/F05报告MTE1→MTE2 reverse-order loose / synchronization ring malformed及flag高水位警告。最终event编号范围已过检查，不能因此证明时序无竞争/死锁。B父版编译器9b742cd4较新且不同，用户需保存v004实际编译器、生成源码、plog（如失败）及完整case结果。记录这些告警，不隐去或声称已实卡解决。没有观察到v004实测重叠或加速。

## 采集兼容性与边界

本机仅执行msprof op --help、msprof op simulator --help，保存inputs/。上板完整指标组按用户要求保留；本机A帮助未列PipeTimeline/Occupancy，运行端help缺必需项将停止并保留错误，B工具能力未测。仿真使用帮助所列PipeUtilization/ResourceConflictRatio、dump=true，显式SoC，不能把上板五指标传给simulator。

原始数据逐case统一保存；工具重放/插桩与正式事件计时分开，文件完整性/目标命中/核覆盖仍pending_review。没有执行采集、GET/RLS增强或Insight验证。本轮完成后等待用户，不自动新一轮优化。
