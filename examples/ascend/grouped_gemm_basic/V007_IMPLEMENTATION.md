# Group3 v007：小case分流与用户新增F06

日期2026-11-30。父提交d2c28be3a6e9dff3505535f9ab7a80617cbfa55e，方案来自017分析P0。用户“开始尝试当前优化”后，按开工说明先做P0单次实验；随后用户明确增加G2/M256/N4/K256，作为F06一起交付。没有合并P1尾轮细化/P2三槽预取/P3 L0A驻留，后续分别实测再决定。

## 完整规格与来源

| Case | G | 每组 M | K | N（有效） | 默认路径 | L1 M/N/K | L0 M/N/K | 任务数 |
| --- | ---: | --- | ---: | ---: | --- | --- | --- | ---: |
| F01 | 1 | [64] | 8192 | 8192 | small128-v005 | 128/128/256 | 128/128/128 | 64 |
| F02 | 3 | [64, 128, 256] | 8192 | 8192 | panel256-v006 | 256/256/128 | 128/128/128 | 96 |
| F03 | 1 | [63] | 8192 | 8192 | small128-v005 | 128/128/256 | 128/128/128 | 64 |
| F04 | 4 | [100, 200, 300, 400] | 8192 | 8192 | panel256-v006 | 256/256/128 | 128/128/128 | 192 |
| F05 | 4 | [63, 77, 111, 280] | 8192 | 8192 | panel256-v006 | 256/256/128 | 128/128/128 | 160 |
| F06 | 2 | [256, 256] | 256 | 4 | n4-cube-ub | 16/16/256 | 16/16/128 | 32 |

F01–F05保留原普通前向测试的全部shape与含义；F06是本轮用户新增实现case，不是上游测试，也不是旧研究大表中CLI默认编号F06。F06外部A[512,256]、B[2,256,4]、C[512,4]，各组M256。六case均FP16输入/输出、FP32累加/独立参考、trans_b=False、packed连续布局；关闭HF32、rtol=atol=1e-2、C预填NaN规则不变。没有head维或Attention语义。

默认route-policy=auto：单group且M≤128的宽N形状复用v005；其他宽N形状复用v006；用户精确F06有独立窄N路径。route-policy=panel256只强制宽N走v006，用于F01/F03同源码控制，F06仍走窄N路径。小case为原group/N/M线性调度，balanced/linear仅影响v006面板路径，实际使用值逐case记录，不把参数名当实际路由。

## 本轮修改及数学实现身份

grouped_gemm.py保留两个固定历史工厂：v005来源8718b41cea97436c08c742960648d3fa6498c266，v006来源d072fb366ef8403903277fe49d3937258732b724。除私有函数重命名，两工厂AST完全一致。最终F01/F03 DSL与v005一致，F02/F04/F05 DSL与v006一致；当前A重新lower后的五份C也与013/016冻结产物逐字一致。因此大case计算/缓冲/轮转未被P0改写，小case恢复的是完整v005 N/K路径，不能单独归因N变化。

tile_plan.py用同一个纯元数据策略供工厂、runner和采集器选择路线；run.py不再使用所有case共享的K/N，输入分配、参考、错误坐标、计时/FLOPs均取本case维度。原五case顺序和随机seed不变，F06追加到末尾。输出根的kernel_configuration现在包含route_policy及per_case，记录内也保存实际route、L1/L0、K/N、静态segments/group_plans/schedule。配置ID含policy；源hash仍覆盖六运行Python。父采集除检查源码/配置ID，还核对worker的sizes/K/N及实际路由，防止“auto”同名但执行不同分块。

## F06：窄N的单kernel路径

每个M16任务，group=task//16，row=task×16，32任务分配最多28 Cube及其AIV peers。A的M16×K256一次进入L1；B的K256×N4读取到已清零K256×N16的L1区域。K256分两个K128，每次Cube计算M16/N16/K128，FP32 C累加，仅首K片清零。N16填充列不计入有效工作量。

为保持外部N4 packed输出，不直接用不对齐的N4做L0C→GM写回：同一MIX kernel中L0C经Fixpipe以FP32 N16写入两AIV的UB，各收到8行；VF仅转换有效4列到FP16 UB，MTE3以8行×8字节、GM步幅8B/UB步幅32B写回。没有GM中间结果/额外workspace、第二个kernel、host输入运算或AICPU。Vector仅做类型转换和搬运，浮点矩阵乘全部在Cube；MFU仍按有效Cube运算和完整kernel事件时间计算，不把Vector峰值加进分母。

当前A旧版dual_copy不允许L0C FP32→UB FP16同时转换；第一次离线尝试明确拒绝，已改为FP32 UB+片上VF cast。含SimtVF的离线lower还需显式Ascend Target上下文，第二次检查发现后已在验证入口及F06实际compile分支绑定。第三次离线成功；这两个失败及其源码/输入已保留，未改编译器或共享安装。单kernel代码包含__mix__(1,2)，VF为内联调用而非额外GM kernel。

F06有效FLOPs=2×(256+256)×256×4=1,048,576；物理N16执行量约4,194,304 FLOPs，MFU不计这部分padding。整28核FP16 Cube标称378TFLOPS分母不按任务数/使用核数缩小。F06只有约1MFLOP，事件值包含完整launch/搬运/VF，不能用其低MFU直接断言实现质量或与大GEMM比较饱和度。

## 离线证据及未测项

| Case | L1 KiB | L0A/B各 KiB | L0C KiB | 每AIV UB字节 |
| --- | ---: | ---: | ---: | ---: |
| F01 | 192 | 64 | 64 | 0 |
| F02 | 256 | 64 | 256 | 0 |
| F03 | 192 | 64 | 64 | 0 |
| F04 | 256 | 64 | 256 | 0 |
| F05 | 256 | 64 | 256 | 0 |
| F06 | 16 | 8 | 1 | 768 |

当前A为既有Docker zcc / Python3.12.14 / TileLang0.1.15+cpu.git9630aad8，import为site-packages；没有安装、构建编译器、设备二进制编译、NPU或仿真执行。31项CPU回归、Ruff9文件check/format通过；原五case与F06全部lower到C/IR，最终DSL与已冻结lower输入一致。F01强制panel256、F06单L0槽、F06单stage三个控制另行lower通过。

原五case实际C逐字等同历史，复用对应地址/padding/K覆盖/槽释放证据。F06额外核查：A/B读取无跨组，L1 B物理N16全部初始化，两K128片覆盖K256且只首片清零；L0A/B双槽最大8192B、C1024B；FP32/FP16 UB区域不重叠，双AIV各8行，VF32线程恰好写有效4列，MTE3只读这些元素。枚举全部28核/32任务/两AIV后，512×4输出元素各写一次，最大地址恰好落在C末端；GM A总读256KiB、B总读64KiB（B在M块重复），输出4KiB。普通event ID均在0..7，Cube/Vector intra通道0/16/1/17单列，不误套8个普通flag限制。

这些是静态地址/布局/代码身份检查，不是设备数值或异步时序证明。v006原有A F02/F05 reverse-order loose告警保留；强制F01 panel256对未用a_bottom双版本有提示。原五case历史精度不能代替新runner/混合策略验收，F06还没有任何设备精度、耗时或MFU。不得把v005/v006历史时延填为v007新结果。

## 用户B机运行

六运行Python共同部署（grouped_gemm/run/tile_plan/check_l0b/collect_profile/benchmark_metrics），本轮没有增加运行依赖。先可无设备查看全部实际shape/路线：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --list-cases
```

单独新增F06验证及计时：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F06 --cores 28 --bench --output group3-results/v007-f06-bench
```

完整六case全部精度后计时（默认warmup5/repeat30/inner-repeat10，可显式调整）：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case all --cores 28 --bench --route-policy auto --output group3-results/v007-bench
```

小case同源码控制，先F01，可替换为F03或all；正式比较按同设备/同协议AB/BA：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F01 --cores 28 --bench --route-policy panel256 --output group3-results/v007-f01-panel256-bench
```

MFU/有效TFLOPS继续随median耗时打印并存JSON，按每case实际K/N计算；F06不使用8192或补齐N16作为有效维度。所有所选精度检查先于第一条计时样本。示例目录必须全新，失败保留result/traceback/源码/缓存。

采集仍支持完整五指标、独立仿真和plan-only；profile与bench互斥。例如仅生成F06上板计划（不调用设备/工具）：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F06 --profile device --profile-plan-only --output group3-results/v007-f06-plan
```

真实--profile device仍生成msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel；F06是单MIX入口，采集需核对Cube/Vector覆盖。先前v006的InstrProf丢包未在本轮修复，不把保存文件等同完整流水。所有实际上板和仿真仍由用户运行。
