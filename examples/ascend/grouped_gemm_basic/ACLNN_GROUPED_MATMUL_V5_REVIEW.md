# aclnnGroupedMatmulV5：Ascend950 FP16实现与Group3迁移评估

核查日期2026-12-03。官方仓库固定修订`6a038b4f4402af799424fd0c4064bf29da640890`；Group3当前源码`68c05088`，包括后续新增/修复的F07。项目STATE此前只记录至v009六case，不能当成当前源码规格；本报告按实际七case核对。只分析，不改数学内核，不新跑设备/仿真，不能给出官方对本实现的实测加速比。

## 1. 先确定我们对应哪条路径

V5是分组GEMM接口，不是一种固定tile的kernel。对应当前实现的是DAV_3510/Ascend950、FP16×FP16→FP16、FP32累加、M轴分组、无bias/激活的非量化路径。它没有Attention head或独立sequence语义，M可表示每专家token数。

| 我们的输入 | V5对应表达 |
| --- | --- |
| packed A[ΣM,K] | 单个x tensor，放在长度1的TensorList中 |
| B[G,K,N] | 单个三维weight tensor，放在长度1的TensorList中 |
| C[ΣM,N] | 单个输出tensor，splitItem=2或3均表达单输出 |
| 静态sizes | groupType=0；groupListType=1传各组M，或type=0传累积和 |
| 无bias/scale/激活 | 对应optional为空、actType=0 |

这些是接口映射建议，未执行ACLNN；groupList需符合其device tensor等接口约束。我们的分组在编译期固定，官方还要处理运行时组长、空组、多Tensor、转置和量化等，不能把它的动态开销或通用调度原样照搬。

## 2. 实际调用链

```text
aclnnGroupedMatmulV5GetWorkspaceSize
  → 边界/shape/dtype/转置检查 + GetWorkspaceSizeCommon
  → GroupedMatmul算子执行计划
  → Host Tiling：DAV_3510 + FP16同类型 → GroupedNoQuantMatmulTiling
  → grouped_matmul_apt.cpp 非量化入口
  → GroupedMatMulKernel<ND,ND,NONE>
  → Blaze GemmUniversal + BlockSchedulerGmmNoQuant + BlockMmad + EmptyEpilogue
aclnnGroupedMatmulV5
  → CommonOpExecutorRun(workspace, executor, stream)
```

V5第一段构造执行计划/计算workspace，第二段提交executor；名字叫V5并不表示每个版本独有一套Cube内核。来源：[API入口与执行](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_api/aclnn_grouped_matmul.cpp)、[平台/精度分派](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_host/op_tiling/grouped_matmul_tiling.cpp)、[设备外壳](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_kernel/arch35/non_quant/grouped_matmul_kernel_arch35.h)。

重要范围：设备外壳引用`blaze/...`，这些具体头文件不在本次官方Git树；CMake的BLAZE路径指向OPTENSOR_SOURCE_PATH/include/blaze。本机已有CANN9.3.0头文件可补充调度机理，但不能冒充6a038b4f匹配依赖。以下明确区分“官方仓库直接证实”和“本地依赖辅助证据”。[依赖路径](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/cmake/variables.cmake)

## 3. 官方Host tiling真正做了什么

### 3.1 L0大小由容量反推，而非固定128³

`CalBaseMMTiling`先以默认N256计算：`baseK=floor16(L0B/(2*N*sizeof(FP16)))`；再按L0A双槽和L0C容量计算M，M上限256。若代入本项目64KiB L0A/B、256KiB L0C，则初始L0为M256/N256/K64。它和我们128/128/128不是同一种形状，不能说官方也是固定128³。

`CalL1Tiling`预算A/B的L1份额，计算stepKa/stepKb并使大步长成为小步长整数倍；最终传入`kL1=baseK*max(min(stepKa,stepKb),1)`。在上述512KiB L1、无bias、初始M/N256情景，公式可得到K_L1=256。这只是Host公式代入、尚未经过后续L0C/小矩阵调整，更不是跑出了官方最终tiling。设备外壳明确`l1Stages=2`，不能把stepKa/stepKb误解成我们三个物理槽，也不能宣称外壳向BlockMmad传入了独立的A/B K深度。[L0/L1公式](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_no_quant_matmul_tiling.cpp)、[字段填充](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_no_quant_tiling_base.h)、[设备参数](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_kernel/arch35/non_quant/grouped_matmul_kernel_arch35.h)

### 3.2 核数与尾波联合选择

`usedCoreNum=aicNum`取设备实际核数；`FormulateBasicBlock`在块数不足时沿M/N缩小，并16对齐，目标是提供并行任务；`CalcTailBasicBlock`按最后不完整波的任务数计算M/N拆分数。注意本次Host调用链：额外尾拆分计算位于单组路径等条件分支，多组M分组不是一律自动计算mTailCnt/nTailCnt。不能宣称我们F02的多组尾波拆分“官方已完全实现同样逻辑”。[分块与尾波算法](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_no_quant_tiling_base.cpp)、[生效分支](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_no_quant_matmul_tiling.cpp)

### 3.3 B的L2策略是有条件的

`SetDisableL2Cache`先比较A+B+C工作集与实际l2Size，再检查B内维/搬运尺寸128字节对齐或NZ，最后传weightNoL2Cache。不是所有GEMM都绕过L2。当前官方外壳能证实flag被传入，但具体cache指令在外部依赖中。

本地CANN9.3.0的`SetWeightL2CacheHint`还要求`mL1 > 当前组M`才disable，否则normal：其动机是组内只有一个M块时减少流式B挤占缓存；同组多个M块仍可能复用B。我们还需使用TileLang当前copy cache hint API、检查实际生成指令并上板对照，不能直接改寄存器或无条件给B bypass。[官方Host cache条件](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_no_quant_matmul_tiling.cpp)

### 3.4 L0C双缓冲需谨慎解读

Host有`SetL0cDbTiling`/`EnableL0cDbTiling`，涉及FP16/BF16、M/K/N及容量条件；后者记录L1 M/N并把L0 N减半。**但本修订基类dbL0C_初始化1，已读两Host实现未发现赋2；FillMmTilingData将该值写入mmTilingData.dbL0C，设备外壳又将其传给l0cStages。** 因此外观注释“开启ping-pong”不等于此路径已生效。外部匹配版本Blaze可能有进一步逻辑，未取得就不下整体故障结论。本地9.3 BlockMmad仅在l0cStages>1时置enableL0cPingPong_，是辅助证据而非当前官方运行证明。[判定/改N的实现](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_no_quant_tiling_base.cpp)、[默认值与字段](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_no_quant_tiling_base.h)、[参数转发](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_kernel/arch35/non_quant/grouped_matmul_kernel_arch35.h)

## 4. 主循环/调度的辅助证据（不是同版本证明）

本地CANN9.3.0 Blaze快照显示：GM→L1按较大K_L1搬运，再循环切K_L0；L0A/B交替；只首个K片清C，最后K片更新UnitFlag并最终一次写回。调度器使用持久任务区间，跨group延续起始核；小M窗口内按N遍历，跨窗口蛇形，末波可展开子块。这不是已经确认的全局原子抢任务队列，也不能从名字ASW推导为动态work-stealing。

这些原则可迁移到TileLang；我们已有persistent、group/N/M顺序、B跨两M共享、L0双槽、首K清零，不能重复包装成新优化。F07每组只有一个M tile时，M窗口扫描近似退化为按N走，我们的顺序已接近，新增swizzle未必有收益。依赖快照路径/哈希与官方源身份分别保存在EVIDENCE.json。

## 5. 按当前七case评估迁移

| 优化点 | 当前版本差异 | 适用case/优先级 | 验收边界 |
| --- | --- | --- | --- |
| L1大K搬运→多个L0小K | F01/F03已有K256；F07仍K128 | **优先F07：L1 K128→256，L0 K128保持** | 两槽L1预计192→384KiB，K_L1轮数56→28；实际C/IR确认 |
| 条件B cache bypass | 我们B走默认cache策略 | F07优先独立对照，F01/F03其次 | 先确认L2容量/对齐/GM读取与命中绝对量，不能只看命中率 |
| 末波细分/核数感知 | F02已有108任务尾N128；F07为512任务 | F07可后续末8张N256拆16张N128 | B总量不变、A多14MiB；总任务520，检查全覆盖/最慢核 |
| 不同形状选择不同tile | 已有小M、面板、窄N、均匀F07四类路线 | F01–F07都保留分路 | 不用单一256³压所有shape |
| L0A片上驻留服务两个N | 当前F07 A在nh循环重复装L0A | F07或完整面板次级实验 | 只减少L1→L0，不减GM输入；重新核对槽生命周期/预取竞争 |
| L0C ping-pong/提前写回 | F02/F04/F05四C合计256KiB已满 | 可评估F07，不能给满面板直接翻倍 | F07当前C128KiB，双份才有256KiB空间；仍需真实重叠证据 |
| 运行时groupList调度 | 我们sizes编译期静态；F07已统一专家body | 未来动态M需求才迁移 | 不为优化静态case引入不必要元数据开销 |
| NZ输入/量化解包/激活融合 | 改外部布局/精度/语义 | 本轮不直接迁移 | 若改契约需计完整转换/调用链成本 |

### 建议下一次具体实现：只改F07的L1 K粒度

维持M128/N256、L0=128/128/128、两槽L1/L0和单一专家body，先把K_L1改256。每个L1 K片拆两个K128，各自继续服务两个N128；只在kt=0且sub_k=0时清C，最后子K/最后N消费者之后才释放L1。K7168可整除256；预计每task的GM→L1逻辑copy调用从112降56，输入payload不变；这不是预测加速比，实际DMA可能进一步拆分。

| F07模型 | 当前 | 建议单实验 |
| --- | ---: | ---: |
| L1 M/N/K | 128/256/128 | 128/256/256 |
| 双版本L1 | 192KiB | 384KiB |
| L0A/B各 | 64KiB | 64KiB |
| L0C | 128KiB | 128KiB |
| K_L1迭代 | 56 | 28 |
| 任务数/顺序 | 512，原顺序 | 不变 |

M256/N256完整面板若也改K256且双版本，L1将达512KiB，不能把F07的384KiB预算套过去；更不能叠加当前F02三槽而变768KiB。F06 N4的片上padding/UB写回是特殊路径，保留不动。

F07 B完整大小1792MiB；A输入本体56MiB、C32MiB，不代表每次逻辑搬运只有这些字节。当前16个N panel会重复读A，逻辑A896MiB+B1792MiB=2688MiB。尾波N细分只多14MiB A（约总输入0.52%），但每张任务存在固定开销，不能直接换算成速度。

## 6. 不应直接照搬的结论

- V5不是“更高版本所以默认更快”，也不是所有优化都适用于950 FP16。
- tuningConfigOptional的token预期参数在本修订950约束中写“当前无场景使用”，量化/A2/A3条款不能当作950非量化的调优旋钮。
- groupType=2表示输入问题在K轴分组，不等于为了增加并行度而对同一GEMM做Split-K归并；本项目不能凭此引入额外GM部分和/原子写回。
- L1 stage数、K搬运跨度和L0缓冲槽是不同维度；官方外壳l1Stages=2，不能据此认为我们三槽策略已获官方性能背书。
- 外部NZ预转换若需要新kernel/GM流量，必须计入完整算子边界，不能只报预转换之后的GEMM时间。

## 7. 下一步验证与本轮交付边界

本轮已完成源码评估、文件/依赖身份与算术预算核查；没有移植新kernel。建议先F07 K256单实验，再单独cache策略、末波细分，保留F07 K128同源码控制。用户B机先精度、后同批AB/BA事件/MFU；有trace则按既定规则逐case独立HTML/PNG并保留历史。F02三槽仍需现有auto/v008配对，不能用本报告替代尚缺的性能证据。

后续编写检查应覆盖全部七case、F07统一专家body避免编译展开、28核、L1/L0实际容量、K与尾块/pitch、最后消费者释放/flag及输出双射。现有参考/容差/FP16/FP32累加和378标称MFU口径不变。不连接B机、不运行仿真；只迁移算法思路，若实际复用原代码还须遵守原仓库License。
