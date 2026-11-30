# group3-v003 验证记录（含B机回传）

父候选group3-v002，失败结果提交f0a6c330。F02生成代码三份L0B各32KiB合计96KiB，第三份超过64KiB总容量；v003所有静态segment共用每核L1/L0缓冲区，保留静态尾M、显式compact pitch和逐K padding初始化。

新增check_l0b.py，编译后首次设备调用前检查当前FP16 L1→L0B目的范围；无法解析地址时停止。只检查此路径，不证明其他资源或同步安全。runner分别保存compilation、l0b_resource_check、execution和accuracy。

| 检查 | 结果 |
| --- | --- |
| 10项CPU回归 | 通过：五case/比较器不变、任务覆盖、边界/非法参数、静态尾块、CLI/语法、真实v002 F02越界拒绝、历史F01/双槽地址样例/未知语法 |
| 现有Ruff0.14.14 lint/format | 四个Python文件通过 |
| A机离线lowering | 五case通过；实际TileLang0.1.15+cpu.git9630aad8，禁用host codegen和device compile |
| 实际IR分配 | 五case均仅一套L1动态池80KiB、L0A16KiB、L0B32KiB、L0C32KiB，在对应容量内 |
| 生成代码地址/pitch | L0B目的范围[0,32768)B；所有分支L0A/MAD/FIXP静态pitch一致 |
| B机设备编译/执行/精度/性能 | 009已接收d42ec933结果：五case全通过，全部性能样本完整；实际B编译器和runner为9b742cd4 |

上述A机离线检查与本次B机结果分别保留。实测事件耗时、有效吞吐及标称峰值MFU见IMPLEMENTATION_SPEC.md；父版无有效计时，不报告加速比或最快适用标杆结论。本轮未启用大L1拆两次L0或L0双槽优化；双槽地址样例只是边界检查器的回归。

部署全部四个Python文件，按README先F02 --cores28，再完整五case，使用v003新结果目录。全部精度通过后才计时；回传result.json、生成的Fxx-kernel.txt及完整日志。详细冻结源码与证据保存在项目记录runs/006-v003-shared-l0/。

009结果已核验三次运行、14个Git blob、四Python源码及生成代码哈希和150个正有限计时样本，均值/中位数复算一致。用户确认008忘记拉分支，旧报错不计入v003失败。完整新证据在项目runs/009-v003-results/，机器可读数据见performance-v003.json。
