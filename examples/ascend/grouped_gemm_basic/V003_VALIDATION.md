# group3-v003 离线验证记录

父候选group3-v002，失败结果提交f0a6c330。F02生成代码三份L0B各32KiB合计96KiB，第三份超过64KiB总容量；v003所有静态segment共用每核L1/L0缓冲区，保留静态尾M、显式compact pitch和逐K padding初始化。

新增check_l0b.py，编译后首次设备调用前检查当前FP16 L1→L0B目的范围；无法解析地址时停止。只检查此路径，不证明其他资源或同步安全。runner分别保存compilation、l0b_resource_check、execution和accuracy。

| 检查 | 结果 |
| --- | --- |
| 10项CPU回归 | 通过：五case/比较器不变、任务覆盖、边界/非法参数、静态尾块、CLI/语法、真实v002 F02越界拒绝、历史F01/双槽地址样例/未知语法 |
| 现有Ruff0.14.14 lint/format | 四个Python文件通过 |
| A机离线lowering | 五case通过；实际TileLang0.1.15+cpu.git9630aad8，禁用host codegen和device compile |
| 实际IR分配 | 五case均仅一套L1动态池80KiB、L0A16KiB、L0B32KiB、L0C32KiB，在对应容量内 |
| 生成代码地址/pitch | L0B目的范围[0,32768)B；所有分支L0A/MAD/FIXP静态pitch一致 |
| B机设备编译/执行/精度/性能 | 尚未运行；最近B编译器为de7cb70e，与A不同 |

上述检查不能替代B机验证，没有实测MFU、加速比或最佳候选结论。本轮未启用大L1拆两次L0或L0双槽优化；双槽地址样例只是边界检查器的回归。

部署全部四个Python文件，按README先F02 --cores28，再完整五case，使用v003新结果目录。全部精度通过后才计时；回传result.json、生成的Fxx-kernel.txt及完整日志。详细冻结源码与证据保存在项目记录runs/006-v003-shared-l0/。
