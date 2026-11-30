# v005三项组合实现与离线核验

父候选v004（源码676d3c23、结果183195e2），本轮起始HEAD435808dc。用户明确选择分析中的1/2/3合并，候选group3-v005；沿用code-only、用户B机运行及自动发布约定，不执行上板或仿真。

## 实现

| 项目 | v004 | v005 |
| --- | --- | --- |
| L0 M/N/K | 64/128/128 | 128/128/128 |
| L1 K搬入 | 128，64轮 | 256，32轮，每轮内两个K128子片 |
| 任务顺序 | group/M/N，N内层 | group/N/M，M内层 |
| L0A/B | 双counter版本 | 双counter版本，时钟按内层K128 epoch推进 |
| L1所有权 | 每K128轮 | 外层K256轮，保留到两次内层读取结束 |
| case、布局、dtype、精度 | 五case、packed、FP16/FP32 | 全部保持 |

group计划按每组ceil(M/128)建立任务区间，局部编号local=task-task_begin，m=local%m_tiles，n=local//m_tiles。完整/尾M继续静态分段，row按该组已知起点和M块编号确定。该顺序让相同B面板的消费任务相邻，未在不同核之间共享L1/B，也不保证实际L2命中已改善。

L1 GM搬入使用K256；外层T.Pipelined(32)，内层T.Pipelined(2)每次只装载L0 K128。a_l1/b_l1的owner为外层，L0A/B为内层；counter必须不同。clear_accum仅kt*2+sub_k==0成立一次，不能在每个K256轮或其两子片都清零。尾行padding在每个L1外层epoch清零整个K256范围，覆盖两个子片。

预计BM128减少F02/F04 B逻辑读取约42.86%/44.44%；K256再减少外层copy发射次数，不自动再减payload。A的连续K读取宽度变为512B，B每行N128仍256B。任务顺序只针对复用距离。三个机制同时改变，后续只评价组合总效果，不单独归因。

## 实际离线证据

15项CPU测试通过：独立group/N/M枚举与实际计划对照、五case和127/128/129等边界每输出行唯一归属、28核persistent无漏/重、静态尾M、非法元数据、32×2 K覆盖和唯一清acc、原case/容差不变，以及完整上板指标/仿真指标/计划模式/失败文件保留等采集回归。采集worker新增配置身份一致性检查，避免同源码不同配置混用。

现有Docker Ruff0.14.14 lint/format通过，7 Python文件。五case在A实际TileLang0.1.15+cpu.git9630aad8离线lowering通过，禁用host_codegen与device_compile；额外F02的slots1/stages2、slots2/stages1控制也离线通过。

| case | L1动态池 KiB | L0A KiB | L0B KiB | L0C KiB | 静态尾M/pitch |
| --- | --- | --- | --- | --- | --- |
| F01 | 192 | 64 | 64 | 64 | 64/4 |
| F02 | 256 | 64 | 64 | 64 | 首组64/4，其余完整128/8 |
| F03 | 192 | 64 | 64 | 64 | 63/4 |
| F04 | 256 | 64 | 64 | 64 | 100/7、72/5、44/3、16/1 |
| F05 | 256 | 64 | 64 | 64 | 63/4、77/5、111/7、24/2 |

各scope只有一个实际pool，各分支共用；L1≤512KiB、L0A/B各≤64KiB、L0C≤256KiB。L0A/B双槽偏移均16384 half=32KiB，最大结束65536B。静态L0A目标pitch=ceil(M/16)、MAD M、FIXP源stride=ceil(M/16)*16一致，保留避免旧尾块错误的约束。

生成代码逐case核对：GM A宽K256、GM B行K256/N128；L1→L0A的K子片offset sub_k*8，物理源M pitch8；L1→L0B的K子片offset sub_k*8、源K pitch16而L0 pitch8；MAD K128。外层32/内层2，L1/L0使用不同counter，首子片等待L1 ready、末子片后才release给MTE2，最终硬件flag范围[0,8)。这些是静态证据，不是时序/数值的实卡证明。

证据在项目013：offline/、controls/、lowered-inspection.json、pipeline-check.json、slot-and-flag-check.json、cpu-tests.log、lowering-attempt1.log。A在F04/F05仍有MTE2↔MTE1 reverse-order loose告警；最终编号合法不能保证无竞争/死锁，B实际编译器不同，须完整重验。没有修改编译器/CANN或用户作业。

## 交付与待测

v004实测仍保留在规格r7，v005设备编译、精度、性能、MFU与采集全部未运行。不要以父版数据填v005。用户先run.py --output新v005-check验证全部五case，再--bench正式计时，随后独立--profile device采F02/F04；采集与事件性能分开，目录及完整五指标入口沿用README。

输出仍接受A[sumM,K]、B[G,K,N]、C[sumM,N]，没有输入预转置、额外padding ABI、host/AICPU数值回退或多kernel。源码/API保持五case K=N8192；该候选K要求整除L1K256，N整除128。本轮只交付用户选定的一个组合版本，等待回传再分析。
