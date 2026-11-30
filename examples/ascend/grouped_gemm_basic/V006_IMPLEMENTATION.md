# Group3 v006：L1 256×256×128，L0 128×128×128

日期2026-11-30。用户明确采用该L1/L0规格，减少B重复搬运并改善完整块/尾块核间分配。父提交fb5df05d3d0436d93efdc9ce2bf4459e20e7a2ed，已验证数学候选仍v005；v006仅完成本地编写/离线检查，上板与仿真均not_run，未测性能或MFU。没有更改编译器、CANN、Python安装或其他用户作业。

## 语义和面板内数据流

五case沿用上游普通前向测试，K=N=8192，静态组长、packed A[ΣM,K]/B[G,K,N]/C[ΣM,N]，FP16输入输出/FP32累加；原独立参考、关闭HF32、rtol=atol=1e-2、输出NaN哨兵和所有所选精度先于计时不变。计时/MFU口径继承015：事件批次均摊、默认warmup5/repeat30/inner-repeat10，整28核FP16 Cube标称378TFLOPS，不按launch缩峰值。

每个任务是同group的M256/N256输出面板。每K128轮：A上/下M128分别GM→L1，B[K128,N256]一次GM→L1；按N128拆成两个L0B子块，每个L0B子块依次供上/下M128使用，再释放该B槽。A的L1内容在两个N子块间复用；A的L0内容按M消费者流动，优先复用L0B。L1 A物理表达为两个独立M128区域，避免尾M compact布局相互干扰，逻辑上仍是一份M256×K128面板。无host预转置、输入padding张量、额外kernel或AICPU输入计算。

完整面板有c00/c01/c10/c11四个独立128² FP32累加器，跨64个K128片保留，只有kt==0清零；逐子块写回后才复用。四份合计256KiB，因此C明确固定单版本，不能再开C双缓冲。单M面板只使用两个C子块；不存在的下半M不读不写，尾M的16行NZ padding在每个K epoch按实际物理步幅清零。每个copy/MAD/FIXP使用匹配compact pitch。

L1 a_top/a_bottom/b_l1明确为两版本counter、在K循环推进；L0B的counter在N子块循环推进，含两个M时L0A的counter在M消费者循环推进。生成C确认B的M→MTE1释放在mh==1之后，A每个M消费者后释放；B的两个M消费期间槽位不改变。单M路径两L0流可被编译器合并counter，这是生成代码检查覆盖的分支。版本计数按buffer生存期分别管理，不能机械共用M/N计数。

## 实际物理分配与检查

A机实际TileLang0.1.15+cpu.git9630aad8，import来自/usr/local/python3.12.14/lib/python3.12/site-packages/tilelang/__init__.py。禁用host_codegen/device_compile，未生成设备二进制、创建NPU张量或执行仿真。输入DSL与最终运行源码重建结果逐字一致；源码清单六文件包含benchmark_metrics.py。

| Case | L1 KiB | L0A双槽 KiB | L0B双槽 KiB | L0C KiB | 最终event范围 |
| --- | ---: | ---: | ---: | ---: | --- |
| F01 | 192 | 64 | 64 | 128 | [0, 1] |
| F02 | 256 | 64 | 64 | 256 | [0, 6] |
| F03 | 192 | 64 | 64 | 128 | [0, 1] |
| F04 | 256 | 64 | 64 | 256 | [0, 7] |
| F05 | 256 | 64 | 64 | 256 | [0, 6] |

容量上限L1=512KiB、L0A/B各64KiB、L0C=256KiB。完整面板L1两版本合计2×(128×128×2 + 128×128×2 + 128×256×2)=256KiB。F01/F03下半A/C未用而被去掉，实际L1/C为192/128KiB；编译器对未用a_bottom的两版本请求有提示，不表示使用了该缓冲。

24项CPU回归、Ruff9文件check/format通过；五case成功lower。独立解析实际C的分支/循环与地址，检查全部28核的GM边界、输出唯一覆盖、M16 padding逐K初始化、L0槽地址、四C的K128连续覆盖和首轮清零、copy/MAD/FIXP pitch；B槽每次覆写前等待许可、释放前已完成所有M消费者。四个故意错误的C变体（提前释放B、错误B列偏移、错误首K清零、漏padding清零）均被拒绝。它是静态符号地址/依赖检查，没有数值执行或硬件异步时序模型，不能证明无竞争/死锁。完整证据见V006_OFFLINE_CHECK.json及本地016记录。

同源码F04 --task-order linear、F02 --l0-slots 1、F02 --stages 1也成功lower。A旧编译器对F02/F05及两个F02控制仍有MTE2↔MTE1 reverse-order loose警告；最终event范围合法不消除此风险。B实际编译器与A不同，必须重新编译并验证全部五case。

## 新粒度的负载分配

F04每组M256面板数为[1,1,2,2]。线性28步长仍可让同一核反复处理相同M位置，所以在每轮28张ticket内做循环置换；最后一轮按实际剩余ticket数量取模。

```text
wave = ticket // launch_cores
start = wave * launch_cores
width = min(launch_cores, total_tasks - start)
task = start + (ticket - start + wave * rotation) % width
```

每轮都是区间内的循环置换，因此完整双射，不要求rotation与28互质。每轮任务集合不变，保留group/N面板邻近的工作集，不跨轮额外打散B。静态元数据阶段搜索rotation=0..launch-1：每张任务的输入请求为2K×(valid_M+256) bytes，以最大单核输入量为主目标、输入量平方和为次目标、最大M16执行量为再次目标；最后以较小rotation打破相同评分。只读取shape，不读取输入张量，模型不依赖B机测量。

| Case | 每组 M | M256 面板数 | N256任务数 | 轮转步长 | B逻辑读下降 | A+B逻辑读下降 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| F01 | [64] | 1 | 32 | 0 | 0.00% | 16.67% |
| F02 | [64, 128, 256] | 3 | 96 | 26 | 25.00% | 36.67% |
| F03 | [63] | 1 | 32 | 0 | 0.00% | 16.49% |
| F04 | [100, 200, 300, 400] | 6 | 192 | 19 | 40.00% | 44.39% |
| F05 | [63, 77, 111, 280] | 5 | 160 | 9 | 16.67% | 30.29% |

F04的linear→balanced最大输入行等价单位3372→3048（约9.61%），最大M16计算行1600→1280；F05最大输入2555→2309，M16行1024→784。F02最大输入1728不变，26步轮转由次目标选出；F01/F03所有任务同重，选择rotation=0。详细28核任务和模型见V006_SCHEDULE.json，--bench的result.json每case也保存panel_schedule。

用户指出的core3/7/11/15/19/23/27提前完成现象是待B实测复核的调度问题。本轮没有将约101μs差值当可回收收益，也没有声称现有只覆盖6核的PipeTimeline呈现了全部28核流水。验收看28核PMU/CSV的最慢核时长、分布及整体事件耗时；模型改善不等于实测时长下降。

## 搬运模型、收益与风险边界

上表相对v005的源码逻辑载荷。F04 A从1000→500MiB，B从1280→768MiB，输入总量2280→1268MiB（下降44.39%）。N256让A复用两次，M256让B复用两次，K粒度256→128不单独减少字节。它不是实际主存流量或预测加速比；缓存命中、MTE调度和同步开销仍影响结果。

F01/F03任务数64→32，仅28核时有4个核需做第二张任务。以有效M64为例，最大单核逻辑输入行单位由旧v005的3×(64+128)=576变为2×(64+256)=640，尽管总载荷减少，最慢核可能反而更慢。此次坚持用户指定L1N256，不偷偷切回N128；必须看全五case回归。若小case退化，下一次根据真实结果再决定专用路径。

## 用户B机运行与回传

拉取fork/group3最新源码，六运行Python共同部署。所有命令使用全新目录，保存完整终端日志。默认balanced，完整五case先精度再计时，MFU随耗时输出并存JSON：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case all --cores 28 --bench --task-order balanced --output group3-results/v006-bench
```

在五case精度通过后，同分块线性调度控制帮助区分面板复用和任务轮转；保持同设备/工具链/计时参数，正式比较按AB/BA配对：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F04 --cores 28 --bench --task-order linear --output group3-results/v006-f04-linear-bench
python3 examples/ascend/grouped_gemm_basic/run.py --case F04 --cores 28 --profile device --task-order balanced --kernel-name main_kernel --output group3-results/v006-f04-profile-device
```

上板命令仍包含msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel；profile与bench独立，原CSV/bin/trace统一留在输出目录。--task-order会传给子进程，配置身份及六源码hash必须一致。仿真开关保留，本轮未执行。原timeline.bin.*二进制属性保留，不恢复v005 F02已有损坏文件。

回传全五case result.json/生成C/cache及所需完整profile目录。先核验新候选源码、五case精度、事件样本与采集原始hash，再比较v005事件指标和新linear控制，更新规格性能表。v006的耗时/TFLOPS/MFU目前均not_run，历史v005有效性能表保留。
