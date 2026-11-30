# Group3 v008：仅F02尾波N细化

2026-11-30。父结果c5d95a69、父源码946d9303（v007），分析019-v007-feedback。用户已推送并要求继续优化，按017/019 P1单机制实施，不合并L1三槽/L0A驻留。用户B机运行；本机只做CPU与C/IR检查，无设备二进制、上板或仿真。

## 六case规格

| Case | G | 每组 M | K | N有效 | L1 M/N/K（逻辑消费范围） | L0 M/N/K | 28核任务数 |
| --- | ---: | --- | ---: | ---: | --- | --- | ---: |
| F01 | 1 | [64] | 8192 | 8192 | 128/128/256 | 128/128/128 | 64 |
| F02 | 3 | [64,128,256] | 8192 | 8192 | 前84张≤256/256/128；尾24张256/128/128 | 128/128/128 | 108 |
| F03 | 1 | [63] | 8192 | 8192 | 128/128/256 | 128/128/128 | 64 |
| F04 | 4 | [100,200,300,400] | 8192 | 8192 | 256/256/128 | 128/128/128 | 192 |
| F05 | 4 | [63,77,111,280] | 8192 | 8192 | 256/256/128 | 128/128/128 | 160 |
| F06 | 2 | [256,256] | 256 | 4 | 16/16/256（物理N16） | 16/16/128 | 32 |

六case数学语义、静态分组、FP16输入/输出、FP32 Cube累加与独立参考保持，trans_b=False、连续packed、非原地无workspace。F06外部A[512,256]/B[2,256,4]/C[512,4]，有效N4不因内部padding改为16。HF32关闭，rtol=atol=1e-2、NaN哨兵、原seed、全部精度先计时保持。

## 机制与地址映射

仅auto且sizes=(64,128,256)、K=N8192启用panel256-tail-v008。原96任务中前84张保留M≤256/N256，最后12张（group2、M256、N面板20..31）各拆两张N128，总108任务，三轮完整28核加最后24核。N128任务仍让同一B面板依次服务两M128，不拆M、不产生部分和或归并kernel。两子任务各读取完整M256的A，所以不能只描述B减量。

逻辑task t<84的parent=t；t≥84时parent=84+(t-84)//2，N附加偏移=(t-84)%2*128。共享纯CPU元数据规划与factory同一映射。轮转仍用原每轮双射算法，按新工作量选rotation=8，绝不跳过/重复task；28核最大逻辑input_row_units 1728→1600，这是字节模型，不是性能预测。其他核数只在最后余数r>0且2r≤launch时拆分，否则直接返回原v006工厂；16核控制无尾波，安全原路径。

| F02逻辑GM→L1载荷 | v007 | v008 | 差异 |
| --- | ---: | ---: | ---: |
| A | 224 MiB | 272 MiB | +48 MiB |
| B | 384 MiB | 384 MiB | 不变，M复用保持 |
| A+B | 608 MiB | 656 MiB | +7.89% |

这是源码逻辑载荷，不是实测HBM字节；每张尾任务Cube工作减半也不表示延迟减半。预期减少量化尾波代价，风险是A重复、分支/指令体积增长和局部缓存变化，收益由B配对结果决定。

## 物理缓冲与生命周期

宽/窄分支共享同一组物理buffer。L1仍按最大M256/N256/K128双版本分配256KiB；窄B只写有效N128，NZ领先K128使载荷位于该槽有效半区，MTE1只读这128列，不读取未初始化余半。没有宣称把整个混合kernel的L1降至192KiB。L0A/L0B各两槽64KiB，四C单版本共256KiB；窄分支只用两个C，仍共享最大容量。C累加仅K0清零，K64×128完整覆盖8192。

一份B到L1后分别由两个M消费者读入/使用，最后M消费完才能释放；宽路径还须第二N消费完才释放。A/B counter沿实际条件分支推进，两个L0槽生命周期独立；没有机械共用票号或手写新flag协议。生成IR的L1→L0A/B和MAD producer身份逐次静态核对，不能据此证明硬件异步时序无竞争。

## 检查证据与控制

36项标准库CPU回归、9 Python Ruff check/format通过。包含1..28核、balanced/linear、完整和partial wave双射、每组行/N128区域一次覆盖、K片/首片清C、逻辑字节、原参考容差及F06MFU。新增父子采集核对实际task_schedule，旧96任务不能冒充新108任务；route-policy=v007保持父版全case路由，panel256旧宽N强制控制仍保留，F06均不变。

六默认case离线lower通过，另F02 v007/slots1/stages1/cores16共四控制通过。A实际仍Docker zcc、TileLang0.1.15+cpu.git9630aad8，host_codegen/device_compile均False，未改安装/编译器。F01/F03/F04/F05/F06及F02-v007控制的最终生成C均与018对应文件逐字一致，三个历史数学工厂AST保持。F02实际动态L1/C各262144B，L0A/B各65536B，普通flag0..7。

实际F02设备IR的整数控制/地址/生产者身份枚举28核，覆盖3,670,016个half输出，每个行×N128区域恰写一次；A/B读取272/384MiB，不跨group，两个子N起点正确，所有累加器64个K128只首片清零，MAD共16384条、Fixpipe256次。没有执行任何浮点张量计算或硬件模型，属于静态地址检查。V008_OFFLINE_CHECK.json保存身份/容量/比较及限制，本地020保留完整IR/C和检查器。

A旧编译器在F05与F02父/诊断控制保留reverse-order loose警告；flag范围合法不证明时序安全。静态检查器初次缺少target/barrier元数据占位、Fixpipe N/M参数期望方向修正，CPU新增控制断言也已修正；这些为检查器问题，未放宽参考/容差。最终所有低成本检查通过。

lower后仅collect_profile追加实际task_schedule记录/错配核验、相关CPU测试变更；数学factory/planner/runner/metrics的字节hash未变。PRECHECK同时保存lower来源与最终六运行hash，不重写旧lower身份。v008设备编译、精度、耗时、TFLOPS/MFU、仿真全部not_run；历史v007测量不能冒用为v008。

## B机命令

六运行Python一起pull，无新增依赖；输出目录必须全新。先完整精度和计时：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case all --cores 28 --bench --output group3-results/v008-bench
```

F02同源码配对（A=auto新路径，B=v007父路径），AB/BA示例目录分开，协议默认warmup5/repeat30/inner-repeat10；MFU仍为整28核标称378，TFLOPS/MFU随耗时打印保存：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy auto --output group3-results/v008-f02-a1
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy v007 --output group3-results/v008-f02-b1
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy v007 --output group3-results/v008-f02-b2
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy auto --output group3-results/v008-f02-a2
```

需流水时独立采集，不与bench混跑：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --profile device --output group3-results/v008-f02-profile-device
```

保留msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel；可先加--profile-plan-only查看108任务实际分配，不调用Torch/设备/工具。回传完整result.json/源码生成物和所选profile目录。验收重点为全六case精度、F02配对事件与最慢核耗时，不以80.55μs核间差直接估算收益。v007三采集63hash匹配，但F02/F04指令流丢包，F05无该警告仍仅6核；本轮不改采集缓冲或重采。
