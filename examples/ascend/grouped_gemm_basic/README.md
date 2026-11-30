# Ascend 950 基础 Group GEMM：v005

当前交付候选 **group3-v005**，按用户选择合并三项优化：

1. M块64→128，减少同组B随M块重复搬入L1。
2. 任务顺序group→N面板→M块，让消费同一B面板的M任务相邻，尝试改善L2复用。
3. L1一次搬入K256，拆成两次L0 K128计算，外层K搬入32轮、内层计算64个K128片。

v005只有离线检查，尚未上板或仿真。已验证实现仍为v004；[其MFU与访存分析](V004_FEEDBACK_ANALYSIS.md)保留，不能把父版性能填入v005。三项组合同时改变，后续测得整体变化也不能单独归因某一项。

固定五case、K=N=8192、28核、packed A/C与B[G,K,N]、FP16输入输出/FP32累加、原参考/容差不变。L0 M/N/K=128/128/128，L1 K256；完整/尾块静态M和compact pitch仍分开，padding每个L1 K轮初始化。L0A/B双槽，各64KiB；L0C64KiB；A离线L1占192～256KiB，容量512KiB。详情见[规格](IMPLEMENTATION_SPEC.md)及[V005实现与检查](V005_IMPLEMENTATION.md)。

部署五份运行Python：grouped_gemm.py、run.py、tile_plan.py、check_l0b.py、collect_profile.py。两个test_*.py为纯CPU测试。--l0-slots1、--stages1仅是同源码诊断控制，仍保留三项新机制，不等于历史v004。

## 用户B机运行

从仓库根目录运行；每次使用全新输出目录，已有目录会拒绝覆盖。

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --list-cases
python3 examples/ascend/grouped_gemm_basic/run.py --cores 28 --output group3-results/v005-check
python3 examples/ascend/grouped_gemm_basic/run.py --cores 28 --bench --warmup 5 --repeat 30 --inner-repeat 10 --output group3-results/v005-bench
```

所有所选case精度通过后才计时。参考逐组FP32 matmul关闭HF32再转FP16，rtol=atol=0.01，输出先填NaN。原始输入形状和seed不变。JSON分开记录编译、L0B范围、设备执行和精度，并保存五源码hash、静态M分段、group任务计划、实际核数和完整kernel配置。

事件耗时为每批10次调用平均，取30样本中位数，可能含host提交间隙；编译/分配/参考排除。可按需要指定warmup，包括0。正式父子比较应在同工具链/设备/频率与同批AB/BA下进行；当前没有v005实测MFU或收益。

## 上板详细流水

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --profile device --case F02 --cores 28 --kernel-name main_kernel --output group3-results/v005-profile-f02
python3 examples/ascend/grouped_gemm_basic/run.py --profile device --case F04 --cores 28 --kernel-name main_kernel --output group3-results/v005-profile-f04
```

外层命令保留`msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel --launch-count=1 --replay-mode=kernel --warm-up=0`。每case独立子进程，只调用一次目标而不跑benchmark；初始化与参考仍有辅助算子，依赖真实kernel名过滤。--case all会分别采五项；launch-count是最大匹配数，不是PMU重放次数。

工具帮助/版本在运行端检查，缺必需指标时保留错误并停止，不删减指标。B机父版已用msopprof26.2支持完整组合；仍以本次运行版本为准。可显式--profiler-command msopprof选择别名入口。

## 仿真或只生成计划

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --profile simulator --case F01 --kernel-name main_kernel --soc-version Ascend950PR_9579 --sim-timeout 60 --output group3-results/v005-simulator
python3 examples/ascend/grouped_gemm_basic/run.py --profile device --profile-plan-only --case F02 --output group3-results/v005-plan-device
```

仿真使用`msprof op simulator --aic-metrics=PipeUtilization,ResourceConflictRatio --soc-version=Ascend950PR_9579 --dump=true`，不传上板五指标。需要匹配模型/runtime/编译环境，开关交付不代表已验证仿真；完整case可能很慢，timeout单位分钟。计划模式只写命令/JSON，不调用工具、Torch、NPU或仿真。--profile与--bench互斥。

## 统一输出与回传

```text
RUN/
  collection.json
  profiler-help.txt
  profiler-version.txt
  profiles/device/F02/             # 或simulator/F01
    command.json
    profiler.log
    tool/                         # 原始CSV/bin/trace全部保留
    validation/result.json
    validation/F02-kernel.txt
    validation/cache/
```

文件有SHA256清单；失败保留退出码、traceback和部分数据，成功生成文件只标pending_review。目标命中、指标覆盖、全核流水、Insight/GET-RLS增强不由文件存在自动证明。既有v004采集PMU覆盖28核、PipeTimeline只覆盖6核，后续仍须核对。

回传整个RUN和普通benchmark目录。仓库已为group3-results的bin/aibin/o设置binary，并放行CSV、profiler.log及dump/aicore_binary.o，避免旧回传的换行损坏/漏传；不要重写清单来隐藏哈希变化。不要把采集重放/插桩时延或模拟周期当正式性能。

CPU测试：

```bash
python3 -m unittest discover -s examples/ascend/grouped_gemm_basic -p 'test_*.py'
```

A离线编译器9630aad8在F04/F05仍有reverse-order告警，最终flag范围/容量/pitch已检查，不能据此证明无竞争或死锁；B需重新编译并验证全部五case。本轮没有执行设备二进制编译、上板或仿真。
