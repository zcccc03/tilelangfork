# Ascend 950 基础 Group GEMM：v004

当前候选 **group3-v004**，父版本v003已完成五case精度及性能验证。v004只做一轮优化：固定L0A/L0B双版本，让下一轮MTE1搬运有机会与当前Cube计算重叠。tile64×128×128、K=N=8192、28核、FP16输入/输出、FP32累加、packed布局和原容差不变。静态尾M、显式compact pitch、逐K padding初始化及共享工作区保留。

v004已由用户完成五case上板精度与性能验证，结果固定183195e2、源码676d3c23；未运行仿真。新MFU、采集证据与下一轮访存方案见[V004_FEEDBACK_ANALYSIS.md](V004_FEEDBACK_ANALYSIS.md)和规格r6。`--l0-slots 2`为默认候选，`--l0-slots 1`为同源码控制配置，两者JSON有独立configuration_id；单槽控制不自动视为与历史v003二进制完全相同。

必须共同部署五份运行源码：grouped_gemm.py、run.py、tile_plan.py、check_l0b.py、collect_profile.py。test_collect_profile.py是纯CPU回归。规格与v003实测数据见[IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md)，本轮分析/资源/未测项见[V004_ANALYSIS.md](V004_ANALYSIS.md)。

## 正确性与性能（用户B机运行）

从仓库根目录运行，输出目录必须全新；下列目录已用过时换新名字。

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --list-cases
python3 examples/ascend/grouped_gemm_basic/run.py --cores 28 --l0-slots 2 --output group3-results/v004-check
python3 examples/ascend/grouped_gemm_basic/run.py --cores 28 --l0-slots 2 --bench --warmup 5 --repeat 30 --inner-repeat 10 --output group3-results/v004-bench
```

全部所选case精度通过后才计时；独立FP32参考关闭HF32，输出转FP16，以rtol=atol=0.01判定，输出先填NaN。编译后、首次设备调用前检查当前FP16 L0B目的范围，未知语法停止。JSON分别保存编译、边界检查、执行和精度结果及五源码哈希。

事件时间为每批10次调用的平均，报告30样本中位数，可能包含host提交间隙。采集重放/插桩耗时不用于该表。后续正式比较在同编译器、同设备/频率和协议下以slots1/2作AB/BA对照；目前没有v004收益数字。计时次数可按本次需要指定，包括warmup0，不强制额外预热。

## 统一上板流水采集

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --profile device --case F02 --cores 28 --kernel-name main_kernel --output group3-results/v004-profile-device
```

每case由独立外层进程使用无shell argv运行：

```bash
msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel --launch-count=1 --output=CASE_DIR/tool --replay-mode=kernel --warm-up=0 python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --l0-slots 2 --output CASE_DIR/validation
```

`--case all`会按顺序分别采五case，各自有独立tool/validation/cache。正常使用先跑完整精度，再采代表case；采集子进程只调用一次目标，不运行benchmark或Python预热循环。初始化与参考仍有辅助算子，依靠真实kernel名过滤；`main_kernel`来自当前生成源码。过滤可能是前缀匹配，实际命中/核覆盖须核查原始报告；launch-count是最大匹配数量，不表示PMU重放次数。

在执行应用前保存并检查本机profiler --help，要求完整五指标和所需开关；不支持则保存错误并停止，不删去指标。A机所查帮助未列PipeTimeline/Occupancy；本轮B机msopprof26.2.0已支持并回传完整五指标视图。每次仍检查实际运行端版本。可用`--profiler-command msopprof`选择等价入口；不会自动改变指标。

## 仿真采集开关

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --profile simulator --case F01 --cores 28 --kernel-name main_kernel --soc-version Ascend950PR_9579 --sim-timeout 60 --output group3-results/v004-profile-simulator
```

生成`msprof op simulator --aic-metrics=PipeUtilization,ResourceConflictRatio --kernel-name=main_kernel --launch-count=1 --soc-version=Ascend950PR_9579 --dump=true --timeout=60 ...`。仿真和上板指标不同，完整五指标组不传给simulator。需要匹配的CANN/runtime/模型与编译环境；开关实现不代表该环境已经验证。全尺寸仿真可能很慢，timeout单位分钟，保留所有部分输出；不把仿真周期或墙钟当实卡耗时。

原始dump/trace整体保留。本入口不自动拼接不同launch，也没有声称已完成GET/RLS增强、Insight导入或覆盖验证。未来若增强trace，沿同次dump按ascend950-simulation skill另存输出并记录依据。

## 只生成采集命令（零设备调用）

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --profile device --profile-plan-only --case F02 --output group3-results/v004-plan-device
python3 examples/ascend/grouped_gemm_basic/run.py --profile simulator --profile-plan-only --case F01 --output group3-results/v004-plan-simulator
```

计划模式只使用Python标准库，写command.json和collection.json，不运行profiler --help、编译、Torch、NPU或仿真。`--profile`不能与`--bench`混用。

## 输出与回传

```text
RUN/
  collection.json                  # 配置、源码hash、完整argv、各case回执
  profiler-help.txt                 # 实际执行模式保存
  profiler-version.txt
  profiles/device/F02/              # 或 simulator/F01；每case独立
    command.json
    profiler.log
    tool/                          # 原生profiler全部输出，保留原始目录树
    validation/result.json
    validation/F02-kernel.txt
    validation/cache/
```

原始tool文件逐个记录相对路径/字节数/SHA256。错误保留日志、部分数据、退出码和traceback。工具成功、验证通过且有输出只标记`files_saved_pending_review`，不能自动断言五指标、目标命中、全核流水或Insight已经完整。回传整个RUN目录；独立benchmark目录也一并带回，不用详细采集时间替换正式时延。

CPU回归：

```bash
python3 -m unittest discover -s examples/ascend/grouped_gemm_basic -p test_collect_profile.py
```


回传注意：Group3结果目录现已使用binary属性保护bin/aibin/o，并允许CSV及profiler.log。旧183195e2中F04某PMU文件少1字节，已按原SHA256唯一匹配恢复；八种CSV此前被ignore漏传，后续git add结果目录即可纳入。请仍保留collection.json原始哈希，不重写旧报告；流水目前只采6核，完整性边界见分析。
