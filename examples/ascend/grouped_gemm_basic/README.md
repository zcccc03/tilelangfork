# Ascend 950 基础 Group GEMM：v007

当前候选group3-v007：先落实017建议P0，F01/F03复用v005小分块，F02/F04/F05保持v006；同时加入用户明确新增的F06（两组M256、N4、K256）。本轮31项CPU、Ruff9、六case离线lower及三个控制通过，尚未上板或仿真，精度/性能/MFU待用户B验证。

| Case | G | 每组 M | K | N（有效） | 默认路径 | L1 M/N/K | L0 M/N/K | 任务数 |
| --- | ---: | --- | ---: | ---: | --- | --- | --- | ---: |
| F01 | 1 | [64] | 8192 | 8192 | small128-v005 | 128/128/256 | 128/128/128 | 64 |
| F02 | 3 | [64, 128, 256] | 8192 | 8192 | panel256-v006 | 256/256/128 | 128/128/128 | 96 |
| F03 | 1 | [63] | 8192 | 8192 | small128-v005 | 128/128/256 | 128/128/128 | 64 |
| F04 | 4 | [100, 200, 300, 400] | 8192 | 8192 | panel256-v006 | 256/256/128 | 128/128/128 | 192 |
| F05 | 4 | [63, 77, 111, 280] | 8192 | 8192 | panel256-v006 | 256/256/128 | 128/128/128 | 160 |
| F06 | 2 | [256, 256] | 256 | 4 | n4-cube-ub | 16/16/256 | 16/16/128 | 32 |

F06外部A[512,256]、B[2,256,4]、C[512,4]，FP16输入/输出、FP32 Cube累加；片上N16补零，L0C→FP32 UB→有效4列cast→packed GM，单MIX kernel无GM工作区。其余五项维度、参考、seed不变。完整[规格表](IMPLEMENTATION_SPEC.md)、[v007实现/容量/检查与控制](V007_IMPLEMENTATION.md)、[历史v006分析](V006_FEEDBACK_ANALYSIS.md)保留。

六份运行Python需一起拉取部署：grouped_gemm.py、run.py、tile_plan.py、check_l0b.py、collect_profile.py、benchmark_metrics.py。没有新增安装依赖。所有输出目录必须全新。

## B机运行

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --list-cases
python3 examples/ascend/grouped_gemm_basic/run.py --case F06 --cores 28 --bench --output group3-results/v007-f06-bench
python3 examples/ascend/grouped_gemm_basic/run.py --case all --cores 28 --bench --route-policy auto --output group3-results/v007-bench
```

--case all现在包含六项；所有所选精度完成后才计时。参考逐组FP32 matmul关闭HF32再转FP16，rtol=atol=0.01，输出先填NaN；K/N从每case表读取，F06不会使用旧8192。默认warmup5/repeat30/inner-repeat10，可显式指定（包括warmup0），编译/分配/参考不计入事件。事件均摊可能含host提交间隙，正式比较用同批AB/BA。

控制台与JSON继续输出median/mean、有效TFLOPS/MFU及全部原始样本；有效F=2ΣMKN，TFLOPS=F/(latency_ms×10^9)，MFU%=TFLOPS/378×100。分母为9579整28核FP16 Cube标称峰值，不按launch缩小、不作频率修正或截断>100%。未知SKU/物理核配置不给猜测MFU。F06有效F=1,048,576，排除内部N16冗余，时间包含完整Cube/VF/搬运。原/新case源码、实际分块和配置身份在JSON逐项记录。

## 同源码路由对照与采集

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F01 --cores 28 --bench --route-policy panel256 --output group3-results/v007-f01-panel256-bench
python3 examples/ascend/grouped_gemm_basic/run.py --case F06 --profile device --profile-plan-only --output group3-results/v007-f06-plan
```

auto对单group M≤128宽N选v005，其他宽N选v006；panel256强制宽N回到v006，F06仍走专用窄N。balanced/linear只改变v006面板的任务分配，小case和F06记录实际线性顺序。--stages1/--l0-slots1诊断开关保留，不等于历史候选。

真实--profile device仍另起worker，完整msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory --kernel-name=main_kernel。profile/bench互斥，不拿重放时延当事件性能。--route-policy/--task-order与其他设备参数传给worker，父子六源码、case/K/N/route均核对。工具帮助缺所需指标时失败保留数据，不静默减少指标；可--profiler-command msopprof。仿真开关保留其独立PipeUtilization,ResourceConflictRatio/SoC/dump/timeout，plan-only不会调用工具、Torch或设备。

输出根保留collection.json/帮助/版本，profiles/device/CASE（或simulator）含command.json/profiler.log/tool原始CSV/bin/trace及validation/result/kernel/cache。成功保存只标pending_review；InstrProf此前存在丢包，目标、核/PIPE覆盖及原始SHA都需核验。Git binary及CSV/log放行规则保留，不改历史损坏清单。

## 检查与反馈

```bash
python3 -m unittest discover -s examples/ascend/grouped_gemm_basic -p 'test_*.py'
```

31 CPU和离线C地址检查不代替设备数值或异步正确性。A F02/F05原flag反向复用告警保留，F06的Cube/Vector写回路径还没有实测。请回传六case完整result.json、生成代码/缓存及需要的profile目录，再记录v007真实耗时/MFU；历史v005/v006数据不作v007测量。
