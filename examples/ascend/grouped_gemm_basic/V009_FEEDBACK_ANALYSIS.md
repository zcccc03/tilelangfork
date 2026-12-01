# v009反馈与逐case流水图（2026-12-01）

返回dd47274f，数学源码ca80ce95，9579探针28核、HF32关闭，六运行源码hash匹配。六case精度通过，180事件样本/median/mean/有效TFLOPS/MFU复算通过；63raw长度/哈希匹配。没有新上板或仿真。本轮只固化用户指定图流程和消费新数据，数学内核六Python未修改。

| Case | v009事件中位 μs | 有效 TFLOPS | 标称 MFU |
| --- | ---: | ---: | ---: |
| F01 | 79.102802 | 108.592 | 28.7281% |
| F02 | 305.438793 | 196.863 | 52.0801% |
| F03 | 80.694851 | 104.786 | 27.7212% |
| F04 | 534.685540 | 251.022 | 66.4079% |
| F05 | 443.516040 | 160.692 | 42.5112% |
| F06 | 9.160000 | 0.114 | 0.0303% |

F=2ΣMKN，TFLOPS=F/(median_ms×1e9)，MFU=TFLOPS/378×100，整28核FP16 Cube标称峰值，未作benchmark频率修正。F06只计有效N4/1048576 FLOPs、完整MIX事件。

## 每个含trace的case都有独立视图

| Case | 独立可缩放 HTML | PNG 总览 |
| --- | --- | --- |
| F02 | [HTML](analysis/v009/F02/capture-23eee2d6f61c/pipeline.html) | [PNG](analysis/v009/F02/capture-23eee2d6f61c/overview.png) |
| F04 | [HTML](analysis/v009/F04/capture-123e74c60d8f/pipeline.html) | [PNG](analysis/v009/F04/capture-123e74c60d8f/overview.png) |
| F05 | [HTML](analysis/v009/F05/capture-1ae3685edb41/pipeline.html) | [PNG](analysis/v009/F05/capture-1ae3685edb41/overview.png) |

v009中有trace的是F02/F04/F05；F01/F03/F06本批未提供trace，保留性能数据，不生成虚构流水。[v009历史索引](analysis/v009/index.md)、[v008历史索引](analysis/v008/index.md)均按版本/case/capture保存；旧平铺图和原trace未修改。每个HTML含原事件字段/args，支持窗口、滚轮/按钮缩放、拖动、Shift框选、悬停。PNG可分享。manifest固定source路径/SHA256/单位/核与loss范围。

自动化浏览器打开file://被协议策略拒绝，未绕过。42CPU/Ruff11、六真实capture渲染/hash及离线JS窗口/缩放/平移/框选/原事件悬停逻辑通过，F02 PNG已人工查看；不宣称完成GUI点击验证。旧图和源trace只读，v009重跑返回existing，保留历史。

## 结合流水的结论与下一步

F02 v008双槽302.441μs/MFU52.596%→本次三槽305.439μs/MFU52.080%，跨轮耗时约+0.99%；独立PMU Task307.908→308.993μs，最慢核306.979→308.345μs，极差50.628→50.802μs，MTE2活跃中位98.75%。这批未显示三槽明确收益；高MTE2活跃不等于HBM带宽饱和。图中MTE2持续、Cube仍间歇，不能把所采空白直接换算为可回收时长。

F04/F05当前PMU Task518.885/437.195μs，极差88.466/83.687μs；这些与正式事件534.686/443.516μs来自不同测量。三trace只6核，PMU28核；F02无loss日志、F04/F05分别1/2条loss警告。单位按同版msopprof922e6372的cycles/MHz依据为μs，不根据displayTimeUnit=ns推断。skill profile_summary-v2三清单全部parsed，原始输入/输出留024；限制未因解析通过而消失。

其他五case的生成C与v008一致，但F01/F03/F06本次为79.103/80.695/9.160μs，短case也有跨轮漂移。不能据这些跨轮数据宣布三槽一定退化或继续扩大L1。下一轮优化先固定同批auto（三槽）/v008（双槽）AB/BA和频率记录；以事件与最慢核一起判定是否保留三槽，随后再单独试数据搬运/阶段前移等新假设。本轮保留两个实现，不盲目扩四槽或叠加L0A驻留；当前v009已验证正确，尚无全case性能晋升结论。

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy auto --output group3-results/v009-pair-a1
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy v008 --output group3-results/v009-pair-b1
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy v008 --output group3-results/v009-pair-b2
python3 examples/ascend/grouped_gemm_basic/run.py --case F02 --cores 28 --bench --route-policy auto --output group3-results/v009-pair-a2
```

新目录独立保留；所有设备运行由用户完成。已有对照开关足够本步，不需要改数学内核/参考或放宽精度。后续每次回传都按WORKFLOW规则逐case出图、给链接、继续证据驱动迭代。
