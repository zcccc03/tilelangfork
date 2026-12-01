# Group3 开发与发布约定

用户2026-11-30授权：本项目后续每轮代码修改完成，做完必要检查、冻结候选及更新实验记录后，自动提交并推送到现有fork `zcccc03/tilelangfork` 的 `group3` 分支，无需再次确认。这里的“自动fork”表示持续更新该fork分支。

发布前先获取并保留远端B机回传提交；使用普通push，不覆盖远端历史。仅提交本轮源码与必要文档，不自动提交cache、二进制或庞大生成产物。每轮报告提交SHA和已完成/未完成的验证。

代码与离线检查在A机完成，实际设备编译、正确性及性能由用户在B机运行；自动提交不代表上板已通过，也不扩展为PR合并或设备运行授权。每次回传新增记录，保留旧失败证据及候选身份。

## 每轮运行结果与流水图（用户2026-12-01固定要求）

用户通知运行结果已推送后，按以下顺序执行本项目默认流程；不是只画代表case，也不是仅保留最新一张。

1. fetch并安全合入最新fork/group3结果，保留用户回传提交，核对源码/配置、全部精度、原始样本、耗时与有效MFU。
2. 枚举本轮所有case。每个包含trace.json的case都生成独立HTML和PNG；同case多个capture分别处理，不能固定仅F02/F04/F05。没有trace的case保留性能记录并明确缺少流水，不冒造图。
3. 按analysis/<version>/<case>/<capture-id>/保存pipeline.html、overview.png和manifest.json；每个版本index.md列出全部历史capture。相同输入重跑先校验旧产物hash并复用，内容变化另建capture，不覆写旧图。旧平铺图继续保留。
4. 原始trace只读、原路径保留，manifest记录来源/原SHA256及与collection清单匹配状态；不改ts/dur，不按displayTimeUnit猜单位，不拼接不同launch。HTML不需要联网，支持开始/结束窗口、按钮/滚轮缩放、拖动平移、Shift框选和悬停原始事件字段/args。
5. PNG为静态总览；有PMU表时单独画28核等原始行数的柱状图，与指令trace分图/分重放，不共用时轴。记录实际核/PIPE覆盖、丢包、缺日志和B/E等未绘事件限制，颜色不直接视为等待。
6. 生成后使用harness-analysis、ascend-roofline与已有trace分析方法继续核对源码/生成代码、流水、任务分配及资源，给出下一项可证伪优化和对照。证据不足时固定需要的同批对照/补采，不把噪声当收益或盲目叠加机制；实际设备/仿真继续由用户运行。
7. 每次回复提供每个有trace的case的HTML和PNG链接，并附版本总索引、精度/性能/MFU变化与下一步。代码/文档和必要图完成检查后，沿用既有D15普通commit/push；不提交无关cache/数据库，不force/新fork/PR。

离线通用入口（绘图端需已有matplotlib，未增加六Python内核运行依赖）：

```bash
python3 examples/ascend/grouped_gemm_basic/render_traces.py \
  --results-root group3-results \
  --output-root examples/ascend/grouped_gemm_basic/analysis \
  --version v009 --time-unit us \
  --unit-evidence "msopprof26.2.0/922e6372 cycles per MHz; frozen012 source audit; displayTimeUnit is not the input unit"
```

其他工具/版本的单位依据必须重新核对并显式传入；unknown可如实标注。工具只读匹配collection内全部case/capture；孤立trace须在分析节点先绑定确切版本/case/来源再使用render_capture，不静默归入错误版本。它不会拉取Git、启动设备/仿真或证明采集完整性，这些由上述流程分别处理。
