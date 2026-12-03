# v010：七 case 切换 BF16

2026-12-03，按用户要求将当前 FP16 实现改为 BF16。候选 `group3-v010-bf16`，父提交 `0c8e379390a74bcd2a05c175114cfcd6df3f92e6`。

| Case | G | 每组 M | 总 M | K | N | 输入/权重/输出 | 累加/参考 |
| --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| F01 | 1 | [64] | 64 | 8192 | 8192 | BF16 | FP32 |
| F02 | 3 | [64,128,256] | 448 | 8192 | 8192 | BF16 | FP32 |
| F03 | 1 | [63] | 63 | 8192 | 8192 | BF16 | FP32 |
| F04 | 4 | [100,200,300,400] | 1000 | 8192 | 8192 | BF16 | FP32 |
| F05 | 4 | [63,77,111,280] | 531 | 8192 | 8192 | BF16 | FP32 |
| F06 | 2 | [256,256] | 512 | 256 | 4 | BF16 | FP32 |
| F07 | 32 | [128] × 32 | 4096 | 7168 | 4096 | BF16 | FP32 |

A[总M,K]、B[G,K,N]、C[总M,N] 均为连续 BF16，trans_b=False；sizes/G/K/N 保持编译专化。L1、L0A/L0B 与 F06 packed UB 输出一并使用 BF16。FP32 L0C 累加不变；独立参考用实际 BF16 输入转 FP32 后逐组 matmul，关闭 HF32，再转 BF16 输出精度。rtol=atol=1e-2、NaN 哨兵、seed、全部精度先于计时均不变，不因迁移放宽验收。

仅切换 dtype，不叠加 K256 等优化。归一化 dtype 后，整个 grouped_gemm.py AST 与父版相同。F02 三槽/108 任务、F07 统一专家 body、所有分块、任务分配、槽位和同步仍沿用父版；route-policy v008/v007/panel256 也均为 BF16，仅控制算法路线。

## 生成代码与资源

七默认 case 和 F02 的 v008、L0 单槽、stages1、16 核共 11 个配置离线 lowering 通过。A/B/C 是 bfloat16_t，L0C 为 float；普通路径 FIXP 输出转换 quant_mode=16。F06 保持单 MIX(1,2)，FP32 L0C→FP32 UB→BF16 转换→packed N4，每行 8 字节写回，未扩大外部 N。

| 默认路径 | L1 KiB | L0A KiB | L0B KiB | L0C KiB | UB |
| --- | ---: | ---: | ---: | ---: | --- |
| F01/F03 | 192 | 64 | 64 | 64 | 无 |
| F02 | 384 | 64 | 64 | 256 | 无 |
| F04/F05 | 256 | 64 | 64 | 256 | 无 |
| F06 | 16 | 8 | 8 | 1 | 768 B / AIV |
| F07 | 192 | 64 | 64 | 128 | 无 |

BF16/FP16 均为两字节；上表依据实际 BF16 device IR，而非只按字节数类推。L0B 地址检查已兼容 bfloat16_t，未知语法仍停止。48 项 CPU 检查、12 Python 文件 Ruff/格式通过；证据与源码哈希见 [BF16_OFFLINE_CHECK.json](BF16_OFFLINE_CHECK.json)。本地 TileLang 0.1.15+cpu.git9630aad8，仅生成 C/IR，关闭 host codegen 和 device compile；没有上板或仿真。父版 F02 flag 高水位与 reverse-order 警告仍存在，离线检查不证明异步安全或 BF16 数值精度。

## B 机验证与性能记录

```bash
git pull --ff-only
python3 examples/ascend/grouped_gemm_basic/run.py --list-cases
python3 examples/ascend/grouped_gemm_basic/run.py --case all --cores 28 --bench --output group3-results/v010-bf16-bench
```

使用全新输出目录。默认 warmup5/repeat30/inner-repeat10 沿用项目 runner；精度未全部通过不会进入计时。MFU 仍直接打印并写 result.json，F=2ΣMKN，MFU%=F/(latency_ms×10^9)/378×100。HARDWARE_950PR_9579.md 的白皮书表3-1已同时列出 FP16/BF16 Cube、FP32 累加、整28核标称378 TFLOPS，因此分母不变；它不是实测峰值。

当前 BF16 设备编译、精度、耗时及 MFU 均待用户 B 机回传，不把既有 FP16 数值重标成 BF16。旧结果、原 trace 和历史图完整保留。后续返回含 trace.json 的 case 继续按 WORKFLOW.md 独立生成可缩放 HTML/PNG，并分版本/case/capture 保存。
