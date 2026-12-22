# Ascend MMAD 验收基线（2026-12-22）

以 tile-ai/tilelang main d6542fe6e5426d0f689565e8d5f1383368b5965f 为修改前版本。
TVM de131ae4dc0186e9046ff3619289212ee1556937，CUTLASS b2dd65dc864e09688245b316ac46c4a6cd07e15c。
本轮扩展 Ascend 混合 FP8 校验和 L1 双输入类型，提供四个独立 kernel。A6 960 设备暂不可用。A5 和 A6 均未实测，以下是验收设计。
CANN、编译器、驱动版本与目标架构以运行机器为准，请随结果保留版本输出、构建命令和目标参数。

## 精度矩阵

4 表示 E4M3FN，5 表示 E5M2。顺序为左 A、右 B。除 S8 外均按 FP32 累加输出。
首表的 S8 行暂按 S8 × S8 → S32 理解。MXFP4 先用 E2M1。
每项独立验收，未运行、编译失败、数值失败均不得计为通过。

| 首表项目 | 入口 | 当前源码及检查重点 |
|---|---|---|
| FP16 | l0-fp16、l1-fp16 | 普通 MMAD，检查清零和 FP32 输出 |
| BF16 | l0-bf16、l1-bf16 | A5 两条路径对照 |
| FP32 | l0-fp32、l1-fp32 | 默认模式，另查生成代码的模式设置 |
| TF32 | 暂无专用入口 | examples/ascend/test_gemm.py 有 HF32 两种舍入，待核对等价性及舍入边界 |
| HiF8 | 待接入 | 需确定原生类型、编码、独立解码和指针重载 |
| E4M3 × E5M2 | l0-45、l1-45 | 分别检查 A/B 指针类型 |
| E5M2 × E5M2 | l0-55、l1-55 | 检查两侧 E5M2 装载与计算 |
| E5M2 × E4M3 | l0-54、l1-54 | 反向混合独立验证 |
| S8 | l0-s8、l1-s8 | INT32 精确对比 |
| MXFP4 | mx-fp4、l1-mx-fp4 | 低半字节在前，独立查表解码 |
| MXFP8 | mx-44、mx-45、mx-55、mx-54 及各自的 l1- 前缀版本 | 四组分别核对双输入类型、SF 槽和 asc_mmad_mx |
| HiF4 | 待接入 | 需确定打包、偏移、原生重载和解码，禁止借用 E2M1 结果 |
| 额外对照 E4M3 同型 | l0-control44、l1-control44 | A5 回归，不计入首表新增项 |

源码入口为 tilelang/ascend/op/gemm/{gemm_mad,gemm_mad_blockscaled}.py 和
src/ascend/codegen/codegen_ascend.cc 的 EmitMad_。L0 分别建立 A/B 指针，
L1 模板从 B 指针推导第二个类型。请核对生成代码、原生重载和实测结果。
历史 SF8 失败单列，本脚本使用 uint16 配对 SF，不覆盖 SF8 接口。

| kernel | 用例前缀 | 用例数 | 输入路径 |
|---|---|---:|---|
| l1_gemm | l1- | 8 | L1 直接调用 T.gemm |
| l0_gemm | l0- | 8 | 显式搬入 L0A/L0B 后调用 T.gemm |
| l1_block_gemm | l1-mx- | 5 | L1 数据和 SF 调用 T.gemm_blockscaled |
| l0_block_gemm | mx- | 5 | 显式加载数据和 SF 槽后调用 T.gemm_blockscaled |

## 运行及取证

在对应版本已构建的 Ascend 环境中，从仓库根目录运行。先核对 result.json 中
tilelang 路径与被测版本，revision 仅代表脚本仓库。每次运行使用新的结果目录。
单例命令只测一个组合，按设备管理规范单独执行。A5 先测普通基线、两个 L1 对照、
mx-44 和 mx-fp4。A6 先复用对照，再分别试验全部 45、55、54。

```bash
git submodule update --init --recursive
python -m pytest testing/ascend/transform/test_ascend_lower_gemm.py -k mad_fp8_operand_types -q
python examples/ascend/mmad_probe.py
python examples/ascend/mmad_probe.py l0-bf16 --out /tmp/a5-bf16-001
python examples/ascend/mmad_probe.py mx-45 --out /tmp/a6-mx45-001
python examples/ascend/mmad_probe.py all --out /tmp/a6-all-001
```

- all 在独立子进程中串行执行 26 项。summary.json 保存各项退出码，0 表示成功，非零请查同名日志和子目录 result.json。任一失败时总退出码非零。需要逐进程设备保护时请使用单例入口。
- 单核 NT，清零，M/N/K 为 32/64/128，MXFP4 为 32/64/256。种子 42，普通浮点输入为小整数除以 8，MX 每 32 个元素乘独立的 2 的整数次幂。以实际编码后的输入构造 CPU 参考。浮点逐元素要求 abs(actual - ref) ≤ 0.01 + 0.01 × abs(ref)，非有限值失败，S8 结果要求完全一致。max_abs 仅为统计值。
- 编译成功后保存 kernel.cpp。核对普通 asc_mmad 或 asc_mmad_mx、A/B 类型及累加类型。result.json 保留失败阶段或数值和计时。若进程被中止，结合终端日志判定，不按成功处理。
- 正确性通过后，额外预热 3 次，5 组 NPU Event 各包围 100 次调用，记录每次调用微秒数、中位数和总体标准差。计时含提交间隙，只作小形状回归参考。同设备、软件、模式和形状下比较，A5 中位数增加超过 3% 建议复测。正式性能目标未定，暂只报差异。
- 后续用 testing/ascend/layout/test_tilelang_ascend_l0_gemm_matrix.py 复查边界、转置和 MX，用 examples/ascend/test_gemm.py 复查 L1、累加和 HF32。长 K、多段累加、尾块哨兵、非法组合、随机输入误差与大形状性能仍需独立验收。
