# DeepGEMM M-GROUPED 算子转测文档

**转测范围：当前仅 M-GROUPED，覆盖 BF16 与 FP8 E4M3FN 两类输入。**

本文约定 BF16 与 FP8 E4M3FN 两种基础格式的 M-GROUPED：M 维动态、连续物理存储，组间按 256 行对齐。


## 一、代码仓位置

目标目录：TileLang 代码仓 examples/ascend/deepgemm；接口定义文件：api.py。

| 算子类型 | 目标工厂函数及公开调用入口 |
| --- | --- |
| BF16 | _make_m_grouped_bf16_gemm_contiguous<br>公开入口：m_grouped_bf16_gemm_nt_contiguous |
| FP8 | _make_m_grouped_fp8_gemm_contiguous<br>公开入口：m_grouped_fp8_gemm_nt_contiguous |

本文统一采用 NT 公开入口：A=[M_alloc,K]，B=[G,N,K]，计算 A_g @ B_g.T。工厂函数用于生成接口，测试脚本调用公开入口。NN 入口需要相应转置 B 及其 scale 的形状，不与本文 NT 输入混用。

[对比基线仓库：cann/ops-transformer](https://gitcode.com/cann/ops-transformer)

基线算子：

[基线接口文档：aclnnGroupedMatmulV5.md](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/docs/aclnnGroupedMatmulV5.md)

[基线内核入口：grouped_matmul_apt.cpp](https://gitcode.com/cann/ops-transformer/blob/6a038b4f4402af799424fd0c4064bf29da640890/gmm/grouped_matmul/op_kernel/grouped_matmul_apt.cpp)

## 二、环境配置

硬件：NPU 950 DT，36 核。双方测试使用相同设备及核数配置。

## 三、测算算子规格

### 表 1  BF16 算子规格

| 项目 | 动静态与取值约束 |
| --- | --- |
| 计算方式 | 各组独立计算 D_g=A_g @ B_g.T；共用 N、K，各组 M_g 可不同，组间不求和。 |
| N、K | 默认 compiled_dims="nk"，编译静态。本次规格 N=4096，K=1536。 |
| 分组数 G | 动态。非空计算要求 1≤G<128，且 G=B.shape[0]=grouped_layout.numel()。 |
| 物理总行数 M_alloc | 动态。非空计算要求 0<M_alloc<1048576，且 M_alloc % 256 == 0。 |
| 每组有效行数 M_g | 动态。M_g=end_g-start_g，0≤M_g≤M_alloc-start_g。 |
| 分组对齐 | 静态 256 行。start_0=0；start_g=ceil(end_(g-1)/256)×256。 |
| 数据与累加类型 | A、B 为 BF16；FP32 累加。 |
| 输出类型 | D 支持 BF16 或 FP32。 |
| 必选配置 | use_psum_layout=True。 |

说明：G<128 与 M_alloc<1048576 按本次转测范围约束执行；不据此宣称接口会检查所有上下界。分组边界数值合法性由调用者保证。

**注意：Ascend C 对标用例的输入维度大小应与 DeepGEMM 相同，需同时核对物理 shape、有效行数、组起点、数据类型、转置与量化方式。文末给出实际输入 shape 示例和 layout 适配方法。**

### 表 2  FP8 算子规格

| 项目 | 动静态与取值约束 |
| --- | --- |
| 计算方式 | 各组独立计算 D_g=dequant(A_g,SFA_g) @ dequant(B_g,SFB_g).T；共用 N、K，各组 M_g 可不同。 |
| N、K | 默认 compiled_dims="nk"，编译静态。本次规格 N=4096，K=1536。 |
| 分组数 G | 动态。非空计算要求 1≤G<128，且 G=B.shape[0]=grouped_layout.numel()。 |
| 物理总行数 M_alloc | 动态。非空计算要求 0<M_alloc<1048576，且 M_alloc % 256 == 0。 |
| 每组有效行数 M_g | 动态。M_g=end_g-start_g，0≤M_g≤M_alloc-start_g。 |
| 分组对齐 | 静态 256 行。start_0=0；start_g=ceil(end_(g-1)/256)×256。 |
| 输入与累加类型 | A、B 为 FP8 E4M3FN；FP32 累加。 |
| 输出类型 | D 支持 BF16 或 FP32；无输出 scale。 |
| Scale 粒度 | 默认静态 recipe=(1,1,32)：A、B 每行沿 K 轴每 32 个元素共用一个 scale。 |
| Scale 类型与数值 | 支持 FP32 或打包 INT16。有效 FP32 scale 为 UE8M0 可编码的正有限 2 的整数次幂，例如 1.0。 |
| 必选配置 | use_psum_layout=True。 |

FP32 scale 表示反量化乘数。INT16 只是两个 UE8M0 scale 的打包存储，不表示对数据做普通 INT16 数值缩放。输入量化数据与对应 scale 必须描述同一份数值。

本次仅测试 FP8 E4M3FN×FP8 E4M3FN，不扩展到其他低精度组合。

## 四、算子的输入输出

### 4.1 BF16 输入输出

| 角色 | Shape 与 dtype | 布局及语义 |
| --- | --- | --- |
| A | [M_alloc,K]<br>BF16 | K 轴 stride=1；M 轴 stride≠1。 |
| B | [G,N,K]<br>BF16 | N、K 轴恰有一个 stride=1。 |
| grouped_layout | [G]<br>INT32 | 连续存储每组有效结束偏移 end_g，不是 M_g，也不是对齐后的容量。 |
| D（输出） | [M_alloc,N]<br>BF16 或 FP32 | N 轴 stride=1；写入调用者预分配的 D；接口返回 None。 |

分组边界：start_0=0；start_g=ceil(end_(g-1)/256)×256；0≤start_g≤end_g≤M_alloc。边界数值合法性由调用者保证，接口不检查 grouped_layout 的数值内容。

第 g 组结果写入 D[start_g:end_g,:]，组间不求和。padding 输出不保证全部写入或为零；ensure_zero_padding 参数不执行清零。精度比较只覆盖有效行。

### 4.2 FP8 数据输入与输出

| 角色 | Shape 与 dtype | 布局及语义 |
| --- | --- | --- |
| A | [M_alloc,K]<br>FP8 E4M3FN | K 轴 stride=1；M 轴 stride≠1。 |
| B | [G,N,K]<br>FP8 E4M3FN | N、K 轴恰有一个 stride=1。 |
| grouped_layout | [G]<br>INT32 | 连续存储有效结束偏移 end_g；边界规则与 BF16 相同，由调用者保证合法。 |
| D（输出） | [M_alloc,N]<br>BF16 或 FP32 | N 轴 stride=1；写入调用者预分配的 D；无输出 scale；接口返回 None。 |

A 与 SFA 作为 (A,SFA) 传入；B 与 SFB 作为 (B,SFB) 传入。所有算子参数 tensor 放在同一 NPU 设备。FP8 的有效结果区间、组间不求和与 padding 输出约定均同 BF16。

### 4.3 FP8 scale 输入

| Scale 格式 | SFA | SFB |
| --- | --- | --- |
| FP32 | [M_alloc,ceil(K/32)] | [G,N,ceil(K/32)] |
| 打包 INT16 | [M_alloc,ceil(K/64)] | [G,N,ceil(K/64)] |

两种格式均要求最后两个轴至少一个 stride=1。FP32 格式的有效 scale 必须满足 UE8M0 编码约束；默认路径会转换为所需内部打包布局。

INT16 每个元素打包两个 UE8M0 scale。满足紧凑 MN-major 布局时直接使用，否则转换；直接使用时，其内容及 padding 合法性由调用者保证。

直接使用的 INT16 stride：SFA 为 (1,M_alloc)；SFB 为 (N×ceil(K/64),1,N)。Shape 的最后一维是打包元素数，不能把普通 contiguous INT16 布局误认为直接使用布局。

## 五、BF16 与 FP8 M-GROUPED 基础使用示例

本节只介绍 BF16、FP8 E4M3FN 两种基础调用。测试运行遵循 [950DT 算子运行与性能测量规范](D:/daydayday/chargpt/环境/950DT-算子运行与性能测量规范.md)，以下命令用于精度检查，不采集性能。

### 5.1 BF16 调用示例

用例位于tilelang仓 `examples/ascend/deepgemm/test_deepgemm.py`，函数为 `test_bf16_m_grouped_padding`。

```bash
python -m pytest -v -rA examples/ascend/deepgemm/test_deepgemm.py::test_bf16_m_grouped_padding
```

该用例的 `A=[512,64]`、`B=[2,32,64]`、`D=[512,32]`，`grouped_layout=[17,289]`；有效组大小为 `17、33`，组起点为 `0、256`。
### 5.2 FF8调用示例

当前 `test_deepgemm.py` 没有直接调用 FP8 M-grouped GEMM 的基础测试。

| 参数 | FP8 E4M3FN |
| --- | --- |
| A | `[512,64]`，FP8 E4M3FN |
| B |  `[2,32,64]`，FP8 E4M3FN |
| grouped_layout | 连续 INT32 NPU tensor，值 `[17,289]` |
| D | `[512,32]`，FP32，无输出 scale |
| SFA | FP32 `[512,2]`，每行 scale 为 `[0.5,1.0]` |
| SFB | FP32 `[2,32,2]`，每行 scale 为 `[1.0,0.25]` |
| 校验区间 | `[0,17)`、`[256,289)` | 

使用示例：
```python
import pytest
import torch
import torch_npu  # 注册 NPU 后端

from examples.ascend.deepgemm import api


G, M_ALLOC, N, K = 2, 512, 32, 64
DEVICE = "npu:0"
GROUPS = ((0, 17), (256, 289))


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(DEVICE)

def make_inputs():
    # 与原测试相同，使用小整数，便于构造精确的 CPU FP32 参考。
    a_cpu = torch.randint(
        -2, 3, (M_ALLOC, K), generator=torch.Generator().manual_seed(0)
    ).float()
    b_cpu = torch.randint(
        -2, 3, (G, N, K), generator=torch.Generator().manual_seed(1)
    ).float()
    a_cpu[17:256] = 0
    a_cpu[289:] = 0
    layout = torch.tensor([17, 289], dtype=torch.int32, device=DEVICE)
    return a_cpu, b_cpu, layout


def check_valid_rows(d, a_ref, b_ref):
    torch.npu.synchronize()
    actual = d.cpu()
    for g, (start, end) in enumerate(GROUPS):
        expected = (a_ref[start:end] @ b_ref[g].T).to(actual.dtype)
        torch.testing.assert_close(
            actual[start:end], expected, rtol=0, atol=0
        )
    # 不检查 D[17:256]、D[289:]；padding 不属于有效结果。

def test_fp8_m_grouped_basic():
    a_cpu, b_cpu, layout = make_inputs()
    # 这里的小整数都可由 E4M3FN 精确表示。
    a = a_cpu.to(torch.float8_e4m3fn).to(DEVICE)
    b = b_cpu.to(torch.float8_e4m3fn).to(DEVICE)
    sfa_cpu = torch.ones((M_ALLOC, K // 32), dtype=torch.float32)
    sfb_cpu = torch.ones((G, N, K // 32), dtype=torch.float32)
    sfa_cpu[:, 0::2] = 0.5
    sfb_cpu[:, :, 1::2] = 0.25
    sfa, sfb = sfa_cpu.to(DEVICE), sfb_cpu.to(DEVICE)
    d = torch.empty((M_ALLOC, N), dtype=torch.float32, device=DEVICE)
    api.m_grouped_fp8_gemm_nt_contiguous(
        (a, sfa), (b, sfb), d, layout,
        recipe=(1, 1, 32), compiled_dims="nk", use_psum_layout=True,
    )
    # 从实际 FP8 输入反量化，沿 K 轴将每个 scale 展开为 32 个元素。
    a_ref = a.cpu().float() * sfa_cpu.repeat_interleave(32, dim=-1)
    b_ref = b.cpu().float() * sfb_cpu.repeat_interleave(32, dim=-1)
    check_valid_rows(d, a_ref, b_ref)
    print("FP8 M-GROUPED PASS", tuple(d.shape), d.dtype)
```

调用方式：

```bash
# FP8 E4M3FN
python -m pytest -v -rA examples/ascend/deepgemm/test_m_grouped_basic.py::test_fp8_m_grouped_basic
```
## 附录 A：DeepGEMM 参数填充示例

示例：两组有效行数分别 M_1=17、M_2=257，N=1024，K=2048。以下按组编号 1、2 展示；源码下标从 0 开始。本示例用于解释填充，与表 1、表 2 的 N=4096、K=1536 主测规格分开。

| 组 | 有效行数 | 起点 | 结束偏移 | 有效区间 | 对齐占用 |
| --- | --- | --- | --- | --- | --- |
| 1 | 17 | 0 | 17 | [0,17) | 256 行 |
| 2 | 257 | 256 | 513 | [256,513) | 512 行 |

最小物理总行数 M_alloc=align_up(17,256)+align_up(257,256)=256+512=768。A 是二维 [768,2048]，不能只写成一维 [768]。

**grouped_layout=[17,513]。第二组 start_1=align_up(17,256)=256，end_1=256+257=513。不能填 [17,274]、[17,257] 或 [256,768]；它们分别混淆了紧凑累计数、组大小与对齐容量。**

### A.2 实际输入 shape 与构造

| 参数 | BF16 示例 | FP8 示例 |
| --- | --- | --- |
| A | [768,2048]，BF16 | [768,2048]，FP8 E4M3FN |
| B | [2,1024,2048]，BF16 | [2,1024,2048]，FP8 E4M3FN |
| grouped_layout | [2]，INT32，值 [17,513] | [2]，INT32，值 [17,513] |
| D | [768,1024]，BF16 或 FP32 | [768,1024]，BF16 或 FP32 |
| SFA（FP32） | 不适用 | [768,64] |
| SFB（FP32） | 不适用 | [2,1024,64] |
| SFA/SFB（INT16 可选） | 不适用 | [768,32] / [2,1024,32] |

A[0:17,:] 放第一组数据，A[256:513,:] 放第二组数据；A[17:256,:] 与 A[513:768,:] 为 padding。B[0]、B[1] 分别对应两组权重。示例将输入 padding 置零、scale 置 1.0，仍只校验 D 的两段有效区间。
