# Ascend950PR_9579：本项目28核硬件记录

核对日期：2026-11-30。区分设备实测身份、白皮书产品规格、A机CANN配置和模型推导。

## 来源

1. B机结果：fork提交[f0a6c330](https://github.com/zcccc03/tilelangfork/blob/f0a6c33088e7c14fb350bf1726edb16704614d74/group3-results/v002-bench/result.json)。device_name=Ascend950PR_9579，detected_cube_cores=28，requested/launch=28。
2. 华为[昇腾950架构白皮书](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf)，表3-1（PDF第13–14页）、表4-2（PDF第25页）。本地40页PDF SHA256：ece3405e6a17fabdd462338fb94266558649a6407a2f28008403211387b3a927；上述三页已渲染核对。
3. A机现有CANN的`x86_64-linux/data/platform_config/Ascend950PR_9579.ini`，SHA256：d11f9d441f1c99fee1196d15ce0bb463cf13deae79276343aa8f250cd8877221。它能交叉说明SKU配置，尚未取得B机同文件核验，不能声称是B机当前安装配置。

## 身份与计算峰值

| 项目 | 值 | 证据与适用边界 |
| --- | --- | --- |
| SoC | Ascend950PR_9579 | B机实际device_name，不再仅按“9R0PR”口述猜型号 |
| Cube物理核数 | 28 | B机get_device_properties探针确认 |
| Vector核数 | 56 | 白皮书28/56配置及A机同SKU配置；B机未独立探测AIV数 |
| Cube FP16/BF16标称峰值 | 378 TFLOPS/芯片 | 表3-1的PR28核档；本项目FP16乘数/FP32累加使用这个分母 |
| Cube TF32峰值 | 189 TFLOPS/芯片 | 不用于本项目FP16 MFU |
| Cube FP8族峰值 | 756 TFLOPS/芯片 | 本项目未启用FP8 |
| Vector FP16/BF16 / FP32 | 47 / 23 TFLOPS/芯片 | 不是纯Cube GEMM的分母 |
| Cube+Vector FP16总值 | 425 TFLOPS/芯片 | 不用于当前纯Cube GEMM MFU |
| 配置cube_freq/vec_freq | 1650 / 1650 MHz | A机INI配置值，不是B机实际运行频率，也不证明白皮书峰值参考频率 |

28核峰值已经包含该芯片全部对应Cube资源，不再乘Die数、核数或双槽数。FP32累加不把FP16 Cube计算改归TF32/FP32 Vector峰值。

## 存储

| 资源 | 白皮书原单位 | A机同SKU精确配置 | 使用说明 |
| --- | --- | --- | --- |
| 每核L1 | 512 KB | 524288 B = 512 KiB | GM搬入的大分块驻留区 |
| 每核L0A | 64 KB | 65536 B = 64 KiB | 所有A槽总和，不是每槽64 KiB |
| 每核L0B | 64 KB | 65536 B = 64 KiB | 两个32 KiB槽已用满，不能为每个组各放一份 |
| 每核L0C | 256 KB | 262144 B = 256 KiB | FP32累加；与A/B槽分别核算 |
| UB | 512 KB per AI Core | ub_size=253952 B = 248 KiB（配置资源口径） | 物理聚合容量和每Vector可分配空间不同，不能将512 KB当作每个AIV独占空间 |
| L2 | 最大128 MB | 134217728 B = 128 MiB | 这是A机9579配置，B机未独立核验 |
| 主存容量 | PR系列128/112 GB | 137438953472 B = 128 GiB | 同为28核还可有其他SKU；B机容量待实际探针 |
| 主存带宽 | PR系列1.6/1.4 TB/s | memory_bandwidth raw=1600 | 9579支持1.6 TB/s规格模型，但未实测B机读/写/混合带宽，不能仅凭28核选1.4 |

文档KB/MB/GB和配置bytes分别保留；不擅自把产品GB改成GiB。CANN中l1_to_l0_a_rate/b_rate=256等raw字段没有在本次核实单位/端口共享关系，不直接推成带宽峰值。

## 当前仍缺少的B机信息

CANN/驱动确切版本、B机平台配置哈希、主存容量、L2容量、运行时频率及独立带宽测量。上述缺项不阻止使用已匹配28核PR档的378 TFLOPS作标称MFU分母，但必须注明“标称峰值归一化”。本轮没有实测MFU。
