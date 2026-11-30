# v002回传报错分析

结果固定提交：[f0a6c330](https://github.com/zcccc03/tilelangfork/commit/f0a6c33088e7c14fb350bf1726edb16704614d74)，父提交de7cb70e。原始result.json、F01/F02生成代码和cache文本已获取；13份文本核验GitHub blob SHA，三份Python源码及两份kernel SHA256均与v002/回传记录一致。

| case | 编译 | 设备执行/比较 | 性能 |
| --- | --- | --- | --- |
| F01 | passed | 精度passed，最大误差0.25 | 未进入 |
| F02 | passed | kernel后synchronize报507015；未到有限值检查/逐组assert_close | 未进入 |
| F03–F05 | 未执行 | 未执行 | 未进入 |

JSON把F02 accuracy写为failed，但实际失败点是run.py:168的torch.npu.synchronize，不是数值比较。应记录“设备执行异常，数值精度未能评估”，不能称F02有多少元素不匹配。

官方[aclError定义](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/runtimeapi/aclpythondevg_01_0911.html)将507015定义为AI Core execution error。该码本身不能区分越界、同步或其他根因，不能直接叫超时。

## 确定的生成代码容量问题

F02-kernel.txt内三个分支的L0B目标地址是`(__cb__ half*)buf_dyn_l0b`、`+16384`、`+32768`。half指针偏移单位为2 B，每个B tile=128×128×2 B=32768 B，因此三个区域为：

| L0B区域 | 起始byte | 结束byte（不含） | 相对64 KiB容量 |
| --- | --- | --- | --- |
| 第一份 | 0 | 32768 | 在范围内 |
| 第二份 | 32768 | 65536 | 在范围内 |
| 第三份 | 65536 | 98304 | 已越界 |

第三组的copy/MAD使用从64 KiB开始的B地址，静态上已超出L0B总64 KiB容量。F01只有一份L0B，所以不会触发这个三分支分配问题。F02所有M都是64对齐，也没有L1 padding fill，故这次不是上一轮F04的非对齐M比较失败。

这为507015提供高置信解释；仍需B机plog中的MTE/Cube/IFU地址信息交叉确认具体设备异常。多个分支还生成了额外event与lock，应在统一工作区后继续核验同步，不能声称仅凭报错码已排除全部其他原因。

这也是v002采用分支内独立buffer带来的实际缺陷：本地CPU几何检查无法验证硬件分配，先前“单活动分支容量”的预算不能替代最终跨分支物理地址核验。后续需让所有组复用受同一容量约束的L0B工作区，而不是为每组重复分配。

## 环境已核实的变化

- 当前B机探测cube_core_num=28，实际launch=28；已不是旧32核设置。
- TileLang实际加载0.1.16+gitde7cb70e，runner与compiler HEAD均de7cb70e，已经切到新源码基线；不能沿用上一轮0b970c39版本差异作为这次解释。
- CANN/驱动确切版本仍未回传。两份.aibin在fork中，本轮连接器文本归档未包含二进制。
- native git fetch两次网络失败；结果通过GitHub连接器按固定commit归档。源码本地仍为de7cb70e，未伪称已快进到结果提交；所有分析均可对固定远端证据复核。

本轮用户选择只分析大L1/双槽可行性，不修改内核。优先修复上述共享L0空间与同步后，再研究性能和MFU。
