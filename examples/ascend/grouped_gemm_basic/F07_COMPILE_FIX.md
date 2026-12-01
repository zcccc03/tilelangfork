# F07 均匀专家编译修复（2026-12-01）

用户B机在main编译期间持续停留，旧A同一形状lower曾180秒超时。旧通用工厂对32组分别生成静态分支/计算体；a_bottom警告来自每组M128不需要第二个M块，但统一请求了双版本。警告不是已证实的运行错误。本轮针对已观察到的静态展开编译开销修复，不把B机尚未完成的阶段当作设备死锁。

F07仍是G32、每组M128、K7168/N4096、28核。新增精确shape专用uniform128-f07，在所有route-policy下选择同一共享计算体，不再对32专家展开分支。task//16为group，row=group*128，Nstart=(task%16)*256；共512任务、K56轮，每轮两个N128结果。L1有效M/N/K=128/256/128；L0=128/128/128；L1/L0A/L0B双槽，两个C单版本。未使用的a_bottom/c10/c11不再创建。balanced/linear对此路径均记录实际group-n-linear，任务等工作量，原排列也是rotation0。

精确A[4096,7168] B[32,7168,4096] C[4096,4096]、FP16/FP32、参考/容差/HF32/NaN/seed/MFU和完整kernel计时边界保持。原六case工厂AST保持，不扩展其他等组尺寸或MoE routing/激活，不使用额外kernel/GM workspace/host矩阵计算。

验证：45 CPU、Ruff11通过。A现有TileLang0.1.15+cpu.git9630aad8仅生成C/IR，无host/device codegen；默认约1.088秒，L0单槽0.966秒、单stage0.901秒均通过。该时间是A机器offline生成耗时，不是NPU延迟，也不保证B编译同样耗时。输入IR由58,023字节降至3,820字节；该形状生成代码不再含a_bottom。

实际L1=196608B（192KiB）、L0A/B各65536B、L0C=131072B（128KiB），普通flag0..3。全部28核实际IR的整数控制/地址/producer核验通过，32组边界正确、56片K仅首片清C、4096×4096个FP16输出各一次；MAD57344次、Fixpipe1024次。静态检查不运行浮点张量或仿真，也不证明硬件异步正确性。详F07_COMPILE_FIX_CHECK.json，本地side-f07-compile-fix保留输入/产物/脚本。

B机必须拉取修复后，用全新输出目录先验证：

```bash
git pull --ff-only
python3 examples/ascend/grouped_gemm_basic/run.py --case F07 --cores 28 --output group3-results/v009-f07-fix-check
```

这条命令只有精度检查；通过后计时/MFU需显式加--bench：

```bash
python3 examples/ascend/grouped_gemm_basic/run.py --case F07 --cores 28 --bench --output group3-results/v009-f07-fix-bench
```

旧失败/超时输入与日志保留。修复后B机二进制编译、精度、性能和仿真仍not_run，不继承原六case或A离线结论。输出目录不要复用先前v009-f07-ms；缓存仍按每轮新目录隔离。按本侧任务此前明确的fork发布请求，修复完成后普通提交推送同一分支，不改主线程STATE/owner或无关文件。
