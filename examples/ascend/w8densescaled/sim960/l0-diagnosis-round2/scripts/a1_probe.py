"""A1 result detail: run the int pattern once and print what the device actually wrote."""
import os
import sys

import torch
import torch_npu  # noqa: F401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag  # noqa: E402

torch.npu.set_device(0)
grid = diag.launch_grid(int(torch.npu.get_device_properties(0).cube_core_num), diag.N, diag.SIZES)
data = [diag.make_data("int", i, m) for i, m in enumerate(diag.SIZES)]
refs = [diag.verify.reference(x) if m else None for x, m in zip(data, diag.SIZES)]
cpu = [(torch.cat if j in (0, 2) else torch.stack)([t.view(torch.uint8) for t in values]) for j, values in enumerate(zip(*data))]
args = [x.npu().view(t.dtype) for x, t in zip(cpu, data[0])]
out = torch.full((sum(diag.SIZES), diag.N), float("nan"), dtype=torch.bfloat16).npu()
import group_scaled_gemm  # noqa: E402
group_scaled_gemm.group_scaled_gemm(*args, diag.SIZES, out=out, cores=grid)
torch.npu.synchronize()
got = out.cpu()
allref = torch.cat([r for r in refs if r is not None])
print(f"[a1probe] soc={torch.npu.get_device_name(0)} grid={grid} tilelang={sys.modules['tilelang'].__file__}")
print(f"[a1probe] output: elements={got.numel()} zeros={(got.float() == 0).sum().item()} nonfinite={(~torch.isfinite(got.float())).sum().item()} "
      f"min={got.float().min().item()} max={got.float().max().item()} unique={len(got.float().unique())}")
print(f"[a1probe] reference: zeros={(allref.float() == 0).sum().item()}/{allref.numel()} min={allref.float().min().item()} max={allref.float().max().item()}")
print(f"[a1probe] output == 0 everywhere: {bool((got.float() == 0).all())}")
