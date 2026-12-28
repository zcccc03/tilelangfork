"""Run on Windows/WSL with the same zcc environment as sim_w8_p0.py."""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = "/workspace/code/w8densescaled/examples/ascend/w8densescaled"
CASES = {
    "short": (256, 256, 2, "random"),
    "random": (256, 1024, 3, "random"),
    "tailA": (256, 1280, 1, "scaleA"),
    "tailB": (256, 2304, 1, "scaleB"),
    "tiles": (512, 512, 2, "both"),
}


def counts(case, seed):
    rng = random.Random(seed)
    if case in ("random", "short"):
        return [rng.randint(1, 64) for _ in range(3)]
    if case == "tiles":
        return [rng.randint(257, 305), 0, rng.randint(1, 31)]
    return [0, rng.randint(1, 15), 0, rng.randint(17, 63), 0]


def worker(case, seed):
    sys.path.insert(0, ROOT)
    import torch
    import torch_npu
    import verify
    from group_scaled_gemm import group_scaled_gemm
    from sim_w8_p0 import Case, exact_data

    torch.npu.set_device(0)
    soc = torch.npu.get_device_name(0)
    if "950PR" not in soc or verify.DIFF_THRESHOLD != 1e-5:
        raise RuntimeError("wrong simulator or threshold")
    n, k, cores, pattern = CASES[case]
    sizes = counts(case, seed)
    print("GROUP", case, soc, sizes, n, k, cores, flush=True)

    def sample(i, m):
        if pattern == "random":
            return verify.inputs(m, n, k, seed+i, "cpu")[0]
        spec = Case("dense", 1, m, n, k, 256, cores, pattern)
        a, b, sa, sb = map(torch.from_numpy, exact_data(spec, i))
        return (a.float().to(torch.float8_e4m3fn), b.float().to(torch.float8_e4m3fn),
                sa.view(torch.float8_e8m0fnu), sb.view(torch.float8_e8m0fnu))

    data = [sample(i, m) for i, m in enumerate(sizes)]
    refs = [verify.reference(x) if m else None for x, m in zip(data, sizes)]
    cpu = [(torch.cat if j in (0, 2) else torch.stack)([t.view(torch.uint8) for t in values])
           for j, values in enumerate(zip(*data))]
    args = [x.npu().view(t.dtype) for x, t in zip(cpu, data[0])]
    out = torch.full((sum(sizes), n), float("nan"), dtype=torch.bfloat16).npu()

    def inspect(pa, pb):
        if not torch.equal(pa.cpu(), cpu[2].view(torch.int16).t()):
            raise AssertionError("SFA bytes")
        if not torch.equal(pb.cpu(), cpu[3].repeat_interleave(32, dim=1).view(torch.int16).transpose(1, 2)):
            raise AssertionError("SFB bytes")
        print("Scale A/B byte check PASS", flush=True)

    group_scaled_gemm(*args, sizes, out=out, cores=cores, _inspect=inspect)
    torch.npu.synchronize()
    result = out.cpu()
    start, checks = 0, {}
    for i, m in enumerate(sizes):
        if m:
            checks[str(i)] = verify.metrics(result[start:start+m], refs[i])
        start += m
    record = dict(rule="calc_diff < 1e-5" if pattern == "random" else "exact BF16",
                  case=case, seed=seed, soc=soc, sizes=sizes, n=n, k=k, cores=cores,
                  pattern=pattern, scale_bytes="pass", groups=checks)
    print(json.dumps(record), flush=True)
    Path("metrics.json").write_text(json.dumps(record, indent=2))
    if pattern == "random":
        verify.check_accuracy(checks)
    elif any(e["mismatches"] or e["nonfinite"] for e in checks.values()):
        raise AssertionError("expected exact BF16 for each nonempty expert")
    Path("accuracy_ok").write_text(case)


def launch(case, seed):
    prefix = ["wsl.exe", "--exec"] if sys.platform == "win32" else []
    command = """
set -e
source /root/.tilelang_env.sh
set_sim
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
cd "$(mktemp -d /tmp/w8-group-XXXXXX)"
echo "case $1: $PWD"
cat > run.py
sha256sum /workspace/code/w8densescaled/examples/ascend/w8densescaled/{sg_plan,sg_group_kernel,group_scaled_gemm,sg_scale,scaled_gemm,batch_scaled_gemm,verify,sim_w8_p0}.py
set -o pipefail
python -B -u run.py --worker "$1" --seed "$2" 2>&1 | tee direct.log | grep --line-buffered -Ev '^\\[(DRVSTUB_LOG|info|INFO)\\]'
test "$(cat accuracy_ok)" = "$1"
# Inspect the complete simulator log, including any late messages at shutdown.
count=$(awk '/setUnderflowReg|instr data underflow/ {n++} END {print n+0}' direct.log)
echo "Cube underflow lines: $count"
test "$count" = 0
mv accuracy_ok passed
echo "PASS $1"
"""
    return subprocess.run(prefix + ["docker", "exec", "-i", "zcc", "bash", "-lc",
                                    command, "w8", case, str(seed)], input=Path(__file__).read_bytes()).returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--seed", type=int, default=1214)
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    if args.list:
        for name, spec in CASES.items():
            print(name, spec, counts(name, args.seed))
    elif args.worker:
        worker(args.worker, args.seed)
    else:
        if set(args.cases) - CASES.keys():
            parser.error("unknown case, see --list")
        results = {case: launch(case, args.seed) for case in args.cases or CASES}
        print("exit codes", results)
        sys.exit(int(any(results.values())))
