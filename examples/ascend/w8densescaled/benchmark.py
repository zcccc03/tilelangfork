"""Three warm-ups, five event intervals per scope, with raw NPU traces."""
import csv
import json
import statistics
from verify import run


def measure(ops, folder, row):
    import torch
    import torch_npu
    from torch_npu import profiler as prof
    row["timing"] = {}
    for label, fn in ops.items():
        if label == "sfa" and row["shape"][0] == 1 and row["impl"] in ("candidate", "stream"):
            row["timing"][label] = {"view_only": True}
            continue
        target = folder / label
        target.mkdir()
        for _ in range(3):
            fn()
        torch.npu.synchronize()
        events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
                  for _ in range(5)]
        with prof.profile(
            activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
            on_trace_ready=prof.tensorboard_trace_handler(str(target.resolve())),
            record_shapes=False, profile_memory=False, with_stack=False,
        ) as trace:
            for i, (start, end) in enumerate(events):
                with torch.profiler.record_function(f"sg1214_{label}_{i}"):
                    start.record()
                    result = fn()
                    end.record()
                trace.step()
            torch.npu.synchronize()
        samples = [a.elapsed_time(b) * 1000 for a, b in events]
        item = row["timing"][label] = dict(samples_us=samples, median_us=statistics.median(samples),
                                          min_us=min(samples), max_us=max(samples))
        if min(samples) <= 0:
            raise RuntimeError(f"invalid device event interval {samples}")
        # Keep per-task hardware duration and launch metadata. Event spans include gaps.
        records = []
        for file in target.rglob("*kernel_details*.csv"):
            with file.open(encoding="utf-8-sig", newline="") as f:
                records.extend(dict(r) for r in csv.DictReader(f))
        (target / "tasks.json").write_text(json.dumps(records, indent=2))
        item["task_count"] = len(records)
        if not records:
            raise RuntimeError(f"missing kernel_details CSV for {label}; inspect raw profiler output")
        if label == "main" and len(records) != 5:
            raise RuntimeError(f"expected one prepacked GEMM per sample, got {len(records)} tasks in 5 samples")
        durations = [k for k in records[0] if "Duration" in k and "us" in k and "Wait" not in k]
        if durations:
            item["profiler_task_us"] = [float(r[durations[0]]) for r in records]
        item["task_names"] = sorted({r.get("Name", r.get("Op Name", "")) for r in records})
        print(label, samples, flush=True)


if __name__ == "__main__":
    run(measure)
