"""Useful grouped-GEMM throughput and nominal, whole-chip Cube MFU (stdlib)."""

import math


def nominal_compute_peak(device_name, physical_cube_cores):
    """Do not infer a SKU peak from a launch block count or the string '950'."""
    known = device_name == "Ascend950PR_9579" and physical_cube_cores == 28
    return {
        "peak_tflops": 378.0 if known else None,
        "device_name": device_name,
        "physical_cube_cores": physical_cube_cores,
        "scope": "whole physical chip; FP16 Cube with FP32 accumulation; FMA=2",
        "source": "HARDWARE_950PR_9579.md; Ascend 950 architecture whitepaper table 3-1, PR 28-core" if known else None,
        "status": "nominal" if known else "unavailable_for_this_device_identity",
        "frequency_corrected": False,
        "launch_core_scaling": False,
    }


def timing_metrics(sizes, k, n, median_ms, mean_ms, compute_peak):
    """Times are per-call NPU-event milliseconds; exclude padded work."""
    if not sizes or any(type(x) is not int or x <= 0 for x in (*sizes, k, n)):
        raise ValueError("positive integer group sizes, K and N are required")
    if any(not math.isfinite(x) or x <= 0 for x in (median_ms, mean_ms)):
        raise ValueError("event durations must be finite and positive")
    peak = compute_peak["peak_tflops"]
    if peak is not None and (not math.isfinite(peak) or peak <= 0):
        raise ValueError("compute peak must be finite and positive, or unavailable")
    useful_flops = 2 * sum(sizes) * k * n
    median_tflops = useful_flops / (median_ms * 1e9)
    mean_tflops = useful_flops / (mean_ms * 1e9)
    return {
        "useful_flops": useful_flops,
        "effective_tflops_median": median_tflops,
        "effective_tflops_mean": mean_tflops,
        "mfu_percent_median": median_tflops / peak * 100 if peak is not None else None,
        "mfu_percent_mean": mean_tflops / peak * 100 if peak is not None else None,
        "mfu_peak_tflops": peak,
        "mfu_status": compute_peak["status"],
        "mfu_formula": "F=2*sum(M_g)*K*N; TFLOPS=F/(latency_ms*1e9); MFU%=TFLOPS/peak_tflops*100",
        "mfu_timing_scope": "same per-call NPU-event sample median/mean as latency; padding excluded; no frequency correction",
    }


def timing_summary(case, median_ms, metrics):
    mfu = metrics["mfu_percent_median"]
    peak = metrics["mfu_peak_tflops"]
    utilization = f"MFU={mfu:.2f}% (nominal peak={peak:g} TFLOPS/chip)" if mfu is not None else "MFU=N/A (unknown chip peak)"
    return f"{case}: median={median_ms * 1000:.3f} us; effective={metrics['effective_tflops_median']:.2f} TFLOPS; {utilization}"
