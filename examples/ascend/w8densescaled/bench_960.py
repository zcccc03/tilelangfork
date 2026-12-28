"""Hardware checks shared by the three Ascend 960 benchmark drivers."""
import math
import os
import re
import statistics


def require_960(name, cores):
    model = re.sub(r"[ _-]", "", name.upper())
    if not re.match(r"^(?:ASCEND)?960", model) or cores < 1:
        raise RuntimeError(f"expected Ascend 960 and positive Cube count, got {name!r}, {cores}")
    arch = os.getenv("ASCEND_NPU_ARCH", "").strip()
    if not arch or arch.lower().replace("_", "-") == "dav-3510":
        raise RuntimeError("set ASCEND_NPU_ARCH to the 960 target from your CANN environment "
                           "before launch (this checkout defaults to dav-3510)")
    return arch


def main_duration(tasks, kernel, grid):
    if len(tasks) != 5:
        raise ValueError(f"expected 5 main tasks, got {len(tasks)}")
    samples = []
    for task in tasks:
        name = task.get("Name") or task.get("Op Name", "")
        if kernel not in name or int(task["Block Num"]) != grid:
            raise ValueError(f"expected {kernel} grid={grid}, got {name} grid={task.get('Block Num')}")
        us = float(task["Duration(us)"])
        if not math.isfinite(us) or us <= 0:
            raise ValueError(f"invalid profiler duration {us}")
        samples.append(us)
    return statistics.median(samples)
