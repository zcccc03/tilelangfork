"""Compile-time tile ownership and launch limits; no device dependencies."""

from typing import NamedTuple


class TileSegment(NamedTuple):
    group: int
    row_start: int
    tile_begin: int
    tile_end: int
    valid_m: int


class GroupPlan(NamedTuple):
    group: int
    m_tile_begin: int
    m_tiles: int
    task_begin: int
    task_end: int


def make_tile_segments(batch_sizes, block_m=64):
    """Separate full tiles and the tail so every segment has constant M."""
    sizes = tuple(batch_sizes)
    if not sizes or any(not isinstance(m, int) or isinstance(m, bool) or m <= 0 for m in sizes):
        raise ValueError("batch_sizes must contain positive integers")
    if not isinstance(block_m, int) or isinstance(block_m, bool) or block_m <= 0:
        raise ValueError("block_m must be a positive integer")
    segments = []
    row_start = tile_start = 0
    for group, size in enumerate(sizes):
        full, tail = divmod(size, block_m)
        if full:
            segments.append(TileSegment(group, row_start, tile_start, tile_start + full, block_m))
        if tail:
            segments.append(TileSegment(group, row_start + full * block_m, tile_start + full, tile_start + full + 1, tail))
        tile_start += full + bool(tail)
        row_start += size
    return tuple(segments)


def resolve_core_count(requested, detected=None, reported=28):
    """Use the device limit when available, otherwise the reported machine limit."""
    if detected is not None and (not isinstance(detected, int) or isinstance(detected, bool) or detected <= 0):
        raise ValueError("detected cube_core_num must be a positive integer")
    limit = detected if detected is not None else reported
    if not isinstance(requested, int) or isinstance(requested, bool) or requested <= 0 or requested > limit:
        raise ValueError(f"requested cores={requested} exceeds the valid range 1..{limit}")
    return requested, limit


def make_group_plans(batch_sizes, block_m=128, n_blocks=64):
    """Order tasks by group, then N panel, then M tile to shorten B reuse distance."""
    sizes = tuple(batch_sizes)
    make_tile_segments(sizes, block_m)  # Share shape validation with the static-tail plan.
    if not isinstance(n_blocks, int) or isinstance(n_blocks, bool) or n_blocks <= 0:
        raise ValueError("n_blocks must be a positive integer")
    plans = []
    m_start = 0
    for group, size in enumerate(sizes):
        m_tiles = (size + block_m - 1) // block_m
        plans.append(GroupPlan(group, m_start, m_tiles, m_start * n_blocks, (m_start + m_tiles) * n_blocks))
        m_start += m_tiles
    return tuple(plans)


def rotate_task(task, total, cores, rotation):
    """Cyclic bijection within each wave, including a shorter final wave."""
    if not 0 <= task < total or cores <= 0 or not 0 <= rotation < cores:
        raise ValueError("invalid task, core count or rotation")
    wave, lane = divmod(task, cores)
    start = wave * cores
    width = min(cores, total - start)
    return start + (lane + wave * rotation) % width


def panel_schedule(batch_sizes, cores=28, order="balanced", n_blocks=32):
    """Balance static logical A+B reads; no input tensor data is computed here.

    Each M256/N256 task reads A[M,K] and B[K,256]. Their byte cost has
    common factor 2*K, leaving valid_M+256 row-equivalent units. Padded
    M16 rows provide a secondary compute-work model, not a time estimate.
    """
    sizes = tuple(batch_sizes)
    plans = make_group_plans(sizes, 256, n_blocks)
    if not isinstance(cores, int) or isinstance(cores, bool) or cores <= 0 or order not in ("balanced", "linear"):
        raise ValueError("invalid schedule core count or order")
    total = plans[-1].task_end
    launch = min(cores, total)
    weights = []
    for size in sizes:
        for _ in range(n_blocks):
            weights.extend(min(256, size - begin) for begin in range(0, size, 256))

    def model(rotation):
        per_core = []
        for core in range(launch):
            tasks = [rotate_task(t, total, launch, rotation) for t in range(core, total, launch)]
            valid = sum(weights[t] for t in tasks)
            padded = sum(((weights[t] + 15) // 16) * 16 for t in tasks)
            per_core.append(
                {"core": core, "tasks": tasks, "valid_m_rows": valid, "padded_m_rows": padded, "input_row_units": valid + 256 * len(tasks)}
            )
        loads = [x["input_row_units"] for x in per_core]
        # Minimize the modeled slowest reader, then dispersion, then Cube work.
        objective = (max(loads), sum(x * x for x in loads), max(x["padded_m_rows"] for x in per_core), rotation)
        return objective, per_core

    baseline, linear = model(0)
    rotation = min(range(launch), key=lambda r: model(r)[0]) if order == "balanced" else 0
    score, selected = model(rotation)
    return {
        "order": order,
        "rotation": rotation,
        "total_tasks": total,
        "launch_cores": launch,
        "per_core": selected,
        "linear_per_core": linear,
        "modeled_max_input_row_units": score[0],
        "linear_max_input_row_units": baseline[0],
        "scope": "static GM-to-L1 logical input and M16 work model; not measured HBM bytes, latency or speedup",
    }


def tail_wave_schedule(batch_sizes, cores=28, order="balanced", n_blocks=32):
    """Split only a short last wave into N128 halves, preserving B reuse.

    Full waves retain N256 tasks. A last wave is split only when both
    halves fit in one wave. Costs describe logical bytes, never time.
    """
    sizes = tuple(batch_sizes)
    parent = panel_schedule(sizes, cores, order, n_blocks)
    total, launch = parent["total_tasks"], parent["launch_cores"]
    remainder = total % launch
    split = remainder > 0 and 2 * remainder <= launch
    tail_start = total - remainder if split else total
    descriptors = []
    for plan in make_group_plans(sizes, 256, n_blocks):
        for task in range(plan.task_begin, plan.task_end):
            local = task - plan.task_begin
            m_begin = local % plan.m_tiles * 256
            valid_m = min(256, sizes[plan.group] - m_begin)
            halves = (0, 1) if task >= tail_start else (0,)
            for half in halves:
                descriptors.append(
                    {
                        "base_task": task,
                        "group": plan.group,
                        "row_start": sum(sizes[: plan.group]) + m_begin,
                        "valid_m": valid_m,
                        "n_start": local // plan.m_tiles * 256 + half * 128,
                        "n_width": 128 if task >= tail_start else 256,
                    }
                )

    def model(rotation):
        per_core = []
        for core in range(launch):
            tasks = [rotate_task(t, len(descriptors), launch, rotation) for t in range(core, len(descriptors), launch)]
            per_core.append(
                {
                    "core": core,
                    "tasks": tasks,
                    "valid_m_rows": sum(descriptors[t]["valid_m"] for t in tasks),
                    "padded_m_rows": sum((descriptors[t]["valid_m"] + 15) // 16 * 16 for t in tasks),
                    "input_row_units": sum(descriptors[t]["valid_m"] + descriptors[t]["n_width"] for t in tasks),
                }
            )
        loads = [x["input_row_units"] for x in per_core]
        return (max(loads), sum(x * x for x in loads), max(x["padded_m_rows"] for x in per_core), rotation), per_core

    baseline, linear = model(0)
    rotation = min(range(launch), key=lambda r: model(r)[0]) if order == "balanced" else 0
    score, selected = model(rotation)
    return {
        "order": order,
        "rotation": rotation,
        "total_tasks": len(descriptors),
        "base_total_tasks": total,
        "launch_cores": launch,
        "tail_split_enabled": split,
        "tail_start": tail_start,
        "tasks": descriptors,
        "per_core": selected,
        "linear_per_core": linear,
        "modeled_max_input_row_units": score[0],
        "linear_max_input_row_units": baseline[0],
        "scope": "static mixed N256/N128 GM-to-L1 input/work model; not measured bytes, latency or speedup",
    }


def kernel_configuration(batch_sizes, route_policy="auto", task_order="balanced", k=8192, n=8192, cores=28, stages=2):
    """One shared static-shape policy for factory, runner and profiler metadata."""
    sizes = tuple(batch_sizes)
    make_tile_segments(sizes, 128)
    if route_policy not in ("auto", "v008", "v007", "panel256") or task_order not in ("balanced", "linear"):
        raise ValueError("invalid route policy or task order")
    if n < 128:
        if sizes != (256, 256) or (k, n) != (256, 4):
            raise ValueError("the narrow-N route currently supports only G2/M256/K256/N4")
        return {
            "route": "n4-cube-ub",
            "implementation_parent": "user-F06",
            "block_m": 16,
            "block_n": 16,
            "l0_k": 128,
            "l1_m": 16,
            "l1_n": 16,
            "l1_k": 256,
            "valid_n": 4,
            "task_order": "group-m",
            "output_path": "L0C->UB(N16)->GM(N4); no GM workspace",
        }
    if sizes == (128,) * 32 and (k, n) == (7168, 4096):
        return {
            "route": "uniform128-f07",
            "implementation_parent": "F07-compile-fix",
            "block_m": 128,
            "block_n": 128,
            "l0_k": 128,
            "l1_m": 128,
            "l1_n": 256,
            "l1_k": 128,
            "l1_buffer_versions": 2,
            "k_pipeline_stages": stages,
            "task_order": "group-n-linear",
        }
    small = route_policy != "panel256" and len(sizes) == 1 and sizes[0] <= 128
    tail = route_policy in ("auto", "v008") and sizes == (64, 128, 256) and k == n == 8192
    config = {
        "route": "small128-v005"
        if small
        else ("panel256-tail-v009" if route_policy == "auto" else "panel256-tail-v008")
        if tail
        else "panel256-v006",
        "implementation_parent": "group3-v005" if small else "group3-v006",
        "block_m": 128,
        "block_n": 128,
        "l0_k": 128,
        "l1_m": 128 if small else 256,
        "l1_n": 128 if small else 256,
        "l1_k": 256 if small else 128,
        "task_order": "group-n-m" if small else task_order,
    }
    if tail:
        split = tail_wave_schedule(sizes, cores, task_order, n // 256)["tail_split_enabled"]
        versions = 3 if route_policy == "auto" and split else 2
        config.update(l1_buffer_versions=versions, k_pipeline_stages=1 if stages == 1 else versions)
    return config


def kernel_schedule(batch_sizes, cores=28, route_policy="auto", task_order="balanced", n=8192, k=8192):
    sizes = tuple(batch_sizes)
    config = kernel_configuration(sizes, route_policy, task_order, k=k, n=n, cores=cores)
    narrow = config["route"] == "n4-cube-ub"
    if n <= 0 or (not narrow and n % config["l1_n"]):
        raise ValueError("N must be positive and divisible by the selected L1 N")
    if config["route"] == "uniform128-f07":
        schedule = panel_schedule(sizes, cores, "linear", n // 256)
        schedule["order"] = "group-n-linear"
        return schedule
    if config["route"] == "panel256-v006":
        return panel_schedule(sizes, cores, task_order, n // config["l1_n"])
    if config["route"] in ("panel256-tail-v008", "panel256-tail-v009"):
        return tail_wave_schedule(sizes, cores, task_order, n // config["l1_n"])
    if not isinstance(cores, int) or isinstance(cores, bool) or cores <= 0:
        raise ValueError("positive integer core count required")
    total = sum(sizes) // 16 if narrow else n // 128
    launch = min(cores, total)
    per_core = []
    for core in range(launch):
        tasks = list(range(core, total, launch))
        per_core.append(
            {
                "core": core,
                "tasks": tasks,
                "valid_m_rows": (16 if narrow else sizes[0]) * len(tasks),
                "padded_m_rows": (16 if narrow else ((sizes[0] + 15) // 16) * 16) * len(tasks),
                "input_row_units": (20 if narrow else sizes[0] + 128) * len(tasks),
            }
        )
    maximum = max(x["input_row_units"] for x in per_core)
    return {
        "order": "group-m" if narrow else "group-n-m",
        "rotation": 0,
        "total_tasks": total,
        "launch_cores": launch,
        "per_core": per_core,
        "linear_per_core": per_core,
        "modeled_max_input_row_units": maximum,
        "linear_max_input_row_units": maximum,
        "scope": "static narrow-N logical input model; not measured performance"
        if narrow
        else "static v005 small-route logical input model; not measured performance",
    }


def run_configuration_id(candidate, route_policy, task_order, l0_slots, stages, cores):
    return f"{candidate}-policy{route_policy}-{task_order}-l0slots{l0_slots}-stages{stages}-cores{cores}"
