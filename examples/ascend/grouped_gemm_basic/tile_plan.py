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
