"""Compile-time tile ownership and launch limits; no device dependencies."""

from typing import NamedTuple


class TileSegment(NamedTuple):
    group: int
    row_start: int
    tile_begin: int
    tile_end: int
    valid_m: int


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
