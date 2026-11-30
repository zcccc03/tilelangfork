"""Static-shape Group GEMM for Ascend 950: C_g = A_g @ B_g.

Inputs remain packed A[sum(M_g), K] and contiguous B[G, K, N].
No host transpose, input padding, expert routing, or DeepGEMM heuristic is used.
"""

import tilelang.ascend.language as T
from tile_plan import make_group_plans, make_tile_segments


def grouped_gemm(batch_sizes, K=8192, N=8192, block_M=128, block_N=128, block_K=128, num_cores=28, num_stages=2, l0_slots=2, l1_K=256):
    """Build one persistent Cube kernel specialized to positive per-group sizes.

    The first version supports FP16 contiguous tensors and full N/K tiles.
    Full/tail macros retain constant M regions but share one per-core buffer
    set. Group count therefore cannot multiply physical L0B allocations.
    """
    sizes = tuple(batch_sizes)
    if not sizes or any(not isinstance(m, int) or isinstance(m, bool) or m <= 0 for m in sizes):
        raise ValueError("batch_sizes must contain positive integers")
    if (block_M, block_N, block_K, l1_K) != (128, 128, 128, 256):
        raise ValueError("v005 supports BM128/BN128/L0K128/L1K256; change it in a new candidate")
    if N <= 0 or K <= 0 or N % block_N or K % l1_K:
        raise ValueError("N and K must be positive and divisible by block_N/L1K respectively")
    if num_cores <= 0 or num_stages not in (1, 2):
        raise ValueError("num_cores must be positive and num_stages must be 1 or 2")
    if l0_slots not in (1, 2):
        raise ValueError("l0_slots must be 1 or 2; L0B cannot fit more than two slots")

    groups = len(sizes)
    rows = sum(sizes)
    segments = make_tile_segments(sizes, block_M)
    n_blocks = N // block_N
    plans = make_group_plans(sizes, block_M, n_blocks)
    total_tiles = plans[-1].task_end
    launch_cores = min(num_cores, total_tiles)

    def make_tile_body(valid_m):
        # Capture Python integers, not a device Select expression. All three
        # consumers below agree on the same compact 16-row fractal pitch.
        pitch = (valid_m + 15) // 16
        padded_m = pitch * 16

        @T.macro
        def compute_tile(A, B, C, group, row, n_start, a_l1, b_l1, a_l0, b_l0, acc):
            for kt in T.Pipelined(K // l1_K, num_stages=num_stages):
                k_start = kt * l1_K
                if valid_m < padded_m:
                    # Initialize physical M padding in every pipeline epoch,
                    # including every version of a_l1. Never read the next group.
                    T.fill(a_l1[valid_m:padded_m, :], 0)
                T.copy(A[row : row + valid_m, k_start : k_start + l1_K], a_l1[:valid_m, :])
                T.copy(B[group, k_start : k_start + l1_K, n_start : n_start + block_N], b_l1)
                # L1 is owned by the outer epoch and survives both consumers.
                # L0 is owned by each inner K128 epoch, including its slot clock.
                for sub_k in T.Pipelined(l1_K // block_K, num_stages=num_stages):
                    begin = sub_k * block_K
                    T.copy(a_l1[:valid_m, begin : begin + block_K], a_l0[:valid_m, :], l0_pitch=pitch)
                    T.copy(b_l1[begin : begin + block_K, :], b_l0)
                    T.gemm(a_l0[:valid_m, :], b_l0, acc[:valid_m, :], clear_accum=kt * 2 + sub_k == 0)
            T.copy(acc[:valid_m, :], C[row : row + valid_m, n_start : n_start + block_N], l0_pitch=pitch)

        return compute_tile

    # Python tuple iteration expands distinct guarded bodies while constructing
    # the DSL, rather than indexing Python metadata with a device loop variable.
    tile_bodies = tuple(
        (plan, tuple((segment, make_tile_body(segment.valid_m)) for segment in segments if segment.group == plan.group)) for plan in plans
    )

    @T.prim_func
    def main(
        A: T.Tensor((rows, K), "float16"),
        B: T.Tensor((groups, K, N), "float16"),
        C: T.Tensor((rows, N), "float16"),
    ):
        with T.Kernel(launch_cores) as core:
            # One allocation per resource for the entire kernel, not per group.
            # All segment guards are disjoint and finish their store before
            # another tile reuses these buffers. Compact tail pitches are
            # specified by each consumer region, not by the capacity here.
            a_l1 = T.alloc_l1((block_M, l1_K), "float16")
            b_l1 = T.alloc_l1((l1_K, block_N), "float16")
            a_l0 = T.alloc_l0a((block_M, block_K), "float16")
            b_l0 = T.alloc_l0b((block_K, block_N), "float16")
            acc = T.alloc_l0c((block_M, block_N), "float32")
            # Version existing storage rather than adding a second slot axis.
            # Counter epochs follow active K loops across disjoint segments.
            T.annotate_buffer_versions({a_l0: (l0_slots, "counter"), b_l0: (l0_slots, "counter")})
            for tile in T.Persistent([total_tiles], launch_cores, core):
                for plan, bodies in tile_bodies:
                    if tile >= plan.task_begin and tile < plan.task_end:
                        local = tile - plan.task_begin
                        m_tile = plan.m_tile_begin + local % plan.m_tiles
                        n_start = local // plan.m_tiles * block_N
                        for segment, compute_tile in bodies:
                            if m_tile >= segment.tile_begin and m_tile < segment.tile_end:
                                row = segment.row_start + (m_tile - segment.tile_begin) * block_M
                                compute_tile(A, B, C, segment.group, row, n_start, a_l1, b_l1, a_l0, b_l0, acc)

    return main
