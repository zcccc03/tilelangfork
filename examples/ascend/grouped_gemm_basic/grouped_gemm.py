"""v009 F02 L1 prefetch-depth experiment with frozen v008 control."""

import tilelang.ascend.language as T
from tile_plan import kernel_configuration, make_group_plans, make_tile_segments, panel_schedule, tail_wave_schedule


def _grouped_gemm_small128(
    batch_sizes, K=8192, N=8192, block_M=128, block_N=128, block_K=128, num_cores=28, num_stages=2, l0_slots=2, l1_K=256
):
    """Build one persistent Cube kernel specialized to positive per-group sizes.

    The first version supports BF16 contiguous tensors and full N/K tiles.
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
        A: T.Tensor((rows, K), "bfloat16"),
        B: T.Tensor((groups, K, N), "bfloat16"),
        C: T.Tensor((rows, N), "bfloat16"),
    ):
        with T.Kernel(launch_cores) as core:
            # One allocation per resource for the entire kernel, not per group.
            # All segment guards are disjoint and finish their store before
            # another tile reuses these buffers. Compact tail pitches are
            # specified by each consumer region, not by the capacity here.
            a_l1 = T.alloc_l1((block_M, l1_K), "bfloat16")
            b_l1 = T.alloc_l1((l1_K, block_N), "bfloat16")
            a_l0 = T.alloc_l0a((block_M, block_K), "bfloat16")
            b_l0 = T.alloc_l0b((block_K, block_N), "bfloat16")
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


def _grouped_gemm_panel256(
    batch_sizes,
    K=8192,
    N=8192,
    block_M=128,
    block_N=128,
    block_K=128,
    num_cores=28,
    num_stages=2,
    l0_slots=2,
    l1_M=256,
    l1_N=256,
    l1_K=128,
    task_order="balanced",
):
    sizes = tuple(batch_sizes)
    if not sizes or any(type(m) is not int or m <= 0 for m in sizes):
        raise ValueError("batch_sizes must contain positive integers")
    if (block_M, block_N, block_K, l1_M, l1_N, l1_K) != (128, 128, 128, 256, 256, 128):
        raise ValueError("v006 requires L1=256x256x128 and L0=128x128x128")
    if K <= 0 or N <= 0 or K % l1_K or N % l1_N:
        raise ValueError("positive K/N must be divisible by L1 K/N")
    if num_cores <= 0 or num_stages not in (1, 2) or l0_slots not in (1, 2):
        raise ValueError("positive cores, stages/slots in (1,2) required")
    rows, groups = sum(sizes), len(sizes)
    segments = make_tile_segments(sizes, l1_M)
    plans = make_group_plans(sizes, l1_M, N // l1_N)
    schedule = panel_schedule(sizes, num_cores, task_order, N // l1_N)
    total, launch, rotation = schedule["total_tasks"], schedule["launch_cores"], schedule["rotation"]

    def panel_body(valid_m):
        top = min(block_M, valid_m)
        bottom = max(0, valid_m - block_M)
        top_pitch = (top + 15) // 16
        bottom_pitch = (bottom + 15) // 16

        @T.macro
        def compute(A, B, C, group, row, n_start, a_top, a_bottom, b_l1, a_l0, b_l0, c00, c01, c10, c11):
            for kt in T.Pipelined(K // l1_K, num_stages=num_stages):
                k_start = kt * l1_K
                if top % 16:
                    T.fill(a_top[top : top_pitch * 16, :], 0)
                T.copy(A[row : row + top, k_start : k_start + l1_K], a_top[:top, :])
                if bottom > 0:
                    if bottom % 16:
                        T.fill(a_bottom[bottom : bottom_pitch * 16, :], 0)
                    T.copy(A[row + block_M : row + block_M + bottom, k_start : k_start + l1_K], a_bottom[:bottom, :])
                # One N256 GM copy; both N128 and M128 consumers share it.
                T.copy(B[group, k_start : k_start + l1_K, n_start : n_start + l1_N], b_l1)
                for nh in T.Pipelined(l1_N // block_N, num_stages=num_stages):
                    T.copy(b_l1[:, nh * block_N : (nh + 1) * block_N], b_l0)
                    if bottom > 0:
                        # B belongs to the N epoch; A advances in the M epoch.
                        for mh in T.Pipelined(2, num_stages=num_stages):
                            if mh == 0:
                                T.copy(a_top[:top, :], a_l0[:top, :], l0_pitch=top_pitch)
                                if nh == 0:
                                    T.gemm(a_l0[:top, :], b_l0, c00[:top, :], clear_accum=kt == 0)
                                else:
                                    T.gemm(a_l0[:top, :], b_l0, c01[:top, :], clear_accum=kt == 0)
                            else:
                                T.copy(a_bottom[:bottom, :], a_l0[:bottom, :], l0_pitch=bottom_pitch)
                                if nh == 0:
                                    T.gemm(a_l0[:bottom, :], b_l0, c10[:bottom, :], clear_accum=kt == 0)
                                else:
                                    T.gemm(a_l0[:bottom, :], b_l0, c11[:bottom, :], clear_accum=kt == 0)
                    else:
                        T.copy(a_top[:top, :], a_l0[:top, :], l0_pitch=top_pitch)
                        if nh == 0:
                            T.gemm(a_l0[:top, :], b_l0, c00[:top, :], clear_accum=kt == 0)
                        else:
                            T.gemm(a_l0[:top, :], b_l0, c01[:top, :], clear_accum=kt == 0)
            T.copy(c00[:top, :], C[row : row + top, n_start : n_start + block_N], l0_pitch=top_pitch)
            T.copy(c01[:top, :], C[row : row + top, n_start + block_N : n_start + l1_N], l0_pitch=top_pitch)
            if bottom > 0:
                T.copy(c10[:bottom, :], C[row + block_M : row + block_M + bottom, n_start : n_start + block_N], l0_pitch=bottom_pitch)
                T.copy(
                    c11[:bottom, :], C[row + block_M : row + block_M + bottom, n_start + block_N : n_start + l1_N], l0_pitch=bottom_pitch
                )

        return compute

    bodies = tuple((plan, tuple((s, panel_body(s.valid_m)) for s in segments if s.group == plan.group)) for plan in plans)

    @T.prim_func
    def main(A: T.Tensor((rows, K), "bfloat16"), B: T.Tensor((groups, K, N), "bfloat16"), C: T.Tensor((rows, N), "bfloat16")):
        with T.Kernel(launch) as core:
            # Two independently compact A halves implement the M256 L1 panel.
            a_top = T.alloc_l1((block_M, l1_K), "bfloat16")
            a_bottom = T.alloc_l1((block_M, l1_K), "bfloat16")
            b_l1 = T.alloc_l1((l1_K, l1_N), "bfloat16")
            a_l0 = T.alloc_l0a((block_M, block_K), "bfloat16")
            b_l0 = T.alloc_l0b((block_K, block_N), "bfloat16")
            c00 = T.alloc_l0c((block_M, block_N), "float32")
            c01 = T.alloc_l0c((block_M, block_N), "float32")
            c10 = T.alloc_l0c((block_M, block_N), "float32")
            c11 = T.alloc_l0c((block_M, block_N), "float32")
            T.annotate_buffer_versions(
                {
                    a_top: (2, "counter"),
                    a_bottom: (2, "counter"),
                    b_l1: (2, "counter"),
                    a_l0: (l0_slots, "counter"),
                    b_l0: (l0_slots, "counter"),
                    c00: 1,
                    c01: 1,
                    c10: 1,
                    c11: 1,
                }
            )
            for ticket in T.Persistent([total], launch, core):
                if rotation > 0:
                    wave = ticket // launch
                    start = wave * launch
                    width = T.min(launch, total - start)
                    task = start + (ticket - start + wave * rotation) % width
                else:
                    task = ticket
                for plan, parts in bodies:
                    if task >= plan.task_begin and task < plan.task_end:
                        local = task - plan.task_begin
                        panel_m = plan.m_tile_begin + local % plan.m_tiles
                        n_start = local // plan.m_tiles * l1_N
                        for segment, compute in parts:
                            if panel_m >= segment.tile_begin and panel_m < segment.tile_end:
                                row = segment.row_start + (panel_m - segment.tile_begin) * l1_M
                                compute(A, B, C, segment.group, row, n_start, a_top, a_bottom, b_l1, a_l0, b_l0, c00, c01, c10, c11)

    return main


def _grouped_gemm_tail256(
    batch_sizes,
    K=8192,
    N=8192,
    block_M=128,
    block_N=128,
    block_K=128,
    num_cores=28,
    num_stages=2,
    l0_slots=2,
    l1_M=256,
    l1_N=256,
    l1_K=128,
    task_order="balanced",
    l1_versions=2,
):
    sizes = tuple(batch_sizes)
    if not sizes or any(type(m) is not int or m <= 0 for m in sizes):
        raise ValueError("batch_sizes must contain positive integers")
    if (block_M, block_N, block_K, l1_M, l1_N, l1_K) != (128, 128, 128, 256, 256, 128):
        raise ValueError("v006 requires L1=256x256x128 and L0=128x128x128")
    if K <= 0 or N <= 0 or K % l1_K or N % l1_N:
        raise ValueError("positive K/N must be divisible by L1 K/N")
    if num_cores <= 0 or num_stages not in (1, 2) or l0_slots not in (1, 2):
        raise ValueError("positive cores, stages/slots in (1,2) required")
    if l1_versions not in (2, 3):
        raise ValueError("L1 versions must be 2 or 3")
    k_stages = 1 if num_stages == 1 else l1_versions
    rows, groups = sum(sizes), len(sizes)
    segments = make_tile_segments(sizes, l1_M)
    plans = make_group_plans(sizes, l1_M, N // l1_N)
    schedule = tail_wave_schedule(sizes, num_cores, task_order, N // l1_N)
    if not schedule["tail_split_enabled"]:
        return _grouped_gemm_panel256(sizes, K, N, block_M, block_N, block_K, num_cores, num_stages, l0_slots, l1_M, l1_N, l1_K, task_order)
    total, launch, rotation = schedule["total_tasks"], schedule["launch_cores"], schedule["rotation"]

    tail_start = schedule["tail_start"]

    def panel_body(valid_m, valid_n):
        top = min(block_M, valid_m)
        bottom = max(0, valid_m - block_M)
        top_pitch = (top + 15) // 16
        bottom_pitch = (bottom + 15) // 16

        @T.macro
        def compute(A, B, C, group, row, n_start, a_top, a_bottom, b_l1, a_l0, b_l0, c00, c01, c10, c11):
            for kt in T.Pipelined(K // l1_K, num_stages=k_stages):
                k_start = kt * l1_K
                if top % 16:
                    T.fill(a_top[top : top_pitch * 16, :], 0)
                T.copy(A[row : row + top, k_start : k_start + l1_K], a_top[:top, :])
                if bottom > 0:
                    if bottom % 16:
                        T.fill(a_bottom[bottom : bottom_pitch * 16, :], 0)
                    T.copy(A[row + block_M : row + block_M + bottom, k_start : k_start + l1_K], a_bottom[:bottom, :])
                # One N256 GM copy; both N128 and M128 consumers share it.
                T.copy(B[group, k_start : k_start + l1_K, n_start : n_start + valid_n], b_l1[:, :valid_n])
                for nh in T.Pipelined(valid_n // block_N, num_stages=num_stages):
                    T.copy(b_l1[:, nh * block_N : (nh + 1) * block_N], b_l0)
                    if bottom > 0:
                        # B belongs to the N epoch; A advances in the M epoch.
                        for mh in T.Pipelined(2, num_stages=num_stages):
                            if mh == 0:
                                T.copy(a_top[:top, :], a_l0[:top, :], l0_pitch=top_pitch)
                                if nh == 0:
                                    T.gemm(a_l0[:top, :], b_l0, c00[:top, :], clear_accum=kt == 0)
                                else:
                                    T.gemm(a_l0[:top, :], b_l0, c01[:top, :], clear_accum=kt == 0)
                            else:
                                T.copy(a_bottom[:bottom, :], a_l0[:bottom, :], l0_pitch=bottom_pitch)
                                if nh == 0:
                                    T.gemm(a_l0[:bottom, :], b_l0, c10[:bottom, :], clear_accum=kt == 0)
                                else:
                                    T.gemm(a_l0[:bottom, :], b_l0, c11[:bottom, :], clear_accum=kt == 0)
                    else:
                        T.copy(a_top[:top, :], a_l0[:top, :], l0_pitch=top_pitch)
                        if nh == 0:
                            T.gemm(a_l0[:top, :], b_l0, c00[:top, :], clear_accum=kt == 0)
                        else:
                            T.gemm(a_l0[:top, :], b_l0, c01[:top, :], clear_accum=kt == 0)
            T.copy(c00[:top, :], C[row : row + top, n_start : n_start + block_N], l0_pitch=top_pitch)
            if valid_n > block_N:
                T.copy(c01[:top, :], C[row : row + top, n_start + block_N : n_start + valid_n], l0_pitch=top_pitch)
            if bottom > 0:
                T.copy(c10[:bottom, :], C[row + block_M : row + block_M + bottom, n_start : n_start + block_N], l0_pitch=bottom_pitch)
                if valid_n > block_N:
                    T.copy(
                        c11[:bottom, :],
                        C[row + block_M : row + block_M + bottom, n_start + block_N : n_start + valid_n],
                        l0_pitch=bottom_pitch,
                    )

        return compute

    def dispatch_body(valid_n):
        bodies = tuple(
            (plan, tuple((s, panel_body(s.valid_m, valid_n)) for s in segments if s.group == plan.group))
            for plan in plans
            if valid_n == l1_N or plan.task_end > tail_start
        )

        @T.macro
        def dispatch(logical_task, n_offset, A, B, C, a_top, a_bottom, b_l1, a_l0, b_l0, c00, c01, c10, c11):
            for plan, parts in bodies:
                if logical_task >= plan.task_begin and logical_task < plan.task_end:
                    local = logical_task - plan.task_begin
                    panel_m = plan.m_tile_begin + local % plan.m_tiles
                    n_start = local // plan.m_tiles * l1_N + n_offset
                    for segment, compute in parts:
                        if panel_m >= segment.tile_begin and panel_m < segment.tile_end:
                            row = segment.row_start + (panel_m - segment.tile_begin) * l1_M
                            compute(A, B, C, segment.group, row, n_start, a_top, a_bottom, b_l1, a_l0, b_l0, c00, c01, c10, c11)

        return dispatch

    wide = dispatch_body(l1_N)
    narrow = dispatch_body(block_N)

    @T.prim_func
    def main(A: T.Tensor((rows, K), "bfloat16"), B: T.Tensor((groups, K, N), "bfloat16"), C: T.Tensor((rows, N), "bfloat16")):
        with T.Kernel(launch) as core:
            # Two independently compact A halves implement the M256 L1 panel.
            a_top = T.alloc_l1((block_M, l1_K), "bfloat16")
            a_bottom = T.alloc_l1((block_M, l1_K), "bfloat16")
            b_l1 = T.alloc_l1((l1_K, l1_N), "bfloat16")
            a_l0 = T.alloc_l0a((block_M, block_K), "bfloat16")
            b_l0 = T.alloc_l0b((block_K, block_N), "bfloat16")
            c00 = T.alloc_l0c((block_M, block_N), "float32")
            c01 = T.alloc_l0c((block_M, block_N), "float32")
            c10 = T.alloc_l0c((block_M, block_N), "float32")
            c11 = T.alloc_l0c((block_M, block_N), "float32")
            T.annotate_buffer_versions(
                {
                    a_top: (l1_versions, "counter"),
                    a_bottom: (l1_versions, "counter"),
                    b_l1: (l1_versions, "counter"),
                    a_l0: (l0_slots, "counter"),
                    b_l0: (l0_slots, "counter"),
                    c00: 1,
                    c01: 1,
                    c10: 1,
                    c11: 1,
                }
            )
            for ticket in T.Persistent([total], launch, core):
                if rotation > 0:
                    wave = ticket // launch
                    start = wave * launch
                    width = T.min(launch, total - start)
                    task = start + (ticket - start + wave * rotation) % width
                else:
                    task = ticket
                if task < tail_start:
                    wide(task, 0, A, B, C, a_top, a_bottom, b_l1, a_l0, b_l0, c00, c01, c10, c11)
                else:
                    logical_task = tail_start + (task - tail_start) // 2
                    n_offset = (task - tail_start) % 2 * block_N
                    narrow(logical_task, n_offset, A, B, C, a_top, a_bottom, b_l1, a_l0, b_l0, c00, c01, c10, c11)

    return main


def _grouped_gemm_n4(num_cores=28, num_stages=2, l0_slots=2):
    """F06: N16 Cube work, on-chip UB crop to packed N4 output."""
    if num_cores <= 0 or num_stages not in (1, 2) or l0_slots not in (1, 2):
        raise ValueError("positive cores, stages/slots in (1,2) required")
    launch = min(num_cores, 32)

    @T.prim_func
    def main(A: T.Tensor((512, 256), "bfloat16"), B: T.Tensor((2, 256, 4), "bfloat16"), C: T.Tensor((512, 4), "bfloat16")):
        with T.Kernel(launch) as core:
            a_l1 = T.alloc_l1((16, 256), "bfloat16")
            b_l1 = T.alloc_l1((256, 16), "bfloat16")
            a_l0 = T.alloc_l0a((16, 128), "bfloat16")
            b_l0 = T.alloc_l0b((128, 16), "bfloat16")
            acc = T.alloc_l0c((16, 16), "float32")
            cropped_ub = T.alloc_shared((8, 16), "float32")
            packed_ub = T.alloc_shared((8, 16), "bfloat16")
            T.annotate_buffer_versions({a_l0: (l0_slots, "counter"), b_l0: (l0_slots, "counter"), acc: 1, cropped_ub: 1, packed_ub: 1})
            for task in T.Persistent([32], launch, core):
                group = task // 16
                row = task * 16
                T.copy(A[row : row + 16, :], a_l1)
                T.fill(b_l1, 0)
                T.copy(B[group, :, :], b_l1[:, :4])
                for sub_k in T.Pipelined(2, num_stages=num_stages):
                    T.copy(a_l1[:, sub_k * 128 : (sub_k + 1) * 128], a_l0)
                    T.copy(b_l1[sub_k * 128 : (sub_k + 1) * 128, :], b_l0)
                    T.gemm(a_l0, b_l0, acc, clear_accum=sub_k == 0)
                # The two AIV peers each receive 8 rows, preserving N16 alignment.
                # UB->GM supports byte-granular narrow rows and writes only N4.
                T.dual_copy(acc, cropped_ub)
                with T.SimtVF(threads=32):
                    for r, c in T.Parallel(8, 4):
                        packed_ub[r, c] = T.Cast("bfloat16", cropped_ub[r, c])
                T.dual_copy(packed_ub[:, :4], C[row : row + 16, :])

    return main


def _grouped_gemm_uniform_f07(num_cores=28, num_stages=2, l0_slots=2):
    """Fixed F07 geometry; experts share one body with arithmetic addressing."""
    if num_cores <= 0 or num_stages not in (1, 2) or l0_slots not in (1, 2):
        raise ValueError("positive cores, stages/slots in (1,2) required")
    launch = min(num_cores, 512)

    @T.prim_func
    def main(A: T.Tensor((4096, 7168), "bfloat16"), B: T.Tensor((32, 7168, 4096), "bfloat16"), C: T.Tensor((4096, 4096), "bfloat16")):
        with T.Kernel(launch) as core:
            a_l1 = T.alloc_l1((128, 128), "bfloat16")
            b_l1 = T.alloc_l1((128, 256), "bfloat16")
            a_l0 = T.alloc_l0a((128, 128), "bfloat16")
            b_l0 = T.alloc_l0b((128, 128), "bfloat16")
            c0 = T.alloc_l0c((128, 128), "float32")
            c1 = T.alloc_l0c((128, 128), "float32")
            T.annotate_buffer_versions(
                {a_l1: (2, "counter"), b_l1: (2, "counter"), a_l0: (l0_slots, "counter"), b_l0: (l0_slots, "counter"), c0: 1, c1: 1}
            )
            for task in T.Persistent([512], launch, core):
                group = task // 16
                row = group * 128
                n_start = task % 16 * 256
                for kt in T.Pipelined(56, num_stages=num_stages):
                    k_start = kt * 128
                    T.copy(A[row : row + 128, k_start : k_start + 128], a_l1)
                    T.copy(B[group, k_start : k_start + 128, n_start : n_start + 256], b_l1)
                    for nh in T.Pipelined(2, num_stages=num_stages):
                        T.copy(a_l1, a_l0)
                        T.copy(b_l1[:, nh * 128 : (nh + 1) * 128], b_l0)
                        if nh == 0:
                            T.gemm(a_l0, b_l0, c0, clear_accum=kt == 0)
                        else:
                            T.gemm(a_l0, b_l0, c1, clear_accum=kt == 0)
                T.copy(c0, C[row : row + 128, n_start : n_start + 128])
                T.copy(c1, C[row : row + 128, n_start + 128 : n_start + 256])

    return main


def grouped_gemm(
    batch_sizes,
    K=8192,
    N=8192,
    block_M=None,
    block_N=None,
    block_K=None,
    num_cores=28,
    num_stages=2,
    l0_slots=2,
    l1_M=None,
    l1_N=None,
    l1_K=None,
    task_order="balanced",
    route_policy="auto",
):
    """Select by static shape; never computes or transforms input tensor data."""
    sizes = tuple(batch_sizes)
    config = kernel_configuration(sizes, route_policy, task_order, k=K, n=N, cores=num_cores, stages=num_stages)
    selected_l0 = (config["block_m"], config["block_n"], config["l0_k"])
    for supplied, selected in zip((block_M, block_N, block_K), selected_l0):
        if supplied is not None and supplied != selected:
            raise ValueError("explicit L0 tile disagrees with the selected shape route")
    block_M, block_N, block_K = selected_l0
    for supplied, key in ((l1_M, "l1_m"), (l1_N, "l1_n"), (l1_K, "l1_k")):
        if supplied is not None and supplied != config[key]:
            raise ValueError("explicit L1 tile disagrees with the selected shape route")
    if config["route"] == "uniform128-f07":
        return _grouped_gemm_uniform_f07(num_cores, num_stages, l0_slots)
    if config["route"] == "n4-cube-ub":
        return _grouped_gemm_n4(num_cores, num_stages, l0_slots)
    if config["route"] == "small128-v005":
        return _grouped_gemm_small128(sizes, K, N, block_M, block_N, block_K, num_cores, num_stages, l0_slots, l1_K=config["l1_k"])
    tail = config["route"] in ("panel256-tail-v008", "panel256-tail-v009")
    factory = _grouped_gemm_tail256 if tail else _grouped_gemm_panel256
    extras = {"l1_versions": config["l1_buffer_versions"]} if tail else {}
    return factory(
        sizes,
        K,
        N,
        block_M,
        block_N,
        block_K,
        num_cores,
        num_stages,
        l0_slots,
        l1_M=config["l1_m"],
        l1_N=config["l1_n"],
        l1_K=config["l1_k"],
        task_order=task_order,
        **extras,
    )
