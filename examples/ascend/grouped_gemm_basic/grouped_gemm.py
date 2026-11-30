"""Group GEMM: L1 M/N/K=256/256/128, L0=128/128/128, FP16/FP32."""

import tilelang.ascend.language as T
from tile_plan import make_group_plans, make_tile_segments, panel_schedule


def grouped_gemm(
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
    def main(A: T.Tensor((rows, K), "float16"), B: T.Tensor((groups, K, N), "float16"), C: T.Tensor((rows, N), "float16")):
        with T.Kernel(launch) as core:
            # Two independently compact A halves implement the M256 L1 panel.
            a_top = T.alloc_l1((block_M, l1_K), "float16")
            a_bottom = T.alloc_l1((block_M, l1_K), "float16")
            b_l1 = T.alloc_l1((l1_K, l1_N), "float16")
            a_l0 = T.alloc_l0a((block_M, block_K), "float16")
            b_l0 = T.alloc_l0b((block_K, block_N), "float16")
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
