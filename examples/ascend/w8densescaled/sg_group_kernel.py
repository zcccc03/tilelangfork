"""Ragged M-grouped 1214 NT. Each scale write owns four consecutive K tiles."""
import tilelang
import tilelang.ascend.language as T
from sg_plan import FIXED, N as DEFAULT_N, K as DEFAULT_K


@tilelang.jit
def build_group(G=28, N=DEFAULT_N, K=DEFAULT_K, cores=28):
    p = FIXED
    bm, bn, bk = p.bm, p.bn, p.bk
    mm, mn, mk = p.mad_m, p.mad_n, p.mad_k
    M = T.dynamic("total_m")
    blocks = T.dynamic("row_blocks")
    grid, nt = cores, N // bn
    tiles = blocks * nt
    chunk = p.sf_k_blocks
    width = chunk * bk // 64
    pairs = K // 64
    fp8 = "float8_e4m3fn"
    assert N % bn == 0 and mk % 64 == 0
    assert (mm, mn) == (bm, bn) and K % bk == 0 and bk % mk == 0

    @T.prim_func
    def group_1214(
        a: T.Tensor((M, K), fp8),
        b: T.Tensor((G, N, K), fp8),
        sa: T.Tensor((pairs, M), "int16"),
        sb: T.Tensor((G, pairs, N), "int16"),
        work: T.Tensor((blocks, 3), "int32"),
        c: T.Tensor((M, N), "bfloat16"),
    ):
        with T.MixedKernel(grid) as (core, sid):
            xa = T.alloc_l1((bm, bk), fp8)
            xb = T.alloc_l1((bn, bk), fp8)
            fa = T.alloc_l1((bm, width), "int16")
            fb = T.alloc_l1((bn, width), "int16")
            la = T.alloc_l0a((mm, mk), fp8)
            lb = T.alloc_l0b((mn, mk), fp8)
            ua = T.alloc_l0a_sf(la, sf_dtype="int16")
            ub = T.alloc_l0b_sf(lb, sf_dtype="int16")
            acc = T.alloc_l0c((mm, mn), "float32")
            T.annotate_buffer_versions({
                # A full 256x256 FP32 accumulator occupies all 256 KiB of L0C.
                acc: 1,
                xa: p.num_l1_stages, xb: p.num_l1_stages,
                fa: (p.num_sf_stages, "write_counter"),
                fb: (p.num_sf_stages, "write_counter"),
                la: p.num_l0_stages, lb: p.num_l0_stages,
            })
            T.set_mmad_direction("n")
            for task in T.serial(tiles // grid + T.Select(core < tiles % grid, 1, 0)):
                linear = task * grid + core
                # Each row tile belongs to exactly one expert. Empty groups have no tiles.
                row = linear // nt
                g = T.cast(work[row, 0], "int64")
                mi = work[row, 1]
                valid = T.min(bm, T.min(work[row, 2], M - mi))
                ni = (linear % nt) * bn
                for kk in range(K // bk):
                    base = kk * bk
                    local = kk % chunk
                    with T.Task():
                        T.copy(a[mi:mi+valid, base:base+bk], xa[0:valid, 0:bk])
                        # MMAD consumes all bm rows. Clear stale A from earlier experts
                        # before applying scales from a different buffer version.
                        if valid < bm:
                            T.fill(xa[valid:bm, 0:bk], 0)
                        T.copy(b[g, ni:ni+bn, base:base+bk], xb)
                    if local == 0:
                        start = kk * (bk // 64)
                        # K=1280/2304 end with one BK. Only load the four live pairs.
                        count = width if pairs % width == 0 else T.min(width, pairs - start)
                        with T.Task():
                            T.copy(sa[start:start+count, mi:mi+valid], fa[0:valid, 0:count], transpose=True)
                            T.copy(sb[g, start:start+count, ni:ni+bn], fb[0:bn, 0:count], transpose=True)
                    with T.Stage(0):
                        for j in T.serial(bk // mk, annotations={"multi_buffer_eligible": [la, lb, ua, ub]}):
                            with T.Stage(0):
                                off = j * mk
                                sf = local * (bk // 64) + j * (mk // 64)
                                T.copy(xa[0:mm, off:off+mk], la)
                                T.copy(xb[0:mn, off:off+mk], lb)
                                T.copy(fa[0:mm, sf:sf+mk//64], ua[0:mm, 0:mk//64])
                                T.copy(fb[0:mn, sf:sf+mk//64], ub[0:mn, 0:mk//64])
                                T.gemm_blockscaled(
                                    la, lb, acc, SFA=ua[0:mm, 0:mk//64], SFB=ub[0:mn, 0:mk//64],
                                    transpose_B=True, clear_accum=kk == 0 and j == 0,
                                )
                # Write only live rows with full L0C pitch. Use normal M/FIX synchronization
                # because a partial store does not consume the entire accumulator.
                with T.Stage(0):
                    T.copy(acc[0:valid, 0:mn], c[mi:mi+valid, ni:ni+bn], l0_pitch=mm // 16)

    return group_1214


@tilelang.jit
def build_group_sfa(K):
    """Transpose all concatenated activation scales, including a partial last vector."""
    pairs = K // 64
    pitch = (pairs + 15) // 16 * 16
    rows = T.dynamic("packed_rows")

    @T.prim_func
    def group_sfa(src: T.Tensor((rows, pairs), "int16"), dst: T.Tensor((pairs, rows), "int16")):
        with T.Kernel(T.ceildiv(rows, 128)) as core:
            x = T.alloc_shared((128, pitch), "int16")
            y = T.alloc_shared((pairs, 128), "int16")
            u = T.view(x, dtype="uint16")
            v = T.view(y, dtype="uint16")
            start = core * 128
            count = T.min(rows - start, 128)
            T.copy(src[start:start+count, 0:pairs], x[0:count, 0:pairs])
            with T.SimdVF():
                mask = T.simd.pset(16)
                lanes = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
                offsets = T.simd.vmuls(lanes, pitch, mask)
                for col in T.serial(pairs):
                    data = T.simd.vgather2(T.access_ptr(u[0, col], "r", extent=127*pitch+1), offsets, mask)
                    T.simd.vsts(v[col, 0], data, mask, dist="NORM_B16")
            T.copy(y[0:pairs, 0:count], dst[0:pairs, start:start+count])

    return group_sfa
