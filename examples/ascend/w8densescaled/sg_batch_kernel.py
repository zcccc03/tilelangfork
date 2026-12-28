"""Batched 1214 NT. Each scale write owns four consecutive K tiles."""
import tilelang
import tilelang.ascend.language as T
from sg_plan import FIXED, M, N as DEFAULT_N, K as DEFAULT_K


@tilelang.jit
def build_batch(G=28, N=DEFAULT_N, K=DEFAULT_K, cores=FIXED.cores):
    p = FIXED
    bm, bn, bk = p.bm, p.bn, p.bk
    mm, mn, mk = p.mad_m, p.mad_n, p.mad_k
    grid, nt = cores, N // bn
    per_batch = M // bm * nt
    tiles = G * per_batch
    chunk = p.sf_k_blocks
    width = chunk * bk // 64
    pairs = K // 64
    fp8 = "float8_e4m3fn"
    assert M % bm == N % bn == 0 and mk % 64 == 0
    assert (mm, mn) == (bm, bn) and K % bk == 0 and bk % mk == 0

    @T.prim_func
    def batch_1214(
        a: T.Tensor((G, M, K), fp8),
        b: T.Tensor((G, N, K), fp8),
        sa: T.Tensor((G, pairs, M), "int16"),
        sb: T.Tensor((G, pairs, N), "int16"),
        c: T.Tensor((G, M, N), "bfloat16"),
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
                # Adjacent cores share a batch for weight and activation locality.
                linear = task * grid + core
                g = T.cast(linear // per_batch, "int64")
                tile = linear % per_batch
                mi = (tile // nt) * bm
                ni = (tile % nt) * bn
                for kk in range(K // bk):
                    base = kk * bk
                    local = kk % chunk
                    with T.Task():
                        T.copy(a[g, mi:mi+bm, base:base+bk], xa)
                        T.copy(b[g, ni:ni+bn, base:base+bk], xb)
                    if local == 0:
                        start = kk * (bk // 64)
                        # K=1280/2304 end with one BK. Only load the four live pairs.
                        count = width if pairs % width == 0 else T.min(width, pairs - start)
                        with T.Task():
                            T.copy(sa[g, start:start+count, mi:mi+bm], fa[0:bm, 0:count], transpose=True)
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
                                    unit_flag_ctrl=T.Select(kk == K // bk - 1 and j == bk // mk - 1, 3, 2),
                                )
                with T.Stage(0):
                    T.copy(acc, c[g, mi:mi+bm, ni:ni+bn], unit_flag_ctrl=3)

    return batch_1214
