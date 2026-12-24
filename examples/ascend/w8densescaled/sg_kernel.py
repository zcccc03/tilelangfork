"""TP1 NT MX kernel for the TileLang Ascend backend at a7192ebc."""
import tilelang
import tilelang.ascend.language as T
from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_dense(n, k, plan):
    m = T.dynamic("m")
    bm, bn, grid = plan.bm, plan.bn, plan.cores
    keep = plan.resident
    ak = k if keep else 256
    pairs = k // 64
    nt = n // bn
    fp8 = "float8_e4m3fn"
    versions = 1 if keep else plan.stages
    scale_versions = 1 if keep else (2, "write_counter")

    @T.prim_func
    def dense_1214(
        a: T.Tensor((m, k), fp8),
        b: T.Tensor((n, k), fp8),
        sa: T.Tensor((pairs, m), "int16"),
        sb: T.Tensor((pairs, n), "int16"),
        c: T.Tensor((m, n), "bfloat16"),
    ):
        with T.MixedKernel(grid) as (core, sid):
            xa = T.alloc_l1((bm, ak), fp8)
            xb = T.alloc_l1((bn, 256), fp8)
            fa = T.alloc_l1((bm, pairs), "int16")
            fb = T.alloc_l1((bn, pairs), "int16")
            la = T.alloc_l0a((bm, 128), fp8)
            lb = T.alloc_l0b((bn, 128), fp8)
            ua = T.alloc_l0a_sf(la, sf_dtype="int16")
            ub = T.alloc_l0b_sf(lb, sf_dtype="int16")
            acc = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({
                xa: versions, xb: plan.stages,
                fa: scale_versions, fb: (2, "write_counter"),
                la: 2, lb: 2,
            })
            T.set_mmad_direction("n")
            if keep:
                # Host dispatch guarantees m <= bm for this specialization.
                T.assume(m <= bm)
                with T.Task():
                    T.copy(a[0:m, 0:k], xa[0:m, 0:k])
                    T.copy(sa[0:pairs, 0:m], fa[0:m, 0:pairs], transpose=True)
            for task in T.serial(T.ceildiv(m, bm) * nt // grid +
                                 T.Select(core < (T.ceildiv(m, bm) * nt) % grid, 1, 0)):
                tile = task * grid + core
                mi = (tile // nt) * bm
                ni = (tile % nt) * bn
                rows = T.min(m - mi, bm)
                for kk in range(k // 256):
                    base = kk * 256
                    with T.Task():
                        if not keep:
                            T.copy(a[mi:mi+rows, base:base+256], xa[0:rows, 0:256])
                        T.copy(b[ni:ni+bn, base:base+256], xb[0:bn, 0:256])
                    if kk == 0:
                        with T.Task():
                            if not keep:
                                T.copy(sa[0:pairs, mi:mi+rows], fa[0:rows, 0:pairs], transpose=True)
                            T.copy(sb[0:pairs, ni:ni+bn], fb[0:bn, 0:pairs], transpose=True)
                    with T.Stage(0):
                        for j in T.serial(2, annotations={"multi_buffer_eligible": [la, lb, ua, ub]}):
                            with T.Stage(0):
                                ai = (base if keep else 0) + j * 128
                                bi = j * 128
                                si = kk * 4 + j * 2
                                T.copy(xa[0:rows, ai:ai+128], la[0:rows, 0:128])
                                T.copy(xb[0:bn, bi:bi+128], lb[0:bn, 0:128])
                                T.copy(fa[0:rows, si:si+2], ua[0:rows, 0:2])
                                T.copy(fb[0:bn, si:si+2], ub[0:bn, 0:2])
                                T.gemm_blockscaled(
                                    la[0:rows, 0:128], lb[0:bn, 0:128], acc[0:rows, 0:bn],
                                    SFA=ua[0:rows, 0:2], SFB=ub[0:bn, 0:2],
                                    transpose_B=True, clear_accum=kk == 0 and j == 0,
                                    unit_flag_ctrl=T.Select(kk == k // 256 - 1 and j == 1, 3, 2),
                                )
                with T.Stage(0):
                    T.copy(acc[0:rows, 0:bn], c[mi:mi+rows, ni:ni+bn], unit_flag_ctrl=3)

    return dense_1214
