"""Independent AIV scale transpose and fused N32 expansion for 1214."""
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from sg_plan import M, N, K as DEFAULT_K


@tilelang.jit
def build_scale(is_a, rows=None, K=DEFAULT_K):
    # A and B both produce 128 adjacent output rows per vector core.
    rows = (M if is_a else N) if rows is None else rows
    repeat = 1 if is_a else 32
    src_rows = 128 // repeat
    pairs = K // 64
    pitch = (pairs + 15) // 16 * 16  # 32-byte UB row alignment

    @T.prim_func
    def pack_1214(
        src: T.Tensor((rows // repeat, pairs), "int16"),
        dst: T.Tensor((pairs, rows), "int16"),
    ):
        with T.Kernel(rows // 128) as core:
            x = T.alloc_shared((src_rows, pitch), "int16")
            y = T.alloc_shared((pairs, 128), "int16")
            u = T.view(x, dtype="uint16")
            v = T.view(y, dtype="uint16")
            start = core * src_rows
            T.copy(src[start:start+src_rows, 0:pairs], x[0:src_rows, 0:pairs])
            with T.SimdVF():
                mask = S.pset(16)
                lane = T.reinterpret(S.vci(0, "int16"), "uint16x128")
                if is_a:
                    offsets = S.vmuls(lane, pitch, mask)
                else:
                    offsets = S.vmuls(S.vshrs(lane, 5, mask), pitch, mask)
                for col in T.serial(pairs):
                    # Offsets count uint16 pairs. Gather bits without FP conversion.
                    data = S.vgather2(T.access_ptr(u[0, col], "r", extent=(src_rows-1)*pitch+1), offsets, mask)
                    S.vsts(v[col, 0], data, mask, dist="NORM_B16")
            T.copy(y, dst[0:pairs, core*128:core*128+128])

    return pack_1214
