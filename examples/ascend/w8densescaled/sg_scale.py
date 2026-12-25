"""Independent AIV scale transpose and fused N32 expansion for SG01."""
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from sg_plan import M, N, K


@tilelang.jit
def build_scale(is_a):
    # A and B both produce 128 adjacent output rows per vector core.
    rows = M if is_a else N
    repeat = 1 if is_a else 32
    src_rows = 128 // repeat
    pairs = K // 64

    @T.prim_func
    def pack_1214(
        src: T.Tensor((rows // repeat, pairs), "int16"),
        dst: T.Tensor((pairs, rows), "int16"),
    ):
        with T.Kernel(rows // 128) as core:
            x = T.alloc_shared((src_rows, pairs), "int16")
            y = T.alloc_shared((pairs, 128), "int16")
            u = T.view(x, dtype="uint16")
            v = T.view(y, dtype="uint16")
            start = core * src_rows
            T.copy(src[start:start+src_rows, 0:pairs], x)
            with T.SimdVF():
                mask = S.pset(16)
                lane = T.reinterpret(S.vci(0, "int16"), "uint16x128")
                if is_a:
                    offsets = S.vmuls(lane, pairs, mask)
                else:
                    offsets = S.vmuls(S.vshrs(lane, 5, mask), pairs, mask)
                for col in T.serial(pairs):
                    # Offsets count uint16 pairs. Gather bits without FP conversion.
                    data = S.vgather2(T.access_ptr(u[0, col], "r", extent=(src_rows-1)*pairs+1), offsets, mask)
                    S.vsts(v[col, 0], data, mask, dist="NORM_B16")
            T.copy(y, dst[0:pairs, core*128:core*128+128])

    return pack_1214
