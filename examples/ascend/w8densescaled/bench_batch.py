"""Ascend 960 batched NT. Default: SG01, G=28."""
import sys

from bench_many import check_scale, run


def operations(a, b, sa, sb, out, sizes, grid):
    from batch_scaled_gemm import batch_scaled_gemm, launch_batch, prepare_batch_sfb, transform_batch

    fa = lambda: transform_batch(sa, True)
    fb = lambda: transform_batch(sb, False)
    pa = fa()
    cache = prepare_batch_sfb(sb)
    pb = cache.data
    check_scale(pa, sa, 1)
    check_scale(pb, sb, 32)
    return dict(full=lambda: batch_scaled_gemm(a, b, sa, sb, out=out),
                cached=lambda: batch_scaled_gemm(a, b, sa, cache, out=out),
                main=lambda: launch_batch(a, b, pa, pb, out), sfa=fa, sfb=fb)


if __name__ == "__main__":
    sys.exit(run("batch", operations))
