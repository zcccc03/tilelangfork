"""Phase 1 of the Ascend 960 simulator precision flow (see README.md): pre-compile the w8densescaled
kernels for --npu-arch=dav-9201 with the CANN 9.2.0-A6 toolkit into TILELANG_CACHE_DIR, without a
device, so the npusim run can hit the cache and skip compilation.

Builder arguments mirror exactly what bench_nk / bench_batch / bench_group will request with
cube_core_num == --cores (the 960 simulator reports 64). Also generates the PR#47-equivalent
"shadow" template headers into simshim/inc when SIM92_960_HACKS is set (see sitecustomize.py).

Path overrides (env): W8_EXAMPLE_DIR, W8_REPO_DIR. Defaults are relative to this file
(<repo>/examples/ascend/w8densescaled/sim960/).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.environ.get("W8_EXAMPLE_DIR") or os.path.dirname(HERE)
REPO = os.environ.get("W8_REPO_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SHIM_INC = os.path.join(HERE, "simshim", "inc")
sys.path.insert(0, EXAMPLE)


def make_template_shadows():
    """Generate shim copies of two Ascend template headers with the tilelang-asc PR#47 fixes, so the
    generated kernel compiles with CANN 9.2.0-A6 without touching the checkout. The shim dir is put
    before tilelang's own -I<repo>/src, so `<tl_templates/ascend/common.h>` resolves to it.
      common.h: include acl/acl.h *after* the simt_api headers (otherwise acl_rt.h sees no `dim3`).
      debug.h:  cast block_idx to int before printf (deleted-ctor error on __cce_builtin_block_idx_t)."""
    src = os.path.join(REPO, "src", "tl_templates", "ascend")
    dst = os.path.join(SHIM_INC, "tl_templates", "ascend")
    os.makedirs(dst, exist_ok=True)
    common = open(os.path.join(src, "common.h"), encoding="utf-8").read()
    assert '#include "acl/acl.h"\n' in common
    common = common.replace('#include "acl/acl.h"\n', "", 1)
    anchor = '#include "simt_api/asc_simt.h"\n'
    assert anchor in common
    common = common.replace(anchor, anchor + '#include "acl/acl.h"\n', 1)
    with open(os.path.join(dst, "common.h"), "w", encoding="utf-8") as fh:
        fh.write("// [simshim] generated from the checkout: acl/acl.h moved after simt_api includes "
                 "(tilelang-asc PR#47 ordering, needed for CANN 9.2.0-A6)\n" + common)
    debug = open(os.path.join(src, "debug.h"), encoding="utf-8").read()
    old = "TL_DEFINE_ASCEND_DEBUG(__aicore__, block_idx)"
    assert old in debug
    debug = debug.replace(old, "TL_DEFINE_ASCEND_DEBUG(__aicore__, (int)block_idx)", 1)
    with open(os.path.join(dst, "debug.h"), "w", encoding="utf-8") as fh:
        fh.write("// [simshim] generated from the checkout: block_idx cast to int before printf "
                 "(tilelang-asc PR#47, needed for CANN 9.2.0-A6)\n" + debug)
    print(f"template shadows written to {dst}", flush=True)


def use_repo_tilelang():
    """Make `import tilelang` resolve to this checkout (the candidate implementation).

    A venv may hold an editable install of another tilelang whose ScikitBuildRedirectingFinder
    redirects *every* `tilelang.*` import to that install, bypassing PYTHONPATH. Removing that
    finder lets the standard path finder resolve this checkout, which must be on sys.path."""
    before = len(sys.meta_path)
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    print(f"removed editable tilelang finder: {before - len(sys.meta_path)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["dense", "batch", "group"])
    ap.add_argument("--cases", nargs="+", action="append", required=True)
    ap.add_argument("--g", type=int, default=28)
    ap.add_argument("--seed", type=int, default=1214)
    ap.add_argument("--m-min", type=int, default=1)
    ap.add_argument("--m-max", type=int, default=3584)
    ap.add_argument("--cores", type=int, default=64, help="cube_core_num the simulator reports")
    ap.add_argument("--tilelang-from-repo", action="store_true",
                    help="use this checkout's own tilelang (the candidate implementation)")
    a = ap.parse_args()
    cases = [c for group in a.cases for c in group]
    if a.tilelang_from_repo:
        use_repo_tilelang()
    if os.environ.get("SIM92_960_HACKS"):
        make_template_shadows()

    from sg_plan import PROJECTIONS, launch_grid
    from sg_scale import build_scale
    from bench_group import route  # pure python, no torch

    def grid(n, sizes):
        return launch_grid(a.cores, n, sizes)

    plan = []  # (label, builder)
    for key in dict.fromkeys(cases):
        _, n, k = PROJECTIONS[key]
        if a.kind == "dense":
            sizes = (3584,)
            plan += [
                (f"{key} scaleA rows=3584 K={k}", lambda k=k: build_scale(True, 3584, k)),
                (f"{key} scaleB rows={n} K={k}", lambda k=k, n=n: build_scale(False, n, k)),
                (f"{key} dense N={n} K={k} cores={grid(n, sizes)}",
                 lambda k=k, n=n, s=sizes: __import__("sg_kernel").build_dense(n, k, grid(n, s))),
            ]
        elif a.kind == "batch":
            sizes = (3584,) * a.g
            plan += [
                (f"{key} scaleA rows=3584 K={k} G={a.g}", lambda k=k: build_scale(True, 3584, k, a.g)),
                (f"{key} scaleB rows={n} K={k} G={a.g}", lambda k=k, n=n: build_scale(False, n, k, a.g)),
                (f"{key} batch G={a.g} N={n} K={k} cores={grid(n, sizes)}",
                 lambda k=k, n=n, s=sizes: __import__("sg_batch_kernel").build_batch(a.g, n, k, grid(n, s))),
            ]
        else:
            sizes = tuple(route(a.g, a.seed, a.m_min, a.m_max))
            plan += [
                (f"{key} groupSFA K={k}", lambda k=k: __import__("sg_group_kernel").build_group_sfa(k)),
                (f"{key} scaleB rows={n} K={k} G={a.g}", lambda k=k, n=n: build_scale(False, n, k, a.g)),
                (f"{key} group G={a.g} N={n} K={k} cores={grid(n, sizes)} sizes={sizes}",
                 lambda k=k, n=n, s=sizes: __import__("sg_group_kernel").build_group(a.g, n, k, grid(n, s))),
            ]

    import shutil
    import tilelang
    print(f"tilelang={tilelang.__file__}", flush=True)
    print(f"cache={os.environ.get('TILELANG_CACHE_DIR')} arch={os.environ.get('ASCEND_NPU_ARCH')} "
          f"bisheng={shutil.which('bisheng')}", flush=True)
    failed = 0
    for label, fn in plan:
        t = time.time()
        try:
            fn()
            print(f"OK    {label}  ({time.time()-t:.1f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            msg = str(exc).split("Source:")[0][-1500:]
            print(f"FAIL  {label}  ({time.time()-t:.1f}s)\n{msg}", flush=True)
    print(f"precompile {a.kind}: {len(plan)-failed}/{len(plan)} kernels ok", flush=True)
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
