"""Auto-imported at every interpreter start when this directory is first on PYTHONPATH (run the
scripts with PYTHONSAFEPATH=1 so the example dir's own bench_960.py is not preferred).

Two independent opt-in behaviours:
  W8_USE_REPO_TILELANG=1  -> remove another editable tilelang install's redirect finder from
                             sys.meta_path so `import tilelang` resolves to this checkout (the
                             candidate implementation), which must be on sys.path / PYTHONPATH.
  SIM92_960_HACKS=bridge92 -> (precompile phase only) adjust tilelang's bisheng command line so the
                             dav-9201 codegen compiles with CANN 9.2.0-A6 (the toolkit that ships the
                             Ascend 960 simulator):
                               prepend  -D__BISHENG_CCEC__  -I <simshim>/inc
                               append   -include <simshim>/cube_capi_bridge_9201.h
                               drop     --cce-disable-device-cvlink-mmap  (rejected by that bisheng)
                             <simshim>/inc holds PR#47-equivalent shadow copies of common.h / debug.h
                             generated from the checkout by sim_precompile.py.
Nothing here changes kernel arithmetic or data layout; see README.md and the bridge header.
"""
import os
import sys

if os.environ.get("W8_USE_REPO_TILELANG") == "1":
    _before = len(sys.meta_path)
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]
    _repo = os.environ.get("W8_REPO_DIR")
    if _repo:
        # make sure the checkout is where `import tilelang` resolves (workers are separate processes
        # and do not get sim_precompile.py's explicit sys.path handling)
        while _repo in sys.path:
            sys.path.remove(_repo)
        sys.path.insert(0, _repo)
    if os.environ.get("W8_SHIM_VERBOSE"):
        print(f"[simshim] removed editable tilelang finder ({_before - len(sys.meta_path)}); "
              f"sys.path[0]={sys.path[0]}", file=sys.stderr)

if os.environ.get("SIM92_960_HACKS") == "bridge92":
    _shim_dir = os.path.dirname(os.path.abspath(__file__))
    _pre = ["-D__BISHENG_CCEC__", "-I", os.path.join(_shim_dir, "inc")]
    _extra = ["-include", os.path.join(_shim_dir, "cube_capi_bridge_9201.h")]
    # SIM92_OPT_LEVEL=<N>: replace tilelang's default -O2 (e.g. 0) to tell a bisheng optimisation
    # miscompile apart from codegen / algorithm issues. Use a separate TILELANG_CACHE_DIR per level:
    # the kernel cache key does not include this flag.
    _opt = os.environ.get("SIM92_OPT_LEVEL")

    def _patch_bisheng():
        try:
            import tilelang.contrib.bisheng as _b
        except Exception:  # noqa: BLE001
            return
        if not getattr(_b.get_bisheng_compile_options, "_simshim_patched", False):
            _orig = _b.get_bisheng_compile_options

            def _patched(npu_arch=None, options=None):
                res = _orig(npu_arch, options)
                if _opt is not None:
                    res = [f"-O{_opt}" if r in ("-O0", "-O1", "-O2", "-O3", "-Os") else r for r in res]
                # the shadow -I must precede tilelang's own -I<repo>/src
                return [*_pre, *res, *_extra]

            _patched._simshim_patched = True
            _b.get_bisheng_compile_options = _patched
        if not getattr(_b._run_command, "_simshim_patched", False):
            _orig_run = _b._run_command

            def _run(command, code, verbose, stage):
                return _orig_run([c for c in command if c != "--cce-disable-device-cvlink-mmap"],
                                 code, verbose, stage)

            _run._simshim_patched = True
            _b._run_command = _run
        if os.environ.get("W8_SHIM_VERBOSE"):
            print(f"[simshim] bisheng options patched (prepend {_pre}, append {_extra}, "
                  f"opt={_opt if _opt is not None else 'default'}, drop cvlink-mmap flag)", file=sys.stderr)

    def _audit(event, args):
        if event == "import" and args and args[0] == "tilelang.contrib.bisheng":
            _patch_bisheng()

    sys.addaudithook(_audit)          # standard post-import hook
    if "tilelang.contrib.bisheng" in sys.modules:
        _patch_bisheng()
