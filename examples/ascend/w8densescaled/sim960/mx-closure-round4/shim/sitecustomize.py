"""Round-2 shim (external, nothing in the checkout is modified). First on PYTHONPATH, used with
PYTHONSAFEPATH=1. Behaviours are all opt-in via environment variables:

  W8_USE_REPO_TILELANG=1    -> `import tilelang` resolves to the checkout (W8_REPO_DIR).
  SIM92_960_HACKS=bridge92  -> bisheng command adjustments needed to compile the dav-9201 codegen with
                               CANN 9.2.0-A6 (the toolkit that ships the Ascend 960 simulator):
                               prepend -D__BISHENG_CCEC__ -I <shim>/inc ; append -include <shim>/cube_capi_bridge_9201.h ;
                               drop --cce-disable-device-cvlink-mmap.
  W8_PLAN_OVERRIDE="bm=128,bn=128,mad_m=128,mad_n=128,num_l0_stages=2"
                            -> dataclasses.replace(sg_plan.FIXED, ...) right after `import sg_plan`
                               (must happen before sg_group_kernel / sg_kernel import it).
  W8_CAPTURE_DIR=<dir>      -> for every device compile: copy the exact tl_kernel.asc bisheng reads
                               (after any patch) to <dir>/<n>_<kernel>.asc, plus .cmd / .orig.
  W8_CODE_PATCH=A1|S2       -> rewrite the on-disk tl_kernel.asc (NOT the `code` argument) before
                               bisheng runs; every expected pattern must match exactly once, else the
                               compile is aborted (fail loudly, never silently compile the wrong text).
"""
import os
import sys

if os.environ.get("W8_USE_REPO_TILELANG") == "1":
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "ScikitBuildRedirectingFinder"]
    _repo = os.environ.get("W8_REPO_DIR")
    if _repo:
        while _repo in sys.path:
            sys.path.remove(_repo)
        sys.path.insert(0, _repo)

if os.environ.get("SIM92_960_HACKS"):
    _shim_dir = os.path.dirname(os.path.abspath(__file__))
    _pre = ["-D__BISHENG_CCEC__", "-I", os.path.join(_shim_dir, "inc")]
    _extra = ["-include", os.path.join(_shim_dir, "cube_capi_bridge_9201.h")]
    _opt = os.environ.get("SIM92_OPT_LEVEL")
    _cap = os.environ.get("W8_CAPTURE_DIR")
    _patch = os.environ.get("W8_CODE_PATCH", "")
    _n = [0]
    _busy = [False]       # re-entrancy guard: our own imports fire the audit event again
    _TARGET = "group_1214_kernel"   # the GEMM kernel; the two scale-pack kernels are never patched

    def _apply_patch(text):
        """Return (patched_text, log). Each substitution must match exactly `count` times."""
        log = []

        def sub(pattern, repl_src, count=1, flags=0):
            nonlocal text
            import re
            new, n = re.subn(pattern, repl_src, text, flags=flags)
            if n != count:
                raise RuntimeError(f"[round2] code patch {_patch!r}: expected {count} match(es) for "
                                   f"{pattern!r}, found {n}")
            log.append(f"{pattern!r} -> {repl_src!r} x{n}")
            text = new
        if _patch == "W0":
            # S2's strict serialisation (explicit M->MTE1 event 2) + MX scale copies always target the
            # base slot (dst = 0) while the DATA addresses keep alternating 0 / 32768.
            # PASS  => the MMAD reads the base slot regardless of its data address (round-2 inference).
            # FAIL  => the MMAD reads a slot keyed by its own data address (never written for j=1 here).
            n_off = text.count("(j * 32768)")
            if n_off != 6:
                raise RuntimeError(f"[round2] W0 expects the double-buffer source, found {n_off} offsets")
            sub(r"asc_copy_l12l0a_mx\(\(uint64_t\)\(uintptr_t\)\(\(\(__ca__ fp8_e4_t\*\)la \+ \(j \* 32768\)\)\) / 16, ",
                "asc_copy_l12l0a_mx((uint64_t)0, ", 1)
            sub(r"asc_copy_l12l0b_mx\(\(uint64_t\)\(uintptr_t\)\(\(\(__cb__ fp8_e4_t\*\)lb \+ \(j \* 32768\)\)\) / 16, ",
                "asc_copy_l12l0b_mx((uint64_t)0, ", 1)
            sub(r"(for \(int32_t j = 0; j < 2; \+\+j\) \{\n)",
                r"\1        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));\n", 1)
            sub(r"(  asc_sync_notify\(PIPE_M, PIPE_MTE1, static_cast<event_t>\(1\)\);\n)",
                r"\1  asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));\n", 1)
            sub(r"(        asc_sync_notify\(PIPE_M, PIPE_MTE1, static_cast<event_t>\(j\)\);\n)",
                r"\1        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));\n", 1)
            sub(r"(  asc_sync_wait\(PIPE_M, PIPE_MTE1, static_cast<event_t>\(1\)\);\n)",
                r"\1  asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));\n", 1)
            log.append("MX dst: (la|lb + j*32768)/16 -> constant 0; data addresses untouched; serialised like S2")
        elif _patch == "M8":
            # Base = default double-buffered source. Only the MX-scale destination mapping changes:
            # CANN 9.2.0-A6 dav_9201 basic API uses MX_BUFFER_SCALE = 8 (data address in 8-byte
            # units), tilelang emits / 16. Exactly the two asc_copy_l12l0{a,b}_mx dst arguments.
            line_pat = r"(asc_copy_l12l0[ab]_mx\([^\n]*?) / 16, "
            sub(line_pat, r"\1 / 8, ", 2)
            if " / 16" in text:
                raise RuntimeError("[round2] M8: unexpected remaining '/ 16' in the kernel")
            n_off = text.count("(j * 32768)")
            if n_off != 6:
                raise RuntimeError(f"[round2] M8 expects the double-buffer source, found {n_off} offsets")
            log.append("MX dst mapping: (la|lb + j*32768) / 16  ->  / 8   (data addresses untouched)")
        elif _patch == "A1":
            # Base = num_l0_stages=1 source. Only the L0A/L0B base pointers move; every
            # asc_copy_l12l0a/_l0b/_l0a_mx/_l0b_mx/asc_mmad_mx references them symbolically.
            if "(j * 32768)" in text:
                raise RuntimeError("[round2] A1 expects the num_l0_stages=1 (single-buffer) source")
            sub(r"__ca__ fp8_e4_t \*la = \(__ca__ fp8_e4_t \*\)0;",
                "__ca__ fp8_e4_t *la = (__ca__ fp8_e4_t *)32768;", 1)
            sub(r"__cb__ fp8_e4_t \*lb = \(__cb__ fp8_e4_t \*\)0;",
                "__cb__ fp8_e4_t *lb = (__cb__ fp8_e4_t *)32768;", 1)
            must = {  # all five instruction families still reference la / lb (one MMAD site)
                "asc_copy_l12l0a": "asc_copy_l12l0a(((__ca__ fp8_e4_t*)la), ",
                "asc_copy_l12l0b": "asc_copy_l12l0b(((__cb__ fp8_e4_t*)lb), ",
                "asc_copy_l12l0a_mx": "(uintptr_t)(((__ca__ fp8_e4_t*)la)) / 16",
                "asc_copy_l12l0b_mx": "(uintptr_t)(((__cb__ fp8_e4_t*)lb)) / 16",
                "asc_mmad_mx": "((__ca__ fp8_e4_t*)la), ((__cb__ fp8_e4_t*)lb)",
            }
            for k, pat in must.items():
                n = text.count(pat)
                if n != 1:
                    raise RuntimeError(f"[round2] A1: {k} references la/lb {n} times (expected 1)")
                log.append(f"checked {k} -> la/lb x1")
            if text.count("(__cbuf__ uint8_t *)0") != 1 or text.count("(__cc__ float *)0") != 1:
                raise RuntimeError("[round2] A1: L1 base / acc base unexpectedly changed")
        elif _patch in ("E8FULL", "E16FULL"):
            # Round-4 closure: make the WRITE side and the READ side agree, using the
            # 12-arg explicit asc_mmad_mx (CANN 9.2.0-A6 dav_9201 signature:
            #   asc_mmad_mx(c, a, scale_a, b, scale_b, m, k, n, unit_flag, disable_gemv,
            #               c_matrix_source, c_matrix_init_val))
            # E8FULL : write dst = data/8  AND read scale = data/8   (CANN dav_9201 convention)
            # E16FULL: write dst = data/16 AND read scale = data/16  (tilelang's own mapping, as control)
            div = "8" if _patch == "E8FULL" else "16"
            n_off = text.count("(j * 32768)")
            if n_off != 6:
                raise RuntimeError(f"[round4] {_patch} expects the double-buffer source, found {n_off} offsets")

            # (1) MX scale write destinations: ... / 16,  ->  ... / <div>,
            sub(r"(asc_copy_l12l0a_mx\([^\n]*?\)) / 16, ", r"\1 / " + div + ", ", 1)
            sub(r"(asc_copy_l12l0b_mx\([^\n]*?\)) / 16, ", r"\1 / " + div + ", ", 1)

            # (2) MMAD: 10-arg implicit -> 12-arg explicit with the same mapping on the read side.
            old_mmad = ("asc_mmad_mx(((__cc__ float*)acc), ((__ca__ fp8_e4_t*)la + (j * 32768)), "
                        "((__cb__ fp8_e4_t*)lb + (j * 32768)), "
                        "256, 128, 256, 0, 1, 0, ((kk == 0) && (j == 0)));")
            new_mmad = ("asc_mmad_mx(((__cc__ float*)acc), "
                        "((__ca__ fp8_e4_t*)la + (j * 32768)), "
                        "(__ca__ fp8_e8m0_t*)((uint64_t)(uintptr_t)(((__ca__ fp8_e4_t*)la + (j * 32768))) / " + div + "), "
                        "((__cb__ fp8_e4_t*)lb + (j * 32768)), "
                        "(__cb__ fp8_e8m0_t*)((uint64_t)(uintptr_t)(((__cb__ fp8_e4_t*)lb + (j * 32768))) / " + div + "), "
                        "256, 128, 256, 0, 1, 0, ((kk == 0) && (j == 0)));")
            import re as _re4
            sub(_re4.escape(old_mmad), lambda m: new_mmad, 1)

            log.append(f"MX write dst: /16 -> /{div}; asc_mmad_mx: 10-arg -> 12-arg explicit scale data/{div}; "
                       "data addresses and the async double-buffer pipeline untouched")
        elif _patch == "S2":
            # Base = default double-buffered source. Addresses untouched (6 occurrences of the
            # j*32768 offset), every original notify/wait kept. Strict serialisation through a
            # dedicated cross-pipe event on the M->MTE1 pair (id 2 is unused there: only 0/1 are
            # used for the double buffers): armed once in the prologue, set after every MMAD,
            # waited by MTE1 before each j-iteration's L0/MX-scale copies, drained once at the end.
            # (A first attempt used asc_sync_pipe(PIPE_M) = pipe_barrier; the instruction is emitted
            #  but npusim's trace showed it does not delay MTE1 issue, see S2-pipebarrier/.)
            n_off = text.count("(j * 32768)")
            if n_off != 6:
                raise RuntimeError(f"[round2] S2 expects the double-buffer source, found {n_off} offsets")
            sub(r"(for \(int32_t j = 0; j < 2; \+\+j\) \{\n)",
                r"\1        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));\n", 1)
            sub(r"(  asc_sync_notify\(PIPE_M, PIPE_MTE1, static_cast<event_t>\(1\)\);\n)",
                r"\1  asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));\n", 1)
            sub(r"(        asc_sync_notify\(PIPE_M, PIPE_MTE1, static_cast<event_t>\(j\)\);\n)",
                r"\1        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));\n", 1)
            sub(r"(  asc_sync_wait\(PIPE_M, PIPE_MTE1, static_cast<event_t>\(1\)\);\n)",
                r"\1  asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));\n", 1)
            log.append("addresses: kept la/lb + j*32768, MX dst = (la + j*32768)/16")
        else:
            raise RuntimeError(f"[round2] unknown W8_CODE_PATCH={_patch!r}")
        return text, log

    def _patch_bisheng():
        try:
            import tilelang.contrib.bisheng as _b
        except Exception:  # noqa: BLE001
            return
        if not getattr(_b._run_command, "_round2", False):
            _orig_run = _b._run_command

            def _run(command, code, verbose, stage):
                cmd = [c for c in command if c != "--cce-disable-device-cvlink-mmap"]
                if stage == "device compilation":
                    src_path = [c for c in cmd if c.endswith("tl_kernel.asc")]
                    if len(src_path) != 1:
                        raise RuntimeError(f"[round2] cannot locate tl_kernel.asc in {cmd}")
                    path = src_path[0]
                    on_disk = open(path, encoding="utf-8").read()
                    is_target = _TARGET in on_disk
                    log = []
                    if _patch and is_target:
                        patched, log = _apply_patch(on_disk)
                        with open(path, "w", encoding="utf-8") as fh:   # what bisheng really reads
                            fh.write(patched)
                        import sys as _s
                        print("\n".join(["[round2] patched " + path] + log), file=_s.stderr, flush=True)
                    elif _patch:
                        import sys as _s
                        print(f"[round2] '{_patch}' not applicable to this kernel (not {_TARGET}): compiled unchanged", file=_s.stderr, flush=True)
                    if _cap:
                        os.makedirs(_cap, exist_ok=True)
                        import hashlib
                        import json
                        import re
                        final = open(path, encoding="utf-8").read()
                        kname = (re.search(r"void\s+(\w+_kernel)\s*\(", final) or [None, "kernel"])[1]
                        base = os.path.join(_cap, f"{_n[0]:02d}_{kname}")
                        _n[0] += 1
                        with open(base + ".asc", "w", encoding="utf-8") as fh:
                            fh.write(final)
                        with open(base + ".cmd", "w", encoding="utf-8") as fh:   # command actually run
                            fh.write(" ".join(cmd) + "\n")
                        info = dict(patch=_patch or None, kernel=kname,
                                    patched=bool(_patch and is_target),
                                    sha256_asc=hashlib.sha256(final.encode()).hexdigest(),
                                    n_patch_ops=len(log) if _patch else 0,
                                    gcc_include=None)
                        with open(base + ".meta", "w", encoding="utf-8") as fh:
                            json.dump(info, fh, indent=1)
                return _orig_run(cmd, code, verbose, stage)

            _run._round2 = True
            _b._run_command = _run
        if not getattr(_b.get_bisheng_compile_options, "_round2", False):
            _orig = _b.get_bisheng_compile_options

            def _patched(npu_arch=None, options=None):
                res = _orig(npu_arch, options)
                if _opt is not None:
                    res = [f"-O{_opt}" if r in ("-O0", "-O1", "-O2", "-O3", "-Os") else r for r in res]
                return [*_pre, *res, *_extra]

            _patched._round2 = True
            _b.get_bisheng_compile_options = _patched

    def _audit(event, args):
        if _busy[0]:
            return
        if event == "import" and args and args[0] == "tilelang.contrib.bisheng":
            _busy[0] = True
            _patch_bisheng()
            _busy[0] = False

    sys.addaudithook(_audit)
    if "tilelang.contrib.bisheng" in sys.modules:
        _patch_bisheng()

# ---- Plan override (same mechanism as the earlier shim_l0): right after `import sg_plan` ----
_plan = os.environ.get("W8_PLAN_OVERRIDE")
if _plan:
    def _planpatch():
        import dataclasses
        try:
            import sg_plan
        except Exception as exc:  # noqa: BLE001
            print(f"[round2] planpatch skipped: {exc}", file=sys.stderr, flush=True)
            return
        kw = {}
        for item in _plan.split(","):
            k, v = item.split("=")
            kw[k.strip()] = int(v)
        old = sg_plan.FIXED
        new = dataclasses.replace(old, **kw)
        if new != old:                      # the `import` audit event also fires for cached imports
            sg_plan.FIXED = new
            print(f"[round2] plan replaced: {kw} -> {new}", file=sys.stderr, flush=True)

    def _plan_audit(event, args):
        if event == "import" and args and args[0] == "sg_plan" and not getattr(_plan_audit, "busy", False):
            _plan_audit.busy = True
            _planpatch()
            _plan_audit.busy = False

    sys.addaudithook(_plan_audit)
