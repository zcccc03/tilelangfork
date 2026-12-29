# common env for round-2 experiments (sourced with R2EXP=<B2|A1|S2|baseline-L0-2|baseline-L0-1> set)
W=/home/z00957486/workspace; R=$W/tilelang_w8; EX=$R/examples/ascend/w8densescaled
R2=$W/a6-demo/l0-diagnosis-round2-20261229-1050
source $W/env_a6.sh >/dev/null 2>&1          # CANN 9.2.0-A6 + venv (npusim lives here)
export ASCEND_NPU_ARCH=dav-9201
export TILELANG_CACHE_DIR=$R2/$R2EXP/cache
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$R2/shim:$EX${PYTHONPATH:+:$PYTHONPATH}
export W8_EXAMPLE_DIR=$EX W8_REPO_DIR=$R W8_USE_REPO_TILELANG=1
export W8_CAPTURE_DIR=$R2/$R2EXP/src
export PATH=$W/venv_a6/bin:$PATH
PY=$W/venv_a6/bin/python
# precompile-only vars (unset for runs): SIM92_960_HACKS, W8_PLAN_OVERRIDE, W8_CODE_PATCH
