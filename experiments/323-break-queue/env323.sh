# env323.sh (box2) -- source: w323's job env (= w316's env316.sh with the w323 dirs) (rxq requant + qad316 trainer share the ROCm 7.14.1 pip devel + the venv); same as w306's with the w316 dirs
Q=/data/q27; W=$Q/w323; CODE=$W/code; PY=$Q/venv/bin/python
export ROCM_HOME=$Q/venv/lib/python3.14/site-packages/_rocm_sdk_devel ROCM_PATH=$ROCM_HOME
export PATH=$Q/venv/bin:$PATH PYTORCH_ROCM_ARCH=gfx1201 TORCH_EXTENSIONS_DIR=$W/build EXL3_QT_OPTIMIZED=1 OMP_NUM_THREADS=4 MAX_JOBS=8
export RXQ_RXM=$CODE RXQ_EXL3_SRC=$Q/w250/stage/exl3/exllamav3/exllamav3_ext RXQ_REFIT_CPU_FALLBACK=1
MODEL=$Q/models/qwen38-27b-bf16; HESS=$Q/challenge/hessians/calib; HOUT=$Q/w210/hout/bn1920
IN=$Q/w214; LEVEL0=$IN/lv/2.50; CALIB=$Q/challenge/golden/calib
export PYTHONDONTWRITEBYTECODE=1
