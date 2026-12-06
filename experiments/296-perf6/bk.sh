#!/bin/bash
# w296 bk.sh NAME [DEFINES] -- remote: the ktqi kernel plugin + bench_twopass / test_ks / test_moe / test_rerank of src-NAME against stock
# radiance 2.6.0 -> build-NAME (DEFINES: extra -D flags for experiment builds). Log logs/bk-NAME.log. w286's bk.sh.
. $(dirname "$0")/env.sh
N=$1; F=${2:-}; cd $W/src-$N || exit 1
# w296: ccache + the build tree in RAM (user 12-06): $W/build-N is a symlink to $RAMBUILD/w296/build-N
. /data/q27/tools/build-env.sh; mkdir -p $RAMBUILD/w296/build-$N; [ -L $W/build-$N ] || { rm -rf $W/build-$N; ln -s $RAMBUILD/w296/build-$N $W/build-$N; }
{ cmake -S . -B $W/build-$N -G Ninja -DCMAKE_PREFIX_PATH=$SDK -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/plug-$N \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DKTQ_OOT_GFX12_TARGETS=gfx1201 -DCMAKE_HIP_FLAGS="$F" -DCMAKE_CXX_FLAGS="$F" -DCMAKE_C_FLAGS="$F" \
  -DKTQ_BUILD_TESTS=ON -DKTQ_BUILD_KERNELS=ON -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_BAILING=OFF -DKTQ_BUILD_NEMOTRONH=OFF \
  -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_GEMMA4=OFF -DKTQ_BUILD_RICURSIVE=OFF -DKTQ_BUILD_QWEN4=OFF &&
  nice -n 5 cmake --build $W/build-$N -j${J:-14} --target ktqi bench_twopass test_ks ${TARGETS:-}; echo "BK_RC=$?"; } > $W/logs/bk-$N.log 2>&1
tail -n 1 $W/logs/bk-$N.log
