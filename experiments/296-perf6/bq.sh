#!/bin/bash
# w296 bq.sh NAME -- remote: the qwen35_ktq plugin + its host test of src-NAME against stock radiance 2.6.0 (ccache, tree in RAM)
# -> build-q-NAME; runs qwen35_ktq_test. Log logs/bq-NAME.log (last line BQ_RC=).
. $(dirname "$0")/env.sh
N=$1; cd $W/src-$N || exit 1
. /data/q27/tools/build-env.sh; B=$RAMBUILD/w296/build-q-$N; mkdir -p $B
{ cmake -S . -B $B -G Ninja -DCMAKE_PREFIX_PATH=$SDK -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/plugq-$N \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DKTQ_OOT_GFX12_TARGETS=gfx1201 -DKTQ_BUILD_TESTS=ON -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF \
  -DKTQ_BUILD_QWEN35=ON -DKTQ_BUILD_BAILING=OFF -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_GEMMA4=OFF -DKTQ_BUILD_RICURSIVE=OFF \
  -DKTQ_BUILD_QWEN4=OFF && nice -n 5 cmake --build $B -j${J:-16} && (cd $B && ctest -R qwen35 --output-on-failure); echo "BQ_RC=$?"; } > $W/logs/bq-$N.log 2>&1
tail -n 1 $W/logs/bq-$N.log
