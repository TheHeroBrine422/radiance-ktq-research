#!/bin/bash
# w296 isa.sh NAME FILE [DEFINES] -- remote: device assembly of src-NAME/plugins/ktqi/FILE (e.g. ktqi_nt_mad_frac.hip) with the plugin's
# compile flags (--offload-device-only -S) -> $W/isa/NAME-FILE.s (w286's isa.sh)
. $(dirname "$0")/env.sh
N=$1; F=$2; D=${3:-}; S=$W/src-$N/plugins/ktqi; mkdir -p $W/isa
/opt/rocm/lib/llvm/bin/clang++ -DKTQI_BUILD_ID=\"isa\" -DKTQI_BUILD_TARGET=\"gfx1201\" -DRAD_HAVE_HIP=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 \
  -I$S -I$W/src-$N/common/ktqimport/include -I$W/src-$N/common/ktqimport/common -isystem $SDK/include/radiance \
  -O3 -DNDEBUG -std=gnu++20 --offload-arch=gfx1201 -fPIC -ffp-contract=off -g0 -mllvm=-amdgpu-enable-vopd=false $D \
  --offload-device-only -S -o $W/isa/$N-${F%.hip}.s -x hip $S/$F && echo ISA_OK $W/isa/$N-${F%.hip}.s
