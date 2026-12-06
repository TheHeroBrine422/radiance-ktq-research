#!/bin/bash
# w296 verifyc.sh NAME -- box2: the CPU half of verify.sh (tools/verify_oot.sh: full + isolated builds, host tests, rad-info, rad-schemas;
# then the chain audit) on src-NAME against stock v2.6.0, trees in RAM; logs/verify-NAME.{log,sum}. For a head whose HIP is unchanged
# from a tree that passed the GPU half (verify.sh): the GPU half is compared by the kernels' md5 instead (logs/verify-NAME.sum).
SDK=/data/q27/w300/sdk260; W=/data/q27/w296; N=$1; S=$W/logs/verify-$N.sum; : > $S; cd $W/src-$N || exit 1
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs:$SDK/lib
. /data/q27/tools/build-env.sh; V=$RAMBUILD/w296/verify-$N; mkdir -p $RAMBUILD/w296; rm -rf $V $W/verify-$N; ln -s $V $W/verify-$N
JOBS=${J:-12} nice -n 5 ./tools/verify_oot.sh $SDK $V -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DKTQ_OOT_GFX12_TARGETS=gfx1201 > $W/logs/verify-$N.log 2>&1
echo "verify_oot.sh rc=$? | $(grep -c 'tests passed, 0 tests failed' $W/logs/verify-$N.log) ctest runs all-pass | $(grep -ih 'ALL OOT CHECKS\|disagree' $W/logs/verify-$N.log | tail -n 3 | tr '\n' ';' | cut -c1-300)" >> $S
J=${J:-12} python3 -B tools/chain_scalar_audit_oot.py $V/full $V/chain-audit2 --check > $W/logs/verify-audit-$N.log 2>&1
echo "chain_scalar_audit_oot.py --check rc=$? | $(tail -n 1 $W/logs/verify-audit-$N.log | cut -c1-200)" >> $S
echo "qwen35_ktq_test: $(grep -h 'qwen35_ktq_test' $W/logs/verify-$N.log | grep -c Passed) Passed lines" >> $S
echo VERIFYC_DONE >> $S
