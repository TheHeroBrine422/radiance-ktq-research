#!/bin/bash
# w375 fin.sh: perf3-common finishing checks on dad1 for the final head (src = this branch): verify_oot (full build, host tests,
# rad-info, rad-schemas, chain audit, spill audit, recipes, isolated builds), libr4d/isa res.sh / waterfall.sh / selftest.sh over the
# full build tree, GPU ctests, radisa over ktqi's HIP sources (the only device code these plugins load). Logs in fin/.
export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
W=/data/w375; F=$W/fin; mkdir -p $F; cd $W/src
while pgrep -x q3.sh > /dev/null || pgrep -x q4.sh > /dev/null; do sleep 30; done
JOBS=12 nice bash tools/verify_oot.sh /data/w366/sdk290 $W/voot -DCMAKE_HIP_ARCHITECTURES=gfx1201 > $F/voot.log 2>&1; echo "EXIT $?" >> $F/voot.log
S=/data/w366/radiance-src/libr4d/isa
BUILD=$W/voot/full ROCM=/opt/rocm ISA_OUT=$F/isa-res sh $S/res.sh > $F/res.txt 2> $F/res.err; echo "EXIT $?" >> $F/res.txt
BUILD=$W/voot/full ROCM=/opt/rocm ISA_OUT=$F/isa-wf sh $S/waterfall.sh > $F/waterfall.txt 2>&1; echo "EXIT $?" >> $F/waterfall.txt
sh $S/selftest.sh > $F/selftest.txt 2>&1; echo "EXIT $?" >> $F/selftest.txt
(cd $W/voot/full && flock /root/card0.lock env HIP_VISIBLE_DEVICES=0 ctest -L gpu --output-on-failure > $F/gpuctest.log 2>&1; echo "EXIT $?" >> $F/gpuctest.log)
R=/data/w366/rdna4-isa-suite
nice bash $R/check-tree.sh --compile-commands $W/voot/full/compile_commands.json --jobs 8 --format json --out $F/radisa-ktqi.json \
  $W/src/plugins/ktqi --include '\.hip$' > $F/radisa-ktqi.log 2>&1; echo "EXIT $?" >> $F/radisa-ktqi.log
echo FINDONE
