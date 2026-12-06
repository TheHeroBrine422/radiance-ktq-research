#!/bin/bash
# w296 isa296.sh NAME -- box2: the finishing ISA checks on verify-NAME/full (built by verify.sh): radiance mainline libr4d/isa (v2.6.0 source:
# selftest.sh, res.sh, waterfall.sh), spillelf.py (spills from the .so metadata) + rescmp.py (res.sh vs metadata vs radisa), and radisa
# check-tree over the ktqi HIP files (the only HIP the pass-6 branch touches) -> isa/, radisa/. Base: w300 / w301's `g` (= afe284d's code).
cd /data/q27/w296; mkdir -p isa radisa
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
N=$1; B=$PWD/verify-$N/full; I=/data/q27/w300/src-stock260/libr4d/isa; S=/data/q27/tools/rdna4-isa-suite
sh $I/selftest.sh > isa/selftest.log 2>&1; echo "selftest rc=$?" > isa/run-$N.log
ISA_OUT=/tmp/r4disa-w296-$N BUILD=$B sh $I/res.sh > isa/res-$N.tsv 2> isa/res-$N.err; echo "res rc=$?" >> isa/run-$N.log
ISA_OUT=/tmp/r4disa-w296-$N BUILD=$B sh $I/waterfall.sh > isa/waterfall-$N.txt 2> isa/waterfall-$N.err; echo "waterfall rc=$?" >> isa/run-$N.log
python3 -I spillelf.py isa/spill-$N.json $B/radiance_home/kernels/*.so > isa/spill-$N.txt 2>&1; echo "spillelf rc=$?" >> isa/run-$N.log
DB=$B/compile_commands.json
F=$(python3 -I -c "
import json
d=json.load(open('$DB')); print(' '.join(sorted(set(e['file'] for e in d if e['file'].endswith('.hip') and '/plugins/ktqi/' in e['file']))))")
echo "radisa: $(echo $F | wc -w) files" >> isa/run-$N.log
bash $S/check-tree.sh --compile-commands $DB --jobs 8 --format json --out radisa/radisa-ktqi-$N.json $F > radisa/radisa-ktqi-$N.stdout 2> radisa/radisa-ktqi-$N.err
echo "radisa rc=$?" >> isa/run-$N.log
python3 -I rescmp.py isa/res-$N.tsv isa/spill-$N.json radisa/radisa-ktqi-$N.json > isa/rescmp-$N.txt 2>&1; echo "rescmp rc=$?" >> isa/run-$N.log
python3 -I radisa-cmp.py /data/q27/w300/radisa/radisa-ktqi-g.json radisa/radisa-ktqi-$N.json --spills > radisa/cmp-g-$N.txt 2>&1; echo "radisa-cmp rc=$?" >> isa/run-$N.log
echo ISA296 DONE >> isa/run-$N.log
