#!/bin/bash
# trace463.sh TAG BUILD SPEC CELL [PMC counters...] -- one rocprofv3 --kernel-trace run of the real server (TP2 cards 2,3; caller holds the locks):
# warm-up, then one bench463 cell. Output res/trace/TAG/{k_kernel_trace.csv.xz, rows.jsonl (windows), serve.log}; with PMC also k_counter_collection.csv.xz.
set -u
W=/hero/q27/w463; T=$W/tools; R=$W/res; O=$R/trace/$1; TAG=$1 B=$2 S=$3 CELL=$4; shift 4
[ -e $O/done ] && exit 0
rm -rf $O; mkdir -p $O
PMC=""; [ $# -gt 0 ] && PMC="--pmc $*"
export WRAP="/opt/rocm/bin/rocprofv3 --kernel-trace $PMC --output-format csv -d $O -o k --"
PORT=8463 $T/serve463.sh $B trace-$TAG $S || exit 1
RP=$(cat $R/trace-$TAG.pid)
case $CELL in dec:*) WARM=warm:${CELL#dec:} ;; *) WARM=warm:1 ;; esac
timeout 900 python3 -I $T/bench463.py 8463 $TAG $O/warm.jsonl $WARM 1 > $O/bench.log 2>&1
timeout 900 python3 -I $T/bench463.py 8463 $TAG $O/rows.jsonl $CELL 1 >> $O/bench.log 2>&1; RC=$?
kill -TERM $RP   # rocprofv3 execs the server: RP is radiance itself
for i in $(seq 1 600); do kill -0 $RP 2>/dev/null || break; sleep 1; done
kill -0 $RP 2>/dev/null && { echo "rocprofv3 did not finalise; SIGKILL"; kill -9 $RP; }
mv $R/trace-$TAG.serve.log $O/serve.log
for f in $(find $O -name '*.csv'); do xz -T6 -f $f; done
[ $RC = 0 ] && touch $O/done
echo "$TAG rc=$RC $(du -sh $O | cut -f1)"; sleep 3
