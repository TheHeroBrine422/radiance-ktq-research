#!/bin/bash
# kl463.sh -- build-vs-build KL smoke (20 public docs, prefill path, TP2 cards 2,3; caller holds the locks): record with main, score main (A/A floor)
# and merged against it. Needs res/main-off-1.yaml from the speed rounds.
set -u
W=/hero/q27/w463; T=$W/tools; R=$W/res
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
export ROCR_VISIBLE_DEVICES=2,3 KTQI_MOE_H_A8=1
python3 -I $T/mkcorpus463.py $R/kl.jsonl || exit 1
run() { # NAME BUILD line...
  n=$1 b=$2; shift 2
  [ -e $R/$n.done ] && return 0
  cp $R/main-off-1.yaml $R/$n.yaml; for l in "$@"; do echo "    $l" >> $R/$n.yaml; done
  sed -i "/vision-tower-placement/d" $R/$n.yaml
  RADIANCE_HOME=$W/home-$b timeout 1800 $W/sdk2120/bin/radiance --config $R/$n.yaml > $R/$n.log 2>&1 && touch $R/$n.done || { echo "FAILED $n"; tail -n 20 $R/$n.log; }
}
rm -rf $R/kld-ref.part
[ -e $R/kl-rec.done ] || { run kl-rec main "kld-record: $R/kld-ref" "kld-corpus: $R/kl.jsonl"; }
run kl-aa main "kld-ref: $R/kld-ref" "kld-out: $R/kl-aa.json"
run kl-merged merged "kld-ref: $R/kld-ref" "kld-out: $R/kl-merged.json"
echo KL_DONE
