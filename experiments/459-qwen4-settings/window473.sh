#!/bin/bash
# window473.sh -- the one 4-card window (box2): bf16 reference of Qwen4-35B-A3B on the KL slice, two bf16 self-reads (same settings; 1,024-token steps), statistics capture (trunk Hessians + every MoE input).
# Waits for all four card locks (order 2 3 0 1, gives up after 25 min), then runs; every step is skipped when its output exists. LOCKS=held: the caller holds the locks.
set -u
W=/hero/q27/w473; L=/data/q27/locks; M=/hero/q27/w387/q4-bf16.rad; S29=/hero/q27/w371/sdk290mm; S212=/hero/q27/w463/sdk2120; mkdir -p $W/logs $W/kl $W/cap/raw $W/cap/gram
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs ROCR_VISIBLE_DEVICES=0,1,2,3
unset HIP_VISIBLE_DEVICES
say() { echo "$(TZ=America/Chicago date +'%F %T CT') $*" >> $W/logs/events.log; }
if [ "${LOCKS:-}" != held ]; then
  exec 10>$L/card0.lock 11>$L/card1.lock 12>$L/card2.lock 13>$L/card3.lock; t1=$SECONDS; say "window: waiting (order 2 3 0 1, at most 25 min)"
  for i in 2 3 0 1; do left=$((1500 - SECONDS + t1)); [ $left -gt 0 ] && flock -w $left $((10+i)) || { say "window: GAVE UP waiting for card $i, all released"; exit 1; }; say "window: card $i"; done
fi
t0=$SECONDS; say "window: start"
mem() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
[ $(mem) -ge 30 ] || { say "window: only $(mem) GB MemAvailable, stop"; exit 1; }
[ $(df --output=avail -BG /hero | tail -n 1 | tr -dc 0-9) -ge 475 ] || { say "window: /hero would fall below 300 GB, stop"; exit 1; }
H=$W/home29; if [ ! -e $H/ok ]; then rm -rf $H; mkdir -p $H/architectures
  for e in $S29/share/radiance/*; do n=$(basename $e); [ $n = architectures ] || ln -s $e $H/$n; done
  for f in $S29/share/radiance/architectures/*; do ln -s $f $H/architectures/; done
  rm $H/architectures/qwen4exp_fp8.so; cp $W/tbuild/radiance_home/architectures/qwen4exp_fp8.so $H/architectures/; touch $H/ok; fi
run() { # NAME SDK HOME BATCH line...
  local n=$1 sdk=$2 home=$3 b=$4; shift 4; [ -e $W/kl/$n.ok ] && return 0
  { printf 'memory:\n  host-headroom-mib: 4096\nmodels:\n  q:\n    model: %s\n    tp: 4\n    kv-cache-dtype: bf16\n    max-model-len: 17408\n    max-num-seqs: 1\n    max-num-batched-tokens: %s\n    ngram-placement: disk\n    checkpoint-slots: 8\n    num-speculative-tokens: 0\n' $M $b; for l in "$@"; do echo "    $l"; done; } > $W/kl/$n.yaml
  local t=$SECONDS; RADIANCE_HOME=$home timeout ${TMO:-1500} $sdk/bin/radiance --config $W/kl/$n.yaml > $W/kl/$n.log 2>&1; local rc=$?
  say "$n rc=$rc $((SECONDS-t)) s: $(grep -E 'kld:|calib:' $W/kl/$n.log | tail -n 1 | cut -c1-160)"; [ $rc = 0 ] && touch $W/kl/$n.ok; return $rc; }
H212=${H212:-/hero/q27/w463/home-main}
rec() { rm -rf $W/kl/ref; run record $1 $2 2048 "kld-record: $W/kl/ref" "kld-corpus: $W/corpus/kl.jsonl" "kld-top: 512"; }
if [ ! -e $W/kl/record.ok ]; then
  if rec $S212 $H212; then echo "$S212 $H212" > $W/kl/sdk; else say "2.12 did not record: 2.9 instead"; cp $W/kl/record.log $W/kl/record212.log; rec $S29 $S29/share/radiance && echo "$S29 $S29/share/radiance" > $W/kl/sdk; fi
fi
[ -e $W/kl/record.ok ] || { say "window: no reference, stop"; exit 1; }
read sdk home < $W/kl/sdk
export RADIANCE_CALIB_ROWS=1 RADIANCE_CALIB_ROWS_EXPERT=0 RADIANCE_CALIB_RAW_DIR=$W/cap/raw
[ -e $W/kl/capture.ok ] || rm -f $W/cap/raw/* $W/cap/gram/*
TMO=2400 run capture $S29 $H 2048 "calib-corpus: $W/corpus/cap.jsonl" "calib-dir: $W/cap/gram"
unset RADIANCE_CALIB_ROWS RADIANCE_CALIB_ROWS_EXPERT RADIANCE_CALIB_RAW_DIR
run aa $sdk $home 2048 "kld-ref: $W/kl/ref" "kld-out: $W/kl/aa.json"
run aa1024 $sdk $home 1024 "kld-ref: $W/kl/ref" "kld-out: $W/kl/aa1024.json"
say "window: done after $((SECONDS-t0)) s"; ls $W/kl/*.ok | wc -l
