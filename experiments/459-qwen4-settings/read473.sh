#!/bin/bash
# read473.sh CARD K ARM[@REP] ... -- one card, its lock taken per arm: writes the arm's scales into K's container and reads the KL slice with radiance (one document at a time, 2,048-token steps, bf16 KV). Restartable; one process per K at a time (container lock).
W=${W473:-/hero/q27/w473}; X=/hero/q27/w473; C=$1 K=$2; shift 2; S=/hero/q27/w463/sdk2120
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs RADIANCE_HOME=/hero/q27/w463/home-main; unset HIP_VISIBLE_DEVICES
say() { echo "$(TZ=America/Chicago date +'%F %T CT') $*" >> $X/logs/events.log; }
exec 8>$W/rad/K$K.lock; flock 8; mkdir -p $W/reads
for a in "$@"; do
  [ -e $W/STOP ] && { say "STOP"; exit; }
  n=K$K-$a; o=$W/reads/$n; [ -e $o.ok ] && continue
  [ "$(cat $W/rad/K$K.arm 2>/dev/null)" = "${a%@*}" ] || { echo writing > $W/rad/K$K.arm; /data/q27/venv/bin/python $X/code/arm473.py $K ${a%@*} > $o.patch.log 2>&1 || { say "$n patch FAILED"; continue; }; echo "${a%@*}" > $W/rad/K$K.arm; }
  while [ $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) -lt 32 ]; do sleep 10; done
  printf 'memory:\n  host-headroom-mib: 4096\nserver:\n  host: 127.0.0.1\n  port: 84%s3\n  kernels: "libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub"\nmodels:\n  q:\n    model: %s\n    tp: 1\n    kv-cache-dtype: bf16\n    max-model-len: 17408\n    max-num-seqs: 1\n    max-num-batched-tokens: 2048\n    ngram-placement: disk\n    embedding-placement: ram\n    num-speculative-tokens: 0\n    kld-ref: %s\n    kld-out: %s.json\n' $C $W/rad/K$K.rad $X/kl/ref $o > $o.yaml
  ( flock 7; t=$SECONDS; ROCR_VISIBLE_DEVICES=$C timeout 1800 $S/bin/radiance --config $o.yaml > $o.log 2>&1; rc=$?; [ $rc = 0 ] && touch $o.ok; say "$n rc=$rc $((SECONDS-t)) s $(grep 'kld:' $o.log | tail -n 1 | cut -c1-140)" ) 7>/data/q27/locks/card$C.lock
  sleep 3
done
