#!/bin/bash
# solo343.sh CMD... (w343) -- run CMD on one box2 card taken directly: the first card whose lock (/data/q27/locks/card<N>.lock) is free (flock -n, held while CMD
# runs), CMD gets `--card N` appended. For `@cpu` lines of w323's queue: a @cpu job runs on any idle scheduler worker, so it does not depend on which worker owns a
# free card (12-11: card 0's worker was blocked by another worker's @cpu job while card 0 itself was free). Waits up to 12 h for a card.
set -u
while [ -e /data/q27/w343/pair/HOLD_SOLO ]; do sleep 20; done      # 12-11: a pair job about to start reserves the next free card (port343c.sh removes it)
t0=$(date +%s); C=
while [ -z "$C" ]; do
  for c in 0 1 2 3; do
    exec {fd}>/data/q27/locks/card$c.lock
    if flock -n $fd; then C=$c; break; fi
    exec {fd}>&-
  done
  [ -n "$C" ] && break
  if [ $(( $(date +%s) - t0 )) -gt 43200 ]; then echo "no free card in 12 h"; exit 3; fi
  sleep 20
done
echo "$(date '+%F %T') solo343: card $C"
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
export CARD=$C
"$@" --card $C
