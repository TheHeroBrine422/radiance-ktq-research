#!/bin/bash
# pos491.sh (box2, CARD=n): w460's t4 levels uniform / snap / probe_mix at 2.50 rebuilt, one per-position read of klF + kl460T each (one card hold per arm), trunk deleted after.
# Restartable (an arm with pos.npz is skipped). Stop: touch /hero/q27/w506/STOP. Last log line: "POS491 DONE" or "POS491 FAILED: ...".
T=/hero/q27/w506; Q=/data/q27; PY=$Q/venv/bin/python; B=/hero/q27/w460/t4/box2; : ${CARD:?}
cd $T; exec >> $T/pos491.log 2>&1
WHY="stopped unexpectedly"; trap '[ "$WHY" = ok ] && echo "POS491 DONE $(date -u +%FT%TZ)" || echo "POS491 FAILED: $WHY $(date -u +%FT%TZ)"' EXIT
trap 'WHY=killed; exit 1' TERM INT
for arm in uniform snap probe_mix; do
  [ -s reads/$arm/pos.npz ] && { rm -rf arms/$arm; continue; }
  [ -e STOP ] && { WHY="STOP file"; exit 1; }
  free=$(df --output=avail -BG /hero | tail -1 | tr -dc 0-9); [ $free -ge 130 ] || { WHY="/hero free ${free} GB"; exit 1; }
  echo "$arm build $(date -u +%T)"
  ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 $PY $B/arms_build308.py $Q/w308/levels $T/arms $arm || { WHY="build $arm"; exit 1; }
  echo "$arm waiting for card $CARD $(date -u +%T)"
  CARD=$CARD flock $Q/locks/card$CARD.lock timeout -k 20 1500 $PY read491.py $arm || { WHY="read $arm (reads/$arm/stdout.log)"; exit 1; }
  rm -rf arms/$arm
  echo "$arm done $(date -u +%T)"
done
WHY=ok
