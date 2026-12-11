#!/bin/bash
# pair343.sh hold NAME | run NAME CMD...  (w343) -- a two-card job in w323's one-card scheduler, without scheduler edits.
# Two queue lines: `W343-<NAME>-H  bash pair343.sh hold NAME` (the holder: the scheduler holds its card's lock while it waits) and
# `W343-<NAME>  bash pair343.sh run NAME CMD...` (the trainer). The trainer takes a holder's card or (12-11) any other card whose lock is free (flock -n,
# held while CMD runs): the holder line is optional. Whichever starts first waits for the other (the holder writes its card to
# /data/q27/w343/pair/NAME.card); the trainer runs CMD with ROCR_VISIBLE_DEVICES=<its card>,<the holder's card> (HIP_VISIBLE_DEVICES unset;
# $CARD = its own card, $PARTNER = the holder's) and writes NAME.release when CMD ends (any exit), which ends the holder.
# A holder whose trainer does not appear within 12 h, or a trainer whose holder does not appear within 12 h, gives up (exit 3).
# The trainer line always exits 0 (CMD's exit code goes to NAME.rc): a scheduler retry would wait for a holder that has already left.
# Restart after a failure: remove the two queue/*.done markers (the CMD resumes from its own state).
set -u
P=/data/q27/w343/pair; mkdir -p $P
mode=$1; name=$2; shift 2
case $mode in
hold)
  rm -f $P/$name.release
  echo "$CARD" > $P/$name.card.part && mv $P/$name.card.part $P/$name.card
  echo "$(date '+%F %T') holder of $name on card $CARD"
  t0=$(date +%s)
  while [ ! -e $P/$name.release ]; do
    if [ ! -e $P/$name.running ] && [ $(( $(date +%s) - t0 )) -gt 43200 ]; then echo "no trainer in 12 h"; rm -f $P/$name.card; exit 3; fi
    sleep 15
  done
  rm -f $P/$name.card $P/$name.release
  echo "$(date '+%F %T') holder of $name released";;
run)
  t0=$(date +%s); PARTNER=
  while [ -z "$PARTNER" ]; do
    if [ -e $P/$name.card ]; then PARTNER=$(cat $P/$name.card); break; fi
    for c in 0 1 2 3; do                    # w343 12-11: or take any other free card's lock directly (a @cpu job can block that card's scheduler worker)
      [ "$c" = "$CARD" ] && continue
      exec {fd}>/data/q27/locks/card$c.lock
      if flock -n $fd; then PARTNER=$c; echo "$(date '+%F %T') $name: took card$c.lock directly"; break; fi
      exec {fd}>&-
    done
    [ -n "$PARTNER" ] && break
    if [ $(( $(date +%s) - t0 )) -gt 43200 ]; then echo "no partner card in 12 h"; exit 3; fi
    sleep 15
  done
  export PARTNER
  echo "$(date '+%F %T') $name: cards $CARD,$PARTNER"
  touch $P/$name.running
  trap 'rm -f $P/$name.running; touch $P/$name.release' EXIT
  unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
  export ROCR_VISIBLE_DEVICES=$CARD,$PARTNER
  "$@"; rc=$?
  echo "$rc" > $P/$name.rc; echo "$(date '+%F %T') $name: rc $rc"; exit 0;;
*) echo "usage: pair343.sh hold NAME | run NAME CMD..."; exit 2;;
esac
