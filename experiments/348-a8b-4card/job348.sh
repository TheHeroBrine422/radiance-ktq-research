#!/bin/bash
# job348.sh (w348, INDEX #336) -- A8b on 4 cards, one w323 queue line (`@cpu`: takes the four card locks itself, in order 0 -> 3, blocking; while it
# acquires it holds pair343's acquire.lock (no pair job takes a card meanwhile) and pair/HOLD_SOLO (no new solo343 job starts)). Steps, each skipped when
# its output exists (restartable: rerun the line after removing queue/W348-A8b4.{done,fail}):
#   eq2 / eq4  2 steps (121-122) from A8b's step-120 state.pt on 2 cards (cards 0+1, qad348 = qad345) and on 4 cards (qad348 --split-cards 4);
#              eq2 runs as soon as cards 0+1 are held. cmp348.py -> ana/eq.json; not bitwise -> controls eq2r / eq4r (repeats), then hold for EQ_GO / EQ_STOP
#   p8         memory probe: 4 cards, window 8k x V 2, --depth-test 245760, 2 steps
#   A8b        the resume, steps 121 -> 170, 4 cards (run dir /data/q27/w343/runs/A8b via w345's symlink), then requant (refit off, card 0, run343)
#   p12 / p16  probes at window 12k / 16k x V 2, same depth (no training use)
#   reads      F2-CX A / F2-XC A / LC-A (run343 read, card 0) and LD-A (run343 split read, cards 2+3); cards 0+1 released when the F2 / LC read ends
# Probe failures (OOM) are recorded (runs/NAME.rc), not fatal. The A8b trainer's failure is fatal (exit 1: the scheduler retries; it resumes from state.pt).
set -u
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
W=/data/q27/w348; PY=/data/q27/venv/bin/python; C=$W/code/experiments; R345=$C/345-critic2/run345.py
R343=/data/q27/w343/code/experiments/343-ftr-long-context/run343.py
P=/data/q27/w343/pair; L=/data/q27/locks; A8B=/data/q27/w343/runs/A8b; QD=/data/q27/w323/queue
ARGS="--lr 1e-4 --spike-skip 5 --seed 1001 --add /data/q27/w343/in/add-qad-long.json"
mkdir -p $W/runs $W/ana
log() { echo "$(date '+%F %T') job348: $*"; }
wait_fix() {                      # a crash of the new code path: keep the cards (our place in the queue) up to 45 min for a fix (touch $W/RETRY after syncing it)
  log "$1: holding the cards, waiting up to 45 min for $W/RETRY"
  for i in $(seq 180); do [ -e $W/RETRY ] && { rm -f $W/RETRY; log "RETRY"; return 0; }; sleep 15; done; return 1
}
memavail() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
[ -e $W/EQ_STOP ] && { log "EQ_STOP exists (4-card path rejected): nothing to do"; exit 0; }

# ---- acquire: acquire.lock, then cards 0..3 in order (fixed fds 20..23, so children can be started without them)
hs_mine=; [ -e $P/HOLD_SOLO ] || hs_mine=1
exec 19>$P/acquire.lock; flock 19
log "acquire.lock held; taking card0..3 in order"
eq2_pid=
prep_eq() {                       # a run dir resumed from A8b's step-120 state: state.pt hard link (the trainer replaces it by rename), grad0.json, spike.jsonl up to step 120
  local d=$W/runs/$1
  [ -e $d/state.pt ] && return 0
  mkdir -p $d && cp $A8B/grad0.json $d/ && $PY -I -c "import json,sys; [sys.stdout.write(l) for l in open('$A8B/spike.jsonl') if l.strip() and json.loads(l)['step'] <= 120]" > $d/spike.jsonl \
    && ln $A8B/state.pt $d/state.pt
}
run_eq2() {
  [ -e $W/runs/eq2/MAXSTEPS ] && return 0
  prep_eq eq2 && ROCR_VISIBLE_DEVICES=0,1 $PY $R345 train eq2 --runs-dir $W/runs --qad348 --max-steps 122 $ARGS 22>&- 23>&-
}
for c in 0 1 2 3; do
  eval "exec $((20 + c))>$L/card$c.lock"
  until flock -n $((20 + c)); do [ -n "$hs_mine" ] && touch $P/HOLD_SOLO; sleep 15; done
  log "card$c.lock held"
  if [ $c = 1 ] && [ ! -e $W/runs/eq2/MAXSTEPS ]; then run_eq2 > $W/runs/eq2.log 2>&1 & eq2_pid=$!; log "eq2 started on cards 0+1 (pid $eq2_pid)"; fi
done
echo "w348 job348.sh: cards 0,1,2,3 $(date '+%F %T')" > $W/HELD
flock -u 19; exec 19>&-
[ -n "$hs_mine" ] && rm -f $P/HOLD_SOLO
# A8b's resume is this job (W345-T-A8bR2 superseded; the lines gated on its pair start now and wait for cards); w343's A8b requant / reads run in here
for t in W345-T-A8bR2 W343-R-A8b W343-E-A8b W343-LD-A8b; do
  [ -e $QD/$t.done ] || echo "w348: run inside W348-A8b4 (job348.sh, A8b on 4 cards) $(date '+%F %T')" > $QD/$t.done
done
[ -e $P/W345A8bR2.partner ] || echo "w348-4cards" > $P/W345A8bR2.partner
if [ -n "$eq2_pid" ]; then wait $eq2_pid; log "eq2 rc $?"; fi
until [ -e $W/runs/eq2/MAXSTEPS ]; do
  if [ -n "$eq2_pid" ]; then eq2_pid=; else run_eq2 >> $W/runs/eq2.log 2>&1; log "eq2 rc $?"; fi
  [ -e $W/runs/eq2/MAXSTEPS ] || wait_fix "eq2 failed" || exit 1
done

# ---- eq4 + compare
until [ -e $W/runs/eq4/MAXSTEPS ]; do
  prep_eq eq4 && ROCR_VISIBLE_DEVICES=0,1,2,3 $PY $R345 train eq4 --runs-dir $W/runs --qad348 --split-cards 4 --max-steps 122 $ARGS >> $W/runs/eq4.log 2>&1
  log "eq4 rc $?"
  [ -e $W/runs/eq4/MAXSTEPS ] || wait_fix "eq4 failed" || exit 1
done
cmp() {                           # cmp OUT A B
  [ -e $W/ana/$1.json ] && return 0
  $PY -I $C/348-a8b-4card/cmp348.py $W/runs/$2 $W/runs/$3 --base $A8B/state.pt --json $W/ana/$1.json > $W/ana/$1.txt 2>&1; cat $W/ana/$1.txt
}
[ -e $W/ana/eq.json ] || cmp eq eq2 eq4
if ! grep -q '"verdict": "bitwise"' $W/ana/eq.json && [ ! -e $W/EQ_GO ]; then
  # 12-11 1:05 PM CT: eq4 != eq2 (not bitwise). Controls: the same 2 steps again on 2 cards (eq2r, cards 0+1) and on 4 cards (eq4r): is the trainer
  # reproducible run to run on either layout? Then hold the cards up to 60 min for the decision (touch $W/EQ_GO = go on, $W/EQ_STOP = stop).
  for r in eq2r eq2c23 eq4r; do
    until [ -e $W/runs/$r/MAXSTEPS ]; do
      case $r in eq2r) cards=0,1; extra=;; eq2c23) cards=2,3; extra=;; *) cards=0,1,2,3; extra="--split-cards 4";; esac
      prep_eq $r && ROCR_VISIBLE_DEVICES=$cards $PY $R345 train $r --runs-dir $W/runs --qad348 $extra --max-steps 122 $ARGS >> $W/runs/$r.log 2>&1
      log "$r rc $?"
      [ -e $W/runs/$r/MAXSTEPS ] || wait_fix "$r failed" || exit 1
    done
  done
  cmp eq-2r eq2 eq2r; cmp eq-c23 eq2 eq2c23; cmp eq-4r eq4 eq4r; [ -e $W/runs/eq2s16/MAXSTEPS ] && cmp eq-s16 eq2 eq2s16
  log "controls done (ana/eq-2r.json, ana/eq-4r.json); holding the cards up to 60 min for EQ_GO / EQ_STOP"
  for i in $(seq 240); do [ -e $W/EQ_GO ] || [ -e $W/EQ_STOP ] && break; sleep 15; done
  [ -e $W/EQ_GO ] || { log "no EQ_GO: releasing the cards"; exit 0; }
  log "EQ_GO: going on with the 4-card path"
fi
rm -f $W/runs/eq*/state.pt                                       # 3.4 GB each; the comparisons are in ana/eq*.json

probe() {                         # probe NAME Q V: 4 cards, depth 245760, 2 steps
  [ -e $W/runs/$1.rc ] && return 0
  ROCR_VISIBLE_DEVICES=0,1,2,3 $PY $R345 train $1 --runs-dir $W/runs --qad348 --split-cards 4 --Q $2 --V $3 --state-card-gb 1 --max-steps 2 --depth-test 245760 $ARGS > $W/runs/$1.log 2>&1
  local rc=$?; echo $rc > $W/runs/$1.rc; log "probe $1 rc $rc"; rm -f $W/runs/$1/state.pt
}
probe p8-d245760 8192 2

# ---- the resume to step 170 on 4 cards, then the re-encode
if [ ! -e $A8B/ckpt-2e+06/.done ]; then
  [ -e $A8B/train.pre348.jsonl ] || cp $A8B/train.jsonl $A8B/train.pre348.jsonl
  ROCR_VISIBLE_DEVICES=0,1,2,3 $PY $R345 train A8b --qad348 --split-cards 4 $ARGS > $W/runs/A8b.log 2>&1
  rc=$?; log "A8b trainer rc $rc"
  [ -e $A8B/ckpt-2e+06/.done ] || { log "A8b did not finish"; exit 1; }
fi
if [ ! -e /data/q27/w343/lv/A8b/trunk/.done ]; then
  $PY $R343 requant A8b --card 0 > $W/runs/A8b-requant.log 2>&1; log "requant rc $?"
  [ -e /data/q27/w343/lv/A8b/trunk/.done ] || { log "requant failed"; exit 1; }
fi
probe p12-d245760 12288 2
probe p16-d245760 16384 2

# ---- reads: F2 / LC on card 0, LD-A on cards 2+3 (split read); cards 0+1 released when the F2 / LC read is done
LV=/data/q27/w343/lv/A8b/trunk
ld_pid=
start_ld() {
  [ -e /data/q27/w343/reads/ld8-A8b/eval-ldA.json ] && return 0
  ROCR_VISIBLE_DEVICES=2,3 $PY $R343 read ld8-A8b --level $LV --read-split --read-Q 8192 --sets ldA > $W/runs/ld8-A8b.log 2>&1 20>&- 21>&- &
  ld_pid=$!; log "LD-A read started on cards 2+3 (pid $ld_pid)"
}
[ "$(memavail)" -ge 85 ] && start_ld
$PY $R343 read A8b --level $LV --sets f2cxA,f2xcA,lcA --card 0 > $W/runs/read-A8b.log 2>&1 22>&- 23>&-; log "F2 / LC read rc $?"
[ -z "$ld_pid" ] && start_ld
exec 20>&- 21>&-; log "cards 0+1 released"
[ -n "$ld_pid" ] && { wait $ld_pid; log "LD-A read rc $?"; }
ok=1
for f in eval-f2cxA eval-f2xcA eval-lcA; do [ -e /data/q27/w343/reads/A8b/$f.json ] || ok=; done
[ -e /data/q27/w343/reads/ld8-A8b/eval-ldA.json ] || ok=
[ -n "$ok" ] || { log "a read is missing"; exit 1; }
log "done"
