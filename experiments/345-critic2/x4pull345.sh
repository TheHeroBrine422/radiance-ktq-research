#!/bin/bash
# x4pull345.sh (VM) -- w345 X4 / X1: per-document sums of dad1's radiance reads (rad2doc345.py on dad1) -> box2 /data/q27/w345/rad-dad1/<arm>/eval-<set>.json, then
# ana343.py on pairs-x4.json (box2). Arms S1, Cs1, base; sets f2cxA, f2xcA, lcA. Skips reads that do not exist yet.
D=/workspace/rad-local/bin/ssh-dad1.sh
B="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1"
for arm in S1 Cs1 base; do for s in f2cxA f2xcA lcA; do
  j=$(timeout 120 $D "cd /data/w345 && [ -s scores/$arm-$s.json.rows ] && python3 tools/rad2doc345.py sub/$s/golden scores/$arm-$s.json.rows /tmp/w345-$arm-$s.json >&2 && cat /tmp/w345-$arm-$s.json" < /dev/null)
  [ -n "$j" ] && echo "$j" | $B "mkdir -p /data/q27/w345/rad-dad1/$arm && cat > /data/q27/w345/rad-dad1/$arm/eval-$s.json" && echo "$arm $s pulled"
done; done
$B 'cd /data/q27/w345 && /data/q27/venv/bin/python -I code/experiments/343-ftr-long-context/ana343.py code/experiments/345-critic2/pairs-x4.json --out ana/x4.json' < /dev/null
