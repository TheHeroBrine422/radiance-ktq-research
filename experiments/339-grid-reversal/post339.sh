#!/bin/bash
# post339.sh (w339) -- once the LR sweep's reads exist: every comparison of the report in one text file + JSON (/data/q27/w339/logs/final-cmp.{txt,json}), plus the
# trainers' fixed-eval curves. CPU only; rerun any time (reads that don't exist yet are skipped by cmp339).
cd /data/q27/w339; PY=/data/q27/venv/bin/python
{
echo "== fixed-eval (22 held-out qad-pool docs; step 0 = round 2's start, 0.03887) =="
for r in lr5e-5 lr2.5e-5 lr2.5e-5-lc probe-r1 probe-r2 probe-r2-no-out0; do
  f=lr/$r/train/fixed.jsonl; [ -f $f ] && $PY -c "import json; print('$r', [(t['step'], round(t['kl'], 5)) for t in map(json.loads, open('$f'))])"
done
echo "== vs shipped =="
$PY code/cmp339.py base:r01 base:r02 base:lr5e-5 base:lr2.5e-5 base:lr2.5e-5-lc base:r2alone base:r02-dense base:r2-no-out0 base:r1-plus-out0 base:r01-dense --json logs/final-vs-base.json
echo "== vs round 1 (the marginal of round 2 at each lr) =="
$PY code/cmp339.py r01:r02 r01:lr5e-5 r01:lr2.5e-5 r01:lr2.5e-5-lc r01:r1-plus-out0 r01-dense:r01 --json logs/final-vs-r01.json
echo "== LC rows vs none at lr 2.5e-5 =="
$PY code/cmp339.py lr2.5e-5:lr2.5e-5-lc --json logs/final-lc.json
} > logs/final-cmp.txt.part 2>&1 && mv logs/final-cmp.txt.part logs/final-cmp.txt
