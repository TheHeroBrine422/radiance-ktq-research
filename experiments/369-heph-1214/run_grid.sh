#!/bin/bash
# run_grid.sh PAR [TAG] -- restartable phase-1 driver on box2 CPU: one single-thread grid_fit.py job per (layer, expert, matrix) of sample.py.
# Code in /data/q27/w379/code/heph379 (this dir, libheph.so built there). Results out/<TAG>/<mat>-L<l>-e<e>.jsonl; finished K are skipped,
# so rerun after the checkpoint copy lands the missing shards. Env: W379_KS / W379_L / W379_SEED (grid_fit.py).
cd /data/q27/w379; P=${1:-12}; TAG=${2:-grid}
export OMP_NUM_THREADS=1 OMP_WAIT_POLICY=passive MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/data/q27/venv/bin/python
mkdir -p out/$TAG logs/$TAG
$PY -I code/heph379/sample.py > jobs.$TAG.txt
cat jobs.$TAG.txt | xargs -P $P -L 1 sh -c "nice -n 10 $PY -I -u code/heph379/grid_fit.py \$0 \$1 \$2 out/$TAG/\$2-L\$0-e\$1.jsonl > logs/$TAG/\$2-L\$0-e\$1.log 2>&1; r=\$?; echo \"\$(date +%H:%M) \$0 \$1 \$2 rc=\$r\" >> logs/$TAG.done"
echo "GRID $TAG DONE $(date +%H:%M)" >> logs/$TAG.done
