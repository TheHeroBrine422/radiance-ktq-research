#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkjobs327.py > jobs327.txt (w327, #313) -- the f2s arms as sched323.py lines (inserted at the TOP of /data/q27/w323/queue.txt, supervisor OK 12-10): per variant w323's item-1 path
(quantmix327 in 4 chunks with the variant's per-key K, refit on = v3.toml, seed 0 -> asm323 -> one swj323 pass over both variants -> rxq.post apply -> ev323 read on cxA / xcA (+ oodA, report only)
-> keep the quantizer log (real f2s at the picked K), delete the level / final / jobs). Q jobs wait for the variant's TSV (copied when its knapsack is done)."""
V = ["F-nonorm", "F-norm"]
W = "/data/q27/w327"; QD = "/data/q27/w323/queue"
PP = "export PYTHONPATH=$CODE/tools/pipeline:$Q/w250/stage/exl3:$Q/w250/pylib RXQ_CENSUS=$CODE/tools/store/census.py"
H = "/data/q27/w323/halves"
L = []
for v in V:
    M = f"{W}/mix/{v}"
    for c in range(4):
        L.append(f"W327-Q-{v}-c{c}\t@needs={W}/{v}_full_K.tsv @slot=w327q:2 @mem=6 unset HIP_VISIBLE_DEVICES; export ROCR_VISIBLE_DEVICES=$CARD; {PP}; $PY {W}/quantmix327.py {W}/{v}_full_K.tsv {M}/jobs "
                 f"--first {16 * c} --last {16 * c + 15} --config $CODE/tools/pipeline/config/v3.toml --seed-offset 0 --card 0")
    L.append(f"W327-ASM-{v}\t@cpu @mem=3 @needs=" + ",".join(f"{QD}/W327-Q-{v}-c{c}.done" for c in range(4)) +
             f" {PP}; RXQ_CONFIG=$CODE/tools/pipeline/config/v3.toml $PY $CODE/experiments/323-break-queue/asm323.py 2.50 {M}/level {M}/jobs")
L.append(f"W327-SWJ\t@mem=25 @needs=" + ",".join(f"{QD}/W327-ASM-{v}.done" for v in V) + f" bash $CODE/experiments/323-break-queue/swj323.sh {W}/mix/swj " +
         " ".join(f"{v}={W}/mix/{v}/level:level" for v in V))
for v in V:
    M = f"{W}/mix/{v}"
    L.append(f"W327-APPLY-{v}\t@cpu @mem=4 @needs={QD}/W327-SWJ.done {PP}; $PY -m rxq.post apply {M}/level {W}/mix/swj/{v},{M}/level/c9 {M}/final")
    L.append(f"W327-E-{v}\t@needs={QD}/SMOKE-E.done,{QD}/W327-APPLY-{v}.done,{H}/cxA.json,{H}/xcA.json,{H}/oodA.json @mem=35 $PY $CODE/experiments/323-break-queue/ev323.py w327-{v} --size 2.50 "
             f"--level {M}/final --sets cxA,xcA,oodA --card $CARD")
    L.append(f"W327-RM-{v}\t@cpu @needs={QD}/W327-E-{v}.done mkdir -p {W}/keep/{v} && cp {M}/jobs/log.jsonl {W}/keep/{v}/log.jsonl && rm -rf {M}/level {M}/final {M}/jobs")
print("\n".join(L))
