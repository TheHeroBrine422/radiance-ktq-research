#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkjobs354.py enc SIZE [SIZE ..] > lines (w354) -- w323 queue lines that encode the K-1/2 / K+1/2 candidate levels of each SIZE (mkcand354's KTSVs) through w327's path:
quantmix327 (4 layer chunks per candidate, production quantizer, refit on, seed 0) -> asm323 -> one swj323 pass for both candidates -> rxq.post apply.
Final candidate trunks: /data/q27/w354/cand/<SIZE><m|p>/final (the trainer's level format, like w214/lv/SIZE/trunk)."""
import sys

Q = "/data/q27"; W = f"{Q}/w354"; C = f"{W}/code/experiments"
ENV = ("unset HIP_VISIBLE_DEVICES; export ROCR_VISIBLE_DEVICES=$CARD; export PYTHONPATH=$CODE/tools/pipeline:$Q/w250/stage/exl3:$Q/w250/pylib "
       "RXQ_CENSUS=$CODE/tools/store/census.py;")
PP = "export PYTHONPATH=$CODE/tools/pipeline:$Q/w250/stage/exl3:$Q/w250/pylib RXQ_CENSUS=$CODE/tools/store/census.py;"
QD = "/data/q27/w323/queue"


def enc(size):
    out = []
    for t in ("m", "p"):
        c = f"{size}{t}"; d = f"{W}/cand/{c}"
        for i, (a, b) in enumerate(((0, 15), (16, 31), (32, 47), (48, 63))):
            out.append(f"W354-Q-{c}-c{i}\t@needs={W}/cand/cand-{c}_full_K.tsv @slot=w354q:4 @mem=6 {ENV} $PY {C}/313-f2s-allocation/quantmix327.py "
                       f"{W}/cand/cand-{c}_full_K.tsv {d}/jobs --first {a} --last {b} --config $CODE/tools/pipeline/config/v3.toml --seed-offset 0 --card 0")
        need = ",".join(f"{QD}/W354-Q-{c}-c{i}.done" for i in range(4))
        out.append(f"W354-ASM-{c}\t@cpu @mem=3 @needs={need} {PP} RXQ_CONFIG=$CODE/tools/pipeline/config/v3.toml $PY $CODE/experiments/323-break-queue/asm323.py {size} {d}/level {d}/jobs")
    need = ",".join(f"{QD}/W354-ASM-{size}{t}.done" for t in ("m", "p"))
    out.append(f"W354-SWJ-{size}\t@mem=25 @needs={need} bash $CODE/experiments/323-break-queue/swj323.sh {W}/cand/swj-{size} "
               f"{size}m={W}/cand/{size}m/level:level {size}p={W}/cand/{size}p/level:level")
    for t in ("m", "p"):
        c = f"{size}{t}"; d = f"{W}/cand/{c}"
        out.append(f"W354-APPLY-{c}\t@cpu @mem=4 @needs={QD}/W354-SWJ-{size}.done {PP} $PY -m rxq.post apply {d}/level {W}/cand/swj-{size}/{c},{d}/level/c9 {d}/final"
                   f" && touch {d}/final/.done")
    return out


if __name__ == "__main__":
    assert sys.argv[1] == "enc"
    for s in sys.argv[2:]: print("\n".join(enc(s)))
