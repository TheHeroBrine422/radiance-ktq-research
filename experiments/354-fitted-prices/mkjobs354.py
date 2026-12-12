#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkjobs354.py enc SIZE [SIZE ..] | arms SIZE NAME[,NAME] | base SIZE [SIZE ..] > lines (w354) -- w323 queue lines that encode the K-1/2 / K+1/2 candidate levels of each SIZE (mkcand354's KTSVs) through w327's path:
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
    for t in ("m", "p"):                                            # one swj pass per candidate (two cards in parallel: ~25 min each instead of ~50 for both)
        c = f"{size}{t}"; d = f"{W}/cand/{c}"
        out.append(f"W354-SWJ-{c}\t@mem=25 @needs={QD}/W354-ASM-{c}.done bash $CODE/experiments/323-break-queue/swj323.sh {W}/cand/swj-{c} {c}={d}/level:level")
        out.append(f"W354-APPLY-{c}\t@cpu @mem=4 @needs={QD}/W354-SWJ-{c}.done {PP} $PY -m rxq.post apply {d}/level {W}/cand/swj-{c}/{c},{d}/level/c9 {d}/final"
                   f" && touch {d}/final/.done && rm -rf {d}/level")
    return out


def arms(size, names):
    """the knapsack arms SIZE-NAME (KTSV /data/q27/w354/arms/SIZE-NAME_full_K.tsv): candidate job files whose K matches are hard-linked first (quantmix327 skips
    finished tensors), the rest encoded; one swj pass for the size's arms; apply; read on F2-CX A / F2-XC A (run343.py read: /data/q27/w343/reads/w354-SIZE-NAME)"""
    out = []; A = f"{W}/arms"
    for nm in names:
        c = f"{size}-{nm}"; d = f"{A}/{c}"
        out.append(f"W354-LINK-{c}\t@cpu @mem=2 @needs={A}/{c}_full_K.tsv $PY {C}/354-fitted-prices/link354.py {A}/{c}_full_K.tsv {d}/jobs {W}/cand/cand-{size}m_full_K.tsv={W}/cand/{size}m/jobs "
                   f"{W}/cand/cand-{size}p_full_K.tsv={W}/cand/{size}p/jobs")
        for i, (a, b) in enumerate(((0, 15), (16, 31), (32, 47), (48, 63))):
            out.append(f"W354-Q-{c}-c{i}\t@needs={QD}/W354-LINK-{c}.done @slot=w354q:4 @mem=6 {ENV} $PY {C}/313-f2s-allocation/quantmix327.py "
                       f"{A}/{c}_full_K.tsv {d}/jobs --first {a} --last {b} --config $CODE/tools/pipeline/config/v3.toml --seed-offset 0 --card 0")
        need = ",".join(f"{QD}/W354-Q-{c}-c{i}.done" for i in range(4))
        out.append(f"W354-ASM-{c}\t@cpu @mem=3 @needs={need} {PP} RXQ_CONFIG=$CODE/tools/pipeline/config/v3.toml $PY $CODE/experiments/323-break-queue/asm323.py {size} {d}/level {d}/jobs")
    for nm in names:
        c = f"{size}-{nm}"; d = f"{A}/{c}"
        out.append(f"W354-SWJ-{c}\t@mem=25 @needs={QD}/W354-ASM-{c}.done bash $CODE/experiments/323-break-queue/swj323.sh {A}/swj-{c} {c}={d}/level:level")
        out.append(f"W354-APPLY-{c}\t@cpu @mem=4 @needs={QD}/W354-SWJ-{c}.done {PP} $PY -m rxq.post apply {d}/level {A}/swj-{c}/{c},{d}/level/c9 {d}/final && touch {d}/final/.done"
                   f" && rm -rf {d}/level {d}/jobs")
        out.append(f"W354-E-{c}\t@mem=35 @needs={d}/final/.done $PY /data/q27/w343/code/experiments/343-ftr-long-context/run343.py read w354-{c} --size {size} --level {d}/final --sets f2cxA,f2xcA --card $CARD")
        out.append(f"W354-RM-{c}\t@cpu @mem=1 @needs={QD}/W354-E-{c}.done rm -rf {d}/final")
    return out


def price(size, steps, tag="", evb=16384, needs=True, go=True):
    """the two-card price pass of SIZE (price354.sh through pair343.sh: a GPU run line + a holder line); go = also wait for /data/q27/w354/GO-P (touched after the smoke)"""
    nm = f"W354P{size.replace('.', '')}{tag}"
    nd = (f"@needs={W}/cand/{size}m/final/.done,{W}/cand/{size}p/final/.done" + (f",{W}/GO-P" if go else "") + " ") if needs else ""
    return [f"W354-P-{size}{tag}\t{nd}@mem=60 bash /data/q27/w343/code/experiments/343-ftr-long-context/pair343.sh run {nm} bash {C}/354-fitted-prices/price354.sh {size} {steps} '{tag}' {evb}",
            f"W354-P-{size}{tag}-H\t{nd}@mem=1 bash /data/q27/w343/code/experiments/343-ftr-long-context/pair343.sh hold {nm}"]


def base(size):
    return [f"W354-E-base{size}\t@mem=35 $PY /data/q27/w343/code/experiments/343-ftr-long-context/run343.py read w354-base{size} --size {size} --sets f2cxA,f2xcA --card $CARD"]


if __name__ == "__main__":
    if sys.argv[1] == "enc":
        for s in sys.argv[2:]: print("\n".join(enc(s)))
    elif sys.argv[1] == "arms": print("\n".join(arms(sys.argv[2], sys.argv[3].split(","))))
    elif sys.argv[1] == "price":
        x = sys.argv[6] if len(sys.argv) > 6 else ""
        print("\n".join(price(sys.argv[2], sys.argv[3], *(sys.argv[4:5] or [""]), *([int(sys.argv[5])] if len(sys.argv) > 5 else []), needs=x != "noneeds", go=x != "nogo")))
    elif sys.argv[1] == "base":
        for s in sys.argv[2:]: print("\n".join(base(s)))
