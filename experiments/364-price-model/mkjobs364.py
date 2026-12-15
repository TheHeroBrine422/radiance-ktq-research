#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkjobs364.py DESIGN364.json [--window N] > lines (w364, INDEX #354) -- w323 queue lines (appended at the END of queue.txt: behind W357 / W362 / W363):
  1. W364-Q-2.50{m,p}-c0..3   encode the K_m / K_p candidate of every trunk key (w354's path: quantmix327 production quantizer, v3.toml, seed offset 0; 4 layer chunks each, slot w364q:4)
  2. W364-ENC-OK              every key of both candidates has its t- file and log record (400 each) -> /data/q27/w364/cand/enc.done
  3. per mix X: LINK (hard-link the per-key job outputs of the K_m / K_p encodes that match the mix) -> ASM (asm323, mixed-K level) -> SWJ (swj323: the release scale pass, one card
     ~33 min) -> APPLY (rxq.post apply + c9) -> E (run343.py read: F2-CX A; the held-out H* also F2-XC A) -> RM (the mix dir). LINK of the k-th mix waits for RM of the (k-window)-th
     mix: at most `window` mixes hold a level / final (~17 GB each) at once.
Mix dir /data/q27/w364/mix/X; reads /data/q27/w343/reads/w364-X (eval-f2cxA.json [, eval-f2xcA.json])."""
import json, sys

Q = "/data/q27"; W = f"{Q}/w364"; C = f"{W}/code/experiments"; QD = f"{Q}/w323/queue"
ENV = ("unset HIP_VISIBLE_DEVICES; export ROCR_VISIBLE_DEVICES=$CARD; export PYTHONPATH=$CODE/tools/pipeline:$Q/w250/stage/exl3:$Q/w250/pylib "
       "RXQ_CENSUS=$CODE/tools/store/census.py;")
PP = "export PYTHONPATH=$CODE/tools/pipeline:$Q/w250/stage/exl3:$Q/w250/pylib RXQ_CENSUS=$CODE/tools/store/census.py;"


def enc():
    out = []
    for t in ("m", "p"):
        c = f"2.50{t}"; d = f"{W}/cand/{c}"
        for i, (a, b) in enumerate(((0, 15), (16, 31), (32, 47), (48, 63))):
            out.append(f"W364-Q-{c}-c{i}\t@needs={W}/cand/cand-{c}_full_K.tsv @slot=w364q:4 @mem=6 {ENV} $PY {C}/313-f2s-allocation/quantmix327.py "
                       f"{W}/cand/cand-{c}_full_K.tsv {d}/jobs --first {a} --last {b} --config $CODE/tools/pipeline/config/v3.toml --seed-offset 0 --card 0")
    need = ",".join(f"{QD}/W364-Q-2.50{t}-c{i}.done" for t in "mp" for i in range(4))
    out.append(f"W364-ENC-OK\t@cpu @mem=2 @needs={need} $PY {C}/364-price-model/chk364.py enc {W}/cand")
    return out


def order(mixes):
    pos = []
    for kind in "DWH":
        ids = sorted(k for k in mixes if k[0] == kind)
        pos += [((i + 0.5) / len(ids), k) for i, k in enumerate(ids)]
    return [k for _, k in sorted(pos)]


def mix(x, prev_rm, sets):
    d = f"{W}/mix/{x}"; need = f"@needs={W}/cand/enc.done" + (f",{QD}/{prev_rm}.done" if prev_rm else "")
    out = [f"W364-LINK-{x}\t@cpu @mem=2 {need} $PY {C}/354-fitted-prices/link354.py {W}/design/mix-{x}_full_K.tsv {d}/jobs {W}/cand/cand-2.50m_full_K.tsv={W}/cand/2.50m/jobs "
           f"{W}/cand/cand-2.50p_full_K.tsv={W}/cand/2.50p/jobs && $PY {C}/364-price-model/chk364.py link {d}/jobs {W}/design/mix-{x}_full_K.tsv",
           f"W364-ASM-{x}\t@cpu @mem=3 @needs={QD}/W364-LINK-{x}.done {PP} RXQ_CONFIG=$CODE/tools/pipeline/config/v3.toml $PY $CODE/experiments/323-break-queue/asm323.py 2.50 {d}/level {d}/jobs",
           f"W364-SWJ-{x}\t@mem=25 @needs={QD}/W364-ASM-{x}.done bash $CODE/experiments/323-break-queue/swj323.sh {d}/swj {x}={d}/level:level",
           f"W364-APPLY-{x}\t@cpu @mem=4 @needs={QD}/W364-SWJ-{x}.done {PP} $PY -m rxq.post apply {d}/level {d}/swj/{x},{d}/level/c9 {d}/final && touch {d}/final/.done && rm -rf {d}/level",
           f"W364-E-{x}\t@mem=35 @needs={d}/final/.done $PY /data/q27/w343/code/experiments/343-ftr-long-context/run343.py read w364-{x} --size 2.50 --level {d}/final --sets {sets} --card $CARD",
           f"W364-RM-{x}\t@cpu @mem=1 @needs={QD}/W364-E-{x}.done rm -rf {d}"]
    return out


if __name__ == "__main__":
    des = json.load(open(sys.argv[1])); win = int(sys.argv[sys.argv.index("--window") + 1]) if "--window" in sys.argv else 5
    lines = enc(); seq = order(des["mixes"])
    for k, x in enumerate(seq):
        lines += mix(x, f"W364-RM-{seq[k - win]}" if k >= win else None, "f2cxA,f2xcA" if x.startswith("H") else "f2cxA")
    print("\n".join(lines))
