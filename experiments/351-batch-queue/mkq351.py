#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkq351.py > queue-w351.txt (w351) -- every w351 line for w323's queue.txt (sched323.py: TAG<TAB>command, @needs / @cpu / @mem / @slot / @skipif).
Trainers run through pair343.sh (one card pair; it always exits 0, so each line ends with `; test -e <real output>`: a failed attempt is rc 1, the scheduler
retries = resume, and after 3 attempts the tag is .fail, never a false .done). Reads / re-encodes run through solo343.sh (one card)."""
W = "/data/q27/w351"; C = f"{W}/code/experiments"; R = f"{C}/351-batch-queue/run351.py"; A = f"{C}/351-batch-queue/ana351.py"
P343 = f"{C}/343-ftr-long-context"; PAIR = f"{P343}/pair343.sh"; SOLO = f"{P343}/solo343.sh"; ROWS = "/data/q27/w343/rows"; PYI = "/data/q27/venv/bin/python -I"
READY = f"{W}/code/READY,{W}/mon/chatmon.json"
GATE_W349_W350 = "/data/q27/w350/runs/shipped/run350.json,/data/q27/w343/pair/W349Rwide8b.partner"   # w350's shipped point and w349's Rwide8b have their cards first
GRID = [f"B{i}{c}" for i in (1, 2, 3) for c in "LMH"]; MID, END = "raw-1.4e+06", "2.84e+06"
out = []


def L(tag, cmd): out.append(f"{tag}\t{cmd}")


def cell(c, needs, mem):
    L(f"W351-T-{c}", f"@cpu @slot=train @mem={mem} @needs={needs} W343_DIRECT=1 bash {PAIR} run W351{c} $PY {R} train {c} ; test -e {W}/runs/{c}/END351.json")
    for ck in (MID, END):
        skip = f" @skipif={W}/runs/{c}/ABORT351.json" if ck == END else ""
        lv = f"{W}/lv/{c}-{ck}/trunk"; nm = f"{c}-{ck}"
        L(f"W351-R-{nm}", f"@cpu @mem=12{skip} @needs={W}/runs/{c}/ckpt-{ck}/.done bash {SOLO} $PY {R} requant {c} --ck {ck} ; test -f {lv}/.done")
        L(f"W351-E-{nm}", f"@cpu @mem=35{skip} @needs={lv}/.done bash {SOLO} $PY {R} read {nm} --level {lv} --sets f2cxA,f2xcA,lcA ; test -s {W}/reads/{nm}/eval-lcA.json")
        L(f"W351-ROWS-{nm}", f"@cpu @mem=35{skip} @needs={lv}/.done bash {SOLO} bash {P343}/lcrows343.sh w351-{nm} {lv} ; test -s {ROWS}/w351-{nm}-lcA.npz")
        fin = f" --final {c}" if ck == END else ""
        extra = " --seedpick --best" if c in GRID and ck == END else ""
        L(f"W351-ANA-{nm}", f"@cpu @mem=4{skip} @needs={W}/reads/{nm}/eval-lcA.json,{ROWS}/w351-{nm}-lcA.npz $PY {A} --events {nm}{fin}{extra}")
    L(f"W351-CLN-{c}", f"@cpu @mem=1 @needs={W}/ana/{c}.final rm -f {W}/runs/{c}/state.pt")


out.append("# ---- w351 (INDEX #339) batch queue: RULES /data/q27/w351/RULES.md, events /data/q27/w351/events.log, README experiments/351-batch-queue")
L("W351-ROWS-base", f"@cpu @mem=35 @needs={READY} bash {SOLO} bash {P343}/lcrows343.sh w351-base /data/q27/w214/lv/2.50/trunk ; test -s {ROWS}/w351-base-lcA.npz")
for c in ("B1L", "B1M", "B1H"): cell(c, f"{READY},{GATE_W349_W350}", 50)
L("W351-PLAN-shipped", f"@cpu @mem=2 @needs={READY},/data/q27/w350/ana/bnoise-shipped-v11.json,/data/q27/w323/queue/W349-T-Rwide8b.done $PY {C}/351-batch-queue/plan351.py shipped ; test -e {W}/plan.json")
L("W351-PLAN-v11", f"@cpu @mem=2 @needs={READY},{W}/runs/B1L/END351.json,{W}/runs/B1M/END351.json,{W}/runs/B1H/END351.json,/data/q27/w350/ana/bnoise-v11.json,"
  f"/data/q27/w323/queue/W349-T-Rwide8b.done $PY {C}/351-batch-queue/plan351.py v11 ; test -e {W}/plan.json")
for c in GRID[3:]: cell(c, f"{READY},{W}/plan.json", 60)
L("W351-SEEDPICK", f"@cpu @mem=4 @needs={','.join(f'{W}/runs/{c}/END351.json' for c in GRID)} $PY {A} --seedpick ; test -e {W}/seedpick.json")
L("W351-BEST", f"@cpu @mem=4 @needs={','.join(f'{W}/ana/{c}.final' for c in GRID)} $PY {A} --best ; test -e {W}/best.json")
for c in ("S1", "S2"): cell(c, f"{READY},{W}/seedpick.json", 60)
L("W351-ROWS-v11", f"@cpu @mem=35 @needs={W}/best.json bash {SOLO} bash {P343}/lcrows343.sh w351-v11 /data/q27/w340/lv/v11-2.50/trunk ; test -s {ROWS}/w351-v11-lcA.npz")
L("W351-LCS", f"@cpu @mem=24 @needs={READY},{W}/best.json W343_DIRECT=1 bash {PAIR} run W351LCS $PY {C}/351-batch-queue/lcs351.py ; test -e {W}/lcs/READY")
for c in ("G4", "V11h", "V11x1"): cell(c, f"{READY},{W}/best.json", 60)
L("W351-E-base-lcs", f"@cpu @mem=35 @needs={W}/lcs/READY bash {SOLO} $PY {R} read base-lcs --level /data/q27/w214/lv/2.50/trunk --sets lcsA ; test -s {W}/reads/base-lcs/eval-lcsA.json")
for k in (1, 2):
    L(f"W351-E-TOP{k}-lcs", f"@cpu @mem=35 @needs={W}/lcs/READY,{W}/best.json bash {SOLO} $PY {R} read TOP{k} --sets lcsA ; test -e {W}/reads/TOP{k}.ok")
L("W351-ANA-lcs", f"@cpu @mem=4 @needs={W}/reads/base-lcs/eval-lcsA.json,{W}/reads/TOP1.ok,{W}/reads/TOP2.ok $PY {A} --lcs ; test -e {W}/ana/ana.json")
print("\n".join(out))
