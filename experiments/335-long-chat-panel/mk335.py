#!/usr/bin/env python3
"""mk335.py STAGE > lines (w335) -- queue lines (sched323 format: TAG<TAB>command) of the long-chat work, to be put at the top of /data/q27/w323/queue.txt by put335.sh.
  halves   : LCH = lcA / lcB document-index lists from the golden's corpus.meta (after the golden)
  step0    : LC-A reads of the shipped file + k11-rq, o11-rq, out44-rq, gate44-rq, S-down44-up44-rq (w331 §4 step 0)
  p1       : the coverage arms (probe335 --lc-docs): cov-out44; cov-down44 -> cov-S-down44-up44 (up44 on the new down44); every step re-encoded and read on F-CX A / F-XC A / LC-A
  lcb      : the one LC-B confirmation read of the arms named on the command line (STAGE lcb ARM=LEVEL ...)"""
import sys
Q = "/data/q27"; W = f"{Q}/w335"; W3 = f"{Q}/w323"; RUNS = f"{W}/runs"; QD = f"{W3}/queue"
E3 = "$PY $CODE/experiments/323-break-queue"; E5 = f"$PY {W}/code"
GOLD = f"{Q}/pools335/lc/golden/.done"; HAL = f"{W3}/halves/cxA.json,{W3}/halves/xcA.json"; LCH = f"{W}/halves/lcA.json,{W}/halves/lcB.json"
LC = f"{W}/lc-train-docs.json"; SHIP = f"{Q}/w214/lv/2.50/trunk"
L = []


def J(tag, cmd): L.append(f"{tag}\t{cmd}")


def stage_halves():
    J("W335-LCH", f"@cpu @needs={GOLD} mkdir -p {W}/halves && $PY {W}/code/mkhalves335.py {Q}/pools335/lc/golden/corpus.meta.jsonl {W}/lc.halves.json {W}/halves")


def read(tag, name, level, sets, mem=35, need=None):
    J(tag, f"@needs={LCH},{HAL},{GOLD}" + (f",{need or level}" if (need or level) else "") + f" @mem={mem} {E5}/ev335.py {name} --size 2.50" + (f" --level {level}" if level else "") + f" --sets {sets} --card $CARD")


def stage_extra():
    read("W335-S0-down44", "s0-down44-rq", f"{Q}/w306/runs/lr1e-4/lv/trunk", "lcA")
    read("W335-S0-up44", "s0-up44-rq", f"{Q}/w316/runs/up44/lv/trunk", "lcA")      # descriptive: the single up44 arm on LC-A      # descriptive: the old down44 (w306 / w316) on LC-A, the pair of cov-down44


def stage_step0():
    read("W335-S0-base", "s0-base2.50", None, "lcA")
    for n, lv in (("k11", f"{Q}/w316/runs/k11/lv/trunk"), ("o11", f"{Q}/w316/runs/o11/lv/trunk"), ("out44", f"{Q}/w316/runs/out44/lv/trunk"), ("gate44", f"{Q}/w316/runs/gate44/lv/trunk"),
                  ("S-down44-up44", f"{W3}/runs/S-down44-up44/lv/trunk")):
        read(f"W335-S0-{n}", f"s0-{n}-rq", lv, "lcA")


def p1_arm(name, tag, base, clip, plain_swj, lneed=None):
    lin = base; lneed = lneed or base; ck = f"{RUNS}/{name}/ckpt-2e+06"; out = f"{RUNS}/{name}/lv/trunk"; wk = f"{RUNS}/{name}/rq-{tag}"
    J(f"W335-P1-T-{name}", f"@needs={QD}/SMOKE-T.done,{lneed} @slot=train @mem=40 {E5}/probe335.py {name} --tags {tag} --size 2.50 --level {lin} --rows 2e6 --seed 1000 --clip-doc {clip} --card $CARD "
                           f"--extra \"--lc-docs {LC} --lc-copies 2\"")
    rq = f"{E3}/requant323.py {tag} --size 2.50 --level-in {lin} --level-out {out} --work {wk} --params {ck}/params.pt --card $CARD"
    if plain_swj:
        J(f"W335-P1-R-{name}-plain", f"@needs={QD}/SMOKE-R.done,{ck}/.done @mem=12 {rq}")
        J(f"W335-P1-SW-{name}", f"@needs={wk}/QDONE @mem=25 bash $CODE/experiments/323-break-queue/swj323.sh {RUNS}/{name}/swj-{tag} src={wk}/lv-plain:level")
        J(f"W335-P1-R-{name}", f"@needs={RUNS}/{name}/swj-{tag}/ALLDONE @mem=12 {rq} --swj {RUNS}/{name}/swj-{tag}/src")
    else: J(f"W335-P1-R-{name}", f"@needs={QD}/SMOKE-R.done,{ck}/.done @mem=12 {rq}")
    read(f"W335-P1-E-{name}", f"{name}-rq", out, "cxA,xcA,lcA", need=f"{QD}/W335-P1-R-{name}.done")
    J(f"W335-P1-CLN-{name}", f"@cpu @needs={QD}/W335-P1-E-{name}.done,{QD}/W335-P1-R-{name}.done rm -f {RUNS}/{name}/state.pt {RUNS}/{name}/ckpt-*/params.pt")
    return out


def stage_p1():
    p1_arm("cov-out44", "out44", SHIP, 3, False)
    d = p1_arm("cov-down44", "down44", SHIP, 0, False)                     # w306's down44 recipe: no --clip-doc
    p1_arm("cov-S-down44-up44", "up44", d, 3, True, lneed=f"{QD}/W335-P1-R-cov-down44.done")                        # w323's S step: up44 on the re-encoded down44, --clip-doc 3


def stage_lcb(args):
    for kv in args:
        n, lv = kv.split("=", 1); read(f"W335-LCB-{n}", f"lcb-{n}", lv if lv != "-" else None, "lcB")


if __name__ == "__main__":
    st = sys.argv[1]
    {"halves": stage_halves, "step0": stage_step0, "p1": stage_p1, "extra": stage_extra}.get(st, lambda: stage_lcb(sys.argv[2:]))()
    print("\n".join(L))
