#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkjobs323.py > jobs.txt (w323) -- the break queue for sched323.py: TAG<TAB>command, file order = priority (PREREG.md lists every arm with its control and pass rule).
Kinds: SMOKE-* (each new code path once; the real jobs of a kind wait for its smoke marker), item 1 (mix re-encodes refit on / off), item 2 (release level reads), item 4 + 4a-4d (FTR
placement, pairs, order swaps, chains, compensation-reach windows, N tensors at once), item 3 (seed 2), item 5 (10M rows), item 6 (tail-safe objectives), item 7 (FTR at 4.00), item 9
(A2 gradient prices at uniform K3 / K2), item 11 (filler). An FTR arm = T (train; @slot=train = 3 trainers, 4 once w308 is idle, sched323 monitor; @mem=40; builds serialized by locks/trainbuild.lock) -> D (dense-end read) -> R.. (re-encode each freed tensor in turn at the shipped
K; gate / up: plain -> S swj -> A assembly) -> E (read of the re-encoded level) -> CLN (deletes state.pt / params.pt; keeps the trained tensors rq-*/ckpt/t.safetensors and the levels)."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")

Q = "/data/q27"; W = f"{Q}/w323"; RUNS = f"{W}/runs"; QD = f"{W}/queue"
E = "$PY $CODE/experiments/323-break-queue"
W316 = {t: f"{Q}/w316/runs/{t}/lv/trunk" for t in ("gate12 gate44 up12 up44 down12 o43 out44 qkv12 q11 v43 k43 o11 out12 qkv44 q43 v11 k11").split()}
W316["down44"] = f"{Q}/w306/runs/lr1e-4/lv/trunk"                 # w306's 2 M-row lr 1e-4 arm (no --clip-doc), re-encoded (w316's down44)
HALVES = f"{W}/halves/cxA.json,{W}/halves/xcA.json,{W}/halves/oodA.json"
SM = {k: f"{QD}/SMOKE-{k}.done" for k in ("T", "R", "E", "Q", "A2")}
L = []; LEVEL = {}                                                 # LEVEL[name] = (trunk, marker that it exists)
for t, p in W316.items(): LEVEL[t] = (p, p)


def J(tag, cmd): L.append(f"{tag}\t{cmd}")


def ck(name, rows): return f"{RUNS}/{name}/ckpt-{float(rows):.0e}"


def arm(name, tags, size="2.50", base=None, rows="2e6", seed="1000", clip="3", bf16=None, extra="", sets="cxA,xcA", dense=True):
    """one FTR arm: train the tags jointly on the level of `base` (an earlier arm's name; None = the shipped size), re-encode each tag in turn, read; returns name"""
    if name in LEVEL: return name
    lin, lneed = LEVEL[base] if base else (f"{Q}/w214/lv/{size}/trunk", f"{Q}/w214/lv/{size}/trunk")
    oom = f"{RUNS}/{name}/OOM"; sk = f"@skipif={oom}"
    xb = f" --bf16-layers {bf16}" if bf16 else ""
    J(f"T-{name}", f"@needs={SM['T']},{lneed} @slot=train @mem=40 {E}/probe323.py {name} --tags {','.join(tags)} --size {size} --level {lin} --rows {rows} --seed {seed} "
                   f"--clip-doc {clip}{xb} --card $CARD" + (f' --extra "{extra}"' if extra else ""))
    c = ck(name, rows)
    if dense:
        J(f"D-{name}", f"{sk} @needs={SM['E']},{c}/.done,{HALVES} @mem=35 {E}/ev323.py {name}-dense --size {size} --level {lin} --tags {','.join(tags)} --init {c}/params.pt{xb} "
                       f"--sets {sets} --card $CARD")
    prev, need = lin, f"{c}/.done"
    for i, t in enumerate(tags):
        last = i == len(tags) - 1; out = f"{RUNS}/{name}/lv/trunk" if last else f"{RUNS}/{name}/lv{i}/trunk"; wk = f"{RUNS}/{name}/rq-{t}"; tg = f"R-{name}" if last else f"R-{name}-{i}"
        rq = f"{E}/requant323.py {t} --size {size} --level-in {prev} --level-out {out} --work {wk} --params {c}/params.pt --card $CARD"
        if t.rstrip("0123456789") in ("gate", "up"):            # swj pair: plain jobs -> one swjfit over the plain level -> assembly with the refitted scales
            J(f"{tg}-plain", f"{sk} @needs={SM['R']},{need} @mem=12 {rq}")
            J(f"SW-{name}-{t}", f"{sk} @needs={wk}/QDONE @mem=25 bash $CODE/experiments/323-break-queue/swj323.sh {RUNS}/{name}/swj-{t} src={wk}/lv-plain:level")
            J(tg, f"{sk} @needs={RUNS}/{name}/swj-{t}/ALLDONE @mem=12 {rq} --swj {RUNS}/{name}/swj-{t}/src")
        else: J(tg, f"{sk} @needs={SM['R']},{need} @mem=12 {rq}")
        prev, need = out, f"{QD}/{tg}.done"
    J(f"E-{name}", f"{sk} @needs={SM['E']},{need},{HALVES} @mem=35 {E}/ev323.py {name}-rq --size {size} --level {prev}{xb}" + (f" --bf16-exclude {','.join(tags)}" if bf16 else "")
                   + f" --sets {sets} --card $CARD")
    J(f"CLN-{name}", f"@cpu {sk} @needs={QD}/E-{name}.done" + (f",{QD}/D-{name}.done" if dense else "") + f" rm -f {RUNS}/{name}/state.pt {RUNS}/{name}/ckpt-*/params.pt")
    LEVEL[name] = (prev, f"{QD}/R-{name}.done")
    return name


def seq(chain, prefix="S"):
    """sequential: train chain[0] alone (a single; reused when it exists), then each next tag on the previous step's re-encoded level; a read after each step. Returns the step names"""
    names = [chain[0]]
    if chain[0] not in LEVEL: arm(chain[0], [chain[0]])
    for k in range(1, len(chain)):
        nm = f"{prefix}-" + "-".join(chain[:k + 1]); arm(nm, [chain[k]], base=names[-1]); names.append(nm)
    return names


# ---------------------------------------------------------------- smokes (each new code path once; the real jobs of a kind wait for its marker)
J("HALVES", f"@cpu mkdir -p {W}/halves && cp {Q}/w316/halves/cxA.json {Q}/w316/halves/xcA.json {Q}/w317/halves/oodA.json {W}/halves/")
J("SMOKE-T", f"@mem=40 {E}/probe323.py smokeT --tags down44,out44 --runs {W}/smoke --bf16-layers 43 --rows 2e4 --card $CARD --extra \"--seg-kl-cap 3 --worst-weight 1\""
             f" && $PY -c \"import json; d = json.load(open('{W}/smoke/smokeT/grad0.json')); print(d); assert len(d['per_key']) == 2\"")
J("SMOKE-R", f"@needs={QD}/SMOKE-T.done @mem=12 {E}/requant323.py out44 --level-in {Q}/w214/lv/2.50/trunk --level-out {W}/smoke/rq/lv/trunk --work {W}/smoke/rq --params {W}/smoke/smokeT/ckpt-2e+04/params.pt --card $CARD")
J("SMOKE-E", f"@needs={QD}/HALVES.done @mem=35 {E}/ev323.py smokeE --bf16-layers 43 --bf16-exclude out44 --sets oodA --card $CARD")
J("SMOKE-Q", f"@mem=6 unset HIP_VISIBLE_DEVICES; export ROCR_VISIBLE_DEVICES=$CARD PYTHONPATH=$CODE/tools/pipeline:$Q/w250/stage/exl3:$Q/w250/pylib; "
             f"$PY $CODE/experiments/323-break-queue/quantmix323.py 2.50 {W}/smoke/mixq --first 3 --last 3 --config /data/q27/w309/L/iii_norefit/cfg.toml --card 0 && "
             f"$PY $CODE/experiments/323-break-queue/quantmix323.py 2.50 {W}/smoke/mixq-on --first 3 --last 3 --config $CODE/tools/pipeline/config/v3.toml --card 0")
J("SMOKE-A2", f"@mem=45 @slot=a2:1 bash $CODE/experiments/323-break-queue/gradjob323.sh K3 62 63 2 smoke 0")

# ---------------------------------------------------------------- item 1: refit off on the shipped mixes (2.50, 4.00), seeds 0 / 1, same-seed refit-on controls
CFG = {"on": "$CODE/tools/pipeline/config/v3.toml", "off": "/data/q27/w309/L/iii_norefit/cfg.toml"}
PP = "export PYTHONPATH=$CODE/tools/pipeline:$Q/w250/stage/exl3:$Q/w250/pylib RXQ_CENSUS=$CODE/tools/store/census.py"
for size in ("2.50", "4.00"):
    arms1 = [f"{r}-s{s}" for s in (0, 1) for r in ("off", "on")]
    for a_ in arms1:
        r, s = a_.split("-s"); M = f"{W}/mix/{size}/{a_}"
        for c_ in range(4):
            J(f"Q-{size}-{a_}-c{c_}", f"@needs={SM['Q']} @slot=quant:1 @mem=6 unset HIP_VISIBLE_DEVICES; export ROCR_VISIBLE_DEVICES=$CARD; {PP}; $PY $CODE/experiments/323-break-queue/quantmix323.py {size} {M}/jobs "
                                      f"--first {16 * c_} --last {16 * c_ + 15} --config {CFG[r]} --seed-offset {s} --card 0")
        J(f"ASM-{size}-{a_}", f"@cpu @mem=3 @needs=" + ",".join(f"{QD}/Q-{size}-{a_}-c{c_}.done" for c_ in range(4)) +
              f" {PP}; RXQ_CONFIG={CFG[r]} $PY -m rxq assemble {M}/level {M}/jobs --template /data/q27/models/qwen38-27b-bf16/config.json --layers 64")
    J(f"SWJ-{size}", "@mem=25 @needs=" + ",".join(f"{QD}/ASM-{size}-{a_}.done" for a_ in arms1) + f" bash $CODE/experiments/323-break-queue/swj323.sh {W}/mix/{size}/swj "
          + " ".join(f"{a_}={W}/mix/{size}/{a_}/level:level" for a_ in arms1))
    for a_ in arms1:
        M = f"{W}/mix/{size}/{a_}"
        J(f"APPLY-{size}-{a_}", f"@cpu @mem=4 @needs={QD}/SWJ-{size}.done {PP}; $PY -m rxq.post apply {M}/level {W}/mix/{size}/swj/{a_},{M}/level/c9 {M}/final")
        J(f"E-mix{size}-{a_}", f"@needs={SM['E']},{QD}/APPLY-{size}-{a_}.done,{HALVES} @mem=35 {E}/ev323.py mix{size}-{a_} --size {size} --level {M}/final --card $CARD")
        J(f"RM-mix{size}-{a_}", f"@cpu @needs={QD}/E-mix{size}-{a_}.done rm -rf {M}/level {M}/final {M}/jobs")
    J(f"E-base{size}", f"@needs={SM['E']},{HALVES} @mem=35 {E}/ev323.py base{size} --size {size} --sets cxA,xcA,oodA --card $CARD")

# ---------------------------------------------------------------- item 2: release level reads (KTQ-V1 levels on box2; V1 / V1.1 2.50 + 4.00 are w317's 250-a0 / a1, 400-a0 / a1 reads)
for size in ("2.00", "3.00", "3.50"):
    J(f"E-rel{size}", f"@needs={SM['E']},{HALVES} @mem=35 {E}/ev323.py rel-v1-{size} --size {size} --sets cxA,xcA,oodA --card $CARD")

# ---------------------------------------------------------------- item 4 + Amendments 1-3 (2.50)
for t in ("down10 down30 down31 down50 out10 out29 out30 out50 o27 o31 o51").split(): arm(t, [t])
WIN = {"own": "44", "m1": "43", "p1": "45", "pm1": "43-45", "m4": "40-43", "p4": "45-48", "pm4": "40-48"}


def windows(target):
    for w, spec in WIN.items():
        arm(f"W-{target}-{w}", [target], bf16=spec)
        J(f"C-{target}-{w}", f"@needs={SM['E']},{HALVES} @mem=35 {E}/ev323.py W-{target}-{w}-ctl --bf16-layers {spec} --bf16-exclude {target} --card $CARD")


windows("out44")
PAIRS = [("down30", "down31"), ("out29", "out30"), ("o27", "o31"), ("down10", "down50"), ("out10", "out50"), ("o11", "o51"), ("down44", "out44"), ("out44", "o43"), ("down12", "out44"),
         ("down12", "out12"), ("down44", "o43"), ("down12", "o11"), ("out12", "o11"), ("qkv44", "out44"), ("qkv12", "out12"), ("down44", "k43"),
         ("down44", "gate44"), ("down12", "gate12"), ("down44", "up44"), ("gate44", "out44")]
for A, B in PAIRS:
    arm(f"J-{A}+{B}", [A, B])                                     # joint (OOM -> V 6 once -> dropped, its chain skipped)
    seq([A, B])                                                   # sequential A -> B (B's conditional gain; A's single is the first step)
windows("down44")
SWAP = [("down44", "out44"), ("down12", "out12"), ("qkv44", "out44"), ("qkv12", "out12"), ("down44", "gate44"), ("down12", "gate12"), ("down44", "up44"), ("gate44", "out44"),
        ("down12", "out44"), ("down30", "down31")]
for A, B in SWAP: seq([B, A])
seq(["down44", "out44", "o43"])                                   # 3-step chain (step 2 = the pair's sequential arm; a read after each step)
# 4d: N tensors at once (writers), spread vs clustered
SPREAD = ["down4", "out12", "o19", "down28", "out36", "o43", "down52", "out60"]
CLUST = ["down40", "out41", "down42", "o43", "out44", "down45", "out46", "o47"]
SETS = {"sp2": ["out12", "o43"], "sp4": ["down4", "o19", "out36", "down52"], "sp8": SPREAD, "cl2": CLUST[:2], "cl4": CLUST[:4], "cl8": CLUST}
for t in SPREAD + CLUST: arm(t, [t])
for nm, ts in SETS.items(): arm(f"N-{nm}-joint", ts)
for nm in ("sp4", "sp8", "cl4", "cl8"): arm(f"N-{nm}-long", SETS[nm], rows=f"{len(SETS[nm])}e6")
for nm in ("sp2", "sp4", "sp8", "cl8"): seq(SETS[nm])           # upstream first (cl2 / cl4 = prefixes of cl8's chain)
seq(SETS["sp4"][::-1])                                            # spread N = 4, downstream first

# ---------------------------------------------------------------- item 3: FTR seed 2 (data-order seed 1) for the 18 w316 arms
for t in W316: arm(f"s1-{t}", [t], seed="1")
# ---------------------------------------------------------------- item 5: 10 M rows (w306's ext plan) on the top 4
EXT = "--plan-ext /data/q27/queue/ext/ext-plan.json --ext-root /data/q27/queue/ext"
for t in ("out44", "out12", "o11", "down12"): arm(f"L10M-{t}", [t], rows="1e7", extra=EXT)
# ---------------------------------------------------------------- item 6: tail-safe objectives (out44, o11; 2 M rows), F-OOD A report-only
for t in ("out44", "o11"):
    arm(f"tail-cap3-{t}", [t], extra="--seg-kl-cap 3", sets="cxA,xcA,oodA")
    arm(f"tail-worst10-{t}", [t], extra="--worst-frac 0.1 --worst-weight 1", sets="cxA,xcA,oodA")
    arm(f"tail-clip1.5-{t}", [t], clip="1.5", sets="cxA,xcA,oodA")
J("E-w316base-ood", f"@needs={SM['E']},{HALVES} @mem=35 {E}/ev323.py base2.50-ood --size 2.50 --sets oodA --card $CARD")
for t in ("out44", "o11"): J(f"E-w316{t}-ood", f"@needs={SM['E']},{HALVES} @mem=35 {E}/ev323.py w316-{t}-rq-ood --level {W316[t]} --sets oodA --card $CARD")
# ---------------------------------------------------------------- item 7: FTR at 4.00 (down, out_proj, o_proj + qkv = the best of the rest in w316's F-CX A ranking)
for t in ("out44", "out12", "o11", "o43", "down12", "down44", "qkv12", "qkv44"): arm(f"k4-{t}", [t], size="4.00")
# ---------------------------------------------------------------- item 9: A2 gradient prices at uniform K3 and K2 (w308's sets a-d = plan steps 0 / 50 / 100 / 150, 50 steps, 8-layer groups)
for lv in ("K3", "K2"):
    for s_, fr in zip("abcd", (0, 50, 100, 150)):
        for g in range(0, 64, 8):
            J(f"A2-{lv}-{s_}-g{g:02d}", f"@needs={SM['A2']} @slot=a2:1 @mem=45 bash $CODE/experiments/323-break-queue/gradjob323.sh {lv} {g} {g + 7} 50 {s_} {fr}")
# ---------------------------------------------------------------- item 11: filler (seed 3 = data-order seed 2 for the top 6; 10 M for the next 4)
for t in ("out44", "out12", "o11", "down12", "qkv12", "o43"): arm(f"s2-{t}", [t], seed="2")
for t in ("qkv12", "o43", "qkv44", "gate12"): arm(f"L10M-{t}", [t], rows="1e7", extra=EXT)
print("\n".join(L))
