#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""tables335.py STAGE (box2) -- w335 report tables from the eval jsons. Reads half A of F-CX / F-XC, LC-A (and LC-B only with STAGE lcb); never a half B of F-CX / F-XC / F-OOD.
  step0 : arm / shipped on LC-A (+ the same arms on F-CX A / F-XC A from the old reads, for reference)
  p1    : new arm / old arm and new arm / shipped on F-CX A, F-XC A, LC-A (the pre-registered pass rule); the four F-CX documents descriptively
  lcb   : the one LC-B read: arm / shipped, new / old (STAGE lcb)"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import analyze335 as A

Q = "/data/q27"; W3 = f"{Q}/w323/reads"; W6 = f"{Q}/w316/reads"; W5 = f"{Q}/w335/reads"
OLD = {"k11": f"{W6}/k11-rq", "o11": f"{W6}/o11-rq", "out44": f"{W6}/out44-rq", "gate44": f"{W6}/gate44-rq", "S-down44-up44": f"{W3}/S-down44-up44-rq"}
BASE = f"{W3}/base2.50"; FOUR = ["f314-cx-0033", "f314-cx-0037", "f314-cx-0046", "f314-cx-0049"]


def f(d, s): return f"{d}/eval-{s}.json"


def have(*ps): return all(os.path.exists(p) for p in ps)


def step0():
    print("| arm | LC-A: HL arm / shipped [90 % CI] | rom | worse / better docs | > 1.5x / > 2x | guard | F-CX A HL (old read) | F-XC A HL (old read) |\n|---|---|---|---|---|---|---|---|")
    for n, d in OLD.items():
        lc = f"{W5}/s0-{n}-rq"
        if not have(f(lc, "lcA"), f(f"{W5}/s0-base2.50", "lcA")): print(f"| {n} | (not read yet) | | | | | | |"); continue
        r = A.pair(f(lc, "lcA"), f(f"{W5}/s0-base2.50", "lcA"))
        cx = A.pair(f(d, "cxA"), f(BASE, "cxA")); xc = A.pair(f(d, "xcA"), f(BASE, "xcA"))
        print(f"| {n} | **{r['hl']:.3f}** [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['rom']:.3f} | {r['worse']} / {r['better']} | {r['blow1.5']} / {r['blow2']} | {'FIRED' if r['guard_fired'] else 'ok'} | "
              f"{cx['hl']:.3f} [{cx['ci'][0]:.3f}, {cx['ci'][1]:.3f}] (rom {cx['rom']:.2f}) | {xc['hl']:.3f} [{xc['ci'][0]:.3f}, {xc['ci'][1]:.3f}] |")


def p1():
    pairs = [("out44", "cov-out44-rq"), ("S-down44-up44", "cov-S-down44-up44-rq")]
    print("| new arm vs old arm | set | HL new / old [90 % CI] | rom | worse / better | > 1.5x / > 2x | guard | HL new / shipped | HL old / shipped | verdict |\n|---|---|---|---|---|---|---|---|---|---|")
    for old, new in pairs:
        for s, bs in (("cxA", BASE), ("xcA", BASE), ("lcA", f"{W5}/s0-base2.50")):
            po = f(OLD[old], s) if s != "lcA" else f(f"{W5}/s0-{old}-rq", s); pn = f(f"{W5}/{new}", s)
            if not have(po, pn, f(bs, s)): print(f"| {new} / {old} | {s} | (not read yet) | | | | | | | |"); continue
            r = A.pair(pn, po); n_s = A.pair(pn, f(bs, s)); o_s = A.pair(po, f(bs, s))
            kept = r["ci"][1] < 1.005; lc = r["ci"][1] < 1.0 and not r["guard_fired"]
            v = (f"typical gain kept: {'yes' if kept else 'no'}" if s != "lcA" else f"LC-A harm reduced with CI: {'yes' if r['ci'][1] < 1.0 else 'no'}; guard vs shipped {'fired' if n_s['guard_fired'] else 'not fired'}")
            print(f"| {new} / {old} | {s} | {r['hl']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['rom']:.3f} | {r['worse']} / {r['better']} | {r['blow1.5']} / {r['blow2']} | {'FIRED' if r['guard_fired'] else 'ok'} | "
                  f"{n_s['hl']:.3f} [{n_s['ci'][0]:.3f}, {n_s['ci'][1]:.3f}] | {o_s['hl']:.3f} | {v} |")
    print("\nF-CX A, the four recurring documents (descriptive; ratio arm / shipped per document):\n\n| arm | " + " | ".join(FOUR) + " |\n|---|---|---|---|---|")
    meta = [json.loads(l) for l in open(f"{Q}/pools314/cx/corpus.jsonl.meta.jsonl")]; ix = [i for i, m in enumerate(meta) if m["xg_id"] in FOUR]
    for nm, d in list(OLD.items())[2:] + [("cov-out44", f"{W5}/cov-out44-rq"), ("cov-S-down44-up44", f"{W5}/cov-S-down44-up44-rq")]:
        if not have(f(d, "cxA")): continue
        a = A.load(f(BASE, "cxA"))[0]; b = A.load(f(d, "cxA"))[0]
        print(f"| {nm} | " + " | ".join(f"{b[i][0] / a[i][0]:.2f}" for i in ix) + " |")


def down():
    """descriptive: the new cov-down44 against the old down44 (w306 / w316) and the shipped file"""
    print("| cov-down44 vs down44 | set | HL new / old [90 % CI] | HL new / shipped | HL old / shipped |\n|---|---|---|---|---|")
    for s in ("cxA", "xcA", "lcA"):
        bs = f(BASE, s) if s != "lcA" else f(f"{W5}/s0-base2.50", s); od = f(f"{W6}/down44-rq", s) if s != "lcA" else f(f"{W5}/s0-down44-rq", s); nw = f(f"{W5}/cov-down44-rq", s)
        if not have(bs, od, nw): print(f"| cov-down44 / down44 | {s} | (not read yet) | | |"); continue
        r = A.pair(nw, od); n = A.pair(nw, bs); o = A.pair(od, bs)
        print(f"| cov-down44 / down44 | {s} | {r['hl']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {n['hl']:.3f} [{n['ci'][0]:.3f}, {n['ci'][1]:.3f}] | {o['hl']:.3f} [{o['ci'][0]:.3f}, {o['ci'][1]:.3f}] |")


def lcb():
    arms = {"shipped": f"{W5}/lcb-base2.50", **{n: f"{W5}/lcb-{n}-rq" for n in ("out44", "S-down44-up44", "cov-out44", "cov-S-down44-up44")}}
    print("| LC-B (read once) | HL arm / shipped [90 % CI] | rom | worse / better | > 1.5x / > 2x | guard |\n|---|---|---|---|---|---|")
    for n, d in arms.items():
        if n == "shipped" or not have(f(d, "lcB"), f(arms["shipped"], "lcB")): continue
        r = A.pair(f(d, "lcB"), f(arms["shipped"], "lcB")); print(f"| {n} / shipped | {r['hl']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['rom']:.3f} | {r['worse']} / {r['better']} | {r['blow1.5']} / {r['blow2']} | {'FIRED' if r['guard_fired'] else 'ok'} |")
    for new, old in (("cov-out44", "out44"), ("cov-S-down44-up44", "S-down44-up44")):
        if have(f(arms[new], "lcB"), f(arms[old], "lcB")): r = A.pair(f(arms[new], "lcB"), f(arms[old], "lcB")); print(f"| {new} / {old} | {r['hl']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['rom']:.3f} | {r['worse']} / {r['better']} | {r['blow1.5']} / {r['blow2']} | {'FIRED' if r['guard_fired'] else 'ok'} |")


if __name__ == "__main__": {"step0": step0, "p1": p1, "lcb": lcb, "down": down}[sys.argv[1]]()
