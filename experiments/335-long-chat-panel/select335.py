#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""select335.py (colo) -- w335: the long-chat panel LC (~40 public multi-turn chats, >= 5 assistant turns, <= 16,384 tokens, original assistant text), halves LC-A (decide) / LC-B (confirm).
  python3 -I select335.py OUTDIR [--n 40] [--seed 335]
Candidates (xgap-v1 / xcorp-v1 manifests of /data/xgap/v1; WildChat + oasst2; chats only):
  tier 1: xgap-v1 HOLDOUT documents (never trained on) that are in no golden / training / judge id list (w335's refreshed used-ids.json) and not in w314's F-CX / F-XC / F-OOD manifests;
  tier 2: xcorp-v1 wildchat documents (not in w314's pools) -- accepted only through the same 13-gram checks as F-XC (no hit in any golden / training token file incl. w314's three pools).
Not allowed: calib documents (all have ledger lines), non-holdout xgap documents (trained on). Same dedup as select314.evaluate (dd252 index + golden-window set + documents accepted so far).
Chats are cut at the last assistant turn <= 16,384 tokens (a cut must keep >= 5 assistant turns). Tier 1 is taken first (shuffled by seed), tier 2 fills to N; wildchat : oasst2 follows availability.
Halves: stratified (source, token band), alternate A / B by sha256 order. Outputs as select314 (chain232's layout): OUT/lc/docs/xg-fin.c<k>.jsonl, OUT/lc.manifest.jsonl, OUT/lc.halves.json."""
import argparse, collections, glob, hashlib, json, os, random, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=335); ap.add_argument("--min-turns", type=int, default=5)
ap.add_argument("--cap", type=int, default=16384); ap.add_argument("--index", default="/data/xgap/w252/dd-index.npz"); ap.add_argument("--inp", default="/data/xgap/w335/in"); ap.add_argument("--scan-only", action="store_true")
a = ap.parse_args()
import dd252 as D
import genmask181 as G
from transformers import AutoTokenizer
TK = AutoTokenizer.from_pretrained("/data/models/qwen38-27b-bf16"); TK.model_max_length = 10 ** 9
S_, E_, A_, NL_ = G.ids(TK)
IX = D.Index(a.index); GW = np.load(f"{a.inp}/goldwin.npz")["vals"]
USED = json.load(open(f"{a.inp}/used-ids.json"))["xg"]
POOLS = {}
for t in ("cx", "xc", "ood"):
    for l in open(f"{a.inp}/{t}.manifest.jsonl"): POOLS[json.loads(l)["oid"]] = t
X = "/data/xgap/v1"; CAP = a.cap
ACC = collections.Counter(); REJ = collections.Counter()
for t in ("cx", "xc", "ood"):                                   # the three w314 pools count as "accepted" windows too (int check)
    pass


def ids_of(text): return np.asarray(TK(text, add_special_tokens=False)["input_ids"], np.int64)


def n_asst(prompt): return len(re.findall(r"<\|im_start\|>assistant", prompt))


def cut_chat(prompt, cap, min_turns):
    ends = [m.end() for m in re.finditer(r"<\|im_end\|>\n(?=<\|im_start\|>user)", prompt)]
    if not ends: return None, 0
    lo, hi, best = 0, len(ends) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2; piece = prompt[:ends[mid]].rstrip("\n"); n = len(ids_of(piece))
        if n <= cap: best = (piece, n); lo = mid + 1
        else: hi = mid - 1
    return best if best else (None, 0)


def evaluate(ids, indexed):
    gen = G.doc_gen(ids, S_, E_, A_, NL_); w = D.windows(ids); pos = np.arange(len(w)) + D.K - 1; w = w[gen[pos] == 1]
    s = w[(w & np.uint64(3)) == 0]; n = len(s); fe = fi = fg = 0.0; he = hi = hg = 0
    if n:
        i = np.searchsorted(IX.vals, s); i[i >= len(IX.vals)] = 0
        found = (IX.vals[i] == s) & (IX.cnt[i] < D.BOILER) & (IX.cnt[i] >= (2 if indexed else 1)); he = int(found.sum()); fe = he / n
        hi = sum(1 for x in s.tolist() if 0 < ACC.get(x, 0) < 3); fi = hi / n
    g = w[(w & np.uint64(15)) == 0]
    if len(g):
        j = np.searchsorted(GW, g); j[j >= len(GW)] = 0; hg = int((GW[j] == g).sum()); fg = hg / len(g)
    ok = not (fe >= 0.3 or fi >= 0.3 or fg >= 0.10 or hg >= 8)
    return ok, {"windows": n, "ext_hits": he, "ext_frac": round(fe, 4), "int_hits": hi, "gold_hits": hg, "gold_frac": round(fg, 4)}


FILES = {}


def text_of(m):
    f = m["file"]
    if f not in FILES: FILES[f] = open(f"{X}/{f}", encoding="utf-8").read().split("\n")
    r = json.loads(FILES[f][m["line"]]); assert r["id"] == m["id"], (r["id"], m["id"]); return r["prompt"]


def main():
    t0 = time.time(); rng = random.Random(a.seed)
    man = [json.loads(l) for l in open(f"{X}/manifest.jsonl")]
    t1 = [m for m in man if m["origin"] == "xgap-v1" and m["holdout"] and m["kind"] == "chat" and m["source"] in ("wildchat", "oasst2") and m["id"] not in USED and m["id"] not in POOLS]
    t2 = [m for m in man if m["origin"] == "xcorp-v1" and m["kind"] == "chat" and m["source"] == "wildchat" and "pisess" not in m["file"] and m["id"] not in POOLS and m["tokens"] >= 1500]
    print(f"tier1 {len(t1)} (xgap holdout, unused), tier2 {len(t2)} (xcorp wildchat)", flush=True)
    rng.shuffle(t1); rng.shuffle(t2)
    scan = collections.Counter(); docs = []
    for tier, pool in ((1, t1), (2, t2)):
        tried = 0
        for m in pool:
            if len(docs) >= a.n: break
            if tier == 2 and tried > 4000: break
            tried += 1
            p = text_of(m); nt = n_asst(p)
            if nt < a.min_turns: REJ[f"t{tier}-few-turns"] += 1; continue
            ids = ids_of(p); cut = False
            if len(ids) > CAP:
                p, n = cut_chat(p, CAP, a.min_turns)
                if not p: REJ["cap-failed"] += 1; continue
                ids = ids_of(p); cut = True; nt = n_asst(p)
                if nt < a.min_turns: REJ[f"t{tier}-cut-few-turns"] += 1; continue
            scan[(tier, m["source"])] += 1
            if a.scan_only: continue
            ok, info = evaluate(ids, True)
            if not ok: REJ[f"t{tier}-dup"] += 1; continue
            gr = int(G.doc_gen(ids, S_, E_, A_, NL_)[1:].sum())
            if gr < 16: REJ["few-gen-rows"] += 1; continue
            for x in set(D.sampled(ids).tolist()): ACC[x] += 1
            docs.append({"oid": m["id"], "pool": "lc", "source": m["source"], "category": "chat", "cell": f"{m['source']}-t{tier}", "kind": "chat", "tokens": len(ids), "tokens_orig": m["tokens"], "cut": cut, "gen_rows": gr,
                         "lic": m.get("licence") if isinstance(m.get("licence"), str) else json.dumps(m.get("licence")), "lang": m.get("lang"), "sha256": hashlib.sha256(p.encode()).hexdigest(), "dd": info, "prompt": p, "asst_turns": nt,
                         "tier": tier, "origin": m["origin"], "holdout": m["holdout"]})
        print(f"tier {tier}: tried {tried}, accepted so far {len(docs)}; turn+length-qualifying seen {dict((k, v) for k, v in scan.items() if k[0] == tier)}", flush=True)
    print("rejections:", dict(REJ), f"{time.time() - t0:.0f}s", flush=True)
    if a.scan_only or not docs: return
    st = collections.defaultdict(list)
    for d in docs: st[(d["source"], 0 if d["tokens"] < 3000 else 1 if d["tokens"] < 7000 else 2)].append(d)
    for k, v in sorted(st.items()):
        v.sort(key=lambda d: hashlib.sha256(f"335-half:{d['oid']}".encode()).hexdigest()); off = int(hashlib.sha256(f"335-hb:{k}".encode()).hexdigest(), 16) & 1
        for i, d in enumerate(v): d["half"] = "AB"[(i + off) % 2]
    od = f"{a.out}/lc/docs"; os.makedirs(od, exist_ok=True)
    docs.sort(key=lambda d: (-d["tokens"], d["oid"]))
    for i, d in enumerate(docs): d["xg_id"] = f"f335-lc-{i:04d}"

    def wr(path, items, with_prompt):
        with open(path + ".part", "w") as f:
            for d in items:
                row = {"source": d["source"], "category": d["category"], "kind": d["kind"], "xg_id": d["xg_id"], "cell": d["cell"], "tokens": d["tokens"], "gen_rows": d["gen_rows"], "half": d["half"]}
                if with_prompt: row["prompt"] = d["prompt"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(path + ".part", path)
    items = [dict(d, chunk=0) for d in docs]
    wr(f"{od}/xg-fin.c0.jsonl", items, True); wr(f"{od}/xg-fin.c0.jsonl.meta.jsonl", items, False); wr(f"{od}/xg-fin.jsonl", items, True); wr(f"{od}/xg-fin.jsonl.meta.jsonl", items, False)
    info = [{"k": 0, "file": "xg-fin.c0.jsonl", "docs": len(docs), "tokens": sum(d["tokens"] for d in docs), "max_tokens": max(d["tokens"] for d in docs), "rows": sum(d["tokens"] - 1 for d in docs), "gen_rows": sum(d["gen_rows"] for d in docs)}]
    json.dump(info, open(f"{od}/xg-fin.chunks.json", "w"), indent=1)
    stats = {"pool": "lc", "docs": len(docs), "tokens": info[0]["tokens"], "gen_rows": info[0]["gen_rows"], "max_tokens": info[0]["max_tokens"], "cut_docs": sum(d["cut"] for d in docs),
             "halves": {h: {"docs": sum(d["half"] == h for d in docs), "tokens": sum(d["tokens"] for d in docs if d["half"] == h), "gen_rows": sum(d["gen_rows"] for d in docs if d["half"] == h)} for h in "AB"},
             "sources": {k: sum(d["source"] == k for d in docs) for k in ("wildchat", "oasst2")}, "tiers": {k: sum(d["tier"] == k for d in docs) for k in (1, 2)},
             "asst_turns_min_med_max": [min(d["asst_turns"] for d in docs), sorted(d["asst_turns"] for d in docs)[len(docs) // 2], max(d["asst_turns"] for d in docs)], "chunks": info}
    json.dump(stats, open(f"{od}/xg-fin.stats.json", "w"), indent=1)
    with open(f"{a.out}/lc.manifest.jsonl", "w") as f:
        for d in docs: f.write(json.dumps({k: d[k] for k in d if k != "prompt"}, ensure_ascii=False) + "\n")
    json.dump({"A": [d["xg_id"] for d in docs if d["half"] == "A"], "B": [d["xg_id"] for d in docs if d["half"] == "B"]}, open(f"{a.out}/lc.halves.json", "w"))
    print(json.dumps({k: v for k, v in stats.items() if k != "chunks"}, indent=1), flush=True)


if __name__ == "__main__": main()
