#!/usr/bin/env python3
"""sum3.py RES_DIR TAG_ON TAG_OFF [OUT.json] (w346 item 3) -- speculation speedup per category from two w332-harness runs (same prompts, greedy, thinking off, c1; ON = the container's DFlash2, OFF = num-speculative-tokens 0).
Per request decode speed = predicted_n / predicted_ms (the server's own timings); a category's speed = sum tokens / sum time over its prompts; speedup = ON / OFF; 90 % bootstrap CI over prompts
(paired: the same prompt in both arms; requests with an error or a missing arm are dropped). Also acceptance length of the ON arm (decode tokens / verify steps)."""
import json, sys, collections
import numpy as np
R, on, off = sys.argv[1:4]
def load(t):
    d = {}
    for l in open(f"{R}/{t}/raw.jsonl"):
        r = json.loads(l)
        if "error" in r or not r.get("predicted_ms"): continue
        d[r["id"]] = r
    return d
A, B = load(on), load(off); ids = sorted(set(A) & set(B)); cats = collections.defaultdict(list)
for i in ids: cats[A[i]["category"]].append(i)
rng = np.random.default_rng(346); out = {"on": on, "off": off, "cats": {}}
def speed(d, ids_): return sum(d[i]["predicted_n"] for i in ids_) / (sum(d[i]["predicted_ms"] for i in ids_) / 1e3)
rows = []
for c in list(cats) + ["ALL"]:
    ii = ids if c == "ALL" else cats[c]
    s_on, s_off = speed(A, ii), speed(B, ii); sp = s_on / s_off
    bs = []
    for _ in range(4000):
        k = rng.choice(len(ii), len(ii)); sel = [ii[j] for j in k]; bs.append(speed(A, sel) / speed(B, sel))
    lo, hi = np.percentile(bs, [5, 95])
    al = sum(A[i]["decode_tokens"] for i in ii) / max(1, sum(A[i]["steps"] for i in ii))
    ntok_same = sum(1 for i in ii if A[i]["predicted_n"] == B[i]["predicted_n"])
    out["cats"][c] = {"n": len(ii), "tok_s_on": s_on, "tok_s_off": s_off, "speedup": sp, "ci90": [float(lo), float(hi)], "AL_on": al, "same_len": ntok_same}
    rows.append(f"| {c} | {len(ii)} | {s_off:.1f} | {s_on:.1f} | **{sp:.2f}x** [{lo:.2f}, {hi:.2f}] | {al:.2f} | {ntok_same}/{len(ii)} |")
print("| category | prompts | tok/s off | tok/s on | speedup [90 % CI] | AL on | same length |\n|---|---|---|---|---|---|---|"); print("\n".join(rows))
langs = collections.defaultdict(list)
for i in ids:
    if A[i]["category"] == "multilingual": langs[A[i]["src"].split("/")[1]].append(i)
print("\nmultilingual by language (5 prompts each):\n| language | tok/s off | tok/s on | speedup | AL on | prompts < 1.15x |\n|---|---|---|---|---|---|")
out["langs"] = {}
for l, ii in sorted(langs.items()):
    s_on, s_off = speed(A, ii), speed(B, ii); al = sum(A[i]["decode_tokens"] for i in ii) / max(1, sum(A[i]["steps"] for i in ii))
    low = sum(1 for i in ii if (A[i]["predicted_n"] / A[i]["predicted_ms"]) / (B[i]["predicted_n"] / B[i]["predicted_ms"]) < 1.15)
    out["langs"][l] = {"speedup": s_on / s_off, "AL": al, "low_prompts": low}; print(f"| {l} | {s_off:.1f} | {s_on:.1f} | {s_on / s_off:.2f}x | {al:.2f} | {low} |")
allp = [(A[i]["predicted_n"] / A[i]["predicted_ms"]) / (B[i]["predicted_n"] / B[i]["predicted_ms"]) for i in ids]
out["prompts_below_1.15"] = int(sum(1 for r in allp if r < 1.15)); out["prompts_below_1.0"] = int(sum(1 for r in allp if r < 1.0))
print(f"\nprompts with a per-prompt speedup < 1.15x: {out['prompts_below_1.15']} of {len(ids)}; < 1.0x (speculation slower): {out['prompts_below_1.0']}")
if len(sys.argv) > 4: json.dump(out, open(sys.argv[4], "w"), indent=1)
