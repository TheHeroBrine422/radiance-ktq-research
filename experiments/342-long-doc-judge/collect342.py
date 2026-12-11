#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""collect342.py SOURCE_ID [--want N] [--max-seconds S] (colo) -- w342: stream one xgap-v1 registry source (same adapters / chat rendering as xgap-v1: README of /data/xgap/code/xgap) and keep every
document of 64k..250k Qwen3.8 tokens (candidates for the long-document judge slice LD). No budgets: the whole source is scanned (files shuffled by the seed), stop at --want candidates, --max-seconds or the end.
  text sources: a document over 250k tokens is cut to its head at a paragraph break; chat / agent sources: the longest prefix ending at an assistant <|im_end|> followed by a user turn (same cutters as select338).
  agent-session dirs (raw snapshots under /data/xcorp/ds41/agt/raw): whole sessions (turns deduplicated across files, as xgap's g_sessions).
Output: /data/xgap/w342/cand/<sid>.jsonl (+ .stats.json). Dedup against xgap-v1 / xcorp / calib / public / goldens happens in select342.py (not here)."""
import argparse, hashlib, json, os, random, re, sys, time, collections
XG = "/data/xgap/code/xgap"; sys.path.insert(0, XG)
os.environ.setdefault("XGAP_ROOT", "/data/xgap/v1")
from common import tok, ntok, has_special, repetitive, render_chat, norm_hash
import sources, gens, build_source as bs
from adapters import ADAPT
import sessfmt

ap = argparse.ArgumentParser(); ap.add_argument("sid"); ap.add_argument("--want", type=int, default=30); ap.add_argument("--max-seconds", type=int, default=1800)
ap.add_argument("--out", default="/data/xgap/w342/cand"); ap.add_argument("--min-chars", type=int, default=150000)
ap.add_argument("--lo", type=int, default=65536); ap.add_argument("--cap", type=int, default=250000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
TK = tok()


def ids_of(t): return TK(t, add_special_tokens=False)["input_ids"]


def cut_text(text, n, cap):
    cpt = len(text) / max(n, 1); tc = int(cap * cpt * 0.97)
    for _ in range(10):
        piece = text[:tc]; e = piece.rfind("\n\n")
        if e > 0.6 * tc: piece = piece[:e]
        else:
            e = piece.rfind("\n")
            if e > 0.6 * tc: piece = piece[:e]
        piece = piece.rstrip("\n"); m = len(ids_of(piece))
        if m <= cap: return piece, m
        tc = int(tc * 0.97 * cap / m)
    return None, 0


def cut_chat(prompt, cap):
    ends = [m.end() for m in re.finditer(r"<\|im_end\|>\n(?=<\|im_start\|>user)", prompt)]
    lo, hi, best = 0, len(ends) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2; piece = prompt[:ends[mid]].rstrip("\n"); m = len(ids_of(piece))
        if m <= cap: best = (piece, m); lo = mid + 1
        else: hi = mid - 1
    return best if best else (None, 0)


sid = a.sid
SPECS = {"pg19": "pg19", "gutenberg": "gutenberg", "doab": "doab", "arxiv": "arxiv", "libretexts": "libretexts", "caselaw": "caselaw",
         "wildchat": "lc--wildchat", "swe-rebench-openhands": "agent--swe-rebench-openhands", "nemotron-swe": "agent--nemotron-swe", "swe-smith": "agent--swe-smith"}
spec = dict(sources.BY_ID[SPECS.get(sid, sid)]); spec["per_file"] = None; spec.pop("window", None)
if sid == "wildchat": spec["min_msgs"] = 2
rev = bs.revision(spec); rng = random.Random(int(hashlib.sha256(f"w342:{sid}".encode()).hexdigest()[:12], 16))
st = bs.State(); out = []; seen = set(); t0 = time.time(); scanned = 0; kept = collections.Counter()
fo = open(f"{a.out}/{sid}.jsonl.part", "w")


def emit(kind, prompt, n, n0, cut, doc, **extra):
    h = norm_hash(prompt)
    if h in seen: kept["dup-in-source"] += 1; return
    seen.add(h)
    rec = {"oid": f"ld-{sid}-{h[:12]}", "source": spec["source"], "src_id": sid, "category": doc.get("category") or spec["category"], "cell": None, "kind": kind, "tokens": n, "tokens_orig": n0, "cut": cut,
           "lic": doc.get("lic") or spec.get("lic"), "lang": doc.get("lang"), "dataset": spec["repo"], "config": spec.get("config"), "revision": rev, "extra": {**(doc.get("extra") or {}), **extra}, "prompt": prompt}
    fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush(); out.append(n); kept["kept"] += 1
    print(f"{sid}: kept {len(out)} ({n} tokens, orig {n0}) after {scanned} scanned, {time.time() - t0:.0f}s", flush=True)


def text_doc(doc):
    text = doc["text"]
    if len(text) < a.min_chars: kept["short-chars"] += 1; return
    if has_special(text): kept["special"] += 1; return
    if repetitive(text[:50000]): kept["repetitive"] += 1; return
    n = len(ids_of(text))
    if n < a.lo: kept["short-tokens"] += 1; return
    cut = False; n0 = n
    if n > a.cap:
        text, n = cut_text(text, n, a.cap); cut = True
        if text is None: kept["cut-fail"] += 1; return
    emit("text", text, n, n0, cut, doc)


def chat_doc(msgs, tools, doc, kind="chat", **extra):
    if sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "")) for m in msgs) < a.min_chars * 0.8: kept["short-chars"] += 1; return
    if has_special(json.dumps(msgs, ensure_ascii=False)): kept["special"] += 1; return
    try: prompt, think = render_chat(msgs, tools)
    except Exception: kept["render"] += 1; return
    n = len(ids_of(prompt))
    if n < a.lo: kept["short-tokens"] += 1; return
    cut = False; n0 = n
    if n > a.cap:
        prompt, n = cut_chat(prompt, a.cap); cut = True
        if prompt is None or n < a.lo: kept["cut-fail"] += 1; return
    emit("chat", prompt, n, n0, cut, doc, thinking=think, **extra)


def session_doc(doc):
    flat = [m for t in doc["turns"] for m in t]
    while flat and flat[0]["role"] != "user": flat = flat[1:]
    if not flat or not any(m["role"] == "assistant" for m in flat): kept["no-user-start"] += 1; return
    chat_doc(flat, doc["tools"], doc, turns=sum(m["role"] == "user" for m in flat))


if spec["gen"] == "sessions": gen = gens.g_sessions(spec, rev, rng, st); handler = session_doc
else:
    ad = ADAPT[spec["adapter"]]
    def g():
        for r in gens.records(spec, rev, rng, st):
            try: res = ad(r, spec)
            except Exception: kept["adapter-error"] += 1; continue
            if isinstance(res, tuple): kept["adapt:" + res[1]] += 1; continue
            for d in res: yield d
    gen = g(); handler = lambda d: text_doc(d) if d["kind"] == "text" else chat_doc(d["msgs"], d["tools"], d)
reason = "exhausted"
for doc in gen:
    scanned += 1
    if len(out) >= a.want: reason = "want"; break
    if time.time() - t0 > a.max_seconds: reason = "max-seconds"; break
    try: handler(doc)
    except Exception as e:
        kept["error:" + type(e).__name__] += 1
        if kept["error:" + type(e).__name__] <= 3: print("ERROR", sid, repr(e)[:300], flush=True)
    if scanned % 2000 == 0: print(f"{sid}: scanned {scanned}, kept {len(out)}, {dict(kept)}, {time.time() - t0:.0f}s", flush=True)
fo.close(); os.replace(f"{a.out}/{sid}.jsonl.part", f"{a.out}/{sid}.jsonl")
json.dump({"sid": sid, "stopped": reason, "scanned": scanned, "kept": len(out), "tokens": out, "counters": dict(kept), "seconds": round(time.time() - t0)}, open(f"{a.out}/{sid}.stats.json", "w"))
print("DONE", sid, reason, scanned, len(out), flush=True)
os._exit(0)
