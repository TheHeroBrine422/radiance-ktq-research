#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""src314.py -- w314: candidate fetcher for the F-OOD pool: NEW public sources that calib / xcorp-v1 / xgap-v1 / the w252 JN sets did not use. Reuses w252's machinery
(../241-jn-read-sets/src252.py: streamed HF shards, the Qwen3.8 chat rendering as xgap does, token counts, special-token / repetition / licence filters) and registers new
adapters + sources. Runs on colo: W252_OUT=/data/xgap/w314 python3 -I src314.py SID... [--cap N] [--probe] ; needs /data/xgap/w252/code (src252.py) and /data/xgap/code.
Candidates -> OUT/cand/<sid>.jsonl (same line format as src252). Sources (all non-gated, licence kept per record):
  mc4_<lang>   allenai/c4 `multilingual` (ODC-By; CommonCrawl): 30 languages calib / xgap / HPLT-lowres (w252) did not use
  rosetta      christopher/rosetta-code (GFDL 1.2): task text + solution in ~900 languages
  leangt       AI-MO/NuminaMath-LEAN (Apache-2.0): Lean 4 / Mathlib formal statements with complete proofs
  cfcots       open-r1/codeforces-cots `solutions` (CC BY 4.0): competitive-programming problem + reasoning + C++ / Python solution (chat)
  toucan_*     Agent-Ark/Toucan-1.5M (Apache-2.0): MCP tool-use trajectories written by Qwen3 / Kimi-K2 / gpt-oss (chat with tools)
  toolace      Team-ACE/ToolACE (Apache-2.0): function-calling dialogues
  pdr, peps    common-pile/public_domain_review (CC BY-SA 4.0 / PD essays), common-pile/python_enhancement_proposals (PD)"""
import json, os, random, re, sys
os.environ.setdefault("W252_OUT", "/data/xgap/w314")
sys.path.insert(0, "/data/xgap/w252/code")
import src252 as S                                                      # noqa: E402
from src252 import text_doc, chat_doc, oai_msgs, shape_ok, xb, js       # noqa: E402
S.SEED = 314


def ad_mc4(r, s): return text_doc(r.get("text"), "odc-by (mC4 in allenai/c4; CommonCrawl ToU)", s["lang"])


def ad_rosetta(r, s):
    code, desc = (r.get("code") or "").strip(), (r.get("task_description") or "").strip()
    if len(code) < 200 or not desc: return None, "thin"
    return text_doc(f"{r['task_name']} ({r['language_name']})\n\n{desc}\n\n{code}", "gfdl-1.2 (Rosetta Code)", r.get("language_name"), task=r.get("task_name"))


def ad_leangt(r, s):
    f = (r.get("formal_proof") or "").strip()
    if len(f) < 250 and r.get("ground_truth_type") == "complete": f = (r.get("formal_ground_truth") or "").strip()
    if len(f) < 250: return None, "thin"
    return text_doc(f, "apache-2.0 (NuminaMath-LEAN)", "en", ptype=r.get("problem_type"))


def ad_cfcots(r, s):
    if r.get("finish_reason") not in (None, "stop"): return None, "unfinished"
    msgs = oai_msgs([{"role": "user", "content": r.get("prompt") or ""}, {"role": "assistant", "content": r.get("generation") or ""}])
    return chat_doc(msgs, None, "cc-by-4.0 (open-r1/codeforces-cots)", "en", cid=r.get("id")) if shape_ok(msgs, 300) else (None, "shape")


def ad_toucan(r, s):
    msgs = []
    for m in js(r.get("messages")) or []:
        role, c = m.get("role"), m.get("content") or ""
        if role == "system": continue                        # Toucan's system text is the tool list in Qwen's own format; the chat template renders it from `tools`
        if role == "user": msgs.append({"role": "user", "content": c})
        elif role == "assistant":
            mm = {"role": "assistant", "content": c}; fc = m.get("function_call")
            if fc: mm["tool_calls"] = [xb._tc(fc.get("name"), fc.get("arguments", {}))]
            msgs.append(xb.split_think(mm) if not fc else mm)
        elif role in ("function", "tool"): msgs.append({"role": "tool", "content": c})
    tools = xb._tools(js(r.get("available_tools")) or [])
    if not tools or not shape_ok(msgs, 20): return None, "shape"
    if not any(m.get("tool_calls") for m in msgs) or any(m["role"] == "tool" and not m["content"].strip() for m in msgs): return None, "no-calls"
    return chat_doc(msgs, tools, "apache-2.0 (Toucan-1.5M)", "en", subset=r.get("subset_name"), n_tools=len(tools))


def ad_toolace(r, s):
    msgs = [{"role": "system", "content": r.get("system") or ""}] if (r.get("system") or "").strip() else []
    for m in r.get("conversations") or []:
        f, v = m.get("from"), m.get("value") or ""
        role = {"user": "user", "assistant": "assistant", "tool": "tool"}.get(f)
        if role: msgs.append({"role": role, "content": v})
    return chat_doc(msgs, None, "apache-2.0 (ToolACE)", "en", turns=len(msgs)) if shape_ok(msgs, 20) else (None, "shape")


def ad_pdr(r, s):
    m = S.meta_of(r); lic = str(m.get("license") or "")
    if "Creative Commons" not in lic and "Public Domain" not in lic: return None, "licence"
    return text_doc(r.get("text"), "cc-by-sa-4.0 (Public Domain Review)" if "Share-Alike" in lic else "cc (Public Domain Review): " + lic[:60], "en", type=r.get("type"))


def ad_peps(r, s): return text_doc(r.get("text"), "public domain (Python PEPs)", "en")


S.ADAPT.update(dict(mc4=ad_mc4, rosetta=ad_rosetta, leangt=ad_leangt, cfcots=ad_cfcots, toucan=ad_toucan, toolace=ad_toolace, pdr=ad_pdr, peps=ad_peps))
S.SOURCES.clear()
MC4 = ["af", "sw", "cy", "eu", "is", "lv", "lt", "et", "sl", "sk", "sq", "mk", "be", "az", "uz", "gl", "eo", "mt", "ga", "ceb", "ha", "yo", "zu", "so", "mg", "ku", "la", "gd", "sn", "xh"]
for l in MC4:
    S.SOURCES[f"mc4_{l}"] = dict(repo="allenai/c4", pat=rf"multilingual/c4-{l}\.tfrecord-0000[0-5]-of-\d+\.json\.gz", reader="jsonl", adapter="mc4", lang=l, set_use={"ood": "nonenglish"}, per_file=45, max_files=1, min_tok=150, max_tok=16000, max_bytes=25_000_000)
S.SOURCES["rosetta"] = dict(repo="christopher/rosetta-code", pat=r"data/train-.*\.parquet", reader="parquet", adapter="rosetta", set_use={"ood": "code"}, per_file=4000, max_files=1, min_tok=300, max_tok=16000, row_groups=True)      # whole file: the rows are sorted by task, a few row groups would cover a few tasks
S.SOURCES["leangt"] = dict(repo="AI-MO/NuminaMath-LEAN", pat=r"data/train-.*\.parquet", reader="parquet", adapter="leangt", set_use={"ood": "formal"}, per_file=600, max_files=1, min_tok=250, max_tok=16000, row_groups=True)
S.SOURCES["cfcots"] = dict(repo="open-r1/codeforces-cots", pat=r"solutions/train-0000[0-9]-of-00010\.parquet", reader="parquet", adapter="cfcots", set_use={"ood": "chat-reasoning"}, per_file=60, max_files=4, min_tok=500, max_tok=16000, row_groups=True)
for sub, n in (("Qwen3", 44), ("Kimi-K2", 40), ("OSS", 47)):
    S.SOURCES[f"toucan_{sub.lower()}"] = dict(repo="Agent-Ark/Toucan-1.5M", pat=rf"{sub}/train-000[0-9][0-9]-of-000{n}\.parquet", reader="parquet", adapter="toucan", set_use={"ood": "chat-tools"}, per_file=40, max_files=3, min_tok=300, max_tok=16000, row_groups=True)
S.SOURCES["toolace"] = dict(repo="Team-ACE/ToolACE", files=["data.json"], reader="json", adapter="toolace", set_use={"ood": "chat-tools"}, per_file=400, max_files=1, min_tok=300, max_tok=16000)
S.SOURCES["pdr"] = dict(repo="common-pile/public_domain_review", files=["v0/00000_essays.jsonl.gz", "v0/00000_collections.jsonl.gz", "v0/00000_conjectures.jsonl.gz"], reader="jsonl", adapter="pdr", set_use={"ood": "prose"}, per_file=200, max_files=3, min_tok=400, max_tok=16000, max_bytes=40_000_000)
S.SOURCES["peps"] = dict(repo="common-pile/python_enhancement_proposals", files=["v0/documents/00000_peps.jsonl.gz"], reader="jsonl", adapter="peps", set_use={"ood": "prose"}, per_file=400, max_files=1, min_tok=500, max_tok=16000, max_bytes=40_000_000)

_records = S.records


def records(s, rng, full):
    if s["reader"] != "json": yield from _records(s, rng, full); return
    for f in s["files"]:
        raw = S.fs().open(f"datasets/{s['repo']}/{f}", "rb")
        try: data = json.loads(raw.read())
        finally: raw.close()
        rng.shuffle(data)
        for r in data:
            yield f, r
            if f in full: break


S.records = records

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("sources", nargs="*"); ap.add_argument("--cap", type=int, default=400); ap.add_argument("--probe", action="store_true"); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list: print("\n".join(S.SOURCES)); sys.exit(0)
    for sid in S.expand(a.sources):
        try: S.build_one(sid, a.cap, a.probe)
        except Exception as e: print(sid, "FAILED", type(e).__name__, str(e)[:300], flush=True)
