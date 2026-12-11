#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""gen_f344.py CHATS.jsonl OUTDIR [--workers 4] [--limit N] [--base URL] [--model M] (VM) -- w344 stratum F: regenerate every assistant turn of the select344 chats with the user's local Qwen4
(OpenAI API, thinking off, T 0.7 / top_p 0.8 / top_k 20, max 3072 tokens a turn), each turn conditioned on the user turns and the turns generated so far. Public user turns only; the local server is the user's.
A turn that ends on the token limit is dropped with every later turn (the chat is cut at the last complete assistant turn); a chat needs >= 3 complete turns. At most --workers (default 4) requests at once; a model other than
--model loaded (a swap by the user) stops the run before the next request (never triggers a swap). Output OUTDIR/<id>.json {id, hash, lang, stratum, users, asst (generated texts), model, finish}; restartable (.part -> rename)."""
import argparse, json, os, threading, time, urllib.request

ap = argparse.ArgumentParser(); ap.add_argument("chats"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--base", default="http://192.168.1.7:8001/v1"); ap.add_argument("--model", default="qwen4-35b-a3b"); ap.add_argument("--only-s", action="store_true")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
chats = [json.loads(l) for l in open(a.chats)]
if a.limit: chats = chats[:a.limit]
lock = threading.Lock(); nxt = [0]; STOP = threading.Event(); st = {"done": 0, "turns": 0, "tok": 0, "cut": 0, "dropped": 0}


def loaded():
    with urllib.request.urlopen(a.base + "/models", timeout=20) as f: return [m["id"] for m in json.loads(f.read())["data"]]


def post(msgs):
    body = {"model": a.model, "messages": msgs, "max_tokens": 3072, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(a.base + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=900) as f: return json.loads(f.read())


def one(c):
    msgs = []; asst = []; finish = []
    for u in c["users"]:
        if STOP.is_set(): return None
        msgs.append({"role": "user", "content": u})
        for attempt in range(3):
            try:
                if a.model not in loaded(): STOP.set(); print("model swapped away: stopping", flush=True); return None
                r = post(msgs); break
            except Exception as e:
                print(c["id"], "retry", attempt, repr(e)[:120], flush=True); time.sleep(10 * (attempt + 1))
        else: return None
        ch = r["choices"][0]; txt = (ch["message"].get("content") or "").strip()
        with lock: st["turns"] += 1; st["tok"] += r["usage"]["completion_tokens"]
        if ch["finish_reason"] != "stop" or not txt:
            finish.append(ch["finish_reason"]); break
        msgs.append({"role": "assistant", "content": txt}); asst.append(txt); finish.append("stop")
    return {"id": c["id"], "hash": c["hash"], "lang": c["lang"], "stratum": c["stratum"], "users": c["users"][:len(asst)], "asst": asst, "model": a.model, "finish": finish, "users_total": len(c["users"])}


def worker():
    while not STOP.is_set():
        with lock:
            if nxt[0] >= len(chats): return
            c = chats[nxt[0]]; nxt[0] += 1
        p = f"{a.out}/{c['id']}.json"
        try:
            if os.path.exists(p): continue
        except OSError: pass
        r = one(c)
        if r is None: continue
        with lock:
            st["done"] += 1; st["cut"] += len(r["asst"]) < r["users_total"]; st["dropped"] += len(r["asst"]) < 3
        for attempt in range(60):                      # the VM's /workspace (virtiofs) intermittently fails with EMFILE: keep the result and retry
            try: json.dump(r, open(p + ".part", "w"), ensure_ascii=False); os.replace(p + ".part", p); break
            except OSError as e: print("write retry", c["id"], repr(e)[:80], flush=True); time.sleep(10)


def main():
    if a.model not in loaded(): raise SystemExit(f"{a.model} is not the loaded model: {loaded()}")
    ts = [threading.Thread(target=worker) for _ in range(a.workers)]
    t0 = time.time()
    for t in ts: t.start()
    while any(t.is_alive() for t in ts):
        time.sleep(60)
        with lock: print(f"{time.strftime('%H:%M:%S')} {st} {st['tok'] / (time.time() - t0):.0f} tok/s", flush=True)
    print("end", st, flush=True)


main()
