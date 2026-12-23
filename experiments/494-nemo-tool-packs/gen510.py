#!/usr/bin/env python3
"""gen510.py CTX.jsonl OUTDIR [LIMIT] (VM, mistral-common venv; INDEX #494): one assistant turn a context from the user's nemochonk server, two requests at a
time, thinking on, server-default sampling, seed = the context's.  Restartable: a context with OUTDIR/<k>.json is skipped.  Any server error, stops the run (no
retries: the server is shared).  A prompt whose token count differs from the local encoding is recorded (build510.py drops it); contexts with a float the
server rewrites are not sent.  Last log line: W510 GEN DONE|FAILED."""
import concurrent.futures as cf, json, os, sys, threading, time
import requests
import nemo

URL, MODEL = "http://192.168.1.7:8001/v1/chat/completions", "nemochonk-nano-95b-a7b"
CTX, OUT = sys.argv[1:3]; LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
stop = threading.Event()


def say(*a): print(time.strftime("%F %T", time.localtime()), *a, flush=True)


def one(d):
    if stop.is_set(): return
    path = os.path.join(OUT, f"{d['k']}.json")
    if os.path.exists(path): return
    try:
        if nemo.server_rewrites_floats(d["messages"], d["tools"]): say("skip k", d["k"], "a float the server rewrites"); return
        prompt = nemo.encode(d["messages"], d["tools"], d["effort"])
        r = requests.post(URL, json={"model": MODEL, "messages": d["messages"], "tools": d["tools"], "reasoning_effort": d["effort"], "seed": d["seed"], "max_tokens": 12000,
                                     "return_token_ids": True}, timeout=1200)
        r.raise_for_status(); r = r.json()
        c, u = r["choices"][0], r["usage"]
        gen, msg = c["token_ids"], c["message"]
        assert len(gen) == u["completion_tokens"], f"token_ids {len(gen)} != completion_tokens {u['completion_tokens']}"
        res = {"k": d["k"], "id": d["id"], "seed": d["seed"], "effort": d["effort"], "finish": c["finish_reason"], "message": msg, "prompt_ids": prompt, "gen_ids": gen, "prompt_matches": u["prompt_tokens"] == len(prompt),
               "usage": u, "server": r.get("system_fingerprint"), "created": r.get("created")}
        res["roundtrip"] = nemo.roundtrips(d, res) if c["finish_reason"] != "length" else None
        with open(path + ".part", "w") as f: json.dump(res, f, ensure_ascii=False)
        os.replace(path + ".part", path)
        say("k", d["k"], "prompt", len(prompt), "gen", len(gen), c["finish_reason"], "calls", len(msg.get("tool_calls") or []), "roundtrip", res["roundtrip"], *([] if u["prompt_tokens"] == len(prompt) else ["PROMPT MISMATCH server", u["prompt_tokens"]]))
    except Exception as e:
        stop.set(); say("ERROR k", d["k"], type(e).__name__, str(e)[:400])


os.makedirs(OUT, exist_ok=True)
L = [json.loads(l) for l in open(CTX)][:LIMIT]
with cf.ThreadPoolExecutor(2) as ex: list(ex.map(one, L))
want = [d for d in L if not nemo.server_rewrites_floats(d["messages"], d["tools"])]
done = sum(os.path.exists(os.path.join(OUT, f"{d['k']}.json")) for d in want)
say("W510 GEN", "FAILED" if stop.is_set() or done < len(want) else "DONE", f"{done}/{len(want)}")
