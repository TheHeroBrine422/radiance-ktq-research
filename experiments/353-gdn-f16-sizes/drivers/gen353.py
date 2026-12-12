#!/usr/bin/env python3
"""gen353.py (w353 item 3; stdlib only, run with python3 -I) -- serve ONE KTQ container in radiance (spec off, bf16 KV, one request at a time, `state-cache-dtype` f32|f16, prefill chunk
`--chunk`) and generate the continuation of the LAST assistant turn of each LC-A chat (the pool's corpus.jsonl; prompt = everything up to and including
`<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n` of the last assistant turn), up to --max-new tokens, greedy (T 0) and sampled (T 1, top_p 1, top_k 0, no penalties, seed 353 + 17 i).
Per generated token the server's raw-distribution logprob of the chosen token and its top-20 alternatives (ids + logprobs) are stored: the decode-time distribution of the arm.
Out DIR/TAG/{yaml,serve.log,gen-greedy.jsonl,gen-sample.jsonl,meta.json,DONE}; finished (mode, doc) rows are kept on restart.
  gen353.py --file X.rad --tag T --state f32|f16 [--chunk 2048] --corpus lcA/corpus.jsonl --res DIR --sdk SDK --home HOME --card N [--limit N]"""
import argparse, json, os, re, signal, subprocess, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--file", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--state", default="f32"); ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--corpus", required=True); ap.add_argument("--res", required=True); ap.add_argument("--sdk", required=True); ap.add_argument("--home", required=True)
ap.add_argument("--card", default="0"); ap.add_argument("--port", type=int, default=8353); ap.add_argument("--max-new", type=int, default=512); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--modes", default="greedy,sample"); ap.add_argument("--seed-base", type=int, default=353); ap.add_argument("--health-timeout", type=int, default=1200); ap.add_argument("--maxlen", type=int, default=17408)
a = ap.parse_args()
D = os.path.join(a.res, a.tag); os.makedirs(D, exist_ok=True)
for f in ("DONE", "FAIL"):
    if os.path.exists(f"{D}/{f}"): os.remove(f"{D}/{f}")
U = f"http://127.0.0.1:{a.port}"
yaml = f"""memory:
  host-headroom-mib: 4096
server:
  host: 127.0.0.1
  port: {a.port}
  kernels: "libr4d,libavx,ktqi,spechub"
models:
  qwen3.8-27b:
    model: {os.path.realpath(a.file)}
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: {a.maxlen}
    max-num-seqs: 1
    max-num-batched-tokens: {a.chunk}
    num-speculative-tokens: 0
    state-cache-dtype: {a.state}
    embedding-placement: ram
"""
open(f"{D}/yaml", "w").write(yaml)
env = dict(os.environ); env.update({"PATH": "/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin", "ROCM_PATH": "/opt/rocm", "LD_LIBRARY_PATH": "/opt/rocm/lib:/data/q27/ffmpeg-libs",
                                     "RADIANCE_HOME": a.home, "ROCR_VISIBLE_DEVICES": a.card, "HIP_VISIBLE_DEVICES": "0"})
sp = subprocess.Popen([f"{a.sdk}/bin/radiance", "--config", f"{D}/yaml"], stdout=open(f"{D}/serve.log", "w"), stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL, start_new_session=True)


def kill_server():
    try: os.killpg(sp.pid, signal.SIGTERM)
    except ProcessLookupError: return
    for _ in range(90):
        if sp.poll() is not None: return
        time.sleep(1)
    try: os.killpg(sp.pid, signal.SIGKILL)
    except ProcessLookupError: pass


def post(path, body, timeout=1800):
    r = urllib.request.Request(U + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def fail(msg):
    open(f"{D}/FAIL", "w").write(msg + "\n"); print(f"{a.tag} FAIL {msg}", flush=True); kill_server(); sys.exit(1)


t0 = time.time(); ok = False
while time.time() - t0 < a.health_timeout:
    if sp.poll() is not None: break
    try: urllib.request.urlopen(U + "/health", timeout=3).read(); ok = True; break
    except Exception: time.sleep(2)
if not ok:
    txt = open(f"{D}/serve.log", errors="replace").read(); m = re.search(r"^E .*$", txt, re.M); fail("no health: " + (m.group(0)[:300] if m else txt[-300:].replace("\n", " ")))
load_s = round(time.time() - t0, 1); print(f"{a.tag} server up in {load_s} s", flush=True)

HDR = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
docs = [json.loads(l) for l in open(a.corpus) if l.strip()]
if a.limit: docs = docs[:a.limit]
prompts = []
for d in docs:
    p = d["prompt"]; k = p.rfind("<|im_start|>assistant")
    assert k >= 0 and p[k:k + len(HDR)] == HDR, p[k:k + 60]
    prompts.append(p[:k] + HDR)
meta = {"tag": a.tag, "state": a.state, "chunk": a.chunk, "file": os.path.realpath(a.file), "sdk": a.sdk, "home": a.home, "yaml": yaml, "load_s": load_s, "max_new": a.max_new, "docs": len(prompts),
        "utc_start": time.strftime("%FT%TZ", time.gmtime())}
try: meta["home_commit"] = open(os.path.join(a.home, "COMMIT")).read().strip()
except OSError: pass


def ask(ptext, mode, i):
    body = {"prompt": ptext, "n_predict": a.max_new, "n_probs": 20, "return_tokens": True, "cache_prompt": False, "stream": False, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
            "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "temperature": 0.0 if mode == "greedy" else 1.0, "seed": a.seed_base + 17 * i}
    return post("/completion", body)


try:
    for mode in a.modes.split(","):
        path = f"{D}/gen-{mode}.jsonl"; done = set()
        if os.path.exists(path): done = {json.loads(l)["i"] for l in open(path) if l.strip()}
        f = open(path, "a")
        for i, pt in enumerate(prompts):
            if i in done: continue
            t = time.time(); r = ask(pt, mode, i); wall = time.time() - t
            cp = r.get("completion_probabilities") or []
            row = {"i": i, "mode": mode, "wall_s": round(wall, 2), "tokens_evaluated": r.get("tokens_evaluated"), "tokens_predicted": r.get("tokens_predicted"), "stop_type": r.get("stop_type"),
                   "ids": r.get("tokens"), "lp": [c.get("logprob") for c in cp], "top": [[[x.get("id"), x.get("logprob")] for x in (c.get("top_logprobs") or [])] for c in cp],
                   "cp_ids": [c.get("id") for c in cp], "timings": r.get("timings")}
            f.write(json.dumps(row) + "\n"); f.flush()
            print(f"{a.tag} {mode} {i + 1}/{len(prompts)} prompt {row['tokens_evaluated']} gen {row['tokens_predicted']} {wall:.0f}s", flush=True)
        f.close()
except Exception as e:
    fail(f"request failed: {type(e).__name__}: {e}")
meta["utc_end"] = time.strftime("%FT%TZ", time.gmtime()); json.dump(meta, open(f"{D}/meta.json", "w"), indent=1)
kill_server(); open(f"{D}/DONE", "w").write("ok\n"); print(f"{a.tag} DONE", flush=True)
