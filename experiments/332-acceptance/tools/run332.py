#!/usr/bin/env python3
"""run332.py -- w332: serve ONE KTQ container with its own drafter in radiance and measure the drafter's acceptance on the fixed prompt mix.

  run332.py --file X.rad --tag TAG [--profile greedy|off|default] [--max-tokens 384] [--prompts data/prompts332.jsonl] [--res DIR]
            [--sdk SDK] [--home HOME] [--port 8332] [--limit N] [--env K=V,...] [--extra 'key=value|key2=value2']

Starts radiance (stock SDK + the oot home, drafter = whatever the container carries, speculation at the container's own operating point), waits for
/health, sends the 180 prompts ONE AT A TIME (c1, so the server's per-step counters belong to exactly one request), stops the server.
Per request it records the server's own numbers, nothing estimated:
  timings.predicted_n / draft_n / draft_n_accepted   (response `timings`, exact per request)
  /metrics deltas around the request: radiance:engine_steps_decode_total, engine_step_seconds_decode_total, decode_tokens_total,
                                      draft_tokens_total, draft_accepted_total
  acceptance length = decode tokens per decode (verify) step; acceptance rate = accepted / drafted drafts.
Profiles (sampling310.json's qwen3.8-27b entries, the model card's official parameters):
  greedy   temperature 0, thinking OFF  (deterministic; the PRIMARY read: lowest noise, the answer text of every category)
  off      official non-thinking sampler (T 0.7, top_p 0.8, top_k 20, presence 1.5), fixed per-prompt seed
  default  official default = thinking ON (reasoning_effort xhigh), T 1.0, top_p 0.95, top_k 20, fixed per-prompt seed
Output: DIR/TAG/{yaml,serve.log,raw.jsonl,gen.jsonl,meta.json,DONE}; raw.jsonl rows are kept on restart (finished prompts skipped).
stdlib only; run with python3 -I. Holding the card lock is the wrapper's job (run332.sh).
"""
import argparse, json, os, re, signal, subprocess, sys, time, urllib.request, urllib.error

ap = argparse.ArgumentParser()
ap.add_argument("--file", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--profile", default="greedy"); ap.add_argument("--max-tokens", type=int, default=384)
ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "prompts332.jsonl"))
ap.add_argument("--res", default="/data/w332/res"); ap.add_argument("--sdk", default="/data/w332/sdk270"); ap.add_argument("--home", default="/data/w332/home-r063")
ap.add_argument("--port", type=int, default=8332); ap.add_argument("--model", default="qwen3.8-27b")
ap.add_argument("--maxlen", type=int, default=4096); ap.add_argument("--card", default="0")
ap.add_argument("--kernels", default="libr4d,libavx,ktqi,spechub"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--env", default=""); ap.add_argument("--extra", default=""); ap.add_argument("--health-timeout", type=int, default=900)
ap.add_argument("--seed-base", type=int, default=332)
ap.add_argument("--per-cat", type=int, default=0)   # first N prompts of each category only (slow containers); 0 = all 30
a = ap.parse_args()

PROFILES = {
    "greedy": ({"temperature": 0.0}, {"chat_template_kwargs": {"enable_thinking": False}}),
    "off": ({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}, {"chat_template_kwargs": {"enable_thinking": False}}),
    "default": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
                {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "xhigh"}),
}
SAMPLING, THINK = PROFILES[a.profile]
D = os.path.join(a.res, a.tag); os.makedirs(D, exist_ok=True)
for f in ("DONE", "FAIL"):
    if os.path.exists(os.path.join(D, f)):
        os.remove(os.path.join(D, f))
U = f"http://127.0.0.1:{a.port}"
extra = "".join("    " + (l.replace("=", ": ", 1) if ":" not in l else l) + "\n" for l in a.extra.split("|") if l)
yaml = f"""memory:
  host-headroom-mib: 4096
server:
  host: 127.0.0.1
  port: {a.port}
  kernels: "{a.kernels}"
models:
  {a.model}:
    model: {os.path.realpath(a.file)}
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: {a.maxlen}
    max-num-seqs: 2
{extra}"""
open(f"{D}/yaml", "w").write(yaml)
env = dict(os.environ)
env.update({"PATH": "/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin", "ROCM_PATH": "/opt/rocm", "LD_LIBRARY_PATH": "/opt/rocm/lib",
            "RADIANCE_HOME": a.home, "ROCR_VISIBLE_DEVICES": a.card, "HIP_VISIBLE_DEVICES": "0"})
for kv in [x for x in a.env.split(",") if "=" in x]:
    env[kv.split("=", 1)[0]] = kv.split("=", 1)[1]

MK = ["radiance:engine_steps_decode_total", "radiance:engine_step_seconds_decode_total", "radiance:decode_tokens_total", "radiance:draft_tokens_total",
      "radiance:draft_accepted_total", "radiance:prefill_tokens_total", "radiance:decode_rows_unspeculated_total"]


def metrics():
    out = {}
    try:
        txt = urllib.request.urlopen(U + "/metrics", timeout=10).read().decode()
    except Exception:
        return out
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{")[0].split()[0]
        if name in MK and name not in out:
            out[name] = float(line.rsplit(None, 1)[-1])
    return out


def settled_metrics():
    """counters after the engine's last step of the request: read until two reads 0.25 s apart agree"""
    prev = metrics()
    for _ in range(20):
        time.sleep(0.25)
        cur = metrics()
        if cur == prev:
            return cur
        prev = cur
    return prev


serve_log = open(f"{D}/serve.log", "w")
sp = subprocess.Popen([f"{a.sdk}/bin/radiance", "--config", f"{D}/yaml"], stdout=serve_log, stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL, start_new_session=True)


def kill_server():
    try:
        os.killpg(sp.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(60):
        if sp.poll() is not None:
            return
        time.sleep(1)
    try:
        os.killpg(sp.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


meta = {"tag": a.tag, "profile": a.profile, "sampling": SAMPLING, "think": THINK, "max_tokens": a.max_tokens, "file": os.path.realpath(a.file),
        "size_bytes": os.path.getsize(a.file), "sdk": a.sdk, "home": a.home, "yaml": yaml, "utc_start": time.strftime("%FT%TZ", time.gmtime()), "seed_base": a.seed_base}
try:
    meta["home_commit"] = open(os.path.join(a.home, "COMMIT")).read().strip()
except OSError:
    pass


def fail(msg):
    open(f"{D}/FAIL", "w").write(msg + "\n")
    meta["fail"] = msg
    json.dump(meta, open(f"{D}/meta.json", "w"), indent=1)
    print(f"{a.tag} FAIL {msg}", flush=True)
    kill_server()
    sys.exit(1)


t0 = time.time(); ok = False
while time.time() - t0 < a.health_timeout:
    if sp.poll() is not None:
        break
    try:
        urllib.request.urlopen(U + "/health", timeout=3).read(); ok = True; break
    except Exception:
        time.sleep(2)
txt = open(f"{D}/serve.log", errors="replace").read()
if not ok:
    m = re.search(r"^E .*$", txt, re.M)
    fail("no health: " + (m.group(0)[:300] if m else txt[-300:].replace("\n", " ")))
meta["load_s"] = round(time.time() - t0, 1)
for key, rx in (("speculation", r"^I speculation: 'dflash.*$"), ("kv", r"^I kv: the cache can grow.*$"), ("vram_split", r"^I\s+vram split.*$"), ("weights_by_tier", r"^I\s+weights by tier.*$"),
                ("draft_policy", r"^I draft policy:.*$"), ("kernel_options", r"^radiance: .*kernel options:.*$")):
    mm = re.search(rx, txt, re.M)
    meta[key] = mm.group(0)[:400] if mm else None
print(f"{a.tag} server up in {meta['load_s']} s; {meta['speculation']}", flush=True)

prompts = [json.loads(l) for l in open(a.prompts) if l.strip()]
if a.limit:
    prompts = prompts[:a.limit]
if a.per_cat:
    prompts = [p for p in prompts if int(p["id"].rsplit("-", 1)[1]) < a.per_cat]
raw_path, gen_path = f"{D}/raw.jsonl", f"{D}/gen.jsonl"
done = set()
if os.path.exists(raw_path):
    done = {json.loads(l)["id"] for l in open(raw_path) if l.strip()}


def ask(p, i, max_tokens):
    body = {"model": a.model, "messages": p["messages"], "max_tokens": max_tokens, "stream": False, "seed": a.seed_base + 17 * i}
    body.update(SAMPLING); body.update(THINK)
    if p.get("tools"):
        body["tools"] = p["tools"]
    req = urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    r = json.load(urllib.request.urlopen(req, timeout=1200))
    return r, time.perf_counter() - t


# warm-up: two short requests, not recorded (first-launch costs)
for w in prompts[:2]:
    try:
        ask(w, 0, 48)
    except Exception as e:
        fail(f"warm-up request failed: {e}")
settled_metrics()
fraw, fgen = open(raw_path, "a"), open(gen_path, "a")
t_run = time.time()
for i, p in enumerate(prompts):
    if p["id"] in done:
        continue
    m0 = settled_metrics()
    try:
        r, wall = ask(p, i, a.max_tokens)
    except Exception as e:
        fraw.write(json.dumps({"id": p["id"], "category": p["category"], "error": str(e)[:300]}) + "\n"); fraw.flush()
        continue
    m1 = settled_metrics()
    d = {k.split(":")[1]: m1.get(k, 0) - m0.get(k, 0) for k in MK}
    u, tm, ch = r.get("usage", {}), r.get("timings", {}), r["choices"][0]
    row = {"id": p["id"], "category": p["category"], "src": p["src"], "idx": i, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
           "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "finish": ch.get("finish_reason"),
           "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"), "ttft_ms": tm.get("ttft_ms"), "total_ms": tm.get("total_ms"),
           "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"), "wall_s": round(wall, 4),
           "steps": d["engine_steps_decode_total"], "step_s": d["engine_step_seconds_decode_total"], "decode_tokens": d["decode_tokens_total"],
           "m_draft": d["draft_tokens_total"], "m_accepted": d["draft_accepted_total"], "unspeculated_rows": d["decode_rows_unspeculated_total"]}
    fraw.write(json.dumps(row) + "\n"); fraw.flush()
    msg = ch.get("message", {})
    fgen.write(json.dumps({"id": p["id"], "content": msg.get("content"), "reasoning": msg.get("reasoning_content") or msg.get("reasoning"), "tool_calls": msg.get("tool_calls")}, ensure_ascii=False) + "\n"); fgen.flush()
    if i % 10 == 0:
        print(f"{a.tag} {i + 1}/{len(prompts)} {p['id']} tokens {row['decode_tokens']:.0f} steps {row['steps']:.0f} AL {row['decode_tokens'] / max(row['steps'], 1):.2f} ({time.time() - t_run:.0f} s)", flush=True)
meta["run_s"] = round(time.time() - t_run, 1); meta["utc_end"] = time.strftime("%FT%TZ", time.gmtime())
json.dump(meta, open(f"{D}/meta.json", "w"), indent=1)
kill_server()
open(f"{D}/DONE", "w").write("ok\n")
print(f"{a.tag} DONE {meta['run_s']} s", flush=True)
