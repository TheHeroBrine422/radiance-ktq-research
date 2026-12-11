#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""run_s344.py CHATS OUT [SKIPDIR] (box2) -- w344 stratum S: regenerate the assistant turns of the select344 chats flagged s_arm with the project's 27B teacher-sampler server (IQ6R-V4, TP2, i8 KV; the gen230 build + config),
thinking off, T 0.7 / top_p 0.8 / top_k 20 / min_p 0 (Qwen's non-thinking recommendation; NOT greedy), each turn conditioned on the history generated so far, <= 12 chats at once, max 3072 tokens a turn.
A turn that does not end on EOS is dropped with every later turn; a chat needs >= 3 complete turns. Output OUT/<id>.json (same format as gen_f344.py, model 'iq6r-v4').
Card pair W344_PAIR (default 0,2): both card locks by BLOCKING flock in ascending order, then the shared ram lock (lock order card -> ram), held until the server is stopped (as run338.py). MemAvailable >= 30 GB before the start.
Restartable (finished chats, and those already in SKIPDIR, are skipped). Stop: touch /data/q27/w344/STOP-s."""
import fcntl, json, os, signal, subprocess, sys, threading, time, urllib.request

Q = "/data/q27"; W = Q + "/w344"; LOCKS = Q + "/locks"; PAIR = tuple(int(x) for x in os.environ.get("W344_PAIR", "0,2").split(","))
CHATS = sys.argv[1]; OUT = sys.argv[2]; SKIP = sys.argv[3] if len(sys.argv) > 3 else None; PORT = 8044
GEN_RB, GEN_RH = Q + "/w216/install/bin/radiance", Q + "/w216/install/share/radiance"; IQ6R = Q + "/onpol/iq6r/qwen3.8-27b-iq6r-v4.rad"
LIBS = "/opt/rocm-10.1/lib:/data/q27/ffmpeg-libs"


def log(s):
    with open(f"{W}/run_s344.log", "a") as f: f.write(f"{time.strftime('%m-%d %H:%M:%S')} UTC {s}\n")


def mem_avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 2 ** 20


def take_pair():
    def alarm(sig, frm): raise TimeoutError
    signal.signal(signal.SIGALRM, alarm)
    def lock(fd, mode, what):
        t0 = time.time(); said = False
        while True:
            if os.path.exists(f"{W}/STOP-s"): sys.exit(0)
            signal.alarm(30)
            try: fcntl.flock(fd, mode); signal.alarm(0); return
            except TimeoutError:
                if not said and time.time() - t0 > 120: log(f"waiting for {what}"); said = True
    fds = []
    for c in PAIR:
        fd = os.open(f"{LOCKS}/card{c}.lock", os.O_RDWR | os.O_CREAT); lock(fd, fcntl.LOCK_EX, f"card {c}"); fds.append(fd); log(f"card {c} lock held")
    fr = os.open(f"{LOCKS}/ram.lock", os.O_RDWR | os.O_CREAT); lock(fr, fcntl.LOCK_SH, "ram"); fds.append(fr)
    return fds


def post(body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=3600) as f: return json.loads(f.read())


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(W, exist_ok=True)
    chats = [c for c in (json.loads(l) for l in open(CHATS)) if c["s_arm"] and not os.path.exists(f"{OUT}/{c['id']}.json") and not (SKIP and os.path.exists(f"{SKIP}/{c['id']}.json"))]
    log(f"{len(chats)} chats to do")
    if not chats: open(f"{OUT}/.done", "w").close(); return
    fds = take_pair(); proc = None
    try:
        while mem_avail_gb() < 30: log(f"MemAvailable {mem_avail_gb():.0f} GB < 30: waiting"); time.sleep(120)
        y = f"{W}/gen-s.yaml"
        open(y, "w").write(f"""server:
  host: 127.0.0.1
  port: {PORT}
memory:
  host-headroom-mib: 8192
models:
  iq6r:
    model: {IQ6R}
    tp: 2
    tp-wire: wht6
    kv-cache-dtype: i8
    max-model-len: 49152
    max-num-seqs: 12
    checkpoint-slots: 32
    prefix-cache-mib: 16384
    mm-max-patches: 0
""")
        env = dict(os.environ, LD_LIBRARY_PATH=LIBS, RADIANCE_HOME=GEN_RH, ROCR_VISIBLE_DEVICES=",".join(map(str, PAIR)))
        proc = subprocess.Popen([GEN_RB, "--config", y], stdout=open(f"{W}/serve-s.log", "a"), stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL)
        log(f"server starting pid {proc.pid} cards {PAIR}"); t0 = time.time()
        while True:
            if proc.poll() is not None: raise SystemExit("server died at start")
            if time.time() - t0 > 1500: raise SystemExit("server not up in 25 min")
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).read(); break
            except Exception: time.sleep(10)
        log(f"server up after {(time.time() - t0) / 60:.1f} min")
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(Q + "/models/qwen38-27b-bf16")
        lock = threading.Lock(); nxt = [0]; st = {"chats": 0, "turns": 0, "tok": 0, "cut": 0, "short": 0}

        def one(c):
            msgs = []; asst = []; finish = []
            for u in c["users"]:
                msgs.append({"role": "user", "content": u})
                ids = tk.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True)
                if isinstance(ids, dict) or hasattr(ids, "keys"): ids = ids["input_ids"]
                r = None
                for attempt in range(3):
                    try: r = post({"prompt": list(ids), "n_predict": 3072, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "return_tokens": True, "cache_prompt": True}); break
                    except Exception as e: log(f"{c['id']} attempt {attempt}: {type(e).__name__} {str(e)[:160]}"); time.sleep(30)
                if r is None: return None
                g = r.get("tokens", []); st["turns"] += 1; st["tok"] += len(g)
                txt = tk.decode(g, skip_special_tokens=True).strip()
                if r.get("stop_type") != "eos" or not txt: finish.append(str(r.get("stop_type"))); break
                msgs.append({"role": "assistant", "content": txt}); asst.append(txt); finish.append("stop")
            return {"id": c["id"], "hash": c["hash"], "lang": c["lang"], "stratum": c["stratum"], "users": c["users"][:len(asst)], "asst": asst, "model": "iq6r-v4", "finish": finish, "users_total": len(c["users"])}

        def worker():
            while not os.path.exists(f"{W}/STOP-s"):
                with lock:
                    if nxt[0] >= len(chats): return
                    c = chats[nxt[0]]; nxt[0] += 1
                r = one(c)
                if r is None: continue
                with lock: st["chats"] += 1; st["cut"] += len(r["asst"]) < r["users_total"]; st["short"] += len(r["asst"]) < 3
                p = f"{OUT}/{c['id']}.json"; json.dump(r, open(p + ".part", "w"), ensure_ascii=False); os.replace(p + ".part", p)

        ts = [threading.Thread(target=worker) for _ in range(12)]; t1 = time.time()
        for t in ts: t.start(); time.sleep(1)
        while any(t.is_alive() for t in ts):
            time.sleep(60)
            with lock: log(f"{st} {st['tok'] / (time.time() - t1):.0f} tok/s")
        log(f"end {st}")
        if not os.path.exists(f"{W}/STOP-s") and all(os.path.exists(f"{OUT}/{c['id']}.json") for c in chats): open(f"{OUT}/.done", "w").close()      # every s_arm chat has a result: W344-DOCS waits for this
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try: proc.wait(60)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        for f in fds: os.close(f)
        log("server stopped, locks released")


if __name__ == "__main__": main()
