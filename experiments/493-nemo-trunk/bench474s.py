#!/usr/bin/env python3
"""bench474s.py PORT TAG OUT.jsonl CELLS REPS -- speed cells against one running server (stdlib; run with python3 -I).
CELLS = comma list of dec:C (C streams, ~2048-token prompts, 256 tokens, greedy) | pf:N (one fresh N-token prompt, 2 tokens) | warm:C.
dec: tok_s_window = server decode tokens between "last stream's first token" and "first stream's end" / that time (all C active);
acc_len = tokens per decode step per stream in that window; tok_s_wall = all tokens / (first request -> last end), prefill included.
pf: tok_s = prompt tokens / time to first token. Prompts depend on (cell, rep, stream) only, so both builds get the same ones."""
import json, sys, threading, time, urllib.request

PORT, TAG, OUT, CELLS, REPS = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4].split(","), int(sys.argv[5])
U = f"http://127.0.0.1:{PORT}"
TEXT = open("/hero/q27/w310/ctx310/mix.txt").read()
KEYS = ["radiance:engine_steps_decode_total", "radiance:engine_step_seconds_decode_total", "radiance:decode_tokens_total", "radiance:draft_tokens_total", "radiance:draft_accepted_total"]


def post(path, body):
    return urllib.request.urlopen(urllib.request.Request(U + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900)


def metrics():
    out = {}
    for line in urllib.request.urlopen(U + "/metrics", timeout=30).read().decode().splitlines():
        name = line.split("{")[0].split(" ")[0]
        if name in KEYS:
            out[name] = out.get(name, 0.0) + float(line.rsplit(None, 1)[-1])
    return out


def ntok(text):
    r = json.load(post("/tokenize", {"model": "nemo", "messages": [{"role": "user", "content": text}]}))
    return r.get("count") or len(r["tokens"])


def prompt(n, seed):
    head = f"[doc {seed:06d}]\n"
    start = (seed * 104729) % (len(TEXT) - 8 * n)
    chars = 4 * n
    for _ in range(5):
        text = head + TEXT[start:start + chars] + "\n\nSummarize the text above in detail, section by section."
        got = ntok(text)
        if abs(got - n) <= 0.005 * n:
            break
        chars = max(64, int(chars * n / got))
    return text


class Stream(threading.Thread):
    def __init__(self, text, gen, go):
        super().__init__()
        self.text, self.gen, self.go = text, gen, go
        self.first = threading.Event()
        self.end = threading.Event()
        self.t_first = self.t_end = None
        self.usage = None

    def run(self):
        body = {"model": "nemo", "messages": [{"role": "user", "content": self.text}], "max_tokens": self.gen, "temperature": 0, "ignore_eos": True,
                "stream": True, "stream_options": {"include_usage": True}}
        try:
            self.go.wait()
            for raw in post("/v1/chat/completions", body):
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                j = json.loads(line[5:])
                self.usage = j.get("usage") or self.usage
                for ch in j.get("choices", []):
                    d = ch.get("delta", {})
                    if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                        self.t_end = time.perf_counter()
                        if self.t_first is None:
                            self.t_first = self.t_end
                            self.first.set()
        finally:
            self.first.set()
            self.end.set()


def boot():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def run(texts, gen):
    go = threading.Event()
    ss = [Stream(t, gen, go) for t in texts]
    for s in ss:
        s.start()
    t0, n0 = time.perf_counter(), boot()
    go.set()
    for s in ss:
        s.first.wait()
    ta, na, ma = time.perf_counter(), boot(), metrics()
    while not any(s.end.is_set() for s in ss):
        time.sleep(0.005)
    tb, nb, mb = time.perf_counter(), boot(), metrics()
    for s in ss:
        s.join()
    run.ns = (n0, na, nb)
    return ss, t0, ta, tb, {k: mb.get(k, 0) - ma.get(k, 0) for k in KEYS}


for cell in CELLS:
    kind, n = cell.split(":")
    n = int(n)
    for rep in range(REPS):
        if kind == "pf":
            texts = [prompt(n, 9000 + n + rep)]
            ss, t0, *_ = run(texts, 2)
            s = ss[0]
            row = {"prompt_tokens": s.usage["prompt_tokens"], "ttft_s": s.t_first - t0, "tok_s": s.usage["prompt_tokens"] / (s.t_first - t0)}
        else:
            texts = [prompt(2048, 100 * n + 10 * rep + i + (50000 if kind == "warm" else 0)) for i in range(n)]
            ss, t0, ta, tb, d = run(texts, 256)
            if kind == "warm":
                continue
            steps, dtok = d[KEYS[0]], d[KEYS[2]]
            total = sum(s.usage["completion_tokens"] for s in ss)
            row = {"window_s": tb - ta, "tok_s_window": dtok / (tb - ta), "tok_s_wall": total / (max(s.t_end for s in ss) - t0),
                   "tok_s_req": sum((s.usage["completion_tokens"] - 1) / (s.t_end - s.t_first) for s in ss) / n,
                   "acc_len": dtok / steps / n if steps else None, "step_ms": 1e3 * d[KEYS[1]] / steps if steps else None,
                   "accept_rate": d[KEYS[4]] / d[KEYS[3]] if d[KEYS[3]] else None, "prompt_tokens": [s.usage["prompt_tokens"] for s in ss],
                   "completion_tokens": total, "ttft_last_s": max(s.t_first for s in ss) - t0}
        row.update(ns=run.ns, steps=d[KEYS[0]] if kind == "dec" else None, tag=TAG, cell=cell, rep=rep, load1=float(open("/proc/loadavg").read().split()[0]), t=time.time())
        with open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(TAG, cell, rep, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k in ("tok_s", "tok_s_window", "tok_s_wall", "acc_len", "step_ms", "window_s")}, flush=True)
