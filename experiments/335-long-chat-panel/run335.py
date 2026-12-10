#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""run335.py POOL... (box2) -- w335: record the bf16 goldens (TP2, bf16 KV, top-512) of the fresh pools with w232's chain (chain232.py: chunks, merge, genmask181, check232), same recipe as w252's run252.py.
  Pair of cards (W335_PAIR, default 0,1): both card locks by BLOCKING flock in ascending order, then the ram lock (shared), lock order card -> ram; held for all the pools in a row; chain232 gets a private dummy lock dir and
  W232_TP4=0. Never starts a pool while MemAvailable < 30 GB. Pool docs: /data/q27/w335/<POOL>/docs (from select335.py); golden: /data/q27/pools335/<POOL>/golden (+ corpus.jsonl, gen.u8, docs/).
  Restartable (chain232 skips recorded chunks / the finished golden). Stop between pools: touch /data/q27/w335/STOP-rec."""
import fcntl, os, signal, subprocess, sys, time

Q = "/data/q27"; W = Q + "/w335"; LOCKS = Q + "/locks"; OUT = Q + "/pools335"
CODE = Q + "/w314/code/experiments/221-v31-finals-goldens"; PY = Q + "/venv/bin/python"
PAIR = tuple(int(x) for x in (open(W + "/PAIR").read().strip() if os.path.exists(W + "/PAIR") else os.environ.get("W335_PAIR", "0,1")).split(","))     # W/PAIR overrides (12-10: card 1 is held for ~10 h by w326's pass1)


def log(s):
    with open(f"{W}/run335.log", "a") as f: f.write(f"{time.strftime('%m-%d %H:%M:%S')} UTC {s}\n")


def mem_avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 2 ** 20


def take_pair():
    """see w252's run252.py: a card the queue releases between two jobs goes to the waiter already queued in the kernel; the first card is held idle while the second is awaited"""
    def alarm(sig, frm): raise TimeoutError
    signal.signal(signal.SIGALRM, alarm)
    def lock(fd, mode, what):
        t0 = time.time(); said = False
        while True:
            if os.path.exists(f"{W}/STOP-rec"): sys.exit(0)
            signal.alarm(30)
            try: fcntl.flock(fd, mode); signal.alarm(0); return
            except TimeoutError:
                if not said and time.time() - t0 > 120: log(f"waiting for {what}"); said = True
    fds = []
    for c in PAIR:
        fd = os.open(f"{LOCKS}/card{c}.lock", os.O_RDWR | os.O_CREAT); lock(fd, fcntl.LOCK_EX, f"card {c}"); fds.append(fd); log(f"card {c} lock held")
    fr = os.open(f"{LOCKS}/ram.lock", os.O_RDWR | os.O_CREAT); lock(fr, fcntl.LOCK_SH, "ram"); fds.append(fr)
    return fds


def main():
    tags = sys.argv[1:]
    os.makedirs(f"{W}/locks-dummy", exist_ok=True)
    fds = take_pair(); log(f"holding cards {PAIR} for {tags}")
    try:
        for tag in tags:
            od = f"{OUT}/{tag}"; final = f"{od}/golden"
            if os.path.exists(f"{final}/.done"): log(f"{tag}: golden exists"); continue
            if os.path.exists(f"{W}/STOP-rec"): break
            while mem_avail_gb() < 30:
                log(f"{tag}: MemAvailable {mem_avail_gb():.0f} GB < 30: waiting"); time.sleep(120)
            r = f"{W}/{tag}"; os.makedirs(f"{r}/logs", exist_ok=True); os.makedirs(od, exist_ok=True)
            env = dict(os.environ, W232_ROOT=r, W232_CODE=CODE, W232_FINAL=final, W232_CORPUS_OUT=f"{od}/corpus.jsonl", W232_MASK_OUT=f"{od}/gen.u8", W232_POLL="1",
                       W232_LOCKS=f"{W}/locks-dummy", W232_CARDS_A=",".join(map(str, PAIR)), W232_TP4="0", W232_BLOCKING="0", W232_MIN_GB="120", TZ="America/Chicago")
            log(f"{tag}: chain start")
            with open(f"{r}/logs/chain.out", "a") as f:
                rc = subprocess.run([PY, "-I", f"{CODE}/chain232.py"], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env).returncode
            log(f"{tag}: chain rc {rc}")
            if rc: sys.exit(rc)
    finally:
        for f in fds: os.close(f)
        log("locks released")


if __name__ == "__main__": main()
