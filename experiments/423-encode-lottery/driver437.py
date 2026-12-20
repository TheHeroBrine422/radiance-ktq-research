#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""driver437.py CARD (w437, INDEX #423, box2) -- one card's worker over /data/q27/w437/queue.txt (re-read every pass, so lines can be appended live).

Line: `ID <TAB> FLAGS <TAB> COMMAND` (FLAGS: comma list of `@cpu` (no card lock), `@needs=ID+ID` (those lines .done first), `@card=N` (only that card's
driver), or `-`); `$CARD` in COMMAND = this driver's card.  A line is claimed by a non-blocking flock on queue/ID.lock (two drivers never run one line),
runs under `flock /data/q27/locks/card<CARD>.lock` unless @cpu (the box2 lock convention; card steps are short: an 8-layer encode slice or one read),
and writes queue/ID.done only when the command exits 0 (the commands check their own outputs); a failure writes queue/ID.fail (retried once after 10 min,
then left).  Reads wait for MemAvailable >= 40 GB.  `touch /data/q27/w437/STOP` stops every driver between lines.  Log: logs/driver-<CARD>.log."""
import fcntl, os, subprocess, sys, time

W = "/data/q27/w437"; QF = f"{W}/queue.txt"; QD = f"{W}/queue"
card = sys.argv[1]


def log(s):
    print(time.strftime("%m-%d %H:%M:%S"), f"[card{card}]", s, flush=True)


def lines():
    out = []
    for ln in open(QF):
        if not ln.strip() or ln.startswith("#"): continue
        p = ln.rstrip("\n").split("\t")
        assert len(p) == 3, f"bad queue line: {ln!r}"
        fl = {} if p[1] == "-" else dict((f.split("=") + [""])[:2] for f in p[1].split(","))
        out.append((p[0], fl, p[2]))
    return out


def memavail_gb():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable"): return int(ln.split()[1]) / 1e6
    return 0


def main():
    os.makedirs(QD, exist_ok=True); empty_logged = False
    while not os.path.exists(f"{W}/STOP"):
        ran = False
        for lid, fl, cmd in lines():
            if os.path.exists(f"{QD}/{lid}.done"): continue
            if "@card" in fl and fl["@card"] != card: continue
            if "@needs" in fl and not all(os.path.exists(f"{QD}/{n}.done") for n in fl["@needs"].split("+")): continue
            fp = f"{QD}/{lid}.fail"
            if os.path.exists(fp):
                n = len(open(fp).read().splitlines())
                if n >= 2 or time.time() - os.path.getmtime(fp) < 600: continue
            lk = open(f"{QD}/{lid}.lock", "a")
            try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError: lk.close(); continue
            if os.path.exists(f"{QD}/{lid}.done"): lk.close(); continue
            if "read437" in cmd and memavail_gb() < 40: log(f"{lid}: MemAvailable {memavail_gb():.0f} GB < 40, waiting"); lk.close(); continue
            c = cmd.replace("$CARD", card)
            full = c if "@cpu" in fl else f"flock /data/q27/locks/card{card}.lock bash -c {sh(c)}"
            log(f"start {lid}: {c}"); t = time.time()
            rc = subprocess.run(["bash", "-c", full], stdout=open(f"{W}/logs/{lid}.log", "a"), stderr=subprocess.STDOUT).returncode
            if rc == 0: open(f"{QD}/{lid}.done", "w").write(f"{time.time() - t:.0f}s card{card}\n"); log(f"done {lid} {time.time() - t:.0f}s")
            else: open(fp, "a").write(f"rc {rc} card{card} {time.strftime('%m-%d %H:%M:%S')}\n"); log(f"FAILED {lid} rc {rc} ({time.time() - t:.0f}s)")
            lk.close(); ran = True; empty_logged = False
            break
        if not ran:
            if not empty_logged: log("nothing runnable (queue empty or waiting on needs)"); empty_logged = True
            time.sleep(60)
    log("STOP file: exiting")


def sh(s):
    return "'" + s.replace("'", "'\"'\"'") + "'"


if __name__ == "__main__":
    main()
