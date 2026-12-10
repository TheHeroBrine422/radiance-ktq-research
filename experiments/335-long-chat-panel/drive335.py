#!/usr/bin/env python3
"""drive335.py CARD TAG... (box2) -- w335: run queue.txt jobs of w323's scheduler by hand on a free card while the scheduler's worker for it is parked (12-10: a @cpu golden job of another lab blocked the card-3 worker, w338's pair held cards 0 + 2).
Same body as sched323 (env323.sh, HIP_VISIBLE_DEVICES / CARD), same markers: holds queue/TAG.lock (flock) during the job so the scheduler skips it, writes queue/TAG.done only on rc 0. Holds card<N>.lock for the whole run (blocking). Needs of each tag are waited for (poll 20 s)."""
import fcntl, os, subprocess, sys, time
card = sys.argv[1]; tags = sys.argv[2:]; W = "/data/q27/w323"; QD = f"{W}/queue"
lines = {l.split("\t")[0]: l.split("\t", 1)[1] for l in open(f"{W}/queue.txt") if "\t" in l and l.split("\t")[0] in tags}
cl = open(f"/data/q27/locks/card{card}.lock", "a"); fcntl.flock(cl, fcntl.LOCK_EX); print(time.strftime("%T"), f"card {card} lock held", flush=True)
for tag in tags:
    cmd = lines[tag]
    if os.path.exists(f"{QD}/{tag}.done"): print(tag, "done already", flush=True); continue
    needs = [p for t in cmd.split() if t.startswith("@needs=") for p in t[7:].split(",")]
    while not all(os.path.exists(p) for p in needs): time.sleep(20)
    lk = open(f"{QD}/{tag}.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
    cmd = " ".join(t for t in cmd.split(" ") if not t.startswith(("@needs=", "@slot=", "@mem=", "@skipif="))).replace("@cpu ", "", 1)
    t0 = time.time(); print(time.strftime("%T"), "start", tag, flush=True)
    r = subprocess.run(["bash", "-c", f"source {W}/env323.sh; export HIP_VISIBLE_DEVICES={card}; export CARD={card}; {cmd}"], stdout=open(f"{W}/logs/{tag}.log", "a"), stderr=subprocess.STDOUT)
    print(time.strftime("%T"), tag, "rc", r.returncode, f"{time.time() - t0:.0f}s", flush=True)
    if r.returncode: sys.exit(r.returncode)
    open(f"{QD}/{tag}.done", "w").write(f"{time.time() - t0:.0f}s rc=0 (drive335 card {card})\n"); lk.close()
