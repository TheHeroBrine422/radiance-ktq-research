#!/usr/bin/env python3
"""sched323.py JOBS.txt [--cards 0,1,2,3] [--forever] -- w323's scheduler (sched316.py with the w323 dirs and `@skipif=PATH` = the job is marked done without running when PATH exists (an OOM-dropped joint pair: its chain is skipped); w316: sched309.py, `@slot=NAME:N` = at most N jobs of that slot at a time; a descendant of w308's sched308.py: box2 cards by the card flock, shared with w306 / w308 / w296 / w305).

JOBS.txt: one job a line, `TAG<TAB>shell command`; blank / # lines skipped; re-read every time a card frees up (append freely; the file order is the priority). A command may carry
`@needs=PATH[,PATH..]` (skipped until every path exists: done markers / outputs), `@slot=NAME` (one job of that slot at a time: W/slot-NAME.lock), `@mem=GB` (this job's peak host RSS) and
start with `@cpu ` (no card lock: assembly / analysis steps).

RAM rules (box2 has no swap; the 12-06 incident: two 40 GB jobs + trainers left 4 GB free):
- a job is never started while MemAvailable < FLOOR (30 GB);
- a job with `@mem=GB` (its peak host RSS) starts only when MemAvailable - (the `@mem` of every job THIS scheduler started in the last RAMP seconds, whose RSS has not reached /proc/meminfo yet) >= max(FLOOR, GB + HEADROOM (15)),
  i.e. at its own peak the box still has >= 15 GB free;
  a job without @mem counts as DEFAULT_GB (6);
- a retry waits for RAM the same way. So big host-RAM jobs (in-trainer reads, the probe loop: ~30-35 GB while building) start one at a time, spaced by RAMP, and never into a box that the
  other labs' trainers have filled.

A GPU job runs with HIP_VISIBLE_DEVICES=N, CARD=N in env323.sh's environment, one job at a time per card: the scheduler itself takes card<N>.lock (non-blocking: a busy card means this worker starts\nno GPU job and the RAM / start decision is made only when the card is really free) and holds it while the job runs, never while idle.
Done = queue/TAG.done (exit 0); a failed job is retried twice (jobs resume from their own state files), then queue/TAG.fail and is not retried until removed. A job another instance runs is skipped
through queue/TAG.lock. Stop politely: touch /data/q27/w323/STOP (no new job starts). Restartable: kill and rerun freely. The scheduler log (W/logs/sched.log) is what the watchdog reads:
`start TAG`, `TAG done Ns`, `TAG attempt k rc=..`, `TAG FAILED`, `SCHED DONE`."""
import argparse, fcntl, os, subprocess, sys, time

W = "/data/q27/w323"
FLOOR, HEADROOM, DEFAULT_GB, RAMP = 30.0, 15.0, 6.0, 240
ap = argparse.ArgumentParser(); ap.add_argument("jobs"); ap.add_argument("--cards", default="0,1,2,3"); ap.add_argument("--forever", action="store_true")
ap.add_argument("--done", default=f"{W}/queue"); ap.add_argument("--locks", default="/data/q27/locks")
a = ap.parse_args(); os.makedirs(a.done, exist_ok=True)


def pending():
    out = []
    for l in open(a.jobs):
        l = l.rstrip("\n")
        if not l.strip() or l.startswith("#") or "\t" not in l: continue
        tag, cmd = l.split("\t", 1)
        if os.path.exists(f"{a.done}/{tag}.done") or os.path.exists(f"{a.done}/{tag}.fail"): continue
        out.append((tag, cmd))
    return out


def mem_available_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"): return int(l.split()[1]) / 2**20
    return 0.0


def tok(cmd, name):
    for t in cmd.split():
        if t.startswith(f"@{name}="): return t[len(name) + 2:]
    return None


def needs_ok(cmd):
    for t in cmd.split():
        if t.startswith("@needs="):
            if not all(os.path.exists(p) for p in t[len("@needs="):].split(",")): return False
    return True


RECENT_FILE = f"{W}/recent-starts.txt"      # "time GB TAG" lines of the big jobs this scheduler started; a line lives RAMP seconds or until its job ends


def _read_recent():
    now = time.time(); keep = []
    try:
        for l in open(RECENT_FILE):
            p = l.split()
            if len(p) == 3 and now - float(p[0]) < RAMP: keep.append(l if l.endswith("\n") else l + "\n")
    except FileNotFoundError: pass
    return keep


def recent_reserve():
    return sum(float(l.split()[1]) for l in _read_recent())


def note_start(gb, tag):
    with open(f"{W}/recent.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX); keep = _read_recent() + [f"{time.time()} {gb} {tag}\n"]
        open(RECENT_FILE, "w").writelines(keep)


def note_end(tag):
    with open(f"{W}/recent.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX); open(RECENT_FILE, "w").writelines(l for l in _read_recent() if l.split()[2] != tag)


def ram_ok(gb, extra_gb=0.0):
    return mem_available_gb() - recent_reserve() - extra_gb >= max(FLOOR, gb + HEADROOM)


SLOTS = f"{W}/train-slots"           # lead 12-09: the trainer slot count (@slot=train), 3 while w308's queue has work, 4 after; the RAM guard lowers it for good
LOWERED = f"{W}/train-slots.lowered"
W308 = "/data/q27/w308"


def train_slots():
    try: return max(1, int(open(SLOTS).read().split()[0]))
    except (OSError, ValueError, IndexError): return 3


def w308_busy():
    """a w308 job is running: any process whose command line names /data/q27/w308/ or /hero/q27/w308/ other than its scheduler, forkserver and resume.sh"""
    tail = open(f"{W308}/logs/sched.log").read()[-400:].strip().splitlines() if os.path.exists(f"{W308}/logs/sched.log") else []
    if tail and "SCHED DONE" in tail[-1]: return False                      # its LAST line only (earlier runs left SCHED DONE lines in the log)
    for pid in os.listdir("/proc"):
        if not pid.isdigit(): continue
        try: c = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except OSError: continue
        if ("/q27/w308/" in c) and not any(x in c for x in ("sched308", "forkserver", "resume.sh")): return True
    return False


def monitor():
    """lead 12-09: trainer slots = 4 while no w308 job runs (none for 15 ticks = 5 min, so a gap between two w308 jobs does not count), 3 as soon as one runs; minus one for good
    per RAM-guard drop (MemAvailable < 20 GB on 3 consecutive 20 s ticks; LOWERED keeps one line per drop), never below 1"""
    low = idle = 0
    while True:
        m = mem_available_gb(); n = train_slots() if os.path.exists(SLOTS) else 0
        drops = len(open(LOWERED).read().splitlines()) if os.path.exists(LOWERED) else 0
        low = low + 1 if m < 20 else 0
        if low >= 3:
            drops += 1; low = 0
            open(LOWERED, "a").write(time.strftime("%F %T") + f" drop {drops}, MemAvailable {m:.0f} GB\n")
            print(time.strftime("%T"), f"RAM GUARD: MemAvailable {m:.0f} GB < 20 on 3 ticks -> one trainer slot fewer for good ({drops} drop(s))", flush=True)
        busy = w308_busy(); idle = 0 if busy else idle + 1
        want = max(1, (4 if idle >= 15 else 3) - drops)
        if want != n:
            open(SLOTS, "w").write(f"{want}\n")
            print(time.strftime("%T"), f"TRAIN SLOTS {n} -> {want} (w308 job running: {busy}, idle ticks {idle}, RAM drops {drops})", flush=True)
        time.sleep(20)


def worker(card):
    if os.path.exists(f"{W}/STOP"): return False
    for tag, cmd in pending():
        sk = tok(cmd, "skipif")
        if sk and all(os.path.exists(x) for x in sk.split(",")):     # w323: the job's reason to exist is gone (e.g. its joint trainer OOMed): marked done, logged SKIPPED
            open(f"{a.done}/{tag}.done", "w").write(f"skipped: {sk}\n"); print(time.strftime("%T"), f"{tag} SKIPPED ({sk})", flush=True); continue
        if not needs_ok(cmd): continue
        cpu = cmd.startswith("@cpu ")
        mem = tok(cmd, "mem"); gb = float(mem) if mem else DEFAULT_GB
        cl = None
        if not cpu:                                                  # a GPU job: this card's lock must be free NOW (taken here, held while the job runs, like `flock`)
            cl = open(f"{a.locks}/card{card}.lock", "a")
            try: fcntl.flock(cl, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError: cl.close(); continue                     # the card is busy: skip GPU jobs, but still look for runnable @cpu jobs further down the file
        lk0 = open(f"{W}/ram.lock", "w")
        fcntl.flock(lk0, fcntl.LOCK_EX)                              # one RAM decision at a time across card workers
        slot = tok(cmd, "slot"); sl = None
        ok = ram_ok(gb)
        if ok and slot:                                              # NAME or NAME:N (N lock files slot-NAME-0 .. N-1: at most N jobs of the slot at once; the lock lives while this worker holds `sl`)
            name, _, n_ = slot.partition(":"); sl = None
            if name == "train": n_ = str(train_slots())
            for k_ in range(int(n_ or 1)):
                f_ = open(f"{W}/slot-{name}-{k_}.lock", "w")
                try: fcntl.flock(f_, fcntl.LOCK_EX | fcntl.LOCK_NB); sl = f_; break
                except OSError: f_.close()
            if sl is None: ok = False
        lk = open(f"{a.done}/{tag}.lock", "w")
        if ok:
            try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError: ok = False
        if ok and os.path.exists(f"{a.done}/{tag}.done"): ok = False
        if not ok:
            lk0.close(); lk.close()
            if cl: cl.close()
            continue
        cmd = " ".join(t for t in cmd.split(" ") if not t.startswith(("@needs=", "@slot=", "@mem=", "@skipif="))).replace("@cpu ", "", 1)
        env = dict(os.environ, CARD=str(card), HIP_VISIBLE_DEVICES=str(card))
        log = f"{W}/logs/{tag}.log"; t0 = time.time()
        print(time.strftime("%T"), f"{'cpu' if cpu else f'card{card}'} start {tag} (@mem {gb:g}, MemAvailable {mem_available_gb():.0f} GB)", flush=True)
        if gb >= 12: note_start(gb, tag)                                   # only big, slowly-ramping jobs reserve RAM for RAMP seconds (a quant job's ~3-5 GB is in MemAvailable within seconds)
        lk0.close()
        for attempt in range(3):
            if attempt > 0:
                while not ram_ok(gb) and not os.path.exists(f"{W}/STOP"): time.sleep(60)
                if os.path.exists(f"{W}/STOP"): break
            body = f"source {W}/env323.sh; export HIP_VISIBLE_DEVICES={card}; {cmd}"
            r = subprocess.run(["bash", "-c", body], stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env)
            if r.returncode == 0: break
            print(time.strftime("%T"), f"{tag} attempt {attempt + 1} rc={r.returncode}", flush=True); time.sleep(20)
        note_end(tag)
        open(f"{a.done}/{tag}.{'done' if r.returncode == 0 else 'fail'}", "w").write(f"{time.time() - t0:.0f}s rc={r.returncode}\n")
        print(time.strftime("%T"), f"{tag} {'done' if r.returncode == 0 else 'FAILED'} {time.time() - t0:.0f}s", flush=True)
        if cl: cl.close()
        return True
    return False


def loop(card):
    while True:
        if not worker(card):
            if os.path.exists(f"{W}/STOP") or (not pending() and not a.forever): break
            time.sleep(20)


if __name__ == "__main__":
    import multiprocessing as mp
    ps = [mp.Process(target=loop, args=(int(c),)) for c in a.cards.split(",")]
    mon = mp.Process(target=monitor, daemon=True); mon.start()
    for p in ps: p.start()
    for p in ps: p.join()
    print("SCHED DONE", flush=True)
