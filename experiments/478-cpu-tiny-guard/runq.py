# SPDX-License-Identifier: GPL-3.0-or-later
"""runq.py ROOT QUEUE NWORKERS: run `MODEL ARM K SEED` lines of QUEUE as single-core guard.py jobs, NWORKERS at a time.
Restartable: a job whose result exists is skipped. The queue file is re-read between jobs (edit it to add or reorder).
ROOT/STOP ends it after the running jobs."""
import sys, os, subprocess, time
root, q, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
here = os.path.dirname(os.path.abspath(__file__))
env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_WAIT_POLICY": "passive"}
running, failed = {}, set()
def done(j): return os.path.exists(f"{root}/res/{j[0]}/{j[1].replace(':', '-')}-k{j[2]}-s{j[3]}.json")
while True:
    jobs = [tuple(l.split()) for l in open(q) if l.strip() and not l.startswith("#")]
    for j, p in list(running.items()):
        if p.poll() is not None:
            del running[j]
            if p.returncode: failed.add(j); print("FAILED", *j, flush=True)
    if not os.path.exists(root + "/STOP"):
        for j in jobs:
            if len(running) >= int(open(root + "/NW").read()) if os.path.exists(root + "/NW") else len(running) >= nw: break
            if j in running or j in failed or done(j): continue
            os.makedirs(root + "/logs/jobs", exist_ok=True)
            log = open(f"{root}/logs/jobs/{'-'.join(j).replace(':', '-')}.log", "w")
            running[j] = subprocess.Popen(["nice", sys.executable, f"{here}/guard.py", "job", root, *j], env=env, stdout=log, stderr=subprocess.STDOUT)
    if not running:
        left = [j for j in jobs if not done(j) and j not in failed]
        if not left or os.path.exists(root + "/STOP"): break
    time.sleep(5)
print(f"QUEUE END: {sum(done(j) for j in jobs)}/{len(jobs)} done, {len(failed)} failed", flush=True)
