"""rc490.py: w484's real-tensor test (rc484.py, LDLQ on 12 tensors of the 27B, error on the held-out Hessian) for any program of this search. colo only.
  rc490.py K1,K2 NPROC OUTDIR SPECFILE   lines: "K <tab> name <tab> program" or "K <tab> w484 spec"  (source /data/work/w278/env.sh; S2_TB=1; run in a copy of w484's folder)"""
import sys, os, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import numpy as np, ev
_t = ev.table
def table(spec, L=16): return np.fromfile(spec[4:], np.float32).astype(float) if spec.startswith("f32:") else _t(spec, L)
ev.table = table
import rc484
if sys.argv[1] == "job": K = float(sys.argv[4]); K = int(K) if K == int(K) else K; rc484.job(int(sys.argv[2]), sys.argv[3], K, sys.argv[5], [l.split()[1] for l in open(sys.argv[6]) if float(l.split()[0]) == K])
else:
    KS, NP, OUT, SP = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True); S = []; from concurrent.futures import ThreadPoolExecutor
    for i, l in enumerate(open(SP)):
        c = l.rstrip("\n").split("\t")
        if len(c) > 2: f = f"{OUT}/t{i}.f32"; subprocess.run(["/data/work/w490/search/isearch_climb", "dump", "out=" + f], input=c[-2] + "\t" + c[-1] + "\n", text=True, check=True); v = np.fromfile(f, np.float32); assert v.std() > 0; (v - v.mean()).astype(np.float32).tofile(f); S.append((c[0], "f32:" + os.path.abspath(f))); print(S[-1][1], l.strip(), flush=True)
        else: S.append((c[0], c[1]))
    open(OUT + "/specs", "w").write("".join(f"{k} {s}\n" for k, s in S))
    def one(a): subprocess.run([sys.executable, __file__, "job", str(a[0]), a[1], a[2], OUT, OUT + "/specs"], stdout=subprocess.DEVNULL, stderr=open(OUT + "/err", "a"))
    with ThreadPoolExecutor(int(NP)) as ex: list(ex.map(one, [(l, t, K) for K in KS.split(",") for l, t in rc484.T[:12]]))
    subprocess.run([sys.executable, "rc484.py", "report", OUT]); print("RC DONE")
