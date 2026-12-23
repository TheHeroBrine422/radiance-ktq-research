"""rc490r.py: real 27B tensors through LDLQ (w278's step 2, as rc484.py) with long windows and rings: every batch of 8 tiles (one 128-row block) is one ring, exact search. colo only.
  rc490r.py run K1,K2 NPROC OUTDIR SPECFILE [ntensors]   lines: "K<tab>name<tab>L<tab>program" (V = 2 when the program has a ';'); mad L16 with one-tile rings is always the first arm
  rc490r.py report OUTDIR
The scale of mad L16 is searched on the tensor (w278's search); every other arm takes it times the ratio of the i.i.d. best scales (file iid.json: K|name -> scale), so no arm is tuned on the tensor more than another."""
import sys, os, json, subprocess, ctypes; import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); Tn = None
P = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t)); PAT = {1.5: "1,2", 2.0: "2", 2.5: "2,3", 3.0: "3", 4.0: "4"}
def job(layer, tensor, K, out):
    f = f"{out}/{layer}-{tensor}-K{K:g}.jsonl"
    if os.path.exists(f): return
    root = os.environ["W278_ROOT"]; sys.path[:0] = [os.path.join(root, "experiments", "278-code-ledger", "step2")]; import step2 as S2
    lib = ctypes.CDLL(HERE + "/ringlib.so"); arms = [a for a in json.load(open(out + "/arms.json")) if a["K"] == K]; names = [f"a{i}" for i in range(len(arms))]; tabs = {}
    def encoder(arm, Kx):
        a = arms[int(arm[1:])]
        if arm not in tabs: tabs[arm] = np.fromfile(a["tab"], np.float32)
        t0 = tabs[arm]; V = a["V"]; pat = (PAT[K] if V == 1 else str(int(round(2 * K)))).encode()
        def enc(t): t = np.ascontiguousarray(t, np.float32); o = np.empty_like(t); lib.ring_enc(P(t, ctypes.c_float), P(o, ctypes.c_float), len(t), P(t0, ctypes.c_float), V, a["L"], pat, a["ring"]); return o
        return enc
    done = {}; ss = S2.search_scale
    S2.encoder = encoder; cur = {"i": -1}
    def scale(T, enc, Kx, c0, ntile=160):
        cur["i"] += 1; a = arms[cur["i"]]
        if cur["i"] == 0: s, x = ss(T, enc, Kx, c0, ntile); done["s"] = s; return s, x
        return done["s"] * arms[0]["iid"] / a["iid"], {"inherited": 1}
    S2.search_scale = scale; S2.C0 = {(n, float(K)): a["iid"] for n, a in zip(names, arms)}; os.environ["S2_ARMS"] = ",".join(names); sys.argv = ["step2.py", str(layer), tensor, "0", f"{K:g}", f + ".tmp"]; S2.main()
    with open(f + ".part", "w") as g: [g.write(json.dumps({**{k: v for k, v in json.loads(l).items() if k not in ("search", "blocks")}, "spec": arms[int(json.loads(l)["arm"][1:])]["name"]}) + "\n") for l in open(f + ".tmp")]
    os.replace(f + ".part", f); os.remove(f + ".tmp")
def report(out):
    import glob; from math import log; R = {}
    for f in glob.glob(out + "/*.jsonl"):
        L = [json.loads(l) for l in open(f)]; D = {o["spec"]: o["rel"]["B"] for o in L}
        for s, v in D.items():
            for b in ("mad16", "mad20"):
                if b in D and s != b: R.setdefault((L[0]["bits"], s, b), []).append(v / D[b])
    for (K, s, b), v in sorted(R.items()): x = -np.log(v) / log(4); rs = np.random.RandomState(0); bs = [x[rs.randint(0, len(x), len(x))].mean() for _ in range(4000)]; print(f"K{K:g} {s:12s} over {b} n {len(x)} {x.mean():+.4f} [{np.quantile(bs,.025):+.4f}, {np.quantile(bs,.975):+.4f}] better {int((x>0).sum())}/{len(x)} err {100*(np.exp(np.mean(np.log(v)))-1):+.2f}%")
if __name__ == "__main__":
    if sys.argv[1] == "job": job(int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[5])
    elif sys.argv[1] == "report": report(sys.argv[2])
    else:
        import rc484; from concurrent.futures import ThreadPoolExecutor; KS = [float(k) for k in sys.argv[2].split(",")]; out = os.path.abspath(sys.argv[4]); os.makedirs(out, exist_ok=True); n = int(sys.argv[6]) if len(sys.argv) > 6 else 12; iid = json.load(open(HERE + "/iid.json")); A = []
        L = [l.rstrip("\n").split("\t") for l in open(sys.argv[5]) if l.strip()]; u = np.arange(65536, dtype=np.uint64); h = (u * 0xD0474B + 0x2545F491) & 0x3F3F3F3F; m = sum((h >> np.uint64(8 * j)) & np.uint64(255) for j in range(4)).astype(float); m = ((m - m.mean()) / m.std()).astype(np.float32); m.tofile(out + "/mad16.f32")
        for K in KS:
            A.append(dict(K=K, name="mad16", L=16, V=1, ring=1, tab=out + "/mad16.f32", iid=iid[f"{K:g}|mad16"]))
            for i, (k, name, l, p) in enumerate(L):
                if float(k) != K: continue
                f = f"{out}/{name}-K{K:g}.f32"; V = 2 if ";" in p else 1; subprocess.run(["/data/work/w490/search/isearch_x", "xdump", "L=" + l, "out=" + f], input=p + "\n", text=True, check=True); v = np.fromfile(f, np.float32); assert len(v) == V << int(l) and v.std() > 0; v = v.reshape(V, -1); v = (v - v.mean(1, keepdims=True)); v = v / v.std(); v.astype(np.float32).tofile(f)
                A.append(dict(K=K, name=name, L=int(l), V=V, ring=8, tab=f, iid=iid[f"{K:g}|{name}"]))
        json.dump(A, open(out + "/arms.json", "w"))
        def one(a): subprocess.run([sys.executable, __file__, "job", str(a[0]), a[1], str(a[2]), out], stdout=subprocess.DEVNULL, stderr=open(out + "/err", "a"))
        with ThreadPoolExecutor(int(sys.argv[3])) as ex: list(ex.map(one, sorted([(l, t, K) for l, t in rc484.T[:n] for K in KS], key=lambda a: "ffn" not in a[1])))
        report(out); print("RCRDONE")
