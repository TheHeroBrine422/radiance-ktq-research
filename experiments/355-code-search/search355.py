#!/usr/bin/env python3
"""search355.py (w355, INDEX #343) -- the search driver: stage A over every op-sequence structure, a calibrated filter, stage B0
screens, local (evolutionary) search, B1 (all rates, scale search), B2 finals (fresh tiles, per-tile D) and L20 / L24 arms.

    python3 search355.py run  --root DIR [--par 30] [--until PHASE] [--cfg cfg.json]
    python3 search355.py plan --root DIR            (print the phases and their job counts; runs nothing)

Restartable: every job writes its output .part -> rename (cs355 does it) and is skipped when the output exists; the random
parts are seeded from the job name, so a rerun plans the same jobs. Phases (each reads the previous ones' files):
  AM    exhaustive sweep of the byte-sum mask grid (structures v1-bs-x-x-x / v2-bs-x-x-x, 594k / 734k masks)  -> A/AM.*.tsv
  REF   references on the B0 / B1 tile sets (mad, i8c, gf2)                                       -> B0/ref.*, B1/ref.*
  CALM  calibration rows from AM -> B0; FITM: the predictor on them; PRIOR: the best n_prior masks a V (lists/masks_v*.txt)
  A     stage A: every other structure (cs355 structs cap=CAP), n_A candidates each (byte-sum masks from the prior
        with probability pmask)                                                                    -> A/<sid>.<c>.tsv
  CAL   calibration: n_cal random stage-A rows per structure -> B0                                 -> B0/cal.*.jsonl
  FIT   predictor of B0 dK from stage-A metrics (ridge, fitted on half the calibration rows, judged on the other half)
  B0    the top rows by predicted dK (+ a random control share) -> B0                              -> B0/main.*.jsonl
  LS    local search: G generations; elites (best mean B0 dK over the B0 rates) -> one-move mutants -> B0  -> LS/g<i>.*
  B1    top N1 by B0 + the best of every structure / VALU class -> every rate, 512 other selection tiles, 5 scales  -> B1/*.jsonl
  B1E   optima on a scale-grid edge: 3 more points beyond the edge (rerunning the driver extends again)
  B2    finalists by B1 (Pareto in (K_eff, VALU) per rate + top per rate) -> seed 777, 4096 tiles, the B1 scale, per-tile D
  LX    the top finalists + refs at L20 (exact) and L24 (beam) on seed-777 tiles                  -> LX/*.jsonl
Tiles: B0 = seed 555 tiles 0..63, B1 = seed 555 tiles 1000..1511 (the selection sets), B2 / LX = seed 777 (fresh; w277's final
stream, so mad / i8c / gf2 reproduce w277's per-tile D). Selection never sees seed 777.

w359 (INDEX #347) -- run2 (`--cfg run2.json`, cfg "family": "run2"): V = 2 / 4 multi-weight codes at hand-count VALU <= 5.0 a weight
(cs355 structs family=run2), W terminal words, and the LUT terminal (lead 12-13). Differences from run1:
  AM / CALM / FITM: off (run1 swept V = 2's one-word masks; PRIOR copies run1's best V = 2 masks from cfg "mask_prior")
  A     feat=2 rows (Monte-Carlo V-dim successor / merge errors, distinct-successor fractions, LDS reads) and the VALU cap
  CAL / B0 / B0V / LS: every structure except the LUT ones (their values are fitted, not programmed)
  LF    LUT terminal: the n_LF best index maps a V by their stage-A score (stand-in random table) + a random control share ->
        cs355 lutfit (Lloyd on seed 555 tiles LF_first.., never a selection / final tile) at every rate of LF_K -> B1 at that
        rate only (a table is fitted per rate) -> they compete in B1E / B2 like the programs (LX: programs only)
Tiles as run1 (the fit tiles of LF are seed 555 from 200000: disjoint from B0 / B1 and from seed 777).
"""
import argparse, json, math, os, random, subprocess, sys, time, hashlib, glob
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAD = "v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f"
CFG = {
    "cap": 4, "n_A": 3000, "A_chunk": 1500, "AM_chunk": 20000, "n_calm": [1000, 500], "n_prior": 256, "pmask": 0.7,
    "n_cal": 20, "n_B0": 20000, "n_B0V_per_valu": 1000, "n_B0V_per_struct": 20, "LS_strat": True, "control_share": 0.1, "B0_K": [2, 4], "B0_nt": 64, "B0_rel": [0.9, 1.0, 1.1], "B0_shard": 20,
    "LS_gens": 3, "LS_elites": 200, "LS_children": 10,
    "N1": 300, "B1_K": [2, 2.5, 3, 3.5, 4, 5], "B1_nt": 512, "B1_first": 1000, "B1_rel": [0.9, 0.95, 1.0, 1.05, 1.1], "B1_shard": 2,
    "N2_top": 12, "B2_K": [2, 2.5, 3, 3.5, 4, 5], "B2_nt": 4096, "B2_chunk": 1024,
    "NX": 8, "LX_K": [2, 2.5, 3, 4], "L20_nt": 512, "L24_nt": 128, "L24_B": 65536, "LX_scale_nt": 128,
    # references: spec per L (None = not available); tables from w277 (/data/work/w277/cb), K-specific ones as {K: spec}
    "refs": {
        "mad": {"16": MAD, "20": MAD, "24": MAD},
        "i8c": {"16": "ref=tab:/data/work/w277/cb/i8c_L16.i8", "20": "ref=tab:/data/work/w277/cb/i8c_L20.i8", "24": "ref=tab:/data/work/w277/cb/i8c_L24.i8"},
        "gf2": {"16": "ref=tab:/data/work/w277/cb/gf2_L16.i16"},
    },
}


def log(root, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(root, "search355.log"), "a") as f: f.write(line + "\n")


def seed_of(name):
    return int(hashlib.sha256(name.encode()).hexdigest()[:12], 16)


def mem_ok(min_gb=30):
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable"): return int(l.split()[1]) / 1048576 >= min_gb
    except OSError: pass
    return True


class Runner:
    def __init__(self, root, par, cs, min_gb=30):
        self.root, self.par, self.cs, self.min_gb = root, par, cs, min_gb

    def run(self, jobs, what):
        """jobs: list of (output_path, argv). Skips done ones; runs the rest `par` at a time."""
        todo = [(o, a) for o, a in jobs if not os.path.exists(o)]
        log(self.root, f"{what}: {len(jobs)} jobs, {len(todo)} to run")
        if not todo: return
        env = dict(os.environ, OMP_NUM_THREADS="1", OMP_WAIT_POLICY="passive")
        errf = open(os.path.join(self.root, "jobs.err"), "a")
        t0 = time.time(); done = [0]

        def one(job):
            o, a = job
            while not mem_ok(self.min_gb): time.sleep(20)
            r = subprocess.run([self.cs] + a, env=env, stdout=subprocess.DEVNULL, stderr=errf)
            done[0] += 1
            if r.returncode: log(self.root, f"  job failed ({r.returncode}): {' '.join(a)[:300]}")
            if done[0] % max(1, len(todo) // 20) == 0: log(self.root, f"  {what}: {done[0]}/{len(todo)} ({time.time() - t0:.0f} s)")
        with ThreadPoolExecutor(self.par) as ex: list(ex.map(one, todo))
        log(self.root, f"{what}: done in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- reading results
A_COLS = None


def read_tsv(path):
    global A_COLS
    rows = []
    with open(path) as f:
        hdr = f.readline().rstrip("\n").split("\t"); A_COLS = hdr
        for l in f:
            v = l.rstrip("\n").split("\t")
            if len(v) == len(hdr): rows.append(dict(zip(hdr, v)))
    return rows


def iter_tsv(paths):
    """rows of many stage-A TSVs, one dict at a time (2.4 M rows do not fit comfortably as dicts)"""
    for path in paths:
        with open(path) as f:
            hdr = f.readline().rstrip("\n").split("\t")
            for l in f:
                v = l.rstrip("\n").split("\t")
                if len(v) == len(hdr): yield dict(zip(hdr, v))


def read_jsonl(path):
    out = []
    if not os.path.exists(path): return out
    for l in open(path):
        try: out.append(json.loads(l))
        except json.JSONDecodeError: pass
    return out


def best_keff(rec):
    """max of the parabola in log(scale) through the best point and its two neighbours -> (keff_max, scale_at_max, on_edge);
    on_edge = the best point is the grid's first or last (the optimum may lie outside: phase B1E extends the grid)"""
    res = sorted(rec.get("res", []), key=lambda r: r["scale"])
    if not res: return None
    s = np.array([r["scale"] for r in res]); k = np.array([r["keff"] for r in res]); i = int(np.argmax(k))
    edge = len(res) > 1 and (i == 0 or i == len(res) - 1)
    if len(res) < 3 or edge: return float(k[i]), float(s[i]), edge
    x = np.log(s[i - 1:i + 2]); c = np.polyfit(x, k[i - 1:i + 2], 2)
    if c[0] >= 0: return float(k[i]), float(s[i]), False
    xm = min(max(-c[1] / (2 * c[0]), x[0]), x[2])
    return float(max(np.polyval(c, xm), k[i])), float(math.exp(xm)), False


FEATS = ["kurt", "reach", "w2", "nlev", "s1_2", "s1_3", "s1_4", "s1_5", "p1_2", "p1_3", "p1_4", "p1_5", "rho_2", "rho_3", "rho_4", "rho_5"]


FEATS2 = ["nd_2", "nd_3", "nd_4", "nd_5"]


def featvec(r, feat2=False):
    v = []
    for f in FEATS + (FEATS2 if feat2 else []):
        x = float(r.get(f, "nan"))
        if f.startswith("rho"): x = abs(x)
        if f == "nlev": x = x / 255.0
        v.append(0.0 if math.isnan(x) else x)
    v += [float(r["V"] == "2") if "V" in r else float(r["spec"].startswith("v=2"))]
    if feat2: v += [float(r["spec"].startswith("v=4")), float(r.get("valu", 0)), words_of(r["spec"])]
    return v


# ---------------------------------------------------------------- the driver
class Search:
    def __init__(self, root, par, cfg, min_gb=30):
        self.root, self.cfg = root, cfg
        for d in ("A", "B0", "LS", "B1", "B2", "LX", "lists", "LUT"): os.makedirs(os.path.join(root, d), exist_ok=True)
        self.run2 = cfg.get("family", "run1") == "run2"; self.L = int(cfg.get("L", 16))
        self.cs = os.path.join(root, "cs355")
        self.R = Runner(root, par, self.cs, min_gb)

    def p(self, *a): return os.path.join(self.root, *a)

    def write_list(self, name, specs):
        path = self.p("lists", name)
        if not os.path.exists(path):
            with open(path + ".part", "w") as f: f.write("".join(s + "\n" for s in specs))
            os.replace(path + ".part", path)
        return path

    # -- A
    def structures(self):
        c = self.cfg
        if self.run2:
            a = [self.cs, "structs", "family=run2", f"valu={c['valu_max']}", f"opcap={c['opcap']}", f"opcap4={c['opcap4']}", f"opcap_lut={c['opcap_lut']}",
                 f"v2={int(c['v2'])}", f"v4={int(c['v4'])}"]
        else: a = [self.cs, "structs", f"cap={c['cap']}"]
        out = subprocess.run(a, capture_output=True, text=True, check=True).stdout
        return [(l.split("\t")[0], int(l.split("\t")[1]), float(l.split("\t")[2])) for l in out.splitlines() if l.strip()]

    @property
    def AM_STRUCTS(self): return tuple(self.cfg.get("AM_structs", ("v1-bs-x-x-x", "v2-bs-x-x-x")))

    def phase_AM(self):
        """exhaustive sweep of the byte-sum mask grid (the no-op structures), constants random"""
        jobs = []
        for sid, extra, gsize in self.structures():
            if sid not in self.AM_STRUCTS: continue
            n, ch = int(gsize), self.cfg["AM_chunk"]
            if self.cfg.get("AM_max"): n = min(n, self.cfg["AM_max"])   # tests only: a prefix of the grid
            for c in range(0, n, ch):
                o = self.p("A", f"AM.{sid}.{c // ch}.tsv")
                jobs.append((o, ["stageA", f"struct={sid}", f"n={min(ch, n - c)}", f"seed={seed_of(o)}", "sweep=1", f"sweep_first={c}", f"out={o}"]))
        self.R.run(jobs, "AM (exhaustive mask sweep)")

    def phase_CALM(self):
        if not self.AM_STRUCTS: log(self.root, "CALM: no AM structures (skipped)"); return
        rng = random.Random(4321); cal = []
        for V, n in zip(("v=1", "v=2"), self.cfg["n_calm"]):
            pool = [r["spec"] for r in iter_tsv(sorted(glob.glob(self.p("A", "AM.*.tsv")))) if r["spec"].startswith(V)]
            cal += rng.sample(pool, min(n, len(pool)))
        c = self.cfg
        self.R.run(self.keff_jobs("calm", cal, c["B0_K"], self.L, c["B0_nt"], 0, 555, rel=c["B0_rel"], shard=c["B0_shard"]), "CALM")

    def phase_PRIOR(self):
        if self.cfg.get("mask_prior"):   # w359 run2: the best masks of an earlier run (run1's V = 2 list)
            for V, path in self.cfg["mask_prior"].items():
                if os.path.exists(path): self.write_list(f"masks_v{V}.txt", [l.strip() for l in open(path) if l.strip()])
            log(self.root, f"PRIOR: copied {self.cfg['mask_prior']}"); return
        model = json.load(open(self.p("predictor.json")))
        for V in ("1", "2"):
            sc = {}
            for r in iter_tsv(sorted(glob.glob(self.p("A", "AM.*.tsv")))):
                if r["spec"].startswith("v=" + V):
                    m = [x for x in r["spec"].split(";") if x.startswith("M=")][0][2:]; v = self.predict(model, r)
                    if v > sc.get(m, -1e9): sc[m] = v
            top = sorted(sc, key=lambda m: -sc[m])[:self.cfg["n_prior"]]
            self.write_list(f"masks_v{V}.txt", top)
        log(self.root, f"PRIOR: {self.cfg['n_prior']} masks a V (lists/masks_v1.txt, masks_v2.txt)")

    def phase_A(self):
        jobs = []; c = self.cfg
        for sid, extra, gsize in self.structures():
            if sid in self.AM_STRUCTS: continue
            n, ch = c["n_A"], c["A_chunk"]
            if self.run2 and "-lut-" in sid: n = c.get("n_A_lut", n)
            elif self.run2 and sid.startswith("v4"): n = c.get("n_A_v4", n)
            elif self.run2 and sid.startswith("v2w"): n = c.get("n_A_v2w2", n)
            sweep = gsize <= n
            for ci in range(0, n, ch):
                o = self.p("A", f"{sid}.{ci // ch}.tsv")
                a = ["stageA", f"struct={sid}", f"n={min(ch, n - ci)}", f"seed={seed_of(o)}", f"out={o}"]
                if sweep: a += ["sweep=1", f"sweep_first={ci}"]
                mp = self.p('lists', 'masks_v' + sid[1] + '.txt')
                if sid.split("-")[1] == "bs" and "w" not in sid.split("-")[0] and os.path.exists(mp): a += [f"masks={mp}", f"pmask={c['pmask']}"]
                if self.run2: a += [f"feat={c.get('feat', 2)}", f"valu_max={c['valu_max']}", f"L={self.L}"]
                jobs.append((o, a))
        self.R.run(jobs, "A")

    def A_files(self, am=True):
        return [f for f in sorted(glob.glob(self.p("A", "*.tsv"))) if am or not os.path.basename(f).startswith("AM.")]

    # -- B jobs
    def keff_jobs(self, tag, specs, Ks, L, nt, first, seed, rel=None, scales=None, shard=20, dtile=False, enc="exact", B=None, sub="B0"):
        jobs = []
        for K in Ks:
            for i in range(0, len(specs), shard):
                part = specs[i:i + shard]
                lst = self.write_list(f"{sub}.{tag}.K{K}.L{L}.{i // shard}.txt", part)
                o = self.p(sub, f"{tag}.K{K}.L{L}.{i // shard}")
                a = ["keff", f"codes={lst}", f"K={K}", f"L={L}", f"nt={nt}", f"first={first}", f"seed={seed}", f"out={o}"]
                if scales is not None: a.append("scales=" + ",".join(f"{s:.5f}" for s in scales))
                else: a.append("rel=" + ",".join(str(r) for r in rel))
                if dtile: a.append("dtile=1")
                if enc == "beam": a += ["enc=beam", f"B={B}"]
                jobs.append((o + ".jsonl", a))
        return jobs

    def b0_results(self, pattern):
        """{(spec, K): keff_best} over B0 files matching pattern"""
        out = {}
        for f in glob.glob(self.p("B0", pattern + ".jsonl")) + glob.glob(self.p("LS", pattern + ".jsonl")):
            for r in read_jsonl(f):
                if "res" not in r: continue
                b = best_keff(r)
                if b: out[(r["code"], float(r["K"]))] = b[0]
        return out

    def ref_specs(self, L):
        return [(name, d[str(L)]) for name, d in self.cfg["refs"].items() if str(L) in d]

    def phase_REF(self):
        c = self.cfg; refs16 = [s for _, s in self.ref_specs(self.L)]
        jobs = self.keff_jobs("ref", refs16, c["B0_K"], self.L, c["B0_nt"], 0, 555, rel=c["B0_rel"], shard=50, sub="B0")
        jobs += self.keff_jobs("ref", refs16, c["B1_K"], self.L, c["B1_nt"], c["B1_first"], 555, rel=c["B1_rel"], shard=1, sub="B1")
        self.R.run(jobs, "REF (B0 / B1 tile sets)")

    def mad_b0(self):
        m = self.b0_results("ref.*")
        return {float(K): m[(MAD, float(K))] for K in self.cfg["B0_K"] if (MAD, float(K)) in m}

    # -- CAL / FIT / B0
    def phase_CAL(self):
        rng = random.Random(1234); by = {}
        for r in iter_tsv(self.A_files(am=False)):
            if "-lut-" not in r["struct"]: by.setdefault(r["struct"], []).append(r["spec"])
        cal = []
        for sid in sorted(by): cal += rng.sample(by[sid], min(self.cfg["n_cal"], len(by[sid])))
        rng.shuffle(cal)
        c = self.cfg
        self.R.run(self.keff_jobs("cal", cal, c["B0_K"], self.L, c["B0_nt"], 0, 555, rel=c["B0_rel"], shard=c["B0_shard"]), "CAL")

    def fit(self):
        """ridge fit of B0 dK (per K) on stage-A features: fitted on half the calibration specs, judged on the other half"""
        m = self.b0_results("cal*"); mad = self.mad_b0(); model = {}; want = set(sp for sp, _ in m)
        rows = {r["spec"]: r for r in iter_tsv(self.A_files()) if r["spec"] in want}
        for K in self.cfg["B0_K"]:
            data = [(featvec(rows[s], self.run2), k - mad[float(K)]) for (s, kk), k in m.items() if kk == float(K) and s in rows]
            if len(data) < 50: continue
            X = np.array([d[0] for d in data]); y = np.array([d[1] for d in data])
            idx = np.random.RandomState(7).permutation(len(y)); h = len(y) // 2; tr, te = idx[:h], idx[h:]
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; Z = (X - mu) / sd
            A = np.c_[Z, np.ones(len(y))]; lam = 1.0
            w = np.linalg.solve(A[tr].T @ A[tr] + lam * np.eye(A.shape[1]), A[tr].T @ y[tr])
            pr = A @ w
            def spear(a, b):
                ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
            top = y[te] >= np.quantile(y[te], 0.95); keep = pr[te] >= np.quantile(pr[te], 0.5)
            model[str(K)] = {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "n": int(len(y)), "r2_test": float(1 - np.mean((pr[te] - y[te]) ** 2) / np.var(y[te])),
                             "spearman_test": spear(pr[te], y[te]), "top5pct_kept_by_top50pct": float((top & keep).sum() / max(1, top.sum()))}
        json.dump(model, open(self.p("predictor.json"), "w"), indent=1)
        log(self.root, "FIT: " + json.dumps({K: {k: v for k, v in d.items() if k not in ("w", "mu", "sd")} for K, d in model.items()}))
        return model

    def predict(self, model, r):
        if not model:   # no calibration yet (too few rows): successor spread minus marginal distance
            v = [float(r[f]) for f in ("s1_2", "s1_3", "s1_4", "s1_5") if r[f] != "nan"]
            return (float(np.mean(v)) if v else 0.0) - 2 * float(r["w2"])
        x = np.array(featvec(r, self.run2)); best = -1e9
        for K, d in model.items():
            z = (x - np.array(d["mu"])) / np.array(d["sd"]); best = max(best, float(np.r_[z, 1.0] @ np.array(d["w"])))
        return best

    def phase_B0(self):
        model = json.load(open(self.p("predictor.json")))
        done = set(s for s, _ in self.b0_results("cal*"))
        scored = sorted(((self.predict(model, r), r["spec"]) for r in iter_tsv(self.A_files()) if r["spec"] not in done and "-lut-" not in r["struct"]), reverse=True)
        rng = random.Random(99); n = self.cfg["n_B0"]; nc = int(n * self.cfg["control_share"])
        top = [sp for _, sp in scored[:n - nc]]; rest = scored[n - nc:]
        ctrl = [sp for _, sp in rng.sample(rest, min(nc, len(rest)))]
        self.write_list("B0_control.txt", ctrl)
        c = self.cfg; specs = top + ctrl
        self.R.run(self.keff_jobs("main", specs, c["B0_K"], self.L, c["B0_nt"], 0, 555, rel=c["B0_rel"], shard=c["B0_shard"]), "B0")

    def phase_B0V(self):
        """lead 12-12 (user): B0 took the global top by predicted dK, which favours high-VALU programs. Add a VALU-stratified batch:
        per VALU class the top n_B0V_per_valu and per structure the top n_B0V_per_struct by predicted dK, not already scored in B0."""
        model = json.load(open(self.p("predictor.json"))); c = self.cfg
        done = set(s for s, _ in self.b0_results("*"))
        byv, bys = {}, {}
        for r in iter_tsv(self.A_files()):
            sp = r["spec"]
            if sp in done or "-lut-" in r["struct"]: continue
            pr = self.predict(model, r)
            byv.setdefault(valu_of(sp), []).append((pr, sp)); bys.setdefault(struct_key(sp), []).append((pr, sp))
        pick = []
        for v in byv.values(): pick += [sp for _, sp in sorted(v, reverse=True)[:c["n_B0V_per_valu"]]]
        for v in bys.values(): pick += [sp for _, sp in sorted(v, reverse=True)[:c["n_B0V_per_struct"]]]
        pick = list(dict.fromkeys(pick)); self.write_list("B0V.txt", pick)
        log(self.root, f"B0V: {len(pick)} specs over {len(byv)} VALU classes / {len(bys)} structures")
        self.R.run(self.keff_jobs("mainv", pick, c["B0_K"], self.L, c["B0_nt"], 0, 555, rel=c["B0_rel"], shard=c["B0_shard"]), "B0V")

    # -- LS
    def elites(self, n, strat=False):
        """best B0 specs: per structure, by the mean dK over the B0 rates (all B0 / LS files)"""
        m = self.b0_results("*"); mad = self.mad_b0(); by = {}
        for (s, K), k in m.items():
            if s == MAD or s.startswith("ref="): continue
            if K in mad: by.setdefault(s, {})[K] = k - mad[K]
        full = {s: float(np.mean(list(d.values()))) for s, d in by.items() if len(d) == len(self.cfg["B0_K"])}
        order = sorted(full, key=lambda s: -full[s])
        if not strat: return order[:n], full
        cls = {}
        for s in order: cls.setdefault(valu_of(s), []).append(s)
        q = max(1, -(-n // max(1, len(cls)))); pick = []        # equal quota per VALU class (lead 12-12), then fill by global rank
        for v in cls.values(): pick += v[:q]
        pick = list(dict.fromkeys(pick + order))[:n]
        return pick, full

    def phase_LS(self):
        c = self.cfg
        for g in range(c["LS_gens"]):
            el, _ = self.elites(c["LS_elites"], strat=c.get("LS_strat", False))
            par = self.write_list(f"LS.g{g}.parents.txt", el)
            kids = self.p("LS", f"g{g}.kids.txt")
            self.R.run([(kids, ["mutate", f"specs={par}", f"n={c['LS_children']}", f"seed={seed_of(kids)}", f"out={kids}"])], f"LS g{g} mutate")
            seen = set(s for s, _ in self.b0_results("*"))
            specs = [l.strip() for l in open(kids) if l.strip() and l.strip() not in seen]
            self.R.run(self.keff_jobs(f"g{g}", specs, c["B0_K"], self.L, c["B0_nt"], 0, 555, rel=c["B0_rel"], shard=c["B0_shard"], sub="LS"), f"LS g{g} B0")

    # -- LF (w359): LUT terminal tables fitted per rate, then B1 at that rate
    def lut_rates(self, V, lb=12):
        """rates a LUT code is fitted at: V K <= min(16, L) and V K <= lb (a step's 2^(V K) successors index at most 2^lb distinct
        entries: above it the code saturates -- smoke: V = 4, lb 10 at K3 / K4 K_eff ~2.14)"""
        return [K for K in self.cfg["LF_K"] if V * K <= min(16, self.L) and V * K <= lb]

    def phase_LF(self):
        c = self.cfg; rows = {}
        if not self.run2: return
        for r in iter_tsv(self.A_files(am=False)):
            if "-lut-" not in r["struct"]: continue
            v = [float(r[f]) for f in ("s1_2", "s1_3", "s1_4") if r.get(f, "nan") != "nan"] + [float(r[f]) for f in ("nd_2", "nd_3") if r.get(f, "nan") != "nan"]
            rows.setdefault(r["spec"][:3], []).append((float(np.mean(v)) if v else -1e9, r["spec"]))
        rng = random.Random(77); pick = []
        for V, lst in sorted(rows.items()):
            lst.sort(reverse=True); n = c["n_LF"]; nc = int(n * c["LF_control"])
            pick += [sp for _, sp in lst[:n - nc]] + [sp for _, sp in rng.sample(lst[n - nc:], min(nc, max(0, len(lst) - (n - nc))))]
        pick = list(dict.fromkeys(pick)); self.write_list("LF.txt", pick)
        jobs, fitted = [], []
        for sp in pick:
            V = int(sp.split(";")[0][2:]); lb = int([x for x in sp.split(";") if x.startswith("b=")][0][2:])
            for K in self.lut_rates(V, lb):
                o = self.p("LUT", f"{seed_of(sp) % 10 ** 9}.K{K}.L{self.L}.lut")
                jobs.append((o, ["lutfit", f"code={sp}", f"K={K}", f"L={self.L}", f"nt={c['LF_nt']}", f"first={c['LF_first']}", "seed=555", f"rounds={c['LF_rounds']}", f"out={o}"]))
                fitted.append((sp + ";F=" + o, K))
        self.R.run(jobs, "LF (LUT fits)")
        jobs = []
        for sp, K in fitted:
            if os.path.exists(sp.split(";F=")[1]):
                jobs += self.keff_jobs(f"lb1.{seed_of(sp) % 10 ** 9}", [sp], [K], self.L, c["B1_nt"], c["B1_first"], 555, rel=c["B1_rel"], shard=1, sub="B1")
        self.R.run(jobs, "LF B1 (fitted LUT codes at their rate)")

    # -- B1
    def phase_B1(self):
        c = self.cfg; el, full = self.elites(10 ** 9)
        # top N1 overall, plus the best 3 of every structure and of every VALU class (so cheap structures reach B1 too)
        pick = list(el[:c["N1"]]); bystruct, byvalu = {}, {}
        for s in el: bystruct.setdefault(struct_key(s), []).append(s); byvalu.setdefault(valu_of(s), []).append(s)
        for v in bystruct.values(): pick += v[:c.get("B1_per_struct", 1)]
        for v in byvalu.values(): pick += v[:c.get("B1_per_valu", 3)]
        pick += self.cfg.get("carry", [])   # w359: earlier runs' finalists, scored on the same B1 / B2 tiles (paired comparisons)
        pick = list(dict.fromkeys(pick))
        self.write_list("B1.txt", pick)
        self.R.run(self.keff_jobs("b1", pick, c["B1_K"], self.L, c["B1_nt"], c["B1_first"], 555, rel=c["B1_rel"], shard=c["B1_shard"], sub="B1"), "B1")

    def b1_results(self):
        pts = {}
        for f in glob.glob(self.p("B1", "*.jsonl")):
            for r in read_jsonl(f):
                if "res" in r:
                    d = pts.setdefault((r["code"], float(r["K"])), {})
                    for x in r["res"]: d[round(x["scale"], 5)] = x
        return {k: best_keff({"res": list(d.values())}) for k, d in pts.items()}

    def phase_B1E(self):
        """optima on a grid edge: extend the grid (3 more points beyond the edge), B1's tiles; w359: repeated B1E_rounds times (run2's
        multi-value codes at small memory want scales well below the V = 1 centre)"""
        for i in range(self.cfg.get("B1E_rounds", 1)): self.b1e_round(i)

    def b1e_round(self, rnd):
        c = self.cfg; jobs = []; mins = {}
        for f in glob.glob(self.p("B1", "*.jsonl")):   # w359: the smallest scale tried a (code, K), read once (was a re-read of every B1 file an edge)
            for r in read_jsonl(f):
                if "res" in r: key = (r["code"], float(r["K"])); mins[key] = min([mins.get(key, 1e9)] + [x["scale"] for x in r["res"]])
        for (s, K), (k, sc, edge) in self.b1_results().items():
            if not edge: continue
            base = c["B1_rel"]; lo = sc <= mins.get((s, K), 1e9) * 1.0001
            new = [sc * f for f in ((0.85, 0.9, 0.95) if lo else (1.05, 1.1, 1.15))]
            jobs += self.keff_jobs(f"b1e.{seed_of(s + str(K) + str(round(sc, 5))) % 10 ** 9}", [s], [K], self.L, c["B1_nt"], c["B1_first"], 555, scales=new, shard=1, sub="B1")
        self.R.run(jobs, f"B1E round {rnd} (grid edges)")

    def b1_min_scale(self, s, K):
        m = 1e9
        for f in glob.glob(self.p("B1", "*.jsonl")):
            for r in read_jsonl(f):
                if r.get("code") == s and float(r.get("K", -1)) == K: m = min([m] + [x["scale"] for x in r["res"]])
        return m

    # -- B2
    def finalists(self):
        c = self.cfg; b1 = self.b1_results(); fin = set()
        valu = valu_of
        for K in c["B2_K"]:
            ks = [(s, v[0]) for (s, kk), v in b1.items() if kk == float(K) and not s.startswith("ref=") and s != MAD]
            ks.sort(key=lambda t: -t[1]); fin.update(s for s, _ in ks[:c["N2_top"]])
            # Pareto in (K_eff up, VALU down)
            best = -1e9
            for s, k in sorted(ks, key=lambda t: (valu(t[0]), -t[1])):
                if k > best: fin.add(s); best = k
        return sorted(fin)

    def phase_B2(self):
        c = self.cfg; b1 = self.b1_results(); fin = self.finalists() + [s for _, s in self.ref_specs(self.L)] + c.get("carry", [])
        fin = list(dict.fromkeys(fin)); self.write_list("B2.txt", fin); jobs = []
        for s in fin:
            for K in c["B2_K"]:
                b = b1.get((s, float(K)))
                if b is None: continue
                for ch in range(0, c["B2_nt"], c["B2_chunk"]):
                    jobs += self.keff_jobs(f"b2.{seed_of(s) % 10 ** 9}.s{b[1]:.5f}.c{ch}", [s], [K], self.L, c["B2_chunk"], ch, 777, scales=[b[1]], shard=1, dtile=True, sub="B2")
        self.R.run(jobs, "B2")

    # -- LX (L20 exact, L24 beam)
    def phase_LX(self):
        c = self.cfg; b1 = self.b1_results(); jobs = []
        # top NX finalists by the mean B1 dK over LX rates
        mad1 = {float(K): b1[(MAD, float(K))][0] for K in c["LX_K"] if (MAD, float(K)) in b1}
        sc = {}
        for (s, K), v in b1.items():
            if K in mad1 and not s.startswith("ref=") and s != MAD: sc.setdefault(s, []).append(v[0] - mad1[K])
        top = sorted([s for s, v in sc.items() if len(v) == len(c["LX_K"])], key=lambda s: -np.mean(sc[s]))[:c["NX"]]
        self.write_list("LX.txt", top)
        for L in (20, 24):
            specs = top + [s for _, s in self.ref_specs(L)]
            for s in specs:
                for K in c["LX_K"]:
                    b = b1.get((s, float(K)))
                    base = b[1] if b else None
                    if base is None: continue
                    tag = f"lx{L}.{seed_of(s) % 10 ** 9}"
                    if L == 20:   # scale re-searched at L20 on 128 selection tiles (3 points around the L16 optimum), then the final read
                        jobs += self.keff_jobs(tag + ".sel", [s], [K], 20, c["LX_scale_nt"], 0, 555, scales=[base * r for r in (0.97, 1.0, 1.03)], shard=1, sub="LX")
                        jobs += self.keff_jobs(tag, [s], [K], 20, c["L20_nt"], 0, 777, scales=[base * r for r in (0.97, 1.0, 1.03)], shard=1, dtile=True, sub="LX")
                    else:   # w359: the beam covers V <= 2 at k <= 6; V = 4 / pair K4 run exact at L24 (2^24 window evaluations a step) on fewer tiles
                        V = int(s.split(";")[0][2:]) if not s.startswith("ref=") else 1
                        if V * K <= 6 and V <= 2: jobs += self.keff_jobs(tag, [s], [K], 24, c["L24_nt"], 0, 777, scales=[base], shard=1, dtile=True, enc="beam", B=c["L24_B"], sub="LX")
                        else: jobs += self.keff_jobs(tag, [s], [K], 24, c.get("L24x_nt", 64), 0, 777, scales=[base], shard=1, dtile=True, sub="LX")
        self.R.run(jobs, "LX")


def words_of(spec):
    """w359: terminal words (W) of a spec, 1 for run1's programs"""
    w = [x for x in spec.split(";") if x.startswith("w=")]
    return int(w[0][2:].split(":")[0]) if w else 1


def struct_key(spec):
    f = spec.split(";")
    ops = [x.split("=")[1].split(":")[0] for x in f if x.startswith("o=")]
    term = [x.split("=")[1] for x in f if x.startswith("t=")][0]
    i = [x for x in f if x.startswith("i=")][0]
    w = [x[2:].split(":") for x in f if x.startswith("w=")]
    head = f[0] + (f"w{w[0][0]}{w[0][1]}" if w else "")
    return f"{head}-{term}-{'-'.join(o if o != '-' else 'x' for o in ops)}{'-i' if i != 'i=0' else ''}"


OPC = {"-": 0, "addsl": 1}
WKC = {"madu": 1, "madt": 1, "madh": 2, "rot": 1}


def valu_of(spec):
    """prog355.h prog_valu (hand count, GEMV c1): (4.25 + extra VALU a state) / V"""
    if spec.startswith("ref="): return float("nan")
    f = spec.split(";"); V = int(f[0][2:]); c = 4.25; W = 1; wk = 0; term = "bs"
    for x in f:
        if x.startswith("o="):
            p = x[2:].split(":"); k = p[0]
            if k == "-": continue
            c += 1 if k == "addsl" else (3 if k == "flip" and p[2].lower() != "ffffffff" else 2)
        if x.startswith("w="): p = x[2:].split(":"); W = int(p[0]); wk = WKC[p[1]]
        if x.startswith("t="): term = x[2:]
    if term == "lut": c += 1
    else: c += (1 if term == "perm" else 0) + (W - 1) * ((3 if term == "perm" else 2) + wk)
    return c / V


def lds_of(spec):
    """w359: LDS reads a weight (LUT terminal: one a state)"""
    return 1.0 / int(spec.split(";")[0][2:]) if ";t=lut" in spec else 0.0


PHASES = ["AM", "REF", "CALM", "FITM", "PRIOR", "A", "CAL", "FIT", "B0", "B0V", "LS", "LF", "B1", "B1E", "B2", "LX"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "plan"]); ap.add_argument("--root", required=True); ap.add_argument("--par", type=int, default=30)
    ap.add_argument("--until", default="LX"); ap.add_argument("--only", default=None); ap.add_argument("--cfg", default=None)
    ap.add_argument("--min-mem-gb", type=float, default=30, help="start a job only while MemAvailable >= this (GB)")
    a = ap.parse_args(); cfg = dict(CFG)
    if a.cfg: cfg.update(json.load(open(a.cfg)))
    os.makedirs(a.root, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.root, "cfg.used.json"), "w"), indent=1)
    S = Search(a.root, a.par, cfg, a.min_mem_gb)
    if a.cmd == "plan":
        st = S.structures(); am = sum(int(g) for sid, _, g in st if sid in S.AM_STRUCTS)
        if S.run2:
            na = sum(cfg.get("n_A_lut", cfg["n_A"]) if "-lut-" in sid else cfg.get("n_A_v4", cfg["n_A"]) if sid.startswith("v4") else
                     cfg.get("n_A_v2w2", cfg["n_A"]) if sid.startswith("v2w") else cfg["n_A"] for sid, _, _ in st)
            fam = {}
            for sid, _, _ in st: k = sid.split("-")[0] + ("-lut" if "-lut-" in sid else ""); fam[k] = fam.get(k, 0) + 1
            print(f"run2 structures (VALU <= {cfg['valu_max']}, L{S.L}): {len(st)} {fam}; stage A {na:,} programs")
            nlf = sum(len(S.lut_rates(V, 11 if V == 2 else 10)) for V in (2, 4) if cfg[f"v{V}"]) * cfg["n_LF"]
            print(f"LF: {cfg['n_LF']} index maps a V x rates = {nlf} Lloyd fits ({cfg['LF_rounds']} rounds x {cfg['LF_nt']} tiles)")
        print(f"calibration B0: {len(st) * cfg['n_cal']} x K {cfg['B0_K']}; main B0: {cfg['n_B0']}; LS: {cfg['LS_gens']} x {cfg['LS_elites']} x {cfg['LS_children']}")
        return
    for ph in PHASES:
        if a.only and ph != a.only: continue
        log(a.root, f"== phase {ph}")
        {"AM": S.phase_AM, "REF": S.phase_REF, "CALM": S.phase_CALM, "FITM": S.fit, "PRIOR": S.phase_PRIOR, "A": S.phase_A, "CAL": S.phase_CAL,
         "FIT": S.fit, "B0": S.phase_B0, "B0V": S.phase_B0V, "LS": S.phase_LS, "LF": S.phase_LF, "B1": S.phase_B1, "B1E": S.phase_B1E, "B2": S.phase_B2, "LX": S.phase_LX}[ph]()
        if ph == a.until: break
    log(a.root, "search355: stopped after " + (a.only or a.until))


if __name__ == "__main__":
    main()
