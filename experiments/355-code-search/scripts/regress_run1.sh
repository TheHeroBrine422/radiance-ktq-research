#!/bin/bash
# regress_run1.sh WORKDIR -- w359: the extended tool reproduces run1 (w355, /data/work/w355/run1) and w277 exactly (colo).
#   1. selftest; 2. w277's mad / i8c / gf2 per-tile D (seed 777, 128 tiles, K2 / 2.5 / 3 / 4);
#   3. run1 B2 per-tile D: the first 64 tiles of 12 B2 chunks (V = 1 and V = 2 finalists, K2 / K4), same code / scale / tiles;
#   4. run1 stage-A rows: 3 A chunks + 1 AM chunk regenerated with run1's seeds (seed = sha256(run1 output path)) -> diff;
#   5. run1 LS mutants: g0's kids from g0's parents with run1's seed -> diff.
set -e
W=${1:-/data/work/w359}; R1=/data/work/w355/run1; cd $W; mkdir -p regress; export OMP_NUM_THREADS=1
./cs355 selftest > regress/selftest.txt 2>&1; tail -1 regress/selftest.txt
MAD='v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f'
for code in mad i8c gf2; do for K in 2 2p5 3 4; do
  d=/data/work/w277/res/fin/${code}_K${K}_L16_exact; [ -f $d/c0000.json ] || continue
  sc=$(python3 -c "import json;print(json.load(open('$d/c0000.json'))['res'][0]['scale'])")
  spec=$MAD; [ $code = i8c ] && spec=ref=tab:/data/work/w277/cb/i8c_L16.i8; [ $code = gf2 ] && spec=ref=tab:/data/work/w277/cb/gf2_L16.i16
  rm -f regress/w277_${code}_K$K.jsonl; ./cs355 keff code="$spec" K=${K/p/.} nt=128 first=0 seed=777 scales=$sc dtile=1 out=regress/w277_${code}_K$K 2>/dev/null &
done; done; wait
python3 - "$W" "$R1" <<'PY'
import numpy as np, json, glob, os, sys, hashlib, subprocess, random
W, R1 = sys.argv[1], sys.argv[2]; cs = os.path.join(W, "cs355"); bad = 0
for f in sorted(glob.glob(f'{W}/regress/w277_*.D.f64')):
    n = os.path.basename(f)[5:-6]; code, K = n.split('_')
    ref = np.fromfile(f'/data/work/w277/res/fin/{code}_{K}_L16_exact/c0000.D.f64'); a = np.fromfile(f); d = abs(a - ref).max(); bad += d != 0
    print(f"w277 {n:10s} max|dD| per tile = {d:.3g} ({len(a)} tiles)")
# run1 B2 chunks (c0 = tiles 0..1023): the first 64 tiles again
ch = {}
for f in sorted(glob.glob(f'{R1}/B2/b2.*.c0.K*.L16.0.jsonl')):
    r = json.loads(open(f).readline()); K = r['K']
    if K not in (2, 4): continue
    ch.setdefault((r['code'].startswith('v=2'), K), []).append((f, r))
pick = []
for k, v in sorted(ch.items()): pick += random.Random(359).sample(v, min(3, len(v)))
jobs = []
for i, (f, r) in enumerate(pick):
    o = f'{W}/regress/b2_{i}'; [os.remove(x) for x in glob.glob(o + '.*')]
    jobs.append(subprocess.Popen([cs, 'keff', 'code=' + r['code'], f"K={r['K']}", 'nt=64', 'first=0', 'seed=777', f"scales={r['res'][0]['scale']:.5f}", 'dtile=1', 'out=' + o], stderr=subprocess.DEVNULL))
for j in jobs: j.wait()
for i, (f, r) in enumerate(pick):
    ref = np.fromfile(f[:-6] + '.D.f64')[:64]; a = np.fromfile(f'{W}/regress/b2_{i}.D.f64'); d = abs(a - ref).max(); bad += d != 0
    print(f"run1 B2 K{r['K']:g} {r['code'][:60]:60s} max|dD| first 64 tiles = {d:.3g}")
# run1 stage A chunks
def seed_of(name): return int(hashlib.sha256(name.encode()).hexdigest()[:12], 16)
for sid, extra in (("v2-bs-flip-x-x", ["masks=" + f"{R1}/lists/masks_v2.txt", "pmask=0.7"]), ("v1-perm-addsl-x-x", []), ("v2-bs-addsl-addc-x-i", ["masks=" + f"{R1}/lists/masks_v2.txt", "pmask=0.7"])):
    ref = f"{R1}/A/{sid}.0.tsv"; o = f"{W}/regress/A.{sid}.tsv"
    if os.path.exists(o): os.remove(o)
    a = ["stageA", f"struct={sid}", "n=1500", f"seed={seed_of(ref)}", f"out={o}"] + extra
    if sid == "v1-perm-addsl-x-x": a += ["sweep=1", "sweep_first=0"]
    subprocess.run([cs] + a, stderr=subprocess.DEVNULL, check=True)
    same = open(o).read() == open(ref).read(); bad += not same
    print(f"run1 stage A {sid}.0.tsv regenerated: {'identical' if same else 'DIFFERENT'}")
ref = f"{R1}/A/AM.v2-bs-x-x-x.7.tsv"; o = f"{W}/regress/AM.v2.7.tsv"
if os.path.exists(o): os.remove(o)
subprocess.run([cs, "stageA", "struct=v2-bs-x-x-x", "n=20000", f"seed={seed_of(ref)}", "sweep=1", "sweep_first=140000", f"out={o}"], stderr=subprocess.DEVNULL, check=True)
same = open(o).read() == open(ref).read(); bad += not same
print(f"run1 stage A AM.v2-bs-x-x-x.7.tsv regenerated: {'identical' if same else 'DIFFERENT'}")
ref = f"{R1}/LS/g0.kids.txt"; o = f"{W}/regress/g0.kids.txt"
if os.path.exists(o): os.remove(o)
subprocess.run([cs, "mutate", f"specs={R1}/lists/LS.g0.parents.txt", "n=10", f"seed={seed_of(ref)}", f"out={o}"], stderr=subprocess.DEVNULL, check=True)
same = open(o).read() == open(ref).read(); bad += not same
print(f"run1 LS g0 mutants regenerated: {'identical' if same else 'DIFFERENT'}")
print(f"regress_run1: {bad} differences")
PY
