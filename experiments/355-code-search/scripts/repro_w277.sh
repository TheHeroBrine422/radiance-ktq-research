#!/bin/bash
# reproduce w277's exact L16 arms (seed 777, tiles 0..127) bit for bit: mad (program), i8c / gf2 (w277's tables)
cd /data/work/w355 && mkdir -p repro && export OMP_NUM_THREADS=1
MAD='v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f'
for code in mad i8c gf2; do for K in 2 2p5 3 4; do
  d=/data/work/w277/res/fin/${code}_K${K}_L16_exact; [ -f $d/c0000.json ] || continue
  sc=$(python3 -c "import json;print(json.load(open('$d/c0000.json'))['res'][0]['scale'])")
  spec=$MAD; [ $code = i8c ] && spec=ref=tab:/data/work/w277/cb/i8c_L16.i8; [ $code = gf2 ] && spec=ref=tab:/data/work/w277/cb/gf2_L16.i16
  ./cs355 keff code="$spec" K=${K/p/.} nt=128 first=0 seed=777 scales=$sc dtile=1 out=repro/${code}_K$K &
done; done; wait
python3 - <<'PY'
import numpy as np, json, glob, os
for f in sorted(glob.glob('/data/work/w355/repro/*.D.f64')):
    n = os.path.basename(f)[:-6]; code, K = n.split('_')
    ref = np.fromfile(f'/data/work/w277/res/fin/{code}_{K}_L16_exact/c0000.D.f64'); a = np.fromfile(f)
    r = json.loads(open(f[:-6] + '.jsonl').readline())
    print(f"{n:10s} K_eff {r['res'][0]['keff']:.5f} us/w {r['us_per_weight']:.1f}  max|dD| vs w277 per tile = {abs(a - ref).max():.3g}  ({len(a)} tiles)")
PY
