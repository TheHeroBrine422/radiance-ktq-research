# 380 — ktquant equivalence check and encoder benchmark (w380, INDEX 370)

ktquant (keptn42/ktquant c7c74eb; private, not in this repo) vs our rxq encoder on the 27B. Report: `rad-local/workers/out/w380.md`. Data: `data/w380/`. All scripts run on box2 (`/data/q27/w380/code/...`).

| file | what |
|---|---|
| `tensors380.txt`, `mkbenchset380.py` → `data/w380/bench-set.json` | the 13-tensor benchmark set (+ sha256 of its Hessians / H_out) |
| `bench.sh`, `bench380.py` | **re-encode the set with a variant, score, compare with `data/w380/baseline.json`** (`bench.sh rxq|ktq|ktq-own [--tags ..] [--ks ..] [--rxq-args ".."]`) |
| `tilecmp380.py` | tile level: our production tile call vs `exl3v3_tool tiles --dump` |
| `ours380.sh`, `ktq380.sh`, `cmp380.py`, `summ380.py`, `cmpbase380.py` | tensor level: encode with both, compare records / proxies |
| `gensigns380.py`, ktquant patch 0001 | our torch sign draws as files for ktquant (`KTQ_SIGNS_DIR`) |
| `dump380.sh`, `oursdump380.py`, `cmpdump380.py`, ktquant patch 0002 | stage dump (regularised weight, su, sv, g_scale) of both encoders |
| `ctrl380.py`, `ctrlrun380.sh`, `ctrlrun2-380.sh`, `cmpours380.py` | rounding-sensitivity controls (noise on the regularised weight) |
| `speed380.sh`, `speed380b.sh`, `speedsum380.py` | per-tensor timing, warm / cold |
| `ktqtrunk380.py`, `ktq2arm380.py`, `trunkproxy380.py`, `queue380.txt`, `qedit380.sh`, `ana380.py` | step 4: ktquant 2.50 trunk, conversion to our layout + C9, w323 queue lines, analysis |

ktquant diagnostic patches (never upstream): `rad-local/research/ktquant-patches/`.
