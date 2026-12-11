#!/usr/bin/env python3
"""sumgemv346.py RES_DIR OUT.json (w346 item 2c; VM) -- table of keptn r0.6.3 `test_moe --bench` expert-GEMV times (dad1, RX 9070 XT): per shape, rate K, hot / cold weights, M tokens: gate_up / down / pair us (ch0 = unchained
launches), the bytes the pair reads (M * top_k experts in the 1-token-per-expert regime: live experts x per-expert bytes) and the effective bandwidth; plus the K-slope of the pair time (us per bit of K) and the per-K bandwidth."""
import glob, json, os, re, sys
R, OUT = sys.argv[1:3]
SH = {"Qwen3.5_Ornith_TP1__K4.0_": dict(name="Qwen3.5 / Qwen4-35B-A3B TP1 (W512 D2048, 256 experts, top-8)", W=512, D=2048, k=8), "DS4.1_F_EP__K3.0_": dict(name="DS4.1-F EP (W2304 D5120, 384 experts, top-6)", W=2304, D=5120, k=6)}
rows = []
for f in sorted(glob.glob(f"{R}/moe-*.txt")):
    m = re.match(r"moe-(.+)-r([0-9.]+)-cold(\d+)\.txt", os.path.basename(f))
    if not m: continue
    key, rate, cold = m.group(1), float(m.group(2)), int(m.group(3)); sh = SH.get(key)
    if sh is None: continue
    for l in open(f):
        mm = re.match(r"\s+(\d+)\s+(\d+)\s+(\d+) \|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+) \|", l)
        if not mm: continue
        M, rowsn, live = int(mm.group(1)), int(mm.group(2)), int(mm.group(3)); gu, dn, pair = (float(mm.group(i)) for i in (4, 5, 6))
        w_gu = 2 * sh["W"] * sh["D"]; w_dn = sh["D"] * sh["W"]; byt = live * (w_gu + w_dn) * rate / 8
        rows.append({"shape": key, "K": rate, "cold": cold, "M": M, "live": live, "gu_us": gu, "dn_us": dn, "pair_us": pair, "bytes_MB": byt / 1e6, "GBps": byt / (pair * 1e-6) / 1e9})
json.dump(rows, open(OUT, "w"), indent=1)
for key, sh in SH.items():
    rs = [r for r in rows if r["shape"] == key]
    if not rs: continue
    print(f"### {sh['name']}: pair (gate_up + down) time us / effective GB/s of the bytes read (live experts x K/8 x weights)\n")
    for cold in (1, 32):
        print(f"{'hot weights' if cold == 1 else 'cold (32 routings cycled)'}:\n| K | " + " | ".join(f"M={M}" for M in (1, 4, 8, 16)) + " |\n|---|" + "---|" * 4)
        for K in sorted({r["K"] for r in rs}):
            cells = []
            for M in (1, 4, 8, 16):
                x = [r for r in rs if r["K"] == K and r["cold"] == cold and r["M"] == M]
                cells.append(f"{x[0]['pair_us']:.0f} us / {x[0]['GBps']:.0f}" if x else "-")
            print(f"| {K:g} | " + " | ".join(cells) + " |")
        print()
