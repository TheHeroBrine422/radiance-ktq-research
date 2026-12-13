# w366: nt_pass decode-form main loop per policy: the backward-branch loop holding the most v_wmma; its instruction classes
import re, sys
pols = {('mad',2):'7RateIntILi2ELi0E',('mad',2.5):'8RateFracILi0ELi0ELb1E',('mad',3):'7RateIntILi3ELi0E',('mad',4):'7RateIntILi4ELi0E',
 ('l24',2):'10RateIntL24ILi2E',('l24',2.5):'11RateFracL24ILi40E',('l24',3):'10RateIntL24ILi3E',('l24',4):'10RateIntL24ILi4E',
 ('lut',2):'8RatePairILi4E10CodeLut366',('lut',2.5):'8RatePairILi5E10CodeLut366',('lut',3):'8RatePairILi6E10CodeLut366',('lut',4):'8RatePairILi8E10CodeLut366',
 ('w2',2):'8RatePairILi4E10CodeW2_366',('w2',2.5):'8RatePairILi5E10CodeW2_366',('w2',3):'8RatePairILi6E10CodeW2_366',('w2',4):'8RatePairILi8E10CodeW2_366'}
want = {}
for (c,K),p in pols.items():
    for pl in ('0','1'):
        want['_Z19ktqi_gemm_nt_kernelI'+p+'ELi2ELi1ELb1ELi1ELb1ELb0E12R4dUnchainedLb'+pl+'EEv8KtqiGemm'] = (c,K,pl)
kern = {}
cur = None
for line in open(sys.argv[1]):
    m = re.match(r'^[0-9a-f]+ <(.*)>:$', line)
    if m:
        name = m.group(1)
        if not re.match(r'L\d+$', name):
            cur = name if name in want else None
            if cur: kern[cur] = []
        elif cur: kern[cur].append(('LABEL', name))
        continue
    if cur and '\t' in line:
        kern[cur].append(('I', line.split('\t', 1)[1].strip()))
for name, body in kern.items():
    c, K, pl = want[name]
    lab = {}; ins = []
    for t, v in body:
        if t == 'LABEL': lab[v] = len(ins)
        else: ins.append(v)
    best = None
    for i, s in enumerate(ins):
        if s.startswith('s_cbranch') or s.startswith('s_branch'):
            for tok in s.replace(',', ' ').split():
                if tok in lab and lab[tok] < i:
                    seg = ins[lab[tok]:i+1]
                    nw = sum(x.startswith('v_wmma') for x in seg)
                    if best is None or nw > best[0] or (nw == best[0] and len(seg) < len(best[1])): best = (nw, seg)
    nw, seg = best
    valu = sum(x.startswith('v_') and not x.startswith('v_wmma') for x in seg)
    buf = sum(x.startswith('buffer_load') or x.startswith('global_load') for x in seg)
    ds = sum(x.startswith('ds_load') for x in seg)
    print(f"nt K{K} {c} PL{pl}: loop {len(seg)} insts, wmma {nw}, valu {valu} ({valu / nw:.1f} a wmma = a 16x16 tile, {valu / nw / 8:.2f} a weight a lane), loads {buf}, ds_load {ds}")
