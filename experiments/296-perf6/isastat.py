#!/usr/bin/env python3
"""w296 isastat.py FILE.s PATTERN [LOOPOP] (w286's; LOOPOP, e.g. v_wmma: take the loop with the most of those instead of the largest) -- for each kernel whose symbol matches PATTERN: VGPRs / SGPRs / spills / occupancy from the
.s metadata comments, and in its innermost-heavy loop (the basic block range between the label a backward branch targets and that branch,
the largest such loop) the counts of buffer loads, s_waitcnt, VALU (v_*), sudot4, SALU, and other instructions."""
import re, sys, collections

def kernels(path, pat):
    cur, body = None, []
    for line in open(path):
        m = re.match(r"^(_Z\S+):", line)
        if m:
            if cur: yield cur, body
            cur, body = (m.group(1) if re.search(pat, m.group(1)) else None), []
            continue
        if cur is not None:
            body.append(line.rstrip("\n"))
            if line.startswith("\t.end_amdhsa_kernel") or re.match(r"^\.Lfunc_end", line):
                yield cur, body; cur, body = None, []
    if cur: yield cur, body

def stats(body):
    meta = {}
    for l in body:
        for k in ("NumVgprs", "NumSgprs", "ScratchSize", "Occupancy", "VGPRSpill", "SGPRSpill"):
            m = re.search(rf"; {k}:\s*(\d+)", l)
            if m: meta[k] = int(m.group(1))
    labels = {}
    ins = []
    for l in body:
        m = re.match(r"^(\.LBB\S+):", l)
        if m: labels[m.group(1)] = len(ins); continue
        s = l.strip()
        if not s or s.startswith(";") or s.startswith("."): continue
        ins.append(s)
    best, bestn = None, -1
    for i, s in enumerate(ins):
        m = re.match(r"s_cbranch_\w+\s+(\.LBB\S+)", s) or re.match(r"s_branch\s+(\.LBB\S+)", s)
        if m and m.group(1) in labels and labels[m.group(1)] <= i:
            j = labels[m.group(1)]
            n = sum(x.startswith(LOOPOP) for x in ins[j:i + 1]) * 100000 + (i - j) if LOOPOP else i - j
            if n > bestn: best, bestn = (j, i), n
    c = collections.Counter()
    if best:
        for s in ins[best[0]:best[1] + 1]:
            op = s.split()[0]
            if op.startswith("v_wmma"): c["wmma"] += 1; c["valu"] += 1
            elif op.startswith("buffer_load"): c["buffer_load"] += 1; c[op] += 1
            elif op.startswith("global_load") or op.startswith("s_load") or op.startswith("s_buffer_load"): c["other_load:" + op] += 1
            elif op.startswith("s_wait"): c["s_wait*"] += 1
            elif op.startswith("v_dot4") or "sudot4" in op: c["dot4"] += 1; c["valu"] += 1
            elif op.startswith("v_"): c["valu"] += 1
            elif op.startswith("s_"): c["salu/s_*"] += 1
            else: c["other:" + op] += 1
        c["loop_instr"] = best[1] - best[0] + 1
    return meta, c

path, pat = sys.argv[1], sys.argv[2]
LOOPOP = sys.argv[3] if len(sys.argv) > 3 else None
txt = open(path).read()
for name, body in kernels(path, pat):
    meta, c = stats(body)
    for k in ("num_vgpr", "num_agpr", "numbered_sgpr", "private_seg_size"):
        m = re.search(rf"\.set \.L{re.escape(name)}\.{k}, (\d+)", txt)
        if m: meta[k] = int(m.group(1))
    i = txt.find(f".size\t{name},")
    if i >= 0:
        m = re.search(r"; Occupancy: (\d+)", txt[i:i + 4000])
        if m: meta["occupancy"] = int(m.group(1))
    print(name)
    print("  ", meta)
    print("  ", dict(sorted(c.items())))
