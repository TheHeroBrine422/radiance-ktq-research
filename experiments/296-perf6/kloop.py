#!/usr/bin/env python3
"""w296 kloop.py FILE.s SYMBOL [OP] -- the kernel's loop with the most OP (default v_wmma) instructions: loads, waits, WMMAs, dots and
barriers listed in order, other runs collapsed to counts (w286's isaloop.py, picking the K loop)."""
import re, sys
path, sym = sys.argv[1], sys.argv[2]; OP = sys.argv[3] if len(sys.argv) > 3 else "v_wmma"
body, on = [], False
for line in open(path):
    if line.startswith(sym + ":"): on = True; continue
    if on:
        if re.match(r"^\.Lfunc_end", line): break
        body.append(line.rstrip())
labels, ins = {}, []
for l in body:
    m = re.match(r"^(\.LBB\S+):", l)
    if m: labels[m.group(1)] = len(ins); continue
    s = l.strip()
    if not s or s.startswith(";") or s.startswith("."): continue
    ins.append(s.split(";")[0].strip())
best, bn = None, -1
for i, s in enumerate(ins):
    m = re.match(r"s_c?branch\w*\s+(\.LBB\S+)", s)
    if m and m.group(1) in labels and labels[m.group(1)] <= i:
        j = labels[m.group(1)]; n = sum(x.startswith(OP) for x in ins[j:i + 1]) * 100000 - (i - j)
        if n > bn: best, bn = (j, i), n
j, i = best
run = []
def flush():
    if run: print(f"    .. {len(run)} other ({sum(x.startswith('v_') for x in run)} v_, {sum(x.startswith('s_') for x in run)} s_)"); run.clear()
for s in ins[j:i + 1]:
    if re.match(r"(buffer_load|global_load|s_wait|v_wmma|v_dot|s_barrier|ds_|s_sleep|s_delay|v_cndmask|s_sched|global_store)", s):
        flush(); print("  " + s)
    else: run.append(s)
flush()
