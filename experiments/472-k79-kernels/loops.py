# loops.py SO REGEX -- innermost-loop instruction counts of the matching kernels: total, VALU (packed / dual counted once), WMMA, loads; the longest loop that holds no other loop
import subprocess, re, sys, tempfile, os
R = "/opt/rocm-10.1/lib/llvm/bin/"; d = open(sys.argv[1], "rb").read(); rx = re.compile(sys.argv[2]); i = 0
while True:
    i = d.find(b"\x7fELF", i + 1)
    if i < 0: break
    if int.from_bytes(d[i + 18:i + 20], "little") != 224: continue
    n = int.from_bytes(d[i + 40:i + 48], "little") + int.from_bytes(d[i + 58:i + 60], "little") * int.from_bytes(d[i + 60:i + 62], "little")
    f = tempfile.NamedTemporaryFile(suffix=".co", delete=False); f.write(d[i:i + n]); f.close()
    y = subprocess.run([R + "llvm-readelf", "-sW", f.name], capture_output=True, text=True).stdout
    names = {x.split()[7] for x in y.splitlines() if " FUNC " in x and rx.search(x.split()[7])}; mv = {}
    for b in re.split(r"\n\s+- \.a", subprocess.run([R + "llvm-readobj", "--notes", f.name], capture_output=True, text=True).stdout)[1:] if names else []:
        q = re.search(r"\.name:\s+(\S+)", b)
        if q: mv[q[1]] = re.search(r"\.vgpr_count:\s+(\d+)", b)[1]
    for k in sorted(names):
        t = subprocess.run([R + "llvm-objdump", "-d", f"--disassemble-symbols={k}", f.name], capture_output=True, text=True).stdout.splitlines(); at, ins, br = {}, [], []
        for l in t:
            m = re.match(r"^\s+(\S.*?)\s*// ([0-9A-F]+): ([0-9A-F]{8})", l)
            if not m: continue
            p = int(m[2], 16); at[p] = len(ins); s = m[1]
            if re.match(r"s_c?branch", s): o = int(m[3][4:], 16); br.append((len(ins), p + 4 + 4 * (o - 65536 if o > 32767 else o)))
            ins.append(s)
        loops = [(at[q], j) for j, q in br if q in at and at[q] < j]
        inner = [a for a in loops if not any(b != a and a[0] <= b[0] and b[1] <= a[1] for b in loops)]
        if not inner: continue
        a, b = max([z for z in inner if any(s.startswith("v_wmma") for s in ins[z[0]:z[1]])] or inner, key=lambda z: z[1] - z[0]); B = ins[a:b + 1]; c = lambda p: sum(bool(re.match(p, s)) for s in B)
        print(f"{len(B):5d} loop  valu {c('v_'):5d}  wmma {c('v_wmma'):3d}  mul24 {c('v_mul_u32_u24|v_mul_lo'):4d}  dot {c('v_dot'):4d}  fma16 {c('v_(fma|mad|pk_fma|pk_mul|mul_f16|fmac_f16|pk_mad)'):4d}  cvt {c('v_cvt'):4d}  load {c('global_load|flat_load|buffer_load'):3d}  lds {c('ds_'):3d}  vgpr {mv.get(k)}  {k}")
    os.unlink(f.name)
