#!/usr/bin/env python3
"""gen.py ISA.json CLANG OUTDIR WAVE(32|64): one assembly kernel per instruction form, kept if the assembler takes it. OUT: k<W>.s, k<W>.json (names in order).
Forms: <NAME>:ind (sources never written), :dep (first source = the last result), :lit (a 32-bit literal as one source, independent), :sb (sources in one VGPR bank);
P:<X>+<Y> dual-issue pairs (wave32), S:<name> (only these with a fifth argument) handwritten sequences (cost reported a weight)."""
import sys, json, re, subprocess, os, tempfile
isa = json.load(open(sys.argv[1])); CL = sys.argv[2]; OUT = sys.argv[3]; W = int(sys.argv[4]); os.makedirs(OUT, exist_ok=True); U = 128
SKIP = re.compile(r'V_(NOP|PIPEFLUSH|READ|WRITELANE|MOVREL|SWAPREL|PERMLANE|INTERP|DIV_|S_|CMPX|DUAL)|SWMMAC')
def vr(b, n): return f"v{b}" if n == 1 else f"v[{b}:{b+n-1}]"
def regs(t, sz):   # VGPR dwords of an operand
    if 'WMMA' in (t.get('fmt') or ''): pass
    return max(1, (sz + 31) // 32)
KS = []            # (name, div, lines)
def forms(t):
    n = t['n']; ops = [o for o in t['ops'] if not o['imp']]
    if any(o['f'] is None for o in ops): ops = [o for o in ops if o['f']]
    out = [o for o in ops if o['d'] != 'i']; inp = [o for o in ops if o['d'] == 'i']; mn = n.lower(); wm = 'WMMA' in n
    if not out or not inp: return
    dn = regs(out[0], out[0]['sz']); al = 4 if dn > 2 else dn; t16 = lambda o: o['sz'] <= 16 and o['t'] not in ('OPR_SREG',) and 'ALIGN' not in n
    sm = lambda: 's[20:21]' if W == 64 else 's20'
    def src(o, i, dep=None, lit=None, sb=False):
        if dep is not None: return dep + ('.l' if t16(o) else '')
        if lit is not None: return lit
        k = regs(o, o['sz'])
        if W == 64 and wm: k *= 1
        if o['t'] == 'OPR_SREG' or o['fmt'] == 'FMT_NUM_M64': return sm()
        b = {1: [1, 2, 3], 2: [4, 6, 8]}.get(k, [4, 8, 12])[i] if not sb else [1, 5, 9][i]; return vr(b, k) + ('.l' if t16(o) else '')
    def body(kind):
        L = []; last = None; nd = 64 // al
        for u in range(U):
            d = vr(16 + (u % nd) * al, dn); s = []
            for i, o in enumerate(inp):
                dep = last if kind == 'dep' and i == (0 if inp[0]['fmt'] != 'FMT_NUM_M64' else 1) and regs(o, o['sz']) == dn else None; lit = None
                if kind == 'lit' and i == (2 if n == 'V_PERM_B32' else 1 if len(inp) > 1 else 0): lit = '0x3c17' if t16(o) else '0x0305071b'
                s.append(src(o, i, dep, lit, kind == 'sb'))
            o2 = [('null' if o['t'] != 'OPR_VCC' else 'vcc_lo') for o in out[1:]]; suf = ''
            if n in ('V_DOT4_I32_IU8', 'V_DOT8_I32_IU4', 'V_WMMA_I32_16X16X16_IU8'): suf = ' neg_lo:[1,1,0]'
            L.append(f"{mn} " + ', '.join([d + ('.l' if t16(out[0]) and '.' not in d else '')] + o2 + s) + suf); last = d
        return L
    ks = ['ind', 'dep'] + (['lit'] if t['lit'] else []) + (['sb'] if len(inp) == 3 and all(regs(o, o['sz']) == 1 for o in inp) else [])
    if n.startswith('V_CMP_'):
        yield n + ':ind', U, [f"{mn} {'s[20:21]' if W == 64 else 's20'}, v1{'.l' if t16(inp[0]) else ''}, v2{'.l' if t16(inp[1]) else ''}"] * U; return
    for k in ks: yield n + ':' + k, U, body(k)
def pairs():
    X = {'mov_b32': 'd, s0', 'mul_f32': 'd, s0, s1', 'add_f32': 'd, s0, s1', 'fmac_f32': 'd, s0, s1', 'dot2acc_f32_f16': 'd, s0, s1', 'dot2acc_f32_bf16': 'd, s0, s1', 'and_b32': 'd, s0, s1', 'add_nc_u32': 'd, s0, s1', 'lshlrev_b32': 'd, s0, s1', 'max_num_f32': 'd, s0, s1', 'cndmask_b32': 'd, s0, s1', 'fmamk_f32': 'd, s0, 0x3f800123, s1', 'fmaak_f32': 'd, s0, s1, 0x3f800123'}
    for x in X:
        for y in X:
            L = []
            for u in range(U // 2):
                a = X[x].replace('d', f"v{16 + 2 * (u % 32)}").replace('s0', 'v1').replace('s1', 'v2'); b = X[y].replace('d', f"v{17 + 2 * (u % 32)}").replace('s0', 'v4').replace('s1', 'v3'); L.append(f"v_dual_{x} {a} :: v_dual_{y} {b}")
            yield f"P:{x}+{y}", U // 2, L
def seqs():
    """whole decode + dot loops for a run of 4 weights: stream words in v1..v4, activations v5..v8 (bytes or f16 pairs), constants v9..v12 / literals, accumulators v13, v14"""
    def S(name, f, nw=4):
        L = []   # six runs interleaved stage by stage (a run's list is split at the '|' marks), so that every result is used at least 6 instructions later
        for g in range(0, 18, 6):
            R = [f(16 + (c % 6) * 10, c) for c in range(g, g + 6)]; st = [[[]] for _ in R]
            for q, r in zip(st, R):
                for l in r: q.append([]) if l == '|' else q[-1].append(l)
            for k in range(max(len(q) for q in st)):
                for q in st: L += q[k] if k < len(q) else []
        return f"S:{name}", 18 * nw, L
    sh = lambda i: (3 - i) * 2
    A = 0xD0474B; AC = [0]
    def D4(h, i): a = acc(i); return f"v_dot4_i32_iu8 v{a}, v{h}, v{5+i}, v{a} neg_lo:[0,1,0]"
    def D2(h, i): a = acc(i); return f"v_dot2_f32_f16 v{a}, v{h}, v{5+i}, v{a}"
    def acc2(i): AC[0] = (AC[0] + 2) % 16; return 80 + (AC[0] & 14) + (1 - (i & 1))
    def acc(i): AC[0] = (AC[0] + 1) % 16; return 80 + AC[0]   # 16 accumulators (rows), so the dot products never wait for each other
    al = lambda b, c: [f"v_alignbit_b32 v{b+8}, v1, v2, {2 + c % 8}", '|']; dots = lambda b: ['|'] + [D4(b + i, i) for i in range(4)]; r4 = range(4)
    mad = lambda m: lambda b, c: al(b, c) + [f"v_bfe_u32 v{b+i}, v{b+8}, {sh(i)}, 16" for i in r4] + ['|'] + [f"v_mad_u32_u24 v{b+i}, v{b+i}, v9, v10" for i in r4] + (['|'] + [f"v_and_b32 v{b+i}, 0x3f3f3f3f, v{b+i}" for i in r4] if m else []) + dots(b)
    yield S('mad', mad(1)); yield S('mad, no mask', mad(0))
    pkb = lambda m: lambda b, c: al(b, c) + [f"v_lshrrev_b32 v{b+i}, {sh(i)}, v{b+8}" for i in range(3)] + ['|', f"v_perm_b32 v{b+4}, v{b}, v{b+1}, 0x01050004", f"v_perm_b32 v{b+5}, v{b+2}, v{b+8}, 0x01050004", '|'] + [f"v_pk_mad_u16 v{b+i}, v{b+i if i < 3 else b+8}, v9, v{b+4+i//2} op_sel:[0,0,{i&1}] op_sel_hi:[0,1,{i&1}]" for i in r4] + (['|'] + [f"v_and_b32 v{b+i}, 0xfcfcfcfc, v{b+i}" for i in r4] if m else []) + dots(b)
    yield S('pkb, masked', pkb(1)); yield S('pkb, no mask', pkb(0))
    # n8: dot8 reads the packed word in place. K 2 / 4: states at offsets 0, 4 (word) and 2, 6 (word >> 2); K 3: a shift for each of three states
    n8 = lambda k3, op: lambda b, c: al(b, c) + ([f"v_lshrrev_b32 v{b+i}, {sh(i)}, v{b+8}" for i in range(3)] if k3 else [f"v_lshrrev_b32 v{b+4}, 2, v{b+8}"]) + ['|'] + [f"v_dot8_i32_iu4 v{b+i}, v{(b + i if i < 3 else b + 8) if k3 else (b + 8 if i & 1 else b + 4)}, v{9 + (i & 1)}, v11 neg_lo:[1,1,0]" for i in r4] + ['|'] + [{'mad': f"v_mad_u32_u24 v{b+i}, v{b+i}, v9, v10", 'pk': f"v_pk_mul_lo_u16 v{b+i}, v{b+i}, v9", 'lo': f"v_mul_lo_u16 v{b+i}.l, v{b+i}.l, v9.l"}[op] for i in r4] + dots(b)
    for k3 in (0, 1):
        for op in ('mad', 'pk', 'lo'): yield S(f"n8 {op}, K {'3' if k3 else '2 / 4'}", n8(k3, op))
    if W == 32:
        def f16(b, c):
            b = 16 + (c % 6) * 10; L = [l for l in mad(0)(b, c)[:-5]]; L = [l.replace('v_mad_u32_u24', 'v_pk_mad_u16').replace(', v9, v10', ', v9, v10 op_sel_hi:[0,1,1]') if 'mad_u32' in l else l.replace('v_bfe_u32', 'v_lshrrev_b32').replace(f", v{b+8}, {sh(i)}, 16", f", {sh(i)}, v{b+8}") if 'bfe' in l else l for i, l in zip([0, 0] + [0, 1, 2, 3] + [0] * 9, L)]
            return L + ['|'] + [f"v_and_b32 v{b+i}, 0x8fff8fff, v{b+i}" for i in r4] + ['|'] + [D2(b + i, i) for i in r4]
        yield S('f16 pair: pk_mad, and, dot2', f16)
def mixes():
    """does a slow instruction leave its issue slots to others? cost of the whole group"""
    ad = lambda n, u: [f"v_add3_u32 v{40 + (u * n + j) % 24}, v1, v2, v3" for j in range(n)]
    for x, t in (('v_sin_f32', 'v1'), ('v_log_f32', 'v1'), ('v_sqrt_f32', 'v1'), ('v_mul_lo_u32', 'v1, v2'), ('v_mul_hi_u32', 'v1, v2'), ('v_qsad_pk_u16_u8', None)):
        for n in (0, 1, 3, 4, 6):
            L = []
            for u in range(16): L += [f"{x} v{16 + u}, {t}" if t else f"v_qsad_pk_u16_u8 v[{16 + 2 * (u % 8)}:{17 + 2 * (u % 8)}], v[4:5], v1, v[6:7]"] + ad(n, u)
            yield f"S:mix {x}+{n}add3", 16, L
    for w in (0,):
        L = []
        for u in range(32): L += [f"v_dot4_i32_iu8 v{16 + u % 16}, v1, v2, v3", f"v_mad_u16 v{40 + u % 16}.l, v1.l, v2.l, v3.l"]
        yield "S:mix dot4+mad_u16", 32, L
HEAD = '.text\n' if W == 32 else '.text\n'
def kern(i, lines):
    b32 = W == 32; cnt = 7   # v0 = local id; out[wave * 4 ..] = start, end, hw id, wave id
    ini = ''.join(f"  v_mov_b32_e32 v{r}, 0x{(0x3c013a5b + r * 0x01010307) & 0xffffffff:x}\n  v_xor_b32_e32 v{r}, v0, v{r}\n" for r in range(1, 100))
    return f""".globl k{i}
.p2align 8
.type k{i},@function
k{i}:
  v_and_b32_e32 v0, 0x3ff, v0
  s_load_b32 s4, s[0:1], 0x8
  s_load_b64 s[2:3], s[0:1], 0x0
  s_wait_kmcnt 0
  s_getreg_b32 s8, hwreg(HW_REG_WAVE_HW_ID1)
{ini}  s_mov_b32 s20, 0x5a5a1234
  s_mov_b32 s21, 0x5a5a1234
  s_mov_b32 vcc_lo, s20
  s_mov_b32 s9, 4
.Lw{i}:
  s_barrier_signal -1
  s_barrier_wait 0xffff
  s_wait_alu 0
  s_getreg_b32 s5, hwreg(HW_REG_SHADER_CYCLES_LO)
  s_mov_b32 s6, s4
.p2align 6
.Ll{i}:
""" + '\n'.join('  ' + l for l in lines) + f"""
  s_add_co_i32 s6, s6, -1
  s_cmp_lg_u32 s6, 0
  s_cbranch_scc1 .Ll{i}
  s_getreg_b32 s7, hwreg(HW_REG_SHADER_CYCLES_LO)
  s_add_co_i32 s9, s9, -1
  s_cmp_lg_u32 s9, 0
  s_cbranch_scc1 .Lw{i}
  v_mov_b32_e32 v1, s5
  v_mov_b32_e32 v2, s7
  v_mov_b32_e32 v3, s8
  v_mov_b32_e32 v4, v13
  v_lshrrev_b32_e32 v5, {5 if b32 else 6}, v0
  v_lshlrev_b32_e32 v5, 4, v5
  v_and_b32_e32 v6, {W - 1}, v0
  v_cmp_eq_u32_e32 {'vcc_lo' if b32 else 'vcc'}, 0, v6
  {'s_and_saveexec_b32 s10, vcc_lo' if b32 else 's_and_saveexec_b64 s[10:11], vcc'}
  global_store_b128 v5, v[1:4], s[2:3]
  s_endpgm
.Lend{i}:
.size k{i}, .Lend{i}-k{i}
.rodata
.p2align 6
.amdhsa_kernel k{i}
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_user_sgpr_count 2
  .amdhsa_kernarg_size 16
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_wavefront_size32 {int(b32)}
  .amdhsa_next_free_vgpr 100
  .amdhsa_next_free_sgpr 32
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_float_denorm_mode_32 3
.end_amdhsa_kernel
.text
"""
def meta(n):
    s = ".amdgpu_metadata\n---\namdhsa.version: [1, 2]\namdhsa.target: amdgcn-amd-amdhsa--gfx1201\namdhsa.kernels:\n"
    for i in range(n): s += f"  - .name: k{i}\n    .symbol: k{i}.kd\n    .kernarg_segment_size: 16\n    .kernarg_segment_align: 8\n    .group_segment_fixed_size: 0\n    .private_segment_fixed_size: 0\n    .wavefront_size: {W}\n    .sgpr_count: 32\n    .vgpr_count: 100\n    .max_flat_workgroup_size: 1024\n    .args:\n      - {{.offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global}}\n      - {{.offset: 8, .size: 4, .value_kind: by_value}}\n"
    return s + "...\n.end_amdgpu_metadata\n"
CC = [CL, '-x', 'assembler', '-target', 'amdgcn-amd-amdhsa', '-mcpu=gfx1201', '-mwavefrontsize64' if W == 64 else '-mno-wavefrontsize64']
def bad(lines):
    """first line of each form tested in one file; -> set of failing line numbers"""
    p = f"{OUT}/try{W}.s"; open(p, 'w').write('\n'.join(lines) + '\n'); r = subprocess.run(CC + ['-c', p, '-o', '/dev/null', '-ferror-limit=0'], capture_output=True, text=True)
    return {int(m.group(1)): m.group(2) for m in re.finditer(r'try\d+\.s:(\d+):\d+: error: (.*)', r.stderr)}
C = []
for t in (isa if len(sys.argv) < 6 else []):
    if SKIP.match(t['n']) or 'SWMMAC' in t['n'] or (t['n'].startswith('V_CMP') and not re.match(r'V_CMP_(LT|EQ)_(U32|I32|U16|F32)$', t['n'])): continue
    C += list(forms(t))
if W == 32 and len(sys.argv) < 6: C += list(pairs())
C += list(seqs()) + list(mixes())
ln, own = [], []
for i, (n, d, L) in enumerate(C):
    for l in dict.fromkeys(L): ln.append(l); own.append(i)
B = bad(ln); badk = {}
for l, e in B.items(): badk.setdefault(own[l - 1], (ln[l - 1], e))
G = [c for i, c in enumerate(C) if i not in badk]
with open(f"{OUT}/rejected{W}.txt", 'w') as f: [f.write(f"{C[i][0]}\t{l}\t{e}\n") for i, (l, e) in sorted(badk.items())]
open(f"{OUT}/k{W}.s", 'w').write(HEAD + ''.join(kern(i, L) for i, (n, d, L) in enumerate(G)) + meta(len(G)))
json.dump([[n, d, len(L)] for n, d, L in G], open(f"{OUT}/k{W}.json", 'w'))
r = subprocess.run(CC + ['-o', f"{OUT}/k{W}.co", f"{OUT}/k{W}.s"], capture_output=True, text=True); print(W, 'forms', len(C), 'kept', len(G), 'link', r.returncode, r.stderr[:1500])
