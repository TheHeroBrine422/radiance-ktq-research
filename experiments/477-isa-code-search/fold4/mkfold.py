#!/usr/bin/env python3
"""mkfold.py w260/fitq_trellis.c fold4.c -- #254's V = 4 encoder with other 32-bit hashes (-hv N, -ctr C): does a repaired low byte lift the 4-weights-per-hash codes?
0 as FITQ (FORMAT.md 6.2)   1 x ^ rot16(x) ^ (x >> 9) before it (FITQ issue #43, option 6)   2 the formula printed in that issue (x * 0x0369D275; q ^ (q >> 4))   3 = 2 with the fold
4 older byte as addend: x * K + (x >> 24)   5 x * K + rot16(x)   6 x ^ (x >> 16) before the multiply   7 x * K + (x >> 16)"""
import sys
t = open(sys.argv[1]).read()
def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a); t = t.replace(a, b)
rep("typedef struct {\n  const CodeDef *cd;", '''static int HV = 0; static double CTR = -1;
static inline __attribute__((always_inline)) uint32_t hashv(uint32_t x, uint32_t K, int hv) {
  uint32_t r1;
  if (hv == 2 || hv == 3) { if (hv == 3) x = x ^ ((x >> 16) | (x << 16)) ^ (x >> 9); r1 = x * 0x0369D275u; return r1 ^ (r1 >> 4); }
  if (hv == 1) x = x ^ ((x >> 16) | (x << 16)) ^ (x >> 9);
  if (hv == 6) x = x ^ (x >> 16);
  r1 = x * K;
  if (hv == 4) r1 += x >> 24;
  if (hv == 5) r1 += (x >> 16) | (x << 16);
  if (hv == 7) r1 += x >> 16;
  return (r1 & SYAV_MASK) * 0x11u + r1;
}
typedef struct {
  const CodeDef *cd;''')
rep("const uint32_t r1 = x * SYAV_K[ph & 3], r = (r1 & SYAV_MASK) * 0x11u + r1;", "const uint32_t r = hashv(x, SYAV_K[ph & 3], HV);")
a = t.index("    const uint32_t base = X0 * SYAV_K[ph];"); b = t.index("  } else {\n    const uint32_t baseA")
body = '''#pragma omp simd
    for (int i = 0; i < nb; i++) {
      const uint32_t r = hashv(X0 + (uint32_t)i, k, H);
      const float e0 = y0 - (float)(int32_t)(r & 255u), e1 = y1 - (float)(int32_t)((r >> 8) & 255u);
      const float e2 = y2 - (float)(int32_t)((r >> 16) & 255u), e3 = y3 - (float)(int32_t)(r >> 24);
      d[i] = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
    } break;
'''
t = t[:a] + "    const uint32_t k = SYAV_K[ph];\n    switch (HV) {\n" + "".join(f"    case {h}: {{ enum {{ H = {h} }};\n{body}    }}\n" for h in range(8)) + "    }\n" + t[b:]
rep("C->centre = (float)(cd->centre256 / 256.0);", "C->centre = CTR >= 0 ? (float)CTR : (float)(cd->centre256 / 256.0);")
rep('else if (ARG("-bk")) bk = atoi(argv[++i]);', 'else if (ARG("-bk")) bk = atoi(argv[++i]); else if (ARG("-hv")) HV = atoi(argv[++i]); else if (ARG("-ctr")) CTR = atof(argv[++i]);')
open(sys.argv[2], "w").write(t)
