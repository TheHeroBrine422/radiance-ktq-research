#include "core.h"
#include "api.h"
#include <chrono>
static Eval1 E; static vector<Prog> PR;
enum { GD8U, GD8I, GD8UI, GMAD24, GAND, GXOR, GPKMAD, GALIGNBIT, GD4U, GD4I, GD4UI, GBFI, GXAD, GLSHLADD, GMUL24, GSAD8, GXOR3, GADD3, GMADI24, GPKMUL };
static int gop(int o) { switch (o) { case O_DOT8U: return GD8U; case O_DOT8I: return GD8I; case O_DOT8UI: return GD8UI; case O_MAD24: return GMAD24; case O_AND: return GAND; case O_XOR: return GXOR; case O_PKMAD: return GPKMAD; case O_ALIGNBIT: return GALIGNBIT; case O_DOT4U: return GD4U; case O_DOT4I: return GD4I; case O_DOT4UI: return GD4UI; case O_BFI: return GBFI; case O_XAD: return GXAD; case O_LSHLADD: return GLSHLADD; case O_MULLO24: return GMUL24; case O_SADU8: return GSAD8; case O_XOR3: return GXOR3; case O_ADD3: return GADD3; case O_MADI24: return GMADI24; case O_PKMUL: return GPKMUL; } abort(); }
void sc_init(Tabs &t) {
  LB = 16; E.init({2, 3, 4}, 5, {.012, .011, .010}, {.012, .009, .010}); t.st = E.S.st.u; t.str = E.S.st.ur; t.pa.assign(168, 0); t.pb.assign(168, 0);
  for (int r = 0; r < 3; r++) { const Rate1 &R = E.R[r]; t.W.insert(t.W.end(), R.W.begin(), R.W.end()); t.G.insert(t.G.end(), R.G.begin(), R.G.end()); t.px.insert(t.px.end(), R.px.begin(), R.px.end()); t.sh.insert(t.sh.end(), R.sh.begin(), R.sh.end()); t.K[r] = (float)R.K; t.k[r] = R.k; t.cd[r] = (float)R.cd; t.cm[r] = (float)R.cm; t.np[r] = (int)E.pr[r].size();
    for (int e = 0; e < t.np[r]; e++) { t.pa[r * 28 + e] = E.pr[r][e].first; t.pb[r * 28 + e] = E.pr[r][e].second; t.pa[84 + r * 28 + e] = Eval1::mm(E.pr[r][e].first, R.k); t.pb[84 + r * 28 + e] = Eval1::mm(E.pr[r][e].second, R.k); } } }
void sc_random(int n, uint64_t seed, vector<GProg> &out) {
  static const int A[] = {O_DOT8U, O_DOT8I, O_DOT8UI, O_MAD24, O_XOR, O_PKMAD, O_ALIGNBIT, O_DOT4U, O_DOT4I, O_DOT4UI, O_BFI, O_XAD, O_LSHLADD, O_MULLO24, O_SADU8, O_XOR3, O_ADD3, O_MADI24, O_PKMUL}, B[] = {O_MAD24, O_MAD24, O_PKMAD, O_AND, O_XAD, O_MADI24, O_PKMUL};
  u64 g = seed; PR.resize(n); out.assign(n, GProg());
  for (int i = 0; i < n; i++) { Prog p; p.n = 2; p.s[0].op = A[rng32(g) % 19]; p.s[1].op = B[rng32(g) % 7]; p.term = rng32(g) & 1 ? D4 : D4S;
    const int a0 = OI[p.s[0].op].ar, a1 = OI[p.s[1].op].ar; p.s[0].w[rng32(g) % std::min(a0, 2)] = WU; if (a0 == 3 && rng32(g) % 4 == 0) p.s[0].w[2] = WU; p.s[1].w[rng32(g) % a1] = W1; if (p.s[1].op != O_AND && rng32(g) % 4 == 0) { const int j = rng32(g) % a1; if (p.s[1].w[j] == WC) p.s[1].w[j] = WU; }
    if (p.s[0].op == O_LSHLADD) p.s[0].w[0] = WU, p.s[0].w[1] = WC; if (p.s[0].op == O_ALIGNBIT) p.s[0].w[2] = WC;
    randprog(p, g); PR[i] = p; GProg &q = out[i]; q.n = 2; q.term = p.term; q.up = p.up == 16 ? 32 - LB : p.up; q.rev = p.rev; q.tw = p.tw; q.ts = p.ts;
    for (int j = 0; j < 2; j++) { const Step &s = p.s[j]; q.s[j] = {(u32)gop(s.op), s.w[0], s.w[1], s.w[2], s.k[0], s.k[1], s.k[2], (u32)(s.sel[0] | s.sel[1] << 2 | s.sel[2] << 4)}; } } }
double sc_cpu(int n, float *out) { const auto t = std::chrono::steady_clock::now(); for (int i = 0; i < n; i++) E.eval(PR[i], out + 3 * i); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
void sc_table(const char *ser, int L, vector<float> &v) { LB = L; const u32 S = 1u << L; vector<u32> a(S); for (u32 i = 0; i < S; i++) a[i] = i; States st; st.set(a); Buf b; b.init(S); Prog p; if (!des(ser, p)) abort(); values(p, st, b, S); v = b.v; }
