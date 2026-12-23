// core.h (w490): programs (up to three ops and a terminal), their value tables, and the two fast scores.
#pragma once
#include "ops.h"
#include <vector>
#include <string>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <thread>
#include <atomic>
using std::vector; using std::string;
static int LB = 16;   // state bits
static bool PLAIN = getenv("PLAIN") != nullptr;   // PLAIN=1: only the form the n8 kernel takes as it is: state in place, no reversed stream, all four bytes, unsigned, no third constant in the first step
// terminals: value(t) and what it costs in instructions a weight besides the ops. D4/D4S: byte dot product (each byte +-1 or 0). D8: eight nibbles, two dot products
// (x is split in two 4-bit parts). F2 / B2: dot2 on halves read as f16 / bf16. E8 / G8: dot4 on bytes read as fp8 (e4m3) / bf8 (e5m2), two dot products.
// I16 / F16 / B16H: one half as int16 / f16 (a multiply-add). I24: low 24 bits, signed. F32: the word as f32.
enum Tm { D4, D4S, D8, D8S, F2, B2, E8, G8, I16, F16, I24, F32, TM_N };
static const char *TMN[] = {"D4", "D4S", "D8", "D8S", "F2", "B2", "E8", "G8", "I16", "F16", "I24", "F32"}; static const int TMC[] = {1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 1, 1};
// wires: C constant, U state, S own-bytes word (one v_perm for two weights), T1, T2
enum Wr { WC, WU, WS, W1, W2, W3 };
struct Step { int op = -1; u8 w[3] = {0, 0, 0}, old = WC, dsel = 0; u8 sel[3] = {2, 2, 2}; u32 k[3] = {0, 0, 0}; };
struct Prog { int n = 0; Step s[3]; u8 term = D4; u8 up = 0, rev = 0; u8 tw = 0xF, ts = 0; u8 sty = 0, sdx = 0; };   // up: state shifted left by 4 up; rev: bit-reversed stream; tw / ts: terminal byte weights, bit j = byte j used / negated; sty: bytes of S; sdx: S = byte at another offset (ab)
static inline u32 rng32(u64 &s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (u32)(s >> 32); }
static u32 kconst(char r, u64 &g) {
  auto R = [&]() { return rng32(g); }; auto rep = [](u32 b) { return b * 0x01010101u; };
  switch (r) {
    case 'm': return R() & 0xFFFFFF; case 'M': case 'h': return R(); case 'a': return R() % 5 == 0 ? 0 : R();
    case 'k': { static const u8 B[] = {0x3f, 0x7f, 0x1f, 0xfc, 0xfe, 0xf8, 0x0f, 0xf0, 0xff, 0xe0, 0x7e, 0x3e, 0x8f, 0x87, 0x9f, 0x83}; const int q = R() % 6; if (q < 2) return rep(B[R() % 16]); if (q == 2) { u32 v = 0; for (int j = 0; j < 4; j++) v = v << 8 | B[R() % 16]; return v; } if (q == 3) { const u32 e = R() % 32, m = R() % 3 == 0 ? R() & 0x3FF : 0x3FF, w = (R() & 0x8000) | e << 10 | m | (R() & 1 ? 0x8000 : 0); return w | w << 16; } if (q == 4) { const u32 e = R() % 16, w = (R() & 1 ? 0x8000 : 0) | e << 7 | 0x7F; return w | w << 16; } return R() % 2 ? R() : rep(R() & 255); }
    case 's': return R() % 32; case 'w': return 1 + R() % 31;
    case 'p': { u32 v = 0; for (int j = 0; j < 4; j++) { const u32 q = R() % 16; v = v << 8 | (q < 12 ? q & 7 : q < 14 ? 8 + R() % 4 : 12 + (R() & 1)); } return v; }
    case 'd': { const int q = R() % 4; if (q == 0) return 0x01010101; if (q == 1) { u32 v = 0; for (int j = 0; j < 4; j++) v = v << 8 | (1u << (R() % 8)); return v; } return R(); }
    case 'q': return R() % 3 ? R() : R() & 0xFFFF; case 'g': { const float f = (float)((R() & 0xFFFF) / 32768. - 1) * exp2f((float)(int)(R() % 24) - 8); return f2u(f); } case 'e': { const u32 a = (R() & 0x83FF) | (10 + R() % 12) << 10, b = (R() & 0x83FF) | (10 + R() % 12) << 10; return a | b << 16; }
  } return 0;
}
static inline bool sel16(int op) { return OI[op].t == T16 || OI[op].t == TPK || op == O_FMAMIX; }
static void randstep(Step &s, u64 &g) { const OpInfo &I = OI[s.op]; for (int i = 0; i < I.ar; i++) { s.k[i] = kconst(I.role[i], g); if (sel16(s.op)) { const u32 q = rng32(g) & 7; s.sel[i] = s.w[i] == WC ? 2 : s.w[i] == WS ? (q & 1) * 3 : q < 3 ? 0 : q < 5 ? 2 : q == 5 ? 1 : 3; } } s.dsel = rng32(g) & 1; if (s.op == O_PERM && s.w[2] == WC) s.k[2] = kconst('p', g); }
static const u8 UP[] = {0, 0, 0, 0, 0, 0, 16, 16};   // a clean window at bit 0 or 16 costs one shift / bit-field extract; other places would cost a second instruction (stage 0 of 12-22 still allowed 4, 8, 12: s1climb repairs those)
static bool usesU32(const Prog &p) { for (int i = 0; i < p.n; i++) for (int j = 0; j < OI[p.s[i].op].ar; j++) if (p.s[i].w[j] == WU) return true; return false; }
static void plainfix(Prog &p) { p.up = p.rev = 0; p.tw = 15; p.ts = 0; p.term = D4; p.sty = 0; p.s[0].k[2] = 0; if (LB < 32) for (int j = 0; j < 2; j++) if (p.s[0].w[j] == WC) p.s[0].k[j] &= (1u << (LB + 3) / 4 * 4) - 1; }
static void randmisc(Prog &p, u64 &g) { if (PLAIN) { plainfix(p); return; } p.up = UP[rng32(g) & 7]; p.rev = rng32(g) & 1; p.tw = 15; p.ts = 0; if (rng32(g) % 4 == 0) p.ts = rng32(g) & 15; if (rng32(g) % 12 == 0) p.tw = rng32(g) & 15; if (!p.tw) p.tw = 15; p.sty = rng32(g) % (LB > 16 ? 9 : 5); }
static void randprog(Prog &p, u64 &g) { for (int i = 0; i < p.n; i++) randstep(p.s[i], g); randmisc(p, g); }
static u32 mutk(char r, u32 k, u64 &g) {
  const u32 q = rng32(g) % 10; auto R = [&]() { return rng32(g); };
  switch (r) { case 's': return (k + (q < 5 ? 1 : q < 9 ? 31 : R())) & 31; case 'w': return 1 + (k + (q < 5 ? 0 : 29)) % 31; case 'p': { const int j = R() % 4; return (k & ~(255u << (8 * j))) | (kconst('p', g) & (255u << (8 * j))); }
    case 'k': { if (q < 3) return kconst('k', g); if (q < 6) { const int j = R() % 4; return (k & ~(255u << (8 * j))) | (kconst('k', g) & (255u << (8 * j))); } if (q < 7) { const u32 f = 0x01010101u << (R() % 8); return k ^ f; } if (q < 8) return k ^ 0x00010001u << (R() % 16); return k ^ 1u << (R() % 32); }
    case 'm': return (q < 6 ? k ^ 1u << (R() % 24) : q < 8 ? k + (R() % 512) - 256 : q < 9 ? k ^ (R() & (0xFFFFFFu >> (R() % 20))) : R()) & 0xFFFFFF;
    default: return q < 6 ? k ^ 1u << (R() % 32) : q < 7 ? k + (R() % 512) - 256 : q < 8 ? k ^ (R() & (~0u >> (R() % 28))) : q < 9 ? k ^ (R() & 0xFFFF) << 16 : kconst(r, g); }
}
static string ser(const Prog &p) { char b[512]; int n = snprintf(b, sizeof b, "%d,%d,%d,%d,%d,%d,%d,%d", p.n, p.term, p.up, p.rev, p.tw, p.ts, p.sty, p.sdx); for (int i = 0; i < p.n; i++) { const Step &s = p.s[i]; n += snprintf(b + n, sizeof b - n, "/%d,%d,%d,%d,%d,%d,%d,%d,%d,%x,%x,%x", s.op, s.w[0], s.w[1], s.w[2], s.old, s.dsel, s.sel[0], s.sel[1], s.sel[2], s.k[0], s.k[1], s.k[2]); } return b; }
static void mutate1(Prog &p, u64 &g) {
  const u32 q = rng32(g) % 16;
  if (q == 0) p.up = UP[rng32(g) & 7]; else if (q == 1) p.rev ^= 1; else if (q == 2 && (p.term == D4 || p.term == D4S)) { if (rng32(g) % 3) p.ts ^= 1 << (rng32(g) & 3); else { p.tw ^= 1 << (rng32(g) & 3); if (!p.tw) p.tw = 15; } } else if (q == 3) p.sty = rng32(g) % (LB > 16 ? 9 : 5);
  else { Step &s = p.s[rng32(g) % p.n]; const OpInfo &I = OI[s.op]; int c[3], nc = 0; for (int i = 0; i < I.ar; i++) if (s.w[i] == WC && I.role[i] != 'x') c[nc++] = i;
    if (sel16(s.op) && (nc == 0 || rng32(g) % 5 == 0)) { const int i = rng32(g) % I.ar; if (s.w[i] != WC) s.sel[i] = s.w[i] == WS ? s.sel[i] ^ 3 : rng32(g) & 3; else if (I.t == T16) s.dsel ^= 1; } else if (nc) { const int i = c[rng32(g) % nc]; s.k[i] = mutk(I.role[i], s.k[i], g); } }
}
static void mutate(Prog &p, u64 &g) { if (!PLAIN) { mutate1(p, g); return; } const string a = ser(p); for (int i = 0; i < 40; i++) { mutate1(p, g); plainfix(p); if (ser(p) != a) return; } }
// ---- states and evaluation
struct States { vector<u32> u, ur; int n = 0; void set(const vector<u32> &x) { u = x; n = (int)x.size(); ur.resize(n); for (int i = 0; i < n; i++) ur[i] = rev32(x[i]) >> (32 - LB); } };
struct Buf { vector<u32> U, S, T[3]; vector<float> v; vector<i16> q; void init(int n) { U.resize(n); S.resize(n); for (auto &t : T) t.resize(n); v.resize(n); q.resize(n); } };
static inline float fp8(u32 b) { const u32 e = b >> 3 & 15, m = b & 7; const float a = e ? (float)(8 + m) * exp2f((float)e - 1) : (float)m; return b & 128 ? -a : a; } static inline float bf8(u32 b) { const u32 e = b >> 2 & 31, m = b & 3; const float a = e == 31 ? NAN : e ? (float)(4 + m) * exp2f((float)e - 1) : (float)m; return b & 128 ? -a : a; }
static float FP8T[256], BF8T[256]; static struct IniT { IniT() { for (int i = 0; i < 256; i++) FP8T[i] = fp8(i), BF8T[i] = (i >> 2 & 31) == 31 ? 1e30f : bf8(i); } } initT;
// run a program on st; b.v = the values. kn: for sdx, the bits read by the next position (S's byte sits that much lower)
static void values(const Prog &p, const States &st, Buf &b, int n, int sshift = 8) {
  const u32 *src = p.rev ? st.ur.data() : st.u.data(); const int up = p.up; u32 *U = b.U.data(); for (int i = 0; i < n; i++) U[i] = src[i] << (up == 16 ? 32 - LB : up);
  bool us = false; for (int i = 0; i < p.n; i++) for (int j = 0; j < 3; j++) us |= p.s[i].w[j] == WS; if (us) { const int ty = p.sty, sh = p.sdx ? sshift : 8; u32 *S = b.S.data(); for (int i = 0; i < n; i++) { const u32 o = src[i] >> sh & 255, lo = src[i] & 255, o2 = src[i] >> 12 & 255, o3 = src[i] >> 16 & 255; const u32 s = ty == 5 ? (o | o2 << 8) : ty == 6 ? (o | o3 << 8) : ty == 7 ? (o3 | lo << 8) : ty == 8 ? (o3 | o << 8) : o | (ty == 1 ? o << 8 : ty == 2 ? lo << 8 : ty == 3 ? (o >> 7) * 0xFF00 : ty == 4 ? 0xFF00 : 0); S[i] = s | s << 16; } }
  const u32 *W[6] = {0, U, b.S.data(), b.T[0].data(), b.T[1].data(), b.T[2].data()};
  for (int i = 0; i < p.n; i++) { const Step &s = p.s[i]; Opd o[3]; for (int j = 0; j < 3; j++) o[j] = {W[s.w[j]], s.k[j], s.sel[j]}; static const vector<u32> zero((size_t)1 << std::max(LB, 16), 0); exec(s.op, b.T[i].data(), o[0], o[1], o[2], s.old == WC ? zero.data() : W[s.old], s.dsel, n); }
  const u32 *t = b.T[p.n - 1].data(); float *v = b.v.data();
  switch (p.term) {
    case D4: { u32 add = 0, m = 0; for (int j = 0; j < 4; j++) { if (p.tw >> j & 1) m |= 255u << (8 * j); if (p.ts >> j & 1) add |= 255u << (8 * j); } for (int i = 0; i < n; i++) { const u32 h = (t[i] ^ add) & m; const u32 e = (h & 0x00FF00FF) + (h >> 8 & 0x00FF00FF); v[i] = (float)(int)((e & 0xFFFF) + (e >> 16)); } } break;
    case D4S: { u32 add = 0x80808080u, m = 0; for (int j = 0; j < 4; j++) { if (p.tw >> j & 1) m |= 255u << (8 * j); if (p.ts >> j & 1) add ^= 255u << (8 * j); } for (int i = 0; i < n; i++) { const u32 h = (t[i] ^ add) & m; const u32 e = (h & 0x00FF00FF) + (h >> 8 & 0x00FF00FF); v[i] = (float)(int)((e & 0xFFFF) + (e >> 16)); } } break;
    case D8: case D8S: { const u32 x = p.term == D8S ? 0x88888888u : 0; for (int i = 0; i < n; i++) { const u32 h = t[i] ^ x; u32 e = (h & 0x0F0F0F0F) + (h >> 4 & 0x0F0F0F0F); e = (e & 0x00FF00FF) + (e >> 8 & 0x00FF00FF); v[i] = (float)(int)((e & 0xFFFF) + (e >> 16)); } } break;
    case F2: { const float s = p.ts & 1 ? -1.f : 1.f; for (int i = 0; i < n; i++) v[i] = h2f(t[i]) + s * h2f(t[i] >> 16); } break; case B2: { const float s = p.ts & 1 ? -1.f : 1.f; for (int i = 0; i < n; i++) v[i] = u2f(t[i] << 16) + s * u2f(t[i] & 0xFFFF0000u); } break;
    case E8: for (int i = 0; i < n; i++) v[i] = FP8T[t[i] & 255] + FP8T[t[i] >> 8 & 255] + FP8T[t[i] >> 16 & 255] + FP8T[t[i] >> 24]; break; case G8: for (int i = 0; i < n; i++) v[i] = BF8T[t[i] & 255] + BF8T[t[i] >> 8 & 255] + BF8T[t[i] >> 16 & 255] + BF8T[t[i] >> 24]; break;
    case I16: { const int s = (p.ts & 1) * 16; for (int i = 0; i < n; i++) v[i] = (float)s16(t[i] >> s); } break; case F16: { const int s = (p.ts & 1) * 16; for (int i = 0; i < n; i++) v[i] = h2f(t[i] >> s); } break; case I24: for (int i = 0; i < n; i++) v[i] = (float)s24(t[i]); break; case F32: for (int i = 0; i < n; i++) v[i] = u2f(t[i]); break;
  }
}
static bool structsame(const Prog &a, const Prog &b) { if (a.n != b.n || a.term != b.term) return false; for (int i = 0; i < a.n; i++) if (a.s[i].op != b.s[i].op || memcmp(a.s[i].w, b.s[i].w, 3) || a.s[i].old != b.s[i].old) return false; return true; }
static string sname(const Prog &p) { string r; static const char *wn = "CUS123"; for (int i = 0; i < p.n; i++) { r += OI[p.s[i].op].n; r += '('; for (int j = 0; j < OI[p.s[i].op].ar; j++) r += wn[p.s[i].w[j]]; if (OI[p.s[i].op].t == T16 && p.s[i].op != O_MADU32U16 && p.s[i].op != O_MADI32I16) { r += '|'; r += wn[p.s[i].old]; } r += ")"; r += i + 1 < p.n ? ">" : ">"; } return r + TMN[p.term] + (p.sdx ? "~ab" : ""); }
static bool des(const char *l, Prog &p) { int a[8]; int k = 0; p = Prog(); if (sscanf(l, "%d,%d,%d,%d,%d,%d,%d,%d%n", a, a + 1, a + 2, a + 3, a + 4, a + 5, a + 6, a + 7, &k) != 8) return false; p.n = a[0]; p.term = a[1]; p.up = a[2]; p.rev = a[3]; p.tw = a[4]; p.ts = a[5]; p.sty = a[6]; p.sdx = a[7]; l += k; for (int i = 0; i < p.n; i++) { int q[9]; u32 c[3]; if (sscanf(l, "/%d,%d,%d,%d,%d,%d,%d,%d,%d,%x,%x,%x%n", q, q + 1, q + 2, q + 3, q + 4, q + 5, q + 6, q + 7, q + 8, c, c + 1, c + 2, &k) != 12) return false; Step &s = p.s[i]; s.op = q[0]; for (int j = 0; j < 3; j++) s.w[j] = q[1 + j], s.sel[j] = q[6 + j], s.k[j] = c[j]; s.old = q[4]; s.dsel = q[5]; l += k; } return true; }
// ---- score 1: value distribution + one-step branch / merge closeness, on a sample of states
static const int NQ = 512; static const float QS = 56.f;   // table grid: sd / 56
struct Rate1 { double K, sc, D; int k; vector<float> W; vector<float> px, sh; vector<float> G; double cd, cm; };
static double scof(double K) { static const double ks[] = {1, 1.5, 2, 2.5, 3, 3.5, 4, 5}, s[] = {.88, .965, 1.005, 1.035, 1.05, 1.07, 1.08, 1.115}; int i = 0; while (i < 7 && ks[i] < K - 1e-9) i++; return s[i]; }
static void rate1(Rate1 &R, double K, double cd, double cm) {
  R.K = K; R.k = (int)K; R.sc = scof(K); R.D = pow(4., -K); R.cd = cd; R.cm = cm; const int nx = 64; R.W.assign((size_t)nx * NQ, 0); R.px.resize(nx); R.sh.resize(nx); double z = 0; const double b = 1 / (2 * R.D);
  for (int x = 0; x < nx; x++) { const double X = -4.2 + 8.4 * x / (nx - 1); R.px[x] = exp(-X * X / 2); z += R.px[x]; double e0 = 1e9; for (int q = 0; q < NQ; q++) { const double d = X - (q - NQ / 2) / QS * R.sc; e0 = std::min(e0, d * d * b); } R.sh[x] = (float)e0; for (int q = 0; q < NQ; q++) { const double d = X - (q - NQ / 2) / QS * R.sc; R.W[(size_t)x * NQ + q] = (float)exp(e0 - d * d * b); } } for (auto &p : R.px) p /= z;
  const double T = 2 * R.D; const int gx = 321; vector<double> m(gx, 0), p(gx); vector<float> w((size_t)gx * NQ); double hz = 0; for (int q = 0; q < NQ; q++) { const double v = (q - NQ / 2) / QS; hz += exp(-v * v / 2); }
  double pz = 0; for (int x = 0; x < gx; x++) { const double X = -5 + x * 10. / (gx - 1); p[x] = exp(-X * X / 2); pz += p[x]; for (int q = 0; q < NQ; q++) { const double v = (q - NQ / 2) / QS, d = X - v * R.sc; w[(size_t)x * NQ + q] = (float)exp(-d * d / (2 * T)); m[x] += exp(-v * v / 2) / hz * w[(size_t)x * NQ + q]; } }
  R.G.assign((size_t)NQ * NQ, 0); vector<float> A((size_t)gx * NQ); for (int x = 0; x < gx; x++) { const float f = m[x] > 1e-9 ? (float)(sqrt(p[x] / pz) / m[x]) : 0; for (int q = 0; q < NQ; q++) A[(size_t)x * NQ + q] = w[(size_t)x * NQ + q] * f; } for (int x = 0; x < gx; x++) for (int i = 0; i < NQ; i++) { const float a = A[(size_t)x * NQ + i]; if (a > 1e-12f) { float *g = &R.G[(size_t)i * NQ]; const float *c = &A[(size_t)x * NQ]; for (int j = 0; j < NQ; j++) g[j] += a * c[j]; } }
}
static double marg(const Rate1 &R, const float *h) { double t = 0; const int nx = (int)R.px.size(); for (int x = 0; x < nx; x++) { float m = 0; const float *w = &R.W[(size_t)x * NQ]; for (int j = 0; j < NQ; j++) m += h[j] * w[j]; t -= R.px[x] * (logf(m + 1e-20f) - R.sh[x]); } return (t - (R.K * log(2.) + .5)) / log(2.); }
// the sample: NB blocks of 16 successors (branch) and NB of 16 predecessors (merge), of random memories
struct Samp { States st; int nb; vector<u16> pi, pj; vector<int> off; vector<int> rk; };   // pairs per block for rates k = 2, 3, 4 (1.. 5)
struct Eval1 { Samp S; Buf b; vector<Rate1> R; vector<vector<std::pair<u8, u8>>> pr; int NB = 256; vector<u32> perm;
  void init(const vector<double> &Ks, u64 seed, const vector<double> &cd, const vector<double> &cm) { R.resize(Ks.size()); for (size_t i = 0; i < Ks.size(); i++) rate1(R[i], Ks[i], cd[i], cm[i]); vector<u32> s; std::mt19937 g(seed); for (int i = 0; i < NB; i++) { const u32 m = g() & ((1u << (LB - 4)) - 1); for (u32 r = 0; r < 16; r++) s.push_back(m << 4 | r); } for (int i = 0; i < NB; i++) { const u32 m = g() & ((1u << (LB - 4)) - 1); for (u32 r = 0; r < 16; r++) s.push_back(r << (LB - 4) | m); } S.st.set(s); b.init((int)s.size());
    pr.resize(Ks.size()); for (size_t i = 0; i < Ks.size(); i++) { const int k = R[i].k; vector<std::pair<u8, u8>> P, M; for (int a = 0; a < 16; a++) for (int c = a + 1; c < 16; c++) if (k >= 4 || a >> k == c >> k) P.push_back({(u8)a, (u8)c}); std::shuffle(P.begin(), P.end(), g); if (P.size() > 28) P.resize(28); pr[i] = P; } }
  // -> fills sc[r]; false = rejected by the value distribution at every rate
  bool eval(const Prog &p, float *sc, const float *cut = 0) {
    const int n = S.st.n; values(p, S.st, b, n); const float *v = b.v.data(); const int nr = (int)R.size(); for (int r = 0; r < nr; r++) sc[r] = 9;
    double s = 0, s2 = 0; for (int i = 0; i < n; i++) s += v[i]; const float mu = (float)(s / n); if (!std::isfinite(mu)) return false; float a2 = 0, a4 = 0; for (int i = 0; i < n; i++) { const float d = v[i] - mu; a2 += d * d; } s2 = a2 / n; if (!(s2 > 0) || !std::isfinite(s2)) return false; const float is = (float)(1 / sqrt(s2)); for (int i = 0; i < n; i++) { float d = (v[i] - mu) * is; d *= d; a4 += d * d; } const double ku = a4 / n - 3; if (!(ku > -.8 && ku < 1.2)) return false;
    i16 *q = b.q.data(); const float f = is * QS; for (int i = 0; i < n; i++) { int z = (int)lrintf((v[i] - mu) * f) + NQ / 2; q[i] = (i16)std::clamp(z, 0, NQ - 1); } alignas(64) float h[NQ]; alignas(64) int hc[NQ]; memset(hc, 0, sizeof hc); for (int i = 0; i < n; i++) hc[q[i]]++; for (int i = 0; i < NQ; i++) h[i] = hc[i] / (float)n;
    bool any = false; for (int r = 0; r < nr; r++) { const double m = marg(R[r], h); if (m > .05 || (cut && m > cut[r] + .03)) continue; any = true; const float *G = R[r].G.data(); const int k = R[r].k; double d = 0, g = 0; const auto &P = pr[r]; const int np = (int)P.size();
      // merge blocks: states r << 12 | m; two states merge at rate k when they share the low 16 - k bits
      for (int c = 0; c < NB; c++) { const i16 *z = q + 16 * c, *y = q + 16 * (NB + c); float D = 0, M = 0; for (int e = 0; e < np; e++) { D += G[(size_t)z[P[e].first] * NQ + z[P[e].second]]; } for (int e = 0; e < np; e++) { const int A = mm(P[e].first, k), B = mm(P[e].second, k); M += G[(size_t)y[A] * NQ + y[B]]; } d += D; g += M; }
      const double N = (double)NB * np; sc[r] = (float)(m + R[r].cd * log(d / N + 1e-9) + R[r].cm * log(g / N + 1e-9)); }
    return any; }
  static inline int mm(int a, int k) { return k >= 4 ? a : ((a & ((1 << k) - 1)) << (4 - k)) | (a >> k); }   // in the block index r = top 4 state bits: the pair differs in the top k of them only
};
