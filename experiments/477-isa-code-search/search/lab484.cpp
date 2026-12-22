// lab484.cpp (w484, INDEX #471) -- a small shared library for the structure experiments: K_eff of any value table through
// #343's exact encoder (trellis355.h, unchanged) and the pair scores that explain it. Driven from lab484.py by ctypes.
//   g++ -O3 -march=native -std=c++17 -shared -fPIC -o liblab484.so lab484.cpp
#include "trellis355.h"
extern "C" {
// per-tile D of `ntab` tables (int16 [ntab][P or 1][2^L]) on tiles first..first+nt-1 of stream `seed` (cs355's tile seeds).
// pat = bits a step ("2,3"); scale[tab] multiplies qs[tab]. tv: tables differ by step phase (table index t % tv).
void lab_keff(const int16_t *tab, int ntab, int tv, const double *qs, const double *scale, int L, const char *pat, long seed, long first, int nt, double *D) {
  const size_t S = (size_t)1 << L;
  for (int c = 0; c < ntab; c++) {
    Cfg C; C.L = L; C.V = 1; C.N = 256; C.T = 256; setpat(C, pat); C.S = S; C.qs = (float)qs[c]; C.cb = tab + (size_t)c * tv * S;
    Work W; W.init(C);
    for (int i = 0; i < nt; i++) {
      u64 rs = (u64)seed * 1000003ULL + (u64)(first + i) * 7919ULL + 17; float xo[256]; for (auto &v : xo) v = (float)gauss(&rs);
      if (tv == 1) { D[(size_t)c * nt + i] = encode_tile(C, W, xo, scale[c], nullptr); continue; }
      // time-varying tables: the same two passes, the table chosen by the tile position's phase
      const double f = scale[c] * C.qs; const int T = 256; const size_t Mmax = (size_t)1 << (L - C.kmin); u32 cc = 0; double d2 = 0;
      for (int ps = 0; ps < 2; ps++) {
        float *cur = W.c0.data(), *nw = W.c1.data(); u8 *bp = W.bp.data(); const size_t Mp = (size_t)1 << (L - C.k(0));
        const int roll = ps == 0 ? T / 2 : 0;
        if (ps == 0) for (size_t m = 0; m < Mp; m++) cur[m] = 0; else { for (size_t m = 0; m < Mp; m++) cur[m] = 1e30f; cur[cc] = 0; }
        for (int t = 0; t < T; t++) { Cfg E = C; E.cb = C.cb + (size_t)((t + roll) % tv) * S;
          exact_step_dispatch(E, C.k(t), cur, nw, bp + (size_t)t * Mmax, C.Wn(t), (float)(xo[(t + roll) % T] / f), 0.f); std::swap(cur, nw); }
        const size_t Mf = (size_t)1 << C.Wn(T - 1); size_t me = cc; if (ps == 0) { me = 0; for (size_t m = 1; m < Mf; m++) if (cur[m] < cur[me]) me = m; }
        size_t m = me; const int stop = ps == 0 ? T / 2 : 0;
        for (int t = T - 1; t >= stop; t--) { const u32 s = ((u32)bp[(size_t)t * Mmax + m] << C.Wn(t)) | (u32)m;
          if (ps == 1) { const double a = f * (double)C.cb[(size_t)(t % tv) * S + s] - xo[t]; d2 += a * a; } m = s >> C.k(t); }
        if (ps == 0) cc = (u32)m; else if (m != cc) d2 = 1e9;
      }
      D[(size_t)c * nt + i] = d2 / 256;
    }
  }
}

// Pair scores. v: values on the reconstruction scale (float [2^L]); g(a, b) = E_x[w(x-a) w(x-b) / m(x)^2] on a grid, w = exp(-(x-v)^2 / 2T).
// div1: states sharing the older L - k bits with different newest symbols; mrg1: sharing the newer L - k bits; div2 / mrg2: the two-step
// versions (first / last symbol different, everything else free). Each is the mean of g (products of g) over the pairs, 1 = as independent.
struct G { int n; double lo, st; std::vector<float> g; float at(float a, float b) const { int i = (int)((a - lo) / st + 0.5), j = (int)((b - lo) / st + 0.5);
  i = i < 0 ? 0 : i >= n ? n - 1 : i; j = j < 0 ? 0 : j >= n ? n - 1 : j; return g[(size_t)i * n + j]; } };
static void build_g(G &G_, const float *v, size_t S, double T) {
  G_.n = 256; G_.lo = -4.6; G_.st = 9.2 / 255; const int n = G_.n; std::vector<double> h(n, 0);
  for (size_t s = 0; s < S; s++) { int i = (int)((v[s] - G_.lo) / G_.st + 0.5); i = i < 0 ? 0 : i >= n ? n - 1 : i; h[i] += 1.0 / S; }
  const int nx = 321; std::vector<double> wm((size_t)nx * n), m(nx, 0), px(nx);
  for (int x = 0; x < nx; x++) { const double X = -5 + x * 10.0 / (nx - 1); px[x] = exp(-X * X / 2) / sqrt(2 * M_PI) * 10.0 / (nx - 1);
    for (int i = 0; i < n; i++) { const double d = X - (G_.lo + i * G_.st); wm[(size_t)x * n + i] = exp(-d * d / (2 * T)); m[x] += h[i] * wm[(size_t)x * n + i]; } }
  G_.g.assign((size_t)n * n, 0);
  for (int i = 0; i < n; i++) for (int j = i; j < n; j++) { double a = 0; for (int x = 0; x < nx; x++) if (m[x] > 1e-12) a += px[x] * wm[(size_t)x * n + i] * wm[(size_t)x * n + j] / (m[x] * m[x]); G_.g[(size_t)i * n + j] = G_.g[(size_t)j * n + i] = (float)a; }
}
void lab_pair(const float *v, int L, int k, double T, int two, double *out) {
  const size_t S = (size_t)1 << L; G g; build_g(g, v, S, T); const size_t R = (size_t)1 << k; double d1 = 0, m1 = 0, self = 0;
  std::vector<uint8_t> q(S); for (size_t s = 0; s < S; s++) { int i = (int)((v[s] - g.lo) / g.st + 0.5); q[s] = (uint8_t)(i < 0 ? 0 : i > 255 ? 255 : i); }
  const float *gg = g.g.data(); const size_t M = S >> k; const int Lk = L - k;
  for (size_t m = 0; m < M; m++) for (size_t a = 0; a < R; a++) for (size_t b = 0; b < R; b++) if (a != b) { d1 += gg[(size_t)q[m << k | a] * 256 + q[m << k | b]]; m1 += gg[(size_t)q[a << Lk | m] * 256 + q[b << Lk | m]]; }
  for (size_t s = 0; s < S; s++) self += gg[(size_t)q[s] * 257];
  out[0] = d1 / ((double)M * R * (R - 1)); out[1] = m1 / ((double)M * R * (R - 1)); out[4] = self / S;
  if (!two) { out[2] = out[3] = 0; return; }
  // div2: memory m (L - k bits), first symbols a != b, second symbols c, d: g(m a, m b) * mean_{c,d} g(m a c, m b d); mrg2 mirrored
  double d2 = 0, m2 = 0; const size_t mask = S - 1;
  for (size_t m = 0; m < M; m++) for (size_t a = 0; a < R; a++) for (size_t b = 0; b < R; b++) if (a != b) {
    const size_t sa = m << k | a, sb = m << k | b; double t = 0; const size_t na = (sa << k) & mask, nb = (sb << k) & mask;
    for (size_t c = 0; c < R; c++) { const float *row = gg + (size_t)q[na | c] * 256; for (size_t d = 0; d < R; d++) t += row[q[nb | d]]; }
    d2 += gg[(size_t)q[sa] * 256 + q[sb]] * t / (R * R);
    const size_t ea = a << Lk | m, eb = b << Lk | m; t = 0;
    for (size_t c = 0; c < R; c++) { const float *row = gg + (size_t)q[c << Lk | ea >> k] * 256; for (size_t d = 0; d < R; d++) t += row[q[d << Lk | eb >> k]]; }
    m2 += gg[(size_t)q[ea] * 256 + q[eb]] * t / (R * R);
  }
  out[2] = d2 / ((double)M * R * (R - 1)); out[3] = m2 / ((double)M * R * (R - 1));
}
}
extern "C" {
// Deep pair scores: C_div(J) = E_x E_m [ sum over ordered pairs of different first symbols of the two J-step continuations' normalised weights ]
// / the independent value (1), by Monte Carlo over x (nx sequences) and every memory m; C_mrg(J) mirrored in time. v on the reconstruction scale;
// w = exp(-(x - v)^2 / 2T), divided by its mean over the table. out[2 * Jmax]: div J = 1.., mrg J = 1..
void lab_deep(const float *v, int L, int k, double T, int Jmax, int nx, long seed, double *out) {
  const size_t S = (size_t)1 << L, M = S >> k; const int R = 1 << k, Lk = L - k; const size_t mm = M - 1; std::vector<float> a(M), b(M), w(S); u64 rs = (u64)seed * 77777 + 5;
  for (int j = 0; j < 2 * Jmax; j++) out[j] = 0; std::vector<float> f(M), n(M);
  for (int it = 0; it < nx; it++) {
    std::vector<std::vector<float>> W(Jmax, std::vector<float>(S));   // W[j]: step j's normalised weights
    for (int j = 0; j < Jmax; j++) { const float x = (float)gauss(&rs), c = (float)(1 / (2 * T)); double z = 0; float *p = W[j].data(); float mn = 1e9; for (size_t s = 0; s < S; s++) { const float d = x - v[s]; p[s] = d * d * c; mn = std::min(mn, p[s]); }
      for (size_t s = 0; s < S; s++) { p[s] = expf(mn - p[s]); z += p[s]; } const float iz = (float)(S / z); for (size_t s = 0; s < S; s++) p[s] *= iz; }
    for (int J = 1; J <= Jmax; J++) {
      // backward from step J - 1 to step 1, then the pair sum at step 0
      std::fill(a.begin(), a.end(), 1.f); for (int j = J - 1; j >= 1; j--) { for (size_t m = 0; m < M; m++) { float t = 0; for (int r = 0; r < R; r++) { const size_t s = m << k | r; t += W[j][s] * a[s & mm]; } b[m] = t / R; } a.swap(b); }
      double g = 0; for (size_t m = 0; m < M; m++) { float t = 0, t2 = 0; for (int r = 0; r < R; r++) { const size_t s = m << k | r; const float y = W[0][s] * a[s & mm]; t += y; t2 += y * y; } g += t * t - t2; }
      out[J - 1] += g / ((double)M * R * (R - 1)) / nx;
      // forward from step 0 to step J - 2, then the pair sum over the paths meeting after step J - 1
      std::fill(f.begin(), f.end(), 1.f); for (int j = 0; j < J - 1; j++) { for (size_t m = 0; m < M; m++) { float t = 0; for (int r = 0; r < R; r++) { const size_t s = (size_t)r << Lk | m; t += W[j][s] * f[s >> k]; } n[m] = t / R; } f.swap(n); }
      g = 0; for (size_t m = 0; m < M; m++) { float t = 0, t2 = 0; for (int r = 0; r < R; r++) { const size_t s = (size_t)r << Lk | m; const float y = W[J - 1][s] * f[s >> k]; t += y; t2 += y * y; } g += t * t - t2; }
      out[Jmax + J - 1] += g / ((double)M * R * (R - 1)) / nx;
    }
  }
}
}
extern "C" {
// encode nt tiles x [nt][256] (table units: sd 1) with tables tab [tv][2^L] (int16) * qs: two-pass tail-biting exact search; out = the values
void lab_vit(const float *x, float *out, int nt, const int16_t *tab, int tv, double qs, int L, const char *pat) {
  const size_t S = (size_t)1 << L; Cfg C; C.L = L; C.V = 1; C.N = 256; C.T = 256; setpat(C, pat); C.S = S; C.qs = 1.f; C.cb = tab; Work W; W.init(C); const size_t Mmax = (size_t)1 << (L - C.kmin); const int T = 256;
  for (int i = 0; i < nt; i++) { const float *xo = x + (size_t)i * 256; u32 cc = 0;
    for (int ps = 0; ps < 2; ps++) { float *cur = W.c0.data(), *nw = W.c1.data(); u8 *bp = W.bp.data(); const size_t Mp = (size_t)1 << (L - C.k(0)); const int roll = ps == 0 ? T / 2 : 0;
      if (ps == 0) for (size_t m = 0; m < Mp; m++) cur[m] = 0; else { for (size_t m = 0; m < Mp; m++) cur[m] = 1e30f; cur[cc] = 0; }
      for (int t = 0; t < T; t++) { Cfg E = C; E.cb = tab + (size_t)((t + roll) % tv) * S; exact_step_dispatch(E, C.k(t), cur, nw, bp + (size_t)t * Mmax, C.Wn(t), (float)(xo[(t + roll) % T] / qs), 0.f); std::swap(cur, nw); }
      const size_t Mf = (size_t)1 << C.Wn(T - 1); size_t me = cc; if (ps == 0) { me = 0; for (size_t m = 1; m < Mf; m++) if (cur[m] < cur[me]) me = m; }
      size_t m = me; const int stop = ps == 0 ? T / 2 : 0;
      for (int t = T - 1; t >= stop; t--) { const u32 s = ((u32)bp[(size_t)t * Mmax + m] << C.Wn(t)) | (u32)m; if (ps == 1) out[(size_t)i * 256 + t] = (float)(qs * tab[(size_t)(t % tv) * S + s]); m = s >> C.k(t); }
      if (ps == 0) cc = (u32)m; else if (m != cc) fprintf(stderr, "tail-biting failure\n"); } }
}
}
extern "C" {
// Single-symbol events: two paths that differ in one newest symbol only (difference and position fixed), so their states differ for n = ceil(L / k)
// steps and then agree. out[0] = mean over paths, symbol pairs of prod_j g(v_j, v'_j), g = the normalised overlap at temperature T (1 = independent);
// out[1] = the same with the worst symbol pair class weighted (second moment over pairs). k integer.
void lab_event(const float *v, int L, int k, double T, double *out) {
  const size_t S = (size_t)1 << L, M = S >> k, mm = M - 1; const int R = 1 << k, n = (L + k - 1) / k; G g; build_g(g, v, S, T); std::vector<uint8_t> q(S);
  for (size_t s = 0; s < S; s++) { int i = (int)((v[s] - g.lo) / g.st + 0.5); q[s] = (uint8_t)(i < 0 ? 0 : i > 255 ? 255 : i); }
  double tot = 0, sq = 0; std::vector<float> f(S), h(S);
  for (int e = 1; e < R; e++) {   // xor difference e of the symbol entered at step 0 (all ordered pairs, by symmetry of the uniform path)
    std::fill(f.begin(), f.end(), 1.f);   // f[state at step j + 1 .. ] backward: value of the remaining product given path 1's state at step j
    for (int j = n - 1; j >= 0; j--) { const size_t d = ((size_t)e << (j * k)) & (S - 1);
      for (size_t s = 0; s < S; s++) { float c = 1; if (j < n - 1) { c = 0; const size_t b = (s & mm) << k; for (int r = 0; r < R; r++) c += f[b | r]; c /= R; } h[s] = c * g.g[(size_t)q[s] * 256 + q[s ^ d]]; } f.swap(h); }
    double a = 0; for (size_t s = 0; s < S; s++) a += f[s]; a /= S; tot += a / (R - 1); sq += a * a / (R - 1);
  }
  out[0] = tot; out[1] = sqrt(sq);
}
}
extern "C" {
// lab_ev2: the spurious neighbours of single-symbol events for time-varying tables: v [tv][2^L] on the reconstruction scale, k [tv] bits a step.
// Returns N = mean over start phase of sum over e != 0 of 2^-(bits read until the event ends) E[prod_j g(v_j, v'_j)], Monte Carlo over ns random paths.
double lab_ev2(const float *v, int L, const int *k, int tv, double T, int ns, double *worst) {
  const size_t S = (size_t)1 << L; std::vector<G> g(tv); std::vector<std::vector<uint8_t>> q(tv, std::vector<uint8_t>(S));
  for (int p = 0; p < tv; p++) { build_g(g[p], v + (size_t)p * S, S, T); for (size_t s = 0; s < S; s++) { int i = (int)((v[(size_t)p * S + s] - g[p].lo) / g[p].st + 0.5); q[p][s] = (uint8_t)(i < 0 ? 0 : i > 255 ? 255 : i); } }
  double tot = 0; *worst = 0; u64 rs = 4711;
  for (int p = 0; p < tv; p++) { const int R = 1 << k[p]; for (int e = 1; e < R; e++) { double a = 0; int bits = 0;
      for (int it = 0; it < ns; it++) { u64 w = sm(&rs); u32 s = (u32)(w & (S - 1)); w >>= L; u32 d = (u32)e; double pr = 1; int ph = p, b = k[p]; while (d) { pr *= g[ph].g[(size_t)q[ph][s] * 256 + q[ph][s ^ d]]; ph = (ph + 1) % tv; const int kk = k[ph]; s = ((s << kk) | (u32)(w & ((1u << kk) - 1))) & (u32)(S - 1); w >>= kk; if (!w) w = sm(&rs); d = (d << kk) & (u32)(S - 1); if (d) b += kk; } a += pr; bits = b; }
      a = a / ns * pow(2., -bits); tot += a / tv; if (a > *worst) *worst = a; } }
  return tot;
}
}
extern "C" {
// lab_ev3: as lab_ev2 for events of ns_ = 1 .. 3 consecutive differing symbols (every xor pattern with a non-zero first and last symbol); out[m - 1] = N of
// m-symbol events, worst[m - 1] = the largest single pattern's share. integer k, tv phases.
void lab_ev3(const float *v, int L, int k, int tv, double T, int ns, int mmax, double *out, double *worst) {
  const size_t S = (size_t)1 << L; std::vector<G> g(tv); std::vector<std::vector<uint8_t>> q(tv, std::vector<uint8_t>(S));
  for (int p = 0; p < tv; p++) { build_g(g[p], v + (size_t)p * S, S, T); for (size_t s = 0; s < S; s++) { int i = (int)((v[(size_t)p * S + s] - g[p].lo) / g[p].st + 0.5); q[p][s] = (uint8_t)(i < 0 ? 0 : i > 255 ? 255 : i); } }
  u64 rs = 4711; const int n = (L + k - 1) / k, R = 1 << k;
  for (int m = 1; m <= mmax; m++) { double tot = 0, w = 0; const int P = 1 << (k * m);
    for (int p = 0; p < tv; p++) for (int e = 1; e < P; e++) { if ((e >> (k * (m - 1))) == 0 || (e & (R - 1)) == 0) continue; double a = 0; const int steps = n + m - 1;
      for (int it = 0; it < ns; it++) { u32 s = (u32)(sm(&rs)) & (u32)(S - 1), d = 0; u64 z = sm(&rs); double pr = 1; for (int j = 0; j < steps; j++) { const u32 r = (u32)(z & (R - 1)), er = j < m ? (e >> (k * (m - 1 - j))) & (R - 1) : 0; z >>= k; s = ((s << k) | r) & (u32)(S - 1); d = ((d << k) | er) & (u32)(S - 1); const int ph = (p + j) % tv; pr *= g[ph].g[(size_t)q[ph][s] * 256 + q[ph][s ^ d]]; if (pr < 1e-12) break; } a += pr; }
      a = a / ns * pow(2., -k * steps); tot += a / tv; w = std::max(w, a); }
    out[m - 1] = tot; worst[m - 1] = w; }
}
}
