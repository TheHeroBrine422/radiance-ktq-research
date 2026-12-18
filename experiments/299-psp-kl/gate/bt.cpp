// bt.cpp (w277): exact and beam bitshift-trellis encoder with window L <= 24, V = 1 or 2 weights per step, step pattern (fractional K),
// two-pass tail-biting, on i.i.d. N(0,1) 256-weight tiles. Same tile generator, tile layout, state convention and two-pass tail-biting rule as
// w267's vt.c (rad-local/papers/runs/2026-12-04-v4/diag-codes/vt.c), so exact arms reproduce its numbers.
//
// State s (L bits), step t reads k_t new bits r: s_t = ((m_{t-1} << k_t) | r), m_{t-1} = the memory (low L - k_t bits of s_{t-1}). Value of s: cb[s] (V values).
// DP over memories. Exact: every memory, 2^L window evaluations per step. Beam: keep the B cheapest memories after every step (B <= memory count
// => ranks by path cost, ties arbitrary), evaluate B 2^k_t windows per step, merge candidates that land on the same memory (keep the cheaper).
// Tail-biting (as vt.c): pass 0 = free start on the tile rolled by half, c = memory at the original position 0 on its best path;
// pass 1 = start memory = end memory = c. Beam pass 1 prunes any successor that cannot meet the end memory (exact: same optimum, no pruning needed);
// beam pass 0 starts from min(B, #memories) arbitrary cost-0 memories.
// Codebook file = int8 [V][2^L] (every code here is an int8 grid: mad, i8c, pair, lc1 tables), value = q * qs (qs= arg), scaled by the global scale.
// usage: bt cb=FILE qs=0.027 L=20 V=1 pat=2,3 nt=512 seed=777 first=0 scales=1.0,1.02 enc=exact|beam B=1024 thr=1 out=PREFIX [states=FILE] [n=256] [selftest=1]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <omp.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using namespace std;
#ifdef BT_Q16
typedef int16_t Q;   // GF2 build (bt16): values are fp16, kept as int16 multiples of qs (error <= qs / 2 ~ 1e-4 sigma)
#else
typedef int8_t Q;
#endif
typedef uint32_t u32; typedef uint64_t u64; typedef uint8_t u8;

static u64 sm(u64 *s){ u64 z=(*s+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31);}
static double gauss(u64 *s){ double u1=((sm(s)>>11)+1.0)/9007199254740993.0, u2=(sm(s)>>11)/9007199254740992.0; return sqrt(-2*log(u1))*cos(6.283185307179586*u2);}

struct Cfg {
  int L=16, V=1, N=256, P=1, T=256, kp[16]; size_t S=0; const Q *cb=nullptr; float qs=1.f;
  const u8 *cells=nullptr; bool beam=false; size_t B=0; int kmin=99, kmax=0;
  int k(int t) const { return kp[t % P]; }
  int Wn(int t) const { return L - kp[(t + 1) % P]; }   // memory width after step t
};

// scalar reference (BT_SCALAR=1 forces it): x0, x1 in cb units (x / (scale qs))
template<int K, int V>
static void exact_step_scalar(const float *cur, float *nw, u8 *bt, const Q *cb, size_t S, int L, int Wn, float x0, float x1) {
  const size_t Mn = (size_t)1 << Wn; const int NB = 1 << K; const int ntop = 1 << (L - Wn); const size_t JB = Mn >> K;
  for (size_t m = 0; m < Mn; m++) nw[m] = 3e30f;
  for (int top = 0; top < ntop; top++) {
    const size_t base = (size_t)top << Wn; const Q *v0 = cb + base, *v1 = cb + S + base; const float *cp = cur + ((size_t)top << (Wn - K));
    for (size_t j = 0; j < JB; j++) {
      const float cj = cp[j]; const size_t o = j << K;
      for (int r = 0; r < NB; r++) {
        float a = (float)v0[o + r] - x0; float d = cj + a * a;
        if (V == 2) { float b = (float)v1[o + r] - x1; d += b * b; }
        if (d < nw[o + r]) { nw[o + r] = d; bt[o + r] = (u8)top; }
      }
    }
  }
}
#ifdef __AVX512F__
#ifdef BT_Q16
#define LOAD16(p) _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(p))))
#else
#define LOAD16(p) _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p))))
#endif
#endif
// AVX-512: 16 consecutive memories at a time, all tops fused (one store of the min and the argmin)
template<int K, int V>
static void exact_step_avx(const float *cur, float *nw, u8 *bt, const Q *cb, size_t S, int L, int Wn, float x0, float x1) {
#ifdef __AVX512F__
  const size_t Mn = (size_t)1 << Wn; const int ntop = 1 << (L - Wn);
  const __m512 vx0 = _mm512_set1_ps(x0), vx1 = _mm512_set1_ps(x1);
  __m512i perm = _mm512_setzero_si512(); if (K < 4) { int ix[16]; for (int l = 0; l < 16; l++) ix[l] = l >> K; perm = _mm512_loadu_si512(ix); }
  for (size_t m = 0; m < Mn; m += 16) {
    __m512 acc = _mm512_set1_ps(3e30f); __m512i arg = _mm512_setzero_si512();
    for (int top = 0; top < ntop; top++) {
      const float *cp = cur + ((size_t)top << (Wn - K)) + (m >> K); __m512 cv;
      if (K >= 4) cv = _mm512_set1_ps(cp[0]);
      else if (K == 3) cv = _mm512_permutexvar_ps(perm, _mm512_castps128_ps512(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)cp))));
      else if (K == 2) cv = _mm512_permutexvar_ps(perm, _mm512_castps128_ps512(_mm_loadu_ps(cp)));
      else cv = _mm512_permutexvar_ps(perm, _mm512_castps256_ps512(_mm256_loadu_ps(cp)));
      const size_t o = ((size_t)top << Wn) + m;
      __m512 a = _mm512_sub_ps(LOAD16(cb + o), vx0);
      __m512 d = _mm512_fmadd_ps(a, a, cv);
      if (V == 2) { __m512 b = _mm512_sub_ps(LOAD16(cb + S + o), vx1); d = _mm512_fmadd_ps(b, b, d); }
      __mmask16 lt = _mm512_cmp_ps_mask(d, acc, _CMP_LT_OQ);
      acc = _mm512_mask_mov_ps(acc, lt, d); arg = _mm512_mask_set1_epi32(arg, lt, top);
    }
    _mm512_storeu_ps(nw + m, acc); _mm_storeu_si128((__m128i *)(bt + m), _mm512_cvtepi32_epi8(arg));
  }
#else
  exact_step_scalar<K, V>(cur, nw, bt, cb, S, L, Wn, x0, x1);
#endif
}
static bool g_scalar = false;
static void exact_step_dispatch(const Cfg &C, int k, const float *cur, float *nw, u8 *bt, int Wn, float x0, float x1) {
  #define CASE(K) case K: if (C.V == 2) { if (g_scalar) exact_step_scalar<K,2>(cur, nw, bt, C.cb, C.S, C.L, Wn, x0, x1); else exact_step_avx<K,2>(cur, nw, bt, C.cb, C.S, C.L, Wn, x0, x1); } \
    else { if (g_scalar) exact_step_scalar<K,1>(cur, nw, bt, C.cb, C.S, C.L, Wn, x0, x1); else exact_step_avx<K,1>(cur, nw, bt, C.cb, C.S, C.L, Wn, x0, x1); } break;
  switch (k) { CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) default: fprintf(stderr, "k=%d unsupported\n", k); exit(2); }
  #undef CASE
}

struct Work {
  vector<float> c0, c1; vector<u8> bp;                 // exact
  vector<u32> ids, par; vector<u8> rr; vector<float> cost[2]; vector<u32> slot;   // beam: survivor lists per step, costs of the current / next list, block slots
  vector<float> bc; vector<u32> bpar, bg; vector<pair<float,u32>> sel; vector<float> smp;   // candidate blocks (one per distinct g), selection scratch
  u64 evals = 0; int bad = 0; double csum[256] = {0}, ccnt[256] = {0};
  void init(const Cfg &C) {
    if (!C.beam) {
      size_t M = (size_t)1 << (C.L - C.kmin); c0.assign(M, 0); c1.assign(M, 0); bp.assign((size_t)C.T * M, 0);
    } else {
      size_t Bn = C.B; int Gmax = C.L - C.kmin - 1;   // g has L - k_t - k_{t+1} <= L - 2 kmin bits; slots for the largest case
      Gmax = C.L - 2 * C.kmin;
      ids.assign((size_t)(C.T + 1) * Bn, 0); par.assign((size_t)(C.T + 1) * Bn, 0); rr.assign((size_t)(C.T + 1) * Bn, 0);
      cost[0].assign(Bn, 0); cost[1].assign(Bn, 0); slot.assign((size_t)1 << Gmax, 0);
      bc.assign(Bn << C.kmax, 0); bpar.assign(Bn << C.kmax, 0); bg.assign(Bn, 0); sel.reserve(Bn << C.kmax);
    }
  }
};

// ---- exact pass. x: T*V scaled values. returns best cost; path (T states) if not null; c_out = memory before step T/2 (free pass)
static float exact_pass(const Cfg &C, Work &W, const float *x, bool free, u32 c, u32 *path, u32 *c_out, bool *ok) {
  const int T = C.T, L = C.L; const size_t Mmax = (size_t)1 << (L - C.kmin);
  float *cur = W.c0.data(), *nw = W.c1.data(); u8 *bp = W.bp.data();
  size_t Mp = (size_t)1 << (L - C.k(0));
  if (free) for (size_t m = 0; m < Mp; m++) cur[m] = 0; else { for (size_t m = 0; m < Mp; m++) cur[m] = 1e30f; cur[c] = 0; }
  for (int t = 0; t < T; t++) {
    exact_step_dispatch(C, C.k(t), cur, nw, bp + (size_t)t * Mmax, C.Wn(t), x[t * C.V], C.V == 2 ? x[t * C.V + 1] : 0.f);
    swap(cur, nw);
  }
  W.evals += (u64)T << L;
  const size_t Mf = (size_t)1 << C.Wn(T - 1); size_t me = c; float best;
  if (free) { me = 0; for (size_t m = 1; m < Mf; m++) if (cur[m] < cur[me]) me = m; }
  best = cur[me];
  size_t m = me; int tstop = (path || !free) ? 0 : T / 2;
  for (int t = T - 1; t >= tstop; t--) {
    u32 s = ((u32)bp[(size_t)t * Mmax + m] << C.Wn(t)) | (u32)m; if (path) path[t] = s; m = s >> C.k(t);
  }
  if (free) { if (c_out) *c_out = (u32)m; } else if (ok) *ok = (m == c);
  return best;
}

// ---- beam pass. Survivors i = (memory mo, cost). Successor windows s = (mo << k) | r, r < 2^k; the new memory is s mod 2^Wn, which depends on mo only through
// g = mo mod 2^(Wn - k), so survivors sharing g land on the same 2^k memories (g << k | r): one candidate block per distinct g, merged with a min per r.
static float beam_pass(const Cfg &C, Work &W, const float *x, bool free, u32 c, u32 *path, u32 *c_out, bool *ok) {
  const int T = C.T, L = C.L; const size_t B = C.B; const int V = C.V; const Q *cb0 = C.cb, *cb1 = C.cb + C.S;
  vector<u32> mask(T), val(T);
  if (!free) {   // end memory = c: constraints on s_t, propagated backwards
    u32 mk = ((u32)1 << C.Wn(T - 1)) - 1, vl = c;
    for (int t = T - 1; t >= 0; t--) { mask[t] = mk; val[t] = vl; mk >>= C.k(t); vl >>= C.k(t); }
  }
  int W0 = L - C.k(0); size_t n = free ? min(B, (size_t)1 << W0) : 1;
  u32 *ids = W.ids.data(), *par = W.par.data(); u8 *rr = W.rr.data();
  if (free) for (size_t i = 0; i < n; i++) { ids[i] = (u32)(((u64)(i + 1) * 0x9E3779B1u) & (((u64)1 << W0) - 1)); W.cost[0][i] = 0; }
  else { ids[0] = c; W.cost[0][0] = 0; }
  int cu = 0; float dd[64];
  for (int t = 0; t < T; t++) {
    const int k = C.k(t), Wn = C.Wn(t); const int NB = 1 << k; const u32 Gm = ((u32)1 << (Wn - k)) - 1;
    const u32 *pid = ids + (size_t)t * B; const float *pc = W.cost[cu].data();
    const float x0 = x[t * V], x1 = V == 2 ? x[t * V + 1] : 0.f; size_t nb = 0;
    const bool con = !free; const u32 mk = con ? mask[t] : 0, vl = con ? val[t] : 0;
    u32 *slot = W.slot.data(); float *bc = W.bc.data(); u32 *bpar = W.bpar.data();
    for (size_t i = 0; i < n; i++) {
      const u32 mo = pid[i]; const float co = pc[i]; const u32 s0 = mo << k;
      for (int r = 0; r < NB; r++) {
        float a = (float)cb0[s0 | r] - x0, d = co + a * a; if (V == 2) { float b = (float)cb1[s0 | r] - x1; d += b * b; }
        if (con && ((s0 | r) & mk) != vl) d = 3e30f;
        dd[r] = d;
      }
      const u32 g = mo & Gm; u32 sl = slot[g];
      if (!sl) { sl = (u32)++nb; slot[g] = sl; W.bg[sl - 1] = g; float *p = bc + (size_t)(sl - 1) * NB; u32 *pp = bpar + (size_t)(sl - 1) * NB; for (int r = 0; r < NB; r++) { p[r] = dd[r]; pp[r] = (u32)i; } }
      else { float *p = bc + (size_t)(sl - 1) * NB; u32 *pp = bpar + (size_t)(sl - 1) * NB; for (int r = 0; r < NB; r++) if (dd[r] < p[r]) { p[r] = dd[r]; pp[r] = (u32)i; } }
    }
    W.evals += (u64)n * NB;
    for (size_t q = 0; q < nb; q++) slot[W.bg[q]] = 0;
    // candidates = blocks x r (entries >= 3e30 are masked-out successors)
    const size_t nc = nb * NB; float *nco = W.cost[cu ^ 1].data(); u32 *nid = ids + (size_t)(t + 1) * B, *npar = par + (size_t)(t + 1) * B; u8 *nr = rr + (size_t)(t + 1) * B;
    size_t nk = 0; float thr = 3e30f;
    if (nc > B) {   // threshold from a sample, then filter; fall back to a full selection if the filter kept fewer than B
      const size_t NS = 2048; W.smp.resize(NS); for (size_t q = 0; q < NS; q++) W.smp[q] = bc[(q * nc) / NS];
      size_t rk = min(NS - 1, (size_t)((double)B / nc * NS * 1.04) + 24); nth_element(W.smp.begin(), W.smp.begin() + rk, W.smp.end()); thr = W.smp[rk];
    }
    W.sel.clear();
    if (nc <= B) { for (size_t q = 0; q < nc; q++) if (bc[q] < 2e30f) W.sel.push_back(make_pair(bc[q], (u32)q)); }
    else {
      for (size_t q = 0; q < nc; q++) if (bc[q] <= thr) W.sel.push_back(make_pair(bc[q], (u32)q));
      if (W.sel.size() < B) { W.sel.clear(); for (size_t q = 0; q < nc; q++) if (bc[q] < 2e30f) W.sel.push_back(make_pair(bc[q], (u32)q)); }
    }
    nk = W.sel.size();
    if (nk > B) { nth_element(W.sel.begin(), W.sel.begin() + B, W.sel.end(), [](const pair<float,u32> &a, const pair<float,u32> &b) { return a.first < b.first; }); nk = B; }
    for (size_t q = 0; q < nk; q++) {
      u32 id = W.sel[q].second; u32 blk = id / NB, r = id % NB;
      nco[q] = W.sel[q].first; nid[q] = (W.bg[blk] << k) | r; npar[q] = bpar[id]; nr[q] = (u8)r;
    }
    n = nk; cu ^= 1;
  }
  size_t bi = 0; const float *fc = W.cost[cu].data();
  if (free) { for (size_t i = 1; i < n; i++) if (fc[i] < fc[bi]) bi = i; }
  else { bool f = false; for (size_t i = 0; i < n; i++) if (ids[(size_t)T * B + i] == c) { bi = i; f = true; break; } if (ok) *ok = f; if (!f) return 1e30f; }
  float best = fc[bi]; size_t idx = bi; int ustop = (path || !free) ? 0 : T / 2;
  for (int u = T; u > ustop; u--) {   // list u = after step u-1
    const u32 r = rr[(size_t)u * B + idx]; const u32 p = par[(size_t)u * B + idx];
    if (path) path[u - 1] = (ids[(size_t)(u - 1) * B + p] << C.k(u - 1)) | r;
    idx = p;
  }
  if (free && c_out) *c_out = ids[(size_t)(T / 2) * B + idx];
  return best;
}

static float pass(const Cfg &C, Work &W, const float *x, bool free, u32 c, u32 *path, u32 *c_out, bool *ok) {
  return C.beam ? beam_pass(C, W, x, free, c, path, c_out, ok) : exact_pass(C, W, x, free, c, path, c_out, ok);
}

// one tile: xo (N values, original scale); the passes run in cb units: x / (scale qs). returns D (mean sq error per weight, original scale)
static double encode_tile(const Cfg &C, Work &W, const float *xo, double scale, u32 *path_out) {
  const int N = C.N, T = C.T; vector<float> xr(N), xs(N); vector<u32> path(T); const double f = scale * C.qs;
  for (int i = 0; i < N; i++) xr[i] = (float)(xo[(i + N / 2) % N] / f);
  u32 c = 0; pass(C, W, xr.data(), true, 0, nullptr, &c, nullptr);
  for (int i = 0; i < N; i++) xs[i] = (float)(xo[i] / f);
  bool ok = true; pass(C, W, xs.data(), false, c, path.data(), nullptr, &ok); if (!ok) W.bad++;
  double d2 = 0;
  for (int t = 0; t < T; t++) for (int v = 0; v < C.V; v++) { double a = f * (double)C.cb[(size_t)v * C.S + path[t]] - xo[t * C.V + v]; d2 += a * a; }
  if (path_out) memcpy(path_out, path.data(), sizeof(u32) * T);
  if (C.cells) for (int t = 0; t < T; t++) { u8 cl = C.cells[path[t]]; W.csum[cl] += xo[t]; W.ccnt[cl] += 1; }
  return d2 / N;
}

static const char *arg(int argc, char **argv, const char *key, const char *def) {
  size_t n = strlen(key);
  for (int i = 1; i < argc; i++) if (!strncmp(argv[i], key, n) && argv[i][n] == '=') return argv[i] + n + 1;
  return def;
}
static void setpat(Cfg &C, const char *s) {
  C.P = 0; const char *p = s; while (*p) { C.kp[C.P++] = atoi(p); while (*p && *p != ',') p++; if (*p == ',') p++; }
  for (int i = 0; i < C.P; i++) { C.kmin = min(C.kmin, C.kp[i]); C.kmax = max(C.kmax, C.kp[i]); }
}

// ---- selftest: brute force on a tiny ring
static int selftest() {
  int fails = 0;
  struct Case { int L, V, N; const char *pat; } cases[] = { {6,1,8,"2"}, {6,1,8,"1,2"}, {7,1,6,"2,3"}, {6,2,8,"2"}, {7,2,6,"2,3"}, {6,1,12,"1"} };
  for (auto &cs : cases) {
    Cfg C; C.L = cs.L; C.V = cs.V; C.N = cs.N; C.T = cs.N / cs.V; setpat(C, cs.pat); C.S = (size_t)1 << C.L;
    vector<Q> cb(C.S * C.V); u64 rs = 99; for (auto &v : cb) v = (Q)lround(gauss(&rs) * 30); C.cb = cb.data();
    int nbad = 0, ntest = 12;
    for (int mode = 0; mode < 3; mode++) {   // 0 exact, 1 beam B = all memories, 2 beam B = 2^5 (only checked to be >= exact optimum)
      Cfg D = C; D.beam = mode > 0; D.B = mode == 1 ? ((size_t)1 << (C.L - C.kmin)) : 32; Work W; W.init(D);
      for (int it = 0; it < ntest; it++) {
        u64 r2 = 1000 + it; vector<float> x(C.N); for (auto &v : x) v = (float)(gauss(&r2) * 30);
        // brute force: enumerate start memory c (width W0) and all new bits; constrained = end memory == c; free = any start, end anywhere
        int W0 = C.L - C.k(0); size_t nm = (size_t)1 << W0; int tot = 0; for (int t = 0; t < C.T; t++) tot += C.k(t);
        double bestfree = 1e30; vector<double> bestc(nm, 1e30);
        for (size_t m0 = 0; m0 < nm; m0++) for (u64 bits = 0; bits < ((u64)1 << tot); bits++) {
          u32 m = (u32)m0; u64 b = bits; double d = 0;
          for (int t = 0; t < C.T; t++) { int k = C.k(t); u32 r = (u32)(b & (((u64)1 << k) - 1)); b >>= k; u32 s = (m << k) | r;
            for (int v = 0; v < C.V; v++) { double a = cb[(size_t)v * C.S + s] - x[t * C.V + v]; d += a * a; }
            m = s & (((u32)1 << C.Wn(t)) - 1); }
          bestfree = min(bestfree, d); if (m == m0) bestc[m0] = min(bestc[m0], d);
        }
        u32 c = 0; float f = pass(D, W, x.data(), true, 0, nullptr, &c, nullptr);
        if (mode < 2 && fabs(f - bestfree) > 1e-2) { nbad++; fprintf(stderr, "free mismatch mode %d: %g vs %g\n", mode, f, bestfree); }
        if (mode == 2 && f < bestfree - 1e-2) { nbad++; fprintf(stderr, "beam free below brute force\n"); }
        u32 cc = (u32)(it % nm); vector<u32> path(C.T); bool ok = false; float g = pass(D, W, x.data(), false, cc, path.data(), nullptr, &ok);
        if (mode < 2 && (!ok || fabs(g - bestc[cc]) > 1e-2)) { nbad++; fprintf(stderr, "constrained mismatch mode %d: %g vs %g ok %d\n", mode, g, bestc[cc], ok); }
        if (mode == 2 && ok && g < bestc[cc] - 1e-2) { nbad++; fprintf(stderr, "beam constrained below brute force\n"); }
        if (ok) { double d = 0; for (int t = 0; t < C.T; t++) for (int v = 0; v < C.V; v++) { double a = cb[(size_t)v * C.S + path[t]] - x[t * C.V + v]; d += a * a; } if (fabs(d - g) > 1e-2) { nbad++; fprintf(stderr, "path cost != reported cost\n"); } }
      }
    }
    printf("selftest L=%d V=%d N=%d pat=%s: %d failures\n", cs.L, cs.V, cs.N, cs.pat, nbad); fails += nbad;
  }
  printf("selftest total failures %d\n", fails); return fails != 0;
}

int main(int argc, char **argv) {
  g_scalar = getenv("BT_SCALAR") != nullptr;
  if (!strcmp(arg(argc, argv, "selftest", "0"), "1")) return selftest();
  Cfg C; C.L = atoi(arg(argc, argv, "L", "16")); C.V = atoi(arg(argc, argv, "V", "1")); C.N = atoi(arg(argc, argv, "n", "256")); C.T = C.N / C.V;
  setpat(C, arg(argc, argv, "pat", "2")); C.S = (size_t)1 << C.L;
  C.beam = !strcmp(arg(argc, argv, "enc", "exact"), "beam"); C.B = (size_t)atoll(arg(argc, argv, "B", "1024"));
  int nt = atoi(arg(argc, argv, "nt", "64")), first = atoi(arg(argc, argv, "first", "0")), thr = atoi(arg(argc, argv, "thr", "1"));
  u64 seed = strtoull(arg(argc, argv, "seed", "777"), 0, 0);
  const char *out = arg(argc, argv, "out", "-"), *states = arg(argc, argv, "states", "");
  vector<double> scales; { const char *p = arg(argc, argv, "scales", "1.0"); while (*p) { scales.push_back(atof(p)); while (*p && *p != ',') p++; if (*p == ',') p++; } }
  int fd = open(arg(argc, argv, "cb", ""), O_RDONLY); if (fd < 0) { perror("cb"); return 2; }
  struct stat st; fstat(fd, &st); if ((size_t)st.st_size != C.S * C.V * sizeof(Q)) { fprintf(stderr, "cb file size %zu != %zu\n", (size_t)st.st_size, C.S * C.V * sizeof(Q)); return 2; }
  C.qs = (float)atof(arg(argc, argv, "qs", "1")); g_scalar = getenv("BT_SCALAR") != nullptr;
  C.cb = (const Q *)mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); if (C.cb == MAP_FAILED) { perror("mmap"); return 2; }
  if (C.beam && (size_t)C.B >= ((size_t)1 << (C.L - C.kmin))) C.B = (size_t)1 << (C.L - C.kmin);   // beam wider than the memory count = exact
  const int ns = (int)scales.size(); vector<double> D((size_t)ns * nt); vector<double> tsec(nt);
  vector<u32> spath; if (*states) spath.resize((size_t)nt * C.T);
  u64 evals = 0; int bad = 0; omp_set_num_threads(thr); double csum[256] = {0}, ccnt[256] = {0};
  const char *cellf = arg(argc, argv, "cells", ""); vector<u8> cellv;
  if (*cellf) { cellv.resize(C.S); FILE *f = fopen(cellf, "rb"); if (!f || fread(cellv.data(), 1, C.S, f) != C.S) { fprintf(stderr, "cells file\n"); return 2; } fclose(f); C.cells = cellv.data(); if (ns != 1 || C.V != 1) { fprintf(stderr, "cells: one scale, V=1\n"); return 2; } }
  auto T0 = chrono::steady_clock::now();
  #pragma omp parallel
  {
    Work W; W.init(C);
    #pragma omp for schedule(dynamic,1)
    for (int it = 0; it < nt; it++) {
      u64 rs = seed * 1000003ULL + (u64)(first + it) * 7919ULL + 17; vector<float> xo(C.N); for (int i = 0; i < C.N; i++) xo[i] = (float)gauss(&rs);
      auto t0 = chrono::steady_clock::now();
      for (int q = 0; q < ns; q++) D[(size_t)q * nt + it] = encode_tile(C, W, xo.data(), scales[q], *states ? &spath[(size_t)it * C.T] : nullptr);
      tsec[it] = chrono::duration<double>(chrono::steady_clock::now() - t0).count() / ns;
    }
    #pragma omp critical
    { evals += W.evals; bad += W.bad; for (int i = 0; i < 256; i++) { csum[i] += W.csum[i]; ccnt[i] += W.ccnt[i]; } }
  }
  double wall = chrono::duration<double>(chrono::steady_clock::now() - T0).count();
  double tsum = 0; for (double v : tsec) tsum += v;
  FILE *fj = stdout; string jn; if (strcmp(out, "-")) { jn = string(out) + ".json.part"; fj = fopen(jn.c_str(), "w"); }
  fprintf(fj, "{\"L\":%d,\"V\":%d,\"pat\":\"%s\",\"enc\":\"%s\",\"B\":%zu,\"nt\":%d,\"first\":%d,\"seed\":%llu,\"thr\":%d,\"wall_s\":%.3f,\"tile_s_sum\":%.3f,\"us_per_weight\":%.3f,\"evals_per_weight\":%.1f,\"tb_fail\":%d,\"res\":[",
          C.L, C.V, arg(argc, argv, "pat", "2"), C.beam ? "beam" : "exact", C.beam ? C.B : (size_t)0, nt, first, (unsigned long long)seed, thr, wall, tsum, tsum / ((double)nt * C.N) * 1e6,
          (double)evals / ((double)nt * C.N) / ns, bad);
  for (int q = 0; q < ns; q++) {
    double mu = 0; for (int i = 0; i < nt; i++) mu += D[(size_t)q * nt + i]; mu /= nt;
    fprintf(fj, "%s{\"scale\":%.5f,\"D\":%.7f,\"keff\":%.5f}", q ? "," : "", scales[q], mu, -log(mu) / log(4.0));
  }
  fprintf(fj, "]}\n");
  if (strcmp(out, "-")) {
    fclose(fj); string fin = string(out) + ".json"; 
    string df = string(out) + ".D.f64"; FILE *f = fopen(df.c_str(), "wb"); fwrite(D.data(), sizeof(double), D.size(), f); fclose(f);
    if (*cellf) { string cf = string(out) + ".cent.f64"; FILE *g = fopen(cf.c_str(), "wb"); fwrite(csum, 8, 256, g); fwrite(ccnt, 8, 256, g); fclose(g); }
    string tf = string(out) + ".t.f64"; f = fopen(tf.c_str(), "wb"); fwrite(tsec.data(), sizeof(double), nt, f); fclose(f);
    if (*states) { f = fopen(states, "wb"); fwrite(spath.data(), sizeof(u32), spath.size(), f); fclose(f); }
    rename(jn.c_str(), fin.c_str());
  } else if (*states) { FILE *f = fopen(states, "wb"); fwrite(spath.data(), sizeof(u32), spath.size(), f); fclose(f); }
  return 0;
}
