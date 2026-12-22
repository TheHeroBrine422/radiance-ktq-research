// trellis355.h (w355, INDEX #343) -- the stage-B encoder: w277's bt.cpp engine (experiments/277-beam-l20/bt.cpp at tag
// archive/exp/w277, INDEX #270), copied with these changes only: value tables are always int16 (int8 codes and GF2's fp16
// multiples of qs in one build), an AVX2 / FMA port of the AVX-512 exact step (thor), k up to 8 (pair codes at K4), no OpenMP
// (stage-B jobs are single-threaded processes), and the selftest kept. Same tile generator, state convention, two-pass
// tail-biting and per-tile D as bt.cpp, so exact arms reproduce w277's numbers bit for bit (checked by cs355 selftest + the
// smoke test in README.md).
//
// w359 (INDEX #347): V = 4 codes (4K bits a step at rate K) and steps with k > 8 or a memory narrower than the step (L - k_{t+1} <
// k_t: V = 4 at K >= 2.5 on L16) take a generic exact step (any V <= 4, k <= 16, 16-bit back pointers; same visiting order and strict-<
// tie rule as the scalar step, so on V <= 2 it gives the scalar step's result -- cs355 selftest checks it). The V <= 2, k <= 8 path
// (run1, w277) is unchanged. Beam encoding stays V <= 2 / k <= 6.
//
// bt.cpp's header comment:
// State s (L bits), step t reads k_t new bits r: s_t = ((m_{t-1} << k_t) | r), m_{t-1} = the memory (low L - k_t bits of s_{t-1}). Value of s: cb[s] (V values).
// DP over memories. Exact: every memory, 2^L window evaluations per step. Beam: keep the B cheapest memories after every step (B <= memory count
// => ranks by path cost, ties arbitrary), evaluate B 2^k_t windows per step, merge candidates that land on the same memory (keep the cheaper).
// Tail-biting (as vt.c): pass 0 = free start on the tile rolled by half, c = memory at the original position 0 on its best path;
// pass 1 = start memory = end memory = c. Beam pass 1 prunes any successor that cannot meet the end memory (exact: same optimum, no pruning needed);
// beam pass 0 starts from min(B, #memories) arbitrary cost-0 memories.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <immintrin.h>
using namespace std;
typedef int16_t Q;
typedef uint32_t u32; typedef uint64_t u64; typedef uint8_t u8;

static u64 sm(u64 *s){ u64 z=(*s+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31);}
static double gauss(u64 *s){ double u1=((sm(s)>>11)+1.0)/9007199254740993.0, u2=(sm(s)>>11)/9007199254740992.0; return sqrt(-2*log(u1))*cos(6.283185307179586*u2);}

struct Cfg {
  int L=16, V=1, N=256, P=1, T=256, kp[16]; size_t S=0; const Q *cb=nullptr; float qs=1.f;
  const u8 *cells=nullptr; bool beam=false; size_t B=0; int kmin=99, kmax=0;
  int k(int t) const { return kp[t % P]; }
  int Wn(int t) const { return L - kp[(t + 1) % P]; }   // memory width after step t
  bool force_generic = false;   // selftest: run V <= 2 through the generic step
  bool generic() const {   // w359: the generic exact step (V = 4, k > 8, or a memory narrower than a step)
    if (force_generic || V > 2 || kmax > 8) return true;
    for (int i = 0; i < P; i++) if (Wn(i) < k(i)) return true;
    return false;
  }
};

// w359: generic exact step, any V <= 4, k <= 16, Wn >= 0. s = (top << Wn) | m visits states in increasing order (= the scalar step's
// order); the previous memory of s is s >> k.
template<int V>
static void exact_step_generic(const float *cur, float *nw, uint16_t *bt, const Q *cb, size_t S, int L, int k, int Wn, const float *x) {
  const size_t Mn = (size_t)1 << Wn; const int ntop = 1 << (L - Wn);
  for (size_t m = 0; m < Mn; m++) nw[m] = 3e30f;
  for (int top = 0; top < ntop; top++) {
    const size_t base = (size_t)top << Wn;
    for (size_t m = 0; m < Mn; m++) {
      const size_t s = base | m;
      float d = cur[s >> k];
      for (int v = 0; v < V; v++) { const float a = (float)cb[(size_t)v * S + s] - x[v]; d += a * a; }
      if (d < nw[m]) { nw[m] = d; bt[m] = (uint16_t)top; }
    }
  }
}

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
#define LOAD16(p) _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(p))))
#endif
#if defined(__AVX2__) && defined(__FMA__)
#define LOAD8(p) _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(p))))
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
#elif defined(__AVX2__) && defined(__FMA__)
  // w355: AVX2 / FMA port of the AVX-512 kernel (8 memories at a time; same fused fmadd, strict-< and top order => same bits)
  const size_t Mn = (size_t)1 << Wn; const int ntop = 1 << (L - Wn);
  const __m256 vx0 = _mm256_set1_ps(x0), vx1 = _mm256_set1_ps(x1);
  __m256i perm = _mm256_setzero_si256(); if (K < 3) { int ix[8]; for (int l = 0; l < 8; l++) ix[l] = l >> K; perm = _mm256_loadu_si256((const __m256i *)ix); }
  for (size_t m = 0; m < Mn; m += 8) {
    __m256 acc = _mm256_set1_ps(3e30f); __m256i arg = _mm256_setzero_si256();
    for (int top = 0; top < ntop; top++) {
      const float *cp = cur + ((size_t)top << (Wn - K)) + (m >> K); __m256 cv;
      if (K >= 3) cv = _mm256_set1_ps(cp[0]);
      else if (K == 2) cv = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)cp))), perm);
      else cv = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(cp)), perm);
      const size_t o = ((size_t)top << Wn) + m;
      __m256 a = _mm256_sub_ps(LOAD8(cb + o), vx0);
      __m256 d = _mm256_fmadd_ps(a, a, cv);
      if (V == 2) { __m256 b = _mm256_sub_ps(LOAD8(cb + S + o), vx1); d = _mm256_fmadd_ps(b, b, d); }
      __m256 lt = _mm256_cmp_ps(d, acc, _CMP_LT_OQ);
      acc = _mm256_blendv_ps(acc, d, lt); arg = _mm256_blendv_epi8(arg, _mm256_set1_epi32(top), _mm256_castps_si256(lt));
    }
    _mm256_storeu_ps(nw + m, acc);
    alignas(32) int32_t ta[8]; _mm256_store_si256((__m256i *)ta, arg); for (int l = 0; l < 8; l++) bt[m + l] = (u8)ta[l];
  }
#else
  exact_step_scalar<K, V>(cur, nw, bt, cb, S, L, Wn, x0, x1);
#endif
}
static bool g_scalar = false;
static void exact_step_dispatch(const Cfg &C, int k, const float *cur, float *nw, u8 *bt, int Wn, float x0, float x1) {
  #define CASE(K) case K: if (C.V == 2) { if (g_scalar) exact_step_scalar<K,2>(cur, nw, bt, C.cb, C.S, C.L, Wn, x0, x1); else exact_step_avx<K,2>(cur, nw, bt, C.cb, C.S, C.L, Wn, x0, x1); } \
    else { if (g_scalar) exact_step_scalar<K,1>(cur, nw, bt, C.cb, C.S, C.L, Wn, x0, x1); else exact_step_avx<K,1>(cur, nw, bt, C.cb, C.S, C.L, Wn, x0, x1); } break;
  switch (k) { CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) default: fprintf(stderr, "k=%d unsupported\n", k); exit(2); }
  #undef CASE
}

struct Work {
  vector<float> c0, c1; vector<u8> bp; vector<uint16_t> bp16;   // exact (bp16: the generic step)
  vector<u32> ids, par; vector<u8> rr; vector<float> cost[2]; vector<u32> slot;   // beam: survivor lists per step, costs of the current / next list, block slots
  vector<float> bc; vector<u32> bpar, bg; vector<pair<float,u32>> sel; vector<float> smp;   // candidate blocks (one per distinct g), selection scratch
  u64 evals = 0; int bad = 0; double csum[256] = {0}, ccnt[256] = {0};
  void init(const Cfg &C) {
    if (!C.beam) {
      size_t M = (size_t)1 << (C.L - C.kmin); c0.assign(M, 0); c1.assign(M, 0);
      if (C.generic()) bp16.assign((size_t)C.T * M, 0); else bp.assign((size_t)C.T * M, 0);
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
#if defined(__AVX2__) && defined(__FMA__)
// w359: AVX2 / FMA generic step for V = 4 (8 memories a block, all tops fused; k >= 3 so a block shares its previous memory;
// strict-< in top order = the scalar generic's tie rule; the fused multiply-adds may round differently from it)
static void exact_step_generic4_avx(const float *cur, float *nw, uint16_t *bt, const Q *cb, size_t S, int L, int k, int Wn, const float *x) {
  const size_t Mn = (size_t)1 << Wn; const int ntop = 1 << (L - Wn);
  const __m256 x0 = _mm256_set1_ps(x[0]), x1 = _mm256_set1_ps(x[1]), x2 = _mm256_set1_ps(x[2]), x3 = _mm256_set1_ps(x[3]);
  for (size_t m = 0; m < Mn; m += 8) {
    __m256 acc = _mm256_set1_ps(3e30f); __m256i arg = _mm256_setzero_si256();
    for (int top = 0; top < ntop; top++) {
      const size_t s = ((size_t)top << Wn) | m;
      const __m256 cv = _mm256_set1_ps(cur[s >> k]);
      __m256 a = _mm256_sub_ps(LOAD8(cb + s), x0), d = _mm256_fmadd_ps(a, a, cv);
      a = _mm256_sub_ps(LOAD8(cb + S + s), x1); d = _mm256_fmadd_ps(a, a, d);
      a = _mm256_sub_ps(LOAD8(cb + 2 * S + s), x2); d = _mm256_fmadd_ps(a, a, d);
      a = _mm256_sub_ps(LOAD8(cb + 3 * S + s), x3); d = _mm256_fmadd_ps(a, a, d);
      const __m256 lt = _mm256_cmp_ps(d, acc, _CMP_LT_OQ);
      acc = _mm256_blendv_ps(acc, d, lt); arg = _mm256_blendv_epi8(arg, _mm256_set1_epi32(top), _mm256_castps_si256(lt));
    }
    _mm256_storeu_ps(nw + m, acc);
    alignas(32) int32_t ta[8]; _mm256_store_si256((__m256i *)ta, arg); for (int l = 0; l < 8; l++) bt[m + l] = (uint16_t)ta[l];
  }
}
#endif

static float exact_pass(const Cfg &C, Work &W, const float *x, bool free, u32 c, u32 *path, u32 *c_out, bool *ok) {
  const int T = C.T, L = C.L; const size_t Mmax = (size_t)1 << (L - C.kmin);
  float *cur = W.c0.data(), *nw = W.c1.data(); u8 *bp = W.bp.data(); uint16_t *bp16 = W.bp16.data(); const bool gen = C.generic();
  size_t Mp = (size_t)1 << (L - C.k(0));
  if (free) for (size_t m = 0; m < Mp; m++) cur[m] = 0; else { for (size_t m = 0; m < Mp; m++) cur[m] = 1e30f; cur[c] = 0; }
  for (int t = 0; t < T; t++) {
    if (gen) {
      const float *xt = x + (size_t)t * C.V; uint16_t *b = bp16 + (size_t)t * Mmax;
      switch (C.V) {
        case 1: exact_step_generic<1>(cur, nw, b, C.cb, C.S, L, C.k(t), C.Wn(t), xt); break;
        case 2: exact_step_generic<2>(cur, nw, b, C.cb, C.S, L, C.k(t), C.Wn(t), xt); break;
        case 4:
#if defined(__AVX2__) && defined(__FMA__)
          if (!g_scalar && C.Wn(t) >= 3 && C.k(t) >= 3) { exact_step_generic4_avx(cur, nw, b, C.cb, C.S, L, C.k(t), C.Wn(t), xt); break; }
#endif
          exact_step_generic<4>(cur, nw, b, C.cb, C.S, L, C.k(t), C.Wn(t), xt); break;
        default: fprintf(stderr, "V=%d unsupported\n", C.V); exit(2);
      }
    } else exact_step_dispatch(C, C.k(t), cur, nw, bp + (size_t)t * Mmax, C.Wn(t), x[t * C.V], C.V == 2 ? x[t * C.V + 1] : 0.f);
    swap(cur, nw);
  }
  W.evals += (u64)T << L;
  const size_t Mf = (size_t)1 << C.Wn(T - 1); size_t me = c; float best;
  if (free) { me = 0; for (size_t m = 1; m < Mf; m++) if (cur[m] < cur[me]) me = m; }
  best = cur[me];
  size_t m = me; int tstop = (path || !free) ? 0 : T / 2;
  for (int t = T - 1; t >= tstop; t--) {
    const u32 top = gen ? (u32)bp16[(size_t)t * Mmax + m] : (u32)bp[(size_t)t * Mmax + m];
    u32 s = (top << C.Wn(t)) | (u32)m; if (path) path[t] = s; m = s >> C.k(t);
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
  if (C.beam && (C.V > 2 || C.kmax > 6)) { fprintf(stderr, "beam: V <= 2 and k <= 6 only\n"); exit(2); }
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


static void setpat(Cfg &C, const char *s) {
  C.P = 0; const char *p = s; while (*p) { C.kp[C.P++] = atoi(p); while (*p && *p != ',') p++; if (*p == ',') p++; }
  for (int i = 0; i < C.P; i++) { C.kmin = min(C.kmin, C.kp[i]); C.kmax = max(C.kmax, C.kp[i]); }
}

// ---- selftest: brute force on a tiny ring
static int bt_selftest() {
  int fails = 0;
  // w359: V = 4 cases (generic step): memory >= step, memory < step (L5 k3), memory 0 (L4 k4: plain VQ), mixed steps; and the V <= 2
  // cases again through the generic step (gen = 1)
  struct Case { int L, V, N; const char *pat; int gen; } cases[] = { {6,1,8,"2",0}, {6,1,8,"1,2",0}, {7,1,6,"2,3",0}, {6,2,8,"2",0}, {7,2,6,"2,3",0}, {6,1,12,"1",0},
    {6,4,8,"2",0}, {6,4,12,"3",0}, {5,4,8,"3",0}, {4,4,8,"4",0}, {7,4,8,"3,4",0}, {6,1,8,"1,2",1}, {7,2,6,"2,3",1} };
  for (auto &cs : cases) {
    Cfg C; C.L = cs.L; C.V = cs.V; C.N = cs.N; C.T = cs.N / cs.V; setpat(C, cs.pat); C.S = (size_t)1 << C.L; C.force_generic = cs.gen;
    vector<Q> cb(C.S * C.V); u64 rs = 99; for (auto &v : cb) v = (Q)lround(gauss(&rs) * 30); C.cb = cb.data();
    int nbad = 0, ntest = 12;
    for (int mode = 0; mode < (C.generic() ? 1 : 3); mode++) {   // 0 exact, 1 beam B = all memories, 2 beam B = 2^5 (only checked to be >= exact optimum)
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
    printf("selftest L=%d V=%d N=%d pat=%s%s: %d failures\n", cs.L, cs.V, cs.N, cs.pat, C.generic() ? " (generic step)" : "", nbad); fails += nbad;
  }
  printf("selftest total failures %d\n", fails); return fails != 0;
}

