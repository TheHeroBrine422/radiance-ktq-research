// btlib.cpp (w289): bt.cpp's exact tail-biting encoder as a shared library for real tiles (w277's bt.cpp, unchanged, included below).
// build: g++ -O3 -march=native -fopenmp -shared -fPIC -o libbt.so btlib.cpp
#define main bt_main_unused
#include "bt.cpp"
#undef main

// x: n tiles of 256 values in cb-unit scale (sd-1 grid), cb: int8 [2^L], qs: value = q * qs, pat: "2" / "2,3" / "4".
// out: n tiles of 256 reconstructed values (qs * cb[path]), cost: per-tile sum of squared error (same units as x). Exact search, two-pass tail-biting as bt.
extern "C" int bt_encode(const float *x, float *out, double *cost, int n, const int8_t *cb, float qs, int L, const char *pat, int nthreads) {
  Cfg C; C.L = L; C.V = 1; C.N = 256; C.T = 256; setpat(C, pat); C.S = (size_t)1 << L; C.cb = cb; C.qs = qs; C.beam = false;
  int bad = 0; omp_set_num_threads(nthreads);
  #pragma omp parallel
  {
    Work W; W.init(C); vector<u32> path(C.T);
    #pragma omp for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) {
      double d = encode_tile(C, W, x + (size_t)i * 256, 1.0, path.data());
      if (cost) cost[i] = d * 256.0;
      for (int t = 0; t < C.T; t++) out[(size_t)i * 256 + t] = (float)(qs * (double)cb[path[t]]);
    }
    #pragma omp critical
    bad += W.bad;
  }
  return bad;
}

// ======================= per-survivor LDLQ inside the 16-column block (CV-C1, w289) =======================
// The tile is 16 rows x 16 columns flattened row-major: step t = 16 r + j is column j of row r. The block-LDLQ loss of a row is |(x - q) V|^2, V = inv(U_bb) upper triangular, so
// e_j = sum_{i <= j} (x_i - q_i) V_ij is causal in the column order. Per-survivor processing: every survivor (one per memory) carries pend[q] = sum_{i < j} (x_i - q_i) V_iq for the
// remaining columns q of its row; the branch metric of choosing value c at column j is (pend[j] + (x_j - c) V_jj)^2 = V_jj^2 (x_j + pend[j] / V_jj - c)^2 (a per-predecessor target).
// Row boundaries (j = 15 -> 0) reset pend. Everything in the int8-grid units of bt (x / qs); Vq = V * qs so that e is in the same units as the plain-error metric of bt.
template<int K>
static void psp_step_avx(const float *cur, const float *xe, float *nw, u8 *bt, const Q *cb, int L, int Wn, float w2) {
#ifdef __AVX512F__
  const size_t Mn = (size_t)1 << Wn; const int ntop = 1 << (L - Wn);
  const __m512 vw = _mm512_set1_ps(w2);
  __m512i perm = _mm512_setzero_si512(); if (K < 4) { int ix[16]; for (int l = 0; l < 16; l++) ix[l] = l >> K; perm = _mm512_loadu_si512(ix); }
  auto ld = [&](const float *p) -> __m512 {
    if (K >= 4) return _mm512_set1_ps(p[0]);
    if (K == 3) return _mm512_permutexvar_ps(perm, _mm512_castps128_ps512(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)p))));
    if (K == 2) return _mm512_permutexvar_ps(perm, _mm512_castps128_ps512(_mm_loadu_ps(p)));
    return _mm512_permutexvar_ps(perm, _mm512_castps256_ps512(_mm256_loadu_ps(p)));
  };
  for (size_t m = 0; m < Mn; m += 16) {
    __m512 acc = _mm512_set1_ps(3e30f); __m512i arg = _mm512_setzero_si512();
    for (int top = 0; top < ntop; top++) {
      const size_t pi = ((size_t)top << (Wn - K)) + (m >> K);
      __m512 cv = ld(cur + pi), xv = ld(xe + pi);
      const size_t o = ((size_t)top << Wn) + m;
      __m512 a = _mm512_sub_ps(LOAD16(cb + o), xv);
      __m512 d = _mm512_fmadd_ps(_mm512_mul_ps(a, a), vw, cv);
      __mmask16 lt = _mm512_cmp_ps_mask(d, acc, _CMP_LT_OQ);
      acc = _mm512_mask_mov_ps(acc, lt, d); arg = _mm512_mask_set1_epi32(arg, lt, top);
    }
    _mm512_storeu_ps(nw + m, acc); _mm_storeu_si128((__m128i *)(bt + m), _mm512_cvtepi32_epi8(arg));
  }
#else
  fprintf(stderr, "psp needs AVX-512\n"); exit(2);
#endif
}
static void psp_dispatch(int k, const float *cur, const float *xe, float *nw, u8 *bt, const Q *cb, int L, int Wn, float w2) {
  switch (k) {
    case 1: psp_step_avx<1>(cur, xe, nw, bt, cb, L, Wn, w2); break; case 2: psp_step_avx<2>(cur, xe, nw, bt, cb, L, Wn, w2); break;
    case 3: psp_step_avx<3>(cur, xe, nw, bt, cb, L, Wn, w2); break; case 4: psp_step_avx<4>(cur, xe, nw, bt, cb, L, Wn, w2); break;
    case 5: psp_step_avx<5>(cur, xe, nw, bt, cb, L, Wn, w2); break; case 6: psp_step_avx<6>(cur, xe, nw, bt, cb, L, Wn, w2); break;
    default: fprintf(stderr, "k=%d unsupported\n", k); exit(2);
  }
}
struct PspWork { vector<float> c0, c1, xe, dd; vector<float> pa[32], pb[32]; vector<int> idx; vector<u8> bp; };   // w294: 32 pend arrays (2 slots) for psp_pass_ord

// one pass; x in cb units (x / qs), Vq = V * qs (16 x 16 row-major, upper triangular). returns the best cost (the true block-LDLQ loss of the survivor path).
// pend is stored per column q as a plain array over memories (structure of arrays), so the target update is contiguous and the survivor copy is one gather per column.
static float psp_pass(const Cfg &C, PspWork &W, const float *x, const float *Vq, bool free, u32 c, u32 *path, u32 *c_out, bool *ok, int nfree = 1) {
  const int T = C.T, L = C.L; const size_t Mmax = (size_t)1 << (L - C.kmin);
  float *cur = W.c0.data(), *nw = W.c1.data(); u8 *bp = W.bp.data();
  float *P[16], *Pn[16]; for (int q = 0; q < 16; q++) { P[q] = W.pa[q].data(); Pn[q] = W.pb[q].data(); }
  size_t Mp = (size_t)1 << (L - C.k(0));
  if (free) for (size_t m = 0; m < Mp; m++) cur[m] = 0; else { for (size_t m = 0; m < Mp; m++) cur[m] = 1e30f; cur[c] = 0; }
  for (int q = 0; q < 16; q++) memset(P[q], 0, Mp * sizeof(float));
  for (int t = 0; t < T; t++) {
    const int j = t & 15, k = C.k(t), Wn = C.Wn(t); const float vjj = Vq[j * 16 + j], xt = x[t]; const size_t Mc = (size_t)1 << (L - k), Mn = (size_t)1 << Wn;
    { const float inv = 1.0f / vjj; const float *pj = P[j]; float *xe = W.xe.data();
      #pragma omp simd
      for (size_t m = 0; m < Mc; m++) xe[m] = xt + pj[m] * inv; }
    psp_dispatch(k, cur, W.xe.data(), nw, bp + (size_t)t * Mmax, C.cb, L, Wn, vjj * vjj);
    if (j == 15) { for (int q = 0; q < 16; q++) memset(Pn[q], 0, Mn * sizeof(float)); }
    else {
      const u8 *btt = bp + (size_t)t * Mmax; int *ix = W.idx.data(); float *dd = W.dd.data();
      #ifdef __AVX512F__
      const __m512 vxt = _mm512_set1_ps(xt); const __m512i lm = _mm512_set1_epi32((int)(((u32)1 << Wn) - 1)); (void)lm;
      for (size_t m = 0; m < Mn; m += 16) {
        __m512i top = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(btt + m)));
        __m512i mm = _mm512_add_epi32(_mm512_set1_epi32((int)m), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        __m512i s = _mm512_or_si512(_mm512_slli_epi32(top, Wn), mm);
        __m512i mp = _mm512_srli_epi32(s, k);
        __m512i raw = _mm512_i32gather_epi32(s, (const void *)C.cb, 1);
        __m512i sv = _mm512_srai_epi32(_mm512_slli_epi32(raw, 24), 24);
        __m512 d = _mm512_sub_ps(vxt, _mm512_cvtepi32_ps(sv));
        _mm512_storeu_si512(ix + m, mp); _mm512_storeu_ps(dd + m, d);
      }
      for (int q = j + 1; q < 16; q++) {
        const float vjq = Vq[j * 16 + q]; const __m512 vv = _mm512_set1_ps(vjq); const float *src = P[q]; float *dst = Pn[q];
        for (size_t m = 0; m < Mn; m += 16) {
          __m512 g = _mm512_i32gather_ps(_mm512_loadu_si512(ix + m), src, 4);
          _mm512_storeu_ps(dst + m, _mm512_fmadd_ps(_mm512_loadu_ps(dd + m), vv, g));
        }
      }
      #else
      fprintf(stderr, "psp needs AVX-512\n"); exit(2);
      #endif
    }
    swap(cur, nw); for (int q = 0; q < 16; q++) swap(P[q], Pn[q]);
  }
  const size_t Mf = (size_t)1 << C.Wn(T - 1); size_t me = c; float best;
  if (free && nfree > 1) {                 // w294: the nfree cheapest end memories, each traced back to T/2 -> candidate start memories (pass 2 starts)
    vector<pair<float, u32>> e(Mf); for (size_t m = 0; m < Mf; m++) e[m] = {cur[m], (u32)m};
    const int nk = (int)min((size_t)nfree, Mf); partial_sort(e.begin(), e.begin() + nk, e.end());
    for (int i = 0; i < nk; i++) { size_t mm = e[i].second; for (int t = T - 1; t >= T / 2; t--) { u32 s = ((u32)bp[(size_t)t * Mmax + mm] << C.Wn(t)) | (u32)mm; mm = s >> C.k(t); } c_out[i] = (u32)mm; }
    return e[0].first;
  }
  if (free) { me = 0; for (size_t m = 1; m < Mf; m++) if (cur[m] < cur[me]) me = m; }
  best = cur[me];
  size_t m = me; int tstop = (path || !free) ? 0 : T / 2;
  for (int t = T - 1; t >= tstop; t--) { u32 s = ((u32)bp[(size_t)t * Mmax + m] << C.Wn(t)) | (u32)m; if (path) path[t] = s; m = s >> C.k(t); }
  if (free) { if (c_out) *c_out = (u32)m; } else if (ok) *ok = (m == c);
  return best;
}

extern "C" int bt_encode_psp(const float *x, float *out, double *cost, int n, const int8_t *cb, float qs, int L, const char *pat, const float *V, int nthreads) {
  Cfg C; C.L = L; C.V = 1; C.N = 256; C.T = 256; setpat(C, pat); C.S = (size_t)1 << L; C.cb = cb; C.qs = qs; C.beam = false;
  float Vq[256]; for (int i = 0; i < 256; i++) Vq[i] = V[i] * qs;
  int bad = 0; omp_set_num_threads(nthreads);
  #pragma omp parallel
  {
    PspWork W; size_t Mmax = (size_t)1 << (L - C.kmin);
    W.c0.assign(Mmax, 0); W.c1.assign(Mmax, 0); W.xe.assign(Mmax, 0); W.dd.assign(Mmax, 0); W.idx.assign(Mmax, 0); W.bp.assign((size_t)C.T * Mmax, 0);
    for (int q = 0; q < 16; q++) { W.pa[q].assign(Mmax, 0); W.pb[q].assign(Mmax, 0); }
    vector<float> xr(256), xs(256); vector<u32> path(C.T);
    #pragma omp for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) {
      const float *xo = x + (size_t)i * 256; const double f = qs;
      for (int q = 0; q < 256; q++) xr[q] = (float)(xo[(q + 128) % 256] / f);
      u32 c0 = 0; psp_pass(C, W, xr.data(), Vq, true, 0, nullptr, &c0, nullptr);
      for (int q = 0; q < 256; q++) xs[q] = (float)(xo[q] / f);
      bool ok = true; float best = psp_pass(C, W, xs.data(), Vq, false, c0, path.data(), nullptr, &ok);
      double d2 = 0;
      for (int t = 0; t < 256; t++) { out[(size_t)i * 256 + t] = (float)(qs * (double)cb[path[t]]); double a = out[(size_t)i * 256 + t] - xo[t]; d2 += a * a; }
      if (cost) cost[i] = best;                    // the survivor path's block-LDLQ loss in bt's units (cb-grid^2)
      if (!ok) {
        #pragma omp atomic
        bad++;
      }
    }
  }
  return bad;
}


// ======================= w294: N candidates per tile for the beam over blocks (CV-C1 lookahead) =======================
// Pass 1 (free, rotated by 128 as bt_encode_psp) keeps the ncand cheapest end memories and traces each back to the tile start; pass 2 runs the constrained per-survivor
// search from each DISTINCT start memory. out [n, ncand, 256] reconstructions, cost [n, ncand] = the candidate's block-LDLQ loss (bt units, as bt_encode_psp), 1e30 for
// duplicate / failed starts. Candidate 0 is bt_encode_psp's path (same pass-1 argmin start) -> ncand = 1 reproduces bt_encode_psp bit for bit.
extern "C" int bt_encode_psp_nbest(const float *x, float *out, double *cost, int n, int ncand, const int8_t *cb, float qs, int L, const char *pat, const float *V, int nthreads) {
  Cfg C; C.L = L; C.V = 1; C.N = 256; C.T = 256; setpat(C, pat); C.S = (size_t)1 << L; C.cb = cb; C.qs = qs; C.beam = false;
  float Vq[256]; for (int i = 0; i < 256; i++) Vq[i] = V[i] * qs;
  int bad = 0; omp_set_num_threads(nthreads);
  #pragma omp parallel
  {
    PspWork W; size_t Mmax = (size_t)1 << (L - C.kmin);
    W.c0.assign(Mmax, 0); W.c1.assign(Mmax, 0); W.xe.assign(Mmax, 0); W.dd.assign(Mmax, 0); W.idx.assign(Mmax, 0); W.bp.assign((size_t)C.T * Mmax, 0);
    for (int q = 0; q < 16; q++) { W.pa[q].assign(Mmax, 0); W.pb[q].assign(Mmax, 0); }
    vector<float> xr(256), xs(256); vector<u32> path(C.T), cs(ncand);
    #pragma omp for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) {
      const float *xo = x + (size_t)i * 256; const double f = qs;
      for (int q = 0; q < 256; q++) xr[q] = (float)(xo[(q + 128) % 256] / f);
      if (ncand == 1) psp_pass(C, W, xr.data(), Vq, true, 0, nullptr, cs.data(), nullptr);
      else psp_pass(C, W, xr.data(), Vq, true, 0, nullptr, cs.data(), nullptr, ncand);
      for (int q = 0; q < 256; q++) xs[q] = (float)(xo[q] / f);
      for (int j = 0; j < ncand; j++) {
        float *o = out + ((size_t)i * ncand + j) * 256; bool dup = false;
        for (int jj = 0; jj < j; jj++) if (cs[jj] == cs[j]) dup = true;
        if (dup) { cost[(size_t)i * ncand + j] = 1e30; for (int t = 0; t < 256; t++) o[t] = 0; continue; }
        bool ok = true; float best = psp_pass(C, W, xs.data(), Vq, false, cs[j], path.data(), nullptr, &ok);
        for (int t = 0; t < 256; t++) o[t] = (float)(qs * (double)cb[path[t]]);
        cost[(size_t)i * ncand + j] = ok ? best : 1e30;
        if (!ok && j == 0) {
          #pragma omp atomic
          bad++;
        }
      }
    }
  }
  return bad;
}

// ======================= w294: per-survivor block LDLQ for ANY trellis visiting order of the tile (production tensor-core order) =======================
// The trellis step t codes the weight of column-slot col_of[t] (0..NCOL-1; a slot = one output channel = one independent block-LDLQ row) at position
// pos_of[t] of that slot's visiting order (0..15, increasing within a slot); V (16 x 16) is upper triangular IN THAT VISITING ORDER (V V^T = the slot's
// block metric permuted to the order), shared by the slots. Every survivor carries pend[slot][q] for the not-yet-coded positions of every slot; reset_after[t]
// = 1 ends a group (all slots complete): pend is cleared. NCOL = 1, pos_of[t] = t % 16, reset_after at t % 16 == 15 is w289's psp (bt_encode_psp).
// Production (exllamav3 tensor_core_perm on a (16 input x 16 output) tile): groups of 32 steps code 2 output channels, 16 input rows each, interleaved 4 + 4.
static float psp_pass_ord(const Cfg &C, PspWork &W, const float *x, const float *Vq, bool free, u32 c, u32 *path, u32 *c_out, bool *ok,
                          const u8 *col_of, const u8 *pos_of, const u8 *reset_after, int ncol) {
  const int T = C.T, L = C.L; const size_t Mmax = (size_t)1 << (L - C.kmin);
  float *cur = W.c0.data(), *nw = W.c1.data(); u8 *bp = W.bp.data();
  vector<float *> P(16 * ncol), Pn(16 * ncol);
  for (int q = 0; q < 16 * ncol; q++) { P[q] = W.pa[q].data(); Pn[q] = W.pb[q].data(); }
  size_t Mp = (size_t)1 << (L - C.k(0));
  if (free) for (size_t m = 0; m < Mp; m++) cur[m] = 0; else { for (size_t m = 0; m < Mp; m++) cur[m] = 1e30f; cur[c] = 0; }
  for (int q = 0; q < 16 * ncol; q++) memset(P[q], 0, Mp * sizeof(float));
  int done[8] = {0};                                  // positions coded so far per slot in the current group
  for (int t = 0; t < T; t++) {
    const int cs = col_of[t], j = pos_of[t], k = C.k(t), Wn = C.Wn(t); const float vjj = Vq[j * 16 + j], xt = x[t];
    const size_t Mc = (size_t)1 << (L - k), Mn = (size_t)1 << Wn;
    { const float inv = 1.0f / vjj; const float *pj = P[cs * 16 + j]; float *xe = W.xe.data();
      #pragma omp simd
      for (size_t m = 0; m < Mc; m++) xe[m] = xt + pj[m] * inv; }
    psp_dispatch(k, cur, W.xe.data(), nw, bp + (size_t)t * Mmax, C.cb, L, Wn, vjj * vjj);
    done[cs] = j + 1;
    if (reset_after[t]) { for (int q = 0; q < 16 * ncol; q++) memset(Pn[q], 0, Mn * sizeof(float)); for (int s = 0; s < ncol; s++) done[s] = 0; }
    else {
      const u8 *btt = bp + (size_t)t * Mmax; int *ix = W.idx.data(); float *dd = W.dd.data();
      #ifdef __AVX512F__
      const __m512 vxt = _mm512_set1_ps(xt);
      for (size_t m = 0; m < Mn; m += 16) {
        __m512i top = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(btt + m)));
        __m512i mm = _mm512_add_epi32(_mm512_set1_epi32((int)m), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        __m512i s = _mm512_or_si512(_mm512_slli_epi32(top, Wn), mm);
        __m512i mp = _mm512_srli_epi32(s, k);
        __m512i raw = _mm512_i32gather_epi32(s, (const void *)C.cb, 1);
        __m512i sv = _mm512_srai_epi32(_mm512_slli_epi32(raw, 24), 24);
        __m512 d = _mm512_sub_ps(vxt, _mm512_cvtepi32_ps(sv));
        _mm512_storeu_si512(ix + m, mp); _mm512_storeu_ps(dd + m, d);
      }
      for (int sl = 0; sl < ncol; sl++)
        for (int q = done[sl]; q < 16; q++) {
          const float *src = P[sl * 16 + q]; float *dst = Pn[sl * 16 + q];
          if (sl == cs) {
            const __m512 vv = _mm512_set1_ps(Vq[j * 16 + q]);
            for (size_t m = 0; m < Mn; m += 16) _mm512_storeu_ps(dst + m, _mm512_fmadd_ps(_mm512_loadu_ps(dd + m), vv, _mm512_i32gather_ps(_mm512_loadu_si512(ix + m), src, 4)));
          } else {
            for (size_t m = 0; m < Mn; m += 16) _mm512_storeu_ps(dst + m, _mm512_i32gather_ps(_mm512_loadu_si512(ix + m), src, 4));
          }
        }
      #else
      fprintf(stderr, "psp needs AVX-512\n"); exit(2);
      #endif
    }
    swap(cur, nw); for (int q = 0; q < 16 * ncol; q++) swap(P[q], Pn[q]);
  }
  const size_t Mf = (size_t)1 << C.Wn(T - 1); size_t me = c; float best;
  if (free) { me = 0; for (size_t m = 1; m < Mf; m++) if (cur[m] < cur[me]) me = m; }
  best = cur[me];
  size_t m = me; int tstop = (path || !free) ? 0 : T / 2;
  for (int t = T - 1; t >= tstop; t--) { u32 s = ((u32)bp[(size_t)t * Mmax + m] << C.Wn(t)) | (u32)m; if (path) path[t] = s; m = s >> C.k(t); }
  if (free) { if (c_out) *c_out = (u32)m; } else if (ok) *ok = (m == c);
  return best;
}

// x: n tiles of 256 values IN TRELLIS ORDER (sd-1 units); col_of / pos_of / reset_after: the order description for the tile's 256 steps (as psp_pass_ord);
// the free pass runs on the tile rotated by 128 steps (as bt_encode_psp), so the order arrays are rotated with it. cost = survivor block-LDLQ loss (x units).
extern "C" int bt_encode_psp_ord(const float *x, float *out, double *cost, int n, const int8_t *cb, float qs, int L, const char *pat, const float *V,
                                 const uint8_t *col_of, const uint8_t *pos_of, const uint8_t *reset_after, int ncol, int nthreads) {
  Cfg C; C.L = L; C.V = 1; C.N = 256; C.T = 256; setpat(C, pat); C.S = (size_t)1 << L; C.cb = cb; C.qs = qs; C.beam = false;
  if (ncol > 2) { fprintf(stderr, "ncol <= 2\n"); exit(2); }
  float Vq[256]; for (int i = 0; i < 256; i++) Vq[i] = V[i] * qs;
  u8 colr[256], posr[256], rstr[256];
  for (int t = 0; t < 256; t++) { colr[t] = col_of[(t + 128) % 256]; posr[t] = pos_of[(t + 128) % 256]; rstr[t] = reset_after[(t + 128) % 256]; }
  int bad = 0; omp_set_num_threads(nthreads);
  #pragma omp parallel
  {
    PspWork W; size_t Mmax = (size_t)1 << (L - C.kmin);
    W.c0.assign(Mmax, 0); W.c1.assign(Mmax, 0); W.xe.assign(Mmax, 0); W.dd.assign(Mmax, 0); W.idx.assign(Mmax, 0); W.bp.assign((size_t)C.T * Mmax, 0);
    for (int q = 0; q < 16 * ncol; q++) { W.pa[q].assign(Mmax, 0); W.pb[q].assign(Mmax, 0); }
    vector<float> xr(256), xs(256); vector<u32> path(C.T);
    #pragma omp for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) {
      const float *xo = x + (size_t)i * 256; const double f = qs;
      for (int q = 0; q < 256; q++) xr[q] = (float)(xo[(q + 128) % 256] / f);
      u32 c0 = 0; psp_pass_ord(C, W, xr.data(), Vq, true, 0, nullptr, &c0, nullptr, colr, posr, rstr, ncol);
      for (int q = 0; q < 256; q++) xs[q] = (float)(xo[q] / f);
      bool ok = true; float best = psp_pass_ord(C, W, xs.data(), Vq, false, c0, path.data(), nullptr, &ok, col_of, pos_of, reset_after, ncol);
      for (int t = 0; t < 256; t++) out[(size_t)i * 256 + t] = (float)(qs * (double)cb[path[t]]);
      if (cost) cost[i] = best;
      if (!ok) {
        #pragma omp atomic
        bad++;
      }
    }
  }
  return bad;
}

// ======================= w294: survivor-major (AoS) pending corrections: same math as psp_pass_ord, one 64-byte row per survivor and slot =======================
// pend of survivor m lives at PA[(m * ncol + slot) * 16 + q]; the survivor copy is one row load + one FMA (V row of the coded position, zero at q <= j) + one store
// per slot, instead of one gather per pending position (psp_pass / psp_pass_ord). Bit-identical to psp_pass_ord (same FMA per element).
struct PspAos { vector<float> c0, c1, xe; vector<float> pa, pb; vector<u8> bp; };
static float psp_pass_aos(const Cfg &C, PspAos &W, const float *x, const float *Vq, bool free, u32 c, u32 *path, u32 *c_out, bool *ok,
                          const u8 *col_of, const u8 *pos_of, const u8 *reset_after, int ncol) {
#ifdef __AVX512F__
  const int T = C.T, L = C.L; const size_t Mmax = (size_t)1 << (L - C.kmin); const int RW = 16 * ncol;
  float *cur = W.c0.data(), *nw = W.c1.data(); u8 *bp = W.bp.data(); float *PA = W.pa.data(), *PB = W.pb.data();
  alignas(64) float Vrow[16][16];                      // Vrow[j][q] = Vq[j][q] for q > j, else 0
  for (int j = 0; j < 16; j++) for (int q = 0; q < 16; q++) Vrow[j][q] = q > j ? Vq[j * 16 + q] : 0.f;
  size_t Mp = (size_t)1 << (L - C.k(0));
  if (free) for (size_t m = 0; m < Mp; m++) cur[m] = 0; else { for (size_t m = 0; m < Mp; m++) cur[m] = 1e30f; cur[c] = 0; }
  memset(PA, 0, Mp * RW * sizeof(float));
  for (int t = 0; t < T; t++) {
    const int cs = col_of[t], j = pos_of[t], k = C.k(t), Wn = C.Wn(t); const float vjj = Vq[j * 16 + j], xt = x[t];
    const size_t Mc = (size_t)1 << (L - k), Mn = (size_t)1 << Wn;
    { const float inv = 1.0f / vjj; float *xe = W.xe.data(); const float *pj = PA + cs * 16 + j;
      for (size_t m = 0; m < Mc; m++) xe[m] = xt + pj[m * RW] * inv; }
    psp_dispatch(k, cur, W.xe.data(), nw, bp + (size_t)t * Mmax, C.cb, L, Wn, vjj * vjj);
    if (reset_after[t]) memset(PB, 0, Mn * RW * sizeof(float));
    else {
      const u8 *btt = bp + (size_t)t * Mmax; const __m512 vr = _mm512_load_ps(Vrow[j]);
      for (size_t m = 0; m < Mn; m++) {
        const u32 s = ((u32)btt[m] << Wn) | (u32)m; const size_t pm = s >> k;
        const float d = xt - (float)C.cb[s];
        const float *src = PA + pm * RW; float *dst = PB + m * RW;
        for (int sl = 0; sl < ncol; sl++) {
          __m512 r = _mm512_loadu_ps(src + 16 * sl);
          if (sl == cs) r = _mm512_fmadd_ps(_mm512_set1_ps(d), vr, r);
          _mm512_storeu_ps(dst + 16 * sl, r);
        }
      }
    }
    swap(cur, nw); swap(PA, PB);
  }
  const size_t Mf = (size_t)1 << C.Wn(T - 1); size_t me = c; float best;
  if (free) { me = 0; for (size_t m = 1; m < Mf; m++) if (cur[m] < cur[me]) me = m; }
  best = cur[me];
  size_t m = me; int tstop = (path || !free) ? 0 : T / 2;
  for (int t = T - 1; t >= tstop; t--) { u32 s = ((u32)bp[(size_t)t * Mmax + m] << C.Wn(t)) | (u32)m; if (path) path[t] = s; m = s >> C.k(t); }
  if (free) { if (c_out) *c_out = (u32)m; } else if (ok) *ok = (m == c);
  return best;
#else
  fprintf(stderr, "psp needs AVX-512\n"); exit(2);
#endif
}

extern "C" int bt_encode_psp_aos(const float *x, float *out, double *cost, int n, const int8_t *cb, float qs, int L, const char *pat, const float *V,
                                 const uint8_t *col_of, const uint8_t *pos_of, const uint8_t *reset_after, int ncol, int nthreads) {
  Cfg C; C.L = L; C.V = 1; C.N = 256; C.T = 256; setpat(C, pat); C.S = (size_t)1 << L; C.cb = cb; C.qs = qs; C.beam = false;
  if (ncol > 2) { fprintf(stderr, "ncol <= 2\n"); exit(2); }
  float Vq[256]; for (int i = 0; i < 256; i++) Vq[i] = V[i] * qs;
  u8 colr[256], posr[256], rstr[256];
  for (int t = 0; t < 256; t++) { colr[t] = col_of[(t + 128) % 256]; posr[t] = pos_of[(t + 128) % 256]; rstr[t] = reset_after[(t + 128) % 256]; }
  int bad = 0; omp_set_num_threads(nthreads);
  #pragma omp parallel
  {
    PspAos W; size_t Mmax = (size_t)1 << (L - C.kmin);
    W.c0.assign(Mmax, 0); W.c1.assign(Mmax, 0); W.xe.assign(Mmax, 0); W.bp.assign((size_t)C.T * Mmax, 0);
    W.pa.assign(Mmax * 16 * ncol, 0); W.pb.assign(Mmax * 16 * ncol, 0);
    vector<float> xr(256), xs(256); vector<u32> path(C.T);
    #pragma omp for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) {
      const float *xo = x + (size_t)i * 256; const double f = qs;
      for (int q = 0; q < 256; q++) xr[q] = (float)(xo[(q + 128) % 256] / f);
      u32 c0 = 0; psp_pass_aos(C, W, xr.data(), Vq, true, 0, nullptr, &c0, nullptr, colr, posr, rstr, ncol);
      for (int q = 0; q < 256; q++) xs[q] = (float)(xo[q] / f);
      bool ok = true; float best = psp_pass_aos(C, W, xs.data(), Vq, false, c0, path.data(), nullptr, &ok, col_of, pos_of, reset_after, ncol);
      for (int t = 0; t < 256; t++) out[(size_t)i * 256 + t] = (float)(qs * (double)cb[path[t]]);
      if (cost) cost[i] = best;
      if (!ok) {
        #pragma omp atomic
        bad++;
      }
    }
  }
  return bad;
}

// ======================= w294: per-survivor search under a FULL in-tile metric (two-sided LDLQ: D_in (x) D_out, any trellis order) =======================
// V (256 x 256, row-major) upper triangular in the trellis visiting order, V V^T = the tile's metric in that order; every survivor carries pend[q] for all
// not-yet-coded steps q > t of the tile (survivor-major rows of 256 floats; only the live part q > t is copied). Vrot: the same for the sequence rotated by
// 128 steps (the free pass of the tail-biting search starts there; the factor depends on the order). No resets: the whole tile is one coupled block.
struct PspFull { vector<float> c0, c1, xe; vector<float> pa, pb; vector<u8> bp; };
static float psp_pass_full(const Cfg &C, PspFull &W, const float *x, const float *Vq, bool free, u32 c, u32 *path, u32 *c_out, bool *ok) {
#ifdef __AVX512F__
  const int T = C.T, L = C.L; const size_t Mmax = (size_t)1 << (L - C.kmin); const int RW = 256;
  float *cur = W.c0.data(), *nw = W.c1.data(); u8 *bp = W.bp.data(); float *PA = W.pa.data(), *PB = W.pb.data();
  size_t Mp = (size_t)1 << (L - C.k(0));
  if (free) for (size_t m = 0; m < Mp; m++) cur[m] = 0; else { for (size_t m = 0; m < Mp; m++) cur[m] = 1e30f; cur[c] = 0; }
  memset(PA, 0, Mp * RW * sizeof(float));
  for (int t = 0; t < T; t++) {
    const int k = C.k(t), Wn = C.Wn(t); const float vtt = Vq[t * 256 + t], xt = x[t];
    const size_t Mc = (size_t)1 << (L - k), Mn = (size_t)1 << Wn;
    { const float inv = 1.0f / vtt; float *xe = W.xe.data(); for (size_t m = 0; m < Mc; m++) xe[m] = xt + PA[m * RW + t] * inv; }
    psp_dispatch(k, cur, W.xe.data(), nw, bp + (size_t)t * Mmax, C.cb, L, Wn, vtt * vtt);
    if (t + 1 < T) {
      const u8 *btt = bp + (size_t)t * Mmax; const int q0 = (t + 1) & ~15;          // copy from the 16-aligned block holding t + 1
      const float *vr = Vq + (size_t)t * 256;
      for (size_t m = 0; m < Mn; m++) {
        const u32 s = ((u32)btt[m] << Wn) | (u32)m; const size_t pm = s >> k;
        const __m512 d = _mm512_set1_ps(xt - (float)C.cb[s]);
        const float *src = PA + pm * RW; float *dst = PB + m * RW;
        for (int q = q0; q < 256; q += 16) _mm512_storeu_ps(dst + q, _mm512_fmadd_ps(d, _mm512_loadu_ps(vr + q), _mm512_loadu_ps(src + q)));
      }
    }
    swap(cur, nw); swap(PA, PB);
  }
  const size_t Mf = (size_t)1 << C.Wn(T - 1); size_t me = c; float best;
  if (free) { me = 0; for (size_t m = 1; m < Mf; m++) if (cur[m] < cur[me]) me = m; }
  best = cur[me];
  size_t m = me; int tstop = (path || !free) ? 0 : T / 2;
  for (int t = T - 1; t >= tstop; t--) { u32 s = ((u32)bp[(size_t)t * Mmax + m] << C.Wn(t)) | (u32)m; if (path) path[t] = s; m = s >> C.k(t); }
  if (free) { if (c_out) *c_out = (u32)m; } else if (ok) *ok = (m == c);
  return best;
#else
  fprintf(stderr, "psp needs AVX-512\n"); exit(2);
#endif
}

// x: n tiles of 256 values in trellis order; V / Vrot: n x (256 x 256) per-tile factors (each tile its own metric: D_in,a (x) D_out,c), in bt's sd-1 units.
extern "C" int bt_encode_psp_full(const float *x, float *out, double *cost, int n, const int8_t *cb, float qs, int L, const char *pat, const float *V, const float *Vrot, int nthreads) {
  Cfg C; C.L = L; C.V = 1; C.N = 256; C.T = 256; setpat(C, pat); C.S = (size_t)1 << L; C.cb = cb; C.qs = qs; C.beam = false;
  int bad = 0; omp_set_num_threads(nthreads);
  #pragma omp parallel
  {
    PspFull W; size_t Mmax = (size_t)1 << (L - C.kmin);
    W.c0.assign(Mmax, 0); W.c1.assign(Mmax, 0); W.xe.assign(Mmax, 0); W.bp.assign((size_t)C.T * Mmax, 0); W.pa.assign(Mmax * 256, 0); W.pb.assign(Mmax * 256, 0);
    vector<float> xr(256), xs(256), Vq(65536), Vr(65536); vector<u32> path(C.T);
    #pragma omp for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) {
      const float *xo = x + (size_t)i * 256; const double f = qs;
      for (int q = 0; q < 65536; q++) { Vq[q] = V[(size_t)i * 65536 + q] * qs; Vr[q] = Vrot[(size_t)i * 65536 + q] * qs; }
      for (int q = 0; q < 256; q++) xr[q] = (float)(xo[(q + 128) % 256] / f);
      u32 c0 = 0; psp_pass_full(C, W, xr.data(), Vr.data(), true, 0, nullptr, &c0, nullptr);
      for (int q = 0; q < 256; q++) xs[q] = (float)(xo[q] / f);
      bool ok = true; float best = psp_pass_full(C, W, xs.data(), Vq.data(), false, c0, path.data(), nullptr, &ok);
      for (int t = 0; t < 256; t++) out[(size_t)i * 256 + t] = (float)(qs * (double)cb[path[t]]);
      if (cost) cost[i] = best;
      if (!ok) {
        #pragma omp atomic
        bad++;
      }
    }
  }
  return bad;
}
