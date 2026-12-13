// vchain.c (w361, #349) -- chained tail-biting bitshift-trellis search for the CPU stand-in of the production quantizer.
//
// A chain of n consecutive 16x16 tiles (256 ring positions each, the order rxq.cpukern.encode gets them in) is ONE tail-biting
// ring of L = 256 n positions: tile r's first windows read the last bits of tile r-1, and the chain's last bits wrap onto the first
// tile's start. n = 1 is the plain per-tile tail-biting search the GPU kernels (exllamav3 quantize_tiles / qtf2) run: a free run on
// the targets rolled by L/2 gives the wrap group at position 0, then one constrained run (ntry 1; ntry up to 16 tries more rolls).
//
// Step i shifts d_i = ka + bit (i mod 16) of MASK new bits in (rxq.deq.ring_plan: D(i) = KA + ((MASK >> (i & 15)) & 1)), the
// state is the 16-bit window ending at the step; value = cb[state] (no 0-bit steps: K >= 1, no salt).
// Search = viterbi3.c's fused form: gmin_i[g] = min over the 2^d_i predecessors of cost_{i-1}; one byte of backpointer per (step, group)
// (first-min j, strict-< rule: the same path viterbi3.c's backtrack re-forms).
//   gcc -O3 -march=native -fopenmp -shared -fPIC vchain.c -o libvchain.so
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#define VC_512 1
#endif

// Backpointers: row i (i = 1..L-1) = for every group g of the 2^(16 - d_i) groups the index j (the top d_i bits) of the best
// predecessor (j << (16 - d_i) | g) of cost_{i-1}; bytes at off[i]. The DP values live in two ping-pong rows (cur / nxt).
// (First version stored the float group minima instead: 4x the history writes, memory-bound at 14x on 36 threads.)

// one search over positions 0..L-1 of the ring rolled by `roll` (x and d both rolled; roll % 16 == 0 keeps d_i = d[i & 15]).
// c < 0: free start; else the start group (s_0 >> d_0) is c and the end state must wrap onto it ((s_{L-1} & (2^(16-d_0) - 1)) == c).
// Writes the state path st[L] (in rolled positions); returns the path cost (FLT_MAX: infeasible). xs: L floats of scratch.
static float run(const float* xt, int L, const float* cb, const int* dd, const size_t* off, int roll, int c,
                 uint8_t* bp, float* cur, float* nxt, float* xs, uint16_t* st) {
  const int NS = 65536;
  for (int i = 0; i < L; i++) xs[i] = xt[(i + roll) % L];
  { // step 0 -> row 1
    const int d1 = dd[1], SH = 16 - d1, NG = 1 << SH, NJ = 1 << d1, d0 = dd[0];
    uint8_t* b = bp + off[1];
    for (int g = 0; g < NG; g++) cur[g] = FLT_MAX, b[g] = 0;
    for (int j = 0; j < NJ; j++)
      for (int g = 0; g < NG; g++) {
        const int s = (j << SH) | g; const float d = xs[0] - cb[s];
        const float v = (c < 0 || (s >> d0) == c) ? d * d : FLT_MAX;
        if (j == 0) cur[g] = v; else if (v < cur[g]) { cur[g] = v; b[g] = (uint8_t)j; }
      }
  }
  for (int i = 1; i < L - 1; i++) {
    const float xi = xs[i]; const int dc = dd[i], dn = dd[i + 1];
    uint8_t* b = bp + off[i + 1];
    const int SH = 16 - dn, NG = 1 << SH, NJ = 1 << dn;
#ifdef VC_512
    {
      const __m512 xv = _mm512_set1_ps(xi);
      int pi[16]; for (int l = 0; l < 16; l++) pi[l] = l >> dc;
      const __m512i pidx = _mm512_loadu_si512((const void*)pi);
      const int sg = SH - dc;                      // (j << SH) >> dc = j << sg (SH >= dc since dc + dn <= 16)
      for (int g = 0; g < NG; g += 16) {
        __m512 acc; __m512i idx = _mm512_setzero_si512();
        { const __m512 gx = _mm512_permutexvar_ps(pidx, _mm512_loadu_ps(cur + (g >> dc)));
          const __m512 d = _mm512_sub_ps(xv, _mm512_loadu_ps(cb + g)); acc = _mm512_fmadd_ps(d, d, gx); }
        for (int j = 1; j < NJ; j++) {
          const int s = (j << SH) | g;
          const __m512 gx = _mm512_permutexvar_ps(pidx, _mm512_loadu_ps(cur + (j << sg) + (g >> dc)));
          const __m512 d = _mm512_sub_ps(xv, _mm512_loadu_ps(cb + s));
          const __m512 v = _mm512_fmadd_ps(d, d, gx);
          const __mmask16 m = _mm512_cmp_ps_mask(v, acc, _CMP_LT_OQ);
          acc = _mm512_mask_mov_ps(acc, m, v); idx = _mm512_mask_mov_epi32(idx, m, _mm512_set1_epi32(j));
        }
        _mm512_storeu_ps(nxt + g, acc); _mm_storeu_si128((__m128i*)(b + g), _mm512_cvtepi32_epi8(idx));
      }
    }
#else
    for (int g = 0; g < NG; g++) {
      float acc = 0; int bj = 0;
      for (int j = 0; j < NJ; j++) {
        const int s = (j << SH) | g; const float d = xi - cb[s]; const float v = cur[s >> dc] + d * d;
        if (j == 0 || v < acc) { acc = v; bj = j; }
      }
      nxt[g] = acc; b[g] = (uint8_t)bj;
    }
#endif
    { float* t = cur; cur = nxt; nxt = t; }
  }
  // last step L-1: costs from row L-1 (= cur), constrained end
  int sb = -1; float m = FLT_MAX;
  {
    const float xl = xs[L - 1]; const int dl = dd[L - 1];
    const int endmask = (1 << (16 - dd[0])) - 1;
    for (int s = 0; s < NS; s++) {
      if (c >= 0 && (s & endmask) != c) continue;
      const float d = xl - cb[s]; const float v = cur[s >> dl] + d * d;
      if (v < m) { m = v; sb = s; }
    }
  }
  if (sb < 0) return FLT_MAX;
  st[L - 1] = (uint16_t)sb;
  for (int i = L - 1; i > 0; i--) {
    const int g = st[i] >> dd[i], SH = 16 - dd[i];
    st[i - 1] = (uint16_t)(((int)bp[off[i] + g] << SH) | g);
  }
  return m;
}

// chains: nchains of clen[k] tiles starting at tile cstart[k]; x [ntiles][256]; st [ntiles][256] 16-bit states (ring order).
// d16[16]: step sizes of ring positions mod 16 (KA + mask bit). ntry <= 16 wrap candidates (rolls of the ring; 1 = exllamav3's NTRY 1).
// Returns 0, or -1 if a constrained run was infeasible for some chain.
int vc_encode(const float* x, uint16_t* st, const int* cstart, const int* clen, int nchains, const float* cb, const int* d16, int ntry) {
  static const int rolls[16] = {128, 64, 192, 32, 96, 160, 224, 16, 48, 80, 112, 144, 176, 208, 240, 0};
  int bad = 0;
#pragma omp parallel
  {
    uint8_t* bp = NULL; size_t Gcap = 0; float *cur = NULL, *nxt = NULL; size_t* off = NULL; int* dd = NULL; int Lcap = 0;
    uint16_t* s1 = NULL; uint16_t* best = NULL; float* xs = NULL;
#pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < nchains; k++) {
      const int L = 256 * clen[k];
      if (L > Lcap) {
        free(off); free(dd); free(s1); free(best); free(xs);
        off = malloc(sizeof(size_t) * (L + 1)); dd = malloc(sizeof(int) * L); s1 = malloc(2 * (size_t)L); best = malloc(2 * (size_t)L);
        xs = malloc(sizeof(float) * L); Lcap = L;
      }
      size_t tot = 0;
      for (int i = 0; i < L; i++) { dd[i] = d16[i & 15]; off[i] = tot; tot += (size_t)1 << (16 - dd[i]); }
      if (tot + 16 > Gcap) { free(bp); bp = malloc(tot + 16); Gcap = tot + 16; }
      if (!cur) { cur = malloc(sizeof(float) * (65536 + 16)); nxt = malloc(sizeof(float) * (65536 + 16)); }
      const float* xt = x + (size_t)cstart[k] * 256; float bm = FLT_MAX;
      for (int r = 0; r < ntry && r < 16; r++) {
        const int roll = (int)((long)rolls[r] * L / 256);
        run(xt, L, cb, dd, off, roll, -1, bp, cur, nxt, xs, s1);                         // free run, rolled
        const int c = s1[(L - roll) % L] >> dd[0];                            // wrap group at (unrolled) position 0
        const float m = run(xt, L, cb, dd, off, 0, c, bp, cur, nxt, xs, s1);             // constrained, unrolled
        if (m < bm) { bm = m; memcpy(best, s1, 2 * (size_t)L); }
      }
      if (bm == FLT_MAX) {
#pragma omp atomic write
        bad = 1;
      } else memcpy(st + (size_t)cstart[k] * 256, best, 2 * (size_t)L);
    }
    free(bp); free(cur); free(nxt); free(off); free(dd); free(s1); free(best); free(xs);
  }
  return bad ? -1 : 0;
}
