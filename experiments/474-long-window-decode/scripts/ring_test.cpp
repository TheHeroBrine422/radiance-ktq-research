#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#define LQ_EXL3V3_MAD_A 0xD0474Bu
#define LQ_EXL3V3_MAD_B 0x2545F491u
struct LongRun { int64_t first; int len; };
inline LongRun long_run(int64_t g, int64_t G, int chain, int shards) {
    const int64_t Q = G % shards ? G : G / shards, h = g % Q, nr = (Q + chain - 1) / chain, len = Q / nr, big = Q % nr;   /* big runs of len + 1, then len */
    const int64_t i = h < big * (len + 1) ? h / (len + 1) : big + (h - big * (len + 1)) / len;
    return { g - h + i * len + (i < big ? i : big), (int)(len + (i < big ? 1 : 0)) };
}
inline int64_t long_prev_tile(int64_t c, int64_t tn, int chain, int shards) {
    const LongRun u = long_run(c / 8, tn / 8, chain, shards);
    return (u.first + (c / 8 - u.first + u.len - 1) % u.len) * 8 + c % 8;
}
inline int lw_host_q(uint32_t s) {
    const uint32_t h = ((s & 0xFFFFFFu) * LQ_EXL3V3_MAD_A + LQ_EXL3V3_MAD_B) & 0x3F3F3F3Fu;
    return (int)((h * 0x01010101u) >> 24) - 126;
}
inline void lw_host_windows(const uint8_t* bits, int KA, uint32_t mask, int L, int N, uint32_t* w) {
    for (int t = 0; t < N; ++t) {
        uint32_t s = 0; int sh = 0;
        for (int i = 0; sh < L; ++i) { const int p = ((t - i) % N + N) % N; const int d = KA + (int)((mask >> (p & 15)) & 1u); s |= (uint32_t)(bits[p] & ((1u << d) - 1u)) << sh; sh += d; }
        w[t] = s & ((1u << L) - 1u);
    }
}
#include "w487_ref.h"
int main() {   // random new bits a ring, packed MSB first into k-major tiles in ktquant's ring order; its windows and values against Ref487's
  long n = 0, bad = 0; srand(5);
  for (int L : {20, 22, 24}) for (int chain : {1, 2, 4, 8}) for (int G : {8, 40, 36, 136, 96}) for (int m : {32, 40, 44, 48, 56, 64, 72, 80}) {
    const int sh = 4, tn = G * 8, KA = m / 16, k1 = 1; uint32_t mask = 0; for (int i = 0; i < 16; i++) mask |= (uint32_t)(Ref487::d(i, m) - KA) << i; (void)k1;
    std::vector<uint32_t> rec((size_t)tn * (m / 2), 0); std::vector<int> want((size_t)tn * 256);
    for (int c0 = 0; c0 < tn; c0++) {
      const LongRun u = long_run(c0 / 8, G, chain, sh); if (c0 / 8 != u.first) continue;
      const int N = 256 * u.len; std::vector<uint8_t> b(N); std::vector<uint32_t> w(N);
      for (int t = 0; t < N; t++) b[t] = rand() >> 7 & ((1 << Ref487::d(t, m)) - 1);
      lw_host_windows(b.data(), KA, mask, L, N, w.data());
      for (int t = 0, e = 0; t < N; t++) { if (t % 256 == 0) e = 0; const int c = c0 + 8 * (t / 256), d = Ref487::d(t, m); for (int i = d - 1; i >= 0; i--, e++) rec[(size_t)c * (m / 2) + e / 32] |= (uint32_t)(b[t] >> i & 1) << (31 - e % 32); want[(size_t)c * 256 + t % 256] = lw_host_q(w[t]); }
      for (int i = 0; i < u.len; i++) if (long_prev_tile(c0 + 8 * i, tn, chain, sh) != c0 + 8 * ((i + u.len - 1) % u.len)) bad++;
    }
    Ref487 r{}; r.v.lng = L; r.v.ring = 1; r.m = m; r.ntn = tn; r.ntk = 1; r.ring_q = G / sh; r.ring_n = chain; r.rec = rec.data();
    for (int c = 0; c < tn; c++) { int o[256]; r.tile(0, c, o); for (int p = 0; p < 256; p++) { n++; bad += o[p] - 126 != want[(size_t)c * 256 + p]; } }
  }
  printf("chained windows vs ktquant-w483's definition: %ld values, %ld differ\n", n, bad); return bad != 0;
}
