// rev_test.cpp (w490): the lead's identity, checked with w487's reference decoder (w487_ref.h). A code that reads the window's bits in reverse, on a stream b, gives the same values as the
// plain code with the same constants on the mirrored stream c, in the opposite order. n8, 8-tile ring, random stream. Build: g++ -O2 -std=c++17 -I<radiance-ktq-w490>/plugins/ktqi/tests rev_test.cpp
#include "w487_ref.h"
#include <cstdio>
#include <cstdlib>
int main() {
  struct { double K; int L; uint32_t C, A, B; int su, sc; } T[] = {   // the K 2.5 and K 3 codes of the confirmed table (three-byte sums aside: here all four bytes), and other rates / windows with the same constants
    {2.5, 20, 0xdbcd4, 0x363525, 0xa326bb46, 1, 1}, {3, 20, 0x2ec5c, 0x4a138a, 0x556a70a1, 0, 0}, {2, 20, 0xf737c, 0x98e335, 0xd1002201, 1, 1}, {4, 20, 0xc2fe1, 0x497fa0, 0x499bba37, 0, 0},
    {2.125, 20, 0x2ec5c, 0x4a138a, 0x556a70a1, 0, 0}, {2.25, 16, 0x2ec5c, 0x4a138a, 0x556a70a1, 0, 0}, {2.375, 24, 0xb2ec5c, 0x4a138a, 0x556a70a1, 0, 0}, {2.625, 20, 0x2ec5c, 0x4a138a, 0x556a70a1, 0, 0}, {3.5, 24, 0xb2ec5c, 0x4a138a, 0x556a70a1, 0, 0}, {1.1875, 20, 0x2ec5c, 0x4a138a, 0x556a70a1, 0, 0}};
  int bad = 0;
  for (auto &t : T) {
    const int m = (int)(t.K * 16 + .5), R = 16 * m, nr = 8, M = R * nr, N = 256 * nr; W487Meta v{}; v.pkb = 3; v.lng = t.L; v.ring = 1; v.C = t.C & (t.L < 32 ? (1u << t.L) - 1 : ~0u); v.A = t.A; v.B = t.B; v.su = t.su; v.sc = t.sc;
    std::vector<uint8_t> b(M), c(M); uint64_t g = 88172645463325252ull + m; for (auto &x : b) { g ^= g << 13; g ^= g >> 7; g ^= g << 17; x = g >> 40 & 1; }
    Ref487 ref{v, m, 64, 1, nr, nr, nullptr};   // 64 output tiles = one ring of 8 tiles for each of 8 rows; tile h of ring 0 is output tile 8 h
    std::vector<int> val(N), out(N); for (int p = 0, e = 0; p < N; p++) { e += Ref487::d(p & 255, m); uint32_t u = 0; for (int j = 0; j < t.L; j++) u |= (uint32_t)b[((e - t.L + j) % M + M) % M] << j; val[p] = ref.sum(u, 0, 0); }   // reversed read: the OLDEST bit is bit 0
    int hit = -1, shift = -1; for (int X = 0; X < R && hit < 0; X++) {   // the mirrored stream's rotation that puts the window ends on the plain step pattern
      for (int q = 0; q < M; q++) c[q] = b[((X - q) % M + M) % M];
      std::vector<uint32_t> rec((size_t)64 * (m / 2), 0); for (int h = 0; h < nr; h++) for (int q = 0; q < R; q++) rec[(size_t)8 * h * (m / 2) + (q >> 5)] |= (uint32_t)c[h * R + q] << (31 - (q & 31));
      ref.rec = rec.data(); for (int h = 0; h < nr; h++) ref.tile(0, 8 * h, &out[256 * h]);
      for (int r = 0; r < 256 && hit < 0; r++) { int k = 0; while (k < N && out[k] == val[((r - k) % N + N) % N]) k++; if (k == N) hit = r, shift = X; } }
    printf("K %-6g L%d: %s (stream mirrored about bit %d; plain weight k = reversed-code weight %d - k)\n", t.K, t.L, hit >= 0 ? "all 2048 values equal" : "NOT EQUAL", shift, hit); bad += hit < 0; }
  printf("%s\n", bad ? "FAIL" : "PASS"); return bad; }
