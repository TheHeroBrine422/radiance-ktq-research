// ktqi_decode_tile_window against ktqi_decode_tile (window 16) and w487_ref.h (16 .. 24, own and another tile's end)
#include "w487_ref.h"
#include "ktqi_decode.h"
#include "ktq_decode.h"
#include <cstdio>
#include <cstdlib>
int main() { long n = 0, bad = 0; srand(3); for (int m = 2; m <= 128; m += 2) for (int L = 16; L <= 24; L++) for (int t = 0; t < 6; t++) {
  std::vector<uint32_t> w(16 * (m / 2)); for (auto& x : w) x = (uint32_t)rand() << 17 ^ (uint32_t)rand() << 3 ^ rand() >> 5;
  uint16_t v[256], v0[256]; const uint32_t *a = &w[8 * (m / 2)], *p = t & 1 ? &w[0] : a; if (ktqi_decode_tile_window(a, p, m, KTQI_CB_MAD, L, v, 0)) { bad += m > 2 || L == 16; continue; }
  if (L == 16 && p == a) { ktqi_decode_tile(a, m, KTQI_CB_MAD, v0, 0); for (int i = 0; i < 256; i++) { n++; bad += v[i] != v0[i]; } }
  if (m < 16) continue;
  Ref487 r{}; r.v.lng = L; r.v.ring = t & 1; r.m = m; r.ntn = 16; r.ntk = 1; r.ring_q = 2; r.ring_n = 2; r.rec = w.data(); int o[256]; r.tile(0, 8, o);
  for (int i = 0; i < 256; i++) { n++; bad += v[i] != ktq_half_from_double((double)((float)(o[i] - 126) * (4.0f * ktq_half_to_float(0x1EEE)))); } }
  printf("ktqi_decode_tile_window: %ld values, %ld differ\n", n, bad); return bad != 0; }
