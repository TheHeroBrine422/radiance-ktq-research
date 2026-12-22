// w487_ref.h against ktqi_decode.c (mad, today's window: every rate) and w484's vectors.txt (pkb types 1-3)
#include "w487_ref.h"
#include "ktqi_decode.h"
#include <cstdio>
#include <cstdlib>
int main(int c, char** v) {
  srand(7); long bad = 0, n = 0;
  for (int m = 16; m <= 126; m += 2) for (int t = 0; t < 20; t++) {
    uint32_t w[64]; for (auto& x : w) x = (uint32_t)rand() << 17 ^ (uint32_t)rand() << 3 ^ rand() >> 5;
    uint16_t val[256], s[256]; ktqi_decode_tile(w, m, KTQI_CB_MAD, val, s);
    Ref487 r{}; r.v.lng = 16; r.m = m; r.ntn = r.ntk = 1; r.rec = w; int o[256]; r.tile(0, 0, o);
    for (int i = 0; i < 256; i++) { n++; bad += o[i] != (int)ktqi_mad_sum(s[i]); }
  }
  printf("mad L16 vs ktqi_decode.c: %ld states, %ld differ\n", n, bad); long b2 = 0, n2 = 0;
  FILE* f = fopen(v[1], "r"); int m, ty, mk, t; unsigned A;
  while (fscanf(f, " tile %d %x %d %d %d", &m, &A, &ty, &mk, &t) == 5) {
    uint32_t w[64]; unsigned u; int o[256], x; for (int i = 0; i < m / 2; i++) { if (fscanf(f, "%x", &u)!=1) return 1; w[i] = u; }
    for (int i = 0; i < 256; i++) if (fscanf(f, "%x", &u)!=1) return 1;
    Ref487 r{}; r.v.pkb = mk ? 2 : 1; r.v.type = ty; r.v.A = A; r.v.lng = 16; r.m = m; r.ntn = r.ntk = 1; r.rec = w; r.tile(0, 0, o);
    for (int i = 0; i < 256; i++) { if (fscanf(f, "%d", &x)!=1) return 1; n2++; b2 += x != o[i]; }
    for (int i = 0; i < 256; i++) if (fscanf(f, "%d", &x)!=1) return 1;
  }
  printf("pkb vs vectors.txt: %ld sums, %ld differ\n", n2, b2); return bad || b2 || !n2;
}
