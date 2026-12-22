#include "trellis355.h"
#include "api.h"
double ex_cpu(int L, int K, const int16_t *cb, const float *x, int nt, float *D) {
  Cfg C; C.L = L; C.V = 1; C.N = 256; C.T = 256; C.P = 1; C.kp[0] = K; C.kmin = C.kmax = K; C.S = (size_t)1 << L; C.cb = cb; Work W; W.init(C); vector<float> r(256); const auto t0 = chrono::steady_clock::now();
  for (int i = 0; i < nt; i++) { const float *y = x + 256 * i; for (int t = 0; t < 256; t++) r[t] = y[(t + 128) & 255]; u32 c = 0; bool ok = false; exact_pass(C, W, r.data(), true, 0, nullptr, &c, nullptr); D[i] = exact_pass(C, W, y, false, c, nullptr, nullptr, &ok); if (!ok) D[i] = -1; }
  return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); }
void ex_tiles(uint64_t seed, int nt, vector<float> &x) { x.resize((size_t)nt * 256); u64 s = seed; for (auto &v : x) v = (float)gauss(&s); }
