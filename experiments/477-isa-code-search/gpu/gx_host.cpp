#include "core.h"
#include "lab484.cpp"
#include "gx_host.h"
#include <iostream>
#include "score3.h"
static void mutx(Prog &p, u64 &g) { mutate(p, g); }
static vector<Prog> structs(const string &, const string &) { return {}; }
#include "v2.h"
void gx_table(const string &ser, int L, vector<float> &v) { LB = L; static int have = -1; static States S; static Buf b; const u32 n = 1u << L; if (have != L) { vector<u32> a(n); for (u32 i = 0; i < n; i++) a[i] = i; S.set(a); b.init(n); have = L; } Prog p; if (!des(ser.c_str(), p)) { fprintf(stderr, "bad program %s\n", ser.c_str()); exit(1); } values(p, S, b, n); v.assign(b.v.begin(), b.v.begin() + n); }
void gx_tiles(uint64_t seed, long first, int nt, vector<float> &x) { x.resize((size_t)nt * 256); for (int i = 0; i < nt; i++) { u64 rs = seed * 1000003ULL + (u64)(first + i) * 7919ULL + 17; for (int t = 0; t < 256; t++) x[(size_t)i * 256 + t] = (float)gauss(&rs); } }
double gx_scale(double K) { return scof(K); }
void gx_cpu(const vector<int16_t> &cb, double qs, int L, const char *pat, uint64_t seed, long first, int nt, double scale, double *D, int ring, int V) { if (ring > 1 || V > 1) { Cfg C; C.L = L; C.V = V; C.N = 256 * ring; C.T = C.N / V; const int w = std::min(128, C.T / 2); setpat(C, pat); C.S = (size_t)1 << L; C.qs = (float)qs; C.cb = cb.data(); Work W; W.init(C); vector<float> x; gx_tiles(seed, first, nt * ring, x); Cfg B = C; B.T = 2 * w; B.N = B.T * V; Work WB; WB.init(B); const int N = C.N; const double f = scale * qs; vector<float> xs(N), xb(B.N);   // the card's warm-up: 128 steps before the seam, 128 after
    for (int i = 0; i < nt; i++) { const float *o = x.data() + (size_t)i * N; for (int t = 0; t < N; t++) xs[t] = (float)(o[t] / f); for (int t = 0; t < B.N; t++) xb[t] = xs[(t + N - w * V) % N]; u32 c = 0; bool ok = true; pass(B, WB, xb.data(), true, 0, nullptr, &c, nullptr); D[i] = pass(C, W, xs.data(), false, c, nullptr, nullptr, &ok) * f * f / N; } return; } lab_keff(cb.data(), 1, 1, &qs, &scale, L, pat, (long)seed, first, nt, D); }
void gx_table2(const string &ser, int L, vector<float> &v) { LB = L; static States S; static Buf b; const u32 n = 1u << L; if (S.n != (int)n) { vector<u32> a(n); for (u32 i = 0; i < n; i++) a[i] = i; S.set(a); b.init(n); } P2 p; if (!des2(ser, p)) { fprintf(stderr, "bad program %s\n", ser.c_str()); exit(1); } vector<float> v1; values2(p, S, b, n, v1); v.assign(b.v.begin(), b.v.begin() + n); v.insert(v.end(), v1.begin(), v1.begin() + n); }
