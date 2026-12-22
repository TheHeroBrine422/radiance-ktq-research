#include "core.h"
#include "lab484.cpp"
#include "gx_host.h"
void gx_table(const string &ser, int L, vector<float> &v) { LB = L; static int have = -1; static States S; static Buf b; const u32 n = 1u << L; if (have != L) { vector<u32> a(n); for (u32 i = 0; i < n; i++) a[i] = i; S.set(a); b.init(n); have = L; } Prog p; if (!des(ser.c_str(), p)) { fprintf(stderr, "bad program %s\n", ser.c_str()); exit(1); } values(p, S, b, n); v.assign(b.v.begin(), b.v.begin() + n); }
void gx_tiles(uint64_t seed, long first, int nt, vector<float> &x) { x.resize((size_t)nt * 256); for (int i = 0; i < nt; i++) { u64 rs = seed * 1000003ULL + (u64)(first + i) * 7919ULL + 17; for (int t = 0; t < 256; t++) x[(size_t)i * 256 + t] = (float)gauss(&rs); } }
double gx_scale(double K) { return scof(K); }
void gx_cpu(const vector<int16_t> &cb, double qs, int L, const char *pat, uint64_t seed, long first, int nt, double scale, double *D) { lab_keff(cb.data(), 1, 1, &qs, &scale, L, pat, (long)seed, first, nt, D); }
