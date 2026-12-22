// gx (w490, #477): exact two-pass search on a card for any value table: windows to 24 bits, rates K and K + 1/2, rings of n tiles. From the lead's gpubench (kernels step / back / start).
//   gx L K SEED FIRST NTILES RING OUT [fit=96] [check=n] < lines "... name TAB program"
// Each code gets its own scale, fitted on `fit` tiles of seed 4242 (rings of the same length), then NTILES tiles. OUT gets one line a code: name, program, L, K, ring, seed, first, scale, D of every ring.
#include <hip/hip_runtime.h>
#include "gx_host.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <cstring>
#define HC(e) do { hipError_t r_ = (e); if (r_ != hipSuccess) { fprintf(stderr, "HIP %s line %d\n", hipGetErrorString(r_), __LINE__); exit(3); } } while (0)
typedef uint32_t u32; typedef uint8_t u8;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// one step: item = (entry, new memory m of L - KN bits). kt = the bits read at this step, KN = those of the next one. stride = memories an entry has room for. x: [entry][position]
template <int KN, bool BT> __global__ void __launch_bounds__(256) step(int L, int kt, int stl, const float *cur, float *nw, u8 *bt, const int16_t *cb, const float *x, int N, int t) {
  const int Wn = L - KN; const size_t g = (size_t)blockIdx.x * 256 + threadIdx.x; const u32 m = (u32)(g & (((size_t)1 << Wn) - 1)); const size_t e = g >> Wn; const float xt = x[e * N + t]; const float *c = cur + (e << stl); float b = 3e30f; u32 arg = 0;
#pragma unroll
  for (u32 top = 0; top < (1u << KN); top++) { const u32 s = top << Wn | m; const float a = (float)cb[s] - xt, d = a * a + c[s >> kt]; if constexpr (BT) arg = d < b ? top : arg; b = fminf(b, d); }
  nw[(e << stl) + m] = b; if constexpr (BT) bt[(e << stl) + m] = (u8)arg; }
__global__ void __launch_bounds__(256) amin(int W, int stl, const float *cur, u32 *best) { const int l = threadIdx.x; const size_t e = blockIdx.x, M = (size_t)1 << W; __shared__ float sv[256]; __shared__ u32 si[256]; const float *y = cur + (e << stl); float b = 3e30f; u32 a = 0; for (size_t m = l; m < M; m += 256) if (y[m] < b) b = y[m], a = (u32)m; sv[l] = b; si[l] = a; __syncthreads();
  if (l == 0) { for (int i = 1; i < 256; i++) if (sv[i] < b || (sv[i] == b && si[i] < a)) b = sv[i], a = si[i]; best[e] = a; } }
// the way back over nb steps; ks[i], kn[i] = bits of step i and of the next -> the memory before the first of them
__global__ void trace(int ne, int L, int stl, const u8 *bt, size_t stride, const int *ks, const int *kn, int nb, u32 *c) { const int e = blockIdx.x * blockDim.x + threadIdx.x; if (e >= ne) return; u32 m = c[e]; for (int i = nb - 1; i >= 0; i--) m = ((u32)bt[(size_t)i * stride + ((size_t)e << stl) + m] << (L - kn[i]) | m) >> ks[i]; c[e] = m; }
__global__ void __launch_bounds__(256) start(int stl, float *cur, const u32 *c) { const size_t g = (size_t)blockIdx.x * 256 + threadIdx.x; cur[g] = c && (u32)(g & (((size_t)1 << stl) - 1)) != c[g >> stl] ? 1e30f : 0.f; }
__global__ void pick(int ne, int stl, const float *cur, const u32 *c, float *D) { const int e = blockIdx.x * blockDim.x + threadIdx.x; if (e < ne) D[e] = cur[((size_t)e << stl) + c[e]]; }
struct GX { int L, k[2], stl, ne, N; float *c0, *c1, *dx, *dD; u8 *bt; u32 *c; int16_t *cb; int *ks, *kn;
  int kk(int t) const { return k[t & 1]; }
  void init(int L_, double K, int ne_, int N_) { L = L_; k[0] = (int)K; k[1] = K == (int)K ? k[0] : k[0] + 1; stl = L - k[0]; ne = ne_; N = N_; const size_t n = (size_t)ne << stl; HC(hipMalloc(&c0, n * 4)); HC(hipMalloc(&c1, n * 4)); HC(hipMalloc(&bt, n * 128)); HC(hipMalloc(&c, ne * 4)); HC(hipMalloc(&dD, ne * 4)); HC(hipMalloc(&dx, (size_t)ne * N * 4)); HC(hipMalloc(&cb, ((size_t)2) << L)); int a[128], b[128]; for (int i = 0; i < 128; i++) a[i] = kk(i), b[i] = kk(i + 1); HC(hipMalloc(&ks, 512)); HC(hipMalloc(&kn, 512)); HC(hipMemcpy(ks, a, 512, hipMemcpyHostToDevice)); HC(hipMemcpy(kn, b, 512, hipMemcpyHostToDevice)); }
  template <bool BT> void st(int t, u8 *b) { const int kt = kk(t), kn_ = kk(t + 1); const int nb = (int)(((size_t)ne << (L - kn_)) / 256); switch (kn_) {
#define Q(q) case q: step<q, BT><<<nb, 256>>>(L, kt, stl, c0, c1, b, cb, dx, N, t); break;
      Q(1) Q(2) Q(3) Q(4) Q(5) Q(6) Q(7) Q(8) Q(9) } std::swap(c0, c1); }
  // x: [ne][N] in table units; -> cost of every entry
  void run(const std::vector<float> &x, float *D) { HC(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice)); const size_t n = (size_t)ne << stl; const int nb = (int)(n / 256); start<<<nb, 256>>>(stl, c0, nullptr); for (int i = 0; i < 128; i++) st<false>(N - 128 + i, nullptr); for (int i = 0; i < 128; i++) st<true>(i, bt + (size_t)i * n);
    amin<<<ne, 256>>>(L - kk(128), stl, c0, c); trace<<<(ne + 63) / 64, 64>>>(ne, L, stl, bt, n, ks, kn, 128, c); start<<<nb, 256>>>(stl, c0, c); for (int t = 0; t < N; t++) { st<false>(t, nullptr); if ((t & 511) == 511) HC(hipDeviceSynchronize()); } pick<<<(ne + 63) / 64, 64>>>(ne, stl, c0, c, dD); HC(hipMemcpy(D, dD, ne * 4, hipMemcpyDeviceToHost)); } };
int main(int ac, char **av) {
  if (ac < 8) return 1; const int L = atoi(av[1]); const double K = atof(av[2]); const uint64_t seed = strtoull(av[3], 0, 0); const long first = atol(av[4]); const int nt = atoi(av[5]), ring = atoi(av[6]); int fit = 96, check = 0; double fixed = 0; for (int i = 8; i < ac; i++) { sscanf(av[i], "fit=%d", &fit); sscanf(av[i], "check=%d", &check); sscanf(av[i], "fixed=%lf", &fixed); }
  std::vector<std::string> ln; { std::string l; while (getline(std::cin, l)) if (!l.empty() && l[0] != '#') ln.push_back(l); } const int N = 256 * ring; const char *pat = K == 1.5 ? "1,2" : K == 2.5 ? "2,3" : K == 3.5 ? "3,4" : K == 4.5 ? "4,5" : 0; const std::string ps = pat ? pat : std::to_string((int)K);
  const int bL = std::max(1, (L <= 16 ? 256 : L <= 18 ? 64 : L <= 20 ? 16 : L <= 22 ? 4 : 2)), nr = nt / ring, fr = std::max(1, fit / ring); GX g; g.init(L, K, bL, N); FILE *f = fopen(av[7], "a"); std::vector<float> X, F, v; gx_tiles(seed, first, nt, X); gx_tiles(4242, 0, fr * ring, F); const double T0 = now(); double steps = 0;
  auto eval = [&](const std::vector<float> &src, int rings, const std::vector<double> &sc, std::vector<std::vector<double>> &D) {   // D[scale][ring]: squared error a weight
    D.assign(sc.size(), std::vector<double>(rings)); std::vector<std::pair<int, int>> job; for (int r = 0; r < rings; r++) for (size_t s = 0; s < sc.size(); s++) job.push_back({(int)s, r}); std::vector<float> x((size_t)bL * N), d(bL);
    for (size_t j = 0; j < job.size(); j += bL) { for (int e = 0; e < bL; e++) { const auto q = job[std::min(j + e, job.size() - 1)]; const float m = (float)(2048 / sc[q.first]); for (int t = 0; t < N; t++) x[(size_t)e * N + t] = src[(size_t)q.second * N + t] * m; } g.run(x, d.data()); steps += (double)bL * (N + 256); for (int e = 0; e < bL && j + e < job.size(); e++) { const auto q = job[j + e]; D[q.first][q.second] = d[e] * sc[q.first] * sc[q.first] / 2048 / 2048 / N; } } };
  for (auto &l : ln) { const size_t t1 = l.rfind('\t'), t0 = l.rfind('\t', t1 - 1); const std::string name = l.substr(t0 == std::string::npos ? 0 : t0 + 1, t1 - (t0 == std::string::npos ? 0 : t0 + 1)), pr = l.substr(t1 + 1);
    if (pr.rfind("f32:", 0) == 0) { v.resize((size_t)1 << L); FILE *q = fopen(pr.c_str() + 4, "rb"); if (!q || fread(v.data(), 4, v.size(), q) != v.size()) { fprintf(stderr, "no table %s\n", pr.c_str()); return 1; } fclose(q); } else gx_table(pr, L, v);
    double s = 0, s2 = 0; for (float y : v) s += y; s /= v.size(); for (float y : v) s2 += (y - s) * (y - s); s2 = sqrt(s2 / v.size()); std::vector<int16_t> cb(v.size()); for (size_t i = 0; i < v.size(); i++) cb[i] = (int16_t)lrint(std::max(-32767., std::min(32767., (v[i] - s) / s2 * 2048))); HC(hipMemcpy(g.cb, cb.data(), cb.size() * 2, hipMemcpyHostToDevice)); std::vector<std::vector<double>> D;
    if (check) { const double c = gx_scale(K); std::vector<double> d(check); gx_cpu(cb, 1 / 2048., L, ps.c_str(), seed, first, check, c, d.data()); eval(X, std::min(nr, check), {c}, D); double mx = 0, a = 0; for (int i = 0; i < check; i++) mx = std::max(mx, fabs(D[0][i] / d[i] - 1)), a += D[0][i]; printf("check %s L %d K %g: %d tiles against the CPU, max relative difference %.2g, K_eff %.4f\n", name.c_str(), L, K, check, mx, -.5 * log2(a / check)); continue; }
    double c = fixed > 0 ? fixed : gx_scale(K); for (int it = 0; it < 2 && !(fixed > 0); it++) { std::vector<double> sc; const double h = it ? .015 : .03; for (int j = -2; j <= 2; j++) sc.push_back(c * (1 + j * h)); eval(F, fr, sc, D); std::vector<double> e(5, 0); int m = 0; for (int j = 0; j < 5; j++) { for (double y : D[j]) e[j] += y; if (e[j] < e[m]) m = j; } if (m == 0 || m == 4) { c = sc[m]; if (it) it = 0; continue; } const double A = e[m - 1], B = e[m], C = e[m + 1]; c = sc[m] + (sc[m + 1] - sc[m]) * .5 * (A - C) / (A - 2 * B + C); }
    eval(X, nr, {c}, D); double a = 0; for (double y : D[0]) a += y; printf("%s L %d K %g ring %d scale %.4f K_eff %.5f (%d tiles)\n", name.c_str(), L, K, ring, c, -.5 * log2(a / nr), nr * ring); fflush(stdout);
    fprintf(f, "%s\t%s\t%d\t%g\t%d\t%llu\t%ld\t%.5f\t", name.c_str(), pr.c_str(), L, K, ring, (unsigned long long)seed, first, c); for (double y : D[0]) fprintf(f, "%.8g ", y); fprintf(f, "\n"); fflush(f); }
  fclose(f); const double dt = now() - T0; printf("GXDONE %.1f s, %.3g steps a second (%.0f single tiles / s)\n", dt, steps / dt, steps / dt / 512); }
