// gpubench (#477, lead 12-22): can one card replace many CPU threads in the code search? (A) the quick score of w490's stage 0 / constant climbs: a small interpreter, one program a workgroup;
// (B) the exact two-pass tail-biting search on any value table. Both checked against the CPU code on the same inputs.
#include <hip/hip_runtime.h>
#include "api.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <algorithm>
#define HC(e) do { hipError_t r_ = (e); if (r_ != hipSuccess) { printf("HIP %s line %d\n", hipGetErrorString(r_), __LINE__); exit(3); } } while (0)
typedef uint32_t u32; typedef uint8_t u8;
struct Par { float K[3], cd[3], cm[3]; int np[3]; u8 pa[168], pb[168]; };
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static __device__ __forceinline__ int s24(u32 a) { return (int)(a << 8) >> 8; }
static __device__ __forceinline__ u32 lohi(u32 a, u32 sel) { return ((sel & 1 ? a >> 16 : a) & 0xFFFF) | (sel & 2 ? a & 0xFFFF0000u : a << 16); }
static __device__ __forceinline__ u32 run1(const GStep &s, u32 U, u32 T) {
  const u32 a = s.w0 == 0 ? s.k0 : s.w0 == 1 ? U : T, b = s.w1 == 0 ? s.k1 : s.w1 == 1 ? U : T, c = s.w2 == 0 ? s.k2 : s.w2 == 1 ? U : T;
  switch (s.op) {
    case 0: return __builtin_amdgcn_udot8(a, b, c, false); case 1: return __builtin_amdgcn_sudot8(true, a, true, b, c, false); case 2: return __builtin_amdgcn_sudot8(false, a, true, b, c, false);
    case 3: return (a & 0xFFFFFF) * (b & 0xFFFFFF) + c; case 4: return a & b; case 5: return a ^ b;
    case 6: { const u32 x = lohi(a, s.sel & 3), y = lohi(b, s.sel >> 2 & 3), z = lohi(c, s.sel >> 4 & 3); return (((x & 0xFFFF) * (y & 0xFFFF) + z) & 0xFFFF) | ((x >> 16) * (y >> 16) + (z >> 16)) << 16; }
    case 7: return __builtin_amdgcn_alignbit(a, b, c); case 8: return __builtin_amdgcn_udot4(a, b, c, false); case 9: return __builtin_amdgcn_sudot4(true, a, true, b, c, false); case 10: return __builtin_amdgcn_sudot4(false, a, true, b, c, false);
    case 11: return (a & b) | (~a & c); case 12: return (a ^ b) + c; case 13: return (a << (b & 31)) + c; case 14: return (a & 0xFFFFFF) * (b & 0xFFFFFF); case 15: return __builtin_amdgcn_sad_u8(a, b, c); case 16: return a ^ b ^ c; case 17: return a + b + c;
    case 18: return (u32)s24(a) * (u32)s24(b) + c; case 19: { const u32 x = lohi(a, s.sel & 3), y = lohi(b, s.sel >> 2 & 3); return (((x & 0xFFFF) * (y & 0xFFFF)) & 0xFFFF) | ((x >> 16) * (y >> 16)) << 16; }
  } return 0; }
// two-level sum over the 256 items
static __device__ __forceinline__ float wsum(float *r, float v) { const int l = threadIdx.x; r[l] = v; __syncthreads(); float s = 0; if (l < 16) { for (int i = 0; i < 16; i++) s += r[l * 16 + i]; } __syncthreads(); if (l < 16) r[l] = s; __syncthreads(); s = 0; for (int i = 0; i < 16; i++) s += r[i]; __syncthreads(); return s; }
__global__ void __launch_bounds__(256) score(const GProg *PP, const u32 *st, const u32 *str, const float *Wt, const float *Gt, const float *px, const float *sh, const Par *R, float *out) {
  __shared__ float v[8192]; __shared__ float r[256]; __shared__ int hc[512]; const int l = threadIdx.x; const GProg &p = PP[blockIdx.x]; float *o = out + 3 * (size_t)blockIdx.x; int *q = (int *)v;
  const GStep s0 = p.s[0], s1 = p.s[1]; const u32 *src = p.rev ? str : st; const u32 up = p.up; u32 m = 0, add = p.term == 1 ? 0x80808080u : 0; for (int j = 0; j < 4; j++) { if (p.tw >> j & 1) m |= 255u << (8 * j); if (p.ts >> j & 1) add ^= 255u << (8 * j); }
  float a = 0; for (int i = l; i < 8192; i += 256) { const u32 U = src[i] << up, h = (run1(s1, U, run1(s0, U, 0)) ^ add) & m; const float x = (float)__builtin_amdgcn_sad_u8(h, 0, 0); v[i] = x; a += x; }
  if (l < 2) for (int i = 0; i < 256; i++) hc[l * 256 + i] = 0;
  const float mu = wsum(r, a) / 8192.f; float a2 = 0; for (int i = l; i < 8192; i += 256) { const float d = v[i] - mu; a2 += d * d; } a2 = wsum(r, a2); for (int i = 0; i < 3; i++) if (l == i) o[i] = 9; if (!(a2 > 0)) return;
  const float is = 1.f / sqrtf(a2 / 8192.f); float a4 = 0; for (int i = l; i < 8192; i += 256) { float d = (v[i] - mu) * is; d *= d; a4 += d * d; } const float ku = wsum(r, a4) / 8192.f - 3; if (!(ku > -.8f && ku < 1.2f)) return;
  const float f = is * 56.f; for (int i = l; i < 8192; i += 256) { const int z = min(max((int)rintf((v[i] - mu) * f) + 256, 0), 511); q[i] = z; atomicAdd(&hc[z], 1); } __syncthreads();
  for (int R_ = 0; R_ < 3; R_++) {
    const float *W = Wt + R_ * 64 * 512 + (l >> 2) * 512 + (l & 3) * 128; float w = 0; for (int i = 0; i < 128; i++) w += (float)hc[(l & 3) * 128 + i] * W[i];
    r[l] = w; __syncthreads(); float t = 0; if (l < 64) t = -px[R_ * 64 + l] * (logf((r[4 * l] + r[4 * l + 1] + r[4 * l + 2] + r[4 * l + 3]) / 8192.f + 1e-20f) - sh[R_ * 64 + l]); __syncthreads(); const float ma = (wsum(r, t) - (R->K[R_] * 0.69314718f + .5f)) / 0.69314718f; if (ma > .05f) continue;
    const float *G = Gt + (size_t)R_ * 512 * 512; const int np = R->np[R_]; float D = 0, M = 0; const int *z = q + 16 * l, *y = q + 16 * (256 + l);
    for (int e = 0; e < np; e++) { D += G[z[R->pa[R_ * 28 + e]] * 512 + z[R->pb[R_ * 28 + e]]]; M += G[y[R->pa[84 + R_ * 28 + e]] * 512 + y[R->pb[84 + R_ * 28 + e]]]; }
    D = wsum(r, D); M = wsum(r, M); const float N = 256.f * np; if (l == 0) o[R_] = ma + R->cd[R_] * logf(D / N + 1e-9f) + R->cm[R_] * logf(M / N + 1e-9f); } }
// (B) one step for all tiles: item = (tile, memory)
template <int K, bool BT> __global__ void __launch_bounds__(256) step(int L, const float *cur, float *nw, u8 *bt, const int16_t *cb, const float *x, int t) {
  const int Wn = L - K; const size_t g = (size_t)blockIdx.x * 256 + threadIdx.x; const u32 m = (u32)g & ((1u << Wn) - 1); const size_t ti = g >> Wn; const float xt = x[ti * 256 + t]; const float *c = cur + (ti << Wn) + (m >> K); float b = 3e30f; u32 arg = 0;
#pragma unroll
  for (u32 top = 0; top < (1u << K); top++) { const float a = (float)cb[top << Wn | m] - xt, d = a * a + c[(size_t)top << (Wn - K)]; if constexpr (BT) arg = d < b ? top : arg; b = fminf(b, d); }
  nw[g] = b; if constexpr (BT) bt[g] = (u8)arg; }
// free pass's end: best memory, then the way back over the last 128 steps -> c
__global__ void __launch_bounds__(256) back(int L, int K, const float *cur, const u8 *bt, size_t stride, u32 *c) {
  const int Wn = L - K, l = threadIdx.x; const size_t ti = blockIdx.x, M = (size_t)1 << Wn; __shared__ float sv[256]; __shared__ u32 si[256]; const float *y = cur + (ti << Wn); float b = 3e30f; u32 a = 0; for (size_t m = l; m < M; m += 256) if (y[m] < b) b = y[m], a = (u32)m; sv[l] = b; si[l] = a; __syncthreads();
  if (l == 0) { for (int i = 1; i < 256; i++) if (sv[i] < b || (sv[i] == b && si[i] < a)) b = sv[i], a = si[i]; u32 m = a; for (int t = 127; t >= 0; t--) m = ((u32)bt[(size_t)t * stride + (ti << Wn) + m] << Wn | m) >> K; c[ti] = m; } }
__global__ void __launch_bounds__(256) start(int L, int K, float *cur, const u32 *c) { const int Wn = L - K; const size_t g = (size_t)blockIdx.x * 256 + threadIdx.x; cur[g] = c && ((u32)g & ((1u << Wn) - 1)) != c[g >> Wn] ? 1e30f : 0.f; }
template <int K> static double exact(int L, const int16_t *cb, const float *x, const float *xr, int nt, float *D) {
  const size_t M = (size_t)1 << (L - K), n = M * nt; float *c0, *c1; u8 *bt; u32 *c; HC(hipMalloc(&c0, n * 4)); HC(hipMalloc(&c1, n * 4)); HC(hipMalloc(&bt, n * 128)); HC(hipMalloc(&c, nt * 4)); HC(hipDeviceSynchronize()); const double t0 = now(); const int nb = (int)(n / 256);
  start<<<nb, 256>>>(L, K, c0, nullptr); for (int t = 0; t < 256; t++) { if (t < 128) step<K, false><<<nb, 256>>>(L, c0, c1, nullptr, cb, xr, t); else step<K, true><<<nb, 256>>>(L, c0, c1, bt + (size_t)(t - 128) * n, cb, xr, t); std::swap(c0, c1); }
  back<<<nt, 256>>>(L, K, c0, bt, n, c); start<<<nb, 256>>>(L, K, c0, c); for (int t = 0; t < 256; t++) { step<K, false><<<nb, 256>>>(L, c0, c1, nullptr, cb, x, t); std::swap(c0, c1); } HC(hipDeviceSynchronize()); const double dt = now() - t0;
  std::vector<u32> hc(nt); HC(hipMemcpy(hc.data(), c, nt * 4, hipMemcpyDeviceToHost)); for (int i = 0; i < nt; i++) HC(hipMemcpy(D + i, c0 + (size_t)i * M + hc[i], 4, hipMemcpyDeviceToHost)); hipFree(c0); hipFree(c1); hipFree(bt); hipFree(c); return dt; }
template <class T> static T *up(const std::vector<T> &v) { T *p; HC(hipMalloc(&p, v.size() * sizeof(T))); HC(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return p; }
int main(int ac, char **av) {
  setvbuf(stdout, 0, _IOLBF, 0); const bool cpuonly = ac > 1 && av[1][0] == 'c';
  { Tabs t; sc_init(t); const int n = 262144, nc = 6000; std::vector<GProg> P; sc_random(n, 0x1234567, P); std::vector<float> cpu(3 * nc), g(3 * (size_t)n); sc_cpu(500, cpu.data()); const double tc = sc_cpu(nc, cpu.data()); printf("A quick score, CPU one thread: %.0f programs/s\n", nc / tc);
    if (!cpuonly) { Par R; for (int i = 0; i < 3; i++) R.K[i] = t.K[i], R.cd[i] = t.cd[i], R.cm[i] = t.cm[i], R.np[i] = t.np[i]; std::copy(t.pa.begin(), t.pa.end(), R.pa); std::copy(t.pb.begin(), t.pb.end(), R.pb); std::vector<Par> Rv(1, R); float *o; HC(hipMalloc(&o, g.size() * 4));
      auto dP = up(P); auto a = up(t.st), b = up(t.str); auto W = up(t.W), G = up(t.G), px = up(t.px), sh = up(t.sh); auto dR = up(Rv); score<<<n, 256>>>(dP, a, b, W, G, px, sh, dR, o); HC(hipDeviceSynchronize());
      const int rep = 8; const double t0 = now(); for (int i = 0; i < rep; i++) score<<<n, 256>>>(dP, a, b, W, G, px, sh, dR, o); HC(hipDeviceSynchronize()); const double dt = now() - t0; HC(hipMemcpy(g.data(), o, g.size() * 4, hipMemcpyDeviceToHost));
      int both = 0, one = 0, off = 0; double mx = 0; for (int i = 0; i < 3 * nc; i++) { const bool x = cpu[i] < 8, y = g[i] < 8; if (x != y) one++; else if (x) { both++; const double d = fabs(cpu[i] - g[i]); mx = std::max(mx, d); off += d > 1e-4; } }
      printf("A quick score, GPU: %.3g programs/s = %.0f CPU threads | check: %d scores in both, %d in only one, max difference %.2g, %d above 1e-4\n", n * (double)rep / dt, n * rep / dt / (nc / tc), both, one, mx, off); } }
  const char *S[2] = {"2,0,0,0,15,0,0,0/28,1,0,0,0,0,2,2,2,0,d0474b,2545f491/9,3,0,0,0,0,2,2,2,0,3f3f3f3f,0", "2,1,0,1,7,8,2,0/64,1,0,0,0,0,2,2,2,0,28b8f85c,2aa4ddb1/28,0,3,0,0,0,2,2,2,98e335,0,94491f1a"}; const char *nm[2] = {"mad", "n8 finalist"};
  struct Cs { int L, K, s, nt, nc; } cs[] = {{16, 2, 0, 1024, 96}, {16, 2, 1, 1024, 32}, {16, 4, 0, 1024, 48}, {20, 2, 0, 128, 4}, {20, 3, 0, 256, 4}};
  for (auto &c : cs) { std::vector<float> v; sc_table(S[c.s], c.L, v); double s = 0, s2 = 0; for (float y : v) s += y; s /= v.size(); for (float y : v) s2 += (y - s) * (y - s); s2 = sqrt(s2 / v.size()); std::vector<int16_t> cb(v.size()); for (size_t i = 0; i < v.size(); i++) cb[i] = (int16_t)lrint((v[i] - s) / s2 * 2048);
    const float sc = c.K == 2 ? 1.005f : c.K == 3 ? 1.05f : 1.08f; std::vector<float> x, xr; ex_tiles(424242, c.nt, x); for (auto &y : x) y *= 2048 / sc; xr = x; for (int i = 0; i < c.nt; i++) for (int t = 0; t < 256; t++) xr[i * 256 + t] = x[i * 256 + ((t + 128) & 255)]; const double u = sc / 2048. * sc / 2048 / 256;
    std::vector<float> Dc(c.nc), Dg(c.nt); const double tc = ex_cpu(c.L, c.K, cb.data(), x.data(), c.nc, Dc.data()); printf("B exact L%d K%d %s, CPU one thread: %.2f tiles/s\n", c.L, c.K, nm[c.s], c.nc / tc); if (cpuonly) continue;
    if (ac > 1 && av[1][0] == 'b') { auto dc = up(cb), dx = (int16_t *)0; (void)dx; auto xx = up(x), rr = up(xr); std::vector<float> D(c.nt); for (int nt = c.L == 20 ? 4 : 32; nt <= c.nt; nt *= 2) { double b = 1e9; for (int i = 0; i < 4; i++) b = std::min(b, c.K == 2 ? exact<2>(c.L, dc, xx, rr, nt, D.data()) : c.K == 3 ? exact<3>(c.L, dc, xx, rr, nt, D.data()) : exact<4>(c.L, dc, xx, rr, nt, D.data())); double mx = 0; for (int i = 0; i < std::min(nt, c.nc); i++) mx = std::max(mx, (double)fabsf(Dc[i] / D[i] - 1)); printf("  batch %4d: %6.0f tiles/s = %.0f CPU threads, max diff %.2g\n", nt, nt / b, nt / b / (c.nc / tc), mx); } hipFree(dc); hipFree(xx); hipFree(rr); continue; }
    auto dc = up(cb); auto dx = up(x), dr = up(xr); double dt = 0; for (int i = 0; i < 2; i++) dt = c.K == 2 ? exact<2>(c.L, dc, dx, dr, c.nt, Dg.data()) : c.K == 3 ? exact<3>(c.L, dc, dx, dr, c.nt, Dg.data()) : exact<4>(c.L, dc, dx, dr, c.nt, Dg.data()); hipFree(dc); hipFree(dx); hipFree(dr);
    double mx = 0, sd = 0; for (int i = 0; i < c.nc; i++) mx = std::max(mx, (double)fabsf(Dc[i] / Dg[i] - 1)); for (float d : Dg) sd += d * u; printf("B exact L%d K%d %s, GPU: %.0f tiles/s = %.0f CPU threads | check: %d tiles, max relative difference %.2g; K_eff %.4f (%d tiles)\n", c.L, c.K, nm[c.s], c.nt / dt, c.nt / dt / (c.nc / tc), c.nc, mx, -.5 * log2(sd / c.nt), c.nt); }
  printf("BENCH DONE\n"); }
