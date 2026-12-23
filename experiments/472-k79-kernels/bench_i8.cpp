// bench_i8.cpp -- times radiance's stock int8 linear (gemm_nt_q, dtype i8a8h: int8 with a bf16 scale a (row, 128 or 256 of K)) and its activation
// quantiser at bench_twopass's shapes and row counts, cold weights, median of N launches.  Weights are random codes; the time does not depend on them.
//   bench_i8 libr4d.so --group 128|256 --m 1,8,... --reps N [--dims NAME:N:K,...]      (row choice as the engine: M <= 64 the narrow row, else the tiled one)
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "rad_abi.h"
#include "rad_types.h"
#include "rad_builder.h"
#define H(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e)); exit(2); } } while (0)
struct Sh { std::string n; int N, K; };
static RadTensor T2(void* d, uint32_t dt, int64_t a, int64_t b) { RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; return t; }
static uint64_t R = 0x9E3779B97F4A7C15ull; static uint32_t rnd() { R ^= R << 13; R ^= R >> 7; R ^= R << 17; return (uint32_t)(R >> 16); }
template <class F> static double med(F f, int reps, int* rc) {
  hipEvent_t a, b; H(hipEventCreate(&a)); H(hipEventCreate(&b)); for (int i = 0; i < 3; i++) *rc |= f(); H(hipDeviceSynchronize()); std::vector<double> t;
  for (int i = 0; i < reps; i++) { H(hipEventRecord(a)); *rc |= f(); H(hipEventRecord(b)); H(hipEventSynchronize(b)); float ms; H(hipEventElapsedTime(&ms, a, b)); t.push_back(ms * 1e3); }
  std::sort(t.begin(), t.end()); return t[t.size() / 2]; }
int main(int c, char** v) {
  std::vector<Sh> S = {{"gdn_qkv", 10240, 5120}, {"gdn_z", 6144, 5120}, {"gdn_out", 5120, 6144}, {"gate_up", 34816, 5120}, {"down", 5120, 17408}, {"attn_qg", 12288, 5120}, {"attn_k", 1024, 5120}, {"attn_o", 5120, 6144}, {"head", 248320, 5120}};
  int G = 128, reps = 15; std::vector<int> Ms = {1, 4, 8, 32, 512, 2048}; std::string only;
  for (int i = 2; i + 1 < c; i += 2) { std::string a = v[i], b = v[i + 1];
    if (a == "--group") G = atoi(b.c_str()); else if (a == "--reps") reps = atoi(b.c_str()); else if (a == "--shapes") only = "," + b + ",";
    else if (a == "--m") { Ms.clear(); for (size_t p = 0; p <= b.size();) { size_t q = std::min(b.find(',', p), b.size()); Ms.push_back(atoi(b.substr(p, q - p).c_str())); p = q + 1; } } }
  void* h = dlopen(v[1], RTLD_NOW | RTLD_LOCAL); if (!h) { fprintf(stderr, "%s\n", dlerror()); return 2; }
  auto cnt = (int (*)())dlsym(h, "rad_kernel_count"); auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
  if (auto op = (int (*)())dlsym(h, "rad_plugin_open")) op();
  const RadKernelInfo *nar = 0, *til = 0, *q = 0; const char* nn = G == 256 ? "gemm_iq8r_nt_m16" : "gemm_i8a8_nt_m16"; const char* tn = G == 256 ? "gemm_iq8r_tiled" : "gemm_i8a8_tiled";
  for (int i = 0; i < cnt(); i++) { const RadKernelInfo* r = at(i); if (!strcmp(r->name, nn)) nar = r; if (!strcmp(r->name, tn)) til = r; if (!strcmp(r->op, "had_quant_act_i8g") && !q && r->domain == RAD_DOMAIN_DEVICE) q = r; }
  if (!nar || !til || !q) { fprintf(stderr, "rows missing\n"); return 2; }
  printf("%s / %s / %s\n%-8s %6s %6s %5s  %-7s %10s\n", nar->name, til->name, q->name, "shape", "N", "K", "M", "mode", "us_med");
  for (auto& s : S) { if (!only.empty() && only.find("," + s.n + ",") == std::string::npos) continue; if (only.empty() && s.n == "head") continue;
    const int64_t N = s.N, K = s.K; RadEncoding e = rad_enc_affine(RAD_I8, RAD_BF16, 1, G); rad_enc_copy_str(e.transform, "fwht128");
    std::vector<uint8_t> u8((size_t)N * (K / G), 255); std::vector<uint16_t> s2((size_t)N, 0x3800);   // IQ8R: u8 a (row, 256) under a bf16 a row
    if (G == 256) { rad_enc_clear(&e); rad_enc_copy_str(e.scheme, "affine"); rad_enc_copy_str(e.transform, "fwht128"); rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1); rad_enc_add_plane(&e, "scale", RAD_U8, 1, G); rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0); }
    std::vector<int8_t> w((size_t)N * K); for (size_t i = 0; i + 4 <= w.size(); i += 4) { uint32_t x = rnd(); memcpy(&w[i], &x, 4); } for (auto& x : w) if (x == -128) x = 0;
    std::vector<uint16_t> ws((size_t)N * (K / G), 0x3800);
    RadParam wp[5] = {RAD_INT("M", 1), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", G), RAD_STR("dtype", "i8a8h")};
    void* dv[2]; RadLayout L[2]; std::vector<void*> cold;
    for (int o = 0; o < 2; o++) { const int np = o && G == 256 ? 2 : 1; RadTensor p[2] = {!o ? T2(w.data(), RAD_I8, N, K) : np == 2 ? T2(u8.data(), RAD_U8, N, K / G) : T2(ws.data(), RAD_BF16, N, K / G), T2(s2.data(), RAD_BF16, N, 1)}; int sel[2] = {o, 2}; int rc = til->layout(wp, 5, 2 + o, &e, sel, p, np, &L[o]);
      if (rc) { fprintf(stderr, "layout opd %d rc %d\n", 2 + o, rc); return 2; } std::vector<char> b(L[o].bytes); if (til->relayout) { rc = til->relayout(wp, 5, 2 + o, &e, sel, p, np, b.data(), L[o].bytes); if (rc) { fprintf(stderr, "relayout rc %d\n", rc); return 2; } }
      H(hipMalloc(&dv[o], b.size())); H(hipMemcpy(dv[o], b.data(), b.size(), hipMemcpyHostToDevice));
      if (!o) { cold.push_back(dv[0]); for (size_t t = b.size(); t < (256u << 20); t += b.size()) { void* x; H(hipMalloc(&x, b.size())); H(hipMemcpy(x, dv[0], b.size(), hipMemcpyDeviceToDevice)); cold.push_back(x); } } }
    const int Mx = *std::max_element(Ms.begin(), Ms.end()); void *x, *aq, *as, *y; H(hipMalloc(&x, (size_t)Mx * K * 2)); H(hipMalloc(&aq, (size_t)Mx * K)); H(hipMalloc(&as, (size_t)Mx * (K / G) * 4)); H(hipMalloc(&y, (size_t)Mx * N * 2));
    { std::vector<uint16_t> b((size_t)Mx * K); for (auto& z : b) { float f = ((int)(rnd() & 0xFFFF) - 32768) / 16384.f; uint32_t u; memcpy(&u, &f, 4); z = u >> 16; } H(hipMemcpy(x, b.data(), b.size() * 2, hipMemcpyHostToDevice)); }
    for (int M : Ms) { int rc = 0; RadParam qp[4] = {RAD_INT("M", M), RAD_INT("n", K), RAD_INT("group", G), RAD_STR("dtype", "bf16")}; RadTensor qt[3] = {T2(x, RAD_BF16, M, K), T2(aq, RAD_I8, M, K), T2(as, RAD_F32, M, K / G)};
      RadArgs qa{}; qa.t = qt; qa.n_t = 3; qa.p = qp; qa.n_p = 4; qa.world_size = 1; double tq = med([&] { return q->launch(&qa, nullptr); }, reps, &rc);
      const RadKernelInfo* r = M <= 64 ? nar : til; RadParam gp[5] = {RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", G), RAD_STR("dtype", "i8a8h")};
      RadTensor gt[7]{}; gt[0] = qt[1]; gt[1] = qt[2]; for (int o = 0; o < 2; o++) { gt[2 + o].data = dv[o]; gt[2 + o].dtype = L[o].dtype; gt[2 + o].rank = L[o].rank; int64_t st = 1; for (int d = L[o].rank - 1; d >= 0; d--) { gt[2 + o].shape[d] = L[o].shape[d]; gt[2 + o].stride[d] = st; st *= L[o].shape[d]; } }
      gt[4] = T2(y, RAD_BF16, M, N); RadArgs ga{}; ga.t = gt; ga.n_t = 7; ga.p = gp; ga.n_p = 5; ga.world_size = 1; void* sc = 0; int64_t sb = r->scratch ? r->scratch(&ga) : 0; if (sb > 0) H(hipMalloc(&sc, sb)); ga.scratch = sc; ga.scratch_bytes = sb;
      size_t ci = 0; double tg = med([&] { gt[2].data = cold[ci++ % cold.size()]; return r->launch(&ga, nullptr); }, reps, &rc); if (sc) H(hipFree(sc));
      printf("%-8s %6d %6d %5d  g%-6d %10.1f   quant %8.1f%s\n", s.n.c_str(), s.N, s.K, M, G, tg, tq, rc ? "  FAILED" : ""); fflush(stdout); }
    H(hipFree(x)); H(hipFree(aq)); H(hipFree(as)); H(hipFree(y)); H(hipFree(dv[1])); for (void* z : cold) H(hipFree(z)); }
}
