// host.cpp: runs every kernel of k<W>.co (gen.py): one wave alone, then one full workgroup (16 waves on one WGP). Cycles from the shader's own counter, best of REP.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <algorithm>
#include <map>
#define C(x) do { hipError_t e = x; if (e) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)
int main(int ac, char **av) {   // host CO N WAVE LINES...  -> index, cycles alone, cycles loaded, waves on that SIMD
  const int n = atoi(av[2]), W = atoi(av[3]), REP = 5; const unsigned it = 200; hipDeviceProp_t p; C(hipGetDeviceProperties(&p, 0)); fprintf(stderr, "device %s %s\n", p.name, p.gcnArchName); if (std::string(p.gcnArchName).find("gfx1201") == std::string::npos) return 2;
  hipModule_t m; C(hipModuleLoad(&m, av[1])); unsigned *d; C(hipMalloc((void **)&d, 65536)); std::vector<unsigned> h(16384);
  for (int i = 0; i < n; i++) { char s[32]; snprintf(s, 32, "k%d", i); hipFunction_t f; C(hipModuleGetFunction(&f, m, s)); double a1 = 1e18, aN = 1e18; int wn = 0;
    for (int r = 0; r < REP; r++) for (int full = 0; full < 2; full++) { const int nw = full ? 1024 / W : 1; void *args[2]; void *dp = d; unsigned itv = it; args[0] = &dp; args[1] = &itv; C(hipModuleLaunchKernel(f, 1, 1, 1, nw * W, 1, 1, 0, 0, args, 0)); C(hipDeviceSynchronize()); C(hipMemcpyDtoH(h.data(), d, nw * 16));
        std::map<int, std::vector<int>> g; for (int w = 0; w < nw; w++) g[h[w * 4 + 2] >> 8 & 3].push_back(w);
        for (auto &q : g) { unsigned s0 = h[q.second[0] * 4], e0 = h[q.second[0] * 4 + 1]; for (int w : q.second) { if ((int)(h[w * 4] - s0) < 0) s0 = h[w * 4]; if ((int)(h[w * 4 + 1] - e0) > 0) e0 = h[w * 4 + 1]; } const double cy = (double)(unsigned)(e0 - s0) / it / q.second.size(); if (full) { if (cy < aN) aN = cy, wn = q.second.size(); } else a1 = std::min(a1, cy); } }
    printf("%d %.4f %.4f %d\n", i, a1, aN, wn); fflush(stdout); }
}
