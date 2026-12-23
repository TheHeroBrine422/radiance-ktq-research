// SPDX-License-Identifier: GPL-3.0-or-later
// hip_runtime.h -- host stand-in so lq_exl3v3_gpu.hip compiles as plain C++ (w491, INDEX #478). Kernels run as
// serial loops over blocks and threads; the kernels that need a barrier are replaced by host versions (engine.cpp),
// picked by overload on their signatures. A kernel with a barrier that has no host version aborts.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <utility>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__ __restrict
#define __launch_bounds__(...)

struct dim3 { uint32_t x, y, z; dim3(uint32_t a = 1, uint32_t b = 1, uint32_t c = 1) : x(a), y(b), z(c) {} };
inline thread_local dim3 blockIdx, threadIdx, blockDim;

struct half { uint16_t u; };
struct half2 { half x, y; };
inline float __half2float(half h) { return _cvtsh_ss(h.u); }
inline half __float2half_rn(float f) { return half{ (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT) }; }
inline half __ushort_as_half(uint16_t v) { return half{ v }; }
inline uint16_t __half_as_ushort(half h) { return h.u; }
inline half __hadd(half a, half b) { return __float2half_rn(__half2float(a) + __half2float(b)); }
inline half __hsub(half a, half b) { return __float2half_rn(__half2float(a) - __half2float(b)); }
inline half __hmul(half a, half b) { return __float2half_rn(__half2float(a) * __half2float(b)); }
inline half __hfma(half a, half b, half c) { return __float2half_rn(__half2float(a) * __half2float(b) + __half2float(c)); }
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{ x, y, z, w }; }
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline int __ffs(int v) { return __builtin_ffs(v); }
inline uint32_t __brev(uint32_t v) { uint32_t r = 0; for (int i = 0; i < 32; ++i) r |= ((v >> i) & 1u) << (31 - i); return r; }
inline uint32_t atomicAdd(uint32_t* p, uint32_t v) { const uint32_t o = *p; *p = o + v; return o; }
[[noreturn]] inline void __syncthreads() { std::fprintf(stderr, "hostcpu: a kernel with a barrier was launched without a host version\n"); std::abort(); }
[[noreturn]] inline int __shfl_up(int, int) { std::abort(); }
using std::fmaf; using std::fmaxf; using std::max; using std::min;

enum hipError_t { hipSuccess = 0, hipErrorMemoryAllocation = 2 };
enum hipMemcpyKind { hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice };
inline hipError_t hipMalloc(void** p, size_t n) { *p = std::aligned_alloc(64, (n + 127) / 64 * 64); return *p ? hipSuccess : hipErrorMemoryAllocation; }
inline hipError_t hipFree(void* p) { std::free(p); return hipSuccess; }
inline hipError_t hipMemcpy(void* d, const void* s, size_t n, hipMemcpyKind) { std::memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipMemset(void* d, int v, size_t n) { std::memset(d, v, n); return hipSuccess; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipGetDeviceCount(int* n) { *n = 1; return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipGetLastError() { return hipSuccess; }

namespace hipcpu {
/* host versions, engine.cpp */
void cpsp_sparse_host(int members, uint32_t n, const float* x, const float* V, const int32_t* vidx, const uint16_t* lut,
                      const int32_t* pin, int32_t* pin_next, float* lbest, float* vals, uint16_t* idx, uint8_t* flag,
                      const uint8_t* bmp, int KA, uint32_t MASK, int nmax, int roll, int rnd, int next_roll);
void cd2_decide_host(uint32_t groups, const float* d, const float* x, const float* hd, float* gw, const float* mb,
                     uint8_t* keep, int64_t ld);

template <class F, class... A>
inline void launch(F f, dim3 g, dim3 b, A&&... a) {
    blockDim = b;
    for (uint32_t bx = 0; bx < g.x; ++bx) {
        blockIdx.x = bx;
        for (uint32_t t = 0; t < b.x; ++t) { threadIdx.x = t; f(a...); }
    }
}
/* cpsp_sparse<MS, NW> (19 parameters) */
inline void launch(void (*)(const float*, const float*, const int32_t*, const uint16_t*, const int32_t*, int32_t*, float*, float*,
                            uint16_t*, uint8_t*, const uint8_t*, uint32_t*, int, uint32_t, int, int, int, int),
                   dim3 g, dim3 b, const float* x, const float* V, const int32_t* vidx, const uint16_t* lut, const int32_t* pin,
                   int32_t* pin_next, float* lbest, float* vals, uint16_t* idx, uint8_t* flag, const uint8_t* bmp, uint32_t*,
                   int KA, uint32_t MASK, int nmax, int roll, int rnd, int next_roll) {
    cpsp_sparse_host((int)b.x, g.x, x, V, vidx, lut, pin, pin_next, lbest, vals, idx, flag, bmp, KA, MASK, nmax, roll, rnd, next_roll);
}
/* cd2_decide */
inline void launch(void (*)(const float*, const float*, const float*, float*, const float*, uint8_t*, int64_t), dim3 g, dim3,
                   const float* d, const float* x, const float* hd, float* gw, const float* mb, uint8_t* keep, int64_t ld) {
    cd2_decide_host(g.x, d, x, hd, gw, mb, keep, ld);
}
}  /* namespace hipcpu */
#define hipLaunchKernelGGL(f, g, b, shm, stream, ...) ::hipcpu::launch(f, g, b, __VA_ARGS__)
