#pragma once
// psp (CV-C1) trellis quantizer, GPU port of w294's CPU per-survivor encoder (btlib.cpp psp_pass_aos / bt_encode_psp_ord) for the fractional
// patterns of exllamav3's qtf2 (KA >= 1, MASK = period-16 step mask, ring of 256 positions, two-pass tail-biting, mad hash codebook).
//
// What changes against qtf2: every survivor (one per trellis node) also carries pend[slot][q] = sum over its path's coded positions i < q of
// (x_i - c_i) V_iq, for the 16 positions of both output channels ("slots") the tensor-core order interleaves in a 32-step group (reset at the group end).
// The branch metric at position j of slot cs is (pend[cs][j] + (x_j - c) V_jj)^2 = V_jj^2 (xe - c)^2 with xe = x_j + pend[cs][j] / V_jj, a per-predecessor
// target. V (16 x 16, upper triangular in the slot's visiting order) is per tile. With V = I every pend stays 0 and the search is qtf2's.
//
// HALF = true : qtf2's arithmetic (half costs, hfma chain, packed min = lowest cost bits then lowest k, argmin rank), V = I -> qtf2 bit for bit.
// HALF = false: the CPU kernel's arithmetic (float costs, int8 table values in cb units, strict-less picks, first-min argmin); with -ffp-contract=off the
//               same operations as btlib.cpp's AVX-512 code, so the codes equal bt_encode_psp_ord's.
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

#define PSP_NT 512
#define PSP_L 256

__device__ __forceinline__ float psp_ld(float x) { return x; }
__device__ __forceinline__ float psp_ld(half x) { return __half2float(x); }
template <typename T> __device__ __forceinline__ T psp_st(float x);
template <> __device__ __forceinline__ float psp_st<float>(float x) { return x; }
template <> __device__ __forceinline__ half psp_st<half>(float x) { return __float2half_rn(x); }
__device__ __forceinline__ uint32_t psp_brev5(uint32_t v) { return __brev(v) >> 27; }

template <bool HALF>
__global__ __launch_bounds__(PSP_NT, 1)
void psp_kernel(const float* __restrict__ x_all, const float* __restrict__ V_all,
                const half* __restrict__ lut_h, const int8_t* __restrict__ lut_q,
                float* __restrict__ out_vals, uint16_t* __restrict__ out_idx,
                uint2* __restrict__ scr_cx, uint8_t* __restrict__ scr_hist, float* __restrict__ scr_p_f,
                int KA, uint32_t MASK, int nmax, int n_tiles)
{
    __shared__ float shV[256];
    __shared__ unsigned long long sred[PSP_NT];
    __shared__ int sh_c;
    const int tid = threadIdx.x;
    const int tile = blockIdx.x;
    const int slice = blockIdx.x;                        // one scratch slice per block (the launcher sizes the grid)
    const float* x = x_all + (size_t) PSP_L * tile;
    for (int i = tid; i < 256; i += PSP_NT) shV[i] = V_all[(size_t) 256 * tile + i];
    uint2* cxA = scr_cx + (size_t) 2 * nmax * slice;
    uint2* cxB = cxA + nmax;
    uint8_t* hist = scr_hist + (size_t) PSP_L * nmax * slice;
    // pend arrays (ping-pong): 32 positions (2 slots x 16) x nmax nodes, position-major. HALF keeps them as fp16 (-DPSP_PEND_F32 = float), FLOAT mode always float.
    // The slice of one block is 64 * nmax floats of scratch; fp16 uses half of it
#ifdef PSP_PEND_F32
    constexpr bool PEND_HALF = false;
#else
    constexpr bool PEND_HALF = HALF;
#endif
    using PT = typename std::conditional<PEND_HALF, half, float>::type;
    PT* pA = reinterpret_cast<PT*>(scr_p_f + (size_t) 64 * nmax * slice);
    PT* pB = pA + (size_t) 32 * nmax;
    __syncthreads();

    auto Dw = [&](int p) { return KA + (int) ((MASK >> (p & 15)) & 1u); };
    const half hINF = __ushort_as_half(0x7c00);

    int c_start = 0;
    for (int pass = 0; pass < 2; ++pass)
    {
        const int roll = pass == 0 ? PSP_L / 2 : 0;
        const int pre_state = pass == 0 ? -1 : c_start;
        uint2* cin = cxA; uint2* cout_ = cxB;
        PT* Pin = pA; PT* Pout = pB;
        // initial costs (in-nodes of the first position) and targets (pend = 0 at a pass start)
        {
            const int ri0 = roll;
            const int nin = 1 << (16 - Dw(ri0));
            const float x0 = x[ri0];
            for (int n = tid; n < nin; n += PSP_NT)
            {
                uint2 v;
                if (HALF)
                {
                    const half cst = (pre_state < 0 || n == pre_state) ? __float2half_rn(0.0f) : hINF;
                    v.x = (uint32_t) __half_as_ushort(cst); v.y = (uint32_t) __half_as_ushort(__float2half_rn(x0));
                }
                else
                {
                    const float cst = (pre_state < 0 || n == pre_state) ? 0.0f : 1e30f;
                    v.x = __float_as_uint(cst); v.y = __float_as_uint(x0);
                }
                cin[n] = v;
            }
        }
        __syncthreads();
        for (int i = 0; i < PSP_L; ++i)
        {
            const int ri = (i + roll) & (PSP_L - 1);
            const int rn = (ri + 1) & (PSP_L - 1);
            const int Din = Dw(ri), Dout = Dw(ri + 1);
            const int Kr = 16 - Dout, nk = 1 << Dout, Mn = 1 << Kr;
            const int u = ri & 31, w8 = ri & 7, cs = w8 >> 2, chunk = u >> 3;
            const int j = chunk * 4 + (w8 & 3);
            const bool gfirst = u == 0, glast = u == 31;
            // positions already coded per slot after this step (live pend range is [n_sl, 16))
            const int n0 = chunk * 4 + (w8 < 4 ? w8 + 1 : 4), n1 = chunk * 4 + (w8 < 4 ? 0 : w8 - 3);
            // next step's slot / position (its xe target is read from the pend this step writes)
            const int un = rn & 31, w8n = rn & 7, csn = w8n >> 2, jn = (un >> 3) * 4 + (w8n & 3);
            const float xn = x[rn];
            const float xf = x[ri];
            const float vjj = shV[j * 16 + j];
            const float invn = 1.0f / shV[jn * 16 + jn];
            const half vh = __float2half_rn(vjj);
            const float w2 = vjj * vjj;
            const bool wh = pass == 1 || ri < PSP_L / 2;
            for (int o = tid; o < Mn; o += PSP_NT)
            {
                int bk = 0; half bestc_h = hINF; float bestc_f = 3e30f;
                if (HALF)
                {
                    uint32_t bestkey = 0xffffffffu;
                    for (int k = 0; k < nk; ++k)
                    {
                        const uint32_t s = ((uint32_t) k << Kr) | (uint32_t) o;
                        const uint2 c = cin[s >> Din];
                        const half dh = __hsub(lut_h[s], __ushort_as_half((uint16_t) c.y));
                        const half dw = __hmul(dh, vh);
                        const half e = __hfma(dw, dw, __ushort_as_half((uint16_t) c.x));
                        bestkey = min(bestkey, ((uint32_t) __half_as_ushort(e) << 16) | (uint32_t) k);
                    }
                    bk = (int) (bestkey & 0xffffu); bestc_h = __ushort_as_half((uint16_t) (bestkey >> 16));
                }
                else
                {
                    for (int k = 0; k < nk; ++k)
                    {
                        const uint32_t s = ((uint32_t) k << Kr) | (uint32_t) o;
                        const uint2 c = cin[s >> Din];
                        const float a = (float) lut_q[s] - __uint_as_float(c.y);
                        const float d = fmaf(a * a, w2, __uint_as_float(c.x));
                        if (d < bestc_f) { bestc_f = d; bk = k; }
                    }
                }
                if (wh) hist[(size_t) ri * nmax + o] = (uint8_t) bk;
                const uint32_t sw = ((uint32_t) bk << Kr) | (uint32_t) o;
                const uint32_t inw = sw >> Din;
                float xe_next = xn;
#ifndef PSP_NOUPD
                if (!glast)
                {
                    // SoA pend arrays (position-major: lanes of consecutive nodes read / write consecutive floats). All live loads are issued before any use (memory-level
                    // parallelism: the loop over the 2 x 16 positions is fully unrolled, predicated on the live range [n_sl, 16))
                    const float cval = HALF ? __half2float(lut_h[sw]) : (float) lut_q[sw];
                    const float dd = xf - cval;
                    float g[32];
                    #pragma unroll
                    for (int p = 0; p < 32; ++p)
                    {
                        const int q0 = p < 16 ? n0 : n1;
                        g[p] = 0.0f;
                        if (!gfirst && (p & 15) >= q0) g[p] = psp_ld(Pin[(size_t) p * nmax + inw]);
                    }
                    #pragma unroll
                    for (int p = 0; p < 32; ++p)
                    {
                        const int sl = p >> 4, q = p & 15, q0 = sl == 0 ? n0 : n1;
                        if (q < q0) continue;
                        if (sl == cs) g[p] = fmaf(dd, shV[j * 16 + q], g[p]);
                        Pout[(size_t) p * nmax + o] = psp_st<PT>(g[p]);
                        if (sl == csn && q == jn) xe_next = xn + g[p] * invn;
                    }
                }
#endif
                uint2 v;
                if (HALF) { v.x = (uint32_t) __half_as_ushort(bestc_h); v.y = (uint32_t) __half_as_ushort(__float2half_rn(xe_next)); }
                else { v.x = __float_as_uint(bestc_f); v.y = __float_as_uint(xe_next); }
                cout_[o] = v;
            }
            __syncthreads();
            { uint2* t = cin; cin = cout_; cout_ = t; PT* tp = Pin; Pin = Pout; Pout = tp; }
        }
        // cin = the last step's costs (out nodes of ring position roll - 1 + 256 -> D(roll)); end-state argmin
        const int dlast = Dw(roll);
        const int elast = 1 << (16 - dlast);
        unsigned long long best = ~0ull;
        if (pass == 0)
        {
            const int HB = elast > 32768 ? 6 : 5;
            for (int e = tid; e < elast; e += PSP_NT)
            {
                const uint2 c = cin[e];
                unsigned long long key;
                if (HALF)
                {
                    const uint32_t v = e & 1023;
                    const uint32_t rank = (psp_brev5(v >> 5) << (5 + HB)) | (psp_brev5(v & 31) << HB) | (uint32_t) (e >> 10);
                    key = ((unsigned long long) (((uint32_t) (c.x & 0xffffu) << 16) | rank));
                }
                else key = ((unsigned long long) c.x << 32) | (uint32_t) e;
                best = min(best, key);
            }
            sred[tid] = best;
            __syncthreads();
            for (int s = PSP_NT / 2; s > 0; s >>= 1)
            {
                if (tid < s) sred[tid] = min(sred[tid], sred[tid + s]);
                __syncthreads();
            }
        }
        // traceback (thread 0): pass 0 from the argmin end node down to ring position 0 (-> the start node), pass 1 from c_start, writing the codes
        if (tid == 0)
        {
            int edge;
            if (pass == 0)
            {
                const unsigned long long bk = sred[0];
                if (HALF)
                {
                    const int HB = elast > 32768 ? 6 : 5;
                    const uint32_t b32 = (uint32_t) bk, rank = b32 & 65535u;
                    const uint32_t v = (psp_brev5(rank >> (5 + HB)) << 5) | psp_brev5((rank >> HB) & 31);
                    edge = b32 >= 0x7c000000u ? 0 : (int) (((rank & ((1u << HB) - 1)) << 10) | v);
                }
                else edge = (int) (uint32_t) bk;
            }
            else edge = c_start;
            for (int i = PSP_L - 1; i >= 0; --i)
            {
                const int ri = (i + roll) & (PSP_L - 1);
                const int kin = Dw(ri), kout = Dw(ri + 1);
                const int k = (int) hist[(size_t) ri * nmax + edge];
                const uint32_t state = ((uint32_t) k << (16 - kout)) | (uint32_t) edge;
                edge = (int) (state >> kin);
                if (pass == 1)
                {
                    out_idx[(size_t) PSP_L * tile + ri] = (uint16_t) state;
                    out_vals[(size_t) PSP_L * tile + ri] = HALF ? __half2float(lut_h[state]) : (float) lut_q[state];
                }
                else if (ri == 0) break;
            }
            sh_c = edge;
        }
        __syncthreads();
        c_start = sh_c;
        __syncthreads();
    }
}
