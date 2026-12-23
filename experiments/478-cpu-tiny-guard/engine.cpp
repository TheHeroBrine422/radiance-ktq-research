// SPDX-License-Identifier: GPL-3.0-or-later
// engine.cpp -- host versions of what the shim cannot run as loops (w491, INDEX #478): SGEMM, Cholesky, the fp16
// trellis search (qtf2), psp's corridor (cpspd) and sparse per-survivor pass (cpsp_sparse), tile CD's vote (cd2_decide).
// The searches repeat the card kernels' fp16 arithmetic and tie rules (values rounded to fp16 after every operation).
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>
#include <algorithm>
#include <vector>
#include "lq_exl3v3_codebook.h"

/* ------------------------------------------------------------------ BLAS / Cholesky */
hipblasStatus_t hipblasSgemm(hipblasHandle_t, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k, const float* alpha,
                             const float* a, int lda, const float* b, int ldb, const float* beta, float* c, int ldc) {
    static thread_local std::vector<float> BT, AT;
    BT.resize((size_t)n * k); AT.resize((size_t)k * m);
    for (int j = 0; j < n; ++j)
        for (int p = 0; p < k; ++p) BT[(size_t)j * k + p] = *alpha * (tb == HIPBLAS_OP_N ? b[p + (size_t)j * ldb] : b[j + (size_t)p * ldb]);
    for (int p = 0; p < k; ++p)
        for (int i = 0; i < m; ++i) AT[(size_t)p * m + i] = ta == HIPBLAS_OP_N ? a[i + (size_t)p * lda] : a[p + (size_t)i * lda];
    for (int j = 0; j < n; ++j) {
        float* o = c + (size_t)j * ldc;
        if (*beta == 0.0f) std::memset(o, 0, (size_t)m * 4);
        else if (*beta != 1.0f) for (int i = 0; i < m; ++i) o[i] *= *beta;
    }
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float* __restrict c0 = c + (size_t)j * ldc; float* __restrict c1 = c0 + ldc; float* __restrict c2 = c1 + ldc; float* __restrict c3 = c2 + ldc;
        for (int p = 0; p < k; ++p) {
            const float x0 = BT[(size_t)j * k + p], x1 = BT[(size_t)(j + 1) * k + p], x2 = BT[(size_t)(j + 2) * k + p], x3 = BT[(size_t)(j + 3) * k + p];
            const float* __restrict r = AT.data() + (size_t)p * m;
#pragma GCC ivdep
            for (int i = 0; i < m; ++i) { c0[i] += x0 * r[i]; c1[i] += x1 * r[i]; c2[i] += x2 * r[i]; c3[i] += x3 * r[i]; }
        }
    }
    for (; j < n; ++j)
        for (int p = 0; p < k; ++p) {
            const float x0 = BT[(size_t)j * k + p];
            const float* __restrict r = AT.data() + (size_t)p * m; float* __restrict o = c + (size_t)j * ldc;
            for (int i = 0; i < m; ++i) o[i] += x0 * r[i];
        }
    return HIPBLAS_STATUS_SUCCESS;
}

static inline float fdot(const float* a, const float* b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    float t[8]; _mm256_storeu_ps(t, _mm256_add_ps(s0, s1));
    float s = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
hipsolverStatus_t hipsolverSpotrf(hipsolverHandle_t, hipsolverFillMode_t, int n, float* a, int lda, float*, int, int* info) {
    *info = 0;
    for (int i = 0; i < n; ++i) {
        float* ri = a + (size_t)i * lda;
        for (int j = 0; j <= i; ++j) {
            const float* rj = a + (size_t)j * lda;
            const float s = ri[j] - fdot(ri, rj, j);
            if (i == j) {
                if (!(s > 0)) { *info = i + 1; return HIPSOLVER_STATUS_SUCCESS; }
                ri[i] = std::sqrt(s);
            } else ri[j] = s / rj[j];
        }
    }
    return HIPSOLVER_STATUS_SUCCESS;
}
hipsolverStatus_t hipsolverSpotrs(hipsolverHandle_t, hipsolverFillMode_t, int n, int nrhs, float* a, int lda, float* b, int ldb, float*, int, int* info) {
    *info = 0;
    for (int r = 0; r < nrhs; ++r) {
        float* x = b + (size_t)r * ldb;
        for (int i = 0; i < n; ++i) x[i] = (x[i] - fdot(a + (size_t)i * lda, x, i)) / a[(size_t)i * lda + i];
        for (int i = n - 1; i >= 0; --i) {
            float s = x[i];
            for (int j = i + 1; j < n; ++j) s -= a[(size_t)j * lda + i] * x[j];
            x[i] = s / a[(size_t)i * lda + i];
        }
    }
    return HIPSOLVER_STATUS_SUCCESS;
}

/* ------------------------------------------------------------------ the trellis */
namespace {
inline float r16(float f) { return _cvtsh_ss((unsigned short)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT)); }
inline __m256 r16v(__m256 v) { return _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)); }
/* HOSTCPU_HALF=1: the card's arithmetic (fp16 after every operation; bit-exact codes until BLAS rounding differs).
 * Default: the int16 search below and f32 sparse psp, several times faster. */
const bool kHalf = [] { const char* e = std::getenv("HOSTCPU_HALF"); return e && *e == '1'; }();
template <bool H> inline float rs(float f) { return H ? r16(f) : f; }
template <bool H> inline __m256 rv(__m256 v) { return H ? r16v(v) : v; }
inline uint32_t brev5(uint32_t v) { return __brev(v) >> 27; }
struct Lut {
    float v[65536];
    Lut() {
        LqExl3v3Codebook mad; lq_exl3v3_cb_mad(&mad);
        for (uint32_t s = 0; s < 65536; ++s)
            v[s] = lq_exl3v3_f16(lq_exl3v3_to_f16(lq_exl3v3_cb_value(mad.kind, mad.a, mad.b, mad.value, s)));
    }
};
const Lut& lut() { static const Lut l; return l; }
struct RateD { int KA; uint32_t MASK; int d(int p) const { return KA + (int)((MASK >> (p & 15)) & 1u); } };

/* One forward step: cout[o] = min over k < 2^Dout of r16(dh^2 + cin[s >> Din]), s = k << (16 - Dout) | o,
 * dh = r16(value(s) - xh); ties to the lowest k (kept in hist when given). cin needs 8 floats of padding. */
template <bool H>
void fwd_step_t(float x, int Din, int Dout, const float* cin, float* cout, uint8_t* hist) {
    const float* v = lut().v;
    const int Kr = 16 - Dout, nk = 1 << Dout, Mn = 1 << Kr;
    const __m256 xh = _mm256_set1_ps(r16(x));
    alignas(32) int32_t pi[8];
    for (int l = 0; l < 8; ++l) pi[l] = l >> std::min(Din, 3);
    const __m256i perm = _mm256_load_si256((const __m256i*)pi);
    for (int o = 0; o < Mn; o += 8) {
        __m256 best = _mm256_set1_ps(INFINITY);
        __m256i bk = _mm256_setzero_si256();
        for (int k = 0; k < nk; ++k) {
            const uint32_t s = ((uint32_t)k << Kr) | (uint32_t)o;
            const __m256 d = rv<H>(_mm256_sub_ps(_mm256_loadu_ps(v + s), xh));
            const __m256 c = _mm256_permutevar8x32_ps(_mm256_loadu_ps(cin + (s >> Din)), perm);
            const __m256 e = rv<H>(_mm256_fmadd_ps(d, d, c));
            const __m256 lt = _mm256_cmp_ps(e, best, _CMP_LT_OQ);
            best = _mm256_blendv_ps(best, e, lt);
            bk = _mm256_blendv_epi8(bk, _mm256_set1_epi32(k), _mm256_castps_si256(lt));
        }
        _mm256_storeu_ps(cout + o, best);
        if (hist) {
            const __m128i w = _mm_packus_epi32(_mm256_castsi256_si128(bk), _mm256_extracti128_si256(bk, 1));
            _mm_storel_epi64((__m128i*)(hist + o), _mm_packus_epi16(w, w));
        }
    }
}

inline void fwd_step(float x, int Din, int Dout, const float* cin, float* cout, uint8_t* hist) {
    if (kHalf) fwd_step_t<true>(x, Din, Dout, cin, cout, hist); else fwd_step_t<false>(x, Din, Dout, cin, cout, hist);
}

/* qtf2: a free pass from ring position 128, then a pass pinned to the node it has at position 0. */
struct PlainScratch {
    std::vector<float> a, b;
    std::vector<uint8_t> hist;
};
void plain_tile(const float* x, const RateD r, float* q, uint16_t* st, PlainScratch& S) {
    const int64_t nmax = 65536 >> r.KA;
    S.a.assign((size_t)nmax + 8, 0.0f); S.b.assign((size_t)nmax + 8, 0.0f); S.hist.resize((size_t)256 * nmax);
    int c_start = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const int roll = pass == 0 ? 128 : 0;
        float* cin = S.a.data(); float* cout = S.b.data();
        const int nin = 1 << (16 - r.d(roll));
        for (int n = 0; n < nin; ++n) cin[n] = (pass == 0 || n == c_start) ? 0.0f : INFINITY;
        for (int i = 0; i < 256; ++i) {
            const int ri = (i + roll) & 255;
            fwd_step(x[ri], r.d(ri), r.d(ri + 1), cin, cout, (pass == 1 || ri < 128) ? S.hist.data() + (size_t)ri * nmax : nullptr);
            std::swap(cin, cout);
        }
        int edge = c_start;
        if (pass == 0) {   /* end-state argmin, qtf2's rank rule */
            const int elast = 1 << (16 - r.d(roll)), HB = elast > 32768 ? 6 : 5;
            uint64_t best = ~0ull;
            for (int e = 0; e < elast; ++e) {
                const uint32_t v = e & 1023, rank = (brev5(v >> 5) << (5 + HB)) | (brev5(v & 31) << HB) | (uint32_t)(e >> 10);
                const uint64_t key = ((uint64_t)__float2half_rn(cin[e]).u << 16) | rank;
                best = std::min(best, key);
            }
            const uint32_t b32 = (uint32_t)best, rank = b32 & 65535u;
            const uint32_t v = (brev5(rank >> (5 + HB)) << 5) | brev5((rank >> HB) & 31);
            edge = b32 >= 0x7c000000u ? 0 : (int)(((rank & ((1u << HB) - 1)) << 10) | v);
        }
        for (int i = 255; i >= 0; --i) {
            const int ri = (i + roll) & 255;
            const int kin = r.d(ri), kout = r.d(ri + 1);
            const uint32_t state = ((uint32_t)S.hist[(size_t)ri * nmax + edge] << (16 - kout)) | (uint32_t)edge;
            edge = (int)(state >> kin);
            if (pass == 1) { st[ri] = (uint16_t)state; q[ri] = lut().v[state]; }
            else if (ri == 0) break;
        }
        c_start = edge;
    }
}

/* ------------------------------------------------------------------ the fast int16 form (default)
 * The codebook's values are q * step with q an integer in [-126, 126] (mad's byte sum - 126): with x rounded to the same
 * grid the branch metric is (q - X)^2 in u16, 16 states an instruction. Costs are renormalised by their minimum every step.
 * Same trellis, same tie rules, same two passes; the rounding of x to the grid costs ~0.2 % squared error. */
struct QLut {
    int16_t q[65536];
    float step;
    QLut() {
        for (uint32_t s = 0; s < 65536; ++s) q[s] = (int16_t)((int)lq_exl3v3_mad_sum(s, LQ_EXL3V3_MAD_A, LQ_EXL3V3_MAD_B) - 126);
        step = 4.0f * lq_exl3v3_f16((uint16_t)LQ_EXL3V3_MAD_KINV_F16);
    }
};
const QLut& qlut() { static const QLut l; return l; }
inline int16_t grid_x(float x) { return (int16_t)std::max(-150.0f, std::min(150.0f, std::nearbyintf(x / qlut().step))); }
inline __m256i sqd(const int16_t* q, __m256i X) {
    const __m256i d = _mm256_min_epu16(_mm256_abs_epi16(_mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)q), X)), _mm256_set1_epi16(255));
    return _mm256_mullo_epi16(d, d);
}
inline uint16_t hmin16(__m256i v) {
    const __m128i m = _mm_min_epu16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return (uint16_t)_mm_extract_epi16(_mm_minpos_epu16(m), 0);
}
/* cout[o] = min_k (sq(s) + cin[s >> Din] - sub); returns the step's minimum. cin needs 16 u16 of padding. */
uint16_t fwd_int(float x, int Din, int Dout, const uint16_t* cin, uint16_t sub, uint16_t* cout, uint8_t* hist) {
    const int16_t* q = qlut().q;
    const int Kr = 16 - Dout, nk = 1 << Dout, Mn = 1 << Kr;
    const __m256i X = _mm256_set1_epi16(grid_x(x)), S = _mm256_set1_epi16((short)sub);
    alignas(32) uint8_t pm[32];
    for (int l = 0; l < 16; ++l) { const int w = l >> std::min(Din, 4); pm[2 * l] = (uint8_t)(2 * w); pm[2 * l + 1] = (uint8_t)(2 * w + 1); }
    const __m256i perm = _mm256_load_si256((const __m256i*)pm);
    __m256i gmin = _mm256_set1_epi16(-1);
    for (int o = 0; o < Mn; o += 16) {
        __m256i best = _mm256_set1_epi16(-1), bk = _mm256_setzero_si256();
        for (int k = 0; k < nk; ++k) {
            const uint32_t s = ((uint32_t)k << Kr) | (uint32_t)o;
            const __m256i c = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(cin + (s >> Din)))), perm);
            const __m256i e = _mm256_adds_epu16(sqd(q + s, X), _mm256_subs_epu16(c, S));
            const __m256i m = _mm256_min_epu16(e, best);
            if (hist) bk = _mm256_blendv_epi8(_mm256_set1_epi16((short)k), bk, _mm256_cmpeq_epi16(m, best));
            best = m;
        }
        _mm256_storeu_si256((__m256i*)(cout + o), best);
        gmin = _mm256_min_epu16(gmin, best);
        if (hist) _mm_storeu_si128((__m128i*)(hist + o), _mm_packus_epi16(_mm256_castsi256_si128(bk), _mm256_extracti128_si256(bk, 1)));
    }
    return hmin16(gmin);
}
struct PlainScratchI { std::vector<uint16_t> a, b; std::vector<uint8_t> hist; };
void plain_tile_int(const float* x, const RateD r, float* q, uint16_t* st, PlainScratchI& S) {
    const int64_t nmax = 65536 >> r.KA;
    S.a.assign((size_t)nmax + 16, 0); S.b.assign((size_t)nmax + 16, 0); S.hist.resize((size_t)256 * nmax);
    int c_start = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const int roll = pass == 0 ? 128 : 0;
        uint16_t* cin = S.a.data(); uint16_t* cout = S.b.data();
        const int nin = 1 << (16 - r.d(roll));
        for (int n = 0; n < nin; ++n) cin[n] = (pass == 0 || n == c_start) ? 0 : 0xffff;
        uint16_t sub = 0;
        for (int i = 0; i < 256; ++i) {
            const int ri = (i + roll) & 255;
            sub = fwd_int(x[ri], r.d(ri), r.d(ri + 1), cin, sub, cout, (pass == 1 || ri < 128) ? S.hist.data() + (size_t)ri * nmax : nullptr);
            std::swap(cin, cout);
        }
        int edge = c_start;
        if (pass == 0) {
            const int elast = 1 << (16 - r.d(roll)), HB = elast > 32768 ? 6 : 5;
            uint64_t best = ~0ull;
            for (int e = 0; e < elast; ++e) {
                const uint32_t v = e & 1023, rank = (brev5(v >> 5) << (5 + HB)) | (brev5(v & 31) << HB) | (uint32_t)(e >> 10);
                best = std::min(best, ((uint64_t)cin[e] << 16) | rank);
            }
            const uint32_t rank = (uint32_t)best & 65535u;
            const uint32_t v = (brev5(rank >> (5 + HB)) << 5) | brev5((rank >> HB) & 31);
            edge = (int)(((rank & ((1u << HB) - 1)) << 10) | v);
        }
        for (int i = 255; i >= 0; --i) {
            const int ri = (i + roll) & 255;
            const int kin = r.d(ri), kout = r.d(ri + 1);
            const uint32_t state = ((uint32_t)S.hist[(size_t)ri * nmax + edge] << (16 - kout)) | (uint32_t)edge;
            edge = (int)(state >> kin);
            if (pass == 1) { st[ri] = (uint16_t)state; q[ri] = lut().v[state]; }
            else if (ri == 0) break;
        }
        c_start = edge;
    }
}

void corridor_int(const float* x, const RateD r, int pin, uint8_t* bmp, int M, int roll, std::vector<uint16_t>& al,
                  std::vector<uint16_t>& a, std::vector<uint16_t>& b, std::vector<uint16_t>& tmp, std::vector<uint8_t>& lv) {
    const int nmax = 65536 >> r.KA;
    al.resize((size_t)256 * nmax + 16); a.assign((size_t)nmax + 16, 0); b.assign((size_t)nmax + 16, 0); tmp.resize(65536 + 16); lv.resize((size_t)nmax);
    int64_t offA[256];
    {
        const int nin = 1 << (16 - r.d(roll));
        for (int o = 0; o < nin; ++o) a[o] = o == pin ? 0 : 0xffff;
        const uint16_t* cin = a.data();
        uint16_t sub = 0; int64_t off = 0;
        for (int i = 0; i < 256; ++i) {
            const int ri = (i + roll) & 255;
            uint16_t* out = al.data() + (size_t)i * nmax;
            const uint16_t m = fwd_int(x[ri], r.d(ri), r.d(ri + 1), cin, sub, out, nullptr);
            off += sub; offA[i] = off;       /* true cost = out + offA[i] */
            sub = m; cin = out;
        }
    }
    const int64_t cstar = std::max<int64_t>(1, (int64_t)al[(size_t)255 * nmax + pin] + offA[255]);
    const uint16_t fac = (uint16_t)std::min<int64_t>(65535, ((int64_t)1024 << 16) / cstar);
    uint16_t* be = a.data(); uint16_t* bp = b.data();
    int64_t offB = 0;
    { const int Mn = 1 << (16 - r.d(roll)); for (int o = 0; o < Mn; ++o) be[o] = o == pin ? 0 : 0xffff; }
    for (int i = 255; i >= 0; --i) {
        const int ri = (i + roll) & 255;
        const int Din = r.d(ri), Dout = r.d(ri + 1), Mn = 1 << (16 - Dout);
        const uint16_t* ar = al.data() + (size_t)i * nmax;
        const __m256i thr = _mm256_set1_epi16((short)(uint16_t)std::max<int64_t>(0, std::min<int64_t>(65535, cstar - offA[i] - offB)));
        const __m256i F = _mm256_set1_epi16((short)fac), top = _mm256_set1_epi16(127);
        for (int o = 0; o < Mn; o += 16) {
            const __m256i t = _mm256_adds_epu16(_mm256_loadu_si256((const __m256i*)(ar + o)), _mm256_loadu_si256((const __m256i*)(be + o)));
            const __m256i L = _mm256_min_epu16(_mm256_mulhi_epu16(_mm256_subs_epu16(t, thr), F), top);
            _mm_storeu_si128((__m128i*)(lv.data() + o), _mm_packus_epi16(_mm256_castsi256_si128(L), _mm256_extracti128_si256(L, 1)));
        }
        uint32_t hb[4][128];
        std::memset(hb, 0, sizeof hb);
        for (int o = 0; o < Mn; o += 4) { ++hb[0][lv[o]]; ++hb[1][lv[o + 1]]; ++hb[2][lv[o + 2]]; ++hb[3][lv[o + 3]]; }
        uint32_t cum = 0; int cut = 0;
        for (int L = 0; L < 127; ++L) { cum += hb[0][L] + hb[1][L] + hb[2][L] + hb[3][L]; if (L > 0 && cum > (uint32_t)M) break; cut = L; }
        uint8_t* brow = bmp + (size_t)i * (nmax >> 3);
        const __m128i cv = _mm_set1_epi8((char)cut);
        for (int o = 0; o < Mn; o += 16) {
            const __m128i L = _mm_loadu_si128((const __m128i*)(lv.data() + o));
            const uint16_t m = (uint16_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(L, cv), L));
            std::memcpy(brow + (o >> 3), &m, 2);
        }
        if (i == 0) break;
        const int16_t* q = qlut().q;
        const __m256i X = _mm256_set1_epi16(grid_x(x[ri]));
        for (int s = 0; s < 65536; s += 16)
            _mm256_storeu_si256((__m256i*)(tmp.data() + s), _mm256_adds_epu16(sqd(q + s, X), _mm256_loadu_si256((const __m256i*)(be + (s & (Mn - 1))))));
        const int nin = 1 << (16 - Din);
        uint16_t gm = 0xffff;
        if (Din >= 4) {
            const int w = 1 << (Din - 4);
            for (int u = 0; u < nin; ++u) {
                const uint16_t* p = tmp.data() + ((size_t)u << Din);
                __m256i m = _mm256_loadu_si256((const __m256i*)p);
                for (int j = 1; j < w; ++j) m = _mm256_min_epu16(m, _mm256_loadu_si256((const __m256i*)(p + 16 * j)));
                bp[u] = hmin16(m); gm = std::min(gm, bp[u]);
            }
        } else if (Din == 3) {
            for (int u = 0; u < nin; ++u) {
                bp[u] = (uint16_t)_mm_extract_epi16(_mm_minpos_epu16(_mm_loadu_si128((const __m128i*)(tmp.data() + 8 * (size_t)u))), 0);
                gm = std::min(gm, bp[u]);
            }
        } else {
            for (int u = 0; u < nin; ++u) {
                const uint16_t* p = tmp.data() + ((size_t)u << Din);
                uint16_t m = p[0];
                for (int j = 1; j < (1 << Din); ++j) m = std::min(m, p[j]);
                bp[u] = m; gm = std::min(gm, m);
            }
        }
        offB += gm;
        const __m256i G = _mm256_set1_epi16((short)gm);
        for (int u = 0; u < nin; u += 16)
            _mm256_storeu_si256((__m256i*)(bp + u), _mm256_subs_epu16(_mm256_loadu_si256((const __m256i*)(bp + u)), G));
        std::swap(be, bp);
    }
}
}  /* namespace */

namespace hipcpu {
bool plain_search(uint32_t mask, int ka, int n, const float* x, float* q, uint16_t* st) {
    if (ka < 1 || ka > 6) return false;
#pragma omp parallel
    {
        PlainScratch S;
        PlainScratchI SI;
#pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < n; ++t) {
            if (kHalf) plain_tile(x + 256 * (size_t)t, RateD{ ka, mask }, q + 256 * (size_t)t, st + 256 * (size_t)t, S);
            else plain_tile_int(x + 256 * (size_t)t, RateD{ ka, mask }, q + 256 * (size_t)t, st + 256 * (size_t)t, SI);
        }
    }
    return true;
}

/* cpspd: forward and backward plain costs round the ring pinned at `pin`; step i's members are the nodes whose
 * level((al + be - C*) / C* 1024) is at most the last level that keeps the count <= M. */
bool corridor(uint32_t mask, int ka, int n, const float* x_all, const int32_t* pin_all, uint8_t* bmp_all, int M, int roll) {
    const int nmax = 65536 >> ka;
    const RateD r{ ka, mask };
#pragma omp parallel
    {
        std::vector<float> al(kHalf ? (size_t)256 * nmax + 8 : 0), a((size_t)nmax + 8), b((size_t)nmax + 8), tmp(65536 + 8);
        std::vector<uint8_t> lv((size_t)nmax);
        std::vector<uint16_t> ial, ia, ib, itmp;
#pragma omp for schedule(dynamic, 1)
        for (int tile = 0; tile < n; ++tile) {
            const int pin = pin_all[tile];
            if (pin < 0) continue;
            const float* x = x_all + 256 * (size_t)tile;
            uint8_t* bmp = bmp_all + (size_t)32 * nmax * tile;
            if (!kHalf) { corridor_int(x, r, pin, bmp, M, roll, ial, ia, ib, itmp, lv); continue; }
            {
                const int nin = 1 << (16 - r.d(roll));
                for (int o = 0; o < nin; ++o) a[o] = o == pin ? 0.0f : INFINITY;
                const float* cin = a.data();
                for (int i = 0; i < 256; ++i) {
                    const int ri = (i + roll) & 255;
                    float* out = al.data() + (size_t)i * nmax;
                    fwd_step(x[ri], r.d(ri), r.d(ri + 1), cin, out, nullptr);
                    cin = out;
                }
            }
            const float cstar = fmaxf(al[(size_t)255 * nmax + pin], 1e-12f), sc = 1024.0f / cstar;
            float* be = a.data(); float* bp = b.data();
            {
                const int Mn = 1 << (16 - r.d(roll));
                for (int o = 0; o < Mn; ++o) be[o] = o == pin ? 0.0f : INFINITY;
            }
            for (int i = 255; i >= 0; --i) {
                const int ri = (i + roll) & 255;
                const int Din = r.d(ri), Dout = r.d(ri + 1), Mn = 1 << (16 - Dout);
                uint32_t hbin[128] = { 0 };
                const float* ar = al.data() + (size_t)i * nmax;
                const __m256 cs = _mm256_set1_ps(cstar), s_ = _mm256_set1_ps(sc), top = _mm256_set1_ps(127.0f), zero = _mm256_setzero_ps();
                for (int o = 0; o < Mn; o += 8) {
                    const __m256 t = _mm256_add_ps(_mm256_loadu_ps(ar + o), _mm256_loadu_ps(be + o));
                    __m256 l = _mm256_mul_ps(_mm256_sub_ps(t, cs), s_);
                    l = _mm256_blendv_ps(top, l, _mm256_cmp_ps(l, top, _CMP_LT_OQ));
                    l = _mm256_max_ps(l, zero);
                    const __m256i L = _mm256_cvttps_epi32(l);
                    const __m128i w = _mm_packus_epi32(_mm256_castsi256_si128(L), _mm256_extracti128_si256(L, 1));
                    _mm_storel_epi64((__m128i*)(lv.data() + o), _mm_packus_epi16(w, w));
                }
                for (int o = 0; o < Mn; ++o) if (lv[o] < 127) ++hbin[lv[o]];
                uint32_t cum = 0; int cut = 0;
                for (int L = 0; L < 127; ++L) { cum += hbin[L]; if (L > 0 && cum > (uint32_t)M) break; cut = L; }
                uint8_t* brow = bmp + (size_t)i * (nmax >> 3);
                const __m128i cv = _mm_set1_epi8((char)cut);
                for (int o = 0; o < Mn; o += 16) {
                    const __m128i L = _mm_loadu_si128((const __m128i*)(lv.data() + o));
                    const uint16_t m = (uint16_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(L, cv), L));
                    std::memcpy(brow + (o >> 3), &m, 2);
                }
                if (i > 0) {
                    const float* v = lut().v;
                    const __m256 xh = _mm256_set1_ps(r16(x[ri]));
                    for (int s = 0; s < 65536; s += 8) {
                        const __m256 d = r16v(_mm256_sub_ps(_mm256_loadu_ps(v + s), xh));
                        const __m256 e = _mm256_fmadd_ps(d, d, _mm256_loadu_ps(be + (s & (Mn - 1))));
                        _mm256_storeu_ps(tmp.data() + s, r16v(e));
                    }
                    const int nin = 1 << (16 - Din), nb = 1 << Din;
                    for (int u = 0; u < nin; ++u) {
                        const float* p = tmp.data() + ((size_t)u << Din);
                        float best;
                        if (nb >= 8) {
                            __m256 m = _mm256_loadu_ps(p);
                            for (int j = 8; j < nb; j += 8) m = _mm256_min_ps(m, _mm256_loadu_ps(p + j));
                            __m128 h = _mm_min_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
                            h = _mm_min_ps(h, _mm_movehl_ps(h, h));
                            h = _mm_min_ss(h, _mm_shuffle_ps(h, h, 1));
                            best = _mm_cvtss_f32(h);
                        } else {
                            best = p[0];
                            for (int j = 1; j < nb; ++j) best = std::min(best, p[j]);
                        }
                        bp[u] = best;
                    }
                    std::swap(be, bp);
                }
            }
        }
    }
    return true;
}

/* cpsp_sparse: psp's pinned pass over the corridor's members (at most `members` a step), then the path by the tile's
 * block loss replaces the kept one if lower. */
void cpsp_sparse_host(int members, uint32_t n, const float* x_all, const float* V_all, const int32_t* vidx, const uint16_t* lut_bits,
                      const int32_t* pin_all, int32_t* pin_next, float* lbest_all, float* out_vals, uint16_t* out_idx,
                      uint8_t* flag, const uint8_t* bmp_all, int KA, uint32_t MASK, int nmax, int roll, int rnd, int next_roll) {
    const int M = members;
    const RateD r{ KA, MASK };
    (void)lut_bits;
    const float* lv = lut().v;
    struct Surv { float c, t; float pend[2][16]; };   /* cost, target (both fp16 values), the two columns' pending sums */
#pragma omp parallel
    {
        std::vector<Surv> A((size_t)M), B((size_t)M);
        std::vector<uint32_t> hist((size_t)256 * M);
        std::vector<uint32_t> bm[2];
        std::vector<uint16_t> pfx[2];
        for (int a = 0; a < 2; ++a) { bm[a].assign((size_t)nmax / 32, 0); pfx[a].assign((size_t)nmax / 32, 0); }
        std::vector<uint16_t> list((size_t)M);
#pragma omp for schedule(dynamic, 1)
        for (int64_t tile = 0; tile < (int64_t)n; ++tile) {
            const int pin = pin_all[tile];
            if (pin < 0) { if (pin_next) pin_next[tile] = -1; continue; }
            const float* shx = x_all + (size_t)256 * tile;
            const float* shV = V_all + (size_t)256 * vidx[tile];
            const uint8_t* bmp = bmp_all + (size_t)32 * nmax * tile;
            Surv* prevS = A.data(); Surv* curS = B.data();
            for (int i = 0; i < 256; ++i) {
                const int cur = i & 1, prv = cur ^ 1;
                const int ri = (i + roll) & 255, rn = (ri + 1) & 255;
                const int Din = r.d(ri), Dout = r.d(ri + 1), Kr = 16 - Dout, nk = 1 << Dout, Mn = 1 << Kr;
                int cnt = 0;
                for (int wi = 0; wi < (nmax >> 5); ++wi) {
                    uint32_t w = 0;
                    if (wi < (Mn >> 5)) std::memcpy(&w, bmp + (size_t)i * (nmax >> 3) + 4 * wi, 4);
                    bm[cur][wi] = w;
                    pfx[cur][wi] = (uint16_t)cnt;
                    while (w) {
                        const int b = __builtin_ctz(w);
                        if (cnt < M) list[cnt] = (uint16_t)(32 * wi + b);
                        ++cnt;
                        w &= w - 1u;
                    }
                }
                cnt = std::min(cnt, M);
                const int u = ri & 31, w8 = ri & 7, csl = w8 >> 2, chunk = u >> 3;
                const int j = chunk * 4 + (w8 & 3);
                const bool gfirst = u == 0, glast = u == 31;
                const int un = rn & 31, w8n = rn & 7, csn = w8n >> 2, jn = (un >> 3) * 4 + (w8n & 3);
                const float xn = shx[rn], xf = shx[ri], vjj = shV[j * 16 + j], invn = 1.0f / shV[jn * 16 + jn];
                const float vh = kHalf ? r16(vjj) : vjj, x0 = kHalf ? r16(xf) : xf;
                for (int tid = 0; tid < M; ++tid) {
                    Surv& out = curS[tid];
                    if (tid >= cnt) continue;
                    const uint32_t o = list[tid];
                    uint32_t bestkey = 0xffffffffu, slw = 0u;
                    float beste = INFINITY;
                    auto cand = [&](uint32_t k) {
                        const uint32_t s = (k << Kr) | o, in = s >> Din;
                        float cc = 0.0f, tg = x0;
                        uint32_t sl = 0;
                        if (i != 0) {
                            const uint32_t wp = bm[prv][in >> 5];
                            if (!((wp >> (in & 31)) & 1u)) return;
                            sl = (uint32_t)pfx[prv][in >> 5] + (uint32_t)__popc(wp & ((1u << (in & 31)) - 1u));
                            if (sl >= (uint32_t)M) return;
                            cc = prevS[sl].c; tg = prevS[sl].t;
                        }
                        if (kHalf) {
                            const float dh = r16(lv[s] - tg), dw = r16(dh * vh), e = r16(dw * dw + cc);
                            const uint32_t key = ((uint32_t)__float2half_rn(e).u << 16) | k;
                            if (key < bestkey) { bestkey = key; slw = sl; }
                        } else {
                            const float dw = (lv[s] - tg) * vh, e = dw * dw + cc;
                            if (e < beste) { beste = e; bestkey = k; slw = sl; }
                        }
                    };
                    if (i == 0) {
                        const uint32_t kp = (uint32_t)pin >> (Kr - Din);
                        if ((o >> Din) == ((uint32_t)pin & ((1u << (Kr - Din)) - 1u)) && kp < (uint32_t)nk) cand(kp);
                    } else for (int k = 0; k < nk; ++k) cand((uint32_t)k);
                    float pw[2][16];
                    std::memset(pw, 0, sizeof pw);
                    out.c = INFINITY; out.t = 0.0f;
                    uint32_t hw = 0u;
                    if (kHalf ? bestkey < 0x7c000000u : beste < INFINITY) {
                        const uint32_t bk = bestkey & 0xffffu, sw = (bk << Kr) | o;
                        hw = (sw << 16) | slw;
                        float xe_next = xn;
                        if (!glast) {
                            const float dd = xf - lv[sw];
                            if (!gfirst) std::memcpy(pw, prevS[slw].pend, sizeof pw);
                            float* cw = pw[csl];
                            float gn = 0.0f;
                            const float* Vj = shV + j * 16;
                            for (int q = 0; q <= j; ++q) cw[q] = 0.0f;
                            {
                                float g[16];
                                for (int q = j + 1; q < 16; ++q) g[q] = fmaf(dd, Vj[q], cw[q]);
                                if (jn > j) gn = g[jn];
                                int q = j + 1;
                                if (kHalf) {
                                    for (; q < 16 && (q & 7); ++q) cw[q] = r16(g[q]);
                                    if (q < 16) _mm256_storeu_ps(cw + q, r16v(_mm256_loadu_ps(g + q)));
                                } else for (; q < 16; ++q) cw[q] = g[q];
                            }
                            if (csn != csl) gn = pw[csl ^ 1][jn];
                            xe_next = xn + gn * invn;
                        }
                        out.c = kHalf ? __half2float(__ushort_as_half((uint16_t)(bestkey >> 16))) : beste;
                        out.t = kHalf ? r16(xe_next) : xe_next;
                    }
                    std::memcpy(out.pend, pw, sizeof pw);
                    hist[(size_t)i * M + tid] = hw;
                }
                std::swap(prevS, curS);
            }
            int next_pin = -1;
            const uint32_t wp = bm[1][pin >> 5];
            const uint32_t sl = (uint32_t)pfx[1][pin >> 5] + (uint32_t)__popc(wp & ((1u << (pin & 31)) - 1u));
            auto path_loss = [&](const uint16_t* path) {
                float sum = 0.0f;
                for (int col = 0; col < 16; ++col)
                    for (int q = 0; q < 16; ++q) {
                        float acc = 0.0f;
                        for (int a = 0; a <= q; ++a) {
                            const int p = (col >> 1) * 32 + (a >> 2) * 8 + (col & 1) * 4 + (a & 3);
                            acc = fmaf(shx[p] - lv[path[p]], shV[a * 16 + q], acc);
                        }
                        sum = fmaf(acc, acc, sum);
                    }
                return sum;
            };
            uint16_t pcur[256];
            float lbest;
            if (rnd == 0) {
                for (int p = 0; p < 256; ++p) pcur[p] = out_idx[(size_t)256 * tile + p];
                lbest = path_loss(pcur);
                flag[tile] = 0;
            } else lbest = lbest_all[tile];
            if (((wp >> (pin & 31)) & 1u) && sl < (uint32_t)M && prevS[sl].c < INFINITY) {
                uint32_t slot = sl;
                for (int i = 255; i >= 0; --i) {
                    const uint32_t h = hist[(size_t)i * M + slot];
                    pcur[(i + roll) & 255] = (uint16_t)(h >> 16);
                    slot = h & 0xffffu;
                }
                const float l = path_loss(pcur);
                if (l < lbest) {
                    lbest = l;
                    flag[tile] = (uint8_t)(rnd + 1);
                    for (int p = 0; p < 256; ++p) { out_idx[(size_t)256 * tile + p] = pcur[p]; out_vals[(size_t)256 * tile + p] = lv[pcur[p]]; }
                }
                next_pin = (int)(pcur[next_roll] >> r.d(next_roll));
            }
            lbest_all[tile] = lbest;
            if (pin_next) pin_next[tile] = next_pin;
        }
    }
}

void cd2_decide_host(uint32_t groups, const float* d, const float* x, const float* hd, float* gw, const float* mb, uint8_t* keep, int64_t ld) {
    for (int64_t g = 0; g < (int64_t)groups; ++g) {
        const float* m = mb + g * 16384;
        for (int t = 0; t < 8; ++t) {
            float tot = 0.0f;
            for (int rr = 0; rr < 16; ++rr) {
                const float* dr = d + rr * ld + g * 128; const float* xr = x + rr * ld + g * 128; const float* gr = gw + rr * ld + g * 128;
                float s = 0.0f;
                for (int cc = 0; cc < 16; ++cc) s += dr[t * 16 + cc] * (2.0f * gr[t * 16 + cc] + xr[t * 16 + cc]);
                tot += s;
            }
            keep[g * 8 + t] = tot < 0.0f;
            if (tot < 0.0f)
                for (int rr = 0; rr < 16; ++rr) {
                    const float* hr = hd + rr * ld + g * 128; float* gr = gw + rr * ld + g * 128;
                    for (int xx = 0; xx < 128; ++xx) {
                        float u = 0.0f;
                        for (int y = 0; y < 16; ++y) u += hr[t * 16 + y] * m[(t * 16 + y) * 128 + xx];
                        gr[xx] += u;
                    }
                }
        }
    }
}
}  /* namespace hipcpu */

/* ------------------------------------------------------------------ the units' launch functions (global, as declared) */
#define QTF2(u, KA) bool lq_exl3v3_qtf2_launch_##u(uint32_t mask, int n, const float* x, float* q, uint16_t* st, void*, void*, const void*) \
    { return hipcpu::plain_search(mask, KA, n, x, q, st); }
QTF2(a0, 0) QTF2(a1, 1) QTF2(a2, 2) QTF2(a3, 3) QTF2(a4, 4) QTF2(a5, 5) QTF2(a6, 6) QTF2(a6f, 6) QTF2(a7, 7) QTF2(a7f, 7) QTF2(a8, 8)
int64_t lq_exl3v3_qtf2_row_bytes(int ka, uint32_t) { return 65536 >> ka; }
#define CPSPD(u, KA) bool lq_exl3v3_cpspd_launch_##u(uint32_t mask, int n, const float* x, const int32_t* pin, uint16_t*, uint8_t* bmp, int M, int roll) \
    { return hipcpu::corridor(mask, KA, n, x, pin, bmp, M, roll); }
CPSPD(a1, 1) CPSPD(a2, 2) CPSPD(a3, 3) CPSPD(a4, 4)
