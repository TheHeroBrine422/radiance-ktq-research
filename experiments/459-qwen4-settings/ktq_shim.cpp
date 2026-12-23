// ktq_shim.cpp (w473, from w465's) -- C ABI over ktquant's quantize_batch (native/src, the ktquant fork worktree) for ctypes: B weights [n, k] of one shape, one rate.
#include "lq_exl3v3.h"
#include "ktqi_decode.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace lq::exl3v3;

extern "C" void* ktq_open(int device, uint64_t hist) { std::string why; Card* c = card_open(device, &why, hist); if (!c) fprintf(stderr, "ktq_open: %s\n", why.c_str()); return c; }
extern "C" void ktq_close(void* c) { card_close((Card*)c); }

// w[b] [n, k] f32, h[b] [k, k] f64 (equal pointers share the factor when the seeds agree), record [B, n/16, k/16, m/2] u32, suh [B, k], svh [B, n] f16,
// proxy [B, 2] (before / after the refit), sec: the batch's wall seconds. psp: 0 off, 1 exact, 2 fast.
extern "C" int ktq_batch(void* card, int B, int64_t n, int64_t k, int m, int psp, const float* const* w, const double* const* h, const double* count,
                         const uint64_t* seed, uint32_t* record, uint16_t* suh, uint16_t* svh, uint16_t* suh0, uint16_t* svh0, double* proxy, double* sec) {
    Options o; o.m = m; lq_exl3v3_cb_mad(&o.cb);
    const char* ssuh = getenv("KTQ_SUH");   // "sign": one +-1 suh from the seed, the scales in svh (ktquant shared_suh=sign)
    if (ssuh && !strcmp(ssuh, "sign")) o.suh_mode = Options::SuhMode::SharedSign;
    if (psp) { o.psp = true; o.psp_mode = psp == 2 ? 2 : 0; }
    std::vector<BatchItem> it((size_t)B); std::vector<Result> r((size_t)B);
    for (int b = 0; b < B; ++b) { it[b].w = w[b]; it[b].hsum = h[b]; it[b].count = count[b]; it[b].seed = seed[b]; }
    std::string why;
    if (quantize_batch((Card*)card, it.data(), B, n, k, o, r.data(), &why)) { fprintf(stderr, "ktq_batch: %s\n", why.c_str()); return -1; }
    const size_t rw = (size_t)(n / 16) * (k / 16) * (m / 2);
    for (int b = 0; b < B; ++b) {
        if (r[b].record.size() != rw) { fprintf(stderr, "ktq_batch: record %zu words, want %zu\n", r[b].record.size(), rw); return -2; }
        memcpy(record + b * rw, r[b].record.data(), rw * 4); memcpy(suh + b * k, r[b].suh.data(), k * 2); memcpy(svh + b * n, r[b].svh.data(), n * 2);
        memcpy(suh0 + b * k, r[b].suh_pre.data(), k * 2); memcpy(svh0 + b * n, r[b].svh_pre.data(), n * 2);   // the scales before the refit
        proxy[2 * b] = r[b].proxy_before; proxy[2 * b + 1] = r[b].proxy_after;
    }
    *sec = r[0].t.total;
    return 0;
}
// the format's own oracle: record -> weight [n, k] f32
extern "C" int ktq_decode_weight(const uint32_t* record, const uint16_t* suh, const uint16_t* svh, int64_t n, int64_t k, int m, float* out) {
    KtqiView v; memset(&v, 0, sizeof v);
    v.rows = n; v.cols = k; v.m = m; v.cb = KTQI_CB_MAD; v.record = record; v.suh = suh; v.suh1 = nullptr; v.svh = svh;
    int bad = 0;
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t b = 0; b < n; b += 128) { const int e = ktqi_decode_rows(&v, b, n - b < 128 ? n - b : 128, out + b * k); if (e) bad = e; }
    return bad;
}
// the library's swj on one gate / up pair (the reference for encode473.py's torch version): cg, cu [n], resid [2]
extern "C" int ktq_swj(void* card, const float* x, int64_t rows, int64_t k, const float* wg, const float* wu, const float* qg, const float* qu, int64_t n, double gate_beta, float* cg, float* cu, double* resid) {
    SwjOptions so; so.gate_beta = gate_beta; std::string why;
    if (swj_fit((Card*)card, x, rows, k, wg, wu, qg, qu, n, so, cg, cu, resid, &why)) { fprintf(stderr, "ktq_swj: %s\n", why.c_str()); return -1; }
    return 0;
}
