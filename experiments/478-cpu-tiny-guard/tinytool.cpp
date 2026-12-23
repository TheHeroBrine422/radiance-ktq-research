// SPDX-License-Identifier: GPL-3.0-or-later
// tinytool decode N K M record.u32 suh.f16 svh.f16 out.f32      a record -> the weight it decodes to (ktqi's reference decoder)
// tinytool swj rows.f32 K N wg.f32 wu.f32 qg.f32 qu.f32 out.f32   the library's swj_fit -> cg[N], cu[N] (f32)
#include "lq_exl3v3.h"
#include "lq_swj_run.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace lq::exl3v3;
template <class T> static std::vector<T> rd(const char* p) {
    FILE* f = std::fopen(p, "rb");
    if (!f) { std::fprintf(stderr, "cannot read %s\n", p); std::exit(2); }
    std::fseek(f, 0, SEEK_END);
    std::vector<T> v((size_t)std::ftell(f) / sizeof(T));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(v.data(), sizeof(T), v.size(), f) != v.size()) std::exit(2);
    std::fclose(f);
    return v;
}
static void wr(const char* p, const float* d, size_t n) {
    FILE* f = std::fopen(p, "wb");
    if (!f || std::fwrite(d, 4, n, f) != n) std::exit(2);
    std::fclose(f);
}
int main(int argc, char** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "decode" && argc == 10) {
        Result r;
        const int64_t n = std::atoll(argv[2]), k = std::atoll(argv[3]);
        r.record = rd<uint32_t>(argv[5]); r.suh = rd<uint16_t>(argv[6]); r.svh = rd<uint16_t>(argv[7]);
        std::vector<float> dec;
        KtqiView v;
        v.rows = n; v.cols = k; v.m = std::atoi(argv[4]); v.cb = KTQI_CB_MAD; v.record = r.record.data();
        v.suh = r.suh.data(); v.suh1 = nullptr; v.svh = r.svh.data();
        dec.resize((size_t)(n * k));
        for (int64_t b = 0; b < n; b += 128)
            if (ktqi_decode_rows(&v, b, 128, dec.data() + b * k)) return 2;
        wr(argv[8], dec.data(), dec.size());
        std::vector<float> s(r.svh.size());
        for (size_t i = 0; i < s.size(); ++i) s[i] = lq_exl3v3_f16(r.svh[i]);
        wr(argv[9], s.data(), s.size());
        return 0;
    }
    if (cmd == "swj" && argc == 10) {
        const int64_t k = std::atoll(argv[3]), n = std::atoll(argv[4]);
        const auto x = rd<float>(argv[2]), wg = rd<float>(argv[5]), wu = rd<float>(argv[6]), qg = rd<float>(argv[7]), qu = rd<float>(argv[8]);
        std::string why;
        Card* c = card_open(0, &why);
        if (!c) return 2;
        std::vector<float> out((size_t)(2 * n));
        double resid[2];
        SwjOptions so;
        if (swj_fit(c, x.data(), (int64_t)x.size() / k, k, wg.data(), wu.data(), qg.data(), qu.data(), n, so, out.data(), out.data() + n, resid, &why)) {
            std::fprintf(stderr, "swj: %s\n", why.c_str());
            return 2;
        }
        wr(argv[9], out.data(), out.size());
        std::fprintf(stderr, "swj resid %.6g -> %.6g\n", resid[0], resid[1]);
        return 0;
    }
    std::fprintf(stderr, "usage\n");
    return 1;
}
