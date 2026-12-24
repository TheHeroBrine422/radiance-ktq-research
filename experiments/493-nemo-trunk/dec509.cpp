/* dec509 ARMS.rad SRC.rad -- overwrite the appended bf16 planes of ARMS.rad (arms left in "base": directory still int8) with the int8 weights decoded by
 * radiance's own reference decoder (core/format/encoding.h, enc_decode_rows). Offsets come from ARMS.rad.map.json through OFFSETS on stdin: "name offset".
 * Prints each tensor's relative RMS against SRC.rad's bf16 (the release's values): a wrong scale or transform convention reads ~1. */
#include "radfile.h"
#include "encoding.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>
using namespace rad;

static void view_of(const RadFile& f, const RadFileEntry& e, EncodedView* v) {
    const void* data[RAD_ENC_MAX_PLANES] = {};
    for (uint32_t k = 0; k < e.n_planes; ++k) data[k] = f.data(f.plane(e, (int)k));
    enc_view(f.encoding(e), e.shape[0], e.shape[1], data, v);
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    RadFile a, s;
    if (a.open(argv[1]) < 0 || s.open(argv[2]) < 0) return 1;
    const int fd = ::open(argv[1], O_WRONLY);
    char name[256]; long long off;
    int n = 0;
    while (std::scanf("%255s %lld", name, &off) == 2) {
        const RadFileEntry* e = a.find(name);
        const RadFileEntry* r = s.find(name);
        if (!e || !r || e->rank != 2) { std::fprintf(stderr, "missing %s\n", name); return 1; }
        const int64_t rows = e->shape[0], cols = e->shape[1];
        EncodedView v; view_of(a, *e, &v);
        std::vector<float> w((size_t)(rows * cols));
        std::string why;
        if (enc_decode_rows(v, 0, rows, w.data(), &why) < 0) { std::fprintf(stderr, "%s: %s\n", name, why.c_str()); return 1; }
        const uint16_t* src = (const uint16_t*)s.data(s.plane(*r, 0));
        std::vector<uint16_t> out(w.size());
        double num = 0, den = 0;
        for (size_t i = 0; i < w.size(); ++i) {
            uint32_t u; std::memcpy(&u, &w[i], 4);
            u += 0x7fff + ((u >> 16) & 1);                  /* round to nearest even */
            out[i] = (uint16_t)(u >> 16);
            const uint32_t t = (uint32_t)src[i] << 16; float x; std::memcpy(&x, &t, 4);
            num += (double)(w[i] - x) * (w[i] - x); den += (double)x * x;
        }
        const int64_t bytes = (int64_t)out.size() * 2;
        for (int64_t at = 0; at < bytes;) {
            const ssize_t k = ::pwrite(fd, (const char*)out.data() + at, (size_t)(bytes - at), off + at);
            if (k <= 0) return 1;
            at += k;
        }
        std::printf("%s %s rel_rms %.5f\n", name, enc_name(a.encoding(*e)).c_str(), std::sqrt(num / den));
        ++n;
    }
    ::fsync(fd); ::close(fd);
    std::printf("decoded %d tensors\n", n);
    return 0;
}
