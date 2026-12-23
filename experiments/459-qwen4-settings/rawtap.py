#!/usr/bin/env python3
"""rawtap.py RADIANCE_TREE -- adds to the pr/calib-rows tree (2.9.0 base) a tap that streams every token's MoE input (bf16, [T, n_embd], corpus order) to RADIANCE_CALIB_RAW_DIR/blk_<L>.x.bin, rank 0 only.
Active only with RADIANCE_CALIB_ROWS > 0 and the directory set; the model's output is untouched."""
import sys
p = sys.argv[1] + "/arch/common/rad_block_moe_q.h"; s = open(p).read()
if "RADIANCE_CALIB_RAW_DIR" in s: print("patched before"); sys.exit()
head = "inline void MoeQ::calib_rows_pass(RadCtx* c_, int64_t r0, int64_t rows) const {\n    const int64_t k = c.top_k, E = g.n_embd, K = c.n_ff_exp;\n"
assert s.count(head) == 1
fn = '''/* w473: the MoE input of every token, streamed to disk (rank 0). */
inline void moe_raw_tap(RadCtx* c_, const void* dev, int64_t rows, int64_t E, int layer) {
    static const char* dir = std::getenv("RADIANCE_CALIB_RAW_DIR");
    if (!dir || !*dir || rad_rank(c_) != 0 || rows <= 0) return;
    static std::map<int, FILE*> files;
    static std::vector<uint16_t> host;
    FILE*& f = files[layer];
    if (!f) {
        char p[512]; std::snprintf(p, sizeof p, "%s/blk_%d.x.bin", dir, layer);
        f = std::fopen(p, "wb");
        if (!f) { std::fprintf(stderr, "radiance: raw tap: cannot open %s\\n", p); std::abort(); }
    }
    host.resize((size_t)(rows * E));
    const RadStream s = rad_stream(c_);
    if (rad_memcpy_async(host.data(), dev, rows * E * 2, s) < 0 || rad_stream_sync(s) < 0 ||
        std::fwrite(host.data(), 2, host.size(), f) != host.size() || std::fflush(f) != 0) {
        std::fprintf(stderr, "radiance: raw tap: layer %d failed\\n", layer); std::abort();
    }
}

'''
s = s.replace(head, fn + head + '    if (act_bf16()) moe_raw_tap(c_, static_cast<const uint8_t*>(rad_buf_ptr(c_, w.h.x)) + r0 * E * 2, rows, E, layer);\n')
i = s.index("#include"); s = s[:i] + "#include <map>\n#include <cstdlib>\n" + s[i:]
open(p, "w").write(s); print("patched")
