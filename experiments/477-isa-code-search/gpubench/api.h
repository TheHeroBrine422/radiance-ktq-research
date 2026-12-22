// CPU side of the benchmark: w490's own scoring code (core.h) and the exact encoder (trellis355.h), unedited.
#pragma once
#include <vector>
#include <cstdint>
#include <string>
struct GStep { uint32_t op, w0, w1, w2, k0, k1, k2, sel; };
struct GProg { uint32_t term, up, rev, tw, ts, n, pad0, pad1; GStep s[2]; };
struct Tabs { std::vector<uint32_t> st, str; std::vector<float> W, G, px, sh; float K[3], cd[3], cm[3]; int k[3], np[3]; std::vector<uint8_t> pa, pb; };   // pa / pb: 3 x 28 pairs for branches, then 3 x 28 for merges
void sc_init(Tabs &t);
void sc_random(int n, uint64_t seed, std::vector<GProg> &out);   // w490's random constants over a mix of two-step structures
double sc_cpu(int n, float *out);                                  // the first n of the last sc_random; seconds, one thread
void sc_table(const char *ser, int L, std::vector<float> &v);
double ex_cpu(int L, int K, const int16_t *cb, const float *x, int nt, float *D);   // two-pass exact tail-biting, 256 weights a tile; seconds, one thread
void ex_tiles(uint64_t seed, int nt, std::vector<float> &x);
