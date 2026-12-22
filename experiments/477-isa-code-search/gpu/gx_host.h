#pragma once
#include <vector>
#include <string>
#include <cstdint>
void gx_table(const std::string &ser, int L, std::vector<float> &v);                                         // a program's value table (core.h)
void gx_tiles(uint64_t seed, long first, int nt, std::vector<float> &x);                                     // the CPU tools' tiles: tile i of stream seed
double gx_scale(double K);
void gx_cpu(const std::vector<int16_t> &cb, double qs, int L, const char *pat, uint64_t seed, long first, int nt, double scale, double *D);   // exact, one tile a ring (lab484's lab_keff)
