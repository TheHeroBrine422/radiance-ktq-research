// space355.h (w355) -- the searched space: op-sequence STRUCTURES (which ops in which slots, the terminal, V) and, per
// structure, the parameter sampler (discrete parameters by mixed radix so a structure's discrete grid can be swept
// exhaustively; multipliers / addends / tables drawn at random) and the local-search mutation.
//
// Structure id: v<V>-<term>-<op1>-<op2>-<op3>[-i]   e.g. v1-bs-flip-x-x-i  (x = empty slot; "-i" = the hash input drops the
// newest bits, s >> I, I >= 1, so ops that read s (addc / flip / xors) see bits the hash does not).
// Every structure with extra VALU (beyond mad's 4.25 a state) <= cap is enumerated (structures_all).
#pragma once
#include "spec355.h"
#include <random>
#include <set>
#include <map>

struct Structure { uint8_t V, term; uint8_t ops[3]; bool shiftIn; };

static inline int op_cost(int kind) { return kind == OP_NONE ? 0 : kind == OP_ADDSL ? 1 : 2; }   // FLIP with a partial mask +1 (sampler-dependent)
static inline bool op_reads_s(int kind) { return kind == OP_ADDC || kind == OP_FLIP || kind == OP_XORS; }

static inline std::string struct_id(const Structure& S) {
  std::string s = "v" + std::to_string(S.V) + (S.term == TERM_BS ? "-bs" : "-perm");
  for (int j = 0; j < 3; j++) s += std::string("-") + (S.ops[j] == OP_NONE ? "x" : OPNAME[S.ops[j]]);
  if (S.shiftIn) s += "-i";
  return s;
}
static inline int struct_extra(const Structure& S) {
  int c = S.term == TERM_PERM ? 1 : 0; for (int j = 0; j < 3; j++) c += op_cost(S.ops[j]); return c;
}

// All structures with extra cost <= cap: op slots filled left to right (empty slots trail), any order of kinds.
static inline std::vector<Structure> structures_all(int cap, int maxV = 2) {
  std::vector<Structure> out;
  for (int V = 1; V <= maxV; V++)
    for (int term = 0; term < 2; term++)
      for (int n = 0; n <= 3; n++) {
        int tot = 1; for (int j = 0; j < n; j++) tot *= OP_COUNT - 1;
        for (int code = 0; code < tot; code++) {
          Structure S = {(uint8_t)V, (uint8_t)term, {0, 0, 0}, false}; int c = code;
          for (int j = 0; j < n; j++) { S.ops[j] = (uint8_t)(1 + c % (OP_COUNT - 1)); c /= OP_COUNT - 1; }
          if (struct_extra(S) > cap) continue;
          bool rs = false; for (int j = 0; j < 3; j++) rs |= op_reads_s(S.ops[j]);
          out.push_back(S);
          if (rs) { S.shiftIn = true; out.push_back(S); }
        }
      }
  return out;
}
static inline bool struct_from_id(const std::string& id, Structure& S) {
  std::vector<std::string> f = split(id, '-');
  if (f.size() < 5) return false;
  S = Structure{}; S.V = (uint8_t)atoi(f[0].c_str() + 1);
  if (f[1] == "bs") S.term = TERM_BS; else if (f[1] == "perm") S.term = TERM_PERM; else return false;
  for (int j = 0; j < 3; j++) { int k = -1; if (f[2 + j] == "x") k = 0; for (int i = 1; i < OP_COUNT; i++) if (f[2 + j] == OPNAME[i]) k = i; if (k < 0) return false; S.ops[j] = (uint8_t)k; }
  S.shiftIn = f.size() > 5 && f[5] == "i";
  return S.V == 1 || S.V == 2;
}
static inline Structure struct_of(const Prog& P) {
  Structure S = {P.V, P.term, {P.op[0].kind, P.op[1].kind, P.op[2].kind}, P.I > 0};
  return S;
}

// ---- terminal masks (byte-sum): byte fields (w bits at shift p, value = field * 2^p), all combos within the int8 range
static inline std::vector<uint32_t> bs_masks(int V) {
  std::vector<uint32_t> fields; std::vector<int> fmax;
  for (int w = 0; w <= 8; w++) for (int p = 0; p + w <= 8; p++) { if (w == 0 && p > 0) continue; const uint32_t m = ((1u << w) - 1u) << p; fields.push_back(m); fmax.push_back((int)m); }
  std::set<uint32_t> out;
  const int nf = (int)fields.size();
  for (int a = 0; a < nf; a++) for (int b = 0; b < nf; b++) for (int c = 0; c < nf; c++) for (int d = 0; d < nf; d++) {
    const int f[4] = {fmax[a], fmax[b], fmax[c], fmax[d]};
    int nz = 0; for (int i = 0; i < 4; i++) nz += f[i] > 0;
    if (V == 1) { const int sm = f[0] + f[1] + f[2] + f[3]; if (sm > 254 || nz < 2 || sm < 60) continue; }
    else { const int s0 = f[0] + f[2], s1 = f[1] + f[3]; if (s0 > 254 || s1 > 254 || s0 < 30 || s1 < 30) continue; }
    out.insert(fields[a] | fields[b] << 8 | fields[c] << 16 | fields[d] << 24);
  }
  return std::vector<uint32_t>(out.begin(), out.end());
}
static const uint32_t PERM_SEL[5] = {0x07070707u, 0x00070707u, 0x07000707u, 0x07070007u, 0x07070700u};
static const uint32_t FLIP_MASKS[16] = {0xFFFFFFFFu, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
                                        0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu, 0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0x3F3F3F3Fu};

// ---- discrete grid of a structure (mixed radix): I, per op (a, and for flip the mask / for addc the C style), terminal mask / selector
struct Radix { std::vector<int> r; long double size() const { long double s = 1; for (int x : r) s *= x; return s; } };
static inline const std::vector<uint32_t>& masks_cached(int V) { static std::vector<uint32_t> m1 = bs_masks(1), m2 = bs_masks(2); return V == 1 ? m1 : m2; }

static inline Radix struct_radix(const Structure& S) {
  Radix R;
  R.r.push_back(S.shiftIn ? 4 : 1);   // I = 1..4
  for (int j = 0; j < 3; j++) {
    switch (S.ops[j]) {
      case OP_NONE: break;
      case OP_ADDC: R.r.push_back(4); R.r.push_back(2); break;      // a = 1..4 bits, C style random / strided
      case OP_FLIP: R.r.push_back(16); R.r.push_back(16); break;    // bit 0..15, mask
      case OP_XORS: R.r.push_back(32); break;
      default: R.r.push_back(31); break;                            // shift 1..31
    }
  }
  if (S.term == TERM_BS) R.r.push_back((int)masks_cached(S.V).size());
  else { R.r.push_back(5); R.r.push_back(4); }   // selector variant, T style (gauss / power / random / symmetric)
  return R;
}

// Random 24-bit "strided" multiplier for addc: each byte of C a multiple of (64 >> a) (mod 256) -> the new bits step every
// 6-bit field by a stride (a comb in each field).
static inline uint32_t strided_c(std::mt19937_64& g, int a) {
  const int st = 64 >> std::min(a, 6); uint32_t c = 0;
  for (int i = 0; i < 3; i++) c |= (uint32_t)((st * (int)(g() % 256)) & 0xFF) << (8 * i);
  return c & 0xFFFFFF;
}
static inline void perm_table(std::mt19937_64& g, int style, uint32_t& lo, uint32_t& hi) {
  uint8_t T[8];
  std::uniform_real_distribution<double> U(0, 1);
  if (style == 2) { for (int i = 0; i < 8; i++) T[i] = (uint8_t)(g() % 64); }
  else {
    const double gam = 0.4 + 1.8 * U(g), h = 14 + 17.5 * U(g);
    for (int i = 0; i < 8; i++) {
      const double p = (i + 0.5) / 8, z = (style == 0) ? (p - 0.5) * 2 : (p < 0.5 ? -1 : 1) * pow(fabs(2 * p - 1), gam);
      double v = 31.5 + h * (style == 0 ? (z >= 0 ? 1 : -1) * pow(fabs(z), gam) : z);
      if (style != 3 && U(g) < 0.5) v += (double)((int)(g() % 5) - 2);
      T[i] = (uint8_t)std::max(0.0, std::min(63.0, round(v)));
    }
    if (style == 3) for (int i = 0; i < 4; i++) T[7 - i] = (uint8_t)(63 - T[i]);   // symmetric: T[7 - i] = 63 - T[i] (flip = antipode)
    if (style != 3 && U(g) < 0.3) std::shuffle(T, T + 8, g);
  }
  lo = T[0] | T[1] << 8 | T[2] << 16 | (uint32_t)T[3] << 24; hi = T[4] | T[5] << 8 | T[6] << 16 | (uint32_t)T[7] << 24;
}

// A hash input s >> I that drops bits no op reads makes states collide (a smaller code): shrink I to the dropped bits the
// ops cover (addc: bits [0, a); flip: bit a; xors: all), so every state bit reaches the value.
static inline void cover_fix(Prog& P) {
  uint32_t cov = 0;
  for (int j = 0; j < 3; j++) {
    const P355Step o = P.op[j];
    if (o.kind == OP_ADDC) cov |= (1u << o.a) - 1u;
    else if (o.kind == OP_FLIP && o.a < 31) cov |= 1u << o.a;
    else if (o.kind == OP_XORS) cov = 0xFFFFFFFFu;
  }
  int I = 0; while (I < P.I && ((cov >> I) & 1u)) I++;
  P.I = (uint8_t)I;
}

// Candidate from a structure: discrete digits from `idx` (exhaustive sweep) when idx >= 0, else random; constants random.
// prior (optional): byte-sum masks to draw from with probability pprior instead of the mask digit (the search driver's mask
// prior: the best masks of the exhaustive mask sweep, phase AM).
static inline Prog sample_prog(const Structure& S, std::mt19937_64& g, long long idx, const std::vector<uint32_t>* prior = nullptr, double pprior = 0) {
  const Radix R = struct_radix(S); std::vector<int> d(R.r.size());
  for (size_t i = 0; i < d.size(); i++) { if (idx >= 0) { d[i] = (int)(idx % R.r[i]); idx /= R.r[i]; } else d[i] = (int)(g() % R.r[i]); }
  Prog P = {}; size_t k = 0;
  P.V = S.V; P.I = (uint8_t)(S.shiftIn ? 1 + d[k] : 0); k++;
  P.A = (uint32_t)(g() & 0xFFFFFF) | 1u; P.B = (uint32_t)g(); int nflip = 0;
  for (int j = 0; j < 3; j++) {
    P355Step o = {S.ops[j], 0, 0};
    switch (S.ops[j]) {
      case OP_NONE: break;
      case OP_ADDC: o.a = (uint8_t)(S.shiftIn ? P.I + d[k++] : 1 + d[k++]); o.c = d[k++] ? strided_c(g, o.a) : (uint32_t)(g() & 0xFFFFFF); break;
      case OP_FLIP: o.a = (uint8_t)(S.shiftIn ? nflip++ : d[k]); k++; o.c = FLIP_MASKS[d[k++]]; break;   // shiftIn: flips take the dropped bits 0, 1, ..
      case OP_XORS: o.a = (uint8_t)d[k++]; break;
      case OP_REMAD: o.a = (uint8_t)(1 + d[k++]); o.c = (uint32_t)(g() & 0xFFFFFF); break;
      default: o.a = (uint8_t)(1 + d[k++]); break;
    }
    P.op[j] = o;
  }
  cover_fix(P);
  P.term = S.term;
  if (S.term == TERM_BS) { P.M = masks_cached(S.V)[d[k++]]; if (prior && !prior->empty() && (double)(g() >> 11) * 0x1.0p-53 < pprior) P.M = (*prior)[g() % prior->size()]; }
  else { P.M = PERM_SEL[d[k++]]; perm_table(g, d[k++], P.Tlo, P.Thi); }
  return P;
}
// Discrete key (which grid point a candidate is): the digits as text, for coverage counts.
static inline std::string discrete_key(const Prog& P) {
  char b[160]; std::string s = std::to_string(P.I);
  for (int j = 0; j < 3; j++) { snprintf(b, sizeof b, ".%d:%d:%x", P.op[j].kind, P.op[j].a, P.op[j].kind == OP_FLIP ? P.op[j].c : (P.op[j].kind == OP_ADDC ? (P.op[j].c & 0x3) : 0)); s += b; }
  snprintf(b, sizeof b, ".%x", P.M); s += b;
  return s;
}

// Local-search move: one random parameter change (constants: 1-3 bit flips; shifts / bits +-1..3; mask: another valid mask
// sharing >= 2 bytes; PERM table: one entry +-1..4). Structure kept.
static inline Prog mutate_prog(const Prog& P0, std::mt19937_64& g, int L) {
  for (int tries = 0; tries < 64; tries++) {
    Prog P = P0; const int nops = (P.op[0].kind != OP_NONE) + (P.op[1].kind != OP_NONE) + (P.op[2].kind != OP_NONE);
    const int what = (int)(g() % (4 + 2 * nops));
    auto flipbits = [&](uint32_t& x, int width) { const int n = 1 + (int)(g() % 3); for (int i = 0; i < n; i++) x ^= 1u << (g() % width); };
    if (what == 0) { flipbits(P.A, 24); }
    else if (what == 1) { flipbits(P.B, 32); }
    else if (what == 2) {   // terminal
      if (P.term == TERM_BS) {
        const std::vector<uint32_t>& ms = masks_cached(P.V); std::vector<uint32_t> near;
        for (uint32_t m : ms) { int same = 0; for (int i = 0; i < 4; i++) same += ((m >> (8 * i)) & 0xFF) == ((P.M >> (8 * i)) & 0xFF); if (same >= 3 && m != P.M) near.push_back(m); }
        if (near.empty()) continue;
        P.M = near[g() % near.size()];
      } else {
        const int i = (int)(g() % 8); uint32_t& w = i < 4 ? P.Tlo : P.Thi; const int sh = 8 * (i % 4);
        int v = (int)((w >> sh) & 0xFF) + (int)(g() % 9) - 4; v = std::max(0, std::min(63, v));
        w = (w & ~(0xFFu << sh)) | ((uint32_t)v << sh);
      }
    } else if (what == 3) { if (P.I == 0) continue; P.I = (uint8_t)std::max(1, std::min(4, (int)P.I + ((g() & 1) ? 1 : -1))); }
    else {
      int j = (what - 4) / 2, which = (what - 4) % 2, seen = -1;
      for (int t = 0; t < 3; t++) if (P.op[t].kind != OP_NONE && ++seen == j) { j = t; break; }
      P355Step& o = P.op[j];
      if (which == 0) {
        const int da = (int)(g() % 3) + 1, sg = (g() & 1) ? 1 : -1;
        int lo = 1, hi = 31; if (o.kind == OP_ADDC) { lo = 1; hi = 8; } if (o.kind == OP_FLIP) { lo = 0; hi = 15; } if (o.kind == OP_XORS) { lo = 0; hi = 31; }
        o.a = (uint8_t)std::max(lo, std::min(hi, (int)o.a + sg * da));
      } else {
        if (o.kind == OP_ADDC || o.kind == OP_REMAD) flipbits(o.c, 24);
        else if (o.kind == OP_FLIP) o.c = FLIP_MASKS[g() % 16];
        else continue;
      }
    }
    cover_fix(P);
    if (prog_valid(P, L) && P.I == P0.I) return P;   // keep the structure (an I that collapses to 0 changes it)
  }
  return P0;
}
