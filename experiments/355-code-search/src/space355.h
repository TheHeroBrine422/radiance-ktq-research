// space355.h (w355) -- the searched space: op-sequence STRUCTURES (which ops in which slots, the terminal, V) and, per
// structure, the parameter sampler (discrete parameters by mixed radix so a structure's discrete grid can be swept
// exhaustively; multipliers / addends / tables drawn at random) and the local-search mutation.
//
// Structure id: v<V>-<term>-<op1>-<op2>-<op3>[-i]   e.g. v1-bs-flip-x-x-i  (x = empty slot; "-i" = the hash input drops the
// newest bits, s >> I, I >= 1, so ops that read s (addc / flip / xors) see bits the hash does not).
// Every structure with extra VALU (beyond mad's 4.25 a state) <= cap is enumerated (structures_all).
// w359 (run2): structures_run2 = every V = 2 / 4 structure with hand-count VALU a weight <= a cap (default 5.0), with W terminal
// words (id prefix v<V>w<W><kind>, e.g. v4w4madu-bs-x-x-x) and the LUT terminal (v2-lut-..., v4-lut-...). W = 1 ids are run1's.
#pragma once
#include "spec355.h"
#include <random>
#include <set>
#include <map>

struct Structure { uint8_t V, term; uint8_t ops[3]; bool shiftIn; uint8_t W = 0, wk = 0; };   // W, wk: w359 (0 = one word)

static inline int op_cost(int kind) { return kind == OP_NONE ? 0 : kind == OP_ADDSL ? 1 : 2; }   // FLIP with a partial mask +1 (sampler-dependent)
static inline bool op_reads_s(int kind) { return kind == OP_ADDC || kind == OP_FLIP || kind == OP_XORS; }

static const char* TERMNAME[3] = {"bs", "perm", "lut"};
static inline std::string struct_id(const Structure& S) {
  std::string s = "v" + std::to_string(S.V);
  if (S.W > 1) s += "w" + std::to_string(S.W) + WKNAME[S.wk];
  s += std::string("-") + TERMNAME[S.term];
  for (int j = 0; j < 3; j++) s += std::string("-") + (S.ops[j] == OP_NONE ? "x" : OPNAME[S.ops[j]]);
  if (S.shiftIn) s += "-i";
  return s;
}
static inline int struct_extra(const Structure& S) {
  int c = 0; for (int j = 0; j < 3; j++) c += op_cost(S.ops[j]);
  if (S.term == TERM_LUT) return c + 1;
  const int nw = S.W > 1 ? S.W : 1, per = S.term == TERM_PERM ? 3 : 2;
  return c + (S.term == TERM_PERM ? 1 : 0) + (nw - 1) * (per + prog_wk_cost(S.wk));
}
static inline double struct_valu(const Structure& S) { return (4.25 + struct_extra(S)) / S.V; }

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
// w359 run2: V in Vs, terminal words W (bs / perm; V = 2: 1..4, V = 4: 2..4 -- V = 4 with one word gives single-field (uniform /
// 8-level) values -- plus the no-op v4-bs-x-x-x as a control), every derivation kind, the LUT terminal (W = 1); ops as run1 (3
// slots, empty slots trail); kept when the structure's VALU a weight (the cheapest program of it) <= valu_max and its op cost
// <= opcap (V = 2 byte-sum / perm), opcap4 (V = 4 multi-word) or opcap_lut (LUT: the ops only shape the index map). Without the
// last two caps V = 4 has ~19,000 structures (op sequences up to cost 6 x 24 word layouts), almost all of them hash variants.
static inline std::vector<Structure> structures_run2(double valu_max = 5.0, int opcap = 6, bool v2 = true, bool v4 = true, int opcap4 = 2, int opcap_lut = 2) {
  std::vector<Structure> out;
  for (int V : {2, 4}) {
    if ((V == 2 && !v2) || (V == 4 && !v4)) continue;
    for (int term = 0; term < 3; term++)
      for (int W = 1; W <= (term == TERM_LUT ? 1 : 4); W++)
        for (int wk = (W > 1 ? 1 : 0); wk <= (W > 1 ? WK_COUNT - 1 : 0); wk++)
          for (int n = 0; n <= 3; n++) {
            int tot = 1; for (int j = 0; j < n; j++) tot *= OP_COUNT - 1;
            for (int code = 0; code < tot; code++) {
              Structure S = {(uint8_t)V, (uint8_t)term, {0, 0, 0}, false}; S.W = (uint8_t)(W > 1 ? W : 0); S.wk = (uint8_t)wk; int c = code, oc = 0;
              for (int j = 0; j < n; j++) { S.ops[j] = (uint8_t)(1 + c % (OP_COUNT - 1)); c /= OP_COUNT - 1; oc += op_cost(S.ops[j]); }
              if (V == 4 && W == 1 && term != TERM_LUT && !(term == TERM_BS && n == 0)) continue;
              const int cap = term == TERM_LUT ? opcap_lut : V == 4 ? opcap4 : opcap;
              if (oc > cap || struct_valu(S) > valu_max + 1e-9) continue;
              bool rs = false; for (int j = 0; j < 3; j++) rs |= op_reads_s(S.ops[j]);
              out.push_back(S);
              if (rs) { S.shiftIn = true; out.push_back(S); }
            }
          }
  }
  return out;
}
static inline bool struct_from_id(const std::string& id, Structure& S) {
  std::vector<std::string> f = split(id, '-');
  if (f.size() < 5 || f[0].size() < 2 || f[0][0] != 'v') return false;
  S = Structure{}; S.V = (uint8_t)atoi(f[0].c_str() + 1);
  const size_t wpos = f[0].find('w');
  if (wpos != std::string::npos) {
    S.W = (uint8_t)atoi(f[0].c_str() + wpos + 1); const std::string kn = f[0].substr(wpos + 2); int k = -1;
    for (int i = 1; i < WK_COUNT; i++) if (kn == WKNAME[i]) k = i;
    if (k < 0 || S.W < 2 || S.W > 4) return false;
    S.wk = (uint8_t)k;
  }
  if (f[1] == "bs") S.term = TERM_BS; else if (f[1] == "perm") S.term = TERM_PERM; else if (f[1] == "lut") S.term = TERM_LUT; else return false;
  for (int j = 0; j < 3; j++) { int k = -1; if (f[2 + j] == "x") k = 0; for (int i = 1; i < OP_COUNT; i++) if (f[2 + j] == OPNAME[i]) k = i; if (k < 0) return false; S.ops[j] = (uint8_t)k; }
  S.shiftIn = f.size() > 5 && f[5] == "i";
  return S.V == 1 || S.V == 2 || S.V == 4;
}
static inline Structure struct_of(const Prog& P) {
  Structure S = {P.V, P.term, {P.op[0].kind, P.op[1].kind, P.op[2].kind}, P.I > 0};
  if (prog_nw(P) > 1) { S.W = (uint8_t)prog_nw(P); S.wk = P.wk; }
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

// w359: byte-sum masks of one word of a W-word terminal (shared mask list; any W of them combine within the int8 range): each
// byte one field (w bits at shift p); value v's fields per word (bytes i = v mod V) have maxima summing to S_v with W S_v <= 254
// and W S_v >= 30. W = 1, V <= 2: run1's lists (bs_masks).
static inline std::vector<uint32_t> bs_masks_vw(int V, int W) {
  if (W <= 1 && V <= 2) return bs_masks(V);
  std::vector<uint32_t> fields; std::vector<int> fmax;
  for (int w = 0; w <= 8; w++) for (int p = 0; p + w <= 8; p++) { if (w == 0 && p > 0) continue; const uint32_t m = ((1u << w) - 1u) << p; fields.push_back(m); fmax.push_back((int)m); }
  std::set<uint32_t> out; const int nf = (int)fields.size();
  for (int a = 0; a < nf; a++) for (int b = 0; b < nf; b++) for (int c = 0; c < nf; c++) for (int d = 0; d < nf; d++) {
    const int f[4] = {fmax[a], fmax[b], fmax[c], fmax[d]}; bool ok = true;
    for (int v = 0; v < V && ok; v++) { int sv = 0; for (int i = v; i < 4; i += V) sv += f[i]; if (sv * W > 254 || sv * W < 30) ok = false; }
    if (ok) out.insert(fields[a] | fields[b] << 8 | fields[c] << 16 | fields[d] << 24);
  }
  return std::vector<uint32_t>(out.begin(), out.end());
}
static inline const std::vector<uint32_t>& masks_vw_cached(int V, int W) {
  static std::map<int, std::vector<uint32_t>> cache; const int key = V * 8 + (W > 1 ? W : 1);
  auto it = cache.find(key); if (it == cache.end()) it = cache.emplace(key, bs_masks_vw(V, W)).first;
  return it->second;
}
static inline const std::vector<uint32_t>& masks_cached(int V) { return masks_vw_cached(V, 1); }
static inline int lut_lb_min(int V) { (void)V; return 8; }
static inline int lut_lb_count(int V) { int n = 0; for (int b = 8; b <= 12; b++) if ((V << b) <= 4096) n++; return n; }   // table <= 4 KiB

// ---- discrete grid of a structure (mixed radix): I, per op (a, and for flip the mask / for addc the C style), terminal mask / selector
struct Radix { std::vector<int> r; long double size() const { long double s = 1; for (int x : r) s *= x; return s; } };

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
  const int nw = S.W > 1 ? S.W : 1;
  if (nw > 1) { if (S.wk == WK_MADH) R.r.push_back(8); else if (S.wk == WK_ROT) R.r.push_back(31); }   // w359: derivation shift
  if (S.term == TERM_BS) R.r.push_back((int)masks_vw_cached(S.V, nw).size());
  else if (S.term == TERM_PERM) { R.r.push_back(5); R.r.push_back(4); }   // selector variant, T style (gauss / power / random / symmetric)
  else { R.r.push_back(lut_lb_count(S.V)); R.r.push_back(25); }          // w359 LUT: index bits lb (8..), index shift 0..24 (lsh + lb <= 32)
  if (nw > 1 && S.term != TERM_LUT) R.r.push_back(2);                   // w359: words 1.. share word 0's mask / selector, or draw their own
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
  const int nw = S.W > 1 ? S.W : 1;
  if (nw > 1) {   // w359: word derivation
    P.W = (uint8_t)nw; P.wk = S.wk;
    if (S.wk == WK_MADH || S.wk == WK_ROT) P.wa = (uint8_t)(1 + d[k++]);
    if (S.wk != WK_ROT) for (int j = 1; j < nw; j++) { P.wA[j - 1] = (uint32_t)(g() & 0xFFFFFF) | 1u; P.wB[j - 1] = (uint32_t)g(); }
  }
  if (S.term == TERM_BS) {
    const std::vector<uint32_t>& ms = masks_vw_cached(S.V, nw);
    P.M = ms[d[k++]]; if (nw == 1 && prior && !prior->empty() && (double)(g() >> 11) * 0x1.0p-53 < pprior) P.M = (*prior)[g() % prior->size()];
    if (nw > 1) { const bool own = d[k++] != 0; for (int j = 1; j < nw; j++) P.Mw[j - 1] = own ? ms[g() % ms.size()] : P.M; }
  } else if (S.term == TERM_PERM) {
    P.M = PERM_SEL[d[k++]]; perm_table(g, d[k++], P.Tlo, P.Thi);
    if (nw > 1) { const bool own = d[k++] != 0; for (int j = 1; j < nw; j++) P.Mw[j - 1] = own ? PERM_SEL[g() % 5] : P.M; }
  } else { P.lb = (uint8_t)(lut_lb_min(S.V) + d[k++]); P.lsh = (uint8_t)d[k++]; }
  return P;
}
// Discrete key (which grid point a candidate is): the digits as text, for coverage counts.
static inline std::string discrete_key(const Prog& P) {
  char b[160]; std::string s = std::to_string(P.I);
  for (int j = 0; j < 3; j++) { snprintf(b, sizeof b, ".%d:%d:%x", P.op[j].kind, P.op[j].a, P.op[j].kind == OP_FLIP ? P.op[j].c : (P.op[j].kind == OP_ADDC ? (P.op[j].c & 0x3) : 0)); s += b; }
  snprintf(b, sizeof b, ".%x", P.M); s += b;
  if (prog_nw(P) > 1) { snprintf(b, sizeof b, ".w%d:%d:%d:%x:%x:%x", prog_nw(P), P.wk, P.wa, P.Mw[0], P.Mw[1], P.Mw[2]); s += b; }   // w359
  if (P.term == TERM_LUT) { snprintf(b, sizeof b, ".lut%d:%d", P.lb, P.lsh); s += b; }
  return s;
}

// Local-search move: one random parameter change (constants: 1-3 bit flips; shifts / bits +-1..3; mask: another valid mask
// sharing >= 2 bytes; PERM table: one entry +-1..4). Structure kept.
static inline Prog mutate_prog(const Prog& P0, std::mt19937_64& g, int L) {
  const int nw0 = prog_nw(P0); const int nx = (nw0 > 1 ? 3 : 0) + (P0.term == TERM_LUT ? 1 : 0);   // w359 moves (0 for run1's programs)
  for (int tries = 0; tries < 64; tries++) {
    Prog P = P0; const int nops = (P.op[0].kind != OP_NONE) + (P.op[1].kind != OP_NONE) + (P.op[2].kind != OP_NONE);
    const int what = (int)(g() % (4 + 2 * nops + nx));
    auto flipbits = [&](uint32_t& x, int width) { const int n = 1 + (int)(g() % 3); for (int i = 0; i < n; i++) x ^= 1u << (g() % width); };
    if (what >= 4 + 2 * nops) {   // w359: word constants / derivation shift / word masks; LUT index shift
      const int x = what - 4 - 2 * nops;
      if (nw0 > 1 && x == 0) { if (P.wk == WK_ROT) continue; const int j = (int)(g() % (nw0 - 1)); if (g() & 1) { flipbits(P.wA[j], 24); P.wA[j] |= 1u; } else flipbits(P.wB[j], 32); }
      else if (nw0 > 1 && x == 1) { if (P.wk != WK_MADH && P.wk != WK_ROT) continue; const int hi = P.wk == WK_MADH ? 8 : 31; P.wa = (uint8_t)std::max(1, std::min(hi, (int)P.wa + ((g() & 1) ? 1 : -1) * (1 + (int)(g() % 3)))); }
      else if (nw0 > 1 && x == 2) {
        const int j = 1 + (int)(g() % (nw0 - 1)); uint32_t& m = P.Mw[j - 1];
        if (P.term == TERM_PERM) m = PERM_SEL[g() % 5];
        else { const std::vector<uint32_t>& ms = masks_vw_cached(P.V, nw0); std::vector<uint32_t> near;
          for (uint32_t c : ms) { int same = 0; for (int i = 0; i < 4; i++) same += ((c >> (8 * i)) & 0xFF) == ((m >> (8 * i)) & 0xFF); if (same >= 3 && c != m) near.push_back(c); }
          if (near.empty()) continue; m = near[g() % near.size()]; }
      } else { const int nl = (int)P.lsh + ((g() & 1) ? 1 : -1) * (1 + (int)(g() % 3)); if (nl < 0 || nl + P.lb > 32) continue; P.lsh = (uint8_t)nl; }
    }
    else if (what == 0) { flipbits(P.A, 24); }
    else if (what == 1) { flipbits(P.B, 32); }
    else if (what == 2) {   // terminal
      if (P.term == TERM_LUT) continue;
      if (P.term == TERM_BS) {
        const std::vector<uint32_t>& ms = masks_vw_cached(P.V, nw0); std::vector<uint32_t> near;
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
