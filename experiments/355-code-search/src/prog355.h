#include <cstdlib>
// prog355.h (w355, INDEX #343) -- the decode-program space: a code is a short gfx1201 op sequence that maps a trellis
// state s (L <= 24 bits) to one or two int8-grid values. Plain C++ / HIP: the same function is the CPU reference, the
// enumerator's table builder and (with a constexpr Prog) the GPU bench's decode (gpu/bench355.hip), so a finalist is a
// code-gen parameter and the device result is checked byte for byte against this file.
//
// Program (all arithmetic mod 2^32):
//   u  = s >> I                                   hash input (I = 0..7; the dropped low bits are the newest trellis bits)
//   t  = u * A + B                                v_mad_u32_u24 (A < 2^24, u < 2^24)                         [1 VALU]
//   t  = op_j(t, s) for j = 0..2 (NONE or one of):
//     ADDC  a c : t += (s & (2^a - 1)) * c        new bits times a second multiplier (ubfe + v_mad_u32_u24)  [2]
//     FLIP  a c : t ^= -((s >> a) & 1) & c        sign / complement by one state bit (v_bfe_i32 + xor [+ and]) [2 | 3]
//     XSR   a   : t ^= t >> a                     (v_lshrrev + v_xor)                                         [2]
//     XSL   a   : t ^= t << a                     (v_lshlrev + v_xor)                                         [2]
//     ROT   a   : t ^= rotr(t, a)                 (v_alignbit + v_xor)                                        [2]
//     ADDSL a   : t += t << a                     (v_lshl_add_u32)                                            [1]
//     REMAD a c : t += bfe(t, a, 24) * c          (v_bfe_u32 + v_mad_u32_u24)                                 [2]
//     XORS  a   : t ^= s << a                     (v_lshlrev + v_xor)                                         [2]
//   terminal:
//     BS   M    : w = t & M                       byte-sum read: GEMV sudot4(w, x*0x01010101), prefill v_sad_u8 [1 + sum]
//     PERM M T  : w = perm(T, t & M)              v_perm_b32 LUT of 8 bytes T[0..7]; M selects 3-bit fields   [2 + sum]
//   V = 1: q  = bytesum(w) - OFF                  OFF = floor(bytesum(Mmax) / 2) (Mmax = per-byte maximum)
//   V = 2: q0 = byte0 + byte2 - OFF0, q1 = byte1 + byte3 - OFF1   (pair code: one state, two weights; sudot4(w, (x0, x1, x0, x1)))
// mad (production, common/ktqi_decode.h) = {V 1, I 0, A 0xD0474B, B 0x2545F491, no ops, BS 0x3F3F3F3F}: q = bytesum - 126.
// Values must lie in [-127, 127] (int8 compute everywhere; no wider-than-int8 codes, user 12-05): prog_valid() checks.
//
// w359 (INDEX #347) extensions -- multi-weight decodes; a zero-initialised extension keeps every run1 program unchanged:
//   V = 4: one state, four weights; value v reads byte v of every terminal word (V = 2: bytes v, v + 2; V = 1: all four).
//   W terminal words (1..4): word 0 = t (after the ops); word j >= 1 derives from u / the previous raw word by one kind:
//     MADU  w_j = u * A_j + B_j                       v_mad_u32_u24                                              [1]
//     MADT  w_j = (w_{j-1} mod 2^24) * A_j + B_j      v_mad_u32_u24 on the previous word (carry-nonlinear chain) [1]
//     MADH  w_j = ((w_{j-1} >> a) mod 2^24) * A_j + B_j   v_lshrrev / v_bfe + v_mad_u32_u24                       [2]
//     ROT   w_j = rotr(w_{j-1}, a)                    v_alignbit (new fields from the same bits)                  [1]
//   each word masked (BS: Mw) or perm'd (PERM: one table T, per-word selector); the GEMV runs one sudot4 a word against
//   (x0..x3) (V = 4), (x0, x1, x0, x1) (V = 2) or the broadcast (V = 1), accumulating: value v = sum over words of its bytes.
//   LUT terminal (lead 12-13, QTIP HYB-style): idx = (t >> lsh) & (2^lb - 1) indexes a fitted table of 2^lb entries x V int8
//     values (lb 8..12, table <= 4 KiB, kept in LDS): one v_bfe + one address op + one ds_read + one sudot4 a state. The
//     table is data (spec key F=, int8 [2^lb][V]); the program only defines the index map. Stored on the device as q + 128
//     bytes (offset 128) so the GEMV keeps mad's unsigned-word sudot4 + folded bias.
#pragma once
#include <stdint.h>
#ifdef __HIPCC__
#define P355_HD __host__ __device__ __forceinline__ constexpr
#else
#define P355_HD inline constexpr
#endif

enum P355Op : uint8_t { OP_NONE = 0, OP_ADDC, OP_FLIP, OP_XSR, OP_XSL, OP_ROT, OP_ADDSL, OP_REMAD, OP_XORS, OP_COUNT };
enum P355Term : uint8_t { TERM_BS = 0, TERM_PERM = 1, TERM_LUT = 2 };
enum P355Word : uint8_t { WK_NONE = 0, WK_MADU, WK_MADT, WK_MADH, WK_ROT, WK_COUNT };

struct P355Step { uint8_t kind, a; uint32_t c; };
struct Prog {
  uint8_t V, I;                 // values per state (1 / 2), hash-input shift
  uint32_t A, B;                // the multiply-add (A < 2^24)
  P355Step op[3];
  uint8_t term;                 // TERM_BS / TERM_PERM
  uint32_t M;                   // BS: the byte mask; PERM: the selector mask (bytes 0 / 7: 3-bit fields or a constant T[0])
  uint32_t Tlo, Thi;            // PERM table T[0..3] = Tlo bytes, T[4..7] = Thi bytes (each byte <= 63)
  // w359: zero = run1's single-word program
  uint8_t W;                    // terminal words 1..4 (0 means 1)
  uint8_t wk, wa;               // derivation of words 1..W-1 (P355Word) and its shift (MADH / ROT)
  uint32_t wA[3], wB[3];        // word j = 1..3 constants (MADU / MADT / MADH)
  uint32_t Mw[3];               // word j = 1..3 mask (BS) / selector (PERM)
  uint8_t lb, lsh;              // LUT terminal: idx = (t >> lsh) & (2^lb - 1)
};
P355_HD int prog_nw(const Prog& P) { return P.W ? P.W : 1; }
P355_HD uint32_t prog_mask(const Prog& P, int j) { return j == 0 ? P.M : P.Mw[j - 1]; }

P355_HD uint32_t p355_rotr(uint32_t x, int r) { r &= 31; return r ? (x >> r) | (x << (32 - r)) : x; }
P355_HD uint32_t p355_perm(uint32_t hi, uint32_t lo, uint32_t sel) {   // v_perm_b32 for selectors 0..7 (all this file emits)
#if defined(__HIP_DEVICE_COMPILE__)
  if (!__builtin_is_constant_evaluated()) return __builtin_amdgcn_perm(hi, lo, sel);   // one v_perm_b32 (the loop below is not matched)
#endif
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) {
    const uint32_t b = (sel >> (8 * i)) & 0xFF;
    const uint32_t v = b < 4 ? (lo >> (8 * b)) & 0xFF : (hi >> (8 * (b - 4))) & 0xFF;
    r |= v << (8 * i);
  }
  return r;
}

// t after the multiply-add and the ops (the hash). Pure function of s.
P355_HD uint32_t prog_hash(const Prog& P, uint32_t s) {
  const uint32_t u = (s >> P.I) & 0xFFFFFFu;
  uint32_t t = u * (P.A & 0xFFFFFFu) + P.B;
#ifdef __HIPCC__
#pragma unroll
#endif
  for (int j = 0; j < 3; j++) {
    const P355Step o = P.op[j];
    switch (o.kind) {
      case OP_ADDC: t += (s & ((1u << o.a) - 1u)) * (o.c & 0xFFFFFFu); break;
      case OP_FLIP: t ^= (0u - ((s >> o.a) & 1u)) & o.c; break;
      case OP_XSR: t ^= t >> o.a; break;
      case OP_XSL: t ^= t << o.a; break;
      case OP_ROT: t ^= p355_rotr(t, o.a); break;
      case OP_ADDSL: t += t << o.a; break;
      case OP_REMAD: t += ((t >> o.a) & 0xFFFFFFu) * (o.c & 0xFFFFFFu); break;
      case OP_XORS: t ^= s << o.a; break;
      default: break;
    }
  }
  return t;
}
// Raw word j >= 1 from u = s >> I and the previous raw word.
P355_HD uint32_t prog_wderive(const Prog& P, uint32_t s, uint32_t prev, int j) {
  const uint32_t u = (s >> P.I) & 0xFFFFFFu;
  switch (P.wk) {
    case WK_MADU: return u * (P.wA[j - 1] & 0xFFFFFFu) + P.wB[j - 1];
    case WK_MADT: return (prev & 0xFFFFFFu) * (P.wA[j - 1] & 0xFFFFFFu) + P.wB[j - 1];
    case WK_MADH: return ((prev >> P.wa) & 0xFFFFFFu) * (P.wA[j - 1] & 0xFFFFFFu) + P.wB[j - 1];
    case WK_ROT: return p355_rotr(prev, P.wa);
    default: return prev;
  }
}
// Terminal of one raw word: BS mask / PERM lookup.
P355_HD uint32_t prog_term(const Prog& P, uint32_t t, uint32_t M) {
  if (P.term == TERM_PERM) return p355_perm(P.Thi, P.Tlo, t & M);
  return t & M;
}
// The 32-bit word whose bytes are summed (V = 1) or paired (V = 2): word 0. LUT: the table index. Pure function of s.
P355_HD uint32_t prog_word(const Prog& P, uint32_t s) {
  const uint32_t t = prog_hash(P, s);
  if (P.term == TERM_LUT) return (t >> P.lsh) & ((1u << P.lb) - 1u);
  return prog_term(P, t, P.M);
}
// All W terminal words (non-LUT).
P355_HD void prog_words(const Prog& P, uint32_t s, uint32_t* w) {
  uint32_t t = prog_hash(P, s); w[0] = prog_term(P, t, P.M);
  for (int j = 1; j < prog_nw(P); j++) { t = prog_wderive(P, s, t, j); w[j] = prog_term(P, t, P.Mw[j - 1]); }
}
// Which value byte i of a word feeds (i mod V).
// Per-byte maxima of the word (what bytesum can reach) and the offsets.
P355_HD uint32_t prog_bytemax(const Prog& P, int i, int j = 0) {
  const uint32_t mb = (prog_mask(P, j) >> (8 * i)) & 0xFF;
  if (P.term == TERM_BS) return mb;
  uint32_t m = 0;   // PERM: max of T over the selectors this byte can take (sel = field & mb, mb in {0, 7}: 0 -> T[0])
  for (uint32_t f = 0; f < 8; f++) {
    const uint32_t sel = f & mb;
    const uint32_t v = sel < 4 ? (P.Tlo >> (8 * sel)) & 0xFF : (P.Thi >> (8 * (sel - 4))) & 0xFF;
    if (v > m) m = v;
  }
  return m;
}
P355_HD uint32_t prog_bytemin(const Prog& P, int i, int j = 0) {
  if (P.term == TERM_BS) return 0;
  const uint32_t mb = (prog_mask(P, j) >> (8 * i)) & 0xFF; uint32_t m = 255;
  for (uint32_t f = 0; f < 8; f++) {
    const uint32_t sel = f & mb;
    const uint32_t v = sel < 4 ? (P.Tlo >> (8 * sel)) & 0xFF : (P.Thi >> (8 * (sel - 4))) & 0xFF;
    if (v < m) m = v;
  }
  return m;
}
// V = 1: OFF = floor((min + max) / 2) of the byte sum. V = 2: per value (bytes 0 + 2, 1 + 3). w359: V = 4 byte v; summed over
// the W words. LUT: 128 (table bytes are q + 128).
P355_HD void prog_range(const Prog& P, int v, int& lo, int& hi) {
  lo = 0; hi = 0;
  for (int j = 0; j < prog_nw(P); j++)
    for (int i = v; i < 4; i += P.V) { lo += (int)prog_bytemin(P, i, j); hi += (int)prog_bytemax(P, i, j); }
}
P355_HD int prog_off(const Prog& P, int v) {
  if (P.term == TERM_LUT) return 128;
  int lo = 0, hi = 0; prog_range(P, v, lo, hi);
  return (lo + hi) / 2;
}
P355_HD uint32_t p355_bytesum(uint32_t w) { return (w & 0xFF) + ((w >> 8) & 0xFF) + ((w >> 16) & 0xFF) + (w >> 24); }

// The value(s) of state s: q[0..V-1]. off[] from prog_off (hoisted by callers). LUT: lut = the table bytes (q + 128, [2^lb][V]).
P355_HD void prog_q(const Prog& P, uint32_t s, const int* off, int* q, const uint8_t* lut = nullptr) {
  if (P.term == TERM_LUT) { const uint32_t idx = prog_word(P, s); for (int v = 0; v < P.V; v++) q[v] = (int)lut[idx * P.V + v] - off[v]; return; }
  if (prog_nw(P) == 1) {
    const uint32_t w = prog_word(P, s);
    if (P.V == 1) { q[0] = (int)p355_bytesum(w) - off[0]; return; }
    if (P.V == 2) { q[0] = (int)((w & 0xFF) + ((w >> 16) & 0xFF)) - off[0]; q[1] = (int)(((w >> 8) & 0xFF) + (w >> 24)) - off[1]; return; }
  }
  uint32_t w[4] = {0, 0, 0, 0}; prog_words(P, s, w);
  for (int v = 0; v < P.V; v++) {
    int a = 0;
    for (int j = 0; j < prog_nw(P); j++) for (int i = v; i < 4; i += P.V) a += (int)((w[j] >> (8 * i)) & 0xFF);
    q[v] = a - off[v];
  }
}

// Range check: every value within [-127, 127] by construction (byte extremes), PERM tables <= 63 a byte.
inline bool prog_valid(const Prog& P, int L) {
  if (P.V != 1 && P.V != 2 && P.V != 4) return false;
  if (P.A >= (1u << 24) || P.I > 7 || L - P.I > 24) return false;
  for (int j = 0; j < 3; j++) {
    const P355Step o = P.op[j];
    if (o.kind >= OP_COUNT) return false;
    if ((o.kind == OP_ADDC || o.kind == OP_REMAD) && o.c >= (1u << 24)) return false;
    if (o.kind == OP_ADDC && (o.a < 1 || o.a > 8)) return false;
    if ((o.kind == OP_XSR || o.kind == OP_XSL || o.kind == OP_ROT || o.kind == OP_ADDSL) && (o.a < 1 || o.a > 31)) return false;
    if (o.kind == OP_REMAD && (o.a < 1 || o.a > 31)) return false;
    if (o.kind == OP_FLIP && o.a >= 24) return false;
    if (o.kind == OP_XORS && o.a > 31) return false;
  }
  const int nw = prog_nw(P);
  if (nw < 1 || nw > 4) return false;
  if (nw > 1) {
    if (P.wk == WK_NONE || P.wk >= WK_COUNT || P.term == TERM_LUT) return false;
    if ((P.wk == WK_MADH && (P.wa < 1 || P.wa > 8)) || (P.wk == WK_ROT && (P.wa < 1 || P.wa > 31))) return false;
    for (int j = 1; j < nw; j++) if (P.wA[j - 1] >= (1u << 24)) return false;
  }
  if (P.term == TERM_LUT) {   // 4 KiB cap (search space); CS355_LUT_MAXLB=14 lifts it for the #355 table-size test (CPU keff / lutfit only)
    static const int maxlb = [] { const char* e = getenv("CS355_LUT_MAXLB"); return e ? atoi(e) : 12; }();
    return P.lb >= 8 && P.lb <= maxlb && P.lsh + P.lb <= 32 && ((P.V << P.lb) <= (4096 << (maxlb - 12)));
  }
  if (P.term > TERM_LUT) return false;
  if (P.term == TERM_PERM) {
    for (int j = 0; j < nw; j++) for (int i = 0; i < 4; i++) { const uint32_t mb = (prog_mask(P, j) >> (8 * i)) & 0xFF; if (mb != 0 && mb != 7) return false; }
    for (int i = 0; i < 4; i++) if (((P.Tlo >> (8 * i)) & 0xFF) > 63 || ((P.Thi >> (8 * i)) & 0xFF) > 63) return false;
  }
  for (int v = 0; v < P.V; v++) {
    const int off = prog_off(P, v); int lo = 0, hi = 0; prog_range(P, v, lo, hi);
    if (hi - off > 127 || lo - off < -127) return false;
  }
  return true;
}

// gfx1201 VALU per weight of the c1 byte-sum GEMV (hand count; the GPU bench is the arbiter). mad = 4.25:
// state extraction 1.25 (ubfe + a quarter alignbit), mad24 1, and 1, sudot4 1. V = 2 / 4: the per-state work is shared by V weights.
// w359: every extra terminal word costs its derivation (MADU / MADT / ROT 1, MADH 2) + and (+ perm) + sudot4; the LUT terminal
// costs bfe + address + sudot4 = 3 VALU (+ one LDS read a state, prog_lds) instead of and + sudot4 = 2.
inline int prog_wk_cost(int wk) { return wk == WK_MADH ? 2 : wk == WK_NONE ? 0 : 1; }
inline int prog_extra_ops(const Prog& P) {   // VALU a state beyond mad's 4.25 (integer)
  int c = 0;
  for (int j = 0; j < 3; j++) {
    const P355Step o = P.op[j];
    if (o.kind == OP_NONE) continue;
    c += o.kind == OP_ADDSL ? 1 : (o.kind == OP_FLIP && o.c != 0xFFFFFFFFu) ? 3 : 2;
  }
  if (P.term == TERM_LUT) return c + 1;
  const int nw = prog_nw(P), per = P.term == TERM_PERM ? 3 : 2;
  return c + (P.term == TERM_PERM ? 1 : 0) + (nw - 1) * (per + prog_wk_cost(P.wk));
}
inline double prog_valu(const Prog& P) { return (4.25 + prog_extra_ops(P)) / P.V; }
inline double prog_lds(const Prog& P) { return P.term == TERM_LUT ? 1.0 / P.V : 0.0; }   // LDS reads a weight

inline Prog prog_mad() {
  Prog P = {};
  P.V = 1; P.I = 0; P.A = 0xD0474Bu; P.B = 0x2545F491u; P.term = TERM_BS; P.M = 0x3F3F3F3Fu;
  return P;
}
