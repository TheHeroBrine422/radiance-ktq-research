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
#pragma once
#include <stdint.h>
#ifdef __HIPCC__
#define P355_HD __host__ __device__ __forceinline__ constexpr
#else
#define P355_HD inline constexpr
#endif

enum P355Op : uint8_t { OP_NONE = 0, OP_ADDC, OP_FLIP, OP_XSR, OP_XSL, OP_ROT, OP_ADDSL, OP_REMAD, OP_XORS, OP_COUNT };
enum P355Term : uint8_t { TERM_BS = 0, TERM_PERM = 1 };

struct P355Step { uint8_t kind, a; uint32_t c; };
struct Prog {
  uint8_t V, I;                 // values per state (1 / 2), hash-input shift
  uint32_t A, B;                // the multiply-add (A < 2^24)
  P355Step op[3];
  uint8_t term;                 // TERM_BS / TERM_PERM
  uint32_t M;                   // BS: the byte mask; PERM: the selector mask (bytes 0 / 7: 3-bit fields or a constant T[0])
  uint32_t Tlo, Thi;            // PERM table T[0..3] = Tlo bytes, T[4..7] = Thi bytes (each byte <= 63)
};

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

// The 32-bit word whose bytes are summed (V = 1) or paired (V = 2). Pure function of s.
P355_HD uint32_t prog_word(const Prog& P, uint32_t s) {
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
  if (P.term == TERM_PERM) return p355_perm(P.Thi, P.Tlo, t & P.M);
  return t & P.M;
}

// Per-byte maxima of the word (what bytesum can reach) and the offsets.
P355_HD uint32_t prog_bytemax(const Prog& P, int i) {
  const uint32_t mb = (P.M >> (8 * i)) & 0xFF;
  if (P.term == TERM_BS) return mb;
  uint32_t m = 0;   // PERM: max of T over the selectors this byte can take (sel = field & mb, mb in {0, 7}: 0 -> T[0])
  for (uint32_t f = 0; f < 8; f++) {
    const uint32_t sel = f & mb;
    const uint32_t v = sel < 4 ? (P.Tlo >> (8 * sel)) & 0xFF : (P.Thi >> (8 * (sel - 4))) & 0xFF;
    if (v > m) m = v;
  }
  return m;
}
P355_HD uint32_t prog_bytemin(const Prog& P, int i) {
  if (P.term == TERM_BS) return 0;
  const uint32_t mb = (P.M >> (8 * i)) & 0xFF; uint32_t m = 255;
  for (uint32_t f = 0; f < 8; f++) {
    const uint32_t sel = f & mb;
    const uint32_t v = sel < 4 ? (P.Tlo >> (8 * sel)) & 0xFF : (P.Thi >> (8 * (sel - 4))) & 0xFF;
    if (v < m) m = v;
  }
  return m;
}
// V = 1: OFF = floor((min + max) / 2) of the byte sum. V = 2: per value (bytes 0 + 2, 1 + 3).
P355_HD int prog_off(const Prog& P, int v) {
  if (P.V == 1) {
    uint32_t lo = 0, hi = 0;
    for (int i = 0; i < 4; i++) { lo += prog_bytemin(P, i); hi += prog_bytemax(P, i); }
    return (int)((lo + hi) / 2);
  }
  const uint32_t lo = prog_bytemin(P, v) + prog_bytemin(P, v + 2), hi = prog_bytemax(P, v) + prog_bytemax(P, v + 2);
  return (int)((lo + hi) / 2);
}
P355_HD uint32_t p355_bytesum(uint32_t w) { return (w & 0xFF) + ((w >> 8) & 0xFF) + ((w >> 16) & 0xFF) + (w >> 24); }

// The value(s) of state s: q[0] (V = 1) or q[0], q[1] (V = 2). off[] from prog_off (hoisted by callers).
P355_HD void prog_q(const Prog& P, uint32_t s, const int* off, int* q) {
  const uint32_t w = prog_word(P, s);
  if (P.V == 1) { q[0] = (int)p355_bytesum(w) - off[0]; return; }
  q[0] = (int)((w & 0xFF) + ((w >> 16) & 0xFF)) - off[0];
  q[1] = (int)(((w >> 8) & 0xFF) + (w >> 24)) - off[1];
}

// Range check: every value within [-127, 127] by construction (byte extremes), PERM tables <= 63 a byte.
inline bool prog_valid(const Prog& P, int L) {
  if (P.V != 1 && P.V != 2) return false;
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
  if (P.term == TERM_PERM) {
    for (int i = 0; i < 4; i++) { const uint32_t mb = (P.M >> (8 * i)) & 0xFF; if (mb != 0 && mb != 7) return false; }
    for (int i = 0; i < 4; i++) if (((P.Tlo >> (8 * i)) & 0xFF) > 63 || ((P.Thi >> (8 * i)) & 0xFF) > 63) return false;
  }
  for (int v = 0; v < P.V; v++) {
    const int off = prog_off(P, v); int lo = 0, hi = 0;
    if (P.V == 1) for (int i = 0; i < 4; i++) { lo += (int)prog_bytemin(P, i); hi += (int)prog_bytemax(P, i); }
    else { lo = (int)(prog_bytemin(P, v) + prog_bytemin(P, v + 2)); hi = (int)(prog_bytemax(P, v) + prog_bytemax(P, v + 2)); }
    if (hi - off > 127 || lo - off < -127) return false;
  }
  return true;
}

// gfx1201 VALU per weight of the c1 byte-sum GEMV (hand count; the GPU bench is the arbiter). mad = 4.25:
// state extraction 1.25 (ubfe + a quarter alignbit), mad24 1, and 1, sudot4 1. V = 2: the per-state work is shared by two weights.
inline double prog_valu(const Prog& P) {
  double c = 1.25 + 1 + 1 + 1;
  for (int j = 0; j < 3; j++) {
    const P355Step o = P.op[j];
    switch (o.kind) {
      case OP_NONE: break;
      case OP_ADDSL: c += 1; break;
      case OP_FLIP: c += o.c == 0xFFFFFFFFu ? 2 : 3; break;
      default: c += 2; break;
    }
  }
  if (P.term == TERM_PERM) c += 1;
  return P.V == 2 ? c / 2 : c;
}
inline int prog_extra_ops(const Prog& P) {   // VALU a state beyond mad's 4.25 (integer)
  int c = 0;
  for (int j = 0; j < 3; j++) {
    const P355Step o = P.op[j];
    if (o.kind == OP_NONE) continue;
    c += o.kind == OP_ADDSL ? 1 : (o.kind == OP_FLIP && o.c != 0xFFFFFFFFu) ? 3 : 2;
  }
  return c + (P.term == TERM_PERM ? 1 : 0);
}

inline Prog prog_mad() {
  Prog P = {};
  P.V = 1; P.I = 0; P.A = 0xD0474Bu; P.B = 0x2545F491u; P.term = TERM_BS; P.M = 0x3F3F3F3Fu;
  return P;
}
