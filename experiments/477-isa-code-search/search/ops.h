// ops.h (w490, INDEX #477): gfx12 vector instructions as 32-bit functions of up to three sources, vectorised over an array of states.
// An operand is an array or a constant; 16-bit sources carry op_sel (packed ops: a half for each lane). One-lane 16-bit ops keep the other half of
// the register they write ("old").
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <immintrin.h>
typedef uint32_t u32; typedef uint64_t u64; typedef int32_t i32; typedef int64_t i64; typedef uint8_t u8; typedef uint16_t u16; typedef int16_t i16; typedef int8_t i8;
struct Opd { const u32 *p; u32 k; int sel; };                     // p == 0: the constant k. sel bit 0: half for the low lane, bit 1: half for the high lane
enum Ty { T32, T16, TPK, TF };                                     // T16: one lane + old; TPK: two lanes; TF: like T32 (float semantics)
// constant roles: M multiplier 32, m multiplier 24, h pair of 16-bit words, a addend / xor word, k mask, s shift count, w width, p v_perm selector, b rounding bits,
// d dot4 bytes, q clamp word, g float32, e pair of f16, x nothing
#define OPS(X) \
 X(ADD,T32,2,1,"aa") X(SUB,T32,2,0,"aa") X(MULLO24,T32,2,1,"mm") X(MULHI24,T32,2,1,"mm") X(MULI24,T32,2,1,"mm") X(MULHII24,T32,2,1,"mm") X(MULLO32,T32,2,1,"MM") X(MULHI32,T32,2,1,"MM") X(MULHII32,T32,2,1,"MM") \
 X(AND,T32,2,1,"kk") X(OR,T32,2,1,"kk") X(XOR,T32,2,1,"aa") X(SHL,T32,2,0,"as") X(SHR,T32,2,0,"as") X(ASR,T32,2,0,"as") X(MINU,T32,2,1,"qq") X(MAXU,T32,2,1,"qq") X(MINI,T32,2,1,"qq") X(MAXI,T32,2,1,"qq") \
 X(BFREV,T32,1,0,"x") X(CLZ,T32,1,0,"x") X(CTZ,T32,1,0,"x") X(CLS,T32,1,0,"x") X(BCNT,T32,2,0,"xa") X(SATPKU8,T32,1,0,"x") X(BFM,T32,2,0,"ws") X(CVTPKU16,T32,2,0,"qq") X(CVTPKI16,T32,2,0,"qq") \
 X(MAD24,T32,3,1,"mma") X(MADI24,T32,3,1,"mma") X(BFE,T32,3,0,"asw") X(BFEI,T32,3,0,"asw") X(BFI,T32,3,0,"kaa") X(LERP,T32,3,1,"aab") X(ALIGNBIT,T32,3,0,"aas") X(ALIGNBYTE,T32,3,0,"aas") \
 X(MIN3U,T32,3,1,"qqq") X(MAX3U,T32,3,1,"qqq") X(MED3U,T32,3,1,"qqq") X(MIN3I,T32,3,1,"qqq") X(MAX3I,T32,3,1,"qqq") X(MED3I,T32,3,1,"qqq") X(MAXMINU,T32,3,1,"qqq") X(MINMAXU,T32,3,1,"qqq") X(MAXMINI,T32,3,1,"qqq") X(MINMAXI,T32,3,1,"qqq") \
 X(SADU8,T32,3,1,"aaa") X(SADHIU8,T32,3,1,"aaa") X(SADU16,T32,3,1,"aaa") X(SADU32,T32,3,1,"aaa") X(MSADU8,T32,3,0,"aaa") X(XOR3,T32,3,1,"aaa") X(PERM,T32,3,0,"aap") X(XAD,T32,3,1,"aaa") X(LSHLADD,T32,3,0,"asa") X(ADDLSHL,T32,3,1,"aas") \
 X(ADD3,T32,3,1,"aaa") X(LSHLOR,T32,3,0,"ask") X(ANDOR,T32,3,1,"kkk") X(OR3,T32,3,1,"kkk") X(DOT4U,T32,3,1,"dda") X(DOT4I,T32,3,1,"dda") X(DOT4UI,T32,3,0,"dda") X(DOT8U,T32,3,1,"dda") X(DOT8I,T32,3,1,"dda") X(DOT8UI,T32,3,0,"dda") \
 X(MADU32U16,T16,3,1,"hha") X(MADI32I16,T16,3,1,"hha") \
 X(ADD16,T16,2,1,"hh") X(SUB16,T16,2,0,"hh") X(MUL16,T16,2,1,"hh") X(AND16,T16,2,1,"kk") X(OR16,T16,2,1,"kk") X(XOR16,T16,2,1,"hh") X(SHL16,T16,2,0,"hs") X(SHR16,T16,2,0,"hs") X(ASR16,T16,2,0,"hs") X(MINU16,T16,2,1,"hh") X(MAXU16,T16,2,1,"hh") X(MINI16,T16,2,1,"hh") X(MAXI16,T16,2,1,"hh") \
 X(MAD16,T16,3,1,"hhh") X(MIN3U16,T16,3,1,"hhh") X(MAX3U16,T16,3,1,"hhh") X(MED3U16,T16,3,1,"hhh") X(MED3I16,T16,3,1,"hhh") X(MIN3I16,T16,3,1,"hhh") X(MAX3I16,T16,3,1,"hhh") \
 X(PKMAD,TPK,3,1,"hhh") X(PKMUL,TPK,2,1,"hh") X(PKADD,TPK,2,1,"hh") X(PKSUB,TPK,2,0,"hh") X(PKSHL,TPK,2,0,"hs") X(PKSHR,TPK,2,0,"hs") X(PKASR,TPK,2,0,"hs") X(PKMINU,TPK,2,1,"hh") X(PKMAXU,TPK,2,1,"hh") X(PKMINI,TPK,2,1,"hh") X(PKMAXI,TPK,2,1,"hh") \
 X(PKADDF,TPK,2,1,"ee") X(PKMULF,TPK,2,1,"ee") X(PKFMAF,TPK,3,1,"eee") X(PKMINF,TPK,2,1,"ee") X(PKMAXF,TPK,2,1,"ee") X(DOT2F16,TF,3,1,"eeg") X(DOT2BF16,TF,3,1,"hhg") \
 X(ADDF,TF,2,1,"gg") X(MULF,TF,2,1,"gg") X(FMAF,TF,3,1,"ggg") X(FRACT,TF,1,0,"x") X(CVTFU32,TF,1,0,"x") X(CVTFI32,TF,1,0,"x") X(CVTUB0,TF,1,0,"x") X(CVTUB1,TF,1,0,"x") X(CVTUB2,TF,1,0,"x") X(CVTUB3,TF,1,0,"x") X(SINF,TF,1,0,"x") X(LOGF,TF,1,0,"x") X(EXPF,TF,1,0,"x") X(SQRTF,TF,1,0,"x") X(RCPF,TF,1,0,"x") X(LDEXPF,TF,2,0,"gs") X(FREXPM,TF,1,0,"x") X(FMAMIX,TF,3,1,"eee")
#define X(n, t, a, c, r) O_##n,
enum OpId { OPS(X) O_N };
#undef X
struct OpInfo { const char *n; Ty t; int ar; int comm; const char *role; };
#define X(n, t, a, c, r) {#n, t, a, c, r},
static const OpInfo OI[] = { OPS(X) };
#undef X
static inline u32 f2u(float f) { u32 u; memcpy(&u, &f, 4); return u; } static inline float u2f(u32 u) { float f; memcpy(&f, &u, 4); return f; }
static inline float h2f(u32 h) { return _cvtsh_ss((u16)h); } static inline u32 f2h(float f) { return _cvtss_sh(f, 0); }
template <class F> static inline void run3(F f, u32 *__restrict d, const Opd &A, const Opd &B, const Opd &C, int n) {
  const u32 *a = A.p, *b = B.p, *c = C.p; const u32 ka = A.k, kb = B.k, kc = C.k; const int m = (a ? 1 : 0) | (b ? 2 : 0) | (c ? 4 : 0);
#define L(x, y, z) for (int i = 0; i < n; i++) d[i] = f(x, y, z); break;
  switch (m) { case 0: L(ka, kb, kc) case 1: L(a[i], kb, kc) case 2: L(ka, b[i], kc) case 3: L(a[i], b[i], kc) case 4: L(ka, kb, c[i]) case 5: L(a[i], kb, c[i]) case 6: L(ka, b[i], c[i]) case 7: L(a[i], b[i], c[i]) }
#undef L
}
static inline u32 bs(u32 a, int j) { return a >> (8 * j) & 255; } static inline u32 adiff(u32 a, u32 b) { return a > b ? a - b : b - a; }
static inline i32 s24(u32 a) { return (i32)(a << 8) >> 8; } static inline i32 s16(u32 a) { return (i32)(a << 16) >> 16; }
static inline u32 rev32(u32 v) { v = (v >> 1 & 0x55555555) | (v & 0x55555555) << 1; v = (v >> 2 & 0x33333333) | (v & 0x33333333) << 2; v = (v >> 4 & 0x0F0F0F0F) | (v & 0x0F0F0F0F) << 4; v = (v >> 8 & 0x00FF00FF) | (v & 0x00FF00FF) << 8; return v >> 16 | v << 16; }
static inline u32 permb(u32 s0, u32 s1, u32 c) { u32 r = 0; for (int j = 0; j < 4; j++) { const u32 s = c >> (8 * j) & 255; u32 v; if (s < 4) v = s1 >> (8 * s) & 255; else if (s < 8) v = s0 >> (8 * (s - 4)) & 255; else if (s == 8) v = (s1 >> 15 & 1) * 255; else if (s == 9) v = (s1 >> 31) * 255; else if (s == 10) v = (s0 >> 15 & 1) * 255; else if (s == 11) v = (s0 >> 31) * 255; else v = s == 12 ? 0 : 255; r |= v << (8 * j); } return r; }
// execute one op. old: the register a one-lane 16-bit op writes into; dsel: the half it writes
static void exec(int op, u32 *__restrict d, const Opd &A, const Opd &B, const Opd &C, const u32 *old, int dsel, int n) {
#define R(e) run3([=](u32 a, u32 b, u32 c) -> u32 { (void)a; (void)b; (void)c; return e; }, d, A, B, C, n); break;
  const int al = (A.sel & 1) * 16, ah = (A.sel >> 1 & 1) * 16, bl = (B.sel & 1) * 16, bh = (B.sel >> 1 & 1) * 16, cl = (C.sel & 1) * 16, ch = (C.sel >> 1 & 1) * 16;
#define PK(e) run3([=](u32 a_, u32 b_, u32 c_) -> u32 { u32 r; { const u32 a = a_ >> al & 0xFFFF, b = b_ >> bl & 0xFFFF, c = c_ >> cl & 0xFFFF; (void)b; (void)c; r = (e) & 0xFFFF; } { const u32 a = a_ >> ah & 0xFFFF, b = b_ >> bh & 0xFFFF, c = c_ >> ch & 0xFFFF; (void)b; (void)c; r |= (u32)(e) << 16; } return r; }, d, A, B, C, n); break;
#define H1(e) run3([=](u32 a_, u32 b_, u32 c_) -> u32 { const u32 a = a_ >> al & 0xFFFF, b = b_ >> bl & 0xFFFF, c = c_ >> cl & 0xFFFF; (void)b; (void)c; return (e) & 0xFFFF; }, d, A, B, C, n); one = true; break;
  bool one = false;
  switch (op) {
    case O_ADD: R(a + b) case O_SUB: R(a - b) case O_MULLO24: R((a & 0xFFFFFF) * (b & 0xFFFFFF)) case O_MULHI24: R((u32)((u64)(a & 0xFFFFFF) * (b & 0xFFFFFF) >> 32)) case O_MULI24: R((u32)s24(a) * (u32)s24(b)) case O_MULHII24: R((u32)((i64)s24(a) * s24(b) >> 32))
    case O_MULLO32: R(a * b) case O_MULHI32: R((u32)((u64)a * b >> 32)) case O_MULHII32: R((u32)((i64)(i32)a * (i32)b >> 32)) case O_AND: R(a & b) case O_OR: R(a | b) case O_XOR: R(a ^ b)
    case O_SHL: R(a << (b & 31)) case O_SHR: R(a >> (b & 31)) case O_ASR: R((u32)((i32)a >> (b & 31))) case O_MINU: R(std::min(a, b)) case O_MAXU: R(std::max(a, b)) case O_MINI: R((u32)std::min((i32)a, (i32)b)) case O_MAXI: R((u32)std::max((i32)a, (i32)b))
    case O_BFREV: R(rev32(a)) case O_CLZ: R(a ? (u32)__builtin_clz(a) : ~0u) case O_CTZ: R(a ? (u32)__builtin_ctz(a) : ~0u) case O_CLS: R((a == 0 || a == ~0u) ? ~0u : (u32)__builtin_clz((i32)a < 0 ? ~a : a)) case O_BCNT: R((u32)__builtin_popcount(a) + b)
    case O_SATPKU8: R((u32)std::clamp(s16(a), 0, 255) | (u32)std::clamp((i32)a >> 16, 0, 255) << 8) case O_BFM: R(((1u << (a & 31)) - 1) << (b & 31)) case O_CVTPKU16: R(std::min(a, 65535u) | std::min(b, 65535u) << 16) case O_CVTPKI16: R(((u32)std::clamp((i32)a, -32768, 32767) & 0xFFFF) | (u32)std::clamp((i32)b, -32768, 32767) << 16)
    case O_MAD24: R((a & 0xFFFFFF) * (b & 0xFFFFFF) + c) case O_MADI24: R((u32)s24(a) * (u32)s24(b) + c) case O_BFE: R(a >> (b & 31) & ((1u << (c & 31)) - 1)) case O_BFEI: R((c & 31) == 0 ? 0u : (b & 31) + (c & 31) < 32 ? (u32)((i32)(a << ((32 - (b & 31) - (c & 31)) & 31)) >> ((32 - (c & 31)) & 31)) : (u32)((i32)a >> (b & 31)))
    case O_BFI: R((a & b) | (~a & c)) case O_LERP: R((((a & 255) + (b & 255) + (c & 1)) >> 1) | (((a >> 8 & 255) + (b >> 8 & 255) + (c >> 8 & 1)) >> 1) << 8 | (((a >> 16 & 255) + (b >> 16 & 255) + (c >> 16 & 1)) >> 1) << 16 | (((a >> 24) + (b >> 24) + (c >> 24 & 1)) >> 1) << 24)
    case O_ALIGNBIT: R((u32)(((u64)a << 32 | b) >> (c & 31))) case O_ALIGNBYTE: R((u32)(((u64)a << 32 | b) >> (8 * (c & 3))))
    case O_MIN3U: R(std::min(std::min(a, b), c)) case O_MAX3U: R(std::max(std::max(a, b), c)) case O_MED3U: R(std::max(std::min(a, b), std::min(std::max(a, b), c))) case O_MIN3I: R((u32)std::min(std::min((i32)a, (i32)b), (i32)c)) case O_MAX3I: R((u32)std::max(std::max((i32)a, (i32)b), (i32)c))
    case O_MED3I: R((u32)std::max(std::min((i32)a, (i32)b), std::min(std::max((i32)a, (i32)b), (i32)c))) case O_MAXMINU: R(std::min(std::max(a, b), c)) case O_MINMAXU: R(std::max(std::min(a, b), c)) case O_MAXMINI: R((u32)std::min(std::max((i32)a, (i32)b), (i32)c)) case O_MINMAXI: R((u32)std::max(std::min((i32)a, (i32)b), (i32)c))
    case O_SADU8: R(adiff(a & 255, b & 255) + adiff(a >> 8 & 255, b >> 8 & 255) + adiff(a >> 16 & 255, b >> 16 & 255) + adiff(a >> 24, b >> 24) + c) case O_SADHIU8: R(((adiff(a & 255, b & 255) + adiff(a >> 8 & 255, b >> 8 & 255) + adiff(a >> 16 & 255, b >> 16 & 255) + adiff(a >> 24, b >> 24)) << 16) + c)
    case O_SADU16: R(adiff(a & 0xFFFF, b & 0xFFFF) + adiff(a >> 16, b >> 16) + c) case O_SADU32: R(adiff(a, b) + c)
    case O_MSADU8: R(((b & 255) ? adiff(a & 255, b & 255) : 0) + ((b >> 8 & 255) ? adiff(a >> 8 & 255, b >> 8 & 255) : 0) + ((b >> 16 & 255) ? adiff(a >> 16 & 255, b >> 16 & 255) : 0) + ((b >> 24) ? adiff(a >> 24, b >> 24) : 0) + c)
    case O_XOR3: R(a ^ b ^ c) case O_XAD: R((a ^ b) + c) case O_LSHLADD: R((a << (b & 31)) + c) case O_ADDLSHL: R((a + b) << (c & 31)) case O_ADD3: R(a + b + c) case O_LSHLOR: R((a << (b & 31)) | c) case O_ANDOR: R((a & b) | c) case O_OR3: R(a | b | c)
    case O_PERM: if (!C.p) { u32 sh[4], m[4]; int w[4]; for (int j = 0; j < 4; j++) { const u32 s = C.k >> (8 * j) & 255; w[j] = s < 4 || s == 8 || s == 9 ? 1 : 0; m[j] = s < 8 ? 255 : 0; sh[j] = s < 8 ? 8 * (s & 3) : 0; } bool pl = true; for (int j = 0; j < 4; j++) pl &= m[j] != 0; if (pl) { const u32 w0 = w[0] ? ~0u : 0, w1 = w[1] ? ~0u : 0, w2 = w[2] ? ~0u : 0, w3 = w[3] ? ~0u : 0, s0 = sh[0], s1 = sh[1], s2 = sh[2], s3 = sh[3];
        run3([=](u32 a, u32 b, u32) -> u32 { return (((b & w0) | (a & ~w0)) >> s0 & 255) | (((b & w1) | (a & ~w1)) >> s1 & 255) << 8 | (((b & w2) | (a & ~w2)) >> s2 & 255) << 16 | (((b & w3) | (a & ~w3)) >> s3 & 255) << 24; }, d, A, B, C, n); break; } } R(permb(a, b, c))
    case O_DOT4U: R(bs(a, 0) * bs(b, 0) + bs(a, 1) * bs(b, 1) + bs(a, 2) * bs(b, 2) + bs(a, 3) * bs(b, 3) + c) case O_DOT4I: R((u32)((i8)a * (i8)b + (i8)(a >> 8) * (i8)(b >> 8) + (i8)(a >> 16) * (i8)(b >> 16) + (i8)(a >> 24) * (i8)(b >> 24)) + c)
    case O_DOT4UI: R((u32)((i32)bs(a, 0) * (i8)b + (i32)bs(a, 1) * (i8)(b >> 8) + (i32)bs(a, 2) * (i8)(b >> 16) + (i32)bs(a, 3) * (i8)(b >> 24)) + c)
#define NB(x, j) ((x) >> (4 * (j)) & 15)
#define NS(x, j) ((i32)((x) << (28 - 4 * (j))) >> 28)
#define S8(P, Q) (u32)(P(a, 0) * Q(b, 0) + P(a, 1) * Q(b, 1) + P(a, 2) * Q(b, 2) + P(a, 3) * Q(b, 3) + P(a, 4) * Q(b, 4) + P(a, 5) * Q(b, 5) + P(a, 6) * Q(b, 6) + P(a, 7) * Q(b, 7)) + c
    case O_DOT8U: R(S8(NB, NB)) case O_DOT8I: R(S8(NS, NS)) case O_DOT8UI: R(S8((i32)NB, NS))
    case O_MADU32U16: R((a >> al & 0xFFFF) * (b >> bl & 0xFFFF) + c) case O_MADI32I16: R((u32)(s16(a >> al) * s16(b >> bl)) + c)
    case O_ADD16: H1(a + b) case O_SUB16: H1(a - b) case O_MUL16: H1(a * b) case O_AND16: H1(a & b) case O_OR16: H1(a | b) case O_XOR16: H1(a ^ b) case O_SHL16: H1(a << (b & 15)) case O_SHR16: H1(a >> (b & 15)) case O_ASR16: H1((u32)(s16(a) >> (b & 15))) case O_MINU16: H1(std::min(a, b)) case O_MAXU16: H1(std::max(a, b)) case O_MINI16: H1((u32)std::min(s16(a), s16(b))) case O_MAXI16: H1((u32)std::max(s16(a), s16(b)))
    case O_MAD16: H1(a * b + c) case O_MIN3U16: H1(std::min(std::min(a, b), c)) case O_MAX3U16: H1(std::max(std::max(a, b), c)) case O_MED3U16: H1(std::max(std::min(a, b), std::min(std::max(a, b), c))) case O_MED3I16: H1((u32)std::max(std::min(s16(a), s16(b)), std::min(std::max(s16(a), s16(b)), s16(c)))) case O_MIN3I16: H1((u32)std::min(std::min(s16(a), s16(b)), s16(c))) case O_MAX3I16: H1((u32)std::max(std::max(s16(a), s16(b)), s16(c)))
    case O_PKMAD: PK(a * b + c) case O_PKMUL: PK(a * b) case O_PKADD: PK(a + b) case O_PKSUB: PK(a - b) case O_PKSHL: PK(a << (b & 15)) case O_PKSHR: PK(a >> (b & 15)) case O_PKASR: PK((u32)(s16(a) >> (b & 15))) case O_PKMINU: PK(std::min(a, b)) case O_PKMAXU: PK(std::max(a, b)) case O_PKMINI: PK((u32)std::min(s16(a), s16(b))) case O_PKMAXI: PK((u32)std::max(s16(a), s16(b)))
    case O_PKADDF: PK(f2h(h2f(a) + h2f(b))) case O_PKMULF: PK(f2h(h2f(a) * h2f(b))) case O_PKFMAF: PK(f2h(h2f(a) * h2f(b) + h2f(c))) case O_PKMINF: PK(f2h(fminf(h2f(a), h2f(b)))) case O_PKMAXF: PK(f2h(fmaxf(h2f(a), h2f(b))))
    case O_DOT2F16: R(f2u(h2f(a) * h2f(b) + h2f(a >> 16) * h2f(b >> 16) + u2f(c))) case O_DOT2BF16: R(f2u(u2f(a << 16) * u2f(b << 16) + u2f(a & 0xFFFF0000) * u2f(b & 0xFFFF0000) + u2f(c))) case O_FMAMIX: R(f2u(h2f(a >> al) * h2f(b >> bl) + h2f(c >> cl)))
    case O_ADDF: R(f2u(u2f(a) + u2f(b))) case O_MULF: R(f2u(u2f(a) * u2f(b))) case O_FMAF: R(f2u(u2f(a) * u2f(b) + u2f(c))) case O_FRACT: R(f2u(u2f(a) - floorf(u2f(a)))) case O_CVTFU32: R(f2u((float)a)) case O_CVTFI32: R(f2u((float)(i32)a)) case O_CVTUB0: R(f2u((float)bs(a, 0))) case O_CVTUB1: R(f2u((float)bs(a, 1))) case O_CVTUB2: R(f2u((float)bs(a, 2))) case O_CVTUB3: R(f2u((float)bs(a, 3)))
    case O_SINF: R(f2u(sinf(6.2831853f * u2f(a)))) case O_LOGF: R(f2u(log2f(u2f(a)))) case O_EXPF: R(f2u(exp2f(u2f(a)))) case O_SQRTF: R(f2u(sqrtf(u2f(a)))) case O_RCPF: R(f2u(1 / u2f(a))) case O_LDEXPF: R(f2u(ldexpf(u2f(a), std::clamp((i32)b, -200, 200)))) case O_FREXPM: R(f2u([](float x) { int e; return frexpf(x, &e); }(u2f(a))))
  }
  if (one) { if (dsel) for (int i = 0; i < n; i++) d[i] = (old[i] & 0xFFFF) | d[i] << 16; else for (int i = 0; i < n; i++) d[i] = (old[i] & 0xFFFF0000) | d[i]; }
#undef R
#undef PK
#undef H1
}
