// bench355.hip (w355, INDEX #343) -- gfx1201 microbench of decode programs (src/prog355.h) vs mad, in four model kernels:
//   c1       byte-sum GEMV, 1 activation row     (V = 1: sudot4(word, x * 0x01010101); V = 2: sudot4(word, (x0, x1, x0, x1)))
//   c8       the same, 8 rows (one decode, eight dots)
//   prefill  decode a 64 x 64 weight tile to int8 in LDS (v_sad_u8 / pair add), then v_wmma_i32_16x16x16_iu8 against a
//            64-row activation tile (M = 512 rows, K loop in the workgroup)
//   moe      c1 on 8 experts of a small shape at once (grid.z = expert): the launch / occupancy-bound shape
// Codes are compile-time (codes_gen.h from codegen355.py): the decode is prog_word(P, s) on a constexpr Prog, folded to
// straight-line code; mad is code 0 and every time is reported next to mad's in the same run.
// Weights: one MSB-first bit stream a row (row-major along k), 64 positions = 32 K bits = KM (= 2K) words, the rate pattern
// of src/spec355.h (K.5: KA, KA + 1 alternating), word w of row n at codes[w * N + n] (coalesced across a wave's rows);
// the state of position p is the 16 stream bits ending at its end bit (bits before the row start read 0). This is a model of
// the production layout (ktqi's 256-weight tile rings), with the same per-weight decode work; a finalist that wins here is
// confirmed in keptn's kernels (README: the ktqi_mad_hash drop-in).
// Checks (always run first): device decode == host prog_word on all 65536 states, a small GEMV (1 / 8 rows) and a small
// prefill tile GEMM == host integer references, for every code and rate. A failed check stops the run (exit 1).
//   hipcc --offload-arch=gfx1201 -O3 -std=c++20 -I. bench355.hip -o bench355   (build.sh)
//   ./bench355 [reps=50] [benches=c1,c8,prefill,moe] [Ks=2,2.5,3,3.5,4,5] [out=FILE.jsonl]
// w359 (INDEX #347): V = 4 (one state -> four weights, 4K bits a state, sudot4 against (x0, x1, x2, x3)), W terminal words (one
// sudot4 each, accumulated; prefill adds the words -- per-value byte sums <= 254 never carry -- and packs), and the LUT terminal:
// the code's table (2^lb x V int8, <= 4 KiB, stored q + 128) is copied from global memory into LDS by every workgroup (GEMV and
// prefill: the prefill's LDS tiles share the LDS with it) and read once a state (ds_read_b32 V = 4 / ds_read_u16 V = 2).
// The table check compares every state's values (all words / the LUT entry) with the host's prog_q.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <utility>
#include <iterator>
#include "codes_gen.h"

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

// ------------------------------------------------------------------ stream geometry (host + device)
// End bit (exclusive, from the 64-block start) of V = 1 position i at rate KM / 2; of V = 2 state j (2 weights, KM bits).
__host__ __device__ constexpr int end_bit(int KM, int V, int i) {
  if (V == 4) return (i + 1) * 2 * KM;
  if (V == 2) return (i + 1) * KM;
  if (KM % 2 == 0) return (i + 1) * (KM / 2);
  const int KA = KM / 2, pairs = (i + 1) / 2;
  return pairs * (2 * KA + 1) + ((i + 1) % 2) * KA;
}
// The 16-bit state ending at bit e of the block, from ext[0] = the previous word, ext[1..KM] = the block's words.
template <int E>
__device__ __forceinline__ uint32_t state_at(const uint32_t* ext) {
  constexpr int B0 = E + 16, wa = B0 / 32, sh = B0 % 32;
  if constexpr (sh + 16 <= 32) return __builtin_amdgcn_ubfe(ext[wa], 16 - sh, 16);
  else return __builtin_amdgcn_alignbit(ext[wa], ext[wa + 1], 48 - sh) & 0xFFFFu;
}
static uint32_t host_state(const uint32_t* words, int64_t nwords_row_stride, int n, int64_t e) {   // e: end bit in the row stream
  auto bit = [&](int64_t b) -> uint32_t { if (b < 0) return 0; const uint32_t w = words[(b / 32) * nwords_row_stride + n]; return (w >> (31 - (b % 32))) & 1u; };
  uint32_t s = 0; for (int64_t b = e - 16; b < e; b++) s = (s << 1) | bit(b);
  return s;
}

// ------------------------------------------------------------------ decode table check
template <class C> __global__ void k_table(int32_t* out, const uint8_t* lut) {
  constexpr Prog P = C::P; const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
  int off[4] = {prog_off(P, 0), P.V > 1 ? prog_off(P, 1) : 0, P.V > 2 ? prog_off(P, 2) : 0, P.V > 2 ? prog_off(P, 3) : 0}, q[4] = {0, 0, 0, 0};
  prog_q(P, s, off, q, lut);
  for (int v = 0; v < 4; v++) out[4 * s + v] = q[v];
}
// w359: the code's LUT in LDS (32-bit words; one dummy word for programs)
template <class C> constexpr int lut_words() { return C::lut_bytes ? C::lut_bytes / 4 : 1; }
template <class C> __device__ __forceinline__ void load_lut(uint32_t* tab, const uint32_t* lut, int tid, int nthr) {
  if constexpr (C::lut_bytes > 0) { for (int i = tid; i < C::lut_bytes / 4; i += nthr) tab[i] = lut[i]; }
}
// The decode word(s) of one state and their sudot4s (V weights): BS / PERM: W words; LUT: the table entry.
template <class C, int ROWS, class XF>
__device__ __forceinline__ void state_dot(uint32_t s, const uint32_t* tab, int32_t* acc, XF xw) {
  constexpr Prog P = C::P;
  if constexpr (P.term == TERM_LUT) {
    const uint32_t idx = prog_word(P, s);   // #355: V = 1 LUT = one q + 128 byte (lane 0) a state
    const uint32_t w = P.V == 4 ? tab[idx] : P.V == 2 ? (uint32_t)((const uint16_t*)tab)[idx] : (uint32_t)((const uint8_t*)tab)[idx];
#pragma unroll
    for (int r = 0; r < ROWS; r++) acc[r] = __builtin_amdgcn_sudot4(false, (int)w, true, xw(r), acc[r], false);
  } else {
    uint32_t w[4]; prog_words(P, s, w);
#pragma unroll
    for (int j = 0; j < prog_nw(P); j++)
#pragma unroll
      for (int r = 0; r < ROWS; r++) acc[r] = __builtin_amdgcn_sudot4(false, (int)w[j], true, xw(r), acc[r], false);
  }
}

// ------------------------------------------------------------------ GEMV (c1 / c8 / moe)
// grid (N / 256, Kd / KC, experts), block 256. xb: [rows][Kd] (V = 1) or [rows][Kd / 2] (V = 2) int32 activation words.
template <class C, int KM, int ROWS, int KC>
__global__ __launch_bounds__(256) void k_gemv(const uint32_t* __restrict__ codes, const int32_t* __restrict__ xb, int32_t* __restrict__ out,
                                               int N, int Kd, size_t estride, const uint32_t* __restrict__ lut) {
  constexpr Prog P = C::P; constexpr int V = P.V, XW = KC / V;   // activation words a chunk a row
  __shared__ int32_t xs[ROWS][XW];
  __shared__ uint32_t tab[lut_words<C>()];
  load_lut<C>(tab, lut, threadIdx.x, 256);
  const int e = blockIdx.z; codes += e * estride; out += (size_t)e * ROWS * N;
  const int n = blockIdx.x * 256 + threadIdx.x, z = blockIdx.y;
  for (int i = threadIdx.x; i < ROWS * XW; i += 256) { const int r = i / XW, c = i % XW; xs[r][c] = xb[(size_t)r * (Kd / V) + (size_t)z * XW + c]; }
  __syncthreads();
  const int64_t w0 = (int64_t)z * (KC / 64) * KM;
  uint32_t ext[KM + 1];
  ext[0] = z ? codes[(w0 - 1) * N + n] : 0u;
  int32_t acc[ROWS] = {};
  uint32_t nxt[KM];
#pragma unroll
  for (int j = 0; j < KM; j++) nxt[j] = codes[(w0 + j) * N + n];
  for (int b = 0; b < KC / 64; b++) {
#pragma unroll
    for (int j = 0; j < KM; j++) ext[1 + j] = nxt[j];
    if (b + 1 < KC / 64) {
#pragma unroll
      for (int j = 0; j < KM; j++) nxt[j] = codes[(w0 + (int64_t)(b + 1) * KM + j) * N + n];
    }
    constexpr int NS = 64 / V;
    [&]<int... I>(std::integer_sequence<int, I...>) {
      ([&] {
        state_dot<C, ROWS>(state_at<end_bit(KM, V, I)>(ext), tab, acc, [&](int r) { return xs[r][b * NS + I]; });
      }(), ...);
    }(std::make_integer_sequence<int, NS>{});
    ext[0] = ext[KM];
  }
#pragma unroll
  for (int r = 0; r < ROWS; r++) atomicAdd(&out[(size_t)r * N + n], acc[r]);
}

// ------------------------------------------------------------------ prefill tile: decode to int8 in LDS + WMMA iu8
typedef int i2v __attribute__((ext_vector_type(2)));
typedef int i8v __attribute__((ext_vector_type(8)));
constexpr int PT = 64, PITCH = 80;   // tile 64 (n) x 64 (m), k step 64; LDS row pitch (bytes)

// w359: the summed word(s) of one state (BS / PERM: the W terminal words added -- per-value byte sums <= 254 never carry; LUT: the entry)
template <class C>
__device__ __forceinline__ uint32_t state_sum(uint32_t s, const uint32_t* tab) {
  constexpr Prog P = C::P;
  if constexpr (P.term == TERM_LUT) { const uint32_t idx = prog_word(P, s); return P.V == 4 ? tab[idx] : P.V == 2 ? (uint32_t)((const uint16_t*)tab)[idx] : (uint32_t)((const uint8_t*)tab)[idx]; }
  else { uint32_t w[4]; prog_words(P, s, w); uint32_t t = w[0];
#pragma unroll
    for (int j = 1; j < prog_nw(P); j++) t += w[j];
    return t; }
}
template <class C, int KM, int H>
__device__ __forceinline__ void decode_half(const uint32_t* ext, uint8_t* dst, const uint32_t* tab) {   // 32 positions of one row -> int8 bytes
  constexpr Prog P = C::P; constexpr int V = P.V;
  constexpr int off0 = prog_off(P, 0), off1 = V >= 2 ? prog_off(P, 1) : 0;
  uint32_t pk[8] = {};
  if constexpr (V == 4) {   // 8 states x 4 values: bytes q_v + 128 (LUT: stored so)
    constexpr uint32_t bias = P.term == TERM_LUT ? 0u : (uint32_t)((128 - prog_off(P, 0)) | (128 - prog_off(P, 1)) << 8 | (128 - prog_off(P, 2)) << 16 | (128 - prog_off(P, 3)) << 24);
    [&]<int... I>(std::integer_sequence<int, I...>) {
      ([&] { pk[I] = state_sum<C>(state_at<end_bit(KM, 4, 8 * H + I)>(ext), tab) + bias; }(), ...);
    }(std::make_integer_sequence<int, 8>{});
  } else if constexpr (P.term == TERM_LUT && V == 1) {   // #355 V = 1 LUT: one q + 128 byte a state
    [&]<int... I>(std::integer_sequence<int, I...>) {
      ([&] { pk[I / 4] |= (state_sum<C>(state_at<end_bit(KM, 1, 32 * H + I)>(ext), tab) & 0xFFu) << (8 * (I % 4)); }(), ...);
    }(std::make_integer_sequence<int, 32>{});
  } else if constexpr (P.term == TERM_LUT) {   // V = 2 LUT: the entry's two bytes are q + 128 already
    [&]<int... I>(std::integer_sequence<int, I...>) {
      ([&] { pk[I / 2] |= (state_sum<C>(state_at<end_bit(KM, 2, 16 * H + I)>(ext), tab) & 0xFFFFu) << (16 * (I % 2)); }(), ...);
    }(std::make_integer_sequence<int, 16>{});
  } else if constexpr (V == 1) {
    static_assert(prog_nw(P) == 1, "V = 1 multi-word prefill not built");
    [&]<int... I>(std::integer_sequence<int, I...>) {
      ([&] {
        const uint32_t w = prog_word(P, state_at<end_bit(KM, 1, 32 * H + I)>(ext));
        const uint32_t q = __builtin_amdgcn_sad_u8(w, 0u, (uint32_t)(128 - off0)) & 0xFF;   // q + 128
        pk[I / 4] |= q << (8 * (I % 4));
      }(), ...);
    }(std::make_integer_sequence<int, 32>{});
  } else {
    [&]<int... I>(std::integer_sequence<int, I...>) {
      ([&] {
        const uint32_t w = state_sum<C>(state_at<end_bit(KM, 2, 16 * H + I)>(ext), tab);
        const uint32_t t = w + (w >> 16) + (uint32_t)((128 - off0) | ((128 - off1) << 8));   // bytes: q0 + 128, q1 + 128
        pk[I / 2] |= (t & 0xFFFFu) << (16 * (I % 2));
      }(), ...);
    }(std::make_integer_sequence<int, 16>{});
  }
#pragma unroll
  for (int j = 0; j < 8; j++) ((uint32_t*)dst)[j] = pk[j] ^ 0x80808080u;
}

// grid (N / 64, M / 64), block 128 (4 waves). A: int8 [M][Kd]; out: int32 [M][N].
template <class C, int KM>
__global__ __launch_bounds__(128) void k_prefill(const uint32_t* __restrict__ codes, const int8_t* __restrict__ A, int32_t* __restrict__ out, int N, int M, int Kd,
                                                  const uint32_t* __restrict__ lut) {
  __shared__ __attribute__((aligned(16))) uint8_t Bt[PT * PITCH], At[PT * PITCH];
  __shared__ uint32_t tab[lut_words<C>()];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  load_lut<C>(tab, lut, tid, 128);
  if constexpr (C::lut_bytes > 0) __syncthreads();
  const int n0 = blockIdx.x * PT, m0 = blockIdx.y * PT;
  const int h = wave >> 1, nrow = n0 + 32 * (wave & 1) + lane;   // wave-uniform half h: rows 32 (wave & 1) + lane
  i8v acc[4] = {};
  uint32_t prev = 0;
  for (int kb = 0; kb < Kd / 64; kb++) {
    uint32_t ext[KM + 1]; ext[0] = prev;
#pragma unroll
    for (int j = 0; j < KM; j++) ext[1 + j] = codes[((int64_t)kb * KM + j) * N + nrow];
    prev = ext[KM];
    uint8_t* dst = Bt + (nrow - n0) * PITCH + 32 * h;
    if (h == 0) decode_half<C, KM, 0>(ext, dst, tab); else decode_half<C, KM, 1>(ext, dst, tab);
    {   // activation tile: 64 rows x 64 bytes, 32 bytes a thread
      const int r = tid >> 1, c = 32 * (tid & 1);
      const uint4* src = (const uint4*)(A + (size_t)(m0 + r) * Kd + (size_t)kb * 64 + c);
      uint4* d = (uint4*)(At + r * PITCH + c); d[0] = src[0]; d[1] = src[1];
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      const uint2 av = *(const uint2*)(At + (16 * wave + (lane & 15)) * PITCH + 16 * kk + 8 * (lane >> 4));
      i2v a; a[0] = (int)av.x; a[1] = (int)av.y;
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const uint2 bv = *(const uint2*)(Bt + (16 * nt + (lane & 15)) * PITCH + 16 * kk + 8 * (lane >> 4));
        i2v b; b[0] = (int)bv.x; b[1] = (int)bv.y;
        acc[nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc[nt], false);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int nt = 0; nt < 4; nt++)
#pragma unroll
    for (int j = 0; j < 8; j++) out[(size_t)(m0 + 16 * wave + 8 * (lane >> 4) + j) * N + n0 + 16 * nt + (lane & 15)] = acc[nt][j];
}

// ------------------------------------------------------------------ #355 packed GEMV (V = 1): decode 64 weights to int8 once, then one sudot4 per FOUR weights a row
// xp: [rows][Kd / 4] int32 words (x0, x1, x2, x3). out = sum q x exactly (signed q, no offset to fold).
template <class C, int KM, int ROWS, int KC>
__global__ __launch_bounds__(256) void k_gemvp(const uint32_t* __restrict__ codes, const int32_t* __restrict__ xp, int32_t* __restrict__ out,
                                                int N, int Kd, size_t estride, const uint32_t* __restrict__ lut) {
  static_assert(C::P.V == 1, "packed GEMV: V = 1 codes");
  constexpr int XW = KC / 4;
  __shared__ int32_t xs[ROWS][XW];
  __shared__ uint32_t tab[lut_words<C>()];
  load_lut<C>(tab, lut, threadIdx.x, 256);
  const int e = blockIdx.z; codes += e * estride; out += (size_t)e * ROWS * N;
  const int n = blockIdx.x * 256 + threadIdx.x, z = blockIdx.y;
  for (int i = threadIdx.x; i < ROWS * XW; i += 256) { const int r = i / XW, c = i % XW; xs[r][c] = xp[(size_t)r * (Kd / 4) + (size_t)z * XW + c]; }
  __syncthreads();
  const int64_t w0 = (int64_t)z * (KC / 64) * KM;
  uint32_t ext[KM + 1];
  ext[0] = z ? codes[(w0 - 1) * N + n] : 0u;
  int32_t acc[ROWS] = {};
  uint32_t nxt[KM];
#pragma unroll
  for (int j = 0; j < KM; j++) nxt[j] = codes[(w0 + j) * N + n];
  for (int b = 0; b < KC / 64; b++) {
#pragma unroll
    for (int j = 0; j < KM; j++) ext[1 + j] = nxt[j];
    if (b + 1 < KC / 64) {
#pragma unroll
      for (int j = 0; j < KM; j++) nxt[j] = codes[(w0 + (int64_t)(b + 1) * KM + j) * N + n];
    }
    uint32_t q[16];
    decode_half<C, KM, 0>(ext, (uint8_t*)q, tab); decode_half<C, KM, 1>(ext, (uint8_t*)(q + 8), tab);
#pragma unroll
    for (int j = 0; j < 16; j++)
#pragma unroll
      for (int r = 0; r < ROWS; r++) acc[r] = __builtin_amdgcn_sudot4(true, (int)q[j], true, xs[r][b * 16 + j], acc[r], false);
    ext[0] = ext[KM];
  }
#pragma unroll
  for (int r = 0; r < ROWS; r++) atomicAdd(&out[(size_t)r * N + n], acc[r]);
}

// ------------------------------------------------------------------ host side
struct Opt { int reps = 50; std::vector<std::string> benches = {"c1", "c8", "prefill", "moe"}; std::vector<double> Ks = {2, 2.5, 3, 3.5, 4, 5}; std::string out = "bench355.jsonl"; };
static std::mt19937_64 rng(355);
constexpr int KC = 512;   // GEMV k chunk a workgroup (K split = Kd / KC); 256 where Kd % 512 != 0

static std::vector<uint32_t> rand_words(size_t n) { std::vector<uint32_t> v(n); for (auto& x : v) x = (uint32_t)rng(); return v; }

template <class C> static int host_q(uint32_t s, int v) {
  constexpr Prog P = C::P; int off[4] = {prog_off(P, 0), P.V > 1 ? prog_off(P, 1) : 0, P.V > 2 ? prog_off(P, 2) : 0, P.V > 2 ? prog_off(P, 3) : 0}, q[4];
  prog_q(P, s, off, q, C::lut); return q[v];
}

// Host decode of row n position p: state j = p / V (64 / V states a 64-block), value p mod V.
template <class C> static int host_val(const uint32_t* words, int N, int n, int KM, int64_t p) {
  constexpr Prog P = C::P; constexpr int V = P.V, NS = 64 / V;
  const int64_t j = p / V; const int64_t e = 32 * KM * (j / NS) + end_bit(KM, V, (int)(j % NS)); return host_q<C>(host_state(words, N, n, e), (int)(p % V));
}
// the code's LUT on the device (nullptr for programs), uploaded once
template <class C> static const uint32_t* dev_lut() {
  if constexpr (C::lut_bytes == 0) return nullptr;
  else { static uint32_t* d = nullptr; if (!d) { HC(hipMalloc(&d, C::lut_bytes)); HC(hipMemcpy(d, C::lut, C::lut_bytes, hipMemcpyHostToDevice)); } return d; }
}
static int32_t xword(int x) { const uint32_t b = (uint8_t)(int8_t)x; return (int32_t)(b * 0x01010101u); }

template <class C, int KM, int ROWS>
static void launch_gemv(const uint32_t* dcodes, const int32_t* dxb, int32_t* dout, int N, int Kd, int E, size_t estride, hipStream_t st) {
  if (Kd % KC == 0) hipLaunchKernelGGL((k_gemv<C, KM, ROWS, KC>), dim3(N / 256, Kd / KC, E), dim3(256), 0, st, dcodes, dxb, dout, N, Kd, estride, dev_lut<C>());
  else hipLaunchKernelGGL((k_gemv<C, KM, ROWS, 256>), dim3(N / 256, Kd / 256, E), dim3(256), 0, st, dcodes, dxb, dout, N, Kd, estride, dev_lut<C>());   // Kd % 256 == 0 (moe_down 768)
}

template <class C, int KM, int ROWS>
static void launch_gemvp(const uint32_t* dcodes, const int32_t* dxp, int32_t* dout, int N, int Kd, int E, size_t estride, hipStream_t st) {
  if constexpr (C::P.V == 1) {
    if (Kd % KC == 0) hipLaunchKernelGGL((k_gemvp<C, KM, ROWS, KC>), dim3(N / 256, Kd / KC, E), dim3(256), 0, st, dcodes, dxp, dout, N, Kd, estride, dev_lut<C>());
    else hipLaunchKernelGGL((k_gemvp<C, KM, ROWS, 256>), dim3(N / 256, Kd / 256, E), dim3(256), 0, st, dcodes, dxp, dout, N, Kd, estride, dev_lut<C>());
  }
}
template <class C, int KM>
static void launch_rows(bool packed, int rows, const uint32_t* c, const int32_t* x, int32_t* o, int N, int Kd, int E, size_t W) {
  if (packed) { if (rows == 4) launch_gemvp<C, KM, 4>(c, x, o, N, Kd, E, W, 0); else if (rows == 8) launch_gemvp<C, KM, 8>(c, x, o, N, Kd, E, W, 0); else launch_gemvp<C, KM, 16>(c, x, o, N, Kd, E, W, 0); }
  else { if (rows == 1) launch_gemv<C, KM, 1>(c, x, o, N, Kd, E, W, 0); else if (rows == 4) launch_gemv<C, KM, 4>(c, x, o, N, Kd, E, W, 0); else if (rows == 8) launch_gemv<C, KM, 8>(c, x, o, N, Kd, E, W, 0); else launch_gemv<C, KM, 16>(c, x, o, N, Kd, E, W, 0); }
}

// The activation words for V: [rows][Kd] (x * 0x01010101), [rows][Kd / 2] ((x0, x1, x0, x1)) or [rows][Kd / 4] ((x0, x1, x2, x3)); also returns x.
static void make_x(int V, int rows, int Kd, std::vector<int32_t>& xb, std::vector<int>& x) {
  x.resize((size_t)rows * Kd); for (auto& v : x) v = (int)(rng() % 255) - 127;
  xb.resize((size_t)rows * Kd / V);
  for (int r = 0; r < rows; r++) for (int k = 0; k < Kd / V; k++) {
    if (V == 1) xb[(size_t)r * Kd + k] = xword(x[(size_t)r * Kd + k]);
    else if (V == 4) { uint32_t w = 0; for (int i = 0; i < 4; i++) w |= (uint32_t)(uint8_t)(int8_t)x[(size_t)r * Kd + 4 * k + i] << (8 * i); xb[(size_t)r * (Kd / 4) + k] = (int32_t)w; }
    else { const uint32_t a = (uint8_t)(int8_t)x[(size_t)r * Kd + 2 * k], b = (uint8_t)(int8_t)x[(size_t)r * Kd + 2 * k + 1]; xb[(size_t)r * (Kd / 2) + k] = (int32_t)(a | b << 8 | a << 16 | b << 24); }
  }
}

template <class C, int KM>
static bool check_code_rate(FILE* log) {
  constexpr Prog P = C::P; bool ok = true;
  // GEMV, 1 and 8 rows: out = sum_k S_k x_k (byte sums, the offset folded on the host)
  const int N = 512, Kd = 1024; const size_t W = (size_t)Kd * KM / 64 * N;
  std::vector<uint32_t> words = rand_words(W);
  uint32_t* dc; HC(hipMalloc(&dc, W * 4)); HC(hipMemcpy(dc, words.data(), W * 4, hipMemcpyHostToDevice));
  for (int rows : {1, 8}) {
    std::vector<int32_t> xb; std::vector<int> x; make_x(P.V, rows, Kd, xb, x);
    int32_t *dx, *dout; HC(hipMalloc(&dx, xb.size() * 4)); HC(hipMalloc(&dout, (size_t)rows * N * 4));
    HC(hipMemcpy(dx, xb.data(), xb.size() * 4, hipMemcpyHostToDevice)); HC(hipMemset(dout, 0, (size_t)rows * N * 4));
    if (rows == 1) launch_gemv<C, KM, 1>(dc, dx, dout, N, Kd, 1, 0, 0); else launch_gemv<C, KM, 8>(dc, dx, dout, N, Kd, 1, 0, 0);
    HC(hipDeviceSynchronize());
    std::vector<int32_t> got((size_t)rows * N); HC(hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost));
    int bad = 0;
    for (int r = 0; r < rows; r++) for (int n = 0; n < N; n++) {
      int64_t ref = 0, sx[4] = {0, 0, 0, 0};
      for (int k = 0; k < Kd; k++) { ref += (int64_t)host_val<C>(words.data(), N, n, KM, k) * x[(size_t)r * Kd + k]; sx[k % P.V] += x[(size_t)r * Kd + k]; }
      int64_t bias = 0; for (int v = 0; v < P.V; v++) bias += (int64_t)prog_off(P, v) * sx[v];
      if ((int64_t)got[(size_t)r * N + n] - bias != ref) bad++;
    }
    if (bad) { ok = false; fprintf(log, "CHECK FAIL gemv rows %d KM %d %s: %d / %d outputs differ\n", rows, KM, C::spec, bad, rows * N); }
    HC(hipFree(dx)); HC(hipFree(dout));
  }
  if constexpr (P.V == 1) for (int rows : {4, 8, 16}) {   // #355 packed GEMV
    std::vector<int32_t> xb; std::vector<int> x; make_x(4, rows, Kd, xb, x);
    int32_t *dx, *dout; HC(hipMalloc(&dx, xb.size() * 4)); HC(hipMalloc(&dout, (size_t)rows * N * 4));
    HC(hipMemcpy(dx, xb.data(), xb.size() * 4, hipMemcpyHostToDevice)); HC(hipMemset(dout, 0, (size_t)rows * N * 4));
    launch_rows<C, KM>(true, rows, dc, dx, dout, N, Kd, 1, 0); HC(hipDeviceSynchronize());
    std::vector<int32_t> got((size_t)rows * N); HC(hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost));
    int bad = 0;
    for (int r = 0; r < rows; r++) for (int n = 0; n < N; n++) { int64_t ref = 0; for (int k = 0; k < Kd; k++) ref += (int64_t)host_val<C>(words.data(), N, n, KM, k) * x[(size_t)r * Kd + k]; if (got[(size_t)r * N + n] != ref) bad++; }
    if (bad) { ok = false; fprintf(log, "CHECK FAIL packed gemv rows %d KM %d %s: %d / %d outputs differ\n", rows, KM, C::spec, bad, rows * N); }
    HC(hipFree(dx)); HC(hipFree(dout));
  }
  HC(hipFree(dc));
  // prefill: N 128, M 64, Kd 256
  { const int Np = 128, Mp = 64, Kp = 256; const size_t Wp = (size_t)Kp * KM / 64 * Np;
    std::vector<uint32_t> wp = rand_words(Wp); std::vector<int8_t> A((size_t)Mp * Kp); for (auto& v : A) v = (int8_t)((int)(rng() % 255) - 127);
    uint32_t* dc2; int8_t* dA; int32_t* dO; HC(hipMalloc(&dc2, Wp * 4)); HC(hipMalloc(&dA, A.size())); HC(hipMalloc(&dO, (size_t)Mp * Np * 4));
    HC(hipMemcpy(dc2, wp.data(), Wp * 4, hipMemcpyHostToDevice)); HC(hipMemcpy(dA, A.data(), A.size(), hipMemcpyHostToDevice));
    hipLaunchKernelGGL((k_prefill<C, KM>), dim3(Np / PT, Mp / PT), dim3(128), 0, 0, dc2, dA, dO, Np, Mp, Kp, dev_lut<C>()); HC(hipDeviceSynchronize());
    std::vector<int32_t> got((size_t)Mp * Np); HC(hipMemcpy(got.data(), dO, got.size() * 4, hipMemcpyDeviceToHost));
    std::vector<int> Wq((size_t)Np * Kp); for (int n = 0; n < Np; n++) for (int k = 0; k < Kp; k++) Wq[(size_t)n * Kp + k] = host_val<C>(wp.data(), Np, n, KM, k);
    int bad = 0; for (int m = 0; m < Mp; m++) for (int n = 0; n < Np; n++) { int64_t r = 0; for (int k = 0; k < Kp; k++) r += (int64_t)A[(size_t)m * Kp + k] * Wq[(size_t)n * Kp + k]; if (r != got[(size_t)m * Np + n]) bad++; }
    if (bad) { ok = false; fprintf(log, "CHECK FAIL prefill KM %d %s: %d / %d outputs differ\n", KM, C::spec, bad, Mp * Np); }
    HC(hipFree(dc2)); HC(hipFree(dA)); HC(hipFree(dO)); }
  return ok;
}

template <class C>
static bool check_table(FILE* log) {
  int32_t* d; HC(hipMalloc(&d, 65536 * 16)); hipLaunchKernelGGL((k_table<C>), dim3(256), dim3(256), 0, 0, d, (const uint8_t*)dev_lut<C>()); HC(hipDeviceSynchronize());
  std::vector<int32_t> h(65536 * 4); HC(hipMemcpy(h.data(), d, 65536 * 16, hipMemcpyDeviceToHost)); HC(hipFree(d));
  int bad = 0; for (uint32_t s = 0; s < 65536; s++) for (int v = 0; v < C::P.V; v++) bad += h[4 * s + v] != host_q<C>(s, v);
  if (bad) fprintf(log, "CHECK FAIL decode table %s: %d / 65536 states differ\n", C::spec, bad);
  return bad == 0;
}

struct Shape { const char* name; int N, Kd, E; };
static const Shape GEMV_SHAPES[] = {{"gate_up", 34816, 5120, 1}, {"down", 5120, 17408, 1}, {"qkv", 8192, 5120, 1}};
static const Shape MOE_SHAPES[] = {{"moe_gate_up", 1536, 2048, 8}, {"moe_down", 2048, 768, 8}};
static const Shape PREFILL_SHAPES[] = {{"pf_gate_up", 34816, 5120, 512}, {"pf_down", 5120, 17408, 512}};

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

template <class C, int KM>
static void bench_code_rate(const Opt& o, FILE* out) {
  constexpr Prog P = C::P; const double K = KM / 2.0;
  hipEvent_t e0, e1; HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
  auto has = [&](const char* b) { return std::find(o.benches.begin(), o.benches.end(), b) != o.benches.end(); };
  auto emit = [&](const char* bench, const Shape& s, double us, double bytes) {
    fprintf(out, "{\"spec\":\"%s\",\"lut_bytes\":%d,\"bench\":\"%s\",\"K\":%g,\"shape\":\"%s\",\"N\":%d,\"Kd\":%d,\"E\":%d,\"us\":%.3f,\"code_GBps\":%.1f}\n", C::spec, C::lut_bytes, bench, K, s.name, s.N, s.Kd, s.E, us, bytes / us * 1e-3);
    fflush(out);
  };
  for (const char* bench : {"c1", "c4", "c8", "c16", "c4p", "c8p", "c16p", "moe"}) {
    if (!has(bench)) continue;
    const bool moe = !strcmp(bench, "moe"), packed = bench[strlen(bench) - 1] == 'p';
    if (packed && P.V != 1) continue;
    const int rows = moe ? 1 : atoi(bench + 1);
    for (const Shape& s : (moe ? std::vector<Shape>(std::begin(MOE_SHAPES), std::end(MOE_SHAPES)) : std::vector<Shape>(std::begin(GEMV_SHAPES), std::end(GEMV_SHAPES)))) {
      const size_t W = (size_t)s.Kd * KM / 64 * s.N, per = W * s.E;
      const int copies = (int)std::max<size_t>(2, (768ull << 20) / (per * 4) + 1);   // rotate >= 768 MB so the 64 MB Infinity Cache does not serve the weights
      uint32_t* dc; HC(hipMalloc(&dc, per * 4 * copies)); HC(hipMemset(dc, 0x5A, per * 4 * copies));
      std::vector<int32_t> xb; std::vector<int> x; make_x(packed ? 4 : P.V, rows, s.Kd, xb, x);
      int32_t *dx, *dout; HC(hipMalloc(&dx, xb.size() * 4)); HC(hipMalloc(&dout, (size_t)rows * s.N * s.E * 4)); HC(hipMemcpy(dx, xb.data(), xb.size() * 4, hipMemcpyHostToDevice));
      auto run = [&](int i) {
        const uint32_t* c = dc + (size_t)(i % copies) * per;
        launch_rows<C, KM>(packed, rows, c, dx, dout, s.N, s.Kd, s.E, W);
      };
      for (int i = 0; i < 5; i++) run(i);
      std::vector<double> t;
      for (int b = 0; b < 5; b++) { HC(hipEventRecord(e0)); for (int i = 0; i < o.reps; i++) run(i); HC(hipEventRecord(e1)); HC(hipEventSynchronize(e1)); float ms; HC(hipEventElapsedTime(&ms, e0, e1)); t.push_back(ms * 1e3 / o.reps); }
      emit(bench, s, median(t), (double)per * 4);
      HC(hipFree(dc)); HC(hipFree(dx)); HC(hipFree(dout));
    }
  }
  if (has("prefill")) for (const Shape& s : PREFILL_SHAPES) {
    const int M = s.E; const size_t W = (size_t)s.Kd * KM / 64 * s.N;
    uint32_t* dc; int8_t* dA; int32_t* dO; HC(hipMalloc(&dc, W * 4)); HC(hipMemset(dc, 0x5A, W * 4)); HC(hipMalloc(&dA, (size_t)M * s.Kd)); HC(hipMemset(dA, 3, (size_t)M * s.Kd)); HC(hipMalloc(&dO, (size_t)M * s.N * 4));
    auto run = [&] { hipLaunchKernelGGL((k_prefill<C, KM>), dim3(s.N / PT, M / PT), dim3(128), 0, 0, dc, dA, dO, s.N, M, s.Kd, dev_lut<C>()); };
    run(); std::vector<double> t; const int reps = std::max(3, o.reps / 10);
    for (int b = 0; b < 5; b++) { HC(hipEventRecord(e0)); for (int i = 0; i < reps; i++) run(); HC(hipEventRecord(e1)); HC(hipEventSynchronize(e1)); float ms; HC(hipEventElapsedTime(&ms, e0, e1)); t.push_back(ms * 1e3 / reps); }
    emit("prefill", s, median(t), (double)W * 4);
    HC(hipFree(dc)); HC(hipFree(dA)); HC(hipFree(dO));
  }
  HC(hipEventDestroy(e0)); HC(hipEventDestroy(e1));
}

template <class C>
static bool run_code(const Opt& o, FILE* out, bool& ok) {
  ok &= check_table<C>(stderr);
  for (double K : o.Ks) {
    const int KM = (int)(K * 2 + 0.5);
    if (C::P.V >= 2 && KM > 8) continue;   // pair / V = 4 codes: K <= 4 (V = 4: 4K <= 16 bits a state)
    bool r = true;
    switch (KM) {
#define CASE(km) case km: r = check_code_rate<C, km>(stderr); if (r) bench_code_rate<C, km>(o, out); break;
      CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) CASE(10)
#undef CASE
      default: fprintf(stderr, "rate %g not built\n", K);
    }
    if (!r) ok = false;
    fprintf(stderr, "%s K%g: %s\n", C::spec, K, r ? "checks ok, timed" : "CHECK FAILED, not timed");
  }
  return ok;
}

int main(int argc, char** argv) {
  Opt o;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i]; const size_t e = a.find('='); if (e == std::string::npos) continue;
    const std::string k = a.substr(0, e), v = a.substr(e + 1);
    auto list = [&](const std::string& s) { std::vector<std::string> r; size_t p = 0; while (p <= s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); if (q > p) r.push_back(s.substr(p, q - p)); p = q + 1; } return r; };
    if (k == "reps") o.reps = atoi(v.c_str());
    else if (k == "benches") o.benches = list(v);
    else if (k == "Ks") { o.Ks.clear(); for (auto& x : list(v)) o.Ks.push_back(atof(x.c_str())); }
    else if (k == "out") o.out = v;
  }
  hipDeviceProp_t pr; HC(hipGetDeviceProperties(&pr, 0));
  fprintf(stderr, "device 0: %s (%s), %d CUs\n", pr.name, pr.gcnArchName, pr.multiProcessorCount);
  if (strncmp(pr.gcnArchName, "gfx1201", 7)) { fprintf(stderr, "not gfx1201: refusing (never the iGPU)\n"); return 2; }
  FILE* out = fopen(o.out.c_str(), "w"); bool ok = true;
#define RUN(C) run_code<C>(o, out, ok);
  W355_CODES(RUN)
#undef RUN
  fclose(out);
  fprintf(stderr, "bench355: %s\n", ok ? "all checks passed" : "SOME CHECKS FAILED");
  return ok ? 0 : 1;
}
