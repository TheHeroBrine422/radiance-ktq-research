// lb490.cpp (w490): w484's lb484.cpp of 12-22 (part 3) plus the n8 hash as TY 20; everything else unchanged.
// lb484.cpp: w483's simulator (470-long-window/src/lb.cpp, commit of 12-22) with the hash made a compile-time choice (-DTY=n; none = mad). Everything else is w483's.
// lb.cpp (w483, INDEX #470) -- long-window trellis encoders on i.i.d. tiles, CPU quality simulator.
//   exact   : w277 / w355's exact two-pass Viterbi (trellis355.h, unchanged)
//   rsse    : route (c): one survivor per low-(16-k)-bit node, the older L-16 window bits read from the survivor's own history
//   beam    : M cheapest survivors a step, two-sided: a window of the ring around position 0 is searched forward and backward and the two
//             lists are joined at 0 (= the ring's pin), then forward from the pin to N/2 and backward from the pin to N/2, joined there.
// Same tiles, codebook (mad's hash on L bits) and K_eff as cs355, so arms pair tile by tile.
#include "trellis355.h"
#include <unistd.h>
static const u32 MA = 0xD0474Bu, MB = 0x2545F491u;
// w484 (#471): the pkb hash as a second code (code=pkb A=<hex> ty=<n> mask=0|1); its values are in quarter steps, so qs is a quarter of mad's.
// ty 0..3: S from the state's bits 0 .. 15 (handoff/pkb_ref.h). Long windows, b0 / b1 / b2 = the window's bytes: 4: S = b2 | b0 << 8, 5: b2 | b1 << 8,
// 6: b1 | b2 << 8, 7: (b1 ^ b2) | b0 << 8; one perm for two states as in ty 2 (7: + an xor). A perm a state (S differs in the two products): 8: lo b1 b0, hi b2 b1;
// 9: lo b1 b0, hi b2 b0; 10: lo b2 b0, hi b1 b0. For L 20, with c = bits 12 .. 19 (a shift more a state): 11: c | b0 << 8, 12: c | b1 << 8, 13: b1 | c << 8.
#ifndef TY
#define TY -1
#endif
static int SH15 = 12;   // ty 15: S = b1 | (the window's oldest 8 bits) << 8: = ty 13 at L 20, ty 6 at L 24, bits 14 .. 21 at L 22
static u32 PMA = MA, PMB = MB, PA = 0xCD521F53u, PM = 0xFFFFFFFFu; static int OFS = 510;
// ty 20 (w490): n8. t = sum over nibbles j of (nibble j of the window) x CW[j]; h = (t mod 2^24) NA + NB; the byte sum. SX 8: the window's nibbles are signed (two's complement).
static int CW[6] = {0}, SX = 0; static bool I8 = false; static u32 NA = 0, NBC = 0, ND = 0, NEG = 0;   // ND: v_dot8's own addend; NEG: FF in a byte that is subtracted (255 - byte = |byte - 255|, v_sad_u8 with that word)
#if TY == 21
static int TAB[65536];
#endif
static inline int madq(u32 s) {
#if TY == 20
  int t = (int)ND; for (int j = 0; j < 6; j++) t += ((int)((s >> 4 * j & 15) ^ SX) - SX) * CW[j];
  const u32 h = (((u32)t & 0xFFFFFFu) * NA + NBC ^ NEG) & PM, e = (h & 0x00FF00FFu) + (h >> 8 & 0x00FF00FFu); const int S4 = (int)((e & 0xFFFF) + (e >> 16));
  return I8 ? (S4 - OFS + 1) >> 2 << 2 : S4 - OFS;   // OFS: the code's bias (its rounded mean; a constant of the kernel like 510). i8=1: the int8 value rounded to its grid; mask=1: h & FCFCFCFC, exact in int8
#elif TY == 21   // a value table from a file (tab=, int32 per state; w490's read of cub at high rates)
  return TAB[s & 0xFFFF] - OFS;
#elif TY < 0
  const u32 h = (s * PMA + PMB) & 0x3F3F3F3Fu; return (int)((h * 0x01010101u) >> 24) - 126;
#else
  const u32 b0 = s & 255, b1 = s >> 8 & 255, b2 = s >> 16 & 255, u = s & 0xFFFF; u32 S, T; (void)b0; (void)b1; (void)b2;
  if (TY == 0) S = b1; else if (TY == 1) S = b1 | b1 << 8; else if (TY == 2) S = b1 | b0 << 8; else if (TY == 3) S = b1 | (b1 >> 7) * 0xFF00u;
  else if (TY == 4) S = b2 | b0 << 8; else if (TY == 5) S = b2 | b1 << 8; else if (TY == 6) S = b1 | b2 << 8; else if (TY == 7) S = (b1 ^ b2) | b0 << 8; else if (TY == 10) S = b2 | b0 << 8; else if (TY == 11) S = (s >> 12 & 255) | b0 << 8; else if (TY == 12) S = (s >> 12 & 255) | b1 << 8; else if (TY == 13) S = b1 | (s >> 12 & 255) << 8; else if (TY == 15) S = b1 | (s >> SH15 & 255) << 8; else if (TY == 16) S = b0 | b2 << 8; else S = b1 | b0 << 8;
  T = TY == 8 ? b2 | b1 << 8 : TY == 9 ? b2 | b0 << 8 : TY == 10 ? b1 | b0 << 8 : S;
  const u32 h = (((u * (PA & 0xFFFF) + S) & 0xFFFF) | (u * (PA >> 16) + T) << 16) & PM; const u32 e = (h & 0x00FF00FFu) + (h >> 8 & 0x00FF00FFu); return (int)((e & 0xFFFF) + (e >> 16)) - OFS;
#endif
}

// ty 14: what one v_perm_b32 for two adjacent states reaches for free (positions i odd and i - 1, k = the bits read at i): S = b1 | c << 8 with c = the partner's
// byte: i odd: bits k + 8 .. k + 15 (the partner's upper byte); i even: bits 16 - k .. 23 - k (the partner's third byte). Window 24 - k bits; K 4: = ty 13.
static inline int pairq(u32 s, int odd, int k) {
  const u32 u = s & 0xFFFF, S = (s >> 8 & 255) | (s >> (odd ? k + 8 : 16 - k) & 255) << 8;
  const u32 h = (((u * (PA & 0xFFFF) + S) & 0xFFFF) | (u * (PA >> 16) + S) << 16) & PM; const u32 e = (h & 0x00FF00FFu) + (h >> 8 & 0x00FF00FFu); return (int)((e & 0xFFFF) + (e >> 16)) - OFS;
}
struct LB {
  int L, N = 256, P; int kp[16];
  int M; int R = 48; bool dedupe = false; int rounds = 1; int lb = 0; int sw = 14, J = 0, Le = 16, S = 9, J2 = 0, tau = 48, D = 128; bool prot = false; long uncoal = 0;
  int mb = 0; float dl = 0;   // Part 3: mb > 0: paths equal in the newest mb bits of the memory are merged (the cheaper one lives, its full window kept); dl > 0: drop paths more than dl above the best
  int k(int t) const { return kp[((t % P) + P) % P]; }
  int W(int t) const { return L - k(t); }          // memory width before step t
  double off = 0; u64 evals = 0; long nomatch = 0, dups = 0, kept = 0, joins = 0;
};
struct List { vector<u32> m; vector<float> c; int n = 0; };
struct Beam {                                       // a beam run and its history
  vector<vector<u32>> par, st;                      // [step] parent slot, state
  List a;
};
struct Scratch { vector<float> cand; vector<u32> state; vector<u32> stamp; u32 tick = 0; };

// one step. dir +1: a holds the memories before step t; new memories after. dir -1: a holds the memories after step t (= before t+1).
static void beam_step(LB &C, Scratch &S, List &a, int t, float x, int dir, vector<u32> *par, vector<u32> *st, u32 vmask = 0xffffffffu, u32 fmask = 0, u32 fval = 0, u32 nmask = 0xffffffffu, int dd = -1, long prot = -1) {
  const int kt = C.k(t), kn = C.k(t + 1), Wn = C.L - kn, n = a.n;
  const int nb = 1 << (dir > 0 ? kt : kn);
  const size_t nc = (size_t)n * nb;
  if (S.cand.size() < nc) { S.cand.resize(nc); S.state.resize(nc); }
  float *cd = S.cand.data(); u32 *ss = S.state.data(); const u32 *m = a.m.data(); const float *ac = a.c.data();
  float mn = 1e30f; const int odd = t & 1, ko = C.k(t | 1); (void)odd; (void)ko;
  for (int r = 0; r < nb; r++) {
    float *cr = cd + (size_t)r * n; u32 *sr = ss + (size_t)r * n; const u32 add = dir > 0 ? (u32)r : ((u32)r << Wn); const int sh = dir > 0 ? kt : 0;
    float mm = 1e30f;
    #pragma GCC ivdep
    for (int i = 0; i < n; i++) {
      const u32 s = (m[i] << sh) | add;
      const float e = (float)(TY == 14 ? pairq(s, odd, ko) : madq(s & vmask)) - x;
      const float c = ac[i] + e * e + ((s & fmask) != fval ? 1e20f : 0.f); cr[i] = c; sr[i] = s; mm = c < mm ? c : mm;
    }
    mn = min(mn, mm);
  }
  C.evals += nc;
  // threshold: histogram of 2048 bins, top M
  float thr = 1e30f;
  if ((int)nc > C.M && !(dd > 0 && nmask < (u32)C.M)) {   // few enough nodes: keep the best path of every node (a dense Viterbi step)
    static thread_local vector<float> smp; smp.clear();
    if (nc <= 8192) { smp.assign(cd, cd + nc); nth_element(smp.begin(), smp.begin() + C.M - 1, smp.end()); thr = smp[C.M - 1]; }
    else {
      const int stride = max<int>(1, (int)(nc / 4096)); for (size_t q = 0; q < nc; q += stride) smp.push_back(cd[q]);
      size_t rk = (size_t)min<double>((double)smp.size() - 1, (double)C.M / nc * smp.size() * 1.03 + 8); nth_element(smp.begin(), smp.begin() + rk, smp.end());
      const float hi = smp[rk] - mn; if (hi > 1e19f) {   // w484: the sampled rank fell among the forbidden children (cost 1e20) of a closing step. The histogram's one used bin then
        smp.clear(); for (size_t q = 0; q < nc; q++) if (cd[q] < 1e19f) smp.push_back(cd[q]);   // kept a single path whenever more than M children were allowed. Exact cut instead; else unchanged
        if ((int)smp.size() > C.M) { nth_element(smp.begin(), smp.begin() + C.M - 1, smp.end()); thr = smp[C.M - 1]; } } else {
      int hist[2048]; memset(hist, 0, sizeof hist); const float sc = 2047.f / max(hi, 1e-20f);
      static thread_local vector<u8> dummy;
      for (size_t q = 0; q < nc; q++) { const float v = (cd[q] - mn) * sc; if (v < 2048.f) hist[(int)v]++; }
      int cum = 0, b = 0; for (; b < 2048; b++) { if (cum + hist[b] > C.M) break; cum += hist[b]; }
      thr = mn + (b / sc); }
    }
  }
  if (C.dl > 0) thr = min(thr, mn + C.dl);
  const u32 km = C.mb ? ((u32)1 << C.mb) - 1 : 0xffffffffu;
  const u32 low = (((u32)1 << Wn) - 1) & nmask; int o = 0; const bool dedupe = dd < 0 ? C.dedupe : dd != 0;
  static thread_local vector<u32> nm, np; static thread_local vector<float> ncst; static thread_local vector<u32> nst;
  if ((int)nm.size() < C.M + 16) { nm.resize(C.M + 16); np.resize(C.M + 16); ncst.resize(C.M + 16); nst.resize(C.M + 16); }
  if (dedupe && S.stamp.empty()) S.stamp.assign((size_t)1 << C.L, 0xffffffffu);
  for (int r = 0; r < nb; r++) {
    const float *cr = cd + (size_t)r * n; const u32 *sr = ss + (size_t)r * n;
    for (int i = 0; i < n; i++) if ((cr[i] <= thr || (long)sr[i] == prot) && cr[i] < 1e19f) {
      const u32 mm = dir > 0 ? (sr[i] & low) : (sr[i] >> kt); int slot = -1;
      if (dedupe) { u32 z = S.stamp[mm & km]; if (z < (u32)o && (nm[z] & km) == (mm & km)) { C.dups++; if (cr[i] >= ncst[z]) continue; slot = (int)z; } }
      if (slot < 0) { if (o >= C.M && (long)sr[i] != prot) continue; if (o >= C.M + 8) continue; slot = o++; if (dedupe) S.stamp[mm & km] = (u32)slot; }
      nm[slot] = mm; ncst[slot] = cr[i] - mn; np[slot] = (u32)i; nst[slot] = sr[i];
    }
  }
  C.kept += o; C.off += mn;
  a.n = o; if ((int)a.m.size() < o) { a.m.resize(C.M + 16); a.c.resize(C.M + 16); }
  memcpy(a.m.data(), nm.data(), o * 4); memcpy(a.c.data(), ncst.data(), o * 4);
  if (par) par->assign(np.begin(), np.begin() + o);
  if (st) st->assign(nst.begin(), nst.begin() + o);
}
// best (al + be) over equal memories: returns pair of slots
static bool join(LB &C, const List &f, const List &b, int &fi, int &bi) {
  static thread_local vector<pair<u32,int>> A, B; A.clear(); B.clear();
  for (int i = 0; i < f.n; i++) A.push_back({f.m[i], i}); for (int i = 0; i < b.n; i++) B.push_back({b.m[i], i});
  sort(A.begin(), A.end()); sort(B.begin(), B.end()); float best = 1e30f; size_t j = 0; fi = bi = -1;
  for (size_t i = 0; i < A.size(); i++) { while (j < B.size() && B[j].first < A[i].first) j++;
    for (size_t q = j; q < B.size() && B[q].first == A[i].first; q++) { C.joins++; const float c = f.c[A[i].second] + b.c[B[q].second]; if (c < best) { best = c; fi = A[i].second; bi = B[q].second; } } }
  return fi >= 0;
}
static void seed_list(LB &C, List &a, int w) {     // M arbitrary memories of width w at cost 0
  const u64 S = (u64)1 << w; a.n = (int)min<u64>(C.M, S); if ((int)a.m.size() < C.M + 16) { a.m.resize(C.M + 16); a.c.resize(C.M + 16); }
  for (int i = 0; i < a.n; i++) { a.m[i] = (u32)(((u64)(i + 1) * 0x9E3779B1u) & (S - 1)); a.c[i] = 0; }
}
// pinned round: memory pin before step p (= after step p-1 + N): forward p .. p+N/2, backward p+N .. p+N/2. xq in code units.
static bool pinned(LB &C, Scratch &S, const float *xq, int p, u32 pin, u32 *path) {
  const int N = C.N, H = N / 2; static thread_local vector<vector<u32>> pf(256), sf(256), pb(256), sb(256);
  List f, b; f.m.assign(C.M + 16, 0); f.c.assign(C.M + 16, 0); b = f; f.n = b.n = 1; f.m[0] = b.m[0] = pin;
  for (int i = 0; i < H; i++) beam_step(C, S, f, p + i, xq[(p + i) % N], 1, &pf[i], &sf[i]);
  for (int i = 0; i < H; i++) { const int t = p + N - 1 - i; beam_step(C, S, b, t, xq[t % N], -1, &pb[i], &sb[i]); }
  int fi, bi; if (!join(C, f, b, fi, bi)) return false;
  for (int i = H - 1; i >= 0; i--) { path[(p + i) % N] = sf[i][fi]; fi = pf[i][fi]; }
  for (int i = H - 1; i >= 0; i--) { path[(p + N - 1 - i) % N] = sb[i][bi]; bi = pb[i][bi]; }
  return true;
}
static double path_cost(const LB &C, const float *xq, const u32 *path) { double d = 0; for (int i = 0; i < C.N; i++) { const double e = madq(path[i]) - (double)xq[i]; d += e * e; } return d; }
static bool path_ok_dummy;
// ring with a short seam: the window at position t holds at most `sw` bits from before position 0 (the wrapped tail); older bits read as 0.
// Window width at position t: C.J > 0: 16 bits in the last J positions (the seam's nodes are then L16's, 2^(16 - k), and close exactly).
static void widths(const LB &C, vector<u32> &vm, vector<u32> &nm, vector<int> &nw) {
  const int N = C.N; vector<int> e(N + 1, 0); for (int t = 0; t < N; t++) e[t + 1] = e[t] + C.k(t);
  vector<int> vw(N); for (int t = 0; t < N; t++) { vw[t] = min(C.L, max(C.Le, e[t + 1] - e[min(t + 1, C.J2)] + C.sw)); if (C.J2 == 0) vw[t] = min(C.L, e[t + 1] + C.sw); if (t >= N - C.J) vw[t] = min(vw[t], C.Le); }
  vm.resize(N); nm.resize(N); nw.resize(N);
  for (int t = 0; t < N; t++) { vm[t] = (u32)((1ull << vw[t]) - 1);
    int need = 0, bits = 0; for (int i = 1; i <= 24; i++) { const int s = (t + i) % N; bits += C.k(s); need = max(need, vw[s] - bits); }
    nw[t] = need; nm[t] = (u32)((1ull << need) - 1); }
}
static double encode_ring(LB &C, Scratch &S, const float *xq, u32 *path) {
  const int N = C.N; static thread_local vector<vector<u32>> pa(512), st(512); vector<u32> vm, nm; vector<int> nw; widths(C, vm, nm, nw); auto ddat = [&](int t) { return (int)(C.dedupe || (C.J > 0 && nw[t] <= C.Le)); };
  List f; seed_list(C, f, C.W(N - C.R)); const int T = 2 * C.R;
  for (int i = 0; i < T; i++) { const int t = (N - C.R + i) % N; beam_step(C, S, f, t, xq[t], 1, &pa[i], &st[i], vm[t], 0, 0, nm[t], ddat(t)); }
  int b = (int)(min_element(f.c.begin(), f.c.begin() + f.n) - f.c.begin());
  for (int i = T - 1; i > C.R; i--) b = pa[i][b];
  const u32 wm = (u32)((1ull << C.sw) - 1); u32 pin = (st[C.R][b] >> C.k(0)) & wm;      // the seam bits
  double best = 1e30; vector<u32> p(N);
  for (int r = 0; r < C.rounds; r++) {
    f.n = 1; f.m[0] = pin; f.c[0] = 0; int after = 0; vector<int> aft(N); for (int t = N - 1; t >= 0; t--) { aft[t] = after; after += C.k(t); }   // bits still to come after t
    for (int t = 0; t < N; t++) { u32 fm = 0, fv = 0; const int kk = C.k(t);
      if (aft[t] < C.sw) { fm = (wm >> aft[t]) & ((1u << kk) - 1); fv = (pin >> aft[t]) & fm; }     // this step's new bits that belong to the seam
      beam_step(C, S, f, t, xq[t], 1, &pa[t], &st[t], vm[t], fm, fv, nm[t], ddat(t)); if (!f.n) { C.nomatch++; return best; } }
    b = (int)(min_element(f.c.begin(), f.c.begin() + f.n) - f.c.begin());
    for (int t = N - 1; t >= 0; t--) { p[t] = st[t][b] & vm[t]; b = pa[t][b]; }
    double d = 0; for (int i = 0; i < N; i++) { const double e = madq(p[i]) - (double)xq[i]; d += e * e; }
    if (d < best) { best = d; memcpy(path, p.data(), N * 4); }
    break;
  }
  return best;
}
// The ring in one lap + a short backward search. (1) a forward lap from every seam node (or from a warm-up of R steps), dense at the seam:
// al(n) = the cheapest path to seam node n; (2) the lap's best path is kept from position tau on; (3) a backward beam from its node at tau to
// the seam: be(n) = the cheapest path from seam node n into the kept path; (4) the seam node with the lowest al + be closes the ring.
static double encode_seam(LB &C, Scratch &S, const float *xq, u32 *path) {
  const int N = C.N; static thread_local vector<vector<u32>> pa(256), st(256), pb(256), sb(256); vector<u32> vm, nm; vector<int> nw; widths(C, vm, nm, nw);
  auto ddat = [&](int t) { return (int)(C.dedupe || (C.J > 0 && nw[t] <= C.Le)); };
  List f; const u32 wm = nm[N - 1]; vector<float> ref;
  double best = 1e30;
  if (C.R > 0) { seed_list(C, f, C.W(N - C.R)); for (int t = N - C.R; t < N; t++) beam_step(C, S, f, t, xq[t], 1, nullptr, nullptr, vm[t], 0, 0, nm[t], ddat(t)); }
  else seed_list(C, f, nw[N - 1]);
  for (int t = 0; t < N; t++) beam_step(C, S, f, t, xq[t], 1, &pa[t], &st[t], vm[t], 0, 0, nm[t], ddat(t));
  vector<u32> p(N);
  for (int r = 0; r < C.rounds; r++) {
    int b = (int)(min_element(f.c.begin(), f.c.begin() + f.n) - f.c.begin()); int a = b; u32 mt = 0;
    for (int t = N - 1; t >= C.tau; t--) { if (t == C.tau) mt = (st[t][a] >> C.k(t)) & nm[t - 1]; a = pa[t][a]; }
    List g; g.m.assign(C.M + 16, 0); g.c.assign(C.M + 16, 0); g.n = 1; g.m[0] = mt;
    for (int t = C.tau - 1; t >= 0; t--) beam_step(C, S, g, t, xq[t], -1, &pb[t], &sb[t], vm[t], 0, 0, 0xffffffffu, 0);
    vector<float> be((size_t)wm + 1, 1e30f); vector<int> bi((size_t)wm + 1, -1);
    for (int i = 0; i < g.n; i++) { const u32 n = g.m[i] & wm; if (g.c[i] < be[n]) { be[n] = g.c[i]; bi[n] = i; } }
    float bc = 1e30f; int fi = -1; u32 bn = 0; for (int i = 0; i < f.n; i++) { const u32 n = f.m[i]; if (bi[n] < 0) continue; const float c = f.c[i] + be[n]; if (c < bc) { bc = c; fi = i; bn = n; } }
    if (fi < 0) { C.nomatch++; return best; }
    int q = fi, w = bi[bn]; bool ok = true;
    for (int t = N - 1; t >= C.tau; t--) { p[t] = st[t][q] & vm[t]; if (t == C.tau && ((st[t][q] >> C.k(t)) & nm[t - 1]) != mt) ok = false; q = pa[t][q]; }
    if (!ok) C.uncoal++;
    for (int t = 0; t < C.tau; t++) { p[t] = sb[t][w] & vm[t]; w = pb[t][w]; }
    if (!ok) return best;
    double d = 0; for (int i = 0; i < N; i++) { const double e = madq(p[i]) - (double)xq[i]; d += e * e; }
    if (d < best) { best = d; memcpy(path, p.data(), N * 4); }
    break;
  }
  return best;
}
// (1) a free forward lap 0 .. N: its best path P. (2) the memory of P before position m is the pin: forward m .. N (al over the seam's nodes, dense) and
// backward m .. 0 (be), both keeping P's own states (never worse than P where P closes); the seam node with the lowest al + be closes the ring.
// rounds > 1: again from another pin of the path found (m moves by N / 2 - 24, inside the long-window region).
static double encode_mid(LB &C, Scratch &S, const float *xq, u32 *path) {
  const int N = C.N; static thread_local vector<vector<u32>> pa(256), st(256), pb(256), sb(256); vector<u32> vm, nm; vector<int> nw; widths(C, vm, nm, nw);
  auto ddat = [&](int t) { return (int)(C.dedupe || (C.J > 0 && nw[t] <= C.Le)); }; const u32 wm = nm[N - 1];
  List f; int m = C.tau; const int a0 = max(0, m - C.R), a1 = min(N, m + C.D);
  seed_list(C, f, nw[(a0 + N - 1) % N]);
  for (int t = a0; t < a1; t++) beam_step(C, S, f, t, xq[t], 1, &pa[t], &st[t], vm[t], 0, 0, nm[t], ddat(t));
  vector<u32> P(N, 0xffffffffu), p(N); { int b = (int)(min_element(f.c.begin(), f.c.begin() + f.n) - f.c.begin()); for (int t = a1 - 1; t >= a0; t--) { P[t] = st[t][b]; b = pa[t][b]; } }
  double best = 1e30;
  for (int r = 0; r < C.rounds; r++) {
    const u32 mt = (P[m] >> C.k(m)) & nm[m - 1];
    f.n = 1; f.m[0] = mt; f.c[0] = 0; for (int t = m; t < N; t++) beam_step(C, S, f, t, xq[t], 1, &pa[t], &st[t], vm[t], 0, 0, nm[t], ddat(t), C.prot ? (long)P[t] : -1);
    List g; g.m.assign(C.M + 16, 0); g.c.assign(C.M + 16, 0); g.n = 1; g.m[0] = mt;
    for (int t = m - 1; t >= 0; t--) beam_step(C, S, g, t, xq[t], -1, &pb[t], &sb[t], vm[t], 0, 0, 0xffffffffu, 0, C.prot ? (long)P[t] : -1);
    vector<float> be((size_t)wm + 1, 1e30f); vector<int> bi((size_t)wm + 1, -1);
    for (int i = 0; i < g.n; i++) { const u32 n = g.m[i] & wm; if (g.c[i] < be[n]) { be[n] = g.c[i]; bi[n] = i; } }
    float bc = 1e30f; int q = -1, w = -1; for (int i = 0; i < f.n; i++) { const u32 n = f.m[i]; if (bi[n] < 0) continue; const float c = f.c[i] + be[n]; if (c < bc) { bc = c; q = i; w = bi[n]; } }
    if (q < 0) { C.nomatch++; break; }
    for (int t = N - 1; t >= m; t--) { p[t] = st[t][q]; q = pa[t][q]; } for (int t = 0; t < m; t++) { p[t] = sb[t][w]; w = pb[t][w]; }
    double d = 0; for (int i = 0; i < N; i++) { const double e = madq(p[i] & vm[i]) - (double)xq[i]; d += e * e; }
    if (d < best) { best = d; for (int t = 0; t < N; t++) path[t] = p[t] & vm[t]; }
    // the full-width states of the ring (P's states must equal the search's): re-read with the node widths
    { vector<int> bits; for (int i = 0; i < N; i++) for (int j = C.k(i) - 1; j >= 0; j--) bits.push_back((p[i] >> j) & 1); const int T = (int)bits.size(); int e = 0;
      for (int i = 0; i < N; i++) { e += C.k(i); const int wd = nw[(i + N - 1) % N] + C.k(i); u32 s = 0; for (int j = 0; j < wd; j++) s |= (u32)bits[(e - 1 - j + T) % T] << j; P[i] = s; } }
    m = m >= N / 2 ? m - (N / 2 - 24) : m + (N / 2 - 24);
  }
  return best;
}
// Full ring at window L. Pass 1: a free lap from N / 2, the pin = its best path's memory at 0. Pass 2: a beam from the pin to N - S; the last S positions
// are solved exactly: be(n) for EVERY memory n before position N - S, by a dense backward search from the pin. The beam's last list is taken
// unpruned (every child), so 2^k M memories are looked up in be.
static double encode_tail(LB &C, Scratch &S, const float *xq, u32 *path) {
  const int N = C.N; static thread_local vector<vector<u32>> pa(256), st(256); static thread_local vector<vector<u8>> bb(64); List f; seed_list(C, f, C.W(N / 2));
  for (int i = 0; i < N; i++) { const int t = (N / 2 + i) % N; beam_step(C, S, f, t, xq[t], 1, &pa[t], &st[t]); }
  int b = (int)(min_element(f.c.begin(), f.c.begin() + f.n) - f.c.begin()); for (int i = N - 1; i > N / 2; i--) b = pa[(N / 2 + i) % N][b];
  const u32 pin = st[0][b] >> C.k(0); const int e = N - C.S;
  static thread_local vector<float> cur, nx; cur.assign((size_t)1 << C.W(N), 3e30f); cur[pin] = 0;
  for (int t = N - 1; t >= e; t--) {      // be before t from be after t: be'(m) = min over r of be((m << k | r) mod 2^Wn) + err
    const int kt = C.k(t), Wn = C.W(t + 1); const size_t Mp = (size_t)1 << C.W(t); nx.resize(Mp); bb[t - e].resize(Mp); const u32 low = (1u << Wn) - 1;
    for (size_t m = 0; m < Mp; m++) { float bc = 3e30f; int br = 0; for (int r = 0; r < (1 << kt); r++) { const u32 s = (u32)(m << kt) | r; const float c0 = cur[s & low]; if (c0 > 2e30f) continue; const float d = madq(s) - xq[t]; if (c0 + d * d < bc) { bc = c0 + d * d; br = r; } } nx[m] = bc; bb[t - e][m] = (u8)br; }
    swap(cur, nx);
  }
  f.n = 1; f.m[0] = pin; f.c[0] = 0; for (int t = 0; t < e - 1; t++) beam_step(C, S, f, t, xq[t], 1, &pa[t], &st[t]);
  { const int M0 = C.M; C.M = M0 << C.k(e - 1); beam_step(C, S, f, e - 1, xq[e - 1], 1, &pa[e - 1], &st[e - 1]); C.M = M0; }
  float bc = 1e30f; int q = -1; for (int i = 0; i < f.n; i++) { const float c = f.c[i] + cur[f.m[i]]; if (c < bc) { bc = c; q = i; } } if (q < 0) { C.nomatch++; return 1e30; }
  u32 m = f.m[q]; for (int t = e; t < N; t++) { path[t] = (m << C.k(t)) | bb[t - e][m]; m = path[t] & ((1u << C.W(t + 1)) - 1); }
  for (int t = e - 1; t >= 0; t--) { path[t] = st[t][q]; q = pa[t][q]; }
  return path_cost(C, xq, path);
}
// a ring of nt tiles (chained tail-biting): pin from a free window [-R, D) around position 0, then one beam pass around the ring, forced into the pin. cost / nt tiles
static double encode_chain(LB &C, Scratch &S, const float *xq, int N) {
  static thread_local vector<vector<u32>> pa, st; if ((int)pa.size() < C.R + C.D) { pa.resize(C.R + C.D); st.resize(C.R + C.D); }
  auto nodes = [&](int t) { return C.dedupe && !C.mb ? ((u32)1 << C.W(t + 1)) - 1 : 0xffffffffu; };   // beam_step prunes nothing when all nodes fit the beam: an exact pass
  List f; seed_list(C, f, C.W(0)); const int T = C.R + C.D;
  for (int i = 0; i < T; i++) { const int t = (N - C.R + i) % N; beam_step(C, S, f, t, xq[t], 1, &pa[i], &st[i], 0xffffffffu, 0, 0, nodes(t)); }
  int b = (int)(min_element(f.c.begin(), f.c.begin() + f.n) - f.c.begin()); for (int i = T - 1; i > C.R; i--) b = pa[i][b];
  const u32 pin = st[C.R][b] >> C.k(0); const int w = C.W(0);
  f.n = 1; f.m[0] = pin; f.c[0] = 0; vector<int> aft(N); int after = 0; for (int t = N - 1; t >= 0; t--) { aft[t] = min(after, 1000); after += C.k(t); }
  C.off = 0;
  for (int t = 0; t < N; t++) { u32 fm = 0, fv = 0; const int kk = C.k(t); if (aft[t] < w) { fm = (((1u << w) - 1) >> aft[t]) & ((1u << kk) - 1); fv = (pin >> aft[t]) & fm; }
    beam_step(C, S, f, t, xq[t], 1, nullptr, nullptr, 0xffffffffu, fm, fv, nodes(t)); if (!f.n) { C.nomatch++; return 1e30; } }
  float bc = 1e30f; for (int i = 0; i < f.n; i++) if (f.m[i] == pin) bc = min(bc, f.c[i]); if (bc > 1e29f) { C.nomatch++; return 1e30; }
  return C.off + bc;
}
static bool ring_ok(const LB &C, const u32 *path) { vector<u32> vm, nm; vector<int> nw; widths(C, vm, nm, nw);   // re-read every window from the coded bits
  vector<int> bits; for (int i = 0; i < C.N; i++) for (int j = C.k(i) - 1; j >= 0; j--) bits.push_back((path[i] >> j) & 1);
  const int T = (int)bits.size(); int e = 0; for (int i = 0; i < C.N; i++) { e += C.k(i); u32 s = 0; for (int j = 0; j < C.L; j++) s |= (u32)bits[(e - 1 - j + T) % T] << j; if ((s & vm[i]) != path[i]) return false; } return true; }
static bool path_ok(const LB &C, const u32 *path) {
  for (int i = 0; i < C.N; i++) { const int j = (i + 1) % C.N; if ((path[i] & ((1u << C.W(i + 1)) - 1)) != (path[j] >> C.k(j))) return false; } return true; }

static double encode_beam(LB &C, Scratch &S, const float *xq, u32 *path) {
  const int N = C.N; List f, b; seed_list(C, f, C.W(-C.R + N)); b = f; seed_list(C, b, C.W(C.R));
  for (int t = -C.R; t < 0; t++) beam_step(C, S, f, t + N, xq[(t + N) % N], 1, nullptr, nullptr);
  for (int t = C.R - 1; t >= 0; t--) beam_step(C, S, b, t, xq[t], -1, nullptr, nullptr);
  int fi, bi; u32 pin; if (join(C, f, b, fi, bi)) pin = f.m[fi]; else { C.nomatch++; pin = f.m[0]; }
  double best = 1e30; vector<u32> p(N); int at = 0;
  for (int r = 0; r < C.rounds; r++) {
    bool ok = pinned(C, S, xq, at, pin, p.data()); if (!ok) { C.nomatch++; break; }
    const double c = path_cost(C, xq, p.data()); if (c < best) { best = c; memcpy(path, p.data(), N * 4); }
    at = (at + N / 2) % N; pin = path[at] >> C.k(at);
  }
  return best;
}
// route (c): forward two-pass (free from N/2, pinned from 0) with nodes = the low 16 - k bits, one survivor each
static double encode_rsse(LB &C, const float *xq, u32 *path) {
  const int N = C.N, X = C.L - 16; vector<vector<u32>> par(N), st(N); vector<u32> mem, nm; vector<float> c, nc; u32 pin = 0;
  for (int pass = 0; pass < 2; pass++) {
    const int p0 = pass == 0 ? N / 2 : 0; const int n0 = 1 << (16 - C.k(p0)); mem.assign(n0, 0); c.assign(n0, 0);
    for (int i = 0; i < n0; i++) { mem[i] = (u32)i | ((u32)(i * 0x9E37u) << (16 - C.k(p0))); mem[i] &= (1u << C.W(p0)) - 1; if (pass) { c[i] = 1e30f; } }
    if (pass) { mem[pin & (n0 - 1)] = pin; c[pin & (n0 - 1)] = 0; }
    for (int i = 0; i < N; i++) {
      const int t = (p0 + i) % N, kt = C.k(t), kn = C.k(t + 1), nn = 1 << (16 - kn); nm.assign(nn, 0); nc.assign(nn, 3e30f); par[i].assign(nn, 0); st[i].assign(nn, 0);
      for (int g = 0; g < (int)mem.size(); g++) for (int r = 0; r < (1 << kt); r++) { const u32 s = (mem[g] << kt) | r; const float e = madq(s) - xq[t]; const float d = c[g] + e * e; const u32 o = s & (nn - 1);
        if (d < nc[o]) { nc[o] = d; nm[o] = s & ((1u << (C.L - kn)) - 1); par[i][o] = g; st[i][o] = s; } }
      C.evals += mem.size() << kt; swap(mem, nm); swap(c, nc);
    }
    int e = 0;
    if (!pass) { for (int i = 1; i < (int)c.size(); i++) if (c[i] < c[e]) e = i; }
    else { e = pin & ((1 << (16 - C.k(0))) - 1); }
    for (int i = N - 1; i >= 0; i--) { path[(p0 + i) % N] = st[i][e]; e = par[i][e]; }
    if (!pass) pin = path[0] >> C.k(0);
  }
  // the seam's old bits differ from the pin's in general: re-read the ring's windows from the coded bits
  vector<int> bits; for (int i = 0; i < N; i++) for (int j = C.k(i) - 1; j >= 0; j--) bits.push_back((path[i] >> j) & 1);
  const int T = (int)bits.size(); int e = 0; for (int i = 0; i < N; i++) { e += C.k(i); u32 s = 0; for (int j = 0; j < C.L; j++) s |= (u32)bits[(e - 1 - j + T) % T] << j; path[i] = s; }
  (void)X; return path_cost(C, xq, path);
}

// a free-start, free-end stream of n weights (no tail-biting): the pure search quality. returns the cost a weight
static double stream(LB &C, Scratch &S, const string &enc, const Cfg &E, Work &W, const float *xq, int n) {
  if (enc == "exact") { Cfg F = E; F.T = n; F.N = n; W.init(F); return exact_pass(F, W, xq, true, 0, nullptr, nullptr, nullptr) / n; }
  if (enc == "join") {   // two-sided: forward to n / 2, backward to n / 2, joined there (the join's price against enc=beam)
    List f, b; seed_list(C, f, C.W(0)); seed_list(C, b, C.W(n)); C.off = 0;
    for (int t = 0; t < n / 2; t++) beam_step(C, S, f, t, xq[t], 1, nullptr, nullptr);
    for (int t = n - 1; t >= n / 2; t--) beam_step(C, S, b, t, xq[t], -1, nullptr, nullptr);
    int fi, bi; if (!join(C, f, b, fi, bi)) { C.nomatch++; return 1e9; } return (C.off + f.c[fi] + b.c[bi]) / n; }
  if (enc == "beam" || enc == "root") { List f; seed_list(C, f, C.W(0)); C.off = 0;   // root: one fixed start memory (0), free end: no tail-biting at all
    if (enc == "root") { f.n = 1; f.m[0] = 0; } for (int t = 0; t < n; t++) beam_step(C, S, f, t, xq[t], 1, nullptr, nullptr);
    return (C.off + *min_element(f.c.begin(), f.c.begin() + f.n)) / n; }
  // list Viterbi: buckets of the low (16 - k - lb) bits, 2^lb survivors each (lb = 0: rsse)
  const int lb = C.lb; const int nl = 1 << lb; vector<u32> mem, nm; vector<float> c, nc;
  { const int nb = 1 << (16 - C.k(0) - lb); mem.resize((size_t)nb * nl); c.assign(mem.size(), 0);
    for (size_t i = 0; i < mem.size(); i++) mem[i] = (u32)(((i / nl) | (((u64)(i + 1) * 0x9E3779B1u) >> 7 << (16 - C.k(0) - lb))) & ((1u << C.W(0)) - 1)); }
  double off = 0; vector<pair<float,u32>> L;
  for (int t = 0; t < n; t++) {
    const int kt = C.k(t), kn = C.k(t + 1), nbn = 1 << (16 - kn - lb), nbo = (int)(mem.size() / nl); nm.assign((size_t)nbn * nl, 0); nc.assign(nm.size(), 1e30f);
    // bucket o takes the predecessors g = o >> kt | top << ..: every old bucket whose low bits match
    for (int o = 0; o < nbn; o++) { L.clear(); const int lo = o >> kt, st = nbn >> kt;
      for (int g = lo; g < nbo; g += st) for (int q = 0; q < nl; q++) { const size_t z = (size_t)g * nl + q; if (c[z] > 1e29f) continue; const u32 s = (mem[z] << kt) | (o & ((1 << kt) - 1)); const float e = madq(s) - xq[t]; L.push_back({c[z] + e * e, s & ((1u << (C.L - kn)) - 1)}); }
      C.evals += L.size(); sort(L.begin(), L.end()); int w = 0;
      for (size_t q = 0; q < L.size() && w < nl; q++) { bool dup = false; for (int y = 0; y < w; y++) if (nm[(size_t)o * nl + y] == L[q].second) dup = true; if (dup) continue; nm[(size_t)o * nl + w] = L[q].second; nc[(size_t)o * nl + w++] = L[q].first; } }
    float mn = *min_element(nc.begin(), nc.end()); off += mn; for (auto &v : nc) if (v < 1e29f) v -= mn; swap(mem, nm); swap(c, nc);
  }
  return off / n;
}

#include "prog355.h"
#include "spec355.h"
static const char *arg(int c, char **v, const char *k, const char *d) { size_t n = strlen(k); for (int i = 1; i < c; i++) if (!strncmp(v[i], k, n) && v[i][n] == '=') return v[i] + n + 1; return d; }
int main(int argc, char **argv) {
  const string enc = arg(argc, argv, "enc", "beam"); const double K = atof(arg(argc, argv, "K", "2")); const int L = atoi(arg(argc, argv, "L", "24"));
  const int nt = atoi(arg(argc, argv, "nt", "64")), first = atoi(arg(argc, argv, "first", "0")); const u64 seed = strtoull(arg(argc, argv, "seed", "777"), 0, 0);
  const string rel = arg(argc, argv, "rel", "0.98,1,1.02"), out = arg(argc, argv, "out", "");
  if (!out.empty() && access(out.c_str(), F_OK) == 0) return 0;
  const int m = (int)lround(K * 16), ka = m >> 4, fr = m & 15;   // even pattern: ka or ka + 1 bits, period 16
  int kp[16]; for (int i = 0; i < 16; i++) kp[i] = ka + (((i + 1) * fr) / 16 - (i * fr) / 16);
  vector<double> rs; { string s = rel; size_t p = 0; while (p < s.size()) { rs.push_back(atof(s.c_str() + p)); p = s.find(',', p); if (p == string::npos) break; p++; } }
  PA = (u32)strtoul(arg(argc, argv, "A", "cd521f53"), 0, 16); PMA = (u32)strtoul(arg(argc, argv, "MA", "d0474b"), 0, 16); if (atoi(arg(argc, argv, "mask", "0"))) { PM = 0xFCFCFCFCu; OFS = 504; }
  I8 = atoi(arg(argc, argv, "i8", "0"));
  if (TY == 20) { unsigned c = 0, su = 0, sw = 0; if (sscanf(arg(argc, argv, "n8", ""), "%x,%u,%u,%x,%x,%x,%x", &c, &su, &sw, &NA, &NBC, &ND, &NEG) < 5) return 3; NA &= 0xFFFFFF; SX = su ? 8 : 0; for (int j = 0; j < 6; j++) { CW[j] = c >> 4 * j & 15; if (sw && CW[j] > 7) CW[j] -= 16; } }
  const double qs = (TY < 0 ? 4.0 : 1.0) * (1 + (0x1EEE & 1023) / 1024.0) / 256;   // 4 K_INV (fp16 0x1EEE)
#if TY == 21
  { FILE *f = fopen(arg(argc, argv, "tab", ""), "rb"); if (!f || fread(TAB, 4, 65536, f) != 65536) return 3; fclose(f); OFS = 0; }
#endif
  if (TY >= 20) {   // rel is in units of the code's own rms: scale = rel x c0(K) / rms (c0: mad's usual normalised scale)
    double a = 0, b = 0; const u32 n = 1u << L; { double m = 0; const bool i8 = I8; I8 = false; for (u32 u = 0; u < n; u++) m += madq(u); I8 = i8; m = m / n + OFS; OFS = PM == 0xFFFFFFFFu ? (int)lround(m) : 4 * (int)lround(m / 4); }
    int lo = 1 << 20, hi = -lo; for (u32 u = 0; u < n; u++) { const int v = madq(u); a += v; b += (double)v * v; lo = min(lo, v); hi = max(hi, v); } a /= n; const double rms = sqrt(b / n - a * a); static const double ks[] = {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6}, c0[] = {.88, .965, 1.005, 1.035, 1.05, 1.07, 1.08, 1.115, 1.13};
    int i = 0; while (i < 8 && ks[i + 1] < K - 1e-9) i++; const double w = min(1., max(0., (K - ks[i]) / (ks[i + 1] - ks[i]))), c = c0[i] * (1 - w) + c0[i + 1] * w; fprintf(stderr, "bias %d mean %.2f rms %.2f min %d max %d\n", OFS, a, rms, lo, hi); for (double &x : rs) x *= c / (rms * qs * base_scale(K)); }
  Cfg E; Work W; vector<Q> cb; LB C; C.L = L; SH15 = L - 8; C.mb = atoi(arg(argc, argv, "mb", "0")); C.P = 16; memcpy(C.kp, kp, sizeof kp); Scratch S;
  C.M = atoi(arg(argc, argv, "M", "16384")); C.R = atoi(arg(argc, argv, "R", "48")); C.dedupe = atoi(arg(argc, argv, "dd", "0")); C.rounds = atoi(arg(argc, argv, "rounds", "1")); C.S = atoi(arg(argc, argv, "S", "9")); C.J2 = atoi(arg(argc, argv, "J2", "0")); C.D = atoi(arg(argc, argv, "D", "128")); C.prot = atoi(arg(argc, argv, "prot", "1")); C.tau = atoi(arg(argc, argv, "tau", "48")); C.J = atoi(arg(argc, argv, "J", "0")); C.Le = atoi(arg(argc, argv, "Le", "16")); C.sw = atoi(arg(argc, argv, "sw", "14")); C.lb = atoi(arg(argc, argv, "lb", "0")); const int ns = atoi(arg(argc, argv, "stream", "0"));
  if (enc == "exact" || enc == "old") { E.L = L; if (enc == "old") { E.beam = true; E.B = min<size_t>(C.M, (size_t)1 << (L - ka)); } E.P = 16; for (int i = 0; i < 16; i++) { E.kp[i] = kp[i]; E.kmin = min(E.kmin, kp[i]); E.kmax = max(E.kmax, kp[i]); }
    E.S = (size_t)1 << L; cb.resize(E.S); for (size_t s = 0; s < E.S; s++) cb[s] = (Q)madq((u32)s); E.cb = cb.data(); E.qs = (float)qs; W.init(E); }
  vector<vector<double>> D(rs.size(), vector<double>(nt)); long bad = 0; auto T0 = chrono::steady_clock::now();
  for (int it = 0; it < nt; it++) {
    u64 r = seed * 1000003ULL + (u64)(first + it) * 7919ULL + 17; vector<float> xo(256), xq(256); for (auto &v : xo) v = (float)gauss(&r);
    for (size_t j = 0; j < rs.size(); j++) {
      const double sc = base_scale(K) * rs[j]; C.dl = (float)(atof(arg(argc, argv, "dl", "0")) * pow(4.0, -K) / (sc * qs * sc * qs));   // dl in units of the ideal distortion a weight
      if (ns) { if (j == 0) { xo.resize(ns); for (int q = 1; q < ns / 256; q++) { u64 r2 = seed * 1000003ULL + (u64)(first + it * (ns / 256) + q) * 7919ULL + 17; for (int i = 0; i < 256; i++) xo[q * 256 + i] = (float)gauss(&r2); } if (it) { u64 r2 = seed * 1000003ULL + (u64)(first + it * (ns / 256)) * 7919ULL + 17; for (int i = 0; i < 256; i++) xo[i] = (float)gauss(&r2); } xq.resize(ns); }
        const double f = sc * qs; for (int i = 0; i < ns; i++) xq[i] = (float)(xo[i] / f); if (enc == "chain") { // rot=P: P rings cut at P places (the start window from the survivors at each), the best kept: P times the work
          const int P = atoi(arg(argc, argv, "rot", "1")); double bc = 1e30; vector<float> xr(ns);
          for (int p = 0; p < P; p++) { const int o = (int)((long)ns * p / P) & ~15; for (int i = 0; i < ns; i++) xr[i] = xq[(i + o) % ns]; bc = min(bc, encode_chain(C, S, xr.data(), ns)); }
          D[j][it] = bc / ns * f * f; continue; } D[j][it] = stream(C, S, enc, E, W, xq.data(), ns) * f * f; continue; }
      if (enc == "exact" || enc == "old") { D[j][it] = encode_tile(E, W, xo.data(), sc, nullptr); continue; }
      const double f = sc * qs; for (int i = 0; i < 256; i++) xq[i] = (float)(xo[i] / f);
      u32 path[256]; double c = enc == "tail" ? encode_tail(C, S, xq.data(), path) : enc == "mid" ? encode_mid(C, S, xq.data(), path) : enc == "seam" ? encode_seam(C, S, xq.data(), path) : enc == "ring" ? encode_ring(C, S, xq.data(), path) : enc == "rsse" ? encode_rsse(C, xq.data(), path) : encode_beam(C, S, xq.data(), path);
      if (c > 1e29 || !(enc == "ring" || enc == "seam" || enc == "mid" ? ring_ok(C, path) : path_ok(C, path))) { bad++; c = 256 / (f * f); }
      D[j][it] = c * f * f / 256;
    }
  }
  const double wall = chrono::duration<double>(chrono::steady_clock::now() - T0).count(); const double den = (double)nt * rs.size();
  FILE *fo = out.empty() ? stdout : fopen((out + ".part").c_str(), "w");
  fprintf(fo, "{\"enc\":\"%s\",\"K\":%g,\"L\":%d,\"M\":%d,\"R\":%d,\"dd\":%d,\"mb\":%d,\"dl\":\"%s\",\"lb\":%d,\"sw\":%d,\"stream\":%d,\"rounds\":%d,\"nt\":%d,\"first\":%d,\"seed\":%llu,\"s_per_tile\":%.4f,\"evals_per_weight\":%.0f,\"bad\":%ld,\"nomatch\":%ld,\"uncoal\":%ld,\"dup\":%.4f,\"joins\":%.1f,\"res\":[",
    enc.c_str(), K, L, C.M, C.R, (int)C.dedupe, C.mb, arg(argc, argv, "dl", "0"), C.lb, C.sw, ns, C.rounds, nt, first, (unsigned long long)seed, wall / den, (enc == "exact" || enc == "old" ? W.evals : C.evals) / den / 256, bad, C.nomatch, C.uncoal, C.kept ? (double)C.dups / C.kept : 0., C.joins / den);
  for (size_t j = 0; j < rs.size(); j++) { double mu = 0; for (double d : D[j]) mu += d; mu /= nt; fprintf(fo, "%s{\"rel\":%g,\"keff\":%.5f,\"D\":[", j ? "," : "", rs[j], -log(mu) / log(4.0)); for (int i = 0; i < nt; i++) fprintf(fo, "%s%.7g", i ? "," : "", D[j][i]); fprintf(fo, "]}"); }
  fprintf(fo, "]}\n"); if (!out.empty()) { fclose(fo); rename((out + ".part").c_str(), out.c_str()); }
}
