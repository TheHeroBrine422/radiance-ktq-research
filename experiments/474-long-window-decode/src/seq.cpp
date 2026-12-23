// seq.cpp (w487, INDEX #474) -- the chain inside one 128-row block under two-sided LDLQ: its tiles are coded one after the other. i.i.d. tiles, w483's beam (lb.cpp).
//   joint: w483's ring search (all n tiles at once). seq D rho2: tile q alone from the memory tile q - 1 left, its end chosen with D positions of lookahead into tile
//   q + 1, whose target there is still off by noise of variance rho2 x the coding error (the feedback that arrives only once tile q is coded); the last tile is forced into the
//   ring's pin, which is picked first from a window around position 0 (tile n - 1's side with 5 x that noise: the feedback of all the tiles). Costs count the true target only.
#define main lb_main
#include "../../470-long-window/src/lb.cpp"
#undef main
static u32 pick_pin(LB &C, Scratch &S, const float *x, const float *xn, int N) {
  static thread_local vector<vector<u32>> pa(256), st(256); List f; seed_list(C, f, C.W(0)); const int T = C.R + 128;
  for (int i = 0; i < T; i++) { const int t = (N - C.R + i) % N; beam_step(C, S, f, t, i < C.R ? xn[t] : x[t], 1, &pa[i], &st[i]); }
  int b = (int)(min_element(f.c.begin(), f.c.begin() + f.n) - f.c.begin()); for (int i = T - 1; i > C.R; i--) b = pa[i][b];
  return st[C.R][b] >> C.k(0);
}
static double seq(LB &C, Scratch &S, const float *x, const float *xn, const float *xp, int N, int D, const float *x2 = nullptr, int B = 0) {
  static thread_local vector<vector<u32>> pa(512), st(512); const u32 pin = pick_pin(C, S, x, xp, N); const int w = C.W(0); u32 mem = pin; double tot = 0; List f; f.m.assign(C.M + 16, 0); f.c.assign(C.M + 16, 0);
  for (int q = 0; q < N / 256; q++) {
    const bool last = q == N / 256 - 1; const int T = 256 + (last ? 0 : D); f.n = 1; f.m[0] = mem; f.c[0] = 0; int after = 0; vector<int> aft(256); for (int t = 255; t >= 0; t--) { aft[t] = min(after, 1000); after += C.k(t); }
    for (int t = 0; t < T; t++) { u32 fm = 0, fv = 0; const int kk = C.k(t); if (last && aft[t] < w) { fm = (((1u << w) - 1) >> aft[t]) & ((1u << kk) - 1); fv = (pin >> aft[t]) & fm; }
      const int at = q * 256 + t; beam_step(C, S, f, t, t < 256 ? x[at] : xn[at], 1, &pa[t], &st[t], 0xffffffffu, fm, fv); if (!f.n) return 1e30; }
    int b = -1; float bc = 1e30f; for (int i = 0; i < f.n; i++) if ((!last || f.m[i] == pin) && f.c[i] < bc) { bc = f.c[i]; b = i; } if (b < 0) return 1e30;
    const bool re = B && !last; u32 at = 0;   // re: the tile's last B positions are searched again once its feedback is known up to those B (x2)
    for (int t = T - 1; t >= 0; t--) { const u32 s = st[t][b]; if (t == 255) mem = s & ((1u << w) - 1); if (t == 256 - B) at = s >> C.k(t); if (t < 256 - (re ? B : 0)) { const double e = madq(s) - (double)x[q * 256 + t]; tot += e * e; } b = pa[t][b]; }
    if (re) { f.n = 1; f.m[0] = at; f.c[0] = 0;
      for (int t = 256 - B; t < T; t++) beam_step(C, S, f, t, t < 256 ? x[q * 256 + t] : x2[q * 256 + t], 1, &pa[t], &st[t]);
      b = (int)(min_element(f.c.begin(), f.c.begin() + f.n) - f.c.begin());
      for (int t = T - 1; t >= 256 - B; t--) { const u32 s = st[t][b]; if (t == 255) mem = s & ((1u << w) - 1); if (t < 256) { const double e = madq(s) - (double)x[q * 256 + t]; tot += e * e; } b = pa[t][b]; } }
  }
  return tot;
}
int main(int argc, char **argv) {
  const double K = atof(arg(argc, argv, "K", "3")); const int L = atoi(arg(argc, argv, "L", "20")), first = atoi(arg(argc, argv, "first", "0")), nr = atoi(arg(argc, argv, "nr", "4")), n = atoi(arg(argc, argv, "n", "8")), N = 256 * n;
  LB C; Scratch S; C.L = L; C.P = 16; const int m = (int)lround(K * 16); for (int i = 0; i < 16; i++) C.kp[i] = (m >> 4) + ((i + 1) * (m & 15) / 16 - i * (m & 15) / 16);
  C.M = atoi(arg(argc, argv, "M", "16384")); C.R = 128; const double qs = 4.0 * (1 + (0x1EEE & 1023) / 1024.0) / 256, f = base_scale(K) * qs;
  for (int it = first; it < first + nr; it++) {
    vector<float> x(N), xn(N); vector<double> z(N);
    for (int q = 0; q < n; q++) { u64 r = 483 * 1000003ULL + (u64)(it * n + q) * 7919ULL + 17; for (int i = 0; i < 256; i++) x[q * 256 + i] = (float)(gauss(&r) / f); for (int i = 0; i < 256; i++) z[q * 256 + i] = gauss(&r); }
    const double one = [&] { double s = 0; for (int q = 0; q < n; q++) s += encode_chain(C, S, x.data() + 256 * q, 256); return s; }(), j = encode_chain(C, S, x.data(), N);
    printf("{\"K\":%g,\"L\":%d,\"M\":%d,\"n\":%d,\"ring\":%d,\"one\":%.6g,\"joint\":%.6g", K, L, C.M, n, it, one / N * f * f, j / N * f * f);
    const double sd = sqrt(j / N);
    const string rhos = arg(argc, argv, "rho", "0,0.005,0.02,0.07"), Ds = arg(argc, argv, "D", "32,64,128"); vector<float> xp(N);   // the pin's window sees the feedback of all the tiles: 5 x rho2
    for (size_t p = 0; p != string::npos && p <= rhos.size(); p = rhos.find(',', p), p += p != string::npos) for (size_t q = 0; q != string::npos && q <= Ds.size(); q = Ds.find(',', q), q += q != string::npos) {
      const double rho2 = atof(rhos.c_str() + p); const int D = atoi(Ds.c_str() + q), B = atoi(arg(argc, argv, "B", "0")); vector<float> x2(N); if (B) { u64 r = 99991ULL * (it + 1); for (int i = 0; i < N; i++) x2[i] = x[i] + (float)(gauss(&r) * sd * sqrt(rho2 * 2 * B / 256)); } for (int i = 0; i < N; i++) { xn[i] = x[i] + (float)(z[i] * sd * sqrt(rho2)); xp[i] = x[i] + (float)(z[i] * sd * sqrt(5 * rho2)); }
      printf(",\"D%d%s_%g\":%.6g", D, B ? "r" : "", rho2, seq(C, S, x.data(), xn.data(), xp.data(), N, D, x2.data(), B) / N * f * f); }
    printf("}\n"); fflush(stdout);
  }
}
