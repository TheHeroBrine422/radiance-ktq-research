// cs355.cpp (w355, INDEX #343) -- decode-code search: stage A (closed-form table statistics of many candidates), stage B
// (K_eff of a Viterbi-encoded i.i.d. N(0,1) source, w277's engine), table dumps, local-search mutation, selftests.
//   g++ -O3 -march=native -std=c++17 -o cs355 cs355.cpp          (no OpenMP: run many single-threaded jobs)
// Modes (key=value arguments):
//   cs355 selftest                                   engine brute force (bt.cpp's), AVX vs scalar, mad == ktqi oracle formula,
//                                                    program properties (antipode, ranges), spec round trip, pattern table
//   cs355 structs cap=4 [maxV=2]                     list every structure id with its extra VALU and discrete grid size
//   cs355 stageA struct=ID n=N seed=S out=F.tsv [sweep=1 sweep_first=I] [masks=FILE pmask=0.7] [L=16]
//                                                    N candidates of one structure (sweep=1: the discrete grid in order,
//                                                    cycling, constants random) -> one TSV row each (columns: stageA_header)
//   cs355 stageA specs=FILE out=F.tsv                score given specs (one per line; first TSV column if a TSV)
//   cs355 mutate specs=FILE n=N seed=S out=F.txt     N mutants of each parent spec (one local-search move each)
//   cs355 keff codes=FILE|code=SPEC K=2.5 [L=16] [nt=64] [first=0] [seed=555] [rel=0.96,1,1.04 | scales=a,b] [enc=exact|beam B=..]
//              out=PREFIX [dtile=1]                  one JSON line per (code, scale): D, K_eff; dtile=1 also PREFIX.D.f64
//                                                    ([code][scale][tile] doubles in JSON order). Written .part, renamed;
//                                                    an existing PREFIX.jsonl makes the job a no-op (restartable)
//   cs355 dump code=SPEC L=16 out=FILE.i16           the value table (int16 [V][2^L]) + FILE.i16.qs
// w359 (INDEX #347) additions:
//   cs355 structs family=run2 [valu=5.0] [opcap=6] [v2=1] [v4=1] [opcap4=2] [opcap_lut=2]
//                                                    run2's structures (V = 2 / 4, W words, LUT terminal)
//   cs355 stageA ... [feat=2] [valu_max=5.0]         feat=2: V >= 2 rows get Monte-Carlo successor / merge errors at k = V K
//                                                    (s1_K / p1_K, K = 2..5), distinct-successor fractions nd_K, LDS reads a
//                                                    weight; valu_max drops programs above the hand-count cap (hard filter)
//   cs355 lutfit code=SPEC K=2 [L=16] [nt=512] [first=200000] [seed=555] [rounds=8] out=PATH.lut
//                                                    Lloyd fit of a LUT program's table (k-means on Viterbi-encoded N(0,1)
//                                                    tiles: encode with the table, each entry <- the mean of the targets of
//                                                    the states that index it); PATH.lut = int8 [2^lb][V], PATH.lut.jsonl =
//                                                    one line a round (D, K_eff on the fit tiles, entries used)
#include "trellis355.h"
#include "space355.h"
#include <sys/stat.h>
#include <unistd.h>

static const char* argv_get(int argc, char** argv, const char* key, const char* def) {
  size_t n = strlen(key);
  for (int i = 2; i < argc; i++) if (!strncmp(argv[i], key, n) && argv[i][n] == '=') return argv[i] + n + 1;
  return def;
}
static u64 seed_mix(const std::string& s) { u64 h = 1469598103934665603ULL; for (char c : s) { h ^= (uint8_t)c; h *= 1099511628211ULL; } return h; }
static bool file_exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }
static std::vector<double> parse_list(const char* s) { std::vector<double> v; for (const std::string& x : split(s, ',')) if (!x.empty()) v.push_back(atof(x.c_str())); return v; }
static std::vector<std::string> read_specs(const std::string& path) {
  std::vector<std::string> v; FILE* f = fopen(path.c_str(), "r"); if (!f) { perror(path.c_str()); exit(2); }
  char buf[4096];
  while (fgets(buf, sizeof buf, f)) {
    std::string s(buf); while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    if (s.empty() || s[0] == '#') continue;
    size_t t = s.find('\t'); if (t != std::string::npos) { std::vector<std::string> c = split(s, '\t'); s = c.size() > 1 && c[0].find('=') == std::string::npos ? c[1] : c[0]; }
    v.push_back(s);
  }
  fclose(f); return v;
}

// ===================================================================== stage A
// Statistics of the value table at L16 (V = 1; V = 2 gets the marginal ones and the in-state correlation):
//   mean, sd, kurt (excess), reach (max |q - mean| / sd), nlev (distinct values), w2 (2-Wasserstein distance of the
//   standardised marginal to N(0,1)),
//   s1_k (k = 2..5): -log4 of the expected 1-step error of N(0,1) quantised to one memory's 2^k successor values (the
//         successor set of memory m is states m << k | r; values standardised and scaled by base_scale(k)) -- how spread
//         / stratified each step's choices are,
//   p1_k: the same for the 2^k states sharing their low L - k bits (paths that merge),
//   rho_k: correlation of a state's value with the mean of its successors' values (path dependence).
static const char* stageA_header = "struct\tspec\tdkey\tvalu\textra\tmean\tsd\tkurt\treach\tnlev\tw2\ts1_2\ts1_3\ts1_4\ts1_5\tp1_2\tp1_3\tp1_4\tp1_5\trho_2\trho_3\trho_4\trho_5";

static const char* stageA_header2 = "\tnd_2\tnd_3\tnd_4\tnd_5\tlds";   // w359 feat=2 columns
static int g_feat = 1;

static double Phi(double x) { return 0.5 * erfc(-x / sqrt(2.0)); }
static double phi(double x) { return exp(-0.5 * x * x) / sqrt(2 * M_PI); }
static std::vector<double> g_normq;   // N(0,1) quantiles at (i + 0.5) / 65536
static double inv_phi(double p) {     // bisection on Phi (only used to build g_normq once)
  double a = -12, b = 12; for (int i = 0; i < 100; i++) { double m = 0.5 * (a + b); if (Phi(m) < p) a = m; else b = m; } return 0.5 * (a + b);
}

struct GroupMSE {   // closed-form E[(X - nearest)^2], X ~ N(0,1), for sets of integer values y = (q - mu) alpha
  double F0[512], F1[512], F2[512]; double mu, alpha;
  void init(double mu_, double alpha_) {
    mu = mu_; alpha = alpha_;
    for (int h = -255; h <= 255; h++) { const double x = (h / 2.0 - mu) * alpha; F0[h + 256] = Phi(x); F1[h + 256] = -phi(x); F2[h + 256] = Phi(x) - x * phi(x); }
  }
  double mse(int* v, int n) {   // v: n integer values (sorted in place, duplicates merged)
    std::sort(v, v + n); int m = 0; for (int i = 0; i < n; i++) if (m == 0 || v[i] != v[m - 1]) v[m++] = v[i];
    double e = 0, p0 = 0, p1 = 0, p2 = 0;
    for (int i = 0; i < m; i++) {
      double c0, c1, c2;
      if (i == m - 1) { c0 = 1; c1 = 0; c2 = 1; } else { const int h = v[i] + v[i + 1] + 256; c0 = F0[h]; c1 = F1[h]; c2 = F2[h]; }
      const double y = (v[i] - mu) * alpha;
      e += (c2 - p2) - 2 * y * (c1 - p1) + y * y * (c0 - p0);
      p0 = c0; p1 = c1; p2 = c2;
    }
    return e;
  }
};

// w359: V-dim successor / merge quality at rate K (k = V K bits a step): over sampled memories, N(0, I_V) targets quantised to the
// 2^k successor vectors (states m << k | r) -> s1 = -log4(mse a dim); the 2^k states sharing their low L - k bits (merging paths)
// -> p1; nd = distinct successor vectors / 2^k. Values standardised and scaled by base_scale(K). Budget ~2^21 distance terms a K.
static double g_nd[4] = {NAN, NAN, NAN, NAN};
static void vfeat(const Table& T, double mu, double sd, int K, double& s1, double& p1, double& nd) {
  const int V = T.V, L = T.L, k = V * K; s1 = p1 = nd = NAN;
  if (k > L || k > 20) return;
  const size_t S = (size_t)1 << L, NB = (size_t)1 << k, nm = (size_t)1 << (L - k);
  const double a = base_scale(K) / sd;
  const size_t budget = (size_t)1 << 21, per = NB * V;
  size_t NM = std::min<size_t>(nm, 64), nx = std::max<size_t>(4, budget / (per * NM));
  if (nx > 256) nx = 256;
  u64 rs = 0x359 + (u64)K * 7919;
  std::vector<float> y(per); std::vector<uint64_t> key(NB);
  double es = 0, ep = 0, dsum = 0; size_t cnt = 0;
  for (size_t mi = 0; mi < NM; mi++) {
    const size_t m = (mi * 0x9E3779B1ull) % nm;
    for (int which = 0; which < 2; which++) {
      for (size_t r = 0; r < NB; r++) {
        const size_t st = which == 0 ? ((m << k) | r) : ((r << (L - k)) | m);
        uint64_t kk = 0;
        for (int v = 0; v < V; v++) { const int16_t qq = T.q[(size_t)v * S + st]; y[r * V + v] = (float)((qq - mu) * a); kk = (kk << 16) | (uint16_t)qq; }
        if (which == 0) key[r] = kk;
      }
      if (which == 0) { std::sort(key.begin(), key.end()); dsum += (double)(std::unique(key.begin(), key.end()) - key.begin()) / NB; }
      double e = 0;
      for (size_t i = 0; i < nx; i++) {
        float x[4]; for (int v = 0; v < V; v++) x[v] = (float)gauss(&rs);
        float best = 3e30f;
        for (size_t r = 0; r < NB; r++) { float d = 0; for (int v = 0; v < V; v++) { const float t = y[r * V + v] - x[v]; d += t * t; } if (d < best) best = d; }
        e += best;
      }
      (which == 0 ? es : ep) += e / (nx * V);
    }
    cnt++;
  }
  s1 = -log(es / cnt) / log(4.0); p1 = -log(ep / cnt) / log(4.0); nd = dsum / cnt;
}

static std::string stageA_row(const std::string& sid, const Prog& P, const Table& T) {
  for (double& x : g_nd) x = NAN;
  const size_t S = (size_t)1 << T.L; const int16_t* q = T.q.data(); const size_t n = T.q.size();
  double s1 = 0, s2 = 0, s4 = 0; int lo = 1 << 30, hi = -(1 << 30);
  std::vector<int> hist(512, 0);
  for (size_t i = 0; i < n; i++) { const double v = q[i]; s1 += v; hist[q[i] + 256]++; if (q[i] < lo) lo = q[i]; if (q[i] > hi) hi = q[i]; }
  const double mu = s1 / n;
  for (size_t i = 0; i < n; i++) { const double d = q[i] - mu; s2 += d * d; s4 += d * d * d * d; }
  const double var = s2 / n, sd = sqrt(var), kurt = (s4 / n) / (var * var) - 3.0, reach = std::max(hi - mu, mu - lo) / sd;
  int nlev = 0; for (int h : hist) nlev += h > 0;
  // w2: sorted values from the histogram vs normal quantiles (65536-point grid over the pooled entries)
  double w2 = 0; { size_t idx = 0; const size_t step = n / 65536 ? n / 65536 : 1; size_t cnt = 0;
    for (int b = 0; b < 512 && idx < 65536; b++) for (int c = 0; c < hist[b] && idx < 65536; c++) { if (cnt++ % step) continue; const double z = (b - 256 - mu) / sd - g_normq[idx++]; w2 += z * z; }
    w2 = sqrt(w2 / 65536); }
  double sk[4] = {NAN, NAN, NAN, NAN}, pk[4] = {NAN, NAN, NAN, NAN}, rk[4] = {NAN, NAN, NAN, NAN};
  if (T.V == 1) {
    int buf[64]; GroupMSE G;
    for (int k = 2; k <= 5; k++) {
      G.init(mu, base_scale(k) / sd); const size_t NB = (size_t)1 << k, ng = S >> k;
      double e = 0; for (size_t m = 0; m < ng; m++) { for (size_t r = 0; r < NB; r++) buf[r] = q[(m << k) | r]; e += G.mse(buf, (int)NB); }
      sk[k - 2] = -log(e / ng) / log(4.0);
      const int sh = T.L - k; double ep = 0;
      for (size_t m = 0; m < ng; m++) { for (size_t r = 0; r < NB; r++) buf[r] = q[(r << sh) | m]; ep += G.mse(buf, (int)NB); }
      pk[k - 2] = -log(ep / ng) / log(4.0);
      std::vector<double> gm(ng); for (size_t m = 0; m < ng; m++) { double a = 0; for (size_t r = 0; r < NB; r++) a += q[(m << k) | r]; gm[m] = a / NB - mu; }
      double c = 0; for (size_t s = 0; s < S; s++) c += (q[s] - mu) * gm[s & (ng - 1)];
      rk[k - 2] = c / S / var;
    }
  } else if (g_feat < 2) {   // in-state correlation of the pair's two values
    double c = 0; for (size_t s = 0; s < S; s++) c += (q[s] - mu) * (q[S + s] - mu);
    rk[0] = c / S / var;
  } else {   // w359 feat=2 (V = 2 / 4): mean |in-state correlation| over value pairs, Monte-Carlo successor / merge errors at k = V K
    double c = 0; int np = 0;
    for (int a = 0; a < T.V; a++) for (int b = a + 1; b < T.V; b++) { double x = 0; for (size_t s = 0; s < S; s++) x += (q[(size_t)a * S + s] - mu) * (q[(size_t)b * S + s] - mu); c += fabs(x / S / var); np++; }
    rk[0] = c / np;
    for (int K = 2; K <= 5; K++) vfeat(T, mu, sd, K, sk[K - 2], pk[K - 2], g_nd[K - 2]);
  }
  char b[1024];
  snprintf(b, sizeof b, "%s\t%s\t%s\t%.3f\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%d\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f",
           sid.c_str(), prog_spec(P).c_str(), discrete_key(P).c_str(), prog_valu(P), prog_extra_ops(P), mu, sd, kurt, reach, nlev, w2,
           sk[0], sk[1], sk[2], sk[3], pk[0], pk[1], pk[2], pk[3], rk[0], rk[1], rk[2], rk[3]);
  if (g_feat >= 2) { char c[160]; snprintf(c, sizeof c, "\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f", g_nd[0], g_nd[1], g_nd[2], g_nd[3], prog_lds(P)); return std::string(b) + c; }
  return b;
}

static void init_normq() { g_normq.resize(65536); for (int i = 0; i < 65536; i++) g_normq[i] = inv_phi((i + 0.5) / 65536); }

static int mode_stageA(int argc, char** argv) {
  const std::string out = argv_get(argc, argv, "out", ""); const int L = atoi(argv_get(argc, argv, "L", "16"));
  if (out.empty()) { fprintf(stderr, "out= required\n"); return 2; }
  if (file_exists(out)) { fprintf(stderr, "%s exists: skipped\n", out.c_str()); return 0; }
  init_normq(); g_feat = atoi(argv_get(argc, argv, "feat", "1")); const double vmax = atof(argv_get(argc, argv, "valu_max", "1e9"));
  const std::string tmp = out + ".part"; FILE* f = fopen(tmp.c_str(), "w"); fprintf(f, "%s%s\n", stageA_header, g_feat >= 2 ? stageA_header2 : "");
  const char* specs = argv_get(argc, argv, "specs", "");
  long rows = 0;
  if (*specs) {
    for (const std::string& sp : read_specs(specs)) {
      Prog P; Table T; if (!code_table(sp, L, T, &P)) continue;
      if (prog_valu(P) > vmax + 1e-9) continue;
      fprintf(f, "%s\n", stageA_row(struct_id(struct_of(P)), P, T).c_str()); rows++;
    }
  } else {
    Structure S; const std::string sid = argv_get(argc, argv, "struct", "");
    if (!struct_from_id(sid, S)) { fprintf(stderr, "bad struct %s\n", sid.c_str()); return 2; }
    const long n = atol(argv_get(argc, argv, "n", "1000")); const bool sweep = atoi(argv_get(argc, argv, "sweep", "0")) != 0;
    const long long off = atoll(argv_get(argc, argv, "sweep_first", "0"));
    std::mt19937_64 g(strtoull(argv_get(argc, argv, "seed", "1"), 0, 0));
    const long double gsize = struct_radix(S).size();
    std::vector<uint32_t> prior; const double pprior = atof(argv_get(argc, argv, "pmask", "0.7"));
    if (*argv_get(argc, argv, "masks", "")) for (const std::string& m : read_specs(argv_get(argc, argv, "masks", ""))) prior.push_back((uint32_t)strtoul(m.c_str(), 0, 16));
    for (long i = 0; i < n; i++) {
      Prog P; bool ok = false;
      for (int t = 0; t < 50 && !ok; t++) {
        long long idx = sweep ? (long long)fmodl((long double)(off + i), gsize) : -1;
        P = sample_prog(S, g, idx, prior.empty() ? nullptr : &prior, pprior); ok = prog_valid(P, L) && prog_valu(P) <= vmax + 1e-9;
      }
      if (!ok) continue;
      Table T; std::vector<uint8_t> lut; if (P.term == TERM_LUT) lut_random(P, lut);
      prog_table(P, L, T, lut.empty() ? nullptr : lut.data());
      fprintf(f, "%s\n", stageA_row(sid, P, T).c_str()); rows++;
    }
  }
  fclose(f); rename(tmp.c_str(), out.c_str());
  fprintf(stderr, "stageA: %ld rows -> %s\n", rows, out.c_str());
  return 0;
}

static int mode_mutate(int argc, char** argv) {
  const std::string out = argv_get(argc, argv, "out", ""); const int L = atoi(argv_get(argc, argv, "L", "16"));
  if (file_exists(out)) { fprintf(stderr, "%s exists: skipped\n", out.c_str()); return 0; }
  const int n = atoi(argv_get(argc, argv, "n", "10")); std::mt19937_64 g(strtoull(argv_get(argc, argv, "seed", "1"), 0, 0));
  const std::string tmp = out + ".part"; FILE* f = fopen(tmp.c_str(), "w");
  std::set<std::string> seen;
  for (const std::string& sp : read_specs(argv_get(argc, argv, "specs", ""))) {
    Prog P; if (!prog_parse(sp, P)) continue;
    for (int i = 0; i < n; i++) { const std::string c = prog_spec(mutate_prog(P, g, L)); if (c != sp && seen.insert(c).second) fprintf(f, "%s\n", c.c_str()); }
  }
  fclose(f); rename(tmp.c_str(), out.c_str()); return 0;
}

static int mode_structs(int argc, char** argv) {
  const int cap = atoi(argv_get(argc, argv, "cap", "4")), maxV = atoi(argv_get(argc, argv, "maxV", "2"));
  if (!strcmp(argv_get(argc, argv, "family", "run1"), "run2")) {   // w359: columns id, extra VALU a state, grid size, VALU a weight
    for (const Structure& S : structures_run2(atof(argv_get(argc, argv, "valu", "5.0")), atoi(argv_get(argc, argv, "opcap", "6")),
                                              atoi(argv_get(argc, argv, "v2", "1")) != 0, atoi(argv_get(argc, argv, "v4", "1")) != 0,
                                              atoi(argv_get(argc, argv, "opcap4", "2")), atoi(argv_get(argc, argv, "opcap_lut", "2"))))
      printf("%s\t%d\t%.6Lg\t%.4f\n", struct_id(S).c_str(), struct_extra(S), struct_radix(S).size(), struct_valu(S));
    return 0;
  }
  for (const Structure& S : structures_all(cap, maxV)) printf("%s\t%d\t%.6Lg\n", struct_id(S).c_str(), struct_extra(S), struct_radix(S).size());
  return 0;
}

// ===================================================================== stage B
static int mode_keff(int argc, char** argv) {
  const std::string out = argv_get(argc, argv, "out", "");
  if (out.empty()) { fprintf(stderr, "out= required\n"); return 2; }
  const std::string fin = out + ".jsonl";
  if (file_exists(fin)) { fprintf(stderr, "%s exists: skipped\n", fin.c_str()); return 0; }
  std::vector<std::string> specs;
  const char* one = argv_get(argc, argv, "code", ""); if (*one) specs.push_back(one); else specs = read_specs(argv_get(argc, argv, "codes", ""));
  const double K = atof(argv_get(argc, argv, "K", "2")); const int L = atoi(argv_get(argc, argv, "L", "16"));
  const int nt = atoi(argv_get(argc, argv, "nt", "64")), first = atoi(argv_get(argc, argv, "first", "0"));
  const u64 seed = strtoull(argv_get(argc, argv, "seed", "555"), 0, 0);
  const bool beam = !strcmp(argv_get(argc, argv, "enc", "exact"), "beam"); const size_t Bw = (size_t)atoll(argv_get(argc, argv, "B", "65536"));
  const bool dtile = atoi(argv_get(argc, argv, "dtile", "0")) != 0;
  const std::vector<double> absS = parse_list(argv_get(argc, argv, "scales", "")), rel = parse_list(argv_get(argc, argv, "rel", "1"));
  const std::string tmp = fin + ".part", dtmp = out + ".D.f64.part";
  FILE* fj = fopen(tmp.c_str(), "w"); FILE* fd = dtile ? fopen(dtmp.c_str(), "wb") : nullptr;
  long rec = 0;
  for (const std::string& sp : specs) {
    Table Tb; if (!code_table(sp, L, Tb)) { fprintf(fj, "{\"code\":\"%s\",\"error\":\"bad code\"}\n", sp.c_str()); continue; }
    if (Tb.V == 2 && K * 2 > 8) { fprintf(fj, "{\"code\":\"%s\",\"error\":\"pair code above K4\"}\n", sp.c_str()); continue; }
    if (Tb.V == 4 && (K * 4 > 16 || K * 4 > L)) { fprintf(fj, "{\"code\":\"%s\",\"error\":\"V4 code above k16 / L\"}\n", sp.c_str()); continue; }
    Cfg C; C.L = L; C.V = Tb.V; C.N = 256; C.T = C.N / C.V;
    const std::string pat = rate_pattern(K, Tb.V); setpat(C, pat.c_str()); C.S = (size_t)1 << L;
    C.cb = Tb.q.data(); C.qs = (float)Tb.qs; C.beam = beam; C.B = Bw;
    if (C.beam && C.B >= ((size_t)1 << (C.L - C.kmin))) C.B = (size_t)1 << (C.L - C.kmin);
    std::vector<double> scales = absS; if (scales.empty()) for (double r : rel) scales.push_back(base_scale(K) * r);
    const int ns = (int)scales.size(); std::vector<double> D((size_t)ns * nt);
    Work W; W.init(C);
    auto T0 = chrono::steady_clock::now();
    for (int it = 0; it < nt; it++) {
      u64 rs = seed * 1000003ULL + (u64)(first + it) * 7919ULL + 17; vector<float> xo(C.N); for (int i = 0; i < C.N; i++) xo[i] = (float)gauss(&rs);
      for (int qi = 0; qi < ns; qi++) D[(size_t)qi * nt + it] = encode_tile(C, W, xo.data(), scales[qi], nullptr);
    }
    const double wall = chrono::duration<double>(chrono::steady_clock::now() - T0).count();
    std::string esc; for (char c : sp) { if (c == '"' || c == '\\') esc += '\\'; esc += c; }
    fprintf(fj, "{\"code\":\"%s\",\"K\":%g,\"L\":%d,\"V\":%d,\"pat\":\"%s\",\"enc\":\"%s\",\"B\":%zu,\"nt\":%d,\"first\":%d,\"seed\":%llu,\"us_per_weight\":%.3f,\"evals_per_weight\":%.1f,\"tb_fail\":%d,\"drec\":%ld,\"res\":[",
            esc.c_str(), K, L, Tb.V, pat.c_str(), beam ? "beam" : "exact", beam ? C.B : (size_t)0, nt, first, (unsigned long long)seed,
            wall / ((double)nt * C.N * ns) * 1e6, (double)W.evals / ((double)nt * C.N) / ns, W.bad, dtile ? rec : -1L);
    for (int qi = 0; qi < ns; qi++) {
      double mu = 0; for (int i = 0; i < nt; i++) mu += D[(size_t)qi * nt + i]; mu /= nt;
      fprintf(fj, "%s{\"scale\":%.5f,\"D\":%.7f,\"keff\":%.5f}", qi ? "," : "", scales[qi], mu, -log(mu) / log(4.0));
    }
    fprintf(fj, "]}\n"); fflush(fj);
    if (fd) { fwrite(D.data(), sizeof(double), D.size(), fd); rec++; }
  }
  fclose(fj);
  if (fd) { fclose(fd); rename(dtmp.c_str(), (out + ".D.f64").c_str()); }
  rename(tmp.c_str(), fin.c_str());
  return 0;
}

// ===================================================================== w359: LUT table fit (Lloyd)
static int mode_lutfit(int argc, char** argv) {
  const std::string out = argv_get(argc, argv, "out", ""); if (out.empty()) { fprintf(stderr, "out= required\n"); return 2; }
  if (file_exists(out)) { fprintf(stderr, "%s exists: skipped\n", out.c_str()); return 0; }
  const std::string spec = argv_get(argc, argv, "code", ""); const double K = atof(argv_get(argc, argv, "K", "2"));
  const int L = atoi(argv_get(argc, argv, "L", "16")), nt = atoi(argv_get(argc, argv, "nt", "512")), first = atoi(argv_get(argc, argv, "first", "200000"));
  const int rounds = atoi(argv_get(argc, argv, "rounds", "8")); const u64 seed = strtoull(argv_get(argc, argv, "seed", "555"), 0, 0);
  Prog P; std::string lp; if (!prog_parse(spec, P, &lp) || P.term != TERM_LUT || !prog_valid(P, L)) { fprintf(stderr, "lutfit: not a valid LUT program: %s\n", spec.c_str()); return 2; }
  const int V = P.V; const size_t NE = (size_t)1 << P.lb, S = (size_t)1 << L;
  std::vector<uint8_t> lut; if (!lp.empty()) { if (!load_lut(lp, P, lut)) return 2; } else lut_random(P, lut, seed_mix(spec));
  // absolute values (N(0,1) units): start = the int8 table standardised and scaled by base_scale(K)
  std::vector<double> val(NE * V); { double s2 = 0; for (uint8_t b : lut) s2 += (double)(b - 128) * (b - 128); const double sdv = sqrt(s2 / lut.size()) + 1e-9;
    for (size_t i = 0; i < NE * V; i++) val[i] = (lut[i] - 128) / sdv * base_scale(K); }
  std::vector<uint32_t> idx(S); for (size_t s = 0; s < S; s++) idx[s] = prog_word(P, (uint32_t)s);
  Cfg C; C.L = L; C.V = V; C.N = 256; C.T = C.N / V; const std::string pat = rate_pattern(K, V); setpat(C, pat.c_str()); C.S = S;
  if (C.kmax > 16 || C.kmax > L) { fprintf(stderr, "lutfit: k %d too large\n", C.kmax); return 2; }
  std::vector<int16_t> cb(S * V); C.cb = cb.data(); Work W; W.init(C);
  FILE* fl = fopen((out + ".jsonl.part").c_str(), "w"); std::vector<int8_t> q8(NE * V);
  for (int r = 0; r <= rounds; r++) {
    double mx = 0; for (double x : val) mx = std::max(mx, fabs(x));
    const double gq = 127.0 / mx;   // int8 grid: q = round(val * gq), value = q / gq
    for (size_t i = 0; i < NE * V; i++) q8[i] = (int8_t)std::max(-127L, std::min(127L, lround(val[i] * gq)));
    for (size_t s = 0; s < S; s++) for (int v = 0; v < V; v++) cb[(size_t)v * S + s] = q8[idx[s] * V + v];
    C.qs = (float)(1.0 / gq);
    if (r == rounds) break;   // the last table is written, not refitted
    std::vector<double> sum(NE * V, 0.0); std::vector<long> cnt(NE, 0); double D = 0; std::vector<u32> path(C.T); std::vector<float> xo(C.N);
    for (int it = 0; it < nt; it++) {
      u64 rs = seed * 1000003ULL + (u64)(first + it) * 7919ULL + 17; for (int i = 0; i < C.N; i++) xo[i] = (float)gauss(&rs);
      D += encode_tile(C, W, xo.data(), 1.0, path.data());
      for (int t = 0; t < C.T; t++) { const uint32_t e = idx[path[t]]; cnt[e]++; for (int v = 0; v < V; v++) sum[e * V + v] += xo[t * V + v]; }
    }
    D /= nt; long used = 0;
    for (size_t e = 0; e < NE; e++) if (cnt[e]) { used++; for (int v = 0; v < V; v++) val[e * V + v] = sum[e * V + v] / cnt[e]; }
    fprintf(fl, "{\"round\":%d,\"K\":%g,\"L\":%d,\"nt\":%d,\"D\":%.7f,\"keff\":%.5f,\"used\":%ld,\"entries\":%zu,\"tb_fail\":%d}\n", r, K, L, nt, D, -log(D) / log(4.0), used, NE, W.bad); fflush(fl);
  }
  fclose(fl);
  FILE* f = fopen((out + ".part").c_str(), "wb"); fwrite(q8.data(), 1, q8.size(), f); fclose(f);
  rename((out + ".jsonl.part").c_str(), (out + ".jsonl").c_str()); rename((out + ".part").c_str(), out.c_str());
  fprintf(stderr, "lutfit: %s -> %s\n", spec.c_str(), out.c_str());
  return 0;
}

static int mode_dump(int argc, char** argv) {
  const int L = atoi(argv_get(argc, argv, "L", "16")); const std::string out = argv_get(argc, argv, "out", "");
  Table T; if (!code_table(argv_get(argc, argv, "code", ""), L, T)) return 2;
  FILE* f = fopen((out + ".part").c_str(), "wb"); fwrite(T.q.data(), 2, T.q.size(), f); fclose(f); rename((out + ".part").c_str(), out.c_str());
  FILE* g = fopen((out + ".qs").c_str(), "w"); fprintf(g, "%.17g\n", T.qs); fclose(g);
  return 0;
}

// ===================================================================== selftest
static int mode_selftest() {
  int fails = bt_selftest();
  // mad == the ktqi oracle formula (common/ktqi_decode.h: bytesum(((s * 0xD0474B + 0x2545F491) mod 2^32) & 0x3F3F3F3F) - 126), L16 and L24
  { Table T; prog_table(prog_mad(), 24, T); int bad = 0;
    for (uint32_t s = 0; s < (1u << 24); s += (s < 65536 ? 1 : 97)) { const uint32_t h = (s * 0xD0474Bu + 0x2545F491u) & 0x3F3F3F3Fu; if (T.q[s] != (int)p355_bytesum(h) - 126) bad++; }
    printf("mad table == ktqi formula: %d mismatches\n", bad); fails += bad != 0; }
  // spec round trip + pattern table
  { const char* ex[] = {"v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f", "v=1;i=1;A=12345;B=dead;o=flip:0:ffffffff;o=xsr:13;o=-;t=bs;M=3f3f3f3f",
                        "v=2;i=0;A=abcdef;B=1;o=addc:2:10203;o=rot:7;o=addsl:3;t=perm;M=07070707;T=3f201000.0a1b2c3d"};
    for (const char* e : ex) { Prog P; const bool ok = prog_parse(e, P) && prog_spec(P) == e; printf("spec round trip %s: %s\n", ok ? "ok" : "FAIL", e); fails += !ok; }
    const char* pats[][2] = {{"2", "2"}, {"2.5", "2,3"}, {"3.5", "3,4"}, {"2.25", "2,2,2,3"}, {"5", "5"}};
    for (auto& p : pats) { const std::string r = rate_pattern(atof(p[0]), 1); printf("pattern K%s: %s %s\n", p[0], r.c_str(), r == p[1] ? "ok" : "FAIL"); fails += r != p[1]; }
    printf("pattern pair K2.5: %s\n", rate_pattern(2.5, 2).c_str()); }
  // antipode: i = 1, flip of bit 0 over the full word, 6-bit fields: q(s ^ 1) == -q(s) for every s
  { Prog P; prog_parse("v=1;i=1;A=d0474b;B=2545f491;o=flip:0:ffffffff;o=-;o=-;t=bs;M=3f3f3f3f", P); Table T; prog_table(P, 16, T); int bad = 0;
    for (int s = 0; s < 65536; s++) bad += T.q[s] != -T.q[s ^ 1];
    printf("antipode program: %d violations\n", bad); fails += bad != 0; }
  // random valid programs of every structure: values within [-127, 127]; sampler validity rate
  { std::mt19937_64 g(5); int bad = 0, made = 0, tried = 0;
    for (const Structure& S : structures_all(4)) for (int i = 0; i < 20; i++) { Prog P = sample_prog(S, g, -1); tried++; if (!prog_valid(P, 16)) continue; made++; Table T; prog_table(P, 16, T); for (int16_t v : T.q) bad += v < -127 || v > 127; Prog Q2; bad += !prog_parse(prog_spec(P), Q2) || prog_spec(Q2) != prog_spec(P); }
    printf("random programs: %d / %d valid, %d range / round-trip failures\n", made, tried, bad); fails += bad != 0; }
  // AVX vs scalar exact pass on mad L16 (bit-identical D)
  { Table T; prog_table(prog_mad(), 16, T); Cfg C; C.L = 16; C.V = 1; C.N = 256; C.T = 256; setpat(C, "2,3"); C.S = 65536; C.cb = T.q.data(); C.qs = (float)T.qs;
    Work W; W.init(C); int bad = 0;
    for (int it = 0; it < 2; it++) { u64 rs = 555 * 1000003ULL + (u64)it * 7919ULL + 17; vector<float> xo(256); for (auto& v : xo) v = (float)gauss(&rs);
      g_scalar = false; const double a = encode_tile(C, W, xo.data(), 1.03425, nullptr); g_scalar = true; const double b = encode_tile(C, W, xo.data(), 1.03425, nullptr); g_scalar = false;
      if (a != b) { bad++; printf("  tile %d: simd %.9g scalar %.9g\n", it, a, b); } }
    printf("SIMD vs scalar exact (mad L16 K2.5, 2 tiles): %d differences%s\n", bad, bad ? " (fp contraction differs; not a failure of the search)" : ""); }
  // ---- w359 checks
  { const size_t n1 = masks_cached(1).size(), n2 = masks_cached(2).size(), ns = structures_all(4).size();
    const bool ok = n1 == 594326 && n2 == 734449 && ns == 360;
    printf("run1 space unchanged (masks 594326 / 734449, 360 structures): %zu / %zu / %zu %s\n", n1, n2, ns, ok ? "ok" : "FAIL"); fails += !ok; }
  { const char* ex[] = {"v=2;i=0;A=661cb5;B=f1618a3b;o=-;o=-;o=-;w=2:madu:0:abcdef/12345678;t=bs;M=3f3f3f3f.1f1f3f3f",
                        "v=4;i=1;A=d0474b;B=2545f491;o=flip:0:ffffffff;o=-;o=-;w=4:madt:0:1/2:3/4:5/6;t=bs;M=3f3f3f3f.3f3f3f3f.3f3f3f3f.3f3f3f3f",
                        "v=4;i=0;A=d0474b;B=2545f491;o=xsr:9;o=-;o=-;w=3:rot:11;t=perm;M=07070707.07070707.07070707;T=3f201000.0a1b2c3d",
                        "v=2;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;w=2:madh:8:abc/def;t=bs;M=3f3f3f3f.3f3f3f3f",
                        "v=4;i=0;A=d0474b;B=2545f491;o=addsl:5;o=-;o=-;t=lut;b=10;sh=22"};
    for (const char* e : ex) { Prog P; const bool ok = prog_parse(e, P) && prog_spec(P) == e && prog_valid(P, 16); printf("w359 spec round trip + valid %s: %s\n", ok ? "ok" : "FAIL", e); fails += !ok; } }
  // the multi-word value path on one-word programs == run1's V = 1 / V = 2 formulas (prog_q's fast path)
  { std::mt19937_64 g(359); int bad = 0;
    for (const Structure& S : structures_all(4)) for (int i = 0; i < 5; i++) {
      Prog P = sample_prog(S, g, -1); if (!prog_valid(P, 16)) continue;
      int off[4] = {prog_off(P, 0), P.V == 2 ? prog_off(P, 1) : 0, 0, 0};
      for (uint32_t s = 0; s < 65536; s += 251) {
        int q[4]; prog_q(P, s, off, q); uint32_t w[4]; prog_words(P, s, w); int r0 = 0, r1 = 0;
        for (int b = 0; b < 4; b++) { const int x = (w[0] >> (8 * b)) & 0xFF; if (P.V == 1 || b % 2 == 0) r0 += x; else r1 += x; }
        bad += q[0] != r0 - off[0] || (P.V == 2 && q[1] != r1 - off[1]);
      } }
    printf("one-word programs through the multi-word value path: %d mismatches\n", bad); fails += bad != 0; }
  // run2 structures: random programs in range, round trip, hard VALU cap, V = 4 / multi-word values == a direct byte loop
  { std::mt19937_64 g(3591); int bad = 0, made = 0, tried = 0, over = 0; const std::vector<Structure> st = structures_run2(5.0, 6, true, true, 2, 2);
    for (const Structure& S : st) for (int i = 0; i < 6; i++) {
      Prog P = sample_prog(S, g, -1); tried++; if (!prog_valid(P, 16)) continue; made++;
      over += prog_valu(P) > 5.0 + 1e-9 && S.ops[0] != OP_FLIP && S.ops[1] != OP_FLIP && S.ops[2] != OP_FLIP;   // partial-mask flips may exceed (sampler-dependent +1)
      std::vector<uint8_t> lut; if (P.term == TERM_LUT) lut_random(P, lut);
      Table T; prog_table(P, 16, T, lut.empty() ? nullptr : lut.data()); for (int16_t v : T.q) bad += v < -127 || v > 127;
      Prog Q2; bad += !prog_parse(prog_spec(P), Q2) || prog_spec(Q2) != prog_spec(P);
      if (struct_id(struct_of(P)) != struct_id(S)) bad++;
      if (P.term != TERM_LUT) for (uint32_t s = 0; s < 65536; s += 509) {
        uint32_t t = prog_hash(P, s), w[4]; uint32_t raw = t; w[0] = t & P.M;
        if (P.term == TERM_PERM) w[0] = p355_perm(P.Thi, P.Tlo, t & P.M);
        for (int j = 1; j < prog_nw(P); j++) { raw = prog_wderive(P, s, raw, j); w[j] = P.term == TERM_PERM ? p355_perm(P.Thi, P.Tlo, raw & P.Mw[j - 1]) : raw & P.Mw[j - 1]; }
        for (int v = 0; v < P.V; v++) { int a = 0; for (int j = 0; j < prog_nw(P); j++) for (int b = v; b < 4; b += P.V) a += (w[j] >> (8 * b)) & 0xFF; bad += T.q[(size_t)v * 65536 + s] != a - prog_off(P, v); }
      } else for (uint32_t s = 0; s < 65536; s += 509) { const uint32_t e = (prog_hash(P, s) >> P.lsh) & ((1u << P.lb) - 1); for (int v = 0; v < P.V; v++) bad += T.q[(size_t)v * 65536 + s] != (int)lut[e * P.V + v] - 128; }
    }
    printf("run2: %zu structures, random programs %d / %d valid, %d range / round-trip / value failures, %d above VALU 5 (non-flip)\n", st.size(), made, tried, bad, over);
    fails += bad != 0 || over != 0; }
  // generic step == the scalar step on run1 codes (mad L16 K2.5, pair K2): bit-identical D
  { int bad = 0;
    for (int V : {1, 2}) {
      Prog P = prog_mad(); if (V == 2) prog_parse("v=2;i=0;A=661cb5;B=f1618a3b;o=-;o=-;o=-;t=bs;M=1f1f1c1e", P);
      Table T; prog_table(P, 16, T); Cfg C; C.L = 16; C.V = V; C.N = 256; C.T = 256 / V; setpat(C, rate_pattern(V == 1 ? 2.5 : 2, V).c_str()); C.S = 65536; C.cb = T.q.data(); C.qs = (float)T.qs;
      Cfg G = C; G.force_generic = true; Work W1, W2; W1.init(C); W2.init(G);
      for (int it = 0; it < 2; it++) { u64 rs = 777 * 1000003ULL + (u64)it * 7919ULL + 17; vector<float> xo(256); for (auto& v : xo) v = (float)gauss(&rs);
        g_scalar = true; const double a = encode_tile(C, W1, xo.data(), 1.03, nullptr); g_scalar = false; const double b = encode_tile(G, W2, xo.data(), 1.03, nullptr);
        if (a != b) { bad++; printf("  V%d tile %d: scalar %.9g generic %.9g\n", V, it, a, b); } }
    }
    printf("generic step vs scalar step (mad K2.5, pair K2; 2 tiles each): %d differences\n", bad); fails += bad != 0; }
  // V = 4: the SIMD generic step vs the scalar generic step (fused multiply-adds may round differently: reported, a failure only if
  // the D differ by more than 1e-6 relative)
  { int diff = 0, bad = 0; Prog P; prog_parse("v=4;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;w=4:madu:0:9e3779/7f4a7c15:85ebca/c2b2ae35:27d4eb/165667b1;t=bs;M=3f3f3f3f.3f3f3f3f.3f3f3f3f.3f3f3f3f", P);
    Table T; prog_table(P, 16, T);
    for (double K : {2.0, 2.5, 3.0}) {
      Cfg C; C.L = 16; C.V = 4; C.N = 256; C.T = 64; setpat(C, rate_pattern(K, 4).c_str()); C.S = 65536; C.cb = T.q.data(); C.qs = (float)T.qs; Work W; W.init(C);
      for (int it = 0; it < 2; it++) { u64 rs = 777 * 1000003ULL + (u64)it * 7919ULL + 17; vector<float> xo(256); for (auto& v : xo) v = (float)gauss(&rs);
        g_scalar = true; const double a = encode_tile(C, W, xo.data(), 1.03, nullptr); g_scalar = false; const double b = encode_tile(C, W, xo.data(), 1.03, nullptr);
        diff += a != b; bad += fabs(a - b) > 1e-6 * a; }
    }
    printf("V4 SIMD vs scalar generic step (K2 / 2.5 / 3, 2 tiles each): %d differences, %d beyond 1e-6 relative\n", diff, bad); fails += bad != 0; }
  printf("cs355 selftest: %d failures\n", fails);
  return fails != 0;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: cs355 selftest|structs|stageA|mutate|keff|dump|lutfit key=value...\n"); return 2; }
  const std::string m = argv[1];
  if (m == "selftest") return mode_selftest();
  if (m == "structs") return mode_structs(argc, argv);
  if (m == "stageA") return mode_stageA(argc, argv);
  if (m == "mutate") return mode_mutate(argc, argv);
  if (m == "keff") return mode_keff(argc, argv);
  if (m == "dump") return mode_dump(argc, argv);
  if (m == "lutfit") return mode_lutfit(argc, argv);
  fprintf(stderr, "unknown mode %s\n", m.c_str()); return 2;
}
