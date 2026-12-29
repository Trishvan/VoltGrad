// cnnstudy: trains a small CNN on CIFAR-10 with integer arithmetic and compares
// rules for storing the training state. One process trains one configuration.
//
// All integer matrix products run in double-precision registers. A double holds every
// integer up to 2^53 exactly, and check() stops the program if a product could pass
// that bound, so the results equal those of 64-bit integer arithmetic. "-verify"
// repeats the first steps with plain int64 loops and compares the weights.
//
// Build: gcc -O3 -march=native -o cnn cnn.c -lm
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>

typedef int64_t i64;
typedef uint64_t u64;
#define NL 5 // 4 convolutions and one fully connected layer
#define ONE 65536

enum { FLOOR, NEAR, STOCH };
enum { K_INT, K_FLOAT, K_QAT, K_DFXP, K_APT };

// layer: ci -> co channels, input side hi, stride st, output side ho; kernel 3x3, pad 1
typedef struct { int ci, co, hi, st, ho, K, N; } Layer;
static Layer L[NL] = {
  {3, 16, 32, 1, 32}, {16, 32, 32, 2, 16}, {32, 64, 16, 2, 8}, {64, 64, 8, 2, 4}, {1024, 10, 1, 1, 1}};

// ---- configuration
static char name[64] = "run", outf[256] = "cnn.jsonl", dir[256] = ".";
static int kind = K_INT, fw = 16, qv = 32, qg = 32, prodfloor = 0, rnd = NEAR, sat = 0, vsat = 0, wbits = 8,
           fbits = 10, epochs = 12, batch = 64, seed = 1, val = 0, verify = 0, maxsteps = 0, aptevery = 0,
           os = 3; // the output layer computes (w.x + b) / 2^os, a plain shift that keeps the squared loss stable
static i64 lr = 131, beta = 58982;
static double tmin = 6.0;
// Sensitivity-gated widening. tau > 0: weights, momentum and gradient sums are clipped, and a
// tensor widens only when clipping would discard more than a share tau of what it stores.
// qa >= 0: activations kept for the backward pass are rounded to qa fraction bits, plus one
// mask bit for the sign of the ReLU input, and capped by the same rule with threshold taua.
static double tau = 0, taua = 0.01;
static int qa = -1;

// ---- random numbers
static u64 rs = 88172645463325252ULL;
static inline u64 rnext(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static u64 is; // separate stream for data order, flips and initial weights
static u64 inext(void) { u64 z = (is += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static double irand(void) { return (inext() >> 11) * 0x1p-53; }

static inline i64 shr(i64 v, int s, int mode) {
  if (s <= 0) return v * ((i64)1 << -s);
  if (mode == NEAR) return (v + ((i64)1 << (s - 1))) >> s;
  if (mode == STOCH) return (v + (i64)(rnext() >> (64 - s))) >> s;
  return v >> s;
}
static int width(i64 orv) { int n = 1; while (orv) { n++; orv >>= 1; } return n < 2 ? 2 : n; }
static int widthof(const i64 *a, int n) { i64 o = 0; for (int i = 0; i < n; i++) o |= a[i] ^ (a[i] >> 63); return width(o); }

// ---- kernels on doubles
typedef double vd __attribute__((vector_size(64), aligned(8)));
#define VL 8
static inline vd sp(double x) { return (vd){x, x, x, x, x, x, x, x}; }

// C[m x n] += A[m x k] * B[k x n]; n is a multiple of 8 (rows padded)
static void gemm(int m, int n, int k, const double *A, int as, int trans, const double *B, int bs, double *C, int cs) {
#define AA(i, p) (trans ? A[(p) * (long)as + (i)] : A[(i) * (long)as + (p)])
  for (int j = 0; j < n; j += 2 * VL) {
    int two = j + VL < n;
    for (int i = 0; i < m; i += 8) {
      int r = m - i < 8 ? m - i : 8;
      vd c[8][2];
      for (int q = 0; q < r; q++) { c[q][0] = *(vd *)(C + (i + q) * (long)cs + j); if (two) c[q][1] = *(vd *)(C + (i + q) * (long)cs + j + VL); }
      if (r == 8 && two) {
        vd a0 = c[0][0], a1 = c[0][1], b0 = c[1][0], b1 = c[1][1], c0 = c[2][0], c1 = c[2][1], d0 = c[3][0], d1 = c[3][1],
           e0 = c[4][0], e1 = c[4][1], f0 = c[5][0], f1 = c[5][1], g0 = c[6][0], g1 = c[6][1], h0 = c[7][0], h1 = c[7][1];
        for (int p = 0; p < k; p++) {
          vd x = *(vd *)(B + p * (long)bs + j), y = *(vd *)(B + p * (long)bs + j + VL), s;
          s = sp(AA(i, p)); a0 += s * x; a1 += s * y;
          s = sp(AA(i + 1, p)); b0 += s * x; b1 += s * y;
          s = sp(AA(i + 2, p)); c0 += s * x; c1 += s * y;
          s = sp(AA(i + 3, p)); d0 += s * x; d1 += s * y;
          s = sp(AA(i + 4, p)); e0 += s * x; e1 += s * y;
          s = sp(AA(i + 5, p)); f0 += s * x; f1 += s * y;
          s = sp(AA(i + 6, p)); g0 += s * x; g1 += s * y;
          s = sp(AA(i + 7, p)); h0 += s * x; h1 += s * y;
        }
        c[0][0] = a0; c[0][1] = a1; c[1][0] = b0; c[1][1] = b1; c[2][0] = c0; c[2][1] = c1; c[3][0] = d0; c[3][1] = d1;
        c[4][0] = e0; c[4][1] = e1; c[5][0] = f0; c[5][1] = f1; c[6][0] = g0; c[6][1] = g1; c[7][0] = h0; c[7][1] = h1;
      } else
        for (int p = 0; p < k; p++) {
          vd x = *(vd *)(B + p * (long)bs + j), y = two ? *(vd *)(B + p * (long)bs + j + VL) : x;
          for (int q = 0; q < r; q++) { vd s = sp(AA(i + q, p)); c[q][0] += s * x; if (two) c[q][1] += s * y; }
        }
      for (int q = 0; q < r; q++) { *(vd *)(C + (i + q) * (long)cs + j) = c[q][0]; if (two) *(vd *)(C + (i + q) * (long)cs + j + VL) = c[q][1]; }
    }
  }
}

// G[m x k] += D[m x n] * X[k x n]^T. With pf every product is first shifted down by 16
// bits with a floor, which is what voltgrad/core does.
static void gemmt(int m, int k, int n, const double *D, int ds, const double *X, int xs, double *G, int pf) {
  const __m512d inv = _mm512_set1_pd(1.0 / 65536);
  for (int n0 = 0; n0 < n; n0 += 256) {
    int n1 = n0 + 256 < n ? n0 + 256 : n;
    for (int i = 0; i < m; i += 4)
      for (int p = 0; p < k; p += 4) {
        int a = m - i < 4 ? m - i : 4, b = k - p < 4 ? k - p : 4;
        const double *d = D + i * (long)ds, *x = X + p * (long)xs;
        __m512d s[4][4];
        for (int q = 0; q < 16; q++) s[q / 4][q % 4] = _mm512_setzero_pd();
        if (!pf && a == 4 && b == 4) {
#define EACH(F) F(0, 0) F(0, 1) F(0, 2) F(0, 3) F(1, 0) F(1, 1) F(1, 2) F(1, 3) F(2, 0) F(2, 1) F(2, 2) F(2, 3) F(3, 0) F(3, 1) F(3, 2) F(3, 3)
#define DEF(u, v) __m512d s##u##v = _mm512_setzero_pd();
#define MAC(u, v) s##u##v = _mm512_fmadd_pd(d##u, x##v, s##u##v);
#define OUT(u, v) s[u][v] = s##u##v;
          EACH(DEF)
          for (int t = n0; t < n1; t += VL) {
            __m512d d0 = _mm512_loadu_pd(d + t), d1 = _mm512_loadu_pd(d + ds + t), d2 = _mm512_loadu_pd(d + 2L * ds + t), d3 = _mm512_loadu_pd(d + 3L * ds + t);
            __m512d x0 = _mm512_loadu_pd(x + t), x1 = _mm512_loadu_pd(x + xs + t), x2 = _mm512_loadu_pd(x + 2L * xs + t), x3 = _mm512_loadu_pd(x + 3L * xs + t);
            EACH(MAC)
          }
          EACH(OUT)
        } else
          for (int u = 0; u < a; u++) for (int v = 0; v < b; v++) {
            __m512d z = _mm512_setzero_pd(); const double *dd = d + u * (long)ds, *xx = x + v * (long)xs;
            for (int t = n0; t < n1; t += VL) {
              __m512d w = _mm512_mul_pd(_mm512_loadu_pd(dd + t), _mm512_loadu_pd(xx + t));
              if (pf) w = _mm512_roundscale_pd(_mm512_mul_pd(w, inv), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
              z = _mm512_add_pd(z, w);
            }
            s[u][v] = z;
          }
        for (int u = 0; u < a; u++) for (int v = 0; v < b; v++) G[(i + u) * (long)k + p + v] += _mm512_reduce_add_pd(s[u][v]);
      }
  }
}

static double maxabs(const double *a, long n) {
  __m512d m = _mm512_setzero_pd(); long i = 0;
  for (; i + 8 <= n; i += 8) m = _mm512_max_pd(m, _mm512_abs_pd(_mm512_loadu_pd(a + i)));
  double r = _mm512_reduce_max_pd(m);
  for (; i < n; i++) { double v = fabs(a[i]); r = v > r ? v : r; }
  return r;
}
static double sum(const double *a, long n) { // n is a multiple of 8
  __m512d s = _mm512_setzero_pd();
  for (long i = 0; i < n; i += 8) s = _mm512_add_pd(s, _mm512_loadu_pd(a + i));
  return _mm512_reduce_add_pd(s);
}
static double peak = 0;
static int step = 0, jp = 0;
static char js[1 << 15];
static inline int fixedpt(void) { return kind == K_INT || kind == K_DFXP; }
static void check(double b) {
  if (b > peak) peak = b;
  if (fixedpt() ? b < 0x1p53 : b < 1e30) return;
  // values have grown far beyond any useful range: record the run as diverged
  fprintf(stderr, "%s seed=%d diverged at step %d: a sum could reach 2^%.1f\n", name, seed, step, log2(b));
  FILE *f = fopen(outf, "a");
  fprintf(f, "{\"name\":\"%s\",\"kind\":%d,\"fw\":%d,\"qv\":%d,\"qg\":%d,\"prodfloor\":%d,\"round\":%d,\"os\":%d,\"seed\":%d,\"val\":%d,\"lr\":%d,\"diverged_step\":%d,\"ep\":[%s]}\n", name, kind, fw, qv, qg, prodfloor, rnd, os, seed, val, (int)lr, step, js);
  fclose(f); exit(0);
}

// ---- data
static uint8_t *px, *lab; static int ntr, nte; static double lut[3][256];
static void load(void) {
  px = malloc(60000L * 3072); lab = malloc(60000);
  for (int f = 0; f < 6; f++) {
    char p[400]; if (f < 5) snprintf(p, 400, "%s/data_batch_%d.bin", dir, f + 1); else snprintf(p, 400, "%s/test_batch.bin", dir);
    FILE *h = fopen(p, "rb"); if (!h) { perror(p); exit(1); }
    for (int i = 0; i < 10000; i++) if (fread(lab + f * 10000 + i, 1, 1, h) != 1 || fread(px + (f * 10000L + i) * 3072, 1, 3072, h) != 3072) { fprintf(stderr, "short file %s\n", p); exit(1); }
    fclose(h);
  }
  ntr = val ? 45000 : 50000; nte = val ? 5000 : 10000; // validation = the last 5,000 training images
  for (int c = 0; c < 3; c++) {
    double s = 0, q = 0;
    for (int i = 0; i < 50000; i++) for (int j = 0; j < 1024; j++) { double v = px[i * 3072L + c * 1024 + j]; s += v; q += v * v; }
    s /= 51200000.0; q = sqrt(q / 51200000.0 - s * s);
    for (int v = 0; v < 256; v++) { double x = (v - s) / q; lut[c][v] = kind == K_INT || kind == K_DFXP ? floor(x * ONE + 0.5) : x; }
  }
}

// ---- parameters. W, V, G hold integers for K_INT; real numbers otherwise
static int np[2 * NL];                 // weight and bias counts
static i64 *W[2 * NL], *V[2 * NL];     // integer state
static float *Wf[2 * NL], *Vf[2 * NL]; // floating-point state
static double *Q[2 * NL], *G[2 * NL];  // values used in the passes, gradient sums
static int wb[2 * NL], vb[2 * NL], gb[2 * NL], sc[2 * NL], kb[2 * NL];
static long clips = 0; static double gavg[2 * NL]; static int ngavg;
static double *X[NL], *Y[NL], *D[NL], *A[NL + 1], *dX, *dA;
static int PN[NL]; // N rounded up to a multiple of 8

static void im2col(const Layer *l, const double *a, double *x, int pn) {
  if (l->hi == 1) { for (int k = 0; k < l->K; k++) { memset(x + k * (long)pn, 0, 8 * pn); x[k * (long)pn] = a[k]; } return; }
  int s = l->hi, o = l->ho;
  for (int c = 0, r = 0; c < l->ci; c++)
    for (int ky = 0; ky < 3; ky++)
      for (int kx = 0; kx < 3; kx++, r++) {
        double *t = x + r * (long)pn;
        for (int y = 0; y < o; y++) {
          int yy = y * l->st + ky - 1;
          if (yy < 0 || yy >= s) { memset(t + y * o, 0, 8 * o); continue; }
          const double *u = a + (c * (long)s + yy) * s + kx - 1;
          double *w = t + y * o;
          int z0 = kx == 0, z1 = o; // valid input columns
          while (z1 > 0 && (z1 - 1) * l->st + kx - 1 >= s) z1--;
          if (z0) w[0] = 0;
          if (l->st == 1) memcpy(w + z0, u + z0, 8 * (z1 - z0)); else for (int z = z0; z < z1; z++) w[z] = u[2 * z];
          for (int z = z1; z < o; z++) w[z] = 0;
        }
      }
}
static void col2im(const Layer *l, const double *x, double *a, int pn) {
  memset(a, 0, 8L * l->ci * l->hi * l->hi);
  if (l->hi == 1) { for (int k = 0; k < l->K; k++) a[k] = x[k * (long)pn]; return; }
  int s = l->hi, o = l->ho;
  for (int c = 0, r = 0; c < l->ci; c++)
    for (int ky = 0; ky < 3; ky++)
      for (int kx = 0; kx < 3; kx++, r++)
        for (int y = 0; y < o; y++) {
          int yy = y * l->st + ky - 1; if (yy < 0 || yy >= s) continue;
          double *restrict u = a + (c * (long)s + yy) * s + kx - 1; const double *restrict w = x + r * (long)pn + y * o;
          int z0 = kx == 0, z1 = o; while (z1 > 0 && (z1 - 1) * l->st + kx - 1 >= s) z1--;
          if (l->st == 1) for (int z = z0; z < z1; z++) u[z] += w[z]; else for (int z = z0; z < z1; z++) u[2 * z] += w[z];
        }
}

// divides by 2^f and rounds to an integer
static void down(double *y, int n, int f) {
  if (!fixedpt()) return;
  double e = ldexp(1, -f); __m512d s = _mm512_set1_pd(e), h = _mm512_set1_pd(rnd == NEAR ? 0.5 : 0), one = _mm512_set1_pd(1);
  static __m512i st; static int init = 0;
  if (!init) { u64 q[8]; for (int i = 0; i < 8; i++) q[i] = rnext(); st = _mm512_loadu_si512(q); init = 1; }
  __m512i z = _mm512_loadu_si512(&st);
  for (int i = 0; i < n; i += 8) {
    __mmask8 m = n - i >= 8 ? 0xff : (1 << (n - i)) - 1;
    if (rnd == STOCH) { // eight xorshift generators; the top 52 bits become a uniform number in [0, 1)
      z = _mm512_xor_si512(z, _mm512_slli_epi64(z, 13)); z = _mm512_xor_si512(z, _mm512_srli_epi64(z, 7)); z = _mm512_xor_si512(z, _mm512_slli_epi64(z, 17));
      h = _mm512_sub_pd(_mm512_castsi512_pd(_mm512_or_si512(_mm512_srli_epi64(z, 12), _mm512_set1_epi64(0x3FF0000000000000LL))), one);
    }
    __m512d v = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(m, y + i), s, h);
    _mm512_mask_storeu_pd(y + i, m, _mm512_roundscale_pd(v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
  }
  _mm512_storeu_si512(&st, z);
}

static void scale(double *y, int n) { if (fixedpt()) down(y, n, os); else for (int i = 0; i < n; i++) y[i] *= ldexp(1, -os); }

static double wmax[NL], Sx[NL][26], St[NL];
static int ca[NL], scount = 0; // activation widths, 24 = no cap yet
static void forward(int slow) {
  for (int l = 0; l < NL; l++) {
    Layer *t = &L[l]; int pn = PN[l];
    im2col(t, A[l], X[l], pn);
    check(wmax[l] * maxabs(X[l], (long)t->K * pn) * t->K);
    memset(Y[l], 0, 8L * t->co * pn);
    if (slow) { for (int r = 0; r < t->co; r++) for (int n = 0; n < t->N; n++) { i64 s = 0; for (int k = 0; k < t->K; k++) s += (i64)Q[2 * l][r * t->K + k] * (i64)X[l][k * (long)pn + n]; Y[l][r * (long)pn + n] = s; } }
    else gemm(t->co, pn, t->K, Q[2 * l], t->K, 0, X[l], pn, Y[l], pn);
    if (pn != t->N) for (int r = 0; r < t->co; r++) for (int n = t->N; n < pn; n++) Y[l][r * (long)pn + n] = 0;
    down(Y[l], t->co * pn, fw);
    double lo = l == NL - 1 ? -INFINITY : 0; // ReLU except after the last layer
    for (int r = 0; r < t->co; r++) {
      const double *restrict y = Y[l] + r * (long)pn; double *restrict a = A[l + 1] + r * t->N, b = Q[2 * l + 1][r];
      for (int n = 0; n < t->N; n++) { double v = y[n] + b; a[n] = v > lo ? v : lo; }
    }
    if (l == NL - 1) scale(A[NL], 10);
  }
}

static double tmp[1 << 16];
// replaces the activations that the weight gradients read by their stored low-precision copy
static void store_activations(void) {
  static double q[1 << 16];
  for (int l = 1; l < NL; l++) {
    Layer *b = &L[l - 1]; int n = b->co * b->N, s = 16 - qa; double cap = ldexp(1, ca[l]) - 1, u = ldexp(1, s);
    memcpy(q, A[l], 8L * n); down(q, n, s);
    for (int i = 0; i < n; i++) { double v = q[i]; q[i] = (v > cap ? cap : v) * u; }
    im2col(&L[l], q, X[l], PN[l]);
  }
}
// first-order loss change if the inputs of layer l were capped at each width
static void sense(int l, const double *a, const double *d, int n) {
  for (int i = 0; i < n; i++) if (a[i] > 0) {
    double g = fabs(d[i]), v = a[i]; St[l] += g * v;
    for (int c = 1; c < 25; c++) { double e = v - ldexp((double)((1 << c) - 1), 16 - qa); if (e <= 0) break; Sx[l][c] += g * e; }
  }
}
static double backward(int label, int slow) {
  if (qa >= 0) store_activations();
  double loss = 0, one = fixedpt() ? ONE : 1;
  memset(D[NL - 1], 0, 8L * 10 * PN[NL - 1]);
  for (int r = 0; r < 10; r++) { double e = A[NL][r] - (r == label ? one : 0); loss += e * e / (one * one); scale(&e, 1); D[NL - 1][r * PN[NL - 1]] = e; }
  for (int l = NL - 1; l >= 0; l--) {
    Layer *t = &L[l]; int pn = PN[l]; double *g = G[2 * l];
    double dm = maxabs(D[l], (long)t->co * pn);
    check(dm * maxabs(X[l], (long)t->K * pn) * t->N); // one sample's gradient
    int perdot = qg < 32 && fixedpt() && !prodfloor;  // round once per dot product
    double *dst = perdot ? tmp : g;
    if (perdot) memset(tmp, 0, 8L * t->co * t->K);
    if (slow) { for (int r = 0; r < t->co; r++) for (int k = 0; k < t->K; k++) { i64 s = 0; for (int n = 0; n < t->N; n++) { i64 q = (i64)D[l][r * (long)pn + n] * (i64)X[l][k * (long)pn + n]; s += prodfloor ? q >> 16 : q; } dst[r * t->K + k] += s; } }
    else gemmt(t->co, t->K, pn, D[l], pn, X[l], pn, dst, prodfloor);
    if (perdot) { down(tmp, t->co * t->K, 32 - qg); for (int i = 0; i < t->co * t->K; i++) g[i] += tmp[i]; }
    for (int r = 0; r < t->co; r++) { G[2 * l + 1][r] += sum(D[l] + r * (long)pn, pn); }
    if (!l) break;
    check(dm * wmax[l] * t->co * 9);
    memset(dX, 0, 8L * t->K * pn);
    if (slow) { for (int k = 0; k < t->K; k++) for (int n = 0; n < t->N; n++) { i64 s = 0; for (int r = 0; r < t->co; r++) s += (i64)Q[2 * l][r * t->K + k] * (i64)D[l][r * (long)pn + n]; dX[k * (long)pn + n] = s; } }
    else gemm(t->K, pn, t->co, Q[2 * l], t->K, 1, D[l], pn, dX, pn);
    col2im(t, dX, dA, pn);
    Layer *b = &L[l - 1]; int bn = PN[l - 1];
    down(dA, b->co * b->N, fw);
    if (qa >= 0 && scount % 16 == 0) sense(l, A[l], dA, b->co * b->N);
    for (int r = 0; r < b->co; r++) {
      double *restrict d = D[l - 1] + r * (long)bn; const double *restrict a = A[l] + r * b->N, *restrict e = dA + r * b->N;
      for (int n = 0; n < b->N; n++) d[n] = a[n] > 0 ? e[n] : 0;
    }
  }
  scount++;
  return loss;
}

// writes the weights that the passes use into Q
static void present(void) {
  for (int i = 0; i < 2 * NL; i++) {
    int n = np[i];
    if (kind == K_INT) for (int j = 0; j < n; j++) Q[i][j] = i & 1 ? (double)(fw < 16 ? W[i][j] * (1 << (16 - fw)) : W[i][j]) : (double)W[i][j];
    else if (kind == K_DFXP) { // stored with wbits bits and 2^-sc resolution; the passes see fbits bits; Q16 values for biases
      int s = wbits - fbits; i64 hi = ((i64)1 << (fbits - 1)) - 1;
      for (int j = 0; j < n; j++) { i64 q = shr(W[i][j], s, NEAR); q = q > hi ? hi : q < -hi - 1 ? -hi - 1 : q; Q[i][j] = floor(ldexp((double)q, s - sc[i] + 16) + 0.5); }
    } else if (kind == K_QAT && !(i & 1)) {
      double m = 0; for (int j = 0; j < n; j++) m = fmax(m, fabs(Wf[i][j]));
      double s = m / ((1 << (wbits - 1)) - 1); for (int j = 0; j < n; j++) Q[i][j] = rint(Wf[i][j] / s) * s;
    } else for (int j = 0; j < n; j++) Q[i][j] = Wf[i][j];
    if (!(i & 1)) wmax[i / 2] = maxabs(Q[i], n);
  }
}

static double wbsum = 0; static long nup = 0;
static inline i64 clipk(i64 v, int k) { i64 h = ((i64)1 << (k - 1)) - 1; return v > h ? h : v < -h - 1 ? -h - 1 : v; }
// smallest width >= k at which clipping x loses at most a share tau of sum |x.w|
static int gate(const i64 *x, const i64 *w, const i64 *ref, int n, int k) {
  double t = 0; for (int j = 0; j < n; j++) t += fabs((double)ref[j]) * fabs((double)w[j]);
  for (; k < 40; k++) { double e = 0; for (int j = 0; j < n; j++) { i64 c = clipk(x[j], k); if (c != x[j]) e += fabs((double)(x[j] - c)) * fabs((double)w[j]); } if (e <= tau * t) break; }
  return k;
}
static void update_gated(int i, i64 lrq) {
  static i64 g[1 << 16], v[1 << 16], w[1 << 16], dw[1 << 16];
  int n = np[i], gq = i & 1 ? 16 : qg, a = gq > qv ? 0 : qv - gq, b = gq > qv ? gq - qv : 0;
  for (int j = 0; j < n; j++) g[j] = (i64)G[i][j];
  gb[i] = gate(g, g, g, n, gb[i]);
  for (int j = 0; j < n; j++) v[j] = shr(beta * V[i][j] * ((i64)1 << b) + (ONE - beta) * clipk(g[j], gb[i]) * ((i64)1 << a), 16 + b, rnd);
  vb[i] = gate(v, v, v, n, vb[i]);
  for (int j = 0; j < n; j++) { v[j] = clipk(v[j], vb[i]); dw[j] = shr(lrq * v[j], 16 + qv - fw, rnd); w[j] = W[i][j] - dw[j]; }
  wb[i] = gate(w, v, dw, n, wb[i]); // share of the step's first-order progress that clipping would undo
  for (int j = 0; j < n; j++) { i64 c = clipk(w[j], wb[i]); clips += c != w[j]; W[i][j] = c; V[i][j] = v[j]; }
}
static void update(i64 lrq) {
  for (int i = 0; i < 2 * NL; i++) {
    int n = np[i], bias = i & 1;
    if (tau > 0) update_gated(i, lrq);
    else if (kind == K_INT || kind == K_DFXP) {
      int gq = bias ? 16 : prodfloor ? 16 : qg;     // fraction bits of the gradient sum
      int a = gq > qv ? 0 : qv - gq, b = gq > qv ? gq - qv : 0;
      int F = kind == K_DFXP ? sc[i] : fw;
      i64 hi = ((i64)1 << ((kind == K_DFXP ? wbits : sat ? sat : 32) - 1)) - 1, vh = vsat ? ((i64)1 << (vsat - 1)) - 1 : INT64_MAX;
      i64 ow = 0, ov = 0, og = 0;
      for (int j = 0; j < n; j++) {
        i64 g = (i64)G[i][j]; og |= g ^ (g >> 63);
        // v (qv fraction bits) and g (gq) are aligned before the only rounding of this line
        i64 nv = shr(beta * V[i][j] * ((i64)1 << b) + (ONE - beta) * g * ((i64)1 << a), 16 + b, rnd);
        if (nv > vh) nv = vh, clips++; else if (nv < -vh - 1) nv = -vh - 1, clips++;
        i64 nw = W[i][j] - shr(lrq * nv, 16 + qv - F, rnd);
        if (nw > hi) nw = hi, clips++; else if (nw < -hi - 1) nw = -hi - 1, clips++;
        V[i][j] = nv; W[i][j] = nw; ov |= nv ^ (nv >> 63); ow |= nw ^ (nw >> 63);
      }
      int k = width(ow); if (k > wb[i]) wb[i] = k;
      k = width(ov); if (k > vb[i]) vb[i] = k;
      k = width(og); if (k > gb[i]) gb[i] = k;
      if (kind == K_DFXP) wb[i] = wbits;
    } else {
      float b = beta / 65536.f, r = lrq / 65536.f;
      if (kind == K_APT) {
        // affine grid of kb bits per tensor; the step is truncated to whole grid units
        float lo = 1e30f, up = -1e30f; for (int j = 0; j < n; j++) { lo = fminf(lo, Wf[i][j]); up = fmaxf(up, Wf[i][j]); }
        double e = (up - lo) / (ldexp(1, kb[i]) - 1), s = 0; if (e <= 0) e = 1e-6;
        for (int j = 0; j < n; j++) {
          s += fabs(G[i][j] / batch / e);
          Vf[i][j] = b * Vf[i][j] + (1 - b) * (float)G[i][j];
          double st = trunc(r * Vf[i][j] / e);
          Wf[i][j] = lo + e * (rint((Wf[i][j] - lo) / e) - st);
        }
        gavg[i] += s / n; wb[i] = kb[i];
      } else for (int j = 0; j < n; j++) { Vf[i][j] = b * Vf[i][j] + (1 - b) * (float)G[i][j]; Wf[i][j] -= r * Vf[i][j]; }
    }
    wbsum += (double)wb[i] * n;
  }
  ngavg++; nup++;
  if (qa >= 0) for (int l = 1; l < NL; l++) {
    if (nup == 1) ca[l] = 1;
    while (ca[l] < 24 && Sx[l][ca[l]] > taua * St[l]) ca[l]++;
    memset(Sx[l], 0, sizeof Sx[l]); St[l] = 0;
  }
}

// Courbariaux et al.: every 10,000 examples double a scale that overflows too often,
// halve one whose doubled values would still fit. r_max = 0.01 %.
static void rescale(void) {
  for (int i = 0; i < 2 * NL; i++) {
    long o1 = 0, o2 = 0; i64 hi = ((i64)1 << (wbits - 1)) - 1;
    for (int j = 0; j < np[i]; j++) { i64 v = llabs(W[i][j]); o1 += v >= hi; o2 += 2 * v > hi; }
    double lim = 1e-4 * np[i];
    if (o1 > lim) { sc[i]--; for (int j = 0; j < np[i]; j++) W[i][j] = shr(W[i][j], 1, NEAR); }
    else if (o2 <= lim) { sc[i]++; for (int j = 0; j < np[i]; j++) { i64 v = 2 * W[i][j]; W[i][j] = v > hi ? hi : v < -hi - 1 ? -hi - 1 : v; } }
  }
}

// Huang et al.: a tensor whose mean |gradient| is below tmin grid units gains one bit.
// The paper does this between epochs; -aptevery does it every so many steps instead.
static void adapt(void) {
  if (kind != K_APT) return;
  for (int i = 0; i < 2 * NL; i++) { if (gavg[i] / ngavg < tmin && kb[i] < 32) kb[i]++; gavg[i] = 0; }
  ngavg = 0;
}

static void image(int idx, int flip) {
  const uint8_t *p = px + idx * 3072L;
  for (int c = 0; c < 3; c++) for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) A[0][(c * 32 + y) * 32 + x] = lut[c][p[(c * 32 + y) * 32 + (flip ? 31 - x : x)]];
}

static u64 hash(void) { u64 h = 1469598103934665603ULL; for (int i = 0; i < 2 * NL; i++) for (int j = 0; j < np[i]; j++) { u64 v = kind == K_INT || kind == K_DFXP ? (u64)W[i][j] : (u64)(i64)rint(Wf[i][j] * 1e6); h = (h ^ v) * 1099511628211ULL; } return h; }

int main(int argc, char **argv) {
  for (int i = 1; i + 1 < argc; i += 2) {
    char *k = argv[i], *v = argv[i + 1];
#define S(n, d) if (!strcmp(k, n)) { snprintf(d, sizeof d, "%s", v); continue; }
#define I(n, d) if (!strcmp(k, n)) { d = atoll(v); continue; }
    S("-name", name) S("-out", outf) S("-data", dir)
    I("-kind", kind) I("-fw", fw) I("-qv", qv) I("-qg", qg) I("-prodfloor", prodfloor) I("-round", rnd) I("-sat", sat) I("-vsat", vsat)
    I("-wbits", wbits) I("-fbits", fbits) I("-epochs", epochs) I("-batch", batch) I("-seed", seed) I("-val", val) I("-lr", lr) I("-verify", verify) I("-os", os) I("-qa", qa) I("-aptevery", aptevery) I("-maxsteps", maxsteps)
    if (!strcmp(k, "-tmin")) { tmin = atof(v); continue; }
    if (!strcmp(k, "-tau")) { tau = atof(v); continue; }
    if (!strcmp(k, "-taua")) { taua = atof(v); continue; }
    fprintf(stderr, "unknown option %s\n", k); return 2;
  }
  if (kind == K_DFXP) fw = 16;
  load();
  for (int l = 0; l < NL; l++) ca[l] = 24;
  is = seed * 7919ULL; rs ^= (u64)seed * 0x9E3779B97F4A7C15ULL; for (int i = 0; i < 20; i++) rnext();
  long total = 0;
  A[0] = calloc(3072 + 8, 8);
  for (int l = 0; l < NL; l++) {
    Layer *t = &L[l]; t->K = t->hi == 1 ? t->ci : t->ci * 9; t->N = t->ho * t->ho; PN[l] = (t->N + 7) / 8 * 8;
    np[2 * l] = t->co * t->K; np[2 * l + 1] = t->co;
    X[l] = calloc((long)t->K * PN[l], 8); Y[l] = calloc((long)t->co * PN[l], 8); D[l] = calloc((long)t->co * PN[l], 8); A[l + 1] = calloc((long)t->co * t->N + 8, 8);
    double lim = l == NL - 1 ? 1 / sqrt(t->K) : sqrt(6.0 / t->K); // He uniform for ReLU layers
    for (int i = 2 * l; i < 2 * l + 2; i++) {
      int n = np[i]; total += n;
      W[i] = calloc(n, 8); V[i] = calloc(n, 8); Wf[i] = calloc(n, 4); Vf[i] = calloc(n, 4); Q[i] = calloc(n, 8); G[i] = calloc(n, 8);
      wb[i] = kind == K_INT ? 2 : 32; vb[i] = gb[i] = kind == K_INT || kind == K_DFXP ? 2 : 32; kb[i] = 6;
      for (int j = 0; j < n; j++) { double w = i & 1 ? 0 : (2 * irand() - 1) * lim; Wf[i][j] = w; W[i][j] = llrint(ldexp(w, fw)); }
      if (kind == K_DFXP) { // largest scale that fits the initial weights
        sc[i] = wbits - 1 - (i & 1 ? 0 : (int)ceil(log2(lim))); for (int j = 0; j < n; j++) W[i][j] = llrint(ldexp(Wf[i][j], sc[i]));
        i64 hi = ((i64)1 << (wbits - 1)) - 1; for (int j = 0; j < n; j++) if (W[i][j] > hi) W[i][j] = hi;
      }
      if (kind == K_INT) wb[i] = widthof(W[i], n);
      if (tau > 0) { wb[i] = gate(W[i], W[i], W[i], n, 2); for (int j = 0; j < n; j++) W[i][j] = clipk(W[i][j], wb[i]); }
    }
  }
  dX = calloc(1 << 18, 8); dA = calloc(1 << 16, 8);
  clock_t t0 = clock(); int *ord = malloc(4 * ntr), seen = 0;
  for (int e = 0; e < epochs; e++) {
    i64 lrq = e * 4 >= epochs * 3 ? lr / 4 : lr; // one decay after three quarters of the epochs
    for (int i = 0; i < ntr; i++) ord[i] = i;
    for (int i = ntr - 1; i > 0; i--) { int j = inext() % (i + 1), t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
    double loss = 0;
    for (int b = 0; b + batch <= ntr; b += batch) {
      for (int i = 0; i < 2 * NL; i++) memset(G[i], 0, 8L * np[i]);
      present();
      for (int s = b; s < b + batch; s++) { image(ord[s], inext() >> 63); forward(verify); loss += backward(lab[ord[s]], verify); }
      for (int i = 0; i < 2 * NL; i++) check(maxabs(G[i], np[i]));
      update(lrq); step++; seen += batch;
      if (aptevery && step % aptevery == 0) adapt();
      if (kind == K_DFXP && seen >= 10000) { rescale(); seen = 0; }
      if (maxsteps && step >= maxsteps) { printf("%s steps=%d hash=%016llx peak=2^%.1f sec=%.1f\n", name, step, (unsigned long long)hash(), log2(peak), (double)(clock() - t0) / CLOCKS_PER_SEC); return 0; }
    }
    if (!aptevery) adapt();
    present(); int ok = 0; int save = rnd; if (rnd == STOCH) rnd = NEAR; // inference is deterministic
    for (int i = 0; i < nte; i++) { int q = val ? 45000 + i : 50000 + i; image(q, 0); forward(0); int m = 0; for (int r = 1; r < 10; r++) if (A[NL][r] > A[NL][m]) m = r; ok += m == lab[q]; }
    rnd = save;
    double sw = 0, sv = 0, sg = 0, m = 0; long nw = 0;
    for (int i = 0; i < 2 * NL; i++) { sw += (double)wb[i] * np[i]; sv += (double)vb[i] * np[i]; sg += (double)gb[i] * np[i];
      if (!(i & 1)) { nw += np[i]; for (int j = 0; j < np[i]; j++) m += kind == K_INT ? ldexp((double)W[i][j], -fw) : kind == K_DFXP ? ldexp((double)W[i][j], -sc[i]) : Wf[i][j]; } }
    jp += snprintf(js + jp, sizeof js - jp, "%s{\"acc\":%.4f,\"loss\":%.5f,\"w\":%.3f,\"v\":%.3f,\"g\":%.3f,\"mean_w\":%.6f}", e ? "," : "", (double)ok / nte, loss / ntr, sw / total, sv / total, sg / total, m / nw);
    fprintf(stderr, "%s seed=%d ep=%d acc=%.4f loss=%.4f w=%.1f v=%.1f g=%.1f mean=%.5f %.0fs\n", name, seed, e + 1, (double)ok / nte, loss / ntr, sw / total, sv / total, sg / total, m / nw, (double)(clock() - t0) / CLOCKS_PER_SEC);
  }
  FILE *f = fopen(outf, "a");
  fprintf(f, "{\"name\":\"%s\",\"kind\":%d,\"fw\":%d,\"qv\":%d,\"qg\":%d,\"prodfloor\":%d,\"round\":%d,\"sat\":%d,\"vsat\":%d,\"wbits\":%d,\"fbits\":%d,\"tmin\":%g,\"os\":%d,\"epochs\":%d,\"batch\":%d,\"seed\":%d,\"val\":%d,\"lr\":%d,\"params\":%ld,\"clips\":%ld,\"avg_w\":%.3f,\"peak_log2\":%.2f,\"hash\":\"%016llx\",\"sec\":%.0f,\"ep\":[%s]",
          name, kind, fw, qv, qg, prodfloor, rnd, sat, vsat, wbits, fbits, tmin, os, epochs, batch, seed, val, (int)lr, total, clips, wbsum / nup / total, log2(peak), (unsigned long long)hash(), (double)(clock() - t0) / CLOCKS_PER_SEC, js);
  for (int q = 0; q < 3; q++) { int *b = q == 0 ? wb : q == 1 ? vb : gb; fprintf(f, ",\"%s\":[", q == 0 ? "wb" : q == 1 ? "vb" : "gb"); for (int i = 0; i < 2 * NL; i++) fprintf(f, "%s%d", i ? "," : "", b[i]); fprintf(f, "]"); }
  fprintf(f, ",\"tau\":%g,\"taua\":%g,\"qa\":%d,\"act_widths\":[%d,%d,%d,%d]", tau, taua, qa, ca[1], ca[2], ca[3], ca[4]);
  fprintf(f, "}\n"); fclose(f); return 0;
}
