// Instruction counts of one training step on an emulated Arm Cortex-M3 (no FPU).
//
// The network is the digits model of the paper (64 inputs, 32 hidden ReLU units, 10
// outputs), trained with momentum. Four versions share the loops below and differ in
// how the training state is stored:
//   int32   weights, momentum and gradients in int32 arrays
//   packed  weights at KW bits, momentum at KV, gradients at KG; rows are unpacked once per batch
//   element the same storage, but every access unpacks one element
//   float   float32 arrays, computed by the compiler's soft-float library
// The int32 and packed versions must end with identical weights; the program checks it.
//
// QEMU runs with -icount shift=0, so one instruction takes 1 ns of virtual time and the
// 25 MHz timer advances once per 40 instructions. These are instruction counts, not cycles.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define IN 64
#define HID 32
#define OUT 10
#define MAXB 8
#define N1 (IN * HID)
#define N2 (HID * OUT)
#ifndef KW
#define KW 16
#define KV 16
#define KG 20
#endif
#define WORDS(n, k) (((n) * (k) + 31) / 32 + 2)

typedef struct { int k; uint32_t *p; } Pack;
#define DECL(nm, n, k) static uint32_t nm##_b[WORDS(n, k)]; static Pack nm = {k, nm##_b}
DECL(pw1, N1, KW); DECL(pw2, N2, KW); DECL(pv1, N1, KV); DECL(pv2, N2, KV); DECL(pg1, N1, KG); DECL(pg2, N2, KG);
static int32_t w1[N1], w2[N2], v1[N1], v2[N2], g1[N1], g2[N2];
static float fw1[N1], fw2[N2], fv1[N1], fv2[N2], fg1[N1], fg2[N2];
static int32_t x[MAXB][IN], h[MAXB][HID], o[MAXB][OUT], dh[MAXB][HID];
static float fx[MAXB][IN], fh[MAXB][HID], fo[MAXB][OUT], fdh[MAXB][HID];
static uint8_t lab[MAXB];

static inline int32_t get(const Pack *a, int i) {
  uint32_t b = i * a->k, w = b >> 5, s = b & 31;
  uint32_t v = a->p[w] >> s;
  if (s + a->k > 32) v |= a->p[w + 1] << (32 - s);
  return (int32_t)(v << (32 - a->k)) >> (32 - a->k);
}
static inline void put(Pack *a, int i, int32_t v) {
  uint32_t b = i * a->k, w = b >> 5, s = b & 31, m = a->k == 32 ? ~0u : (1u << a->k) - 1, u = (uint32_t)v & m;
  a->p[w] = (a->p[w] & ~(m << s)) | (u << s);
  if (s + a->k > 32) a->p[w + 1] = (a->p[w + 1] & ~(m >> (32 - s))) | (u >> (32 - s));
}
static void unpack(const Pack *a, int i, int n, int32_t *d) { // streaming read of n elements
  uint32_t b = i * a->k; const uint32_t *p = a->p + (b >> 5); int s = b & 31, k = a->k, sh = 32 - k;
  uint32_t cur = *p++;
  while (n--) {
    uint32_t v = cur >> s; s += k;
    if (s >= 32) { s -= 32; cur = *p++; if (s) v |= cur << (k - s); }
    *d++ = (int32_t)(v << sh) >> sh;
  }
}
static void pack(Pack *a, int i, int n, const int32_t *d) {
  uint32_t b = i * a->k; uint32_t *p = a->p + (b >> 5); int s = b & 31, k = a->k;
  uint32_t m = k == 32 ? ~0u : (1u << k) - 1, acc = *p & ((1u << s) - 1);
  while (n--) {
    uint32_t v = (uint32_t)*d++ & m; acc |= v << s; s += k;
    if (s >= 32) { *p++ = acc; s -= 32; acc = s ? v >> (k - s) : 0; }
  }
  if (s) *p = (*p & ~((1u << s) - 1)) | acc;
}
static int bits(int32_t v) { if (v < 0) v = ~v; int n = 1; while (v) { n++; v >>= 1; } return n; }

#define LR 262
#define BETA 58982
static inline int32_t nr(int64_t v) { return (v + 32768) >> 16; }
static inline int32_t sgd(int32_t w, int32_t *v, int32_t g) {
  *v = nr((int64_t)BETA * *v + (int64_t)(65536 - BETA) * g);
  return w - nr((int64_t)LR * *v);
}

// rows of weights and gradients come from W(row) / are written by GDONE(row)
static void pass(int mode, int B) {
  static int32_t rw[IN], rg[IN];
  memset(dh, 0, sizeof dh);
#define ROWW(P, A, r, n) (mode == 1 ? (unpack(P, (r) * (n), n, rw), rw) : (A) + (r) * (n))
  for (int r = 0; r < HID; r++) {
    const int32_t *w = mode == 2 ? 0 : ROWW(&pw1, w1, r, IN);
    for (int b = 0; b < B; b++) {
      int64_t s = 0;
      if (mode == 2) for (int c = 0; c < IN; c++) s += (int64_t)get(&pw1, r * IN + c) * x[b][c];
      else for (int c = 0; c < IN; c++) s += (int64_t)w[c] * x[b][c];
      int32_t v = nr(s); h[b][r] = v > 0 ? v : 0;
    }
  }
  for (int r = 0; r < OUT; r++) {
    const int32_t *w = mode == 2 ? 0 : ROWW(&pw2, w2, r, HID);
    int32_t *g = mode == 1 ? (unpack(&pg2, r * HID, HID, rg), rg) : g2 + r * HID;
    for (int b = 0; b < B; b++) {
      int64_t s = 0;
      if (mode == 2) for (int c = 0; c < HID; c++) s += (int64_t)get(&pw2, r * HID + c) * h[b][c];
      else for (int c = 0; c < HID; c++) s += (int64_t)w[c] * h[b][c];
      int32_t d = o[b][r] = nr(s) - (lab[b] == r ? 65536 : 0);
      if (mode == 2) for (int c = 0; c < HID; c++) { dh[b][c] += nr((int64_t)d * get(&pw2, r * HID + c)); put(&pg2, r * HID + c, get(&pg2, r * HID + c) + nr((int64_t)d * h[b][c])); }
      else for (int c = 0; c < HID; c++) { dh[b][c] += nr((int64_t)d * w[c]); g[c] += nr((int64_t)d * h[b][c]); }
    }
    if (mode == 1) pack(&pg2, r * HID, HID, rg);
  }
  for (int r = 0; r < HID; r++) {
    int32_t *g = mode == 1 ? (unpack(&pg1, r * IN, IN, rg), rg) : g1 + r * IN;
    for (int b = 0; b < B; b++) {
      if (h[b][r] <= 0) continue;
      int32_t d = dh[b][r];
      if (mode == 2) for (int c = 0; c < IN; c++) put(&pg1, r * IN + c, get(&pg1, r * IN + c) + nr((int64_t)d * x[b][c]));
      else for (int c = 0; c < IN; c++) g[c] += nr((int64_t)d * x[b][c]);
    }
    if (mode == 1) pack(&pg1, r * IN, IN, rg);
  }
}
static int maxbits[3];
static void update(int mode, Pack *pw, Pack *pv, Pack *pg, int32_t *w, int32_t *v, int32_t *g, int n) {
  int32_t a[32], b[32], c[32];
  if (mode == 0) { for (int i = 0; i < n; i++) w[i] = sgd(w[i], &v[i], g[i]); memset(g, 0, 4 * n); return; }
  if (mode == 2) { for (int i = 0; i < n; i++) { int32_t t = get(pv, i); put(pw, i, sgd(get(pw, i), &t, get(pg, i))); put(pv, i, t); } }
  else for (int s = 0; s < n; s += 32) {
    unpack(pw, s, 32, a); unpack(pv, s, 32, b); unpack(pg, s, 32, c);
    for (int i = 0; i < 32; i++) a[i] = sgd(a[i], &b[i], c[i]);
    pack(pw, s, 32, a); pack(pv, s, 32, b);
  }
  memset(pg->p, 0, 4 * WORDS(n, pg->k));
}
static void step(int mode, int B) {
  pass(mode, B);
  if (mode == 0) { // record the widths that the packed version needs
    static int done;
    if (done < 200) { done++; int32_t *t[3][2] = {{w1, w2}, {v1, v2}, {g1, g2}}; for (int q = 0; q < 3; q++) for (int i = 0; i < 2; i++) for (int j = 0; j < (i ? N2 : N1); j++) { int k = bits(t[q][i][j]); if (k > maxbits[q]) maxbits[q] = k; } }
  }
  update(mode, &pw1, &pv1, &pg1, w1, v1, g1, N1); update(mode, &pw2, &pv2, &pg2, w2, v2, g2, N2);
}
static void stepf(int B) {
  memset(fdh, 0, sizeof fdh);
  for (int r = 0; r < HID; r++) for (int b = 0; b < B; b++) { float s = 0; for (int c = 0; c < IN; c++) s += fw1[r * IN + c] * fx[b][c]; fh[b][r] = s > 0 ? s : 0; }
  for (int r = 0; r < OUT; r++) for (int b = 0; b < B; b++) {
    float s = 0; for (int c = 0; c < HID; c++) s += fw2[r * HID + c] * fh[b][c];
    float d = fo[b][r] = s - (lab[b] == r); for (int c = 0; c < HID; c++) { fdh[b][c] += d * fw2[r * HID + c]; fg2[r * HID + c] += d * fh[b][c]; } }
  for (int r = 0; r < HID; r++) for (int b = 0; b < B; b++) if (fh[b][r] > 0) for (int c = 0; c < IN; c++) fg1[r * IN + c] += fdh[b][r] * fx[b][c];
  for (int i = 0; i < N1; i++) { fv1[i] = .9f * fv1[i] + .1f * fg1[i]; fw1[i] -= .004f * fv1[i]; }
  for (int i = 0; i < N2; i++) { fv2[i] = .9f * fv2[i] + .1f * fg2[i]; fw2[i] -= .004f * fv2[i]; }
  memset(fg1, 0, sizeof fg1); memset(fg2, 0, sizeof fg2);
}

#define TIMER ((volatile uint32_t *)0x40000000) // CMSDK timer 0 of mps2-an385, 25 MHz, counts down
static uint32_t seed = 1;
static uint32_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }
static void sample(int B) { for (int b = 0; b < B; b++) { lab[b] = rnd() % OUT; for (int c = 0; c < IN; c++) { uint32_t q = rnd() % 17; x[b][c] = (rnd() & 1) ? 0 : q * 4096 * ((c + lab[b]) % 3 != 0); fx[b][c] = x[b][c] / 65536.f; } } }

int main(void) {
  TIMER[0] = 0; TIMER[2] = 0xffffffff; TIMER[1] = 0xffffffff; TIMER[0] = 1;
  for (int i = 0; i < N1; i++) w1[i] = (int32_t)(rnd() % 16384) - 8192;
  for (int i = 0; i < N2; i++) w2[i] = (int32_t)(rnd() % 23170) - 11585;
  for (int i = 0; i < N1; i++) { put(&pw1, i, w1[i]); fw1[i] = w1[i] / 65536.f; }
  for (int i = 0; i < N2; i++) { put(&pw2, i, w2[i]); fw2[i] = w2[i] / 65536.f; }
  // correctness: 60 steps of int32 and packed training agree in every weight
  for (int t = 0; t < 60; t++) { sample(8); step(0, 8); step(1, 8); }
  int bad = 0; for (int i = 0; i < N1; i++) bad += get(&pw1, i) != w1[i]; for (int i = 0; i < N2; i++) bad += get(&pw2, i) != w2[i];
  printf("widths needed: weights %d, momentum %d, gradients %d; stored at %d/%d/%d; different weights after 60 steps: %d\n", maxbits[0], maxbits[1], maxbits[2], KW, KV, KG, bad);
  int32_t s1[4]; (void)s1;
  const char *nm[4] = {"int32", "packed", "element", "float"};
  for (int B = 1; B <= 8; B *= 8) for (int m = 0; m < 4; m++) {
    sample(B); uint32_t t0 = TIMER[1];
    for (int t = 0; t < 5; t++) { if (m == 3) stepf(B); else { pass(m, B); update(m, &pw1, &pv1, &pg1, w1, v1, g1, N1); update(m, &pw2, &pv2, &pg2, w2, v2, g2, N2); } }
    uint32_t dt = t0 - TIMER[1];
    printf("batch %d %-8s %lu instructions per step\n", B, nm[m], (unsigned long)(dt * 40UL / 5));
  }
  int n = N1 + N2;
  printf("state bytes: int32/float %d, packed %d\n", 12 * n, (int)(((KW + KV + KG) * n + 7) / 8));
  return 0;
}
