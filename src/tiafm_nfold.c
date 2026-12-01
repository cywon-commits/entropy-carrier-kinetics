// Triangular-lattice Ising antiferromagnet in a field, continuous-time single-spin-flip Glauber (stage-4 T3 a, b).
//
//   E = J sum_<ij> s_i s_j - h sum_i s_i,   J = 1,  L x L sites (i, j), periodic,
//   neighbours (i+-1, j), (i, j+-1), (i+1, j-1), (i-1, j+1).
//   Flip rate w = 1/(1 + exp(beta dE)), dE = -2 s_i (m_i - h), m_i = sum of the six neighbours;
//   tau0 = one attempt per spin (same convention as the other codes).
//
// usage: tiafm_nfold h T L t_eq t_meas dt seed init [norig]
//   init 0 = sqrt3 x sqrt3 state (sublattice (i - j) mod 3 = 0 up, 1 down, 2 random): zero height tilt,
//            one free sublattice;  init 1 = random state;  init 2 = all up (saturated).
//   norig = number of time origins for the local autocorrelation (default 200).
// output:
//   "summary m <M/N> def <defect triangles per triangle> ndown <down spins per site> ebond <bond sum s_i s_j per site> events eps"
//   "M lag n sxy sx sy"        multi-tau sums of M/N
//   "G1R/G1I/G2R/G2I ..."      multi-tau sums of the smallest-k height modes: for k = 2 pi/L along a1 (a2),
//                              h(k) is proportional to sum_i s_i s_{i+a1} exp(i k.r_i) (height step
//                              -1/2 - (3/2) s_i s_j along a bond; curl-free away from defects)
//   "LOC lag sum n"            sum over origins of (1/N) sum_i s_i(t0) s_i(t0 + lag)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "rng.h"
#include "multitau.h"

#define NCLS 14
static int L, N, (*nb)[6], *cls, *pos, *mem[NCLS], cnt[NCLS];
static signed char *s;
static double rate[NCLS];
static inline int idx(int i, int j) { i = (i % L + L) % L; j = (j % L + L) % L; return i + L * j; }
static inline int field(int k) { int m = 0; for (int a = 0; a < 6; a++) m += s[nb[k][a]]; return m; }
static inline int classof(int k) { return (s[k] > 0) * 7 + (field(k) + 6) / 2; }
static void add(int k, int c) { cls[k] = c; pos[k] = cnt[c]; mem[c][cnt[c]++] = k; }
static void del(int k) { int c = cls[k], p = pos[k], j = mem[c][--cnt[c]]; mem[c][p] = j; pos[j] = p; }
static inline void reclass(int k) { int c = classof(k); if (c != cls[k]) { del(k); add(k, c); } }
// triangles: up (i,j),(i+1,j),(i,j+1); down (i+1,j),(i,j+1),(i+1,j+1)
static inline int defect_up(int i, int j) { int a = s[idx(i, j)], b = s[idx(i + 1, j)], c = s[idx(i, j + 1)]; return a == b && b == c; }
static inline int defect_dn(int i, int j) { int a = s[idx(i + 1, j)], b = s[idx(i, j + 1)], c = s[idx(i + 1, j + 1)]; return a == b && b == c; }
static int defects_at(int k) {
  int i = k % L, j = k / L, d = 0;
  d += defect_up(i, j) + defect_up(i - 1, j) + defect_up(i, j - 1);
  d += defect_dn(i - 1, j) + defect_dn(i, j - 1) + defect_dn(i - 1, j - 1);
  return d;
}

int main(int argc, char **argv) {
  if (argc < 9) { fprintf(stderr, "usage: h T L t_eq t_meas dt seed init [norig]\n"); return 1; }
  double h = atof(argv[1]), T = atof(argv[2]); L = atoi(argv[3]);
  double teq = atof(argv[4]), tmeas = atof(argv[5]), dt = atof(argv[6]);
  seed_rng(strtoull(argv[7], 0, 10)); int init = atoi(argv[8]); int norig = argc > 9 ? atoi(argv[9]) : 200;
  N = L * L; double beta = 1 / T;
  nb = malloc(sizeof(int[6]) * N); s = malloc(N); cls = malloc(sizeof(int) * N); pos = malloc(sizeof(int) * N);
  for (int c = 0; c < NCLS; c++) mem[c] = malloc(sizeof(int) * N);
  for (int j = 0; j < L; j++) for (int i = 0; i < L; i++) {
    int k = idx(i, j);
    nb[k][0] = idx(i + 1, j); nb[k][1] = idx(i - 1, j); nb[k][2] = idx(i, j + 1);
    nb[k][3] = idx(i, j - 1); nb[k][4] = idx(i + 1, j - 1); nb[k][5] = idx(i - 1, j + 1);
    int sub = ((i - j) % 3 + 3) % 3;
    if (init == 0) s[k] = sub == 0 ? 1 : (sub == 1 ? -1 : ((nx() & 1) ? 1 : -1));
    else if (init == 1) s[k] = (nx() & 1) ? 1 : -1;
    else s[k] = 1;
  }
  for (int c = 0; c < NCLS; c++) { int sp = c / 7, m = 2 * (c % 7) - 6, si = sp ? 1 : -1; rate[c] = 1 / (1 + exp(beta * (-2.0 * si * (m - h)))); }
  for (int k = 0; k < N; k++) add(k, classof(k));
  long Msum = 0, ndef = 0, Eb = 0;          // Eb = sum over bonds of s_i s_j
  for (int k = 0; k < N; k++) { Msum += s[k]; Eb += s[k] * (s[nb[k][0]] + s[nb[k][2]] + s[nb[k][4]]); }
  for (int j = 0; j < L; j++) for (int i = 0; i < L; i++) ndef += defect_up(i, j) + defect_dn(i, j);
  // height modes
  double *c1 = malloc(sizeof(double) * L), *s1 = malloc(sizeof(double) * L);
  for (int a = 0; a < L; a++) { c1[a] = cos(2 * M_PI * a / L); s1[a] = sin(2 * M_PI * a / L); }
  double G1r = 0, G1i = 0, G2r = 0, G2i = 0;
  for (int j = 0; j < L; j++) for (int i = 0; i < L; i++) {
    int k = idx(i, j); double b1 = s[k] * s[idx(i + 1, j)], b2 = s[k] * s[idx(i, j + 1)];
    G1r += b1 * c1[i]; G1i += b1 * s1[i]; G2r += b2 * c1[j]; G2i += b2 * s1[j];
  }
  mtau *cm = malloc(sizeof(mtau)), *g[4]; mt_init(cm, dt);
  for (int a = 0; a < 4; a++) { g[a] = malloc(sizeof(mtau)); mt_init(g[a], dt); }
  // local autocorrelation: origins every tmeas/norig, lags dt * 1.25^q up to tmeas/4
  int nlag = 0; double lags[200]; { long prev = 0; for (double q = 1; q * dt <= tmeas / 4 && nlag < 200; q *= 1.25) { long k = (long)q; if (k == prev) continue; prev = k; lags[nlag++] = k * dt; } }
  double *locsum = calloc(nlag, sizeof(double)); long *locn = calloc(nlag, sizeof(long));
  signed char **ocfg = malloc(sizeof(signed char *) * norig); double *ot = malloc(sizeof(double) * norig); int *onext = calloc(norig, sizeof(int));
  int nor = 0; double tnexto = teq;

  double t = 0, tend = teq + tmeas, tnext = teq, aM = 0, aD = 0, aE = 0; long events = 0;
  clock_t c0 = clock();
  while (1) {
    double R = 0; for (int c = 0; c < NCLS; c++) R += cnt[c] * rate[c];
    double tn = t - log(urp()) / R;
    if (tn > teq) {
      double lo = t > teq ? t : teq, hi = tn < tend ? tn : tend;
      aM += Msum * (hi - lo); aD += ndef * (hi - lo); aE += Eb * (hi - lo);
      while (tnext <= tn && tnext < tend) {
        mt_add(cm, (double)Msum / N); mt_add(g[0], G1r); mt_add(g[1], G1i); mt_add(g[2], G2r); mt_add(g[3], G2i);
        if (tnexto <= tnext && nor < norig) { ocfg[nor] = malloc(N); for (int k = 0; k < N; k++) ocfg[nor][k] = s[k]; ot[nor] = tnext; nor++; tnexto += tmeas / norig; }
        for (int o = 0; o < nor; o++) {
          while (onext[o] < nlag && tnext - ot[o] >= lags[onext[o]] - 1e-9 * dt) {
            if (fabs(tnext - ot[o] - lags[onext[o]]) < 0.5 * dt) { long ov = 0; for (int k = 0; k < N; k++) ov += ocfg[o][k] * s[k]; locsum[onext[o]] += (double)ov / N; locn[onext[o]]++; }
            onext[o]++;
          }
          if (onext[o] >= nlag && ocfg[o]) { free(ocfg[o]); ocfg[o] = NULL; }
        }
        tnext += dt;
      }
    }
    if (tn >= tend) break;
    t = tn;
    double u = ur() * R; int c = 0;
    for (; c < NCLS - 1; c++) { double w = cnt[c] * rate[c]; if (u < w) break; u -= w; }
    while (cnt[c] == 0) c--;
    int k = mem[c][ubelow(cnt[c])], i = k % L, j = k / L;
    ndef -= defects_at(k);
    int sk = s[k];
    // height modes: bonds (k, k+a1), (k-a1, k), (k, k+a2), (k-a2, k)
    double d = -2.0 * sk;
    G1r += d * (s[idx(i + 1, j)] * c1[i] + s[idx(i - 1, j)] * c1[(i - 1 + L) % L]);
    G1i += d * (s[idx(i + 1, j)] * s1[i] + s[idx(i - 1, j)] * s1[(i - 1 + L) % L]);
    G2r += d * (s[idx(i, j + 1)] * c1[j] + s[idx(i, j - 1)] * c1[(j - 1 + L) % L]);
    G2i += d * (s[idx(i, j + 1)] * s1[j] + s[idx(i, j - 1)] * s1[(j - 1 + L) % L]);
    Eb -= 2 * sk * field(k);
    s[k] = -sk; Msum -= 2 * sk;
    ndef += defects_at(k);
    reclass(k); for (int a = 0; a < 6; a++) reclass(nb[k][a]);
    events++;
  }
  double secs = (double)(clock() - c0) / CLOCKS_PER_SEC, m = aM / tmeas / N;
  printf("summary m %.8f def %.8g ndown %.8g ebond %.8f events %ld eps %.4g\n", m, aD / tmeas / (2.0 * N), (1 - m) / 2, aE / tmeas / N, events, events / (secs > 0 ? secs : 1e-9));
  mt_print(cm, "M", stdout); mt_print(g[0], "G1R", stdout); mt_print(g[1], "G1I", stdout); mt_print(g[2], "G2R", stdout); mt_print(g[3], "G2I", stdout);
  for (int q = 0; q < nlag; q++) if (locn[q]) printf("LOC %.10g %.17g %ld\n", lags[q], locsum[q], locn[q]);
  return 0;
}
