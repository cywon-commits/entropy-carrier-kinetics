// Nearest-neighbour spin ice on the pyrochlore lattice, field along [111]:
// continuous-time (n-fold way, BKL) version of pyrochlore_111_glauber.c.
//
//   E = (J/2) sum_t (Q_t^2 - 4) - H sum_i (e_i . n) s_i,  J = 1, k_B = 1
//   Q_t = sum_{i in t} tau_i,  tau_i = -s_i (up tetrahedron), +s_i (down tetrahedron)
//   e.n = -1 (apical sublattice 0), +1/3 (kagome sublattices 1,2,3)
//
// Rates are those of the discrete single-spin-flip Glauber code: spin i flips with rate
// w_i = 1/(1 + exp(beta dE_i)) per tau0 (tau0 = one attempt per spin), so times are directly
// comparable with the stage-3 runs.  Spins are grouped into classes of equal dE
// (sublattice type, s, s Q_up, s Q_down); an event picks a class with weight count*rate and a
// member uniformly.
//
// usage: pyrochlore_111_nfold H T L t_eq t_meas dt seed init
//   L^3 FCC primitive cells (N = 4 L^3 spins, 2 L^3 tetrahedra), periodic boundaries
//   t_eq, t_meas in tau0; dt = sampling interval of the correlator (level 0 of a multi-tau
//   correlator); init 0 = kagome ice (apical spins along the field, one minority kagome spin per
//   tetrahedron on sublattice 1), init 1 = saturated state (all spins along the field).
// output:
//   "summary m <M/N> rho <monopoles per tetrahedron> fpin <fraction of apical spins along the
//    field> nmono <mean monopole number> events <n> eps <events/s>"   (time-weighted means)
//   "M lag n sxy sx sy" and "N lag ..." lines: multi-tau sums for M/N and the monopole number
//   (|Q| = 2 counts 1, |Q| = 4 counts 2, as in the stage-3 code).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "rng.h"
#include "multitau.h"

#define NCLS 100
static int L, C, N;
static int *up, *dn, (*tsite)[4];
static signed char *sp;
static int *Q, *cls, *pos, *mem[NCLS], cnt[NCLS];
static double rate[NCLS];
static const double PP[4] = {-1, 1. / 3, 1. / 3, 1. / 3};

static inline int cellidx(int a, int b, int c) { a = (a % L + L) % L; b = (b % L + L) % L; c = (c % L + L) % L; return (a * L + b) * L + c; }
static inline int wmono(int q) { q = abs(q); return q == 2 ? 1 : (q == 4 ? 2 : 0); }
static inline int classof(int i) {
  int s = sp[i], t = (i & 3) ? 1 : 0;
  int a = s * Q[up[i]], b = s * Q[dn[i]];
  return ((t * 2 + (s > 0)) * 5 + (a + 4) / 2) * 5 + (b + 4) / 2;
}
static void cls_add(int i, int c) { cls[i] = c; pos[i] = cnt[c]; mem[c][cnt[c]++] = i; }
static void cls_del(int i) { int c = cls[i], p = pos[i], j = mem[c][--cnt[c]]; mem[c][p] = j; pos[j] = p; }
static inline void reclass(int i) { int c = classof(i); if (c != cls[i]) { cls_del(i); cls_add(i, c); } }

int main(int argc, char **argv) {
  if (argc < 9) { fprintf(stderr, "usage: H T L t_eq t_meas dt seed init\n"); return 1; }
  double H = atof(argv[1]), T = atof(argv[2]); L = atoi(argv[3]);
  double teq = atof(argv[4]), tmeas = atof(argv[5]), dt = atof(argv[6]);
  seed_rng(strtoull(argv[7], 0, 10)); int init = atoi(argv[8]);
  C = L * L * L; N = 4 * C; double beta = 1 / T;
  up = malloc(sizeof(int) * N); dn = malloc(sizeof(int) * N); tsite = malloc(sizeof(int[4]) * 2 * C);
  int sh[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int a = 0; a < L; a++) for (int b = 0; b < L; b++) for (int c = 0; c < L; c++) for (int k = 0; k < 4; k++) {
    int i = 4 * cellidx(a, b, c) + k; up[i] = cellidx(a, b, c);
    dn[i] = C + cellidx(a + sh[k][0], b + sh[k][1], c + sh[k][2]);
    tsite[up[i]][k] = i; tsite[dn[i]][k] = i;   // each down tetrahedron has one site of each sublattice
  }
  sp = malloc(N); Q = calloc(2 * C, sizeof(int)); cls = malloc(sizeof(int) * N); pos = malloc(sizeof(int) * N);
  for (int c = 0; c < NCLS; c++) mem[c] = malloc(sizeof(int) * N);
  // initial state: saturated = every spin along the field (apical s = -1, kagome s = +1)
  for (int i = 0; i < N; i++) { int k = i & 3; sp[i] = (k == 0) ? -1 : 1; if (init == 0 && k == 1) sp[i] = -1; }
  for (int i = 0; i < N; i++) { Q[up[i]] += -sp[i]; Q[dn[i]] += sp[i]; }
  for (int c = 0; c < NCLS; c++) {
    int ib = c % 5, ia = (c / 5) % 5, sp1 = (c / 25) % 2, t = c / 50;
    int s = sp1 ? 1 : -1, a = 2 * ia - 4, b = 2 * ib - 4;
    double dE = 2.0 * (a + 1) + 2.0 * (1 - b) + 2.0 * H * (t ? 1. / 3 : -1.) * s;
    rate[c] = 1.0 / (1.0 + exp(beta * dE));
  }
  for (int i = 0; i < N; i++) cls_add(i, classof(i));
  double M = 0; long nm = 0, npin = 0;
  for (int i = 0; i < N; i++) { M += PP[i & 3] * sp[i]; if ((i & 3) == 0 && sp[i] < 0) npin++; }
  for (int t = 0; t < 2 * C; t++) nm += wmono(Q[t]);

  mtau *cm = malloc(sizeof(mtau)), *cn = malloc(sizeof(mtau)); mt_init(cm, dt); mt_init(cn, dt);
  double t = 0, tend = teq + tmeas, tnext = teq; long events = 0;
  double aM = 0, aN = 0, aP = 0;
  clock_t c0 = clock();
  while (1) {
    double R = 0; for (int c = 0; c < NCLS; c++) R += cnt[c] * rate[c];
    double tn = t - log(urp()) / R;
    if (tn > teq) {    // time-weighted averages and samples over the measurement window
      double lo = t > teq ? t : teq, hi = tn < tend ? tn : tend;
      aM += M * (hi - lo); aN += nm * (hi - lo); aP += npin * (hi - lo);
      while (tnext <= tn && tnext < tend) { mt_add(cm, M / N); mt_add(cn, (double)nm); tnext += dt; }
    }
    if (tn >= tend) break;
    t = tn;
    double u = ur() * R; int c = 0;
    for (; c < NCLS - 1; c++) { double w = cnt[c] * rate[c]; if (u < w) break; u -= w; }
    while (cnt[c] == 0) c--;   // guard against rounding at the end of the scan
    int i = mem[c][ubelow(cnt[c])];
    int si = sp[i], u_ = up[i], d_ = dn[i];
    nm -= wmono(Q[u_]) + wmono(Q[d_]);
    sp[i] = -si; Q[u_] += 2 * si; Q[d_] -= 2 * si;
    nm += wmono(Q[u_]) + wmono(Q[d_]);
    M -= 2 * PP[i & 3] * si;
    if ((i & 3) == 0) npin += (si < 0) ? -1 : 1;
    for (int k = 0; k < 4; k++) { reclass(tsite[u_][k]); reclass(tsite[d_][k]); }
    events++;
  }
  double secs = (double)(clock() - c0) / CLOCKS_PER_SEC;
  printf("summary m %.8f rho %.8g fpin %.8f nmono %.6f events %ld eps %.4g\n", aM / tmeas / N,
         aN / tmeas / (2.0 * C), aP / tmeas / C, aN / tmeas, events, events / (secs > 0 ? secs : 1e-9));
  mt_print(cm, "M", stdout); mt_print(cn, "N", stdout);
  return 0;
}
