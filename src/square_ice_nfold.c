// Square ice (six-vertex model at the ice point, all ice vertices of equal energy) with a monopole cost,
// continuous-time single-spin-flip Glauber (stage-4 T3 c).
//
//   spins (arrows) s_b = +-1 on the bonds of an L x L square lattice (periodic): bond 2v (v -> v+x) and
//   2v+1 (v -> v+y), s = +1 points from v to the neighbour.  Charge Q_v = (in - out)/2 in {-2..2}.
//   E = Delta sum_v Q_v^2   (ice vertices E = 0, single monopole Delta, double monopole 4 Delta).
//   Flip of bond v -> w: dE = 2 Delta (1 + s (Q_v - Q_w)); a monopole hop costs 0 (E_hop = 0).
//   Rate 1/(1 + exp(beta dE)); tau0 = one attempt per spin.  Classes by a = s (Q_v - Q_w) (9 classes).
//
// usage: square_ice_nfold Delta T L t_eq t_meas dt seed init [npair]
//   init 0 = uniform ice state (all s = +1: maximal polarisation), init 1 = staggered ice state
//   (s_x(x, y) = (-1)^y, s_y(x, y) = (-1)^x: zero polarisation).  L even.
//   npair = snapshots for the charge pair correlation (default 0).
// output:
//   "summary rho <sum |Q| per vertex> events <n> eps <.>"
//   "N lag ..."   multi-tau sums of the monopole number sum_v |Q_v|
//   "PX/PY lag ..." multi-tau sums of P = (1/2) sum_b s_b e_b (= sum_v Q_v r_v up to a constant; state function)
//   "PCN nsnap sum_npm sum_nsame NV NV" and "PC r count_pm count_same ref ref" (charges with multiplicity |Q|;
//   reference counts from one vertex to all others, bins of 0.25 centred on r = 0, 0.25, ...)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "rng.h"
#include "multitau.h"

#define NCLS 9
static int L, NV, NB, *cls, *pos, *mem[NCLS], cnt[NCLS], *Q;
static signed char *s;
static double rate[NCLS];
static inline int vid(int x, int y) { x = (x % L + L) % L; y = (y % L + L) % L; return x + L * y; }
static inline int head(int b) { int v = b >> 1; return (b & 1) ? vid(v % L, v / L + 1) : vid(v % L + 1, v / L); }
static inline int classof(int b) { return s[b] * (Q[b >> 1] - Q[head(b)]) + 4; }
static void add(int b, int c) { cls[b] = c; pos[b] = cnt[c]; mem[c][cnt[c]++] = b; }
static void del(int b) { int c = cls[b], p = pos[b], j = mem[c][--cnt[c]]; mem[c][p] = j; pos[j] = p; }
static inline void reclass(int b) { int c = classof(b); if (c != cls[b]) { del(b); add(b, c); } }
static inline double mind(double u) { u = fmod(u, (double)L); if (u < 0) u += L; return u > L / 2.0 ? u - L : u; }

int main(int argc, char **argv) {
  if (argc < 9) { fprintf(stderr, "usage: Delta T L t_eq t_meas dt seed init [npair]\n"); return 1; }
  double D = atof(argv[1]), T = atof(argv[2]); L = atoi(argv[3]);
  double teq = atof(argv[4]), tmeas = atof(argv[5]), dt = atof(argv[6]);
  seed_rng(strtoull(argv[7], 0, 10)); int init = atoi(argv[8]); int npair = argc > 9 ? atoi(argv[9]) : 0;
  NV = L * L; NB = 2 * NV; double beta = 1 / T;
  s = malloc(NB); Q = calloc(NV, sizeof(int)); cls = malloc(sizeof(int) * NB); pos = malloc(sizeof(int) * NB);
  for (int c = 0; c < NCLS; c++) mem[c] = malloc(sizeof(int) * NB);
  for (int v = 0; v < NV; v++) {
    int x = v % L, y = v / L;
    s[2 * v] = init == 0 ? 1 : ((y % 2) ? -1 : 1);
    s[2 * v + 1] = init == 0 ? 1 : ((x % 2) ? -1 : 1);
  }
  // Q_v = (in - out)/2: bond b = v -> w with s = +1 is out of v, into w
  int *q2 = calloc(NV, sizeof(int));
  for (int b = 0; b < NB; b++) { q2[b >> 1] -= s[b]; q2[head(b)] += s[b]; }
  for (int v = 0; v < NV; v++) Q[v] = q2[v] / 2;
  for (int c = 0; c < NCLS; c++) rate[c] = 1 / (1 + exp(beta * 2 * D * (1 + (c - 4))));
  for (int b = 0; b < NB; b++) add(b, classof(b));
  long nm = 0; for (int v = 0; v < NV; v++) nm += abs(Q[v]);
  double PX = 0, PY = 0; for (int b = 0; b < NB; b++) { if (b & 1) PY += 0.5 * s[b]; else PX += 0.5 * s[b]; }
  mtau *cn = malloc(sizeof(mtau)), *cx = malloc(sizeof(mtau)), *cy = malloc(sizeof(mtau));
  mt_init(cn, dt); mt_init(cx, dt); mt_init(cy, dt);
  // pair correlation
  double bw = 0.25, rmax = L / 2.0; int nbin = (int)(rmax / bw) + 2;
  double *cpm = calloc(nbin, sizeof(double)), *csame = calloc(nbin, sizeof(double)), *ref = calloc(nbin, sizeof(double));
  double snpm = 0, snsame = 0; int nsnap = 0; int *pl = malloc(sizeof(int) * 2 * NV), *ml = malloc(sizeof(int) * 2 * NV);
  if (npair > 0) for (int v = 1; v < NV; v++) { double dx = mind(v % L), dy = mind(v / L), r = sqrt(dx * dx + dy * dy); if (r < rmax) ref[(int)(r / bw + 0.5)] += 1; }
  double tpair = npair > 0 ? teq + 0.5 * tmeas / npair : 1e300;

  double t = 0, tend = teq + tmeas, tnext = teq, aN = 0; long events = 0;
  clock_t c0 = clock();
  while (1) {
    double R = 0; for (int c = 0; c < NCLS; c++) R += cnt[c] * rate[c];
    double tn = t - log(urp()) / R;
    if (tn > teq) {
      double lo = t > teq ? t : teq, hi = tn < tend ? tn : tend;
      aN += nm * (hi - lo);
      while (tnext <= tn && tnext < tend) { mt_add(cn, (double)nm); mt_add(cx, PX); mt_add(cy, PY); tnext += dt; }
      while (tpair <= tn && tpair < tend) {
        int np = 0, nn = 0;
        for (int v = 0; v < NV; v++) { for (int k = 0; k < Q[v]; k++) pl[np++] = v; for (int k = 0; k < -Q[v]; k++) ml[nn++] = v; }
#define DIST(a, b) sqrt(pow(mind((b) % L - (a) % L), 2) + pow(mind((b) / L - (a) / L), 2))
        for (int i = 0; i < np; i++) for (int j = 0; j < nn; j++) { double r = DIST(pl[i], ml[j]); if (r < rmax) cpm[(int)(r / bw + 0.5)] += 1; }
        for (int i = 0; i < np; i++) for (int j = i + 1; j < np; j++) { double r = DIST(pl[i], pl[j]); if (r < rmax) csame[(int)(r / bw + 0.5)] += 1; }
        for (int i = 0; i < nn; i++) for (int j = i + 1; j < nn; j++) { double r = DIST(ml[i], ml[j]); if (r < rmax) csame[(int)(r / bw + 0.5)] += 1; }
        snpm += (double)np * nn; snsame += 0.5 * np * (np - 1.0) + 0.5 * nn * (nn - 1.0); nsnap++;
        tpair += tmeas / npair;
      }
    }
    if (tn >= tend) break;
    t = tn;
    double u = ur() * R; int c = 0;
    for (; c < NCLS - 1; c++) { double w = cnt[c] * rate[c]; if (u < w) break; u -= w; }
    while (cnt[c] == 0) c--;
    int b = mem[c][ubelow(cnt[c])], v = b >> 1, w = head(b), sb = s[b];
    nm -= abs(Q[v]) + abs(Q[w]);
    s[b] = -sb; Q[v] += sb; Q[w] -= sb;
    nm += abs(Q[v]) + abs(Q[w]);
    if (b & 1) PY -= sb; else PX -= sb;
    // bonds touching v and w
    int vx = v % L, vy = v / L, wx = w % L, wy = w / L;
    int bl[8] = {2 * v, 2 * v + 1, 2 * vid(vx - 1, vy), 2 * vid(vx, vy - 1) + 1, 2 * w, 2 * w + 1, 2 * vid(wx - 1, wy), 2 * vid(wx, wy - 1) + 1};
    for (int k = 0; k < 8; k++) reclass(bl[k]);
    events++;
  }
  double secs = (double)(clock() - c0) / CLOCKS_PER_SEC;
  printf("summary rho %.8g events %ld eps %.4g\n", aN / tmeas / NV, events, events / (secs > 0 ? secs : 1e-9));
  mt_print(cn, "N", stdout); mt_print(cx, "PX", stdout); mt_print(cy, "PY", stdout);
  if (npair > 0) {
    printf("PCN %d %.17g %.17g %d %d\n", nsnap, snpm, snsame, NV, NV);
    for (int k = 0; k < nbin; k++) if (ref[k] > 0) printf("PC %.4f %.17g %.17g %g %g\n", k * bw, cpm[k], csame[k], ref[k], ref[k]);
  }
  return 0;
}
