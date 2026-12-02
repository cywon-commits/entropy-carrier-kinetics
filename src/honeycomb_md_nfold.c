// Scaling-limit model near H_c: honeycomb monomer-dimer with Glauber link toggles,
// continuous-time (n-fold way) version of honeycomb_md_glauber.c (same rates, same time unit).
//
//   allowed moves: toggle a link whose two end vertices both keep d in {0,1}
//   beta dE(on) = +2x/3, beta dE(off) = -2x/3, x = (H - H_c)/T;  rate 1/(1 + exp(beta dE)) per tau0
//   tau0 = one attempt per link.  Brick representation: L*L vertices, 3L^2/2 links (L even).
//   Embedding (bond length a = 1): vertex (r, c) at (c sqrt3/2, 3r/2 + [(r+c) even]/2); (r+c) even
//   = sublattice A, odd = B.  A monomer on A carries charge +1, on B charge -1.
//
// usage: honeycomb_md_nfold x L t_eq t_meas dt seed init [dts npair dumpfile]
//   init 0 = columnar state (every vertical link of the brick lattice occupied: a perfect matching),
//   init 1 = empty state (no dimers).
//   dts   = sampling interval of the cumulative polarisation (default t_meas/20000);
//   npair = number of snapshots for the monomer pair correlation (default 0 = off);
//   dumpfile = if given, the final configuration is written there as "link v w occupied" lines.
// output:
//   "summary p <dimer density per link> rho <monomer density per vertex> events <n> eps <events/s>"
//   "M lag n sxy sx sy": multi-tau sums for the dimer density (= magnetisation up to sign/offset)
//   "P lag msd n": mean square displacement |P(t+lag) - P(t)|^2 of the cumulative polarisation P,
//      updated by +(r_B - r_A) when a dimer is placed on link A-B and by -(r_B - r_A) when removed
//      (unwrapped bond vectors) and initialised to the sum over dimers of their bond vectors, so that
//      P is that sum at all times.  Being a state function,
//      so on a finite torus msd saturates at 2 Var(P) instead of growing linearly in lag.
//   "PX lag n sxy sx sy", "PY ...": multi-tau sums for the components of P (Var(P), tau_P)
//   "PCN nsnap sum_npm sum_nsame NA NB" and "PC r count_pm count_same ref_AB ref_AA": pair counts in
//      bins of width 0.25 centred on r = 0, 0.25, 0.5, ... (minimum image), with the reference counts
//      from one A vertex to all B / A vertices.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "rng.h"
#include "multitau.h"

static int (*lk)[2], (*vl)[3], *nvl, *cls, *pos, *mem[2], cnt[2];
static char *d, *n;
static double *px, *py, (*bv)[2], Lx, Ly;
static inline int classof(int l) { if (n[l]) return 0; return (!d[lk[l][0]] && !d[lk[l][1]]) ? 1 : -1; }
static void add(int l, int c) { cls[l] = c; if (c < 0) return; pos[l] = cnt[c]; mem[c][cnt[c]++] = l; }
static void del(int l) { int c = cls[l]; if (c < 0) return; int p = pos[l], j = mem[c][--cnt[c]]; mem[c][p] = j; pos[j] = p; }
static inline void reclass(int l) { int c = classof(l); if (c != cls[l]) { del(l); add(l, c); } }
static inline double mind(double u, double P) { u = fmod(u, P); if (u < 0) u += P; return u > P / 2 ? u - P : u; }
static inline double dist(int u, int v) { double dx = mind(px[v] - px[u], Lx), dy = mind(py[v] - py[u], Ly); return sqrt(dx * dx + dy * dy); }

int main(int argc, char **argv) {
  if (argc < 8) { fprintf(stderr, "usage: x L t_eq t_meas dt seed init [dts npair]\n"); return 1; }
  double x = atof(argv[1]); int L = atoi(argv[2]);
  double teq = atof(argv[3]), tmeas = atof(argv[4]), dt = atof(argv[5]);
  seed_rng(strtoull(argv[6], 0, 10)); int init = atoi(argv[7]);
  double dts = argc > 8 ? atof(argv[8]) : tmeas / 20000; int npair = argc > 9 ? atoi(argv[9]) : 0;
  if (L < 2 || L % 2) { fprintf(stderr, "L must be even\n"); return 1; }
  int NV = L * L, NL = 0;
  lk = malloc(sizeof(int[2]) * (size_t)(3 * NV / 2 + 16)); vl = malloc(sizeof(int[3]) * NV); nvl = calloc(NV, sizeof(int));
  char *vert = calloc(3 * NV / 2 + 16, 1);
  px = malloc(sizeof(double) * NV); py = malloc(sizeof(double) * NV); Lx = L * sqrt(3.) / 2; Ly = 1.5 * L;
  for (int r = 0; r < L; r++) for (int c = 0; c < L; c++) {
    int v = r * L + c;
    px[v] = c * sqrt(3.) / 2; py[v] = 1.5 * r + (((r + c) % 2 == 0) ? 0.5 : 0.0);
    lk[NL][0] = v; lk[NL][1] = r * L + (c + 1) % L; NL++;
    if ((r + c) % 2 == 0) { lk[NL][0] = v; lk[NL][1] = ((r + 1) % L) * L + c; vert[NL] = 1; NL++; }
  }
  bv = malloc(sizeof(double[2]) * NL);
  for (int l = 0; l < NL; l++) {   // unwrapped bond vector from the A end to the B end
    int u = lk[l][0], v = lk[l][1], ra = u / L, ca = u % L;
    if ((ra + ca) % 2) { int t = u; u = v; v = t; }
    bv[l][0] = mind(px[v] - px[u], Lx); bv[l][1] = mind(py[v] - py[u], Ly);
  }
  for (int l = 0; l < NL; l++) for (int e = 0; e < 2; e++) { int v = lk[l][e]; vl[v][nvl[v]++] = l; }
  d = calloc(NV, 1); n = calloc(NL, 1); cls = malloc(sizeof(int) * NL); pos = malloc(sizeof(int) * NL);
  mem[0] = malloc(sizeof(int) * NL); mem[1] = malloc(sizeof(int) * NL);
  long nd = 0;
  if (init == 0) for (int l = 0; l < NL; l++) if (vert[l]) { n[l] = 1; d[lk[l][0]] = d[lk[l][1]] = 1; nd++; }
  for (int l = 0; l < NL; l++) add(l, classof(l));
  double rate[2] = {1 / (1 + exp(-2 * x / 3)), 1 / (1 + exp(2 * x / 3))};  // off, on

  // pair-correlation set-up
  double bw = 0.25, rmax = (Lx < Ly ? Lx : Ly) / 2; int nb = (int)(rmax / bw) + 1;
  double *cpm = calloc(nb, sizeof(double)), *csame = calloc(nb, sizeof(double)), *rab = calloc(nb, sizeof(double)), *raa = calloc(nb, sizeof(double));
  double snpm = 0, snsame = 0; int NA = NV / 2, NB = NV / 2, nsnap = 0;
  int *mA = malloc(sizeof(int) * NV), *mB = malloc(sizeof(int) * NV);
  if (npair > 0) for (int v = 1; v < NV; v++) {
    double r = dist(0, v); if (r >= rmax) continue; int b = (int)(r / bw + 0.5);
    if (((v / L) + (v % L)) % 2) rab[b] += 1; else raa[b] += 1;
  }
  double tpair = npair > 0 ? teq + 0.5 * tmeas / npair : 1e300;

  long nP = (long)(tmeas / dts) + 1; double *Px = malloc(sizeof(double) * nP), *Py = malloc(sizeof(double) * nP); long iP = 0;
  double PX = 0, PY = 0, tnextP = teq;   // P = sum over dimers of their A->B bond vectors (state function)
  for (int l = 0; l < NL; l++) if (n[l]) { PX += bv[l][0]; PY += bv[l][1]; }
  mtau *cm = malloc(sizeof(mtau)), *cx = malloc(sizeof(mtau)), *cy = malloc(sizeof(mtau)); mt_init(cm, dt); mt_init(cx, dt); mt_init(cy, dt);
  double t = 0, tend = teq + tmeas, tnext = teq, aP = 0; long events = 0;
  clock_t c0 = clock();
  while (1) {
    double R = cnt[0] * rate[0] + cnt[1] * rate[1];
    double tn = t - log(urp()) / R;
    if (tn > teq) {
      double lo = t > teq ? t : teq, hi = tn < tend ? tn : tend;
      aP += nd * (hi - lo);
      while (tnext <= tn && tnext < tend) { mt_add(cm, (double)nd / NL); mt_add(cx, PX); mt_add(cy, PY); tnext += dt; }
      while (tnextP <= tn && tnextP < tend && iP < nP) { Px[iP] = PX; Py[iP] = PY; iP++; tnextP += dts; }
      while (tpair <= tn && tpair < tend) {
        int na = 0, nbb = 0;
        for (int v = 0; v < NV; v++) if (!d[v]) { if (((v / L) + (v % L)) % 2) mB[nbb++] = v; else mA[na++] = v; }
        for (int i = 0; i < na; i++) for (int j = 0; j < nbb; j++) { double r = dist(mA[i], mB[j]); if (r < rmax) cpm[(int)(r / bw + 0.5)] += 1; }
        for (int i = 0; i < na; i++) for (int j = i + 1; j < na; j++) { double r = dist(mA[i], mA[j]); if (r < rmax) csame[(int)(r / bw + 0.5)] += 1; }
        for (int i = 0; i < nbb; i++) for (int j = i + 1; j < nbb; j++) { double r = dist(mB[i], mB[j]); if (r < rmax) csame[(int)(r / bw + 0.5)] += 1; }
        snpm += (double)na * nbb; snsame += 0.5 * na * (na - 1.0) + 0.5 * nbb * (nbb - 1.0); nsnap++;
        tpair += tmeas / npair;
      }
    }
    if (tn >= tend) break;
    t = tn;
    int c = (ur() * R < cnt[0] * rate[0]) ? 0 : 1;
    if (cnt[c] == 0) c = 1 - c;
    int l = mem[c][ubelow(cnt[c])], v = lk[l][0], w = lk[l][1];
    if (c == 0) { n[l] = 0; d[v] = d[w] = 0; nd--; PX -= bv[l][0]; PY -= bv[l][1]; }
    else { n[l] = 1; d[v] = d[w] = 1; nd++; PX += bv[l][0]; PY += bv[l][1]; }
    for (int k = 0; k < 3; k++) { reclass(vl[v][k]); reclass(vl[w][k]); }
    events++;
  }
  double secs = (double)(clock() - c0) / CLOCKS_PER_SEC, p = aP / tmeas / NL;
  printf("summary p %.8f rho %.8f events %ld eps %.4g\n", p, 1 - 2.0 * aP / tmeas / NV, events, events / (secs > 0 ? secs : 1e-9));
  mt_print(cm, "M", stdout); mt_print(cx, "PX", stdout); mt_print(cy, "PY", stdout);
  long prev = 0;
  for (double g = 1; g < iP / 3.0; g *= 1.25) {      // log-spaced lags up to a third of the series
    long k = (long)g; if (k == prev) continue; prev = k;
    double s = 0; long m = 0;
    for (long i = 0; i + k < iP; i++) { double ax = Px[i + k] - Px[i], ay = Py[i + k] - Py[i]; s += ax * ax + ay * ay; m++; }
    printf("P %.10g %.10g %ld\n", k * dts, s / m, m);
  }
  if (argc > 10) {
    FILE *fd = fopen(argv[10], "w");
    if (fd) { for (int l = 0; l < NL; l++) fprintf(fd, "%d %d %d %d\n", l, lk[l][0], lk[l][1], (int)n[l]); fclose(fd); }
  }
  if (npair > 0) {
    printf("PCN %d %.17g %.17g %d %d\n", nsnap, snpm, snsame, NA, NB);
    for (int b = 0; b < nb; b++) if (rab[b] > 0 || raa[b] > 0)
      printf("PC %.4f %.17g %.17g %g %g\n", b * bw, cpm[b], csame[b], rab[b], raa[b]);
  }
  return 0;
}
