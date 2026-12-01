// Driven honeycomb monomer-dimer (scaling) model for stage-4 T4: work along a protocol x(t) at fixed bath temperature.
//
//   beta E = (2x/3) N_d (dimer number N_d), Glauber link toggles as in honeycomb_md_nfold.c (same rates,
//   tau0 = one attempt per link).  The protocol x(t) is read from a file of "t x" lines (piecewise linear).
//   x is updated every dtstep (and at the table points); at each update from x_old to x_new the work
//   beta W += (2/3) N_d (x_new - x_old) is added, i.e. the work of the piecewise-constant protocol.
//   Between updates the rates are frozen; an event drawn beyond an update time is discarded and redrawn
//   (memoryless), so the dynamics is exact for the piecewise-constant protocol.
//
// usage: honeycomb_md_ramp L t_eq protocol_file dtstep seed nrep
//   nrep replicas are run one after the other (seeds seed, seed+1, ...); replica r starts from the
//   columnar state (r even) or the empty state (r odd) and is equilibrated for t_eq at x(0).
// output: one line per replica: "W <beta W> Nd_end <N_d at the end> Nd_start <N_d at t = 0> events <n>"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "rng.h"

static int (*lk)[2], (*vl)[3], *cls, *pos, *mem[2], cnt[2];
static char *d, *n;
static inline int classof(int l) { if (n[l]) return 0; return (!d[lk[l][0]] && !d[lk[l][1]]) ? 1 : -1; }
static void add(int l, int c) { cls[l] = c; if (c < 0) return; pos[l] = cnt[c]; mem[c][cnt[c]++] = l; }
static void del(int l) { int c = cls[l]; if (c < 0) return; int p = pos[l], j = mem[c][--cnt[c]]; mem[c][p] = j; pos[j] = p; }
static inline void reclass(int l) { int c = classof(l); if (c != cls[l]) { del(l); add(l, c); } }

static int L, NV, NL;
static long nd;
static double rate[2];
static void setx(double x) { rate[0] = 1 / (1 + exp(-2 * x / 3)); rate[1] = 1 / (1 + exp(2 * x / 3)); }
// advance the dynamics from t to t1 at frozen rates; returns number of events
static long evolve(double t, double t1) {
  long ev = 0;
  while (1) {
    double R = cnt[0] * rate[0] + cnt[1] * rate[1];
    double tn = t - log(urp()) / R;
    if (tn >= t1) return ev;
    t = tn;
    int c = (ur() * R < cnt[0] * rate[0]) ? 0 : 1;
    if (cnt[c] == 0) c = 1 - c;
    int l = mem[c][ubelow(cnt[c])], v = lk[l][0], w = lk[l][1];
    if (c == 0) { n[l] = 0; d[v] = d[w] = 0; nd--; } else { n[l] = 1; d[v] = d[w] = 1; nd++; }
    for (int k = 0; k < 3; k++) { reclass(vl[v][k]); reclass(vl[w][k]); }
    ev++;
  }
}

int main(int argc, char **argv) {
  if (argc < 7) { fprintf(stderr, "usage: L t_eq protocol_file dtstep seed nrep\n"); return 1; }
  L = atoi(argv[1]); double teq = atof(argv[2]); double dts = atof(argv[4]);
  unsigned long long seed = strtoull(argv[5], 0, 10); int nrep = atoi(argv[6]);
  // protocol table
  FILE *f = fopen(argv[3], "r"); if (!f) { fprintf(stderr, "no protocol file\n"); return 1; }
  int np = 0, cap = 1024; double *pt = malloc(sizeof(double) * cap), *px = malloc(sizeof(double) * cap);
  while (fscanf(f, "%lf %lf", &pt[np], &px[np]) == 2) { if (++np == cap) { cap *= 2; pt = realloc(pt, sizeof(double) * cap); px = realloc(px, sizeof(double) * cap); } }
  fclose(f);
  if (L < 2 || L % 2 || np < 2) { fprintf(stderr, "bad input\n"); return 1; }
  NV = L * L; NL = 0;
  lk = malloc(sizeof(int[2]) * (size_t)(3 * NV / 2 + 16)); vl = malloc(sizeof(int[3]) * NV); int *nvl = calloc(NV, sizeof(int));
  char *vert = calloc(3 * NV / 2 + 16, 1);
  for (int r = 0; r < L; r++) for (int c = 0; c < L; c++) {
    int v = r * L + c;
    lk[NL][0] = v; lk[NL][1] = r * L + (c + 1) % L; NL++;
    if ((r + c) % 2 == 0) { lk[NL][0] = v; lk[NL][1] = ((r + 1) % L) * L + c; vert[NL] = 1; NL++; }
  }
  for (int l = 0; l < NL; l++) for (int e = 0; e < 2; e++) { int v = lk[l][e]; vl[v][nvl[v]++] = l; }
  d = malloc(NV); n = malloc(NL); cls = malloc(sizeof(int) * NL); pos = malloc(sizeof(int) * NL);
  mem[0] = malloc(sizeof(int) * NL); mem[1] = malloc(sizeof(int) * NL);
  for (int rep = 0; rep < nrep; rep++) {
    seed_rng(seed + rep);
    for (int v = 0; v < NV; v++) d[v] = 0;
    for (int l = 0; l < NL; l++) n[l] = 0;
    nd = 0; cnt[0] = cnt[1] = 0;
    if (rep % 2 == 0) for (int l = 0; l < NL; l++) if (vert[l]) { n[l] = 1; d[lk[l][0]] = d[lk[l][1]] = 1; nd++; }
    for (int l = 0; l < NL; l++) add(l, classof(l));
    setx(px[0]);
    long ev = evolve(0, teq);
    long nd0 = nd;
    double W = 0, t = 0, x = px[0];
    for (int k = 1; k < np; k++) {
      double ta = pt[k - 1], tb = pt[k], xa = px[k - 1], xb = px[k];
      int ns = (int)ceil((tb - ta) / dts); if (ns < 1) ns = 1;
      for (int s = 1; s <= ns; s++) {
        double tn = ta + (tb - ta) * s / ns;
        // x is held at its value at the start of the sub-step, then jumps (work counted at the jump)
        ev += evolve(t, tn); t = tn;
        double xn = xa + (xb - xa) * s / ns;
        W += (2.0 / 3.0) * nd * (xn - x); x = xn; setx(x);
      }
    }
    printf("W %.12g Nd_end %ld Nd_start %ld events %ld\n", W, nd, nd0, ev);
    fflush(stdout);
  }
  return 0;
}
