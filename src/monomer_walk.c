// Single mobile monomer in a dimer (perfect-matching) background on the honeycomb lattice (stage-4 optional task D(L)).
//
//   Brick representation as in honeycomb_md_nfold.c (L x L vertices, periodic, bond length 1; A = (r+c) even).
//   Two monomers: B (the tail) fixed, A (the head) mobile.  Only the composite move is allowed: head at v, neighbour w
//   matched to u  ->  dimer (w, u) replaced by (v, w), head moves to u.  Pair creation and annihilation are off
//   (the head may not pair with the tail).  Every allowed move has rate 1/2 per tau0 (Glauber, dE = 0).
//   The background is equilibrated by worms (open a random dimer, move the head by the same rotations with uniform
//   neighbour choice, close when the chosen neighbour is the tail); the rotations are symmetric, so the worms sample
//   the uniform perfect-matching ensemble.
//
// usage: monomer_walk L seed nrun tmax eq_sweeps
//   per run: worms for eq_sweeps x N_v head steps (10x that before the first run; stderr reports the fraction of
//   vertical dimers after it, 1/3 when equilibrated), then a measurement worm is opened
//   at a random dimer and walked (closing allowed) until the head-tail distance is >= L/2; from there the timed walk
//   (no closing) runs for tmax.
// output: "lags t1 t2 ..." then one line per run: "run d0 dmin dx(t1) dy(t1) dx(t2) dy(t2) ..." (unwrapped head
//   displacement at log-spaced lags; d0 = head-tail distance at t = 0, dmin = smallest distance during the run).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "rng.h"

static int L, NV, *mate, (*nb)[3];
static double *px, *py, Lx, Ly;
static inline double mind(double u, double P) { u = fmod(u, P); if (u < 0) u += P; return u > P / 2 ? u - P : u; }
static inline double dist(int a, int b) { double dx = mind(px[b] - px[a], Lx), dy = mind(py[b] - py[a], Ly); return sqrt(dx * dx + dy * dy); }
static inline void bvec(int a, int b, double *dx, double *dy) { *dx = mind(px[b] - px[a], Lx); *dy = mind(py[b] - py[a], Ly); }

// one worm step with uniform neighbour choice; returns 1 if the worm closed
static int worm_step(int *head, int tail, double *ux, double *uy, int allow_close) {
  int v = *head, w = nb[v][ubelow(3)];
  if (w == tail) { if (!allow_close) return 0; mate[v] = w; mate[w] = v; return 1; }
  int u = mate[w];
  double a, b, c, d; bvec(v, w, &a, &b); bvec(w, u, &c, &d);
  mate[w] = v; mate[v] = w; mate[u] = -1; *head = u;
  if (ux) { *ux += a + c; *uy += b + d; }
  return 0;
}

static void worms(long steps) {
  long done = 0;
  while (done < steps) {
    int a; do { a = ubelow(NV); } while (((a / L) + (a % L)) % 2);       // random A vertex (its dimer)
    int tail = mate[a], head = a; mate[a] = -1; mate[tail] = -1;
    while (!worm_step(&head, tail, 0, 0, 1)) done++;
    done++;
  }
}

int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: L seed nrun tmax eq_sweeps\n"); return 1; }
  L = atoi(argv[1]); seed_rng(strtoull(argv[2], 0, 10)); int nrun = atoi(argv[3]); double tmax = atof(argv[4]); double eqs = atof(argv[5]);
  if (L < 4 || L % 2) { fprintf(stderr, "L even\n"); return 1; }
  NV = L * L; mate = malloc(sizeof(int) * NV); nb = malloc(sizeof(int[3]) * NV); px = malloc(sizeof(double) * NV); py = malloc(sizeof(double) * NV);
  Lx = L * sqrt(3.) / 2; Ly = 1.5 * L;
  int *cnt = calloc(NV, sizeof(int));
  for (int r = 0; r < L; r++) for (int c = 0; c < L; c++) {
    int v = r * L + c; px[v] = c * sqrt(3.) / 2; py[v] = 1.5 * r + (((r + c) % 2 == 0) ? 0.5 : 0.0);
  }
  for (int r = 0; r < L; r++) for (int c = 0; c < L; c++) {
    int v = r * L + c, h = r * L + (c + 1) % L;
    nb[v][cnt[v]++] = h; nb[h][cnt[h]++] = v;
    if ((r + c) % 2 == 0) { int u = ((r + 1) % L) * L + c; nb[v][cnt[v]++] = u; nb[u][cnt[u]++] = v; mate[v] = u; mate[u] = v; }
  }
  // log-spaced lags
  int nl = 0; double lag[400]; for (double t = 0.1; t <= tmax * 1.0000001 && nl < 400; t *= 1.15) lag[nl++] = t;
  printf("lags"); for (int k = 0; k < nl; k++) printf(" %.6g", lag[k]); printf("\n");
  worms((long)(10 * eqs * NV));
  {   // diagnostic: fraction of dimers on vertical links (1/3 in the isotropic liquid; 1 in the columnar start)
    long nv = 0; for (int v = 0; v < NV; v++) if (((v / L) + (v % L)) % 2 == 0 && mate[v] == ((v / L + 1) % L) * L + v % L) nv++;
    fprintf(stderr, "vertical dimer fraction after equilibration %.4f\n", (double)nv / (NV / 2));
  }
  double *rx = malloc(sizeof(double) * nl), *ry = malloc(sizeof(double) * nl);
  for (int run = 0; run < nrun; run++) {
    worms((long)(eqs * NV));
    int head, tail;
    while (1) {        // open a worm and walk (closing allowed) until the head is at least L/2 from the tail
      int a; do { a = ubelow(NV); } while (((a / L) + (a % L)) % 2);
      tail = mate[a]; head = a; mate[a] = -1; mate[tail] = -1;
      int closed = 0;
      while (dist(head, tail) < L / 2.0) { if (worm_step(&head, tail, 0, 0, 1)) { closed = 1; break; } }
      if (!closed) break;
    }
    double d0 = dist(head, tail), dmin = d0, ux = 0, uy = 0, t = 0; int k = 0;
    while (k < nl) {
      int nvalid = 0; for (int j = 0; j < 3; j++) if (nb[head][j] != tail) nvalid++;
      double tn = t - log(urp()) / (0.5 * nvalid);
      while (k < nl && lag[k] <= tn) { rx[k] = ux; ry[k] = uy; k++; }
      if (k >= nl) break;
      t = tn;
      int w; do { w = nb[head][ubelow(3)]; } while (w == tail);
      int u = mate[w]; double a, b, c, d; bvec(head, w, &a, &b); bvec(w, u, &c, &d);
      mate[w] = head; mate[head] = w; mate[u] = -1; head = u; ux += a + c; uy += b + d;
      double dd = dist(head, tail); if (dd < dmin) dmin = dd;
    }
    printf("run %.4f %.4f", d0, dmin); for (int j = 0; j < nl; j++) printf(" %.6g %.6g", rx[j], ry[j]); printf("\n");
    fflush(stdout);
    // close the measurement worm by continuing it (closing allowed) so the background stays a perfect matching
    while (!worm_step(&head, tail, 0, 0, 1)) {}
  }
  return 0;
}
