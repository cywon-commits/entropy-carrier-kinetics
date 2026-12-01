// Scaling-limit model near H_c: honeycomb monomer-dimer with Glauber link toggles,
// continuous-time (n-fold way) version of honeycomb_md_glauber.c (same rates, same time unit).
//
//   allowed moves: toggle a link whose two end vertices both keep d in {0,1}
//   beta dE(on) = +2x/3, beta dE(off) = -2x/3, x = (H - H_c)/T;  rate 1/(1 + exp(beta dE)) per tau0
//   tau0 = one attempt per link.  Brick representation: L*L vertices, 3L^2/2 links (L even).
//
// usage: honeycomb_md_nfold x L t_eq t_meas dt seed init
//   init 0 = columnar state (every vertical link of the brick lattice occupied: a perfect matching),
//   init 1 = empty state (no dimers).
// output:
//   "summary p <dimer density per link> rho <monomer density per vertex> events <n> eps <events/s>"
//   "M lag n sxy sx sy": multi-tau sums for the dimer density (= magnetisation up to sign/offset)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "rng.h"
#include "multitau.h"

static int (*lk)[2], (*vl)[3], *nvl, *cls, *pos, *mem[2], cnt[2];
static char *d, *n;
static inline int classof(int l) { if (n[l]) return 0; return (!d[lk[l][0]] && !d[lk[l][1]]) ? 1 : -1; }
static void add(int l, int c) { cls[l] = c; if (c < 0) return; pos[l] = cnt[c]; mem[c][cnt[c]++] = l; }
static void del(int l) { int c = cls[l]; if (c < 0) return; int p = pos[l], j = mem[c][--cnt[c]]; mem[c][p] = j; pos[j] = p; }
static inline void reclass(int l) { int c = classof(l); if (c != cls[l]) { del(l); add(l, c); } }

int main(int argc, char **argv) {
  if (argc < 8) { fprintf(stderr, "usage: x L t_eq t_meas dt seed init\n"); return 1; }
  double x = atof(argv[1]); int L = atoi(argv[2]);
  double teq = atof(argv[3]), tmeas = atof(argv[4]), dt = atof(argv[5]);
  seed_rng(strtoull(argv[6], 0, 10)); int init = atoi(argv[7]);
  if (L < 2 || L % 2) { fprintf(stderr, "L must be even\n"); return 1; }
  int NV = L * L, NL = 0;
  lk = malloc(sizeof(int[2]) * (size_t)(3 * NV / 2 + 16)); vl = malloc(sizeof(int[3]) * NV); nvl = calloc(NV, sizeof(int));
  char *vert = calloc(3 * NV / 2 + 16, 1);
  for (int r = 0; r < L; r++) for (int c = 0; c < L; c++) {
    int v = r * L + c;
    lk[NL][0] = v; lk[NL][1] = r * L + (c + 1) % L; NL++;
    if ((r + c) % 2 == 0) { lk[NL][0] = v; lk[NL][1] = ((r + 1) % L) * L + c; vert[NL] = 1; NL++; }
  }
  for (int l = 0; l < NL; l++) for (int e = 0; e < 2; e++) { int v = lk[l][e]; vl[v][nvl[v]++] = l; }
  d = calloc(NV, 1); n = calloc(NL, 1); cls = malloc(sizeof(int) * NL); pos = malloc(sizeof(int) * NL);
  mem[0] = malloc(sizeof(int) * NL); mem[1] = malloc(sizeof(int) * NL);
  long nd = 0;
  if (init == 0) for (int l = 0; l < NL; l++) if (vert[l]) { n[l] = 1; d[lk[l][0]] = d[lk[l][1]] = 1; nd++; }
  for (int l = 0; l < NL; l++) add(l, classof(l));
  double rate[2] = {1 / (1 + exp(-2 * x / 3)), 1 / (1 + exp(2 * x / 3))};  // off, on

  mtau *cm = malloc(sizeof(mtau)); mt_init(cm, dt);
  double t = 0, tend = teq + tmeas, tnext = teq, aP = 0; long events = 0;
  clock_t c0 = clock();
  while (1) {
    double R = cnt[0] * rate[0] + cnt[1] * rate[1];
    double tn = t - log(urp()) / R;
    if (tn > teq) {
      double lo = t > teq ? t : teq, hi = tn < tend ? tn : tend;
      aP += nd * (hi - lo);
      while (tnext <= tn && tnext < tend) { mt_add(cm, (double)nd / NL); tnext += dt; }
    }
    if (tn >= tend) break;
    t = tn;
    int c = (ur() * R < cnt[0] * rate[0]) ? 0 : 1;
    if (cnt[c] == 0) c = 1 - c;
    int l = mem[c][ubelow(cnt[c])], v = lk[l][0], w = lk[l][1];
    if (c == 0) { n[l] = 0; d[v] = d[w] = 0; nd--; } else { n[l] = 1; d[v] = d[w] = 1; nd++; }
    for (int k = 0; k < 3; k++) { reclass(vl[v][k]); reclass(vl[w][k]); }
    events++;
  }
  double secs = (double)(clock() - c0) / CLOCKS_PER_SEC, p = aP / tmeas / NL;
  printf("summary p %.8f rho %.8f events %ld eps %.4g\n", p, 1 - 2.0 * aP / tmeas / NV, events, events / (secs > 0 ? secs : 1e-9));
  mt_print(cm, "M", stdout);
  return 0;
}
