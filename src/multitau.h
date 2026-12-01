// Multi-tau correlator (Ramirez et al., J. Chem. Phys. 133, 154103 (2010)), log-spaced lags.
// Level 0 holds the raw samples at spacing dt; level k holds block averages over 2^k samples.
// For each lag it accumulates n, sum x(t) x(t+lag), sum x(t), sum x(t+lag), so the caller can
// subtract a mean (global or per replica) afterwards.  P = points per level (lags P/2..P-1 on
// levels k >= 1), NLEV = number of levels.
#ifndef MULTITAU_H
#define MULTITAU_H
#include <stdio.h>
#include <string.h>
#define MT_P 16
#define MT_NLEV 40
typedef struct {
  double buf[MT_NLEV][MT_P];       // ring buffers, newest at index head
  int head[MT_NLEV], fill[MT_NLEV];
  double acc[MT_NLEV]; int nacc[MT_NLEV];
  double sxy[MT_NLEV][MT_P], sx[MT_NLEV][MT_P], sy[MT_NLEV][MT_P]; long n[MT_NLEV][MT_P];
  double dt;
} mtau;

static void mt_init(mtau *m, double dt) { memset(m, 0, sizeof(*m)); m->dt = dt; }

static void mt_add_level(mtau *m, int k, double v) {
  if (k >= MT_NLEV) return;
  m->head[k] = (m->head[k] + 1) % MT_P; m->buf[k][m->head[k]] = v;
  if (m->fill[k] < MT_P) m->fill[k]++;
  int j0 = (k == 0) ? 0 : MT_P / 2;
  for (int j = j0; j < m->fill[k]; j++) {           // pair (older = j steps back, newer = v)
    double o = m->buf[k][(m->head[k] - j + MT_P) % MT_P];
    m->sxy[k][j] += o * v; m->sx[k][j] += o; m->sy[k][j] += v; m->n[k][j]++;
  }
  m->acc[k] += v; if (++m->nacc[k] == 2) { double a = m->acc[k] / 2; m->acc[k] = 0; m->nacc[k] = 0; mt_add_level(m, k + 1, a); }
}
static inline void mt_add(mtau *m, double v) { mt_add_level(m, 0, v); }

// prints "lag n sxy sx sy" for every populated lag, prefixed by tag
static void mt_print(const mtau *m, const char *tag, FILE *f) {
  for (int k = 0; k < MT_NLEV; k++) {
    int j0 = (k == 0) ? 0 : MT_P / 2;
    for (int j = j0; j < MT_P; j++) {
      if (m->n[k][j] == 0) continue;
      fprintf(f, "%s %.10g %ld %.17g %.17g %.17g\n", tag, j * m->dt * (double)(1L << k), m->n[k][j],
              m->sxy[k][j], m->sx[k][j], m->sy[k][j]);
    }
  }
}
#endif
