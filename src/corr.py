"""Correlation-function analysis shared by the stage-4 scripts.

The n-fold codes print multi-tau sums per observable: lag, n, sum x(t)x(t+lag), sum x(t),
sum x(t+lag).  Replicas are combined with a common (global) mean; errors come from a
leave-one-replica-out jackknife.

Relaxation-time estimators (stage-4 request, section 2):
  tau_int  : integral of C(t) up to a self-consistent window W >= 6 tau_int(W)
  tau_tail : exponential fit of ln C(t) on C in [0.05, 0.5] (up to the first crossing of 0.05)
"""
import subprocess
import numpy as np
from scipy.optimize import curve_fit


def run_binary(cmd):
    out = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, check=True).stdout
    return parse(out)


def parse(text):
    summ, tabs = {}, {}
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "summary":
            summ = {f[i]: float(f[i + 1]) for i in range(1, len(f) - 1, 2)}
        else:
            tabs.setdefault(f[0], []).append([float(v) for v in f[1:]])
    return summ, {k: np.array(v) for k, v in tabs.items()}


def combine(tables):
    """Normalised autocorrelation C(lag) from a list of per-replica multi-tau tables."""
    nlag = min(len(t) for t in tables)
    S = sum(t[:nlag, 1:] for t in tables)
    n, sxy, sx, sy = S.T
    cov = sxy / n - (sx / n) * (sy / n)
    lag = tables[0][:nlag, 0]
    if cov[0] <= 0:
        return lag, np.full(nlag, np.nan)
    return lag, cov / cov[0]


def tau_int(t, C, c=6.0):
    """Self-consistent integrated time; nan if no window W >= c tau_int(W) exists in the data."""
    if not np.isfinite(C).all():
        return np.nan
    I = np.concatenate([[0.0], np.cumsum(0.5 * (C[1:] + C[:-1]) * np.diff(t))])
    ok = np.nonzero((t >= c * I) & (t > 0))[0]
    return I[ok[0]] if len(ok) else np.nan


def tau_tail(t, C, lo=0.05, hi=0.5):
    if not np.isfinite(C).all():
        return np.nan
    below = np.nonzero(C < lo)[0]
    end = below[0] if len(below) else len(C)
    m = (C[:end] <= hi) & (C[:end] >= lo)
    if m.sum() < 3:
        return np.nan
    k = np.polyfit(t[:end][m], np.log(C[:end][m]), 1)[0]
    return -1.0 / k if k < 0 else np.nan


def two_exp(t, C, cmin=0.02):
    """Fit C = A exp(-t/tf) + (1-A) exp(-t/ts) on C > cmin.  Returns (A, tf, ts) or nans."""
    below = np.nonzero(C < cmin)[0]
    end = below[0] if len(below) else len(C)
    tt, cc = t[1:end], C[1:end]
    if len(tt) < 6:
        return np.nan, np.nan, np.nan
    f = lambda t, A, lf, ls: A * np.exp(-t / np.exp(lf)) + (1 - A) * np.exp(-t / np.exp(ls))
    ts0 = tau_tail(t, C)
    ts0 = ts0 if np.isfinite(ts0) else tt[-1] / 3
    best = None
    for A0 in (0.2, 0.5, 0.8):
        for tf0 in (ts0 / 100, ts0 / 10):
            try:
                p, _ = curve_fit(f, tt, cc, p0=[A0, np.log(tf0), np.log(ts0)],
                                 bounds=([0, np.log(tt[0] / 10), np.log(tt[0] / 10)], [1, np.log(tt[-1] * 10), np.log(tt[-1] * 10)]),
                                 sigma=0.01 + 0.1 * cc, maxfev=20000)
            except Exception:
                continue
            r = np.sum(((f(tt, *p) - cc) / (0.01 + 0.1 * cc)) ** 2)
            if best is None or r < best[0]:
                best = (r, p)
    if best is None:
        return np.nan, np.nan, np.nan
    A, lf, ls = best[1]
    tf, ts = np.exp(lf), np.exp(ls)
    if tf > ts:
        A, tf, ts = 1 - A, ts, tf
    return A, tf, ts


def jackknife(tables, fn):
    """fn(t, C) -> scalar or tuple.  Returns (value from all replicas, jackknife error)."""
    t, C = combine(tables)
    full = np.atleast_1d(np.asarray(fn(t, C), dtype=float))
    n = len(tables)
    if n < 2:
        return full, np.full_like(full, np.nan)
    loo = np.array([np.atleast_1d(fn(*combine(tables[:i] + tables[i + 1:]))) for i in range(n)], dtype=float)
    err = np.sqrt((n - 1) / n * np.nansum((loo - np.nanmean(loo, axis=0)) ** 2, axis=0))
    err[np.isnan(loo).any(axis=0)] = np.nan
    return full, err


def mean_err(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan)
