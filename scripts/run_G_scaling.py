"""Relaxation scaling function G(x) = tau/tau0 in the honeycomb scaling model (predictions P3, P4).

Stage-3 run (superseded by scripts/run_T2_G.py). Writes data/stage3/G_scaling.csv with columns x, L, p_dimer, tau_int, tau_fit.
tau_int: integral of the magnetisation autocorrelation up to C < 0.03.
tau_fit: exponential fit of C(t) on 0.08 < C < 0.7.
"""
import os, csv, subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin", "honeycomb_md_glauber")


def run(x, L, fac):
    est = (0.2 * np.exp(abs(x)) + 1) if x < 0 else 1.0  # rough guess of tau/tau0 for sampling
    dt, K = est / 10, 90
    seed = 11 + int(10 * x) + L
    out = subprocess.run([BIN, str(x), str(L), str(fac * est), str(dt), str(K), str(seed)],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    p = float(out[0].split()[1])
    a = np.array([list(map(float, l.split())) for l in out[1:] if l])
    t, C = a[:, 0], a[:, 1]
    i = np.argmax(C < 0.03) if (C < 0.03).any() else len(C)
    tint = np.trapezoid(C[:i], t[:i])
    msk = (C < 0.7) & (C > 0.08) & (np.arange(len(C)) < i)
    tfit = -1 / np.polyfit(t[msk], np.log(C[msk]), 1)[0] if msk.sum() > 2 else np.nan
    return x, L, p, tint, tfit


if __name__ == "__main__":
    xs = list(range(-9, 10))
    jobs = [(x, 32, 3000) for x in xs] + [(x, 64, 1500) for x in [-8, -6, -4, 0, 4, 8]]
    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        res = list(ex.map(lambda a: run(*a), jobs))
    with open(os.path.join(ROOT, "data", "stage3", "G_scaling.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "L", "p_dimer", "tau_int", "tau_fit"])
        w.writerows(res)
    for r in res:
        print("x=%+3d L=%2d p=%.4f tau_int=%10.3f tau_fit=%10.3f" % r)
