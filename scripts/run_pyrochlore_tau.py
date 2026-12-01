"""Full [111] spin-ice model: relaxation times tau_M, tau_N versus (H, T) (predictions P5, P6).

Temperatures are chosen so that E_pred/T spans a fixed window, with E_pred from P6 (or the
naive two-channel estimate used in the first runs).  Stage-3 run (superseded by scripts/run_T1_Ea.py). Writes data/stage3/pyrochlore_tau_L{L}.csv.

usage: python3 scripts/run_pyrochlore_tau.py L [--H 0 1 ...] [--k 4 5 6 7 8] [--fac 2000] [--pref 0.1]
  L=8  run used : --H 0 1 1.5 2 2.5 3 3.5 4 4.5 5 --k 4 5 6 7 8 --fac 2000 --pref 0.1
  L=12 run used : --H 0 1 1.5 2 2.5 3 --k 4 4.75 5.5 6.25 7 --fac 1500 --pref 0.2
"""
import os, csv, argparse, subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin", "pyrochlore_111_glauber")


def E_guess(H):
    """Naive two-channel estimate min(H_c - H, 2 + H/3) used to choose the temperature grid."""
    return 2.0 if H == 0 else min(6 - H, 2 + H / 3)


def tail_tau(t, C):
    i = np.argmax(C < 0.03) if (C < 0.03).any() else len(C)
    msk = (C < 0.5) & (C > 0.05) & (np.arange(len(C)) < i)
    return -1 / np.polyfit(t[msk], np.log(C[msk]), 1)[0] if msk.sum() >= 4 else np.nan


def run(H, T, L, fac, pref):
    est = pref * np.exp(E_guess(H) / T) + 1
    dt, K = est / 8, 120
    seed = int(1000 * H + 100 * T) + 11 + (12 if L == 12 else 0)
    out = subprocess.run([BIN, str(H), str(T), str(L), str(fac * est), str(dt), str(K), str(seed)],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    m, rho = float(out[0].split()[1]), float(out[0].split()[3])
    a = np.array([list(map(float, l.split())) for l in out[1:] if l])
    return H, T, m, rho, tail_tau(a[:, 0], a[:, 1]), tail_tau(a[:, 0], a[:, 2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int)
    ap.add_argument("--H", type=float, nargs="+", default=[0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5])
    ap.add_argument("--k", type=float, nargs="+", default=[4, 5, 6, 7, 8])
    ap.add_argument("--fac", type=float, default=2000)
    ap.add_argument("--pref", type=float, default=0.1)
    a = ap.parse_args()
    jobs = [(H, E_guess(H) / k) for H in a.H for k in a.k]
    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        res = list(ex.map(lambda j: run(j[0], j[1], a.L, a.fac, a.pref), jobs))
    with open(os.path.join(ROOT, "data", "stage3", f"pyrochlore_tau_L{a.L}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["H", "T", "m", "rho_m", "tau_M", "tau_N"])
        w.writerows(res)
    for r in res:
        print("H=%.1f T=%.4f m=%.4f rho=%.5f tauM=%9.2f tauN=%9.2f" % r)
