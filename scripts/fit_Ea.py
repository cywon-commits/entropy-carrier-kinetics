"""Arrhenius fits of the monopole-number relaxation time: E_a(H) and the monopole-density gap.

Stage-3 analysis (superseded by scripts/fit_T1_Ea.py). Uses data/stage3/pyrochlore_tau_L12.csv for H <= 3 and data/stage3/pyrochlore_tau_L8.csv for H > 3.
E_a_raw      : slope of ln tau_N versus 1/T
E_a_logcorr  : slope of ln[tau_N / ln(1/rho_m)]  (2D recombination log factor)
rho_gap      : slope of -ln rho_m versus 1/T     (compare with (8/7) Delta_m, prediction P5)
Writes data/stage3/Ea_fits.csv.
"""
import os, sys, csv
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from husimi import Ea_prediction  # noqa: E402


def load(L):
    with open(os.path.join(ROOT, "data", "stage3", f"pyrochlore_tau_L{L}.csv")) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def slope(x, y):
    c, cov = np.polyfit(x, y, 1, cov=True)
    return c[0], np.sqrt(cov[0, 0])


if __name__ == "__main__":
    d8, d12 = load(8), load(12)
    out = []
    for H in [0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]:
        R = [r for r in (d12 if H <= 3 else d8) if r["H"] == H]
        iT = np.array([1 / r["T"] for r in R])
        tau = np.array([r["tau_N"] for r in R])
        rho = np.array([r["rho_m"] for r in R])
        E, dE = slope(iT, np.log(tau))
        El, dEl = slope(iT, np.log(tau / np.log(1 / rho)))
        Er, _ = slope(iT, -np.log(rho))
        Dm = (6 - H) / 3 if H > 0 else 2.0
        out.append([H, float(Ea_prediction(H)), E, dE, El, dEl, Er, Dm, 8 / 7 * Dm if H > 0 else 2.0])
        print("H=%.1f pred=%.2f | Ea=%.2f+-%.2f  Ea(logcorr)=%.2f+-%.2f | rho gap=%.2f (8/7 Dm=%.2f)"
              % (H, out[-1][1], E, dE, El, dEl, Er, out[-1][8]))
    with open(os.path.join(ROOT, "data", "stage3", "Ea_fits.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["H", "Ea_pred", "Ea_raw", "dEa_raw", "Ea_logcorr", "dEa_logcorr", "rho_gap", "Delta_m", "rho_gap_pred"])
        w.writerows(out)
