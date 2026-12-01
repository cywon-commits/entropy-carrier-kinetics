"""P7, kinetic part: the full-model relaxation time tau_N(H, T) (T1, L = 16) against the scaling function
G(x) of the honeycomb model (T2, L = 128, tail estimator) at x = (H - H_c)/T.

G(x) between grid points: cubic spline of ln G_tail and of its relative error (points passing all checks).
ratio = tau_N,tail / G_tail(x), error from both relative errors in quadrature.  T1 points: eq_ok, fs_ok,
len_ok, H >= 2 (the P6' range); points outside -12 <= x <= 0 are skipped.
Writes data/P7_tau_vs_G.csv and data/P7_tau_vs_G_summary.csv (weighted mean ratio and chi2 against 1 per H).
"""
import os, csv
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")


def load(name):
    return [{k: (v if k == "commit" else float(v)) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(D, name)))]


def Gspline():
    R = sorted([r for r in load("T2_G_scaling.csv") if r["L"] == 128 and r["eq_ok"] and r["fs_ok"] and r["len_ok"] and r["x"] <= 0.5],
               key=lambda r: r["x"])
    x = np.array([r["x"] for r in R]); g = np.array([r["G_tail"] for r in R]); dg = np.array([r["dG_tail"] for r in R])
    return CubicSpline(x, np.log(g)), CubicSpline(x, dg / g), x.min(), x.max()


def main():
    sg, se, xlo, xhi = Gspline()
    out = []
    for r in load("T1_pyrochlore_tau.csv"):
        if r["L"] != 16 or r["H"] < 2 or not (r["eq_ok"] and r["fs_ok"] and r["len_ok"]):
            continue
        x = (r["H"] - 6.0) / r["T"]
        if not (xlo <= x <= 0):
            continue
        G = float(np.exp(sg(x))); eG = abs(float(se(x)))
        ratio = r["tauN_tail"] / G
        out.append({"H": r["H"], "T": r["T"], "x": x, "tauN_tail": r["tauN_tail"], "dtauN_tail": r["dtauN_tail"], "G_tail_x": G,
                    "dG_tail_x": eG * G, "ratio": ratio, "dratio": ratio * np.hypot(r["dtauN_tail"] / r["tauN_tail"], eG), "fpin": r["fpin"]})
    out.sort(key=lambda r: (r["H"], -r["T"]))
    with open(os.path.join(D, "P7_tau_vs_G.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0].keys())); w.writeheader(); w.writerows(out)
    summ = []
    for H in sorted({r["H"] for r in out}):
        q = [r for r in out if r["H"] == H]
        rr = np.array([r["ratio"] for r in q]); dr = np.array([r["dratio"] for r in q]); w = 1 / dr ** 2
        m = np.sum(w * rr) / np.sum(w); dm = np.sqrt(1 / np.sum(w)); chi1 = np.sum(((rr - 1) / dr) ** 2) / len(rr)
        summ.append({"H": H, "n": len(q), "T_min": min(r["T"] for r in q), "T_max": max(r["T"] for r in q),
                     "tau_min": min(r["tauN_tail"] for r in q), "tau_max": max(r["tauN_tail"] for r in q),
                     "ratio_min": rr.min(), "ratio_max": rr.max(), "ratio_wmean": m, "dratio_wmean": dm, "chi2_vs_1": chi1})
    with open(os.path.join(D, "P7_tau_vs_G_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    for r in summ:
        print("H=%.2f n=%d T=%.3f-%.3f tau=%.0f-%.0f ratio %.2f-%.2f wmean %.3f+-%.3f chi2(ratio=1)/n=%.1f" % (
              r["H"], r["n"], r["T_min"], r["T_max"], r["tau_min"], r["tau_max"], r["ratio_min"], r["ratio_max"], r["ratio_wmean"], r["dratio_wmean"], r["chi2_vs_1"]))
    for r in out:
        print("H=%.2f T=%.4f x=%+7.2f tau_N=%9.1f+-%6.1f G(x)=%9.1f+-%6.1f ratio=%.3f+-%.3f" % (
            r["H"], r["T"], r["x"], r["tauN_tail"], r["dtauN_tail"], r["G_tail_x"], r["dG_tail_x"], r["ratio"], r["dratio"]))


if __name__ == "__main__":
    main()
