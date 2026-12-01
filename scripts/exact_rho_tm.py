"""Stage-4 item 1b: exact monomer density rho_m(x) of the honeycomb monomer-dimer (scaling) model
from strip transfer matrices (src/tm_monomer_dimer.py), W = 6, 8, ..., 18 (20 for x <= -5), and
comparison with the T2 Monte Carlo rho_m.

Estimate: the value at the largest W; the quoted error is the largest deviation of the last three W
from it (the sequence oscillates with W mod 6, so no extrapolation is attempted).  converged = err/rho < 1e-3.
Writes data/exact_rho_m_W.csv (all W) and data/exact_rho_m.csv (x, rho_exact, err, W_max, MC rho by L).
"""
import os, sys, csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from tm_monomer_dimer import rho_m  # noqa: E402

XS = list(range(-12, -2)) + [v / 2 for v in range(-4, 5)] + list(range(3, 13))


def job(x):
    Ws = list(range(6, 19, 2)) + ([20] if x <= -5 else [])
    return x, [(W, rho_m(W, x, 1e-3)) for W in Ws]


def main(workers=3):
    with ProcessPoolExecutor(workers) as ex:
        res = sorted(ex.map(job, sorted(XS, key=lambda x: x)), key=lambda r: r[0])
    with open(os.path.join(ROOT, "data", "exact_rho_m_W.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["x", "W", "rho_m"])
        for x, seq in res:
            w.writerows([[x, W, r] for W, r in seq])
    mc = {}
    p = os.path.join(ROOT, "data", "T2_G_scaling.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            mc[(float(r["x"]), int(r["L"]))] = (float(r["rho_m"]), float(r["drho_m"]))
    out = []
    for x, seq in res:
        r = np.array([v for _, v in seq])
        sh = r[-1]
        err = float(np.max(np.abs(r[-3:] - sh)))
        row = {"x": x, "rho_exact": sh, "err": err, "converged": int(err / sh < 1e-3), "W_max": seq[-1][0]}
        for L in (32, 64, 128):
            m = mc.get((float(x), L), (np.nan, np.nan))
            row[f"rho_MC_L{L}"], row[f"drho_MC_L{L}"] = m
            row[f"z_L{L}"] = (m[0] - sh) / np.hypot(m[1], err) if np.isfinite(m[0]) else np.nan
        out.append(row)
        print("x=%+5.1f exact=%.7f +- %.1e (W<=%d)  MC L=128 %.6f +- %.6f  z=%+.1f" % (
            x, sh, err, seq[-1][0], row["rho_MC_L128"], row["drho_MC_L128"], row["z_L128"]), flush=True)
    with open(os.path.join(ROOT, "data", "exact_rho_m.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0].keys())); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main()
