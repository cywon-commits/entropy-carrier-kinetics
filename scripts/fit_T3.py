"""Stage-4 T3 fits (contrast models for P8).  Points used: eq_ok, len_ok, and fs_ok where defined.

(a) TIAFM h = 0: slopes of ln tau_loc (int; tail where tailloc_ok) and ln tau_long vs 1/T per L (Arrhenius
    barrier, expected ~0); z from ln tau_long vs ln L at each T.
(b) TIAFM h = 6 + delta: slope of ln tau_M vs delta/T (expected ~0) and of -ln n_down vs delta/T (expected 2).
(c) square ice, Delta = 1: slope of ln tau_N vs Delta/T (E_a/Delta), of -ln rho_m (density barrier / Delta);
    P6' with E_hop = 0:  tau_N = A (rho/P_esc(rho)) exp(2 Delta/T), P_esc with g = 1/3 (six-vertex transfer
    matrix, data/exact_g_square_ice.csv) and c_sq = 1/sqrt2 (square-lattice analogue of c_geo: area a^2 per
    vertex, R = half the mean spacing of opposite charges), c = 1, 2 as systematics;
    P5' (crossover density): slope of -ln(rho^2/P_esc) vs Delta/T (expected 2);
    P6a: slope of ln(sigma_M/rho_m) vs Delta/T (expected 0, E_hop = 0);
    effective exponent of C_{+-}(r) on 2 <= r <= R.
Writes data/T3_fits.csv.
"""
import os, sys, csv
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from pesc import P_esc, R_over_a  # noqa: E402

D = os.path.join(ROOT, "data")
G_SQ = 1.0 / 3.0
C_SQ = {"sq": 1 / np.sqrt(2), "1": 1.0, "2": 2.0}


def load(name):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        return []
    return [{k: (v if k == "commit" else float(v)) for k, v in r.items()} for r in csv.DictReader(open(p))]


def wfit(x, y, s):
    x, y, s = map(np.asarray, (x, y, s))
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0) & np.isfinite(x)
    x, y, s = x[ok], y[ok], s[ok]
    if len(x) < 3:
        return np.nan, np.nan, np.nan, len(x)
    w = 1 / s ** 2
    A = np.vstack([x, np.ones_like(x)]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    p = cov @ (A.T @ (w * y))
    chi2 = np.sum(w * (y - A @ p) ** 2) / (len(x) - 2)
    return p[0], np.sqrt(cov[0, 0]) * max(1.0, np.sqrt(chi2)), chi2, len(x)


def row(model, L, quantity, slope, err, chi2, n, pred, note=""):
    return {"model": model, "L": L, "quantity": quantity, "value": slope, "err": err, "chi2": chi2, "n": n,
            "pred": pred, "sigma": (slope - pred) / err if np.isfinite(pred) and err and np.isfinite(err) else np.nan, "note": note}


def main():
    out = []
    A = load("T3a_tiafm.csv")
    for L in sorted({r["L"] for r in A}):
        P = [r for r in A if r["L"] == L and r["eq_ok"] and r["len_ok"]]
        iT = [1 / r["T"] for r in P]
        for q, est in (("tauloc", "int"), ("taulong", "tail"), ("taulong", "int")):
            y = [np.log(r[f"{q}_{est}"]) for r in P]; s = [r[f"d{q}_{est}"] / r[f"{q}_{est}"] for r in P]
            out.append(row("TIAFM h=0", L, f"E_a of {q}_{est} (slope vs 1/T, units of J)", *wfit(iT, y, s), 0.0))
        Q = [r for r in P if r["tailloc_ok"]]
        y = [np.log(r["tauloc_tail"]) for r in Q]; s = [r["dtauloc_tail"] / r["tauloc_tail"] for r in Q]
        out.append(row("TIAFM h=0", L, "E_a of tauloc_tail (points with run >= 500 tau)", *wfit([1 / r["T"] for r in Q], y, s), 0.0))
    for T in sorted({r["T"] for r in A}):
        P = [r for r in A if r["T"] == T and r["eq_ok"] and r["len_ok"]]
        for est in ("tail", "int"):
            out.append(row("TIAFM h=0", 0, f"z from tau_long_{est} vs L at T = {T:g}",
                           *wfit(np.log([r["L"] for r in P]), [np.log(r[f"taulong_{est}"]) for r in P],
                                 [r[f"dtaulong_{est}"] / r[f"taulong_{est}"] for r in P]), 2.0))
    B = load("T3b_tiafm_field.csv")
    for L in sorted({r["L"] for r in B}):
        P = [r for r in B if r["L"] == L and r["eq_ok"] and r["len_ok"]]
        k = [r["delta_over_T"] for r in P]
        for est in ("int", "tail"):
            out.append(row("TIAFM h=6+delta", L, f"d ln tau_M_{est} / d(delta/T)",
                           *wfit(k, [np.log(r[f"tauM_{est}"]) for r in P], [r[f"dtauM_{est}"] / r[f"tauM_{est}"] for r in P]), 0.0,
                           "all points; fewer than 30 defects for most"))
        out.append(row("TIAFM h=6+delta", L, "d(-ln n_down) / d(delta/T)",
                       *wfit(k, [-np.log(r["ndown"]) for r in P], [r["dndown"] / r["ndown"] for r in P]), 2.0))
        Pd = [r for r in P if r["delta_over_T"] >= 3]           # dilute defects (n_down < 0.3 %)
        kd = [r["delta_over_T"] for r in Pd]
        out.append(row("TIAFM h=6+delta", L, "d ln tau_M_tail / d(delta/T), delta/T >= 3",
                       *wfit(kd, [np.log(r["tauM_tail"]) for r in Pd], [r["dtauM_tail"] / r["tauM_tail"] for r in Pd]), 0.0))
        out.append(row("TIAFM h=6+delta", L, "d(-ln n_down) / d(delta/T), delta/T >= 3",
                       *wfit(kd, [-np.log(r["ndown"]) for r in Pd], [r["dndown"] / r["ndown"] for r in Pd]), 2.0))
    C = load("T3c_square_ice.csv")
    for L in sorted({r["L"] for r in C}):
        P = [r for r in C if r["L"] == L and r["eq_ok"] and r["len_ok"] and r["fs_ok"]]
        if len(P) < 3:
            out.append(row("square ice", L, "(fewer than 3 usable points)", np.nan, np.nan, np.nan, len(P), np.nan))
            continue
        k = np.array([r["Delta_over_T"] for r in P]); rho = np.array([r["rho_m"] for r in P]); drho = np.array([r["drho_m"] for r in P])
        for est in ("tail", "int"):
            tau = np.array([r[f"tauN_{est}"] for r in P]); s = np.array([r[f"dtauN_{est}"] for r in P]) / tau
            out.append(row("square ice", L, f"E_a/Delta from tauN_{est}", *wfit(k, np.log(tau), s), np.nan))
            for cn, c in C_SQ.items():
                pe = P_esc(rho, c, G_SQ)
                u = np.log(rho / pe) + 2 * k
                Ed = wfit(k, u, s)[0]
                y = np.log(tau) - u
                rs = wfit(k, y, s)
                w = 1 / s ** 2; lnA = np.sum(w * y) / np.sum(w); chi = np.sum(w * (y - lnA) ** 2) / (len(y) - 1)
                out.append(row("square ice", L, f"P6' (E_hop=0, g=1/3, c={cn}), tauN_{est}: residual slope", rs[0], rs[1], chi, rs[3], 0.0,
                               f"implied E_a/Delta = {Ed:.3f}; R/a = {R_over_a(rho, c).min():.1f}-{R_over_a(rho, c).max():.1f}"))
        out.append(row("square ice", L, "density barrier / Delta (-ln rho_m)", *wfit(k, -np.log(rho), drho / rho), np.nan))
        for cn, c in C_SQ.items():
            out.append(row("square ice", L, f"P5' slope -ln(rho^2/P_esc) (g=1/3, c={cn})",
                           *wfit(k, -np.log(rho ** 2 / P_esc(rho, c, G_SQ)), 2 * drho / rho), 2.0))
        sig = np.array([r["sigma_M"] for r in P]); dsig = np.array([r["dsigma_M"] for r in P])
        out.append(row("square ice", L, "P6a: d ln(sigma_M/rho_m) / d(Delta/T)",
                       *wfit(k, np.log(sig / rho), np.hypot(dsig / sig, drho / rho)), 0.0))
        kp = wfit(np.log(rho), np.log(sig / rho), np.hypot(dsig / sig, drho / rho))
        out.append(row("square ice", L, "kappa: sigma_M/rho_m ~ rho_m^kappa (E_hop = 0)", *kp, 0.0))
        tt = np.array([r["tauN_tail"] for r in P]); dtt = np.array([r["dtauN_tail"] for r in P])
        out.append(row("square ice", L, "capture rate k = 1/(2 tau_N rho): exponent lambda, k ~ rho^lambda (observation)",
                       *wfit(np.log(rho), -np.log(2 * tt * rho), np.hypot(dtt / tt, drho / rho)), np.nan))
        tP = np.array([r["tauP_tail"] for r in P]); tN = np.array([r["tauN_tail"] for r in P])
        out.append(row("square ice", L, "tau_P/tau_N (tail), mean over points", float(np.mean(tP / tN)), float(np.std(tP / tN)), np.nan, len(P), np.nan))
    PC = load("T3c_pair_corr.csv")
    for L in sorted({r["L"] for r in PC}):
        for k in sorted({r["Delta_over_T"] for r in PC if r["L"] == L}):
            rr = [r for r in C if r["L"] == L and r["Delta_over_T"] == k][0]
            Rg = float(R_over_a(rr["rho_m"], C_SQ["sq"]))
            q = [r for r in PC if r["L"] == L and r["Delta_over_T"] == k and 2 <= r["r"] <= Rg and r["C_pm"] > 0 and r["dC_pm"] > 0]
            sl = wfit(np.log([r["r"] for r in q]), np.log([r["C_pm"] for r in q]), [r["dC_pm"] / r["C_pm"] for r in q])
            out.append(row("square ice", L, f"effective g from C_+-(r), Delta/T = {k:g} (2 <= r <= R = {Rg:.1f})", -sl[0], sl[1], sl[2], sl[3], G_SQ))
    with open(os.path.join(D, "T3_fits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0].keys())); w.writeheader(); w.writerows(out)
    for r in out:
        print("%-16s L=%3d %-72s %8.4f +- %6.4f chi2=%6.2f n=%2d pred=%s sigma=%s %s" % (
            r["model"], r["L"], r["quantity"][:72], r["value"], r["err"] if np.isfinite(r["err"]) else 0, r["chi2"], r["n"],
            r["pred"], "%.1f" % r["sigma"] if np.isfinite(r["sigma"]) else "-", r["note"]))


if __name__ == "__main__":
    main()
