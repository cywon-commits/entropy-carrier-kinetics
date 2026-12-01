"""Stage-4 T2 fits (honeycomb scaling model), following the review of T1.

Points used: eq_ok, fs_ok (>= 30 monomers), len_ok.  Plateau side = x <= -3 (fixed before the run;
x <= -5 is reported as a sensitivity check).  P_esc from src/pesc.py with c = c_geo, 1, 2.

1. G plateau side, amplitude-only form   G = A (rho/P_esc(rho)) exp(4|x|/3):
   ln A (weighted mean), chi2/dof, residual slope of ln G - ln(rho/P_esc) - 4|x|/3 vs |x|, and the
   free slope of ln[G P_esc/rho] vs |x| (prediction 4/3).  For G_tail (primary) and G_int.
2. Density, crossover form  rho^2/P_esc(rho) = B exp(-2|x|/3)  (detailed balance with a capture rate
   independent of rho; asymptotically rho ~ exp(-(8/21)|x|)): ln B, chi2/dof, free slope (pred. 2/3);
   also the slope of -ln rho vs |x| (asymptotic 8/21).
3. Exponent g from C_{+-}(r) ~ r^(-g): weighted fit of ln C_{+-} vs ln r on 2 <= r <= R (c_geo, from
   the measured rho), per (L, x); C_{same}(r) the same way.
4. Saturated side x >= 2: mean and range of G.
5. P6a (review of T2): sigma_M / rho_m ~ exp(-E_hop/T); honeycomb d ln(sigma_M/rho_m)/d|x| = -2/3, with
   sigma_M = chi_P/tau_P (weighted fit; 'value' holds the unweighted slope).  Also kappa in
   sigma_M/rho_m = A exp(-E_hop/T) rho_m^kappa, and (observation only) the effective density exponent lambda of
   the capture rate k = Gamma_c/rho^2 = 1/(2 tau rho): k exp(E_hop/T) ~ rho^lambda.
6. Size dependence: z = (G_L - G_L')/sqrt(err^2 + err'^2) for L = 32/64 and 64/128 at equal x.
Sections 1, 2, 5 are repeated for L = 128 with the exact transfer-matrix density (data/exact_rho_m.csv,
section names ending in _rhoTM; G weights then include the density error).
Writes data/T2_fits.csv (sections 1, 2, 4, 5), data/T2_g_exponent.csv, data/T2_collapse.csv and
data/G_scaling.csv (ensemble G(x), replaces the stage-3 single-run file).
"""
import os, sys, csv
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from pesc import P_esc, R_over_a, C_SET, C_GEO  # noqa: E402

D = os.path.join(ROOT, "data")


def load(name):
    with open(os.path.join(D, name)) as f:
        return [{k: (v if k == "commit" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def wfit(x, y, s):
    x, y, s = map(np.asarray, (x, y, s))
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    x, y, s = x[ok], y[ok], s[ok]
    if len(x) < 3:
        return np.nan, np.nan, np.nan, np.nan, len(x)
    w = 1 / s ** 2
    A = np.vstack([x, np.ones_like(x)]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    p = cov @ (A.T @ (w * y))
    chi2 = np.sum(w * (y - A @ p) ** 2) / (len(x) - 2)
    return p[0], np.sqrt(cov[0, 0]) * max(1.0, np.sqrt(chi2)), chi2, p[1], len(x)


def amp(y, s):
    w = 1 / s ** 2
    m = np.sum(w * y) / np.sum(w)
    chi = np.sum(w * (y - m) ** 2) / max(1, len(y) - 1)
    return m, np.sqrt(1 / np.sum(w)) * max(1.0, np.sqrt(chi)), chi


def main():
    R = load("T2_G_scaling.csv")
    ok = [r for r in R if r["eq_ok"] and r["fs_ok"] and r["len_ok"]]
    Ls = sorted({int(r["L"]) for r in R})
    fits = []
    EX = {}
    pex = os.path.join(D, "exact_rho_m.csv")
    if os.path.exists(pex):
        EX = {float(r["x"]): (float(r["rho_exact"]), float(r["err"])) for r in csv.DictReader(open(pex))}
    for L, src in [(L, "MC") for L in Ls] + ([(max(Ls), "TM")] if EX else []):
        for xmax in (-3, -5):
            P = sorted([r for r in ok if r["L"] == L and r["x"] <= xmax], key=lambda r: r["x"])
            if len(P) < 3:
                continue
            ax = np.array([-r["x"] for r in P])
            if src == "MC":
                rho = np.array([r["rho_m"] for r in P]); drho = np.array([r["drho_m"] for r in P])
            else:   # exact transfer-matrix density (W <= 20; error = spread of the last three W)
                rho = np.array([EX[r["x"]][0] for r in P]); drho = np.array([EX[r["x"]][1] for r in P])
            for cname, c in C_SET.items():
                pe = P_esc(rho, c)
                for est in ("tail", "int"):
                    G = np.array([r["G_" + est] for r in P]); s = np.array([r["dG_" + est] for r in P]) / G
                    if src == "TM":
                        s = np.hypot(s, drho / rho)
                    y = np.log(G) - np.log(rho / pe) - 4 * ax / 3
                    lnA, dlnA, chi = amp(y, s)
                    rs, drs, _, _, n = wfit(ax, y, s)
                    fs, dfs, chif, _, _ = wfit(ax, np.log(G * pe / rho), s)
                    fits.append({"section": "G_P6prime" + ("" if src == "MC" else "_rhoTM"), "L": L, "x_max": xmax, "c": cname, "estimator": est, "n": n,
                                 "value": lnA, "err": dlnA, "chi2": chi, "resid_slope": rs, "dresid_slope": drs,
                                 "free_slope": fs, "dfree_slope": dfs, "pred_slope": 4 / 3,
                                 "R_over_a_min": R_over_a(rho, c).min(), "R_over_a_max": R_over_a(rho, c).max()})
                z = np.log(rho ** 2 / pe); s5 = 2 * drho / rho
                lnB, dlnB, chi = amp(z + 2 * ax / 3, s5)
                rs, drs, _, _, n = wfit(ax, z + 2 * ax / 3, s5)
                fs, dfs, _, _, _ = wfit(ax, -z, s5)
                fits.append({"section": "rho_crossover" + ("" if src == "MC" else "_rhoTM"), "L": L, "x_max": xmax, "c": cname, "estimator": "", "n": n,
                             "value": lnB, "err": dlnB, "chi2": chi, "resid_slope": rs, "dresid_slope": drs,
                             "free_slope": fs, "dfree_slope": dfs, "pred_slope": 2 / 3,
                             "R_over_a_min": R_over_a(rho, c).min(), "R_over_a_max": R_over_a(rho, c).max()})
            fs, dfs, chi, _, n = wfit(ax, -np.log(rho), drho / rho)
            fits.append({"section": "rho_asymptotic" + ("" if src == "MC" else "_rhoTM"), "L": L, "x_max": xmax, "c": "", "estimator": "", "n": n,
                         "value": np.nan, "err": np.nan, "chi2": chi, "resid_slope": np.nan, "dresid_slope": np.nan,
                         "free_slope": fs, "dfree_slope": dfs, "pred_slope": 8 / 21, "R_over_a_min": np.nan, "R_over_a_max": np.nan})
            # P6a: sigma_M / rho_m ~ exp(-E_hop/T), honeycomb: d ln(sigma_M/rho_m)/d|x| = -2/3
            sig = np.array([r["sigma_M"] for r in P]); dsig = np.array([r["dsigma_M"] for r in P])
            q = np.log(sig / rho); dq = np.hypot(dsig / sig, drho / rho)
            fs, dfs, chi, _, n = wfit(ax, q, dq)
            fu = np.polyfit(ax, q, 1)[0]
            # kappa: sigma_M/rho_m = A exp(-E_hop/T) rho_m^kappa, E_hop/T = 2|x|/3
            kp, dkp, chk, _, nk = wfit(np.log(rho), q + 2 * ax / 3, dq)
            fits.append({"section": "P6a_kappa" + ("" if src == "MC" else "_rhoTM"), "L": L, "x_max": xmax, "c": "", "estimator": "int",
                         "n": nk, "value": kp, "err": dkp, "chi2": chk, "resid_slope": np.nan, "dresid_slope": np.nan,
                         "free_slope": kp, "dfree_slope": dkp, "pred_slope": 0.0, "R_over_a_min": np.nan, "R_over_a_max": np.nan})
            # observation: capture rate k = Gamma_c/rho^2 = 1/(2 tau rho) (linearised bimolecular relaxation);
            # effective density exponent lambda of k exp(E_hop/T) ~ rho^lambda
            Gt = np.array([r["G_tail"] for r in P]); dGt = np.array([r["dG_tail"] for r in P])
            lk = -np.log(2 * Gt * rho) + 2 * ax / 3
            lam, dlam, chl, _, nl = wfit(np.log(rho), lk, np.hypot(dGt / Gt, drho / rho))
            fits.append({"section": "capture_rate_exponent" + ("" if src == "MC" else "_rhoTM"), "L": L, "x_max": xmax, "c": "", "estimator": "tail",
                         "n": nl, "value": lam, "err": dlam, "chi2": chl, "resid_slope": np.nan, "dresid_slope": np.nan,
                         "free_slope": lam, "dfree_slope": dlam, "pred_slope": 0.0, "R_over_a_min": np.nan, "R_over_a_max": np.nan})
            fits.append({"section": "P6a_sigma_over_rho" + ("" if src == "MC" else "_rhoTM"), "L": L, "x_max": xmax, "c": "", "estimator": "int", "n": n,
                         "value": fu, "err": np.nan, "chi2": chi, "resid_slope": np.nan, "dresid_slope": np.nan,
                         "free_slope": fs, "dfree_slope": dfs, "pred_slope": -2 / 3,
                         "R_over_a_min": np.nan, "R_over_a_max": np.nan})
        S = [r for r in ok if r["L"] == L and r["x"] >= 2] if src == "MC" else []
        if S:
            g = np.array([r["G_tail"] for r in S]); gi = np.array([r["G_int"] for r in S])
            fits.append({"section": "saturated_G", "L": L, "x_max": 2, "c": "", "estimator": "tail/int", "n": len(S),
                         "value": g.mean(), "err": gi.mean(), "chi2": np.nan, "resid_slope": g.min(), "dresid_slope": g.max(),
                         "free_slope": gi.min(), "dfree_slope": gi.max(), "pred_slope": np.nan, "R_over_a_min": np.nan, "R_over_a_max": np.nan})
    keys = list(fits[0].keys())
    with open(os.path.join(D, "T2_fits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(fits)
    for r in fits:
        print("%-24s L=%3d x<=%+d c=%-3s %-4s n=%2d val=%8.4f+-%6.4f chi2=%7.2f resid=%+.4f+-%.4f free=%.4f+-%.4f (pred %.4f)" % (
            r["section"], r["L"], r["x_max"], r["c"], r["estimator"], r["n"], r["value"], r["err"] if np.isfinite(r["err"]) else 0,
            r["chi2"], r["resid_slope"], r["dresid_slope"], r["free_slope"], r["dfree_slope"], r["pred_slope"]))

    # 3. exponent g
    if os.path.exists(os.path.join(D, "T2_pair_corr.csv")):
        PC = load("T2_pair_corr.csv")
        gout = []
        for L in Ls:
            for x in sorted({r["x"] for r in PC if r["L"] == L}):
                rr = [r for r in R if r["L"] == L and r["x"] == x][0]
                Rg = float(R_over_a(rr["rho_m"], C_GEO))
                Q = [r for r in PC if r["L"] == L and r["x"] == x]
                row = {"L": L, "x": x, "rho_m": rr["rho_m"], "R_over_a": Rg, "fs_ok": rr["fs_ok"], "eq_ok": rr["eq_ok"]}
                for key, sgn in (("C_pm", -1), ("C_same", 1)):
                    q = [r for r in Q if np.isfinite(r[key]) and r[key] > 0 and 2 <= r["r"] <= Rg and r["d" + key] > 0]
                    sl, dsl, chi, _, n = wfit(np.log([r["r"] for r in q]), np.log([r[key] for r in q]),
                                              np.array([r["d" + key] / r[key] for r in q]))
                    row[key + "_exponent"] = sgn * sl
                    row["d" + key + "_exponent"] = dsl
                    row[key + "_chi2"] = chi
                    row[key + "_n"] = n
                gout.append(row)
                print("g: L=%3d x=%+5.1f rho=%.4f R/a=%.1f  g(+-)=%.3f+-%.3f (n=%d chi2=%.1f)  g(same)=%.3f+-%.3f" % (
                    L, x, rr["rho_m"], Rg, row["C_pm_exponent"], row["dC_pm_exponent"], row["C_pm_n"], row["C_pm_chi2"],
                    row["C_same_exponent"], row["dC_same_exponent"]))
        with open(os.path.join(D, "T2_g_exponent.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(gout[0].keys())); w.writeheader(); w.writerows(gout)

    # 6. collapse
    col = []
    for x in sorted({r["x"] for r in R}):
        row = {"x": x}
        for L in Ls:
            q = [r for r in R if r["L"] == L and r["x"] == x]
            row[f"G_tail_L{L}"] = q[0]["G_tail"] if q else np.nan
            row[f"dG_tail_L{L}"] = q[0]["dG_tail"] if q else np.nan
            row[f"ok_L{L}"] = int(q[0]["eq_ok"] and q[0]["fs_ok"] and q[0]["len_ok"]) if q else 0
        for a, b in zip(Ls[:-1], Ls[1:]):
            row[f"z_{a}_{b}"] = (row[f"G_tail_L{a}"] - row[f"G_tail_L{b}"]) / np.hypot(row[f"dG_tail_L{a}"], row[f"dG_tail_L{b}"])
        col.append(row)
    with open(os.path.join(D, "T2_collapse.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(col[0].keys())); w.writeheader(); w.writerows(col)
    print("\ncollapse (z between sizes, tail):")
    for r in col:
        print("x=%+5.1f " % r["x"] + " ".join("%s=%+5.1f" % (k, v) for k, v in r.items() if k.startswith("z_"))
              + "  ok=" + "".join(str(r[f"ok_L{L}"]) for L in Ls))

    # ensemble G_scaling.csv (replaces the stage-3 single-run file)
    with open(os.path.join(D, "G_scaling.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "L", "p_dimer", "tau_int", "tau_fit", "dtau_int", "dtau_fit", "rho_m", "nrep", "ok", "source"])
        for r in sorted(R, key=lambda r: (r["L"], r["x"])):
            w.writerow([r["x"], int(r["L"]), r["p"], r["G_int"], r["G_tail"], r["dG_int"], r["dG_tail"], r["rho_m"], int(r["nrep"]),
                        int(r["eq_ok"] and r["fs_ok"] and r["len_ok"]), "stage-4 T2 (data/T2_G_scaling.csv); tau_fit = tau_tail"])


if __name__ == "__main__":
    main()
