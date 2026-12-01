"""Stage-4 T1 fits: Arrhenius slopes of ln tau_N, ln[tau_N / ln(1/rho_m)] and -ln rho_m versus 1/T,
separately for every (L, H) and for both relaxation-time estimators (tau_tail, tau_int).

Points used: eq_ok (two initial states agree within 3 sigma), fs_ok (mean monopole number >= 30),
len_ok (run >= 500 tau and discard >= 20 tau).  Weighted least squares with weights 1/sigma^2 from
the jackknife errors; the quoted slope error is the formal error scaled by max(1, sqrt(chi2/dof)).

Also:
  * T1(b): two-exponential decomposition of C_M for H <= 1.5: slope of ln tau_fast vs 1/T compared
    with 2H/3, and tau_slow / tau_N;
  * T1(c): position of the maximum of E_a(H) from a weighted parabola through the L = 16 slopes on
    2.25 <= H <= 3.5 (error by resampling the slopes within their errors).
Writes data/T1_Ea_fits.csv, data/T1_fastmode.csv, data/T1_Hmax.csv.
"""
import os, sys, csv
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from husimi import Ea_prediction  # noqa: E402

IN = os.path.join(ROOT, "data", "T1_pyrochlore_tau.csv")


def load():
    with open(IN) as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        d = {k: (float(v) if k != "commit" else v) for k, v in r.items()}
        out.append(d)
    return out


def wfit(x, y, s):
    """Weighted straight line; returns slope, scaled error, chi2/dof, intercept."""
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


def gap_pred(H):
    return 2.0 if H == 0 else 8.0 / 7.0 * (6.0 - H) / 3.0


def main():
    D = load()
    Ls = sorted({int(r["L"]) for r in D})
    Hs = sorted({r["H"] for r in D})
    fits = []
    for L in Ls:
        for H in Hs:
            R = [r for r in D if r["L"] == L and r["H"] == H]
            R.sort(key=lambda r: -r["T"])
            G = [r for r in R if r["eq_ok"] and r["fs_ok"] and r["len_ok"]]
            if not R:
                continue
            iT = np.array([1 / r["T"] for r in G])
            rho = np.array([r["rho_m"] for r in G]); drho = np.array([r["drho_m"] for r in G])
            row = {"L": L, "H": H, "Ea_pred": float(Ea_prediction(H)), "rho_gap_pred": gap_pred(H),
                   "n_all": len(R), "n_used": len(G),
                   "k_min": min((r["k_pred"] for r in G), default=np.nan), "k_max": max((r["k_pred"] for r in G), default=np.nan),
                   "fpin_min": min((r["fpin"] for r in G), default=np.nan)}
            for est in ("tail", "int"):
                tau = np.array([r["tauN_" + est] for r in G]); dtau = np.array([r["dtauN_" + est] for r in G])
                s = dtau / tau
                for name, y in (("raw", np.log(tau)), ("log", np.log(tau / np.log(1 / rho)))):
                    E, dE, chi, _, n = wfit(iT, y, s)
                    row[f"Ea_{name}_{est}"], row[f"dEa_{name}_{est}"], row[f"chi2_{name}_{est}"] = E, dE, chi
            E, dE, chi, _, n = wfit(iT, -np.log(rho), drho / rho)
            row["rho_gap"], row["drho_gap"], row["chi2_rho"] = E, dE, chi
            fits.append(row)
    keys = list(fits[0].keys())
    for k in [k for f in fits for k in f]:
        if k not in keys:
            keys.append(k)
    with open(os.path.join(ROOT, "data", "T1_Ea_fits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(fits)
    print("L   H     n  pred | raw(tail)        log(tail)        raw(int)         log(int)        | rho_gap (pred)")
    for r in fits:
        print("%2d %5.2f %2d %5.2f | %5.2f+-%4.2f(%+5.1fs) %5.2f+-%4.2f(%+5.1fs) %5.2f+-%4.2f %5.2f+-%4.2f | %5.2f+-%4.2f (%.2f)" % (
            r["L"], r["H"], r["n_used"], r["Ea_pred"],
            r["Ea_raw_tail"], r["dEa_raw_tail"], (r["Ea_raw_tail"] - r["Ea_pred"]) / r["dEa_raw_tail"],
            r["Ea_log_tail"], r["dEa_log_tail"], (r["Ea_log_tail"] - r["Ea_pred"]) / r["dEa_log_tail"],
            r["Ea_raw_int"], r["dEa_raw_int"], r["Ea_log_int"], r["dEa_log_int"],
            r["rho_gap"], r["drho_gap"], r["rho_gap_pred"]))

    # T1(b): fast mode of C_M at low field
    fm = []
    for L in Ls:
        for H in [h for h in Hs if 0 < h <= 1.5]:
            G = [r for r in D if r["L"] == L and r["H"] == H and r["eq_ok"] and r["len_ok"]]
            G = [r for r in G if np.isfinite(r["M2_tf"]) and np.isfinite(r["dM2_tf"]) and r["dM2_tf"] > 0]
            iT = np.array([1 / r["T"] for r in G])
            tf = np.array([r["M2_tf"] for r in G]); dtf = np.array([r["dM2_tf"] for r in G])
            E, dE, chi, b, n = wfit(iT, np.log(tf), dtf / tf)
            ratio = [r["M2_ts"] / r["tauN_tail"] for r in G if r["fs_ok"]]
            fm.append({"L": L, "H": H, "n": n, "slope_fast": E, "dslope_fast": dE, "chi2": chi, "pred_2H_3": 2 * H / 3,
                       "A_fast_mean": np.mean([r["M2_A"] for r in G]) if G else np.nan,
                       "ts_over_tauN_mean": np.mean(ratio) if ratio else np.nan,
                       "ts_over_tauN_sd": np.std(ratio) if ratio else np.nan, "n_fs": len(ratio)})
    if fm:
        with open(os.path.join(ROOT, "data", "T1_fastmode.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(fm[0].keys())); w.writeheader(); w.writerows(fm)
        print("\nfast mode of C_M: L H n slope(ln tau_f vs 1/T) pred 2H/3  A_fast  tau_s/tau_N")
        for r in fm:
            print("%2d %.2f %d %5.2f+-%4.2f  %.2f  %.2f  %.2f+-%.2f" % (r["L"], r["H"], r["n"], r["slope_fast"], r["dslope_fast"],
                  r["pred_2H_3"], r["A_fast_mean"], r["ts_over_tauN_mean"], r["ts_over_tauN_sd"]))

    # T1(c): position of the maximum
    out = []
    rng = np.random.default_rng(1)
    for L in Ls:
        for est in ("raw_tail", "log_tail"):
            F = [r for r in fits if r["L"] == L and 2.25 <= r["H"] <= 3.5 and np.isfinite(r["Ea_" + est])]
            if len(F) < 4:
                continue
            h = np.array([r["H"] for r in F]); e = np.array([r["Ea_" + est] for r in F]); de = np.array([r["dEa_" + est] for r in F])
            def hmax(e):
                c = np.polyfit(h, e, 2, w=1 / de)
                return -c[1] / (2 * c[0]) if c[0] < 0 else np.nan
            samp = np.array([hmax(e + de * rng.standard_normal(len(e))) for _ in range(2000)])
            ok = np.isfinite(samp)
            # the same parabola through the prediction on the same grid (the prediction is a cusp)
            hp = hmax(np.array([float(Ea_prediction(x)) for x in h]))
            # cusp fit: E = E0 + s1 (H - Hm) for H < Hm, E0 + s2 (H - Hm) for H > Hm
            def cusp(e):
                best = None
                for Hm in np.linspace(h.min() + 0.05, h.max() - 0.05, 241):
                    A = np.vstack([np.ones_like(h), np.minimum(h - Hm, 0), np.maximum(h - Hm, 0)]).T
                    W = 1 / de
                    c, *_ = np.linalg.lstsq(A * W[:, None], e * W, rcond=None)
                    r = np.sum(((A @ c - e) * W) ** 2)
                    if best is None or r < best[0]:
                        best = (r, Hm, c)
                return best[1], best[2]
            Hm, c = cusp(e)
            cs = np.array([cusp(e + de * rng.standard_normal(len(e)))[0] for _ in range(400)])
            out.append({"L": L, "estimator": est, "H_max_parabola": hmax(e), "dH_max_parabola": np.std(samp[ok]),
                        "parabola_of_prediction": hp, "H_max_cusp": Hm, "dH_max_cusp": np.std(cs),
                        "cusp_E0": c[0], "cusp_slope_left": c[1], "cusp_slope_right": c[2],
                        "H_argmax_grid": h[np.argmax(e)], "pred": 3.0, "pred_slope_left": 2 / 3 - 8 / 21,
                        "pred_slope_right": -(8 / 21 + 2 / 3)})
    if out:
        with open(os.path.join(ROOT, "data", "T1_Hmax.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(out[0].keys())); w.writeheader(); w.writerows(out)
        print("\nmaximum of E_a(H) on 2.25-3.5:")
        for r in out:
            print("L=%d %s parabola %.2f+-%.2f (same parabola on prediction %.2f) cusp %.2f+-%.2f slopes %.2f/%.2f (pred 0.29/-1.05)" % (
                r["L"], r["estimator"], r["H_max_parabola"], r["dH_max_parabola"], r["parabola_of_prediction"],
                r["H_max_cusp"], r["dH_max_cusp"], r["cusp_slope_left"], r["cusp_slope_right"]))


if __name__ == "__main__":
    main()
