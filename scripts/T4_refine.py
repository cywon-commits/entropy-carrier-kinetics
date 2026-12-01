"""T4 refinements after the T4 review.

1. tau_int including the tail (the friction zeta is the full integral of the correlation function):
   tau_full = tau_int(window W >= 6 tau_int) + C(W) tau_tail, for every T2 point (data/T2_corr_curves.csv,
   data/T2_G_scaling.csv).  Error: dG_int, C(W) dtau_tail and tau_tail sigma_C(W) in quadrature, with the Bartlett
   estimate sigma_C(W) = sqrt(2 tau_tail / (nrep t_meas)).  Writes data/T2_tau_full.csv.
2. beta dF by thermodynamic integration of the equilibrium Monte Carlo density (T2, L = 128):
   d(beta F)/dx = (2/3) <N_d>  ->  beta dF = N_v int_0^x_end (2/3) n_d dx,  n_d = (1 - rho_m)/2 per vertex
   (cubic spline through the MC points; statistical error propagated through the spline weights; interpolation
   bias estimated by applying the same spline quadrature to the transfer-matrix n_d at the same points and
   comparing with the exact transfer-matrix difference of f).  Also a hybrid: transfer matrix from 0 to -4
   (converged) plus MC integration from -4 to -6.
3. T4 re-evaluation (data/T4_runs.csv): Sigma with the transfer-matrix, MC-integration and hybrid beta dF;
   prediction with G_int (as fixed before the runs; verdicts unchanged) and the definition-consistent prediction with
   tau_full; Var(beta W)/(2 Sigma).  Writes data/T4_runs_refined.csv and prints a summary.
"""
import os, sys, csv, json
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "src"))
from corr import tau_int, tau_tail  # noqa: E402


def load(name):
    return [{k: (v if k in ("commit", "series", "protocol") else float(v)) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(D, name)))]


def tau_full_table():
    T2 = {(int(r["L"]), r["x"]): r for r in load("T2_G_scaling.csv")}
    C = {}
    for r in csv.DictReader(open(os.path.join(D, "T2_corr_curves.csv"))):
        if r["obs"] == "M":
            C.setdefault((int(r["L"]), float(r["x"])), []).append((float(r["t"]), float(r["C"])))
    rows = []
    for (L, x), pts in sorted(C.items()):
        a = np.array(sorted(pts)); t, c = a[:, 0], a[:, 1]
        r = T2[(L, x)]
        ti, tt = tau_int(t, c), tau_tail(t, c)
        I = np.concatenate([[0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(t))])
        k = np.nonzero((t >= 6 * I) & (t > 0))[0][0]
        W, cw = t[k], c[k]
        if not np.isfinite(tt):
            tt, cw_eff = 0.0, 0.0
        else:
            cw_eff = max(cw, 0.0)
        sC = np.sqrt(2 * max(tt, ti) / (r["nrep"] * r["t_meas"]))
        full = r["G_int"] + cw_eff * tt
        dfull = np.sqrt(r["dG_int"] ** 2 + (cw_eff * r["dG_tail"]) ** 2 + (tt * sC) ** 2)
        rows.append({"L": L, "x": x, "G_int": r["G_int"], "dG_int": r["dG_int"], "window": W, "C_W": cw, "sigma_C_W": sC,
                     "tau_tail": tt, "dtau_tail": r["dG_tail"], "tau_full": full, "dtau_full": dfull,
                     "tail_fraction": full / r["G_int"] - 1, "ok": int(r["eq_ok"] and r["fs_ok"] and r["len_ok"])})
    with open(os.path.join(D, "T2_tau_full.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows


def spline_integral_weights(xs, x_end):
    """weights w_i such that int_0^x_end spline(y)(x) dx = sum w_i y_i (natural spline is linear in the data)."""
    n = len(xs); W = np.zeros(n)
    for i in range(n):
        e = np.zeros(n); e[i] = 1.0
        W[i] = CubicSpline(xs, e).integrate(0.0, x_end)
    return W


def main():
    rows = tau_full_table()
    print("tau_full / G_int - 1 (L = 128):", ", ".join("x=%+g: %+.1f%%" % (r["x"], 100 * r["tail_fraction"]) for r in rows if r["L"] == 128 and r["x"] in (-6, -5, -4, -3, -2, 0, 2, 4, 6)))
    P = json.load(open(os.path.join(D, "T4_plan.json")))
    th = [r for r in load("exact_thermo.csv") if r["W"] == 18]
    th.sort(key=lambda r: r["x"])
    tx = np.array([r["x"] for r in th]); tn = np.array([r["n_d"] for r in th]); tf = np.array([r["f"] for r in th])
    MC = sorted([r for r in load("T2_G_scaling.csv") if r["L"] == 128], key=lambda r: r["x"])
    mx = np.array([r["x"] for r in MC]); mn = (1 - np.array([r["rho_m"] for r in MC])) / 2; dmn = np.array([r["drho_m"] for r in MC]) / 2
    Nv = 128 ** 2
    dF = {}
    for name, s in P["series"].items():
        xe = s["x_end"]
        sel = (mx >= min(0, xe) - 1e-9) & (mx <= max(0, xe) + 1e-9) if abs(xe - round(xe)) < 1e-9 else (mx >= min(0, xe) - 1.0) & (mx <= max(0, xe) + 1.0)
        xs, ys, es = mx[sel], mn[sel], dmn[sel]
        w = spline_integral_weights(xs, xe)
        ti = (2 / 3) * Nv * np.sum(w * ys); dti = (2 / 3) * Nv * np.sqrt(np.sum((w * es) ** 2))
        # interpolation bias: same quadrature on the transfer-matrix n_d at the same x versus the exact f difference
        tm_at = np.interp(xs, tx, tn)
        bias = (2 / 3) * Nv * np.sum(w * tm_at) - Nv * s["beta_dF_per_vertex"]
        tmv = Nv * s["beta_dF_per_vertex"]; dtm = Nv * s.get("dbeta_dF_per_vertex_sys", 0.0)
        entry = {"TM": (tmv, dtm), "MC_TI_raw": (ti, dti), "MC_TI": (ti - bias, np.hypot(dti, abs(bias) * 0.5)), "interp_bias": bias}
        if xe == -6.0:   # hybrid: TM to -4, MC from -4 to -6
            f4 = float(np.interp(-4.0, tx, tf)); f0 = float(np.interp(0.0, tx, tf))
            xs2 = mx[(mx >= -6 - 1e-9) & (mx <= -4 + 1e-9)]; ys2 = mn[(mx >= -6 - 1e-9) & (mx <= -4 + 1e-9)]; es2 = dmn[(mx >= -6 - 1e-9) & (mx <= -4 + 1e-9)]
            # quadrature from -4 to -6 with the MC points on [-6, -2] for the spline
            m3 = (mx >= -6 - 1e-9) & (mx <= -2 + 1e-9)
            xs3, ys3, es3 = mx[m3], mn[m3], dmn[m3]
            w3 = np.array([CubicSpline(xs3, np.eye(len(xs3))[i]).integrate(-4.0, -6.0) for i in range(len(xs3))])
            seg = (2 / 3) * Nv * np.sum(w3 * ys3); dseg = (2 / 3) * Nv * np.sqrt(np.sum((w3 * es3) ** 2))
            bias3 = (2 / 3) * Nv * np.sum(w3 * np.interp(xs3, tx, tn)) - (-Nv * (float(np.interp(-6.0, tx, tf)) - f4))
            hyb = -Nv * (f4 - f0) + seg - bias3
            entry["hybrid"] = (hyb, np.hypot(dseg, abs(bias3) * 0.5))
        dF[name] = entry
        print("beta dF %-4s: TM %.3f +- %.3f | MC TI raw %.3f +- %.3f (interp. bias %+.3f) -> %.3f | %s" % (
            name, tmv, dtm, ti, dti, bias, ti - bias, ("hybrid %.3f +- %.3f" % entry["hybrid"]) if "hybrid" in entry else ""))
    # definition-consistent friction with tau_full (L = 128)
    R128 = sorted([r for r in rows if r["L"] == 128 and r["ok"]], key=lambda r: r["x"])
    sx = np.array([r["x"] for r in R128])
    stf = CubicSpline(sx, np.log([r["tau_full"] for r in R128])); sde = CubicSpline(sx, [r["dtau_full"] / r["tau_full"] for r in R128])
    Z = load("T4_zeta.csv")
    zx = np.array([z["x"] for z in Z]); zv = np.array([z["var_nd_per_vertex"] for z in Z])
    pred_def = {}
    for name, s in P["series"].items():
        xx = np.linspace(0, s["x_end"], 4001); z = 4 / 9 * np.interp(xx, zx, zv) * np.exp(stf(xx)); ez = np.abs(sde(xx))
        dx = np.abs(np.diff(xx))
        Iz = np.sum(0.5 * (z[1:] + z[:-1]) * dx); dIz = np.sum(0.5 * (z[1:] * ez[1:] + z[:-1] * ez[:-1]) * dx)
        Lv = np.sum(0.5 * (np.sqrt(z[1:]) + np.sqrt(z[:-1])) * dx)
        pred_def[name] = (Iz, dIz, Lv)
        print("%-4s int zeta: G_int %.4f -> tau_full %.4f (+%.1f%%), L_v %.4f -> %.4f" % (name, s["int_zeta_v"], Iz, 100 * (Iz / s["int_zeta_v"] - 1), s["L_v"], Lv))
    out = []
    for r in load("T4_runs.csv"):
        name, Nl = r["series"], r["L"] ** 2
        e = dF[name]; Wm = r["betaW_mean"]; sem = r["betaW_sem"]
        Iz, dIz, Lv = pred_def[name]
        tt = r["tau_tot"]
        pdef = Nl * Iz * r["r_equiv"] if r["protocol"] == "i" else Nl * Lv ** 2 / tt
        dpdef = pdef * dIz / Iz
        row = {k: r[k] for k in ("series", "protocol", "r_equiv", "tau_tot", "L", "nrep", "betaW_var")}
        scale = Nl / Nv
        for lab in ("TM", "MC_TI", "hybrid"):
            if lab in e:
                S = Wm - e[lab][0] * scale; dS = np.hypot(sem, e[lab][1] * scale)
                row["Sigma_" + lab] = S; row["dSigma_" + lab] = dS
                row["fdt_" + lab] = r["betaW_var"] / (2 * S) if S > 0 else np.nan
        best = "hybrid" if "hybrid" in e else "TM"
        S, dS = row["Sigma_" + best], row["dSigma_" + best]
        row.update({"dF_used": best, "Sigma_pred_Gint": r["Sigma_pred"], "ratio_Gint": S / r["Sigma_pred"],
                    "dratio_Gint": S / r["Sigma_pred"] * np.hypot(dS / S, r["dSigma_pred"] / r["Sigma_pred"]),
                    "Sigma_pred_def": pdef, "dSigma_pred_def": dpdef, "ratio_def": S / pdef,
                    "dratio_def": S / pdef * np.hypot(dS / S, dpdef / pdef)})
        out.append(row)
    keys = []
    for o in out:
        keys += [k for k in o if k not in keys]
    with open(os.path.join(D, "T4_runs_refined.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(out)
    json.dump({k: {a: (list(b) if isinstance(b, tuple) else b) for a, b in v.items()} for k, v in dF.items()},
              open(os.path.join(D, "T4_dF.json"), "w"), indent=1)
    print("\nseries proto r      Sigma(TM)        Sigma(best dF)    ratio(G_int)     ratio(def)     Var/2Sigma(best)")
    for o in sorted(out, key=lambda o: ({"sat": 0, "plat": 1, "pair": 2}[o["series"]], o["protocol"], o["L"], o["r_equiv"])):
        if o["L"] != 128:
            continue
        b = o["dF_used"]
        print("%-4s %-2s %.0e %8.3f+-%6.3f %8.3f+-%6.3f  %.3f+-%.3f  %.3f+-%.3f  %.2f" % (
            o["series"], o["protocol"], o["r_equiv"], o["Sigma_TM"], o["dSigma_TM"], o["Sigma_" + b], o["dSigma_" + b],
            o["ratio_Gint"], o["dratio_Gint"], o["ratio_def"], o["dratio_def"], o["fdt_" + b]))
    for name in ("sat", "plat", "pair"):
        for pr in ("i", "ii"):
            q = [o for o in out if o["series"] == name and o["protocol"] == pr and o["L"] == 128 and o["r_equiv"] <= 1e-3]
            for lab in ("ratio_Gint", "ratio_def"):
                w_ = np.array([1 / o["d" + lab] ** 2 for o in q]); v = np.array([o[lab] for o in q])
                print("linear (r <= 1e-3) %-4s %-2s %-10s %.3f +- %.3f" % (name, pr, lab, (w_ * v).sum() / w_.sum(), w_.sum() ** -0.5), end="  ")
            b = q[0]["dF_used"]
            print(" Var/2Sigma mean %.2f" % np.mean([o["fdt_" + b] for o in q]))


if __name__ == "__main__":
    main()
