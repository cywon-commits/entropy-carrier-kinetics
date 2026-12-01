"""Stage-4 T4 analysis: entropy production of finite-rate ramps versus the linear-response prediction.

Reads data/T4_runs.csv and data/T4_plan.json.  For every series (sat 0 -> +6, plat 0 -> -6, pair 0 -> x_s with the
same dS as plat) and protocol ((i) constant rate, (ii) constant thermodynamic speed):
  * ratio Sigma / Sigma_pred with the statistical error of Sigma, the systematic error of beta dF and the error of the
    prediction (from the G_int errors);
  * r*: the rate where Sigma/Sigma_pred first leaves [0.9, 1.1] coming from slow rates (log-linear interpolation
    between neighbouring rates), compared with 1/tau(x_end) and 1/max tau on the path;
  * fluctuation check Var(beta W) / (2 Sigma) (= 1 near equilibrium);
  * gain of (ii) over (i) at equal tau_tot, measured and predicted (dx int zeta / L^2);
  * equal-dS pair: L_v and Sigma_min of plat and pair.
Post-hoc diagnostic (not used for the verdicts): the self-consistent window of tau_int (W >= 6 tau_int) cuts the
slow tail of C_M; the prediction is also given with tau_int + C(W) tau_tail (exponential continuation of the tail,
from data/T2_corr_curves.csv, L = 128) in place of G_int.
r* (revised): the slowest rate from which on Sigma/Sigma_pred stays outside [0.9, 1.1] by more than 2 sigma at every
faster rate; the 0.9/1.1 crossing is interpolated log-linearly from the neighbouring slower rate.
Writes data/T4_summary.csv and data/T4_runs_annotated.csv.
"""
import os, sys, csv, json
import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from corr import tau_int, tau_tail  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")


def tail_corrected_tau():
    C = {}
    for r in csv.DictReader(open(os.path.join(D, "T2_corr_curves.csv"))):
        if r["L"] == "128" and r["obs"] == "M":
            C.setdefault(float(r["x"]), []).append((float(r["t"]), float(r["C"])))
    xs, fac = [], []
    for x in sorted(C):
        a = np.array(sorted(C[x])); t, c = a[:, 0], a[:, 1]
        ti, tt = tau_int(t, c), tau_tail(t, c)
        I = np.concatenate([[0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(t))])
        k = np.nonzero((t >= 6 * I) & (t > 0))[0][0]
        xs.append(x); fac.append((ti + max(c[k], 0) * tt) / ti if np.isfinite(tt) else 1.0)
    return CubicSpline(xs, fac)


def pred_tailcorr(P, s, pr, r, fcs):
    sp = P["series"][s]
    Z = [{k: float(v) for k, v in z.items()} for z in csv.DictReader(open(os.path.join(D, "T4_zeta.csv")))]
    zx = np.array([z["x"] for z in Z]); zz = np.array([z["zeta_per_vertex"] for z in Z])
    xx = np.linspace(0, sp["x_end"], 4001); z = np.interp(xx, zx, zz) * fcs(xx)
    dx = np.abs(np.diff(xx))
    Iz = np.sum(0.5 * (z[1:] + z[:-1]) * dx); Lv = np.sum(0.5 * (np.sqrt(z[1:]) + np.sqrt(z[:-1])) * dx)
    return 128 ** 2 * (Iz * r if pr == "i" else Lv ** 2 * r / sp["dx"])


def main():
    P = json.load(open(os.path.join(D, "T4_plan.json")))
    fcs = tail_corrected_tau()
    R = [{k: (v if k in ("series", "protocol", "commit") else float(v)) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(D, "T4_runs.csv")))]
    summ = []
    print("series proto  L   r      tau_tot   Sigma +- stat (sys)        pred +- err      ratio +- err   Var/2Sigma")
    for s in ("sat", "plat", "pair"):
        for pr in ("i", "ii"):
            Q = sorted([r for r in R if r["series"] == s and r["protocol"] == pr and r["L"] == 128], key=lambda r: r["r_equiv"])
            for r in Q:
                tot = np.sqrt(r["dSigma"] ** 2 + r["dbeta_dF_sys"] ** 2 + r["dSigma_pred"] ** 2 * (r["Sigma"] / r["Sigma_pred"]) ** 2)
                r["dratio_tot"] = tot / r["Sigma_pred"]
                r["fdt"] = r["betaW_var"] / (2 * r["Sigma"]) if r["Sigma"] > 0 else np.nan
                r["Sigma_pred_tailcorr"] = pred_tailcorr(P, s, pr, r["r_equiv"], fcs)
                r["ratio_tailcorr"] = r["Sigma"] / r["Sigma_pred_tailcorr"]
                print("%-5s %-3s %4d %.0e %9.1f %10.3f +- %6.3f (%5.3f) %10.3f +- %6.3f %6.3f +- %5.3f   %5.2f" % (
                    s, pr, r["L"], r["r_equiv"], r["tau_tot"], r["Sigma"], r["dSigma"], r["dbeta_dF_sys"], r["Sigma_pred"], r["dSigma_pred"],
                    r["ratio"], r["dratio_tot"], r["fdt"]))
            # r*: slowest rate from which on the ratio stays outside [0.9, 1.1] by more than 2 sigma
            out_ = [abs(r["ratio"] - 1) > 0.1 and abs(r["ratio"] - 1) > 2 * r["dratio_tot"] for r in Q]
            rstar = np.nan
            for k in range(len(Q)):
                if all(out_[k:]) and k > 0:
                    lo, hi = Q[k - 1], Q[k]
                    target = 1.1 if hi["ratio"] > 1 else 0.9
                    t = (target - lo["ratio"]) / (hi["ratio"] - lo["ratio"])
                    t = min(max(t, 0.0), 1.0)
                    rstar = float(np.exp(np.log(lo["r_equiv"]) + t * (np.log(hi["r_equiv"]) - np.log(lo["r_equiv"]))))
                    break
            sp = P["series"][s]
            summ.append({"series": s, "protocol": pr, "x_end": sp["x_end"], "dS_per_vertex": sp["dS_per_vertex"], "L_v": sp["L_v"],
                         "int_zeta_v": sp["int_zeta_v"], "tau_end": sp["tau_end"], "r_star": rstar,
                         "r_star_tau_end": rstar * sp["tau_end"] if np.isfinite(rstar) else np.nan,
                         "linear_ratio_mean": float(np.average([r["ratio"] for r in Q if r["r_equiv"] <= 1e-3],
                                                               weights=[1 / r["dratio_tot"] ** 2 for r in Q if r["r_equiv"] <= 1e-3])) if Q else np.nan,
                         "linear_ratio_err": float(1 / np.sqrt(sum(1 / r["dratio_tot"] ** 2 for r in Q if r["r_equiv"] <= 1e-3))) if Q else np.nan,
                         "fdt_mean_linear": float(np.mean([r["fdt"] for r in Q if r["r_equiv"] <= 1e-3])) if Q else np.nan,
                         "linear_ratio_tailcorr_mean": float(np.average([r["ratio_tailcorr"] for r in Q if r["r_equiv"] <= 1e-3],
                                                                        weights=[1 / r["dratio_tot"] ** 2 for r in Q if r["r_equiv"] <= 1e-3])) if Q else np.nan,
                         "max_rate_tested": max(r["r_equiv"] for r in Q)})
    # gain of (ii) over (i)
    print("\ngain Sigma_i / Sigma_ii at equal tau_tot (measured / predicted dx int zeta / L^2):")
    for s in ("sat", "plat", "pair"):
        sp = P["series"][s]
        pred = sp["dx"] * sp["int_zeta_v"] / sp["L_v"] ** 2
        for r in sorted({r["r_equiv"] for r in R if r["series"] == s}):
            a = [x for x in R if x["series"] == s and x["protocol"] == "i" and x["r_equiv"] == r and x["L"] == 128]
            b = [x for x in R if x["series"] == s and x["protocol"] == "ii" and x["r_equiv"] == r and x["L"] == 128]
            if a and b:
                g = a[0]["Sigma"] / b[0]["Sigma"]; dg = g * np.hypot(a[0]["dSigma"] / a[0]["Sigma"], b[0]["dSigma"] / b[0]["Sigma"])
                print("  %-5s r=%.0e  %.3f +- %.3f  (pred %.3f)" % (s, r, g, dg, pred))
                for x in summ:
                    if x["series"] == s and x["protocol"] == "ii":
                        x.setdefault("gains", []).append((r, g, dg))
        for x in summ:
            if x["series"] == s:
                x["gain_pred"] = pred
    print("\nequal-dS pair: plat L_v = %.4f, pair L_v = %.4f; Sigma_min ratio plat/pair = %.2f" % (
        P["series"]["plat"]["L_v"], P["series"]["pair"]["L_v"], (P["series"]["plat"]["L_v"] / P["series"]["pair"]["L_v"]) ** 2))
    print("\nsize check (protocol i, Sigma per vertex):")
    for s in ("sat", "plat"):
        for rr in (1e-3, 1e-2, 1e-1):
            q = {int(x["L"]): x for x in R if x["series"] == s and x["protocol"] == "i" and x["r_equiv"] == rr}
            if 64 in q and 128 in q:
                print("  %-4s r=%.0e  L=64 %.3e +- %.1e   L=128 %.3e +- %.1e" % (s, rr, q[64]["Sigma_per_vertex"], q[64]["dSigma_per_vertex"],
                                                                         q[128]["Sigma_per_vertex"], q[128]["dSigma_per_vertex"]))
    ann = [r for r in R if "ratio_tailcorr" in r]
    with open(os.path.join(D, "T4_runs_annotated.csv"), "w", newline="") as f:
        keys = list(ann[0].keys()); w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(ann)
    with open(os.path.join(D, "T4_summary.csv"), "w", newline="") as f:
        keys = [k for k in summ[0].keys() if k != "gains"] + ["gains"]
        w = csv.DictWriter(f, keys); w.writeheader()
        for x in summ:
            x = dict(x); x["gains"] = ";".join("%.0e:%.3f+-%.3f" % g for g in x.get("gains", [])); w.writerow(x)
    for x in summ:
        print({k: v for k, v in x.items() if k != "gains"})


if __name__ == "__main__":
    main()
