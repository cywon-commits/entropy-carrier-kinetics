"""T4: entropy production of finite-rate ramps in the honeycomb scaling model.

Reads only data/T4_runs.csv, data/T4_plan.json and data/T4_zeta.csv.
(a) Sigma / Sigma_pred versus the ramp rate r = |dx|/tau_tot for the three series and the two protocols; the band
    marks +-10 %; arrows at 1/tau(x_end).
(b) Sigma versus tau_tot with the linear-response predictions (lines): constant rate (i) and constant thermodynamic
    speed (ii).
(c) friction zeta_v(x) = (4/9) Var(N_d)/N_v tau_int(x) (transfer matrix x T2) and the protocol (ii) x(t/tau_tot).
Writes figures/fig_T4_dissipation.{png,pdf}.
"""
import os, csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")


def main():
    P = json.load(open(os.path.join(D, "T4_plan.json")))
    R = [{k: (v if k in ("series", "protocol", "commit") else float(v)) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(D, "T4_runs.csv")))]
    Z = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(D, "T4_zeta.csv")))]
    col = {"sat": "C0", "plat": "C3", "pair": "C2"}
    lab = {"sat": "0 -> +6 (saturated side)", "plat": "0 -> -6 (plateau side)", "pair": "0 -> x_s = %.2f (same dS as plateau)" % P["series"]["pair"]["x_end"]}
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.4))
    a = ax[0]
    for s in ("sat", "plat", "pair"):
        for pr, mk, ls in (("i", "o", "-"), ("ii", "s", "--")):
            Q = sorted([r for r in R if r["series"] == s and r["protocol"] == pr and r["L"] == 128], key=lambda r: r["r_equiv"])
            if not Q:
                continue
            err = [np.sqrt(r["dSigma"] ** 2 + r["dbeta_dF_sys"] ** 2) / r["Sigma_pred"] for r in Q]
            a.errorbar([r["r_equiv"] for r in Q], [r["ratio"] for r in Q], err, fmt=mk + ls, ms=4, lw=0.9, color=col[s],
                       mfc="none" if pr == "ii" else None, capsize=2, label=f"{lab[s]}, ({pr})")
        a.axvline(1 / P["series"][s]["tau_end"], color=col[s], lw=0.6, ls=":")
    a.axhspan(0.9, 1.1, color="0.9"); a.axhline(1, color="k", lw=0.6)
    a.set_xscale("log"); a.set_xlabel(r"ramp rate $r = |\Delta x|/\tau_{tot}$ ($1/\tau_0$)"); a.set_ylabel(r"$\Sigma / \Sigma_{pred}$")
    a.set_ylim(0, 2); a.legend(fontsize=6); a.set_title("(a) entropy production / linear response", fontsize=10)
    a = ax[1]
    for s in ("sat", "plat", "pair"):
        sp = P["series"][s]
        tt = np.geomspace(20, 1e5, 50)
        a.plot(tt, 128 ** 2 * sp["dx"] * sp["int_zeta_v"] / tt, "-", color=col[s], lw=0.8)
        a.plot(tt, 128 ** 2 * sp["L_v"] ** 2 / tt, "--", color=col[s], lw=0.8)
        for pr, mk in (("i", "o"), ("ii", "s")):
            Q = sorted([r for r in R if r["series"] == s and r["protocol"] == pr and r["L"] == 128], key=lambda r: r["tau_tot"])
            a.errorbar([r["tau_tot"] for r in Q], [r["Sigma"] for r in Q], [r["dSigma"] for r in Q], fmt=mk, ms=4, color=col[s],
                       mfc="none" if pr == "ii" else None, capsize=2)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(r"$\tau_{tot}/\tau_0$"); a.set_ylabel(r"$\Sigma$ ($k_B$, L = 128)")
    a.set_title("(b) Sigma vs duration; lines: (i) solid, (ii) dashed", fontsize=10)
    a = ax[2]
    x = np.array([r["x"] for r in Z]); z = np.array([r["zeta_per_vertex"] for r in Z])
    a.plot(x, z, "k-", lw=1.2, label=r"$\zeta_v(x)$")
    a.set_yscale("log"); a.set_xlabel("x"); a.set_ylabel(r"friction per vertex $\zeta_v$")
    b = a.twinx()
    for s in ("sat", "plat", "pair"):
        lt = np.array(P["series"][s]["lambda_table"])
        b.plot(lt[:, 1], lt[:, 0] / P["series"][s]["L_v"], color=col[s], lw=1, label=f"(ii) t/tau_tot, {s}")
    b.set_ylabel(r"protocol (ii): $t/\tau_{tot}$ at which $x$ is reached")
    a.legend(loc="upper left", fontsize=7); b.legend(loc="upper right", fontsize=7)
    a.set_title("(c) friction and the constant-speed protocol", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", "fig_T4_dissipation." + ext), dpi=180)


if __name__ == "__main__":
    main()
