"""Fig. 5 candidate: relaxation of the three carrier classes (stage-4 T3, with T1/T2 for [111] spin ice).

Reads only data/ (T1_pyrochlore_tau.csv, T2_G_scaling.csv, T3a_tiafm.csv, T3b_tiafm_field.csv,
T3c_square_ice.csv, T3_fits.csv).
(a) relaxation time versus (defect energy scale)/T:
    flux type with activated hopping  - [111] spin ice, full model H = 3J, L = 16: tau_N vs Delta_m/T;
                                        honeycomb scaling model, L = 128: G vs Delta_m/T = |x|/3;
    flux type with free hopping       - square ice, L = 256: tau_N vs Delta/T;
    neutral defects                   - TIAFM h = 6J + delta, L = 192: tau_M vs delta/T;
    height type                       - TIAFM h = 0, L = 96: tau_long and tau_loc,int vs J/T.
(b) mobility per carrier sigma_M/rho_m (P6a) for the two flux-type models, normalised at the smallest
    barrier: honeycomb (E_hop = 2 Delta_m) and square ice (E_hop = 0).
(c) height type: tau_long versus L at each T (slope z).
Writes figures/fig_classification.{png,pdf}.
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(name):
    p = os.path.join(ROOT, "data", name)
    if not os.path.exists(p):
        return []
    return [{k: (v if k in ("commit",) else float(v)) for k, v in r.items()} for r in csv.DictReader(open(p))]


def main():
    T1, T2 = read("T1_pyrochlore_tau.csv"), read("T2_G_scaling.csv")
    A, B, C = read("T3a_tiafm.csv"), read("T3b_tiafm_field.csv"), read("T3c_square_ice.csv")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    a = ax[0]
    P = sorted([r for r in T1 if r["L"] == 16 and r["H"] == 3 and r["eq_ok"] and r["fs_ok"] and r["len_ok"]], key=lambda r: r["T"])
    a.errorbar([1.0 / r["T"] for r in P], [r["tauN_tail"] for r in P], [r["dtauN_tail"] for r in P], fmt="o-", ms=4, color="C3",
               label=r"[111] spin ice, H = 3J ($\tau_N$ vs $\Delta_m/T$)")
    P = sorted([r for r in T2 if r["L"] == 128 and r["x"] <= -1 and r["eq_ok"] and r["fs_ok"] and r["len_ok"]], key=lambda r: -r["x"])
    a.errorbar([-r["x"] / 3 for r in P], [r["G_tail"] for r in P], [r["dG_tail"] for r in P], fmt="s-", ms=3.5, color="C1", mfc="none",
               label=r"honeycomb scaling model ($G$ vs $\Delta_m/T = |x|/3$)")
    P = sorted([r for r in C if r["L"] == 256 and r["eq_ok"] and r["fs_ok"] and r["len_ok"]], key=lambda r: r["Delta_over_T"])
    a.errorbar([r["Delta_over_T"] for r in P], [r["tauN_tail"] for r in P], [r["dtauN_tail"] for r in P], fmt="D-", ms=4, color="C0",
               label=r"square ice ($\tau_N$ vs $\Delta/T$)")
    P = sorted([r for r in B if r["L"] == 192 and r["eq_ok"] and r["len_ok"]], key=lambda r: r["delta_over_T"])
    a.errorbar([r["delta_over_T"] for r in P], [r["tauM_tail"] for r in P], [r["dtauM_tail"] for r in P], fmt="^-", ms=4, color="C2",
               label=r"TIAFM, h = 6J + $\delta$ ($\tau_M$ vs $\delta/T$)")
    Lmax = max([r["L"] for r in A], default=0)
    P = sorted([r for r in A if r["L"] == Lmax and r["eq_ok"] and r["len_ok"]], key=lambda r: -r["T"])
    if P:
        a.errorbar([1 / r["T"] for r in P], [r["taulong_tail"] for r in P], [r["dtaulong_tail"] for r in P], fmt="v-", ms=4, color="C4",
                   label=rf"TIAFM, h = 0, L = {Lmax:.0f} ($\tau_{{long}}$ vs $J/T$)")
        a.errorbar([1 / r["T"] for r in P], [r["tauloc_int"] for r in P], [r["dtauloc_int"] for r in P], fmt="v:", ms=4, color="C4", mfc="none",
                   label=r"TIAFM, h = 0 ($\tau_{loc}$, int)")
    a.set_yscale("log"); a.set_xlabel("defect energy scale / T"); a.set_ylabel(r"relaxation time $/\tau_0$")
    a.legend(fontsize=6.5, loc="upper left"); a.set_title("(a) three carrier classes", fontsize=10)

    a = ax[1]
    P = sorted([r for r in T2 if r["L"] == 128 and r["x"] <= -3 and r["eq_ok"] and r["fs_ok"] and r["len_ok"]], key=lambda r: -r["x"])
    if P:
        k = np.array([-r["x"] / 3 for r in P]); y = np.array([r["sigma_M"] / r["rho_m"] for r in P])
        a.plot(k, y / y[0], "s-", ms=4, color="C1", label=r"honeycomb (spin ice), vs $\Delta_m/T$")
        a.plot(k, np.exp(-2 * (k - k[0])), "k--", lw=0.8, label=r"$e^{-2\Delta_m/T}$ ($E_{hop} = 2\Delta_m$)")
    P = sorted([r for r in C if r["L"] == 256 and r["eq_ok"] and r["fs_ok"] and r["len_ok"]], key=lambda r: r["Delta_over_T"])
    if P:
        k = np.array([r["Delta_over_T"] for r in P]); y = np.array([r["sigma_M"] / r["rho_m"] for r in P])
        a.plot(k, y / y[0], "D-", ms=4, color="C0", label=r"square ice, vs $\Delta/T$")
        a.axhline(1, color="C0", lw=0.6, ls=":")
    a.set_yscale("log"); a.set_xlabel("defect energy scale / T"); a.set_ylabel(r"$(\sigma_M/\rho_m)$ / value at the smallest barrier")
    a.legend(fontsize=7); a.set_title("(b) P6a: mobility per carrier", fontsize=10)

    a = ax[2]
    cm = plt.get_cmap("viridis")
    Ts = sorted({r["T"] for r in A})
    for i, T in enumerate(Ts):
        P = sorted([r for r in A if r["T"] == T and r["eq_ok"] and r["len_ok"]], key=lambda r: r["L"])
        a.errorbar([r["L"] for r in P], [r["taulong_tail"] for r in P], [r["dtaulong_tail"] for r in P], fmt="o-", ms=4,
                   color=cm(i / max(1, len(Ts) - 1)), label=f"T = {T:g} J")
    if A:
        LL = np.array([20, 110]); a.plot(LL, 0.1 * LL ** 2, "k--", lw=0.8, label=r"$\propto L^2$")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("L"); a.set_ylabel(r"$\tau_{long}/\tau_0$ (smallest-k height mode)")
    a.legend(fontsize=7); a.set_title("(c) height type: no barrier, $\\tau \\propto L^z$", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", "fig_classification." + ext), dpi=180)


if __name__ == "__main__":
    main()
