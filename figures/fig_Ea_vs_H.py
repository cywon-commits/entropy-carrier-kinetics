"""Fig. 4 candidate: relaxation barrier E_a(H) of the full [111] spin-ice model (stage-4 T1).

Reads only data/T1_Ea_fits.csv and data/T1_pyrochlore_tau.csv.
(a) Arrhenius slopes of tau_N (tail estimator) for L = 8, 12, 16: raw and log-corrected, with
    the prediction P6, E_a = (8/7) Delta_m + min(2 Delta_m, 2H/3) (H = 0: 3D value 2J).
(b) Monopole-density gap (slope of -ln rho_m vs 1/T) with the prediction (8/7) Delta_m (P5).
(c) Arrhenius plot of tau_N for the L = 16 points used in the fits.
Writes figures/fig_Ea_vs_H.{png,pdf}.
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(name):
    with open(os.path.join(ROOT, "data", name)) as f:
        return [{k: (float(v) if k not in ("commit", "estimator") else v) for k, v in r.items()} for r in csv.DictReader(f)]


def main():
    F = read("T1_Ea_fits.csv")
    D = read("T1_pyrochlore_tau.csv")
    Hc = 6.0
    h = np.linspace(0, Hc, 601)
    Dm = (Hc - h) / 3
    Ep = 8 / 7 * Dm + np.minimum(2 * Dm, 2 * h / 3)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.9))
    mk = {8: "s", 12: "^", 16: "o"}
    off = {8: -0.04, 12: 0.0, 16: 0.04}
    a = ax[0]
    a.plot(h[1:], Ep[1:], "k-", lw=1.2, label="prediction P6")
    a.plot([0], [2.0], "k*", ms=9, label="3D value 2J (H = 0)")
    a.plot(h, 8 / 7 * Dm, "k:", lw=1, label=r"$(8/7)\Delta_m$")
    for L in (8, 12, 16):
        R = [r for r in F if r["L"] == L and np.isfinite(r["Ea_raw_tail"])]
        H = np.array([r["H"] for r in R]) + off[L]
        a.errorbar(H, [r["Ea_raw_tail"] for r in R], [r["dEa_raw_tail"] for r in R], fmt=mk[L], ms=4,
                   color="C0", alpha=0.4 + 0.2 * (L // 4 - 2), capsize=2, label=f"raw, L = {L}")
        a.errorbar(H, [r["Ea_log_tail"] for r in R], [r["dEa_log_tail"] for r in R], fmt=mk[L], ms=4, mfc="none",
                   color="C3", alpha=0.4 + 0.2 * (L // 4 - 2), capsize=2, label=f"log-corrected, L = {L}")
    a.set_xlabel("H / J"); a.set_ylabel(r"$E_a$ / J (slope of ln $\tau_N$ vs 1/T)")
    a.set_xlim(-0.2, 6); a.set_ylim(0, 4.0); a.legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    a.set_title("(a) relaxation barrier", fontsize=10)

    a = ax[1]
    a.plot(h[1:], 8 / 7 * Dm[1:], "k-", lw=1.2, label=r"prediction $(8/7)\Delta_m$")
    a.plot(h, Dm, "k--", lw=0.8, label=r"$\Delta_m$")
    a.plot([0], [2.0], "k*", ms=9)
    for L in (8, 12, 16):
        R = [r for r in F if r["L"] == L and np.isfinite(r["rho_gap"])]
        a.errorbar(np.array([r["H"] for r in R]) + off[L], [r["rho_gap"] for r in R], [r["drho_gap"] for r in R],
                   fmt=mk[L], ms=4, color="C2", alpha=0.4 + 0.2 * (L // 4 - 2), capsize=2, label=f"L = {L}")
    a.set_xlabel("H / J"); a.set_ylabel(r"slope of $-\ln\rho_m$ vs 1/T  (J)")
    a.set_xlim(-0.2, 6); a.set_ylim(0, 3.0); a.legend(fontsize=7)
    a.set_title("(b) monopole-density gap", fontsize=10)

    a = ax[2]
    cm = plt.get_cmap("viridis")
    Hs = sorted({r["H"] for r in D if r["H"] == int(r["H"]) or r["H"] in (0.5, 1.5)})
    Hs = [x for x in Hs if x in (0, 1, 2, 3, 4, 5)]
    for i, H in enumerate(Hs):
        R = [r for r in D if r["L"] == 16 and r["H"] == H and r["eq_ok"] and r["fs_ok"] and r["len_ok"]]
        R.sort(key=lambda r: r["T"])
        a.errorbar([1 / r["T"] for r in R], [r["tauN_tail"] for r in R], [r["dtauN_tail"] for r in R],
                   fmt="o-", ms=3, color=cm(i / max(1, len(Hs) - 1)), label=f"H = {H:g}")
    a.set_yscale("log"); a.set_xlabel("J / T"); a.set_ylabel(r"$\tau_N / \tau_0$ (tail fit)")
    a.legend(fontsize=7); a.set_title("(c) Arrhenius plot, L = 16", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", "fig_Ea_vs_H." + ext), dpi=200)


if __name__ == "__main__":
    main()
