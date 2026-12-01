"""P7 (kinetic part): full-model tau_N(H, T) (T1, L = 16) overlaid on the honeycomb scaling function G(x)
(T2, L = 128) at x = (H - H_c)/T.  Reads only data/P7_tau_vs_G.csv and data/T2_G_scaling.csv.
(a) tau_N versus x, coloured by H, with G_tail(x); (b) ratio tau_N / G(x).
Writes figures/fig_P7_collapse.{png,pdf}."""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(name):
    return [{k: float(v) for k, v in r.items() if k != "commit"} for r in csv.DictReader(open(os.path.join(ROOT, "data", name)))]


def main():
    P = read("P7_tau_vs_G.csv")
    G = sorted([r for r in read("T2_G_scaling.csv") if r["L"] == 128 and r["x"] <= 0 and r["eq_ok"] and r["fs_ok"] and r["len_ok"]],
               key=lambda r: r["x"])
    Hs = sorted({r["H"] for r in P})
    cm = plt.get_cmap("plasma")
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 7.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a = ax[0]
    a.errorbar([r["x"] for r in G], [r["G_tail"] for r in G], [r["dG_tail"] for r in G], fmt="k-", lw=1.4, capsize=0,
               label=r"honeycomb $G(x)$, L = 128")
    for i, H in enumerate(Hs):
        q = [r for r in P if r["H"] == H]
        a.errorbar([r["x"] for r in q], [r["tauN_tail"] for r in q], [r["dtauN_tail"] for r in q], fmt="o", ms=4,
                   color=cm(i / max(1, len(Hs) - 1)), capsize=2, label=f"H = {H:g} J")
    a.set_yscale("log"); a.set_ylabel(r"$\tau_N/\tau_0$ (full model, L = 16)")
    a.legend(fontsize=7, ncol=2); a.set_title("P7: full-model relaxation versus the scaling function", fontsize=10)
    a = ax[1]
    for i, H in enumerate(Hs):
        q = [r for r in P if r["H"] == H]
        a.errorbar([r["x"] for r in q], [r["ratio"] for r in q], [r["dratio"] for r in q], fmt="o-", ms=4, lw=0.7,
                   color=cm(i / max(1, len(Hs) - 1)), capsize=2)
    a.axhline(1, color="k", lw=0.8); a.axhspan(0.9, 1.1, color="0.9")
    a.set_yscale("log"); a.set_ylim(0.01, 2); a.set_xlabel("x = (H - H_c)/T"); a.set_ylabel(r"$\tau_N / G(x)$")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", "fig_P7_collapse." + ext), dpi=180)


if __name__ == "__main__":
    main()
