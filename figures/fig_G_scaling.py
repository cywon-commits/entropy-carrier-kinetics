"""Fig. 3 candidate: scaling function G(x) of the honeycomb scaling model (stage-4 T2).

Reads only data/T2_G_scaling.csv, data/T2_fits.csv, data/T2_pair_corr.csv, data/T2_g_exponent.csv.
(a) G(x) = tau_M/tau0 (tail fit) for L = 32, 64, 128 (data collapse), with the amplitude-only form
    A (rho/P_esc) exp(4|x|/3) (c = c_geo, A from the L = 128 fit) and slope guides e^{4|x|/3},
    e^{(22/21)|x|}.  Open symbols: points failing a check (fewer than 30 monomers, equilibration).
(b) G P_esc / rho / exp(4|x|/3) on the plateau side for c = c_geo, 1, 2 (flat if the form holds).
(c) rho^2 / P_esc / exp(-2|x|/3) (crossover form of the density; flat if it holds).
(d) C_{+-}(r) and C_{same}(r) at low density, with r^{-1/2} and r^{+1/2} guides.
(e) P6a: sigma_M / rho_m with sigma_M = chi_P / tau_P,int, and the slope guide exp(-2|x|/3).
(f) Polarisation relaxation time tau_P / tau0 and G.
Writes figures/fig_G_scaling.{png,pdf}.
"""
import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from pesc import P_esc, C_SET  # noqa: E402


def read(name):
    with open(os.path.join(ROOT, "data", name)) as f:
        return [{k: (float(v) if v not in ("",) and k not in ("commit", "section", "c", "estimator") else v)
                 for k, v in r.items()} for r in csv.DictReader(f)]


def main():
    R = read("T2_G_scaling.csv")
    F = read("T2_fits.csv")
    Ls = sorted({int(r["L"]) for r in R})
    col = {32: "C2", 64: "C1", 128: "C0"}
    mk = {32: "s", 64: "^", 128: "o"}
    good = lambda r: r["eq_ok"] and r["fs_ok"] and r["len_ok"]
    fig, ax = plt.subplots(2, 3, figsize=(14, 8.2))
    ax = ax.ravel()

    a = ax[0]
    for L in Ls:
        Q = sorted([r for r in R if r["L"] == L], key=lambda r: r["x"])
        for ok in (True, False):
            q = [r for r in Q if bool(good(r)) == ok]
            a.errorbar([r["x"] for r in q], [r["G_tail"] for r in q], [r["dG_tail"] for r in q], fmt=mk[L], ms=4,
                       color=col[L], mfc=None if ok else "none", capsize=2, ls="none",
                       label=f"L = {L}" if ok else None)
    fA = [r for r in F if r["section"] == "G_P6prime" and r["L"] == max(Ls) and r["x_max"] == -3 and r["c"] == "geo" and r["estimator"] == "tail"]
    Q = sorted([r for r in R if r["L"] == max(Ls) and r["x"] <= -3], key=lambda r: r["x"])
    if fA and Q:
        x = np.array([r["x"] for r in Q]); rho = np.array([r["rho_m"] for r in Q])
        a.plot(x, np.exp(fA[0]["value"]) * rho / P_esc(rho) * np.exp(4 * np.abs(x) / 3), "k-", lw=1,
               label=r"$A\,(\rho_m/P_{esc})\,e^{4|x|/3}$, $c_{geo}$")
    xx = np.linspace(-12, -6, 10)
    a.plot(xx, 2e4 * np.exp(4 / 3 * (np.abs(xx) - 12)), "k:", lw=1, label=r"slope $e^{4|x|/3}$")
    a.plot(xx, 2e4 * np.exp(22 / 21 * (np.abs(xx) - 12)) / 3, "k--", lw=0.8, label=r"slope $e^{(22/21)|x|}$")
    a.set_yscale("log"); a.set_xlabel("x = (H - H_c)/T"); a.set_ylabel(r"$G = \tau_M/\tau_0$ (tail fit)")
    a.legend(fontsize=7); a.set_title("(a) G(x), three sizes", fontsize=10)

    a = ax[1]
    for L in Ls:
        Q = sorted([r for r in R if r["L"] == L and r["x"] <= -3 and good(r)], key=lambda r: r["x"])
        if not Q:
            continue
        x = np.array([r["x"] for r in Q]); rho = np.array([r["rho_m"] for r in Q])
        G = np.array([r["G_tail"] for r in Q]); dG = np.array([r["dG_tail"] for r in Q])
        for cname, ls in (("geo", "-"), ("1", "--"), ("2", ":")):
            y = G * P_esc(rho, C_SET[cname]) / rho * np.exp(-4 * np.abs(x) / 3)
            a.errorbar(x, y, y * dG / G, fmt=mk[L] + ls, ms=3.5, color=col[L], capsize=2, lw=0.8,
                       label=f"L = {L}, c = {cname}" if L == max(Ls) or cname == "geo" else None)
    a.set_yscale("log"); a.set_xlabel("x"); a.set_ylabel(r"$G\,P_{esc}/\rho_m\;e^{-4|x|/3}$")
    a.legend(fontsize=6.5, ncol=2); a.set_title("(b) amplitude A of P6' (flat if the form holds)", fontsize=10)

    a = ax[2]
    for L in Ls:
        Q = sorted([r for r in R if r["L"] == L and r["x"] <= 0 and good(r)], key=lambda r: r["x"])
        x = np.array([r["x"] for r in Q]); rho = np.array([r["rho_m"] for r in Q])
        for cname, ls in (("geo", "-"), ("1", "--"), ("2", ":")):
            a.plot(x, rho ** 2 / P_esc(rho, C_SET[cname]) * np.exp(2 * np.abs(x) / 3), mk[L] + ls, ms=3.5, color=col[L], lw=0.8,
                   label=f"L = {L}, c = {cname}" if L == max(Ls) or cname == "geo" else None)
    a.axvline(-3, color="0.6", lw=0.6)
    a.set_yscale("log"); a.set_xlabel("x"); a.set_ylabel(r"$\rho_m^2/P_{esc}\;e^{2|x|/3}$")
    a.legend(fontsize=6.5, ncol=2); a.set_title("(c) density, crossover form (flat if it holds)", fontsize=10)

    a = ax[3]
    if os.path.exists(os.path.join(ROOT, "data", "T2_pair_corr.csv")):
        PC = read("T2_pair_corr.csv")
        cm = plt.get_cmap("plasma")
        xs = sorted({r["x"] for r in PC if r["L"] == max(Ls)})
        for i, x in enumerate(xs):
            q = [r for r in PC if r["L"] == max(Ls) and r["x"] == x and np.isfinite(r["C_pm"]) and r["r"] >= 1]
            a.plot([r["r"] for r in q], [r["C_pm"] for r in q], "o", ms=2.5, color=cm(i / max(1, len(xs) - 1)), label=f"+-, x = {x:g}")
            q = [r for r in PC if r["L"] == max(Ls) and r["x"] == x and np.isfinite(r["C_same"]) and r["r"] >= 1]
            a.plot([r["r"] for r in q], [r["C_same"] for r in q], "x", ms=2.5, color=cm(i / max(1, len(xs) - 1)))
        rr = np.linspace(1, 30, 50)
        a.plot(rr, 2.0 * rr ** -0.5, "k-", lw=1, label=r"$r^{-1/2}$")
        a.plot(rr, 0.45 * rr ** 0.5, "k--", lw=1, label=r"$r^{+1/2}$ (same sign, x)")
        a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.2, 5); a.set_xlim(0.9, 40)
        a.set_xlabel("r / a"); a.set_ylabel(r"pair correlation $C(r)$")
        a.legend(fontsize=6.5, ncol=2); a.set_title(f"(d) monomer pair correlation, L = {max(Ls)}", fontsize=10)

    a = ax[4]
    for L in Ls:
        Q = sorted([r for r in R if r["L"] == L and good(r) and r["x"] <= 0], key=lambda r: r["x"])
        x = np.array([r["x"] for r in Q]); rho = np.array([r["rho_m"] for r in Q])
        sg = np.array([r["sigma_M"] for r in Q]); dsg = np.array([r["dsigma_M"] for r in Q])
        a.errorbar(x, sg / rho, sg / rho * dsg / sg, fmt=mk[L], ms=3.5, color=col[L], capsize=2, label=f"L = {L}")
    xx = np.linspace(-12, -3, 10)
    Q = [r for r in R if r["L"] == max(Ls) and r["x"] == -5]
    if Q:
        y0 = Q[0]["sigma_M"] / Q[0]["rho_m"]
        a.plot(xx, y0 * np.exp(-2 / 3 * (np.abs(xx) - 5)), "k--", lw=1, label=r"P6a: $\propto e^{-2|x|/3}$")
    a.set_yscale("log"); a.set_xlabel("x"); a.set_ylabel(r"$\sigma_M/\rho_m$,  $\sigma_M = \chi_P/\tau_P$")
    a.legend(fontsize=7); a.set_title("(e) P6a: mobility per carrier", fontsize=10)

    a = ax[5]
    for L in Ls:
        Q = sorted([r for r in R if r["L"] == L and good(r)], key=lambda r: r["x"])
        a.plot([r["x"] for r in Q], [r["tauP_tail"] for r in Q], mk[L] + "-", ms=3.5, color=col[L], lw=0.8, label=rf"$\tau_P$, L = {L}")
        a.plot([r["x"] for r in Q], [r["G_tail"] for r in Q], mk[L] + ":", ms=3.5, color=col[L], mfc="none", lw=0.8, label=rf"$\tau_M$, L = {L}")
    a.set_yscale("log"); a.set_xlabel("x"); a.set_ylabel(r"$\tau/\tau_0$ (tail fit)")
    a.legend(fontsize=6.5); a.set_title("(f) polarisation vs magnetisation relaxation", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", "fig_G_scaling." + ext), dpi=180)


if __name__ == "__main__":
    main()
