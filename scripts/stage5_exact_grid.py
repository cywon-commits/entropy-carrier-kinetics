"""Stage-5 D3: exact thermodynamics of the honeycomb monomer-dimer (scaling) model on a fine grid.

Transfer matrix of src/tm_monomer_dimer.py (same operator), leading eigenvalue by power iteration with a warm start
(converged to 1e-15 relative in the eigenvalue; checked against the ARPACK values of data/exact_thermo.csv), and the
same five-point stencil in ln zeta (h = 0.02) as tm_monomer_dimer.thermo.

Grid: x in [-12, 12], step 0.1.  W = 14, 16, 18 on the whole grid; W = 20 on the nodes x = -12, -11.5, ..., -5.5
(deep plateau, step 0.5).  Reduced from W = 20 on every x < -5 because of cost (about 12 core-hours for W = 20 on
the 0.1 grid); on the 0.1 grid below x = -5 the W = 20 values are W = 18 plus the W = 20 - W = 18 correction
interpolated (cubic) between the nodes.

Writes data/stage5_tm_raw.csv (every W and x evaluated) and figures/data/fig2_exact_thermo.csv.
"""
import os, sys, csv, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from tm_monomer_dimer import _row  # noqa: E402

H = 0.02
XS = np.round(np.arange(-12, 12.0001, 0.1), 10)
NODES20 = np.round(np.arange(-12, -5.4999, 0.5), 10)


def lead(W, zeta, v):
    lp = 0.0
    for it in range(5000):
        u = _row(_row(v, W, 0, zeta), W, 1, zeta)
        n = np.linalg.norm(u); lam = n / np.linalg.norm(v); v = u / n
        if abs(lam - lp) < 1e-15 * lam:
            return lam, v, it
        lp = lam
    raise RuntimeError("power iteration did not converge")


def chunk(job):
    W, xs = job
    v = np.ones(1 << W)
    out = []
    t0 = time.time()
    for x in xs:
        lz = -2.0 * x / 3.0
        fs = []
        for k in (-2, -1, 0, 1, 2):
            lam, v, it = lead(W, np.exp(lz + k * H), v)
            fs.append(np.log(lam) / (2 * W))
        f = fs[2]
        d1 = (fs[0] - 8 * fs[1] + 8 * fs[3] - fs[4]) / (12 * H)
        d2 = (-fs[0] + 16 * fs[1] - 30 * fs[2] + 16 * fs[3] - fs[4]) / (12 * H * H)
        out.append((W, float(x), f, d1, d2, f + (2.0 * x / 3.0) * d1))
    return out, time.time() - t0


def main(workers=4):
    jobs = []
    for W in (14, 16, 18):
        for c in np.array_split(XS, {14: 2, 16: 4, 18: 12}[W]):
            jobs.append((W, list(c)))
    for c in np.array_split(NODES20, 6):
        jobs.append((20, list(c)))
    jobs.sort(key=lambda j: -(4 ** (j[0] - 14)) * len(j[1]))
    t0 = time.time()
    res, cpu = [], 0.0
    with ProcessPoolExecutor(workers) as ex:
        for out, sec in ex.map(chunk, jobs):
            res += out; cpu += sec
    res.sort()
    with open(os.path.join(ROOT, "data", "stage5_tm_raw.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["W", "x", "f_per_vertex", "n_d", "var_nd_per_vertex", "S_per_vertex"]); w.writerows(res)
    print("wall %.0f s, cpu %.0f s" % (time.time() - t0, cpu))
    build()


def build():
    from scipy.interpolate import CubicSpline
    raw = list(csv.DictReader(open(os.path.join(ROOT, "data", "stage5_tm_raw.csv"))))
    tab = {}
    for r in raw:
        tab[(int(r["W"]), round(float(r["x"]), 6))] = np.array([float(r[k]) for k in ("f_per_vertex", "n_d", "var_nd_per_vertex", "S_per_vertex")])
    # W = 20 - W = 18 correction on the nodes, interpolated
    nod = [x for x in NODES20 if (20, round(x, 6)) in tab]
    corr = np.array([tab[(20, round(x, 6))] - tab[(18, round(x, 6))] for x in nod])
    spread_nodes = np.array([np.max(np.abs(np.array([tab[(W, round(x, 6))] for W in (16, 18, 20)]) - tab[(20, round(x, 6))]), axis=0) for x in nod])
    cs = [CubicSpline(nod, corr[:, k]) for k in range(4)]
    ce = [CubicSpline(nod, np.log(spread_nodes[:, k] + 1e-300)) for k in range(4)]
    rows = []
    for x in XS:
        xk = round(float(x), 6)
        v18 = tab[(18, xk)]
        if x < -5 + 1e-9:
            if (20, xk) in tab:
                val = tab[(20, xk)]; wu = "20"
                err = np.max(np.abs(np.array([tab[(W, xk)] for W in (16, 18, 20)]) - val), axis=0)
            else:
                val = v18 + np.array([c(x) for c in cs]); wu = "18+interp(20-18)"
                err_n = np.exp([c(x) for c in ce])
                err = np.maximum(err_n, np.max(np.abs(np.array([tab[(W, xk)] for W in (16, 18)]) - val), axis=0))
        else:
            val = v18; wu = "18"
            err = np.max(np.abs(np.array([tab[(W, xk)] for W in (14, 16, 18)]) - val), axis=0)
        f, nd, var, S = val
        rows.append([float(x), S, 1 - 2 * nd, nd, var, f, wu, err[3], 2 * err[1]])
    os.makedirs(os.path.join(ROOT, "figures", "data"), exist_ok=True)
    with open(os.path.join(ROOT, "figures", "data", "fig2_exact_thermo.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "S_per_vertex", "rho_m", "n_d", "var_nd_per_vertex", "f_per_vertex", "W_used", "err_S", "err_rho"])
        for r in rows:
            w.writerow(["%.1f" % (r[0] + 0.0) if abs(r[0]) > 1e-9 else "0.0"] + ["%.10g" % v for v in r[1:6]] + [r[6], "%.3e" % r[7], "%.3e" % r[8]])
    print("fig2_exact_thermo.csv:", len(rows), "rows")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build()
    else:
        main()
