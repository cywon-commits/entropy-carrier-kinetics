"""Stage-4 optional task: diffusion constant D(L) of a single mobile monomer in a dimer background (honeycomb),
the opposite monomer fixed at distance >= L/2 (bin/monomer_walk; composite rotation moves only, rate 1/2 each).

Fixed before the runs:
  * D from the short-time MSD: weighted least squares MSD(t) = 4 D t + c on t in [10, 100] tau0 (primary window,
    all L), and on [100, 1000] tau0 for L >= 128 (secondary); errors by bootstrap over runs (400 resamples).
  * drift by the entropic attraction (C_{+-} ~ r^-g, g = 1/2, force g/r toward the fixed monomer): over the window the
    drift displacement D g t / r is compared with the diffusive sqrt(4 D t); with r >= L/2 their squared ratio
    D g^2 t / (4 r^2) is reported at the end of each window (must be << 1).
  * predictions: (1) bound-pair hypothesis -> D independent of L;  (2) screening-cloud hypothesis -> D ~ L^(-2 kappa),
    kappa = 0.11 (D(256)/D(32) = 0.63).  Verdict from the slope of ln D vs ln L (0 vs -0.22).
Writes data/Dmonomer_msd.csv, data/Dmonomer_fits.csv, data/Dmonomer_params.json.
"""
import os, csv, json, subprocess, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin", "monomer_walk")
JOBS = {32: 4000, 64: 2000, 128: 1000, 256: 500}
TMAX, EQ, G = 1000.0, 5.0, 0.5
WINDOWS = {"primary": (10.0, 100.0), "secondary": (100.0, 1000.0)}


def run(L):
    seed = 9_000_000 + L
    t0 = time.time()
    p = subprocess.run([BIN, str(L), str(seed), str(JOBS[L]), str(TMAX), str(EQ)], capture_output=True, text=True, check=True)
    lines = p.stdout.splitlines()
    lag = np.array(lines[0].split()[1:], float)
    R = np.array([[float(v) for v in l.split()[1:]] for l in lines[1:] if l.startswith("run")])
    return L, seed, lag, R, p.stderr.strip(), time.time() - t0


def fitD(lag, sq, lo, hi):
    m = (lag >= lo) & (lag <= hi)
    msd = sq[:, m].mean(0)
    err = sq[:, m].std(0, ddof=1) / np.sqrt(len(sq))
    A = np.vstack([4 * lag[m], np.ones(m.sum())]).T
    w = 1 / err ** 2
    p = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * msd))
    return p[0]


def main():
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(run, sorted(JOBS, reverse=True)))
    rng = np.random.default_rng(5)
    msd_rows, fits = [], []
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    for L, seed, lag, R, err, sec in sorted(res):
        d0, dmin, xy = R[:, 0], R[:, 1], R[:, 2:]
        sq = xy[:, 0::2] ** 2 + xy[:, 1::2] ** 2
        for k, t in enumerate(lag):
            msd_rows.append([L, t, sq[:, k].mean(), sq[:, k].std(ddof=1) / np.sqrt(len(sq)), len(sq)])
        for wname, (lo, hi) in WINDOWS.items():
            if wname == "secondary" and L < 128:
                continue
            D = fitD(lag, sq, lo, hi)
            bs = [fitD(lag, sq[rng.integers(0, len(sq), len(sq))], lo, hi) for _ in range(400)]
            drift2 = D * G ** 2 * hi / (4 * d0.min() ** 2)
            i = np.argmin(abs(lag - hi)); j = np.argmin(abs(lag - lo))
            local_exp = np.log(sq[:, i].mean() / sq[:, j].mean()) / np.log(lag[i] / lag[j])
            fits.append({"L": L, "window": wname, "t_lo": lo, "t_hi": hi, "nrun": len(sq), "D": D, "dD": float(np.std(bs)),
                         "msd_exponent": local_exp, "d0_min": d0.min(), "d0_mean": d0.mean(), "dmin_min_over_runs": dmin.min(),
                         "drift_sq_ratio_at_t_hi": drift2, "seed": seed, "cpu_s": round(sec, 1), "diag": err, "commit": commit})
            print("L=%3d %-9s D=%.4f+-%.4f  MSD exponent %.3f  d0_min %.1f  drift^2/diff^2 %.1e  (%s)" % (
                L, wname, D, np.std(bs), local_exp, d0.min(), drift2, err))
    out = {}
    for wname in WINDOWS:
        F = [f for f in fits if f["window"] == wname]
        if len(F) >= 2:
            x = np.log([f["L"] for f in F]); y = np.log([f["D"] for f in F]); s = np.array([f["dD"] / f["D"] for f in F])
            w = 1 / s ** 2; A = np.vstack([x, np.ones_like(x)]).T
            cov = np.linalg.inv(A.T @ (A * w[:, None])); p = cov @ (A.T @ (w * y))
            chi = np.sum(w * (y - A @ p) ** 2) / max(1, len(x) - 2)
            ratio = F[-1]["D"] / F[0]["D"]
            out[wname] = {"slope": p[0], "dslope": float(np.sqrt(cov[0, 0]) * max(1, np.sqrt(chi))), "chi2": chi,
                          "D_ratio_largest_smallest": ratio, "L_range": [F[0]["L"], F[-1]["L"]],
                          "sigma_vs_0": p[0] / (np.sqrt(cov[0, 0]) * max(1, np.sqrt(chi))),
                          "sigma_vs_-0.22": (p[0] + 0.22) / (np.sqrt(cov[0, 0]) * max(1, np.sqrt(chi)))}
            print(wname, out[wname])
    D = os.path.join(ROOT, "data")
    with open(os.path.join(D, "Dmonomer_msd.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["L", "t", "msd", "dmsd", "nrun"]); w.writerows(msd_rows)
    with open(os.path.join(D, "Dmonomer_fits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(fits[0].keys())); w.writeheader(); w.writerows(fits)
    json.dump({"jobs": JOBS, "tmax": TMAX, "eq_sweeps": EQ, "windows": WINDOWS, "g": G, "commit": commit,
               "binary": "bin/monomer_walk L seed nrun tmax eq_sweeps", "L_slope": out},
              open(os.path.join(D, "Dmonomer_params.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
