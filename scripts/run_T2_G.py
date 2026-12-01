"""Stage-4 task T2: scaling function G(x) = tau_M/tau0 of the honeycomb scaling model (P3, P4, P6').

Continuous-time Glauber dynamics (bin/honeycomb_md_nfold), L = 32, 64, 128,
x in [-12, 12] with step 1 (step 0.5 for |x| <= 2).  Per (L, x):
  * nrep replicas, half from the columnar state (init 0), half from the empty state (init 1);
  * discard 20 tau_est, measure 520 tau_est; rerun with 1.2 x measured tau if the measured
    max(tau_int, tau_tail) of C_M or of C_P (polarisation) exceeds tau_est (at most 4 passes);
  * C_M (dimer number = magnetisation = monomer number), the cumulative polarisation P
    (Var(P), C_P, tau_P, mean square displacement) and, for x <= -6 and L >= 64, the monomer pair
    correlation C_{+-}(r), C_{++}(r) from npair snapshots per replica.
Mobility: P = sum of dimer bond vectors is a state function, so <|dP(t)|^2> saturates at 2 Var(P)
and lim <|dP|^2>/(4 N_v t) = 0 on a torus.  The script reports the Maxwell-relaxation mobility
sigma_M = chi_P / tau_P,int with chi_P = Var(P)/N_v (review of T2; = 2x the earlier sigma_GK, which
was the initial slope of <|dP|^2>/(4 N_v t) for an Ornstein-Uhlenbeck polarisation).

usage: python3 scripts/run_T2_G.py [--L 128 64 32] [--nrep 8] [--workers 4] [--dry-run]
Writes data/T2_G_scaling.csv, data/T2_corr_curves.csv, data/T2_P_msd.csv, data/T2_pair_corr.csv,
data/T2_params.json (appends per point; a rerun resumes).
"""
import os, sys, csv, json, time, argparse, subprocess, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from corr import run_binary, combine, jackknife, tau_int, tau_tail, mean_err  # noqa: E402

BIN = os.path.join(ROOT, "bin", "honeycomb_md_nfold")
D = os.path.join(ROOT, "data")
OUT, CURVES, MSD, PAIR, PARAMS = (os.path.join(D, f) for f in
                                  ("T2_G_scaling.csv", "T2_corr_curves.csv", "T2_P_msd.csv", "T2_pair_corr.csv", "T2_params.json"))
XS = list(range(-12, -2)) + [v / 2 for v in range(-4, 5)] + list(range(3, 13))
NMIN, NPASS, NPAIR = 30, 4, 400
COLS = ["L", "x", "nrep", "seed0", "passes", "tau_est", "t_eq", "t_meas", "dt",
        "p", "dp", "rho_m", "drho_m", "nmono", "G_int", "dG_int", "G_tail", "dG_tail",
        "tauP_int", "dtauP_int", "tauP_tail", "dtauP_tail", "varP_per_Nv", "dvarP_per_Nv", "sigma_M", "dsigma_M",
        "z_eq_p", "eq_ok", "fs_ok", "len_ok", "events", "cpu_s", "commit"]


def tau_guess(x):
    return max(2.0, 0.08 * np.exp(1.1 * abs(x))) if x < 0 else 2.0


def git_hash():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def seed_of(L, x, rep, ps):
    return (L * 1000003 + int(round((x + 20) * 100)) * 10007 + ps * 17) * 64 + rep


def cov(tables):
    nlag = min(len(t) for t in tables)
    n, sxy, sx, sy = sum(t[:nlag, 1:] for t in tables).T
    return tables[0][:nlag, 0], sxy / n - (sx / n) * (sy / n)


def pol(tx, ty, Nv):
    """chi_P = Var(P)/N_v, tau_P (int, tail) and sigma_M = chi_P/tau_P,int from the PX, PY multi-tau tables."""
    t, cx = cov(tx); _, cy = cov(ty)
    c = cx + cy
    C = c / c[0]
    ti, tt = tau_int(t, C), tau_tail(t, C)
    return np.array([c[0] / Nv, ti, tt, c[0] / (Nv * ti)])


def run_point(L, x, nrep, commit):
    Nv = L * L
    tau_est = tau_guess(x)
    cpu, events = 0.0, 0
    npair = NPAIR if (x <= -6 and L >= 64) else 0
    for ps in range(1, NPASS + 1):
        teq, tmeas = 20 * tau_est, 520 * tau_est
        dt = tau_est / 200
        t0 = time.time()
        res = [run_binary([BIN, x, L, teq, tmeas, dt, seed_of(L, x, r, ps), r % 2, tmeas / 20000, npair]) for r in range(nrep)]
        cpu += time.time() - t0
        events += int(sum(s["events"] for s, _ in res))
        tm = [tb["M"] for _, tb in res]
        Gi, Gt = jackknife(tm, tau_int), jackknife(tm, tau_tail)
        pfull = pol([tb["PX"] for _, tb in res], [tb["PY"] for _, tb in res], Nv)
        meas = [v for v in (Gi[0][0], Gt[0][0], pfull[1], pfull[2]) if np.isfinite(v)]
        tau_max = max(meas) if meas else np.inf
        len_ok = tau_max <= tau_est
        if len_ok or ps == NPASS:
            break
        tau_est = 1.2 * tau_max if np.isfinite(tau_max) else 4 * tau_est
    p = np.array([s["p"] for s, _ in res]); rho = np.array([s["rho"] for s, _ in res])
    (pm, dpm), (rm, drm) = mean_err(p), mean_err(rho)
    (ma, ea), (mb, eb) = mean_err(p[0::2]), mean_err(p[1::2])
    z = abs(ma - mb) / np.sqrt(ea ** 2 + eb ** 2) if ea + eb > 0 else 0.0
    # polarisation, jackknife over replicas
    tx = [tb["PX"] for _, tb in res]; ty = [tb["PY"] for _, tb in res]
    full = pol(tx, ty, Nv)
    loo = np.array([pol(tx[:i] + tx[i + 1:], ty[:i] + ty[i + 1:], Nv) for i in range(nrep)])
    perr = np.sqrt((nrep - 1) / nrep * np.sum((loo - loo.mean(0)) ** 2, axis=0))
    row = [L, x, nrep, seed_of(L, x, 0, ps), ps, tau_est, teq, tmeas, dt, pm, dpm, rm, drm, rm * Nv,
           Gi[0][0], Gi[1][0], Gt[0][0], Gt[1][0], full[1], perr[1], full[2], perr[2], full[0], perr[0], full[3], perr[3],
           z, int(z < 3), int(rm * Nv >= NMIN), int(len_ok), events, round(cpu, 1), commit]
    curves = []
    t, C = combine(tm); curves += [[L, x, "M", a, b] for a, b in zip(t, C)]
    t, c = cov(tx); _, c2 = cov(ty); cp = (c + c2) / (c + c2)[0]; curves += [[L, x, "P", a, b] for a, b in zip(t, cp)]
    msd = []
    P = [tb["P"] for _, tb in res]
    k = min(len(a) for a in P)
    arr = np.array([a[:k, 1] for a in P])
    for i in range(k):
        m, e = mean_err(arr[:, i]); msd.append([L, x, P[0][i, 0], m, e])
    pair = []
    if npair:
        pcn = np.array([tb["PCN"][0] for _, tb in res])        # nsnap, sum_npm, sum_nsame, NA, NB
        pc = [tb["PC"] for _, tb in res]
        k = min(len(a) for a in pc)
        r = pc[0][:k, 0]; refab, refaa = pc[0][:k, 3], pc[0][:k, 4]
        NA, NB = pcn[0, 3], pcn[0, 4]
        def cfun(idx):
            cpm = sum(pc[i][:k, 1] for i in idx); cs = sum(pc[i][:k, 2] for i in idx)
            npm = pcn[idx, 1].sum(); ns = pcn[idx, 2].sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                return cpm / npm * NB / refab, cs / ns * (NA - 1) / refaa
        idx = np.arange(nrep)
        Cpm, Cs = cfun(idx)
        lp = np.array([cfun(np.delete(idx, i))[0] for i in range(nrep)])
        ls = np.array([cfun(np.delete(idx, i))[1] for i in range(nrep)])
        dpm_ = np.sqrt((nrep - 1) / nrep * np.sum((lp - lp.mean(0)) ** 2, axis=0))
        ds_ = np.sqrt((nrep - 1) / nrep * np.sum((ls - ls.mean(0)) ** 2, axis=0))
        for i in range(k):
            pair.append([L, x, r[i], Cpm[i], dpm_[i], Cs[i], ds_[i], refab[i], refaa[i]])
    return row, curves, msd, pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, nargs="+", default=[128, 64, 32])
    ap.add_argument("--x", type=float, nargs="+", default=XS)
    ap.add_argument("--nrep", type=int, default=8)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    commit = git_hash()
    jobs = [(L, x) for L in a.L for x in a.x]
    if a.dry_run:
        print(len(jobs), "points; x =", a.x)
        return
    heads = {OUT: COLS, CURVES: ["L", "x", "obs", "t", "C"], MSD: ["L", "x", "lag", "msd", "dmsd"],
             PAIR: ["L", "x", "r", "C_pm", "dC_pm", "C_same", "dC_same", "ref_AB", "ref_AA"]}
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = {(int(r["L"]), float(r["x"])) for r in csv.DictReader(f)}
    else:
        for fn, h in heads.items():
            with open(fn, "w", newline="") as f:
                csv.writer(f).writerow(h)
    with open(PARAMS, "w") as f:
        json.dump({"task": "T2", "binary": "bin/honeycomb_md_nfold x L t_eq t_meas dt seed init dts npair",
                   "commit": commit, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "L": a.L, "x": a.x, "nrep": a.nrep,
                   "init": "replica r uses init r % 2 (0 columnar, 1 empty)", "t_eq": "20 tau_est",
                   "t_meas": "520 tau_est", "dt": "tau_est/200", "dts": "t_meas/20000",
                   "npair": f"{NPAIR} snapshots per replica for x <= -6 and L >= 64",
                   "tau_est": "max(2, 0.08 exp(1.1|x|)) for x < 0, 2 otherwise, then 1.2 x measured max(tau_M, tau_P) (max %d passes)" % NPASS,
                   "seed": "seed_of(L, x, replica, pass) in scripts/run_T2_G.py"}, f, indent=1)
    jobs = [j for j in jobs if (j[0], float(j[1])) not in done]
    jobs.sort(key=lambda j: -(j[0] ** 2) * tau_guess(j[1]))
    lock = threading.Lock()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_point, L, x, a.nrep, commit): (L, x) for L, x in jobs}
        for fu in as_completed(futs):
            row, curves, msd, pair = fu.result()
            with lock:
                for fn, rows in ((OUT, [row]), (CURVES, curves), (MSD, msd), (PAIR, pair)):
                    with open(fn, "a", newline="") as f:
                        csv.writer(f).writerows(rows)
            d = dict(zip(COLS, row))
            print("L=%3d x=%+5.1f rho=%.5f nmono=%8.1f G=%9.2f/%9.2f tauP=%8.2f sigma=%.3g pass=%d eq=%d fs=%d cpu=%.0fs"
                  % (d["L"], d["x"], d["rho_m"], d["nmono"], d["G_int"], d["G_tail"], d["tauP_int"], d["sigma_M"],
                     d["passes"], d["eq_ok"], d["fs_ok"], d["cpu_s"]), flush=True)


if __name__ == "__main__":
    main()
