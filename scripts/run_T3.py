"""Stage-4 task T3: contrast models for the classification principle P8.

(a) height type:   triangular Ising antiferromagnet (TIAFM), h = 0, L = 24, 48, 96, T/J = 0.15-0.40.
                   tau_loc (local spin autocorrelation) and tau_long (smallest-k height mode).  The run length
                   follows max(tau_long, tau_loc,int); C_loc has a much slower tail (global height shift), and
                   tau_loc,tail is flagged (tailloc_ok = 0) when the run is shorter than 500 tau_loc,tail.
(b) neutral defect: TIAFM at h = 6J + delta, T = 0.25 J, delta/T = 1-8, L = 24, 48, 96, 192: tau_M, down-spin density.
(c) flux type, E_hop = 0: square ice with monopole cost Delta = 1, Delta/T = 3-10, L = 32, 64 (and L = 128,
                   256 for Delta/T <= 7, where L = 64 has fewer than 30 monopoles): tau_N, rho_m,
                   polarisation (chi_P, tau_P, sigma_M = chi_P/tau_P,int), charge pair correlation.
Common protocol (as T1, T2): 8 replicas from two initial states, discard 20 tau_est, measure 520 tau_est,
rerun with 1.2 x measured tau if needed (max 4 passes); C(t) from multi-tau sums with a common mean;
errors by leave-one-replica-out jackknife.

usage: python3 scripts/run_T3.py {a,b,c} [--workers 4]
Writes data/T3{a,b,c}_*.csv and data/T3_params.json.
"""
import os, sys, csv, json, time, argparse, subprocess, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from corr import run_binary, combine, tau_int, tau_tail, mean_err  # noqa: E402

D = os.path.join(ROOT, "data")
NREP, NPASS, NMIN = 8, 4, 30


def git_hash():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def cov(tables):
    nlag = min(len(t) for t in tables)
    n, sxy, sx, sy = sum(t[:nlag, 1:] for t in tables).T
    return tables[0][:nlag, 0], sxy / n - (sx / n) * (sy / n)


def jk(fn, n):
    """fn(list of replica indices) -> array; returns full value and jackknife error."""
    full = np.asarray(fn(list(range(n))), float)
    loo = np.array([fn([j for j in range(n) if j != i]) for i in range(n)], float)
    return full, np.sqrt((n - 1) / n * np.nansum((loo - np.nanmean(loo, 0)) ** 2, 0))


def taus(t, C):
    return np.array([tau_int(t, C), tau_tail(t, C)])


def seed_of(tag, a, b, rep, ps):
    base = {"a": 1, "b": 2, "c": 3}[tag] * 10 ** 9 + int(round(a)) * 10 ** 5 + int(round(b * 1000))
    return (base * 101 + ps * 17) * 64 + rep


def zcheck(vals):
    (ma, ea), (mb, eb) = mean_err(vals[0::2]), mean_err(vals[1::2])
    return abs(ma - mb) / np.sqrt(ea ** 2 + eb ** 2) if ea + eb > 0 else 0.0


# ---------------- (a) TIAFM h = 0 ----------------
def point_a(L, T, commit):
    tau_est = max(20.0, 0.05 * L ** 2)
    BIN = os.path.join(ROOT, "bin", "tiafm_nfold")
    for ps in range(1, NPASS + 1):
        teq, tmeas, dt = 20 * tau_est, 520 * tau_est, min(0.25, tau_est / 200)
        t0 = time.time()
        res = [run_binary([BIN, 0, T, L, teq, tmeas, dt, seed_of("a", L, T, r, ps), r % 2, 200]) for r in range(NREP)]
        cpu = time.time() - t0
        def loc(idx):
            S = sum(res[i][1]["LOC"][:, 1] for i in idx); n = sum(res[i][1]["LOC"][:, 2] for i in idx)
            t = np.r_[0.0, res[0][1]["LOC"][:, 0]]; C = np.r_[1.0, S / n]
            return taus(t, C)
        def hmode(idx):
            t, c = cov([res[i][1]["G1R"] for i in idx]); cc = c.copy()
            for k in ("G1I", "G2R", "G2I"):
                cc = cc + cov([res[i][1][k] for i in idx])[1]
            return taus(t, cc / cc[0])
        def mag(idx):
            return taus(*combine([res[i][1]["M"] for i in idx]))
        (tl, dtl), (th, dth), (tm, dtm) = jk(loc, NREP), jk(hmode, NREP), jk(mag, NREP)
        # run length set by tau_long and tau_loc,int; the slow tail of C_loc (global height shift) is only
        # flagged (tailloc_ok) when the run is shorter than 500 tau_loc,tail
        meas = [v for v in (tl[0], *th) if np.isfinite(v)]
        tmax = max(meas) if meas else np.inf
        if tmax <= tau_est or ps == NPASS:
            break
        tau_est = 1.2 * tmax if np.isfinite(tmax) else 4 * tau_est
    e = np.array([s["ebond"] for s, _ in res]); dfc = np.array([s["def"] for s, _ in res])
    z = max(zcheck(e), zcheck(dfc))
    row = [L, T, NREP, seed_of("a", L, T, 0, ps), ps, tau_est, teq, tmeas, dt, *mean_err(e), *mean_err(dfc),
           tl[0], dtl[0], tl[1], dtl[1], th[0], dth[0], th[1], dth[1], tm[0], dtm[0], tm[1], dtm[1],
           z, int(z < 3), int(tmax <= tau_est), int(np.isfinite(tl[1]) and tmeas >= 500 * tl[1]),
           int(sum(s["events"] for s, _ in res)), round(cpu, 1), commit]
    curves = []
    S = sum(res[i][1]["LOC"][:, 1] for i in range(NREP)); n = sum(res[i][1]["LOC"][:, 2] for i in range(NREP))
    curves += [[L, T, "loc", a, b] for a, b in zip(np.r_[0.0, res[0][1]["LOC"][:, 0]], np.r_[1.0, S / n])]
    t, c = cov([r[1]["G1R"] for r in res])
    for k in ("G1I", "G2R", "G2I"):
        c = c + cov([r[1][k] for r in res])[1]
    curves += [[L, T, "height", a, b] for a, b in zip(t, c / c[0])]
    return row, curves


COLS_A = ["L", "T", "nrep", "seed0", "passes", "tau_est", "t_eq", "t_meas", "dt", "ebond", "debond", "defect", "ddefect",
          "tauloc_int", "dtauloc_int", "tauloc_tail", "dtauloc_tail", "taulong_int", "dtaulong_int", "taulong_tail", "dtaulong_tail",
          "tauM_int", "dtauM_int", "tauM_tail", "dtauM_tail", "z_eq", "eq_ok", "len_ok", "tailloc_ok", "events", "cpu_s", "commit"]


# ---------------- (b) TIAFM h = 6 + delta ----------------
def point_b(L, k, commit, T=0.25):
    h = 6 + k * T
    BIN = os.path.join(ROOT, "bin", "tiafm_nfold")
    tau_est = 5.0
    for ps in range(1, NPASS + 1):
        teq, tmeas, dt = 20 * tau_est, 520 * tau_est, tau_est / 200
        t0 = time.time()
        res = [run_binary([BIN, h, T, L, teq, tmeas, dt, seed_of("b", L, k, r, ps), 2 if r % 2 == 0 else 1, 50]) for r in range(NREP)]
        cpu = time.time() - t0
        (tm, dtm) = jk(lambda idx: taus(*combine([res[i][1]["M"] for i in idx])), NREP)
        meas = [v for v in tm if np.isfinite(v)]
        tmax = max(meas) if meas else np.inf
        if tmax <= tau_est or ps == NPASS:
            break
        tau_est = 1.2 * tmax if np.isfinite(tmax) else 4 * tau_est
    nd = np.array([s["ndown"] for s, _ in res])
    z = zcheck(nd)
    row = [L, T, h, k, NREP, seed_of("b", L, k, 0, ps), ps, tau_est, teq, tmeas, dt, *mean_err(nd), nd.mean() * L * L,
           tm[0], dtm[0], tm[1], dtm[1], z, int(z < 3), int(nd.mean() * L * L >= NMIN), int(tmax <= tau_est),
           int(sum(s["events"] for s, _ in res)), round(cpu, 1), commit]
    t, C = combine([r[1]["M"] for r in res])
    return row, [[L, k, "M", a, b] for a, b in zip(t, C)]


COLS_B = ["L", "T", "h", "delta_over_T", "nrep", "seed0", "passes", "tau_est", "t_eq", "t_meas", "dt", "ndown", "dndown", "n_defects",
          "tauM_int", "dtauM_int", "tauM_tail", "dtauM_tail", "z_eq", "eq_ok", "fs_ok", "len_ok", "events", "cpu_s", "commit"]


# ---------------- (c) square ice ----------------
def point_c(L, k, commit):
    BIN = os.path.join(ROOT, "bin", "square_ice_nfold")
    T = 1.0 / k
    tau_est = max(5.0, 0.3 * np.exp(1.0 * k))
    npair = 400 if (k >= 5 and L >= 64) else 0
    for ps in range(1, NPASS + 1):
        teq, tmeas, dt = 20 * tau_est, 520 * tau_est, tau_est / 200
        t0 = time.time()
        res = [run_binary([BIN, 1.0, T, L, teq, tmeas, dt, seed_of("c", L, k, r, ps), r % 2, npair]) for r in range(NREP)]
        cpu = time.time() - t0
        tn, dtn = jk(lambda idx: taus(*combine([res[i][1]["N"] for i in idx])), NREP)
        def pol(idx):
            t, cx = cov([res[i][1]["PX"] for i in idx]); _, cy = cov([res[i][1]["PY"] for i in idx])
            c = cx + cy; C = c / c[0]; ti, tt = tau_int(t, C), tau_tail(t, C)
            return np.array([c[0] / (L * L), ti, tt, c[0] / (L * L) / ti])
        pv, dpv = jk(pol, NREP)
        meas = [v for v in (*tn, pv[1], pv[2]) if np.isfinite(v)]
        tmax = max(meas) if meas else np.inf
        if tmax <= tau_est or ps == NPASS:
            break
        tau_est = 1.2 * tmax if np.isfinite(tmax) else 4 * tau_est
    rho = np.array([s["rho"] for s, _ in res])
    z = zcheck(rho)
    row = [L, 1.0, T, k, NREP, seed_of("c", L, k, 0, ps), ps, tau_est, teq, tmeas, dt, *mean_err(rho), rho.mean() * L * L,
           tn[0], dtn[0], tn[1], dtn[1], pv[1], dpv[1], pv[2], dpv[2], pv[0], dpv[0], pv[3], dpv[3],
           z, int(z < 3), int(rho.mean() * L * L >= NMIN), int(tmax <= tau_est), int(sum(s["events"] for s, _ in res)), round(cpu, 1), commit]
    curves = []
    t, C = combine([r[1]["N"] for r in res]); curves += [[L, k, "N", a, b] for a, b in zip(t, C)]
    pair = []
    if npair:
        pcn = np.array([r[1]["PCN"][0] for r in res]); pc = [r[1]["PC"] for r in res]
        kk = min(len(a) for a in pc); rr = pc[0][:kk, 0]; ref = pc[0][:kk, 3]; NV = pcn[0, 3]
        def cf(idx):
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.r_[sum(pc[i][:kk, 1] for i in idx) / pcn[idx, 1].sum() * NV / ref,
                             sum(pc[i][:kk, 2] for i in idx) / pcn[idx, 2].sum() * (NV - 1) / ref]
        v, dv = jk(lambda idx: cf(np.array(idx)), NREP)
        for i in range(kk):
            pair.append([L, k, rr[i], v[i], dv[i], v[kk + i], dv[kk + i], ref[i]])
    return row, curves, pair


COLS_C = ["L", "Delta", "T", "Delta_over_T", "nrep", "seed0", "passes", "tau_est", "t_eq", "t_meas", "dt", "rho_m", "drho_m", "nmono",
          "tauN_int", "dtauN_int", "tauN_tail", "dtauN_tail", "tauP_int", "dtauP_int", "tauP_tail", "dtauP_tail",
          "chiP", "dchiP", "sigma_M", "dsigma_M", "z_eq", "eq_ok", "fs_ok", "len_ok", "events", "cpu_s", "commit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["a", "b", "c"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    commit = git_hash()
    if a.part == "a":
        jobs = [(L, T) for L in (96, 48, 24) for T in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4)]
        fn, cols, files = point_a, COLS_A, ("T3a_tiafm.csv", "T3a_curves.csv", None)
        heads = (cols, ["L", "T", "obs", "t", "C"], None)
    elif a.part == "b":
        jobs = [(L, k) for L in (192, 96, 48, 24) for k in range(1, 9)]
        fn, cols, files = point_b, COLS_B, ("T3b_tiafm_field.csv", "T3b_curves.csv", None)
        heads = (cols, ["L", "delta_over_T", "obs", "t", "C"], None)
    else:
        jobs = [(L, k) for L in (32, 64) for k in range(3, 11)] + [(L, k) for L in (128, 256) for k in range(3, 8)]
        fn, cols, files = point_c, COLS_C, ("T3c_square_ice.csv", "T3c_curves.csv", "T3c_pair_corr.csv")
        heads = (cols, ["L", "Delta_over_T", "obs", "t", "C"], ["L", "Delta_over_T", "r", "C_pm", "dC_pm", "C_same", "dC_same", "ref"])
    paths = [os.path.join(D, f) if f else None for f in files]
    done = set()
    if os.path.exists(paths[0]):
        done = {(int(r[cols[0]]), float(r[cols[1] if a.part == "a" else cols[3]])) for r in csv.DictReader(open(paths[0]))}
    else:
        for p, h in zip(paths, heads):
            if p:
                with open(p, "w", newline="") as f:
                    csv.writer(f).writerow(h)
    pj = os.path.join(D, "T3_params.json")
    prm = json.load(open(pj)) if os.path.exists(pj) else {}
    prm[a.part] = {"commit": commit, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": jobs, "nrep": NREP,
                   "protocol": "discard 20 tau_est, measure 520 tau_est, rerun with 1.2 x measured tau (max 4 passes)",
                   "seed": "seed_of(tag, a, b, replica, pass) in scripts/run_T3.py"}
    json.dump(prm, open(pj, "w"), indent=1)
    jobs = [j for j in jobs if (j[0], float(j[1])) not in done]
    lock = threading.Lock()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fn, *j, commit) for j in jobs]
        for fu in as_completed(futs):
            out = fu.result()
            with lock:
                for p, rows in zip(paths, ([out[0]], *out[1:])):
                    if p:
                        with open(p, "a", newline="") as f:
                            csv.writer(f).writerows(rows)
            print(dict(zip(cols, out[0])), flush=True)


if __name__ == "__main__":
    main()
