"""Stage-4 task T1: relaxation barrier E_a(H) of the full [111] spin-ice model (P5, P6).

Continuous-time Glauber dynamics (bin/pyrochlore_111_nfold).  For each (L, H, T):
  * nrep independent replicas, half started from the kagome-ice state (init 0) and half from the
    saturated state (init 1);
  * the first 20 tau_est are discarded, then >= 500 tau_est are measured;
  * tau_est is a rough guess on the first pass; if the measured max(tau_int, tau_tail) of C_N or
    C_M exceeds it, the point is rerun with tau_est = 1.2 x measured (at most 4 passes);
  * C_N(t) (monopole number) and C_M(t) ([111] magnetisation) are measured separately with a
    multi-tau correlator; replicas are combined with a common mean, errors by jackknife.
Also recorded: equilibrium rho_m, the fraction of apical spins along the field (fpin), and the
two-exponential decomposition of C_M (used for H <= 1.5, item T1(b)).

Temperature grid: k = E_pred(H)/T evenly spaced from 4 to k_max(H) (7 points), where k_max is
the smaller of 12 and the value at which the expected monopole number of the L = 16 system,
rho_m(est) * 2L^3 with rho_m(est) = c(H) exp(-gap(H)/T), drops to 36 (30 plus a 20 % margin).
gap = (8/7) Delta_m (H > 0) or 2 (H = 0, 3D); c(H) is the median of rho_m exp(gap/T) in the
stage-3 data, interpolated in H.  E_pred is only used to place temperatures.

usage: python3 scripts/run_T1_Ea.py [--L 8 12 16] [--H ...] [--nrep 8] [--workers 4] [--dry-run]
Writes data/T1_pyrochlore_tau.csv (one row per point, appended as points finish, so a rerun
resumes), data/T1_corr_curves.csv (combined C_M, C_N) and data/T1_params.json.
"""
import os, sys, csv, json, time, argparse, subprocess, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from husimi import Ea_prediction  # noqa: E402
from corr import run_binary, combine, jackknife, tau_int, tau_tail, two_exp, mean_err  # noqa: E402

BIN = os.path.join(ROOT, "bin", "pyrochlore_111_nfold")
OUT = os.path.join(ROOT, "data", "T1_pyrochlore_tau.csv")
CURVES = os.path.join(ROOT, "data", "T1_corr_curves.csv")
PARAMS = os.path.join(ROOT, "data", "T1_params.json")

H_MAIN = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5]
H_EXTRA = [2.25, 2.75, 3.25]                       # 0.25 J spacing on 2.5-3.5 (item c)
C_H = ([0, 1, 1.5, 2, 2.5, 3, 6], [1.25, 0.85, 0.70, 0.63, 0.60, 0.57, 0.57])  # stage-3 c(H)
NMIN, MARGIN, LREF = 30, 1.2, 16
NPASS, TAU_A = 4, -1.0                             # tau_est = exp(k + TAU_A) on the first pass

COLS = ["L", "H", "T", "k_pred", "nrep", "seed0", "passes", "tau_est", "t_eq", "t_meas", "dt",
        "m", "dm", "rho_m", "drho_m", "nmono", "fpin", "dfpin",
        "tauN_int", "dtauN_int", "tauN_tail", "dtauN_tail",
        "tauM_int", "dtauM_int", "tauM_tail", "dtauM_tail",
        "M2_A", "dM2_A", "M2_tf", "dM2_tf", "M2_ts", "dM2_ts",
        "z_eq_rho", "z_eq_m", "eq_ok", "fs_ok", "len_ok", "events", "cpu_s", "commit"]


def gap(H):
    return 2.0 if H == 0 else 8.0 / 7.0 * (6.0 - H) / 3.0


def temperatures(H, n=7):
    E = float(Ea_prediction(H))
    c = np.interp(H, *C_H)
    kmax = min(12.0, E / gap(H) * np.log(c * 2 * LREF ** 3 / (NMIN * MARGIN)))
    return [E / k for k in np.linspace(4.0, kmax, n)]


def git_hash():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def seed_of(L, H, T, rep, ps):
    return (L * 1000003 + int(round(H * 100)) * 10007 + int(round(T * 1e5)) * 101 + ps * 17) * 64 + rep


def run_point(L, H, T, nrep, commit):
    E = float(Ea_prediction(H))
    k = E / T
    tau_est = max(np.exp(k + TAU_A), 2.0)
    cpu, events = 0.0, 0
    for ps in range(1, NPASS + 1):
        teq, tmeas = 20 * tau_est, 520 * tau_est
        dt = tau_est / 200 if H > 1.5 else min(tau_est / 200, 0.25)
        t0 = time.time()
        res = []
        for r in range(nrep):
            res.append(run_binary([BIN, H, T, L, teq, tmeas, dt, seed_of(L, H, T, r, ps), r % 2]))
        cpu += time.time() - t0
        events += int(sum(s["events"] for s, _ in res))
        tabs = {o: [tb[o] for _, tb in res] for o in "MN"}
        taus = {}
        for o in "MN":
            taus[o + "int"] = jackknife(tabs[o], tau_int)
            taus[o + "tail"] = jackknife(tabs[o], tau_tail)
        meas = [v[0][0] for v in taus.values() if np.isfinite(v[0][0])]
        tau_max = max(meas) if meas else np.inf
        len_ok = tau_max <= tau_est
        if len_ok or ps == NPASS:
            break
        tau_est = 1.2 * tau_max if np.isfinite(tau_max) else 4 * tau_est
    S = {key: np.array([s[key] for s, _ in res]) for key in ("m", "rho", "fpin", "nmono")}
    m, dm = mean_err(S["m"]); rho, drho = mean_err(S["rho"]); fp, dfp = mean_err(S["fpin"])
    z = {}
    for key in ("rho", "m"):
        a, b = S[key][0::2], S[key][1::2]
        (ma, ea), (mb, eb) = mean_err(a), mean_err(b)
        z[key] = abs(ma - mb) / np.sqrt(ea ** 2 + eb ** 2) if ea + eb > 0 else 0.0
    (A, tf, ts), (dA, dtf, dts) = jackknife(tabs["M"], two_exp)
    row = [L, H, T, k, nrep, seed_of(L, H, T, 0, ps), ps, tau_est, teq, tmeas, dt,
           m, dm, rho, drho, S["nmono"].mean(), fp, dfp,
           *taus["Nint"][0], *taus["Nint"][1], *taus["Ntail"][0], *taus["Ntail"][1],
           *taus["Mint"][0], *taus["Mint"][1], *taus["Mtail"][0], *taus["Mtail"][1],
           A, dA, tf, dtf, ts, dts, z["rho"], z["m"], int(max(z.values()) < 3), int(S["nmono"].mean() >= NMIN),
           int(len_ok), events, round(cpu, 1), commit]
    curves = []
    for o in "MN":
        t, C = combine(tabs[o])
        curves += [[L, H, T, o, tt, cc] for tt, cc in zip(t, C)]
    return row, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, nargs="+", default=[16, 12, 8])
    ap.add_argument("--H", type=float, nargs="+", default=H_MAIN + H_EXTRA)
    ap.add_argument("--nrep", type=int, default=8)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    commit = git_hash()
    jobs = [(L, H, T) for L in a.L for H in a.H for T in temperatures(H)]
    if a.dry_run:
        for H in a.H:
            print("H=%.2f E_pred=%.3f T=" % (H, Ea_prediction(H)), np.round(temperatures(H), 4),
                  "k=", np.round(float(Ea_prediction(H)) / np.array(temperatures(H)), 2))
        print(len(jobs), "points")
        return
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = {(int(r["L"]), float(r["H"]), round(float(r["T"]), 8)) for r in csv.DictReader(f)}
    else:
        with open(OUT, "w", newline="") as f:
            csv.writer(f).writerow(COLS)
        with open(CURVES, "w", newline="") as f:
            csv.writer(f).writerow(["L", "H", "T", "obs", "t", "C"])
    with open(PARAMS, "w") as f:
        json.dump({"task": "T1", "binary": "bin/pyrochlore_111_nfold H T L t_eq t_meas dt seed init",
                   "commit": commit, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "L": a.L, "H": a.H,
                   "nrep": a.nrep, "init": "replica r uses init r % 2 (0 kagome ice, 1 saturated)",
                   "temperatures": {str(H): temperatures(H) for H in a.H},
                   "t_eq": "20 tau_est", "t_meas": "520 tau_est", "dt": "tau_est/200 (min with 0.25 for H <= 1.5)",
                   "tau_est": "exp(E_pred/T - 1) on pass 1, then 1.2 x measured max tau (max %d passes)" % NPASS,
                   "seed": "seed_of(L, H, T, replica, pass) in scripts/run_T1_Ea.py"}, f, indent=1)
    jobs = [j for j in jobs if (j[0], j[1], round(j[2], 8)) not in done]
    jobs.sort(key=lambda j: -(j[0] ** 3) * float(Ea_prediction(j[1])) / j[2])   # big first
    lock = threading.Lock()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run_point, L, H, T, a.nrep, commit): (L, H, T) for L, H, T in jobs}
        for fu in as_completed(futs):
            row, curves = fu.result()
            with lock:
                with open(OUT, "a", newline="") as f:
                    csv.writer(f).writerow(row)
                with open(CURVES, "a", newline="") as f:
                    csv.writer(f).writerows(curves)
            d = dict(zip(COLS, row))
            print("L=%2d H=%.2f T=%.4f k=%.2f nmono=%7.1f tauN=%9.1f/%9.1f tauM=%9.1f/%9.1f pass=%d eq=%d fs=%d cpu=%.0fs"
                  % (d["L"], d["H"], d["T"], d["k_pred"], d["nmono"], d["tauN_int"], d["tauN_tail"],
                     d["tauM_int"], d["tauM_tail"], d["passes"], d["eq_ok"], d["fs_ok"], d["cpu_s"]), flush=True)


if __name__ == "__main__":
    main()
