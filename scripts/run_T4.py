"""Stage-4 task T4 (redesigned after the T3 review): irreversible entropy production of finite-rate processes in
the honeycomb scaling model at fixed bath temperature.

    beta E = (2x/3) N_d,  beta W = int (2/3) N_d dx,  Sigma = <beta W> - beta dF,  beta dF = -N_v [f(x_end) - f(0)]
    f = ln Z / N_v from the strip transfer matrix (data/exact_thermo.csv, W = 18; W = 20 for the end point x = -6,
    with |f(W=18) - f(W=20)| N_v quoted as a systematic error of beta dF).
    linear response (no free parameter):  Sigma = int dt xdot^2 zeta(x),  zeta = N_v zeta_v,
        zeta_v(x) = (4/9) v(x) tau_int(x),  v = Var(N_d)/N_v (transfer matrix), tau_int = G_int(x) of T2 (L = 128,
        cubic spline of ln G_int).
    protocols: (i) constant rate xdot = r, r = 1e-4 ... 1e-1 (7 values, log spaced), tau_tot = |dx| / r;
               (ii) constant thermodynamic speed xdot ~ zeta^(-1/2) with the same tau_tot:
                    Sigma_min = N_v L_v^2 / tau_tot, L_v = int sqrt(zeta_v) |dx|.
    directions: saturated side 0 -> +6, plateau side 0 -> -6, and a pair with equal entropy change dS (exact S(x)).
               If |S(6) - S(0)| exceeds S(0) - S(-inf) the plateau end point x_p does not exist; the pair is then
               0 -> -6 with the saturated-side end point x_s fixed by S(x_s) - S(0) = S(-6) - S(0).
Runs: bin/honeycomb_md_ramp, L = 128 (L = 64 as a size check at three rates), nrep = 64 replicas (128 for r <= 3e-4) (half from the columnar,
half from the empty state, equilibrated for 50 tau0 at x = 0), x updated every 0.01 tau0.

usage: python3 scripts/run_T4.py plan      (writes data/T4_plan.json and data/T4_zeta.csv, prints the cost estimate)
       python3 scripts/run_T4.py run [--workers 4]
Writes data/T4_runs.csv (appends; a rerun resumes).
"""
import os, sys, csv, json, time, argparse, subprocess, tempfile, threading
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
BIN = os.path.join(ROOT, "bin", "honeycomb_md_ramp")
RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
L_MAIN, L_CHECK, NREP, TEQ, DTSTEP = 128, 64, 64, 50.0, 0.01
NREP_SLOW = 128          # replicas for r <= 3e-4 (small Sigma)


def git_hash():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def thermo(Wtm=18):
    R = [r for r in csv.DictReader(open(os.path.join(D, "exact_thermo.csv"))) if int(r["W"]) == Wtm]
    R.sort(key=lambda r: float(r["x"]))
    a = {k: np.array([float(r[k]) for r in R]) for k in ("x", "f", "n_d", "var_nd", "S")}
    return a


def tau_int_spline():
    R = sorted([r for r in csv.DictReader(open(os.path.join(D, "T2_G_scaling.csv")))
                if int(r["L"]) == 128 and r["eq_ok"] == "1" and r["fs_ok"] == "1" and r["len_ok"] == "1"], key=lambda r: float(r["x"]))
    x = np.array([float(r["x"]) for r in R]); g = np.array([float(r["G_int"]) for r in R]); dg = np.array([float(r["dG_int"]) for r in R])
    return CubicSpline(x, np.log(g)), CubicSpline(x, dg / g)


def plan():
    th = thermo()
    st, se = tau_int_spline()
    xs = th["x"]
    fS = CubicSpline(xs, th["S"]); ff = CubicSpline(xs, th["f"]); fv = CubicSpline(xs, th["var_nd"])
    zeta = lambda x: 4.0 / 9.0 * fv(x) * np.exp(st(x))
    S0, S6, Sm6 = float(fS(0)), float(fS(6)), float(fS(-6))
    dS_sat, dS_plat = S6 - S0, Sm6 - S0
    # perfect-matching entropy per vertex of the honeycomb lattice (Wannier/Kasteleyn): 0.323066 per dimer / 2
    S_pm = 0.3230659472 / 2
    pair = {}
    if dS_sat < S_pm - S0:     # plateau side cannot reach this entropy loss
        xs_ = brentq(lambda x: float(fS(x)) - Sm6, 0.0, 6.0)
        pair = {"rule": "x_p does not exist (S(6) - S(0) = %.4f < S(-inf) - S(0) = %.4f); saturated end point x_s chosen with "
                        "S(x_s) - S(0) = S(-6) - S(0) = %.4f" % (dS_sat, S_pm - S0, dS_plat), "x_end": xs_, "dS": dS_plat}
    else:
        xp = brentq(lambda x: float(fS(x)) - S6, -6.0, 0.0)
        pair = {"rule": "x_p from S(x_p) - S(0) = S(6) - S(0)", "x_end": xp, "dS": dS_sat}
    series = {"sat": 6.0, "plat": -6.0, "pair": pair["x_end"]}
    out = {"thermo_W": 18, "S0": S0, "S6": S6, "S_minus6": Sm6, "S_perfect_matching": S_pm, "pair": pair, "series": {}}
    rows = []
    grid = np.linspace(-6, 6, 1201)
    for g in grid:
        rows.append([g, float(fv(g)), float(np.exp(st(g))), float(abs(se(g))), float(zeta(g)), float(fS(g)), float(ff(g))])
    for name, xe in series.items():
        xx = np.linspace(0, xe, 4001)
        z = zeta(xx)
        dx = np.abs(np.diff(xx))
        Iz = float(np.sum(0.5 * (z[1:] + z[:-1]) * dx))                       # int zeta_v |dx|
        lam = np.concatenate([[0], np.cumsum(0.5 * (np.sqrt(z[1:]) + np.sqrt(z[:-1])) * dx)])
        Lv = float(lam[-1])
        # relative error of the prediction from the G_int errors (fully correlated, conservative)
        ez = abs(se(xx))
        Iz_err = float(np.sum(0.5 * (z[1:] * ez[1:] + z[:-1] * ez[:-1]) * dx))
        # end-point free energy: W = 20 where available (x = -6), with |f(18) - f(20)| as a systematic error
        allr = list(csv.DictReader(open(os.path.join(D, "exact_thermo.csv"))))
        f20 = [float(r["f"]) for r in allr if int(r["W"]) == 20 and abs(float(r["x"]) - xe) < 1e-9]
        fe = f20[0] if f20 else float(ff(xe))
        dfe = abs(f20[0] - float(ff(xe))) if f20 else 0.0
        out["series"][name] = {"f_end": fe, "df_end_sys": dfe,"x_end": float(xe), "dx": abs(float(xe)), "int_zeta_v": Iz, "int_zeta_v_err": Iz_err, "L_v": Lv,
                               "beta_dF_per_vertex": -(fe - float(ff(0))), "dbeta_dF_per_vertex_sys": dfe, "dS_per_vertex": float(fS(xe)) - S0,
                               "tau_end": float(np.exp(st(xe))),
                               "lambda_table": [[float(a), float(b)] for a, b in zip(lam[::40], xx[::40])]}
    json.dump(out, open(os.path.join(D, "T4_plan.json"), "w"), indent=1)
    with open(os.path.join(D, "T4_zeta.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["x", "var_nd_per_vertex", "tau_int", "dtau_int_rel", "zeta_per_vertex", "S", "f"]); w.writerows(rows)
    # cost estimate: events per tau0 per vertex measured from short runs is ~0.3 (x = 0) and less elsewhere;
    # 22 s per replica for 6e4 tau0 at L = 128 (0 -> 6) -> ~3.7e-4 s per tau0
    t_rep = lambda tt: 3.7e-4 * tt * (L_MAIN / 128) ** 2
    cost = 0
    for name, s in out["series"].items():
        for r in RATES:
            cost += 2 * (NREP_SLOW if r <= 3e-4 else NREP) * t_rep(s["dx"] / r)
    cost += 3 * 2 * NREP * t_rep(6 / 1e-3) * 0.25          # L = 64 checks
    print(json.dumps({k: v for k, v in out.items() if k != "series"}, indent=1))
    for k, s in out["series"].items():
        print(k, {a: b for a, b in s.items() if a != "lambda_table"})
        for r in RATES:
            tt = s["dx"] / r
            print("   r=%.0e tau_tot=%9.1f Sigma_pred(i)=%10.3f Sigma_min(ii)=%10.3f  per vertex %.3e / %.3e" % (
                r, tt, L_MAIN ** 2 * s["int_zeta_v"] * r, L_MAIN ** 2 * s["L_v"] ** 2 / tt, s["int_zeta_v"] * r, s["L_v"] ** 2 / tt))
    print("estimated cost: %.1f core-hours" % (cost / 3600))
    return out


def protocol_file(series, proto, tau_tot):
    xe = series["x_end"]
    if proto == "i":
        pts = [(0.0, 0.0), (tau_tot, xe)]
    else:
        lam = np.array(series["lambda_table"])
        pts = [(tau_tot * a / series["L_v"], b) for a, b in lam]
    fd, p = tempfile.mkstemp(suffix=".txt", dir="/tmp")
    with os.fdopen(fd, "w") as f:
        for t, x in pts:
            f.write("%.12g %.12g\n" % (t, x))
    return p


def run_one(name, series, proto, r, L, nrep, seed, commit):
    tau_tot = series["dx"] / r
    p = protocol_file(series, proto, tau_tot)
    t0 = time.time()
    out = subprocess.run([BIN, str(L), str(TEQ), p, str(DTSTEP), str(seed), str(nrep)], capture_output=True, text=True, check=True).stdout
    os.unlink(p)
    W = np.array([float(l.split()[1]) for l in out.splitlines() if l.startswith("W")])
    Nv = L * L
    bdF = Nv * series["beta_dF_per_vertex"]
    Sig = W.mean() - bdF; dSig = W.std(ddof=1) / np.sqrt(len(W))
    if proto == "i":
        pred = Nv * series["int_zeta_v"] * r; dpred = Nv * series["int_zeta_v_err"] * r
    else:
        pred = Nv * series["L_v"] ** 2 / tau_tot; dpred = pred * 2 * series["int_zeta_v_err"] / series["int_zeta_v"] / 2
    dbdF = Nv * series["dbeta_dF_per_vertex_sys"]
    return [name, proto, series["x_end"], r, tau_tot, L, len(W), W.mean(), dSig, W.var(ddof=1), bdF, dbdF, Sig, dSig, pred, dpred,
            Sig / pred, abs(Sig / pred) * np.hypot(dSig / Sig if Sig else np.inf, dpred / pred), Sig / Nv, dSig / Nv,
            series["tau_end"], seed, round(time.time() - t0, 1), commit]


COLS = ["series", "protocol", "x_end", "r_equiv", "tau_tot", "L", "nrep", "betaW_mean", "betaW_sem", "betaW_var", "beta_dF", "dbeta_dF_sys",
        "Sigma", "dSigma", "Sigma_pred", "dSigma_pred", "ratio", "dratio", "Sigma_per_vertex", "dSigma_per_vertex",
        "tau_end", "seed", "cpu_s", "commit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "run"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    if a.mode == "plan":
        plan(); return
    P = json.load(open(os.path.join(D, "T4_plan.json")))
    commit = git_hash()
    jobs = []
    for name, s in P["series"].items():
        for proto in ("i", "ii"):
            for k, r in enumerate(RATES):
                jobs.append((name, proto, r, L_MAIN, NREP_SLOW if r <= 3e-4 else NREP, 7_000_000 + 100_000 * list(P["series"]).index(name) + 10_000 * (proto == "ii") + 1000 * k))
    for proto in ("i",):
        for k, r in enumerate([1e-3, 1e-2, 1e-1]):
            jobs.append(("sat", proto, r, L_CHECK, NREP, 8_000_000 + 1000 * k))
            jobs.append(("plat", proto, r, L_CHECK, NREP, 8_100_000 + 1000 * k))
    outp = os.path.join(D, "T4_runs.csv")
    done = set()
    if os.path.exists(outp):
        done = {(r["series"], r["protocol"], float(r["r_equiv"]), int(r["L"])) for r in csv.DictReader(open(outp))}
    else:
        with open(outp, "w", newline="") as f:
            csv.writer(f).writerow(COLS)
    jobs = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]
    jobs.sort(key=lambda j: -P["series"][j[0]]["dx"] / j[2] * j[3] ** 2)
    lock = threading.Lock()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, j[0], P["series"][j[0]], j[1], j[2], j[3], j[4], j[5], commit) for j in jobs]
        for fu in as_completed(futs):
            row = fu.result()
            with lock:
                with open(outp, "a", newline="") as f:
                    csv.writer(f).writerow(row)
            d = dict(zip(COLS, row))
            print("%-4s %-2s r=%.0e L=%d Sigma=%10.3f+-%7.3f pred=%10.3f ratio=%.3f+-%.3f cpu=%.0fs" % (
                d["series"], d["protocol"], d["r_equiv"], d["L"], d["Sigma"], d["dSigma"], d["Sigma_pred"], d["ratio"], d["dratio"], d["cpu_s"]), flush=True)


if __name__ == "__main__":
    main()
