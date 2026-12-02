"""Stage-5 figure data (docs/stage5_data_request.md): D1, D2 (new, small), D4-D7 (extracted from stage-4 files).
D3 is scripts/stage5_exact_grid.py (D4 reads its output).  Nothing here is drawn; all outputs go to figures/data/.

usage: python3 scripts/stage5_figure_data.py {d1,d2,d4,d5,d6,d7,all}
"""
import os, sys, csv, json, time, subprocess, tempfile
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "figures", "data")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pesc import P_esc, C_SET, R_over_a, barrier_full  # noqa: E402
os.makedirs(OUT, exist_ok=True)
LOG = {}


def load(name, keep=("commit", "series", "protocol", "section", "c", "estimator", "dF_used", "model", "quantity", "note", "window", "W_used", "diag")):
    return [{k: (v if k in keep else (float(v) if v not in ("", "nan") else np.nan)) for k, v in r.items()}
            for r in csv.DictReader(open(os.path.join(D, name) if not name.startswith("/") else name))]


def fmt(v):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "nan" if not np.isfinite(v) else "%.10g" % v
    return str(v)


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header)
        for r in rows:
            w.writerow([fmt(v) for v in r])
    print("%-36s %6d rows" % (name, len(rows)))


def lattice(L):
    """Brick representation used by all honeycomb codes: vertex v = r L + c; links in code order."""
    pos = np.zeros((L * L, 2)); sub = []
    for r in range(L):
        for c in range(L):
            v = r * L + c
            pos[v] = (c * np.sqrt(3) / 2, 1.5 * r + (0.5 if (r + c) % 2 == 0 else 0.0))
            sub.append("A" if (r + c) % 2 == 0 else "B")
    links = []
    for r in range(L):
        for c in range(L):
            v = r * L + c
            links.append((v, r * L + (c + 1) % L, int(c == L - 1)))
            if (r + c) % 2 == 0:
                links.append((v, ((r + 1) % L) * L + c, int(r == L - 1)))
    return pos, sub, links


# ---------------- D1 ----------------
def d1():
    L = 24
    G = {r["x"]: r for r in load("T2_G_scaling.csv") if r["L"] == 128}
    pos, sub, links = lattice(L)
    vrows, lrows, meta = [], [], []
    t0 = time.time()
    for x in (-6, -3, 0, 3, 6):
        tau = G[float(x)]["G_tail"]
        teq = max(200.0, 50 * tau)
        seed = 5_000_000 + int(10 * x + 100)
        fd, p = tempfile.mkstemp(suffix=".txt"); os.close(fd)
        subprocess.run([os.path.join(ROOT, "bin", "honeycomb_md_nfold"), str(x), str(L), str(teq), "1", "1", str(seed), "1",
                        "1", "0", p], capture_output=True, check=True)
        occ = [int(l.split()[3]) for l in open(p)]
        os.unlink(p)
        d = np.zeros(L * L, int)
        for (a, b, _), o in zip(links, occ):
            if o:
                d[a] += 1; d[b] += 1
        assert d.max() <= 1
        for v in range(L * L):
            vrows.append([x, v, sub[v], pos[v, 0], pos[v, 1], d[v]])
        for l, ((a, b, wr), o) in enumerate(zip(links, occ)):
            lrows.append([x, l, a, b, o, wr])
        meta.append({"x": x, "seed": seed, "t_eq": teq, "tau_tail_L128": tau, "t_eq_over_tau": teq / tau,
                     "rho_m": float(np.mean(d == 0)), "rho_m_T2_L128": G[float(x)]["rho_m"]})
    write("fig1_snapshot_vertices.csv", ["x", "vertex_id", "sublattice", "pos_x", "pos_y", "d"], vrows)
    write("fig1_snapshot_links.csv", ["x", "link_id", "vertex_a", "vertex_b", "occupied", "wraps"], lrows)
    LOG["d1"] = {"L": L, "init": "empty state", "binary": "bin/honeycomb_md_nfold x 24 t_eq 1 1 seed 1 1 0 dumpfile",
                 "snapshots": meta, "seconds": round(time.time() - t0, 2)}


# ---------------- D2 ----------------
class Toggle:
    """Continuous-time link-toggle Glauber dynamics of the honeycomb monomer-dimer model (same rates as the C codes)."""
    def __init__(self, L, x, rng):
        self.L, self.x, self.rng = L, x, rng
        self.pos, self.sub, self.links = lattice(L)
        self.n = np.zeros(len(self.links), int); self.d = np.zeros(L * L, int)
        self.vl = [[] for _ in range(L * L)]
        for l, (a, b, _) in enumerate(self.links):
            self.vl[a].append(l); self.vl[b].append(l)
        self.won, self.woff = 1 / (1 + np.exp(2 * x / 3)), 1 / (1 + np.exp(-2 * x / 3))
        self.t = 0.0

    def step(self):
        on = [l for l, (a, b, _) in enumerate(self.links) if not self.n[l] and not self.d[a] and not self.d[b]]
        off = np.nonzero(self.n)[0]
        R = len(on) * self.won + len(off) * self.woff
        self.t += self.rng.exponential(1 / R)
        if self.rng.random() * R < len(off) * self.woff:
            l = int(off[self.rng.integers(len(off))]); new = 0
        else:
            l = on[self.rng.integers(len(on))]; new = 1
        a, b, _ = self.links[l]
        self.n[l] = new; self.d[a] = self.d[b] = new
        return l, new

    def graph_dist(self, u, v):
        if u == v:
            return 0
        seen = {u}; front = [u]; k = 0
        while front:
            k += 1; nxt = []
            for p in front:
                for l in self.vl[p]:
                    q = self.links[l][0] if self.links[l][1] == p else self.links[l][1]
                    if q == v:
                        return k
                    if q not in seen:
                        seen.add(q); nxt.append(q)
            front = nxt
        return 10 ** 9


def d2():
    L = 8
    G = {r["x"]: r for r in load("T2_G_scaling.csv") if r["L"] == 128}
    t0 = time.time()
    events, info = [], {}
    pos, sub, links = lattice(L)

    def init_rows(sim, series):
        rows = []
        for v in range(L * L):
            rows.append([series, "vertex", v, sub[v], pos[v, 0], pos[v, 1], sim.d[v], "", "", "", ""])
        for l, (a, b, wr) in enumerate(links):
            rows.append([series, "link", l, "", "", "", "", a, b, sim.n[l], wr])
        return rows

    # plateau side x = -4: series from a pair creation until the two charges are >= 3 bonds apart or annihilate
    for label, need_sep in (("plateau_first", False), ("plateau_separating", True)):
        rng = np.random.default_rng(424242)
        sim = Toggle(L, -4.0, rng)
        teq = 50 * G[-4.0]["G_tail"]
        while sim.t < teq:
            sim.step()
        tries = 0
        while True:
            snap_n, snap_d, t_start = sim.n.copy(), sim.d.copy(), sim.t
            l, new = sim.step()
            if new == 1:
                continue
            tries += 1
            a, b, _ = links[l]
            Tp, Tm = (a, b) if sub[a] == "A" else (b, a)
            partner = {Tp: Tm, Tm: Tp}
            ser = [(0, sim.t - t_start, l, 0)]
            outcome = None
            for k in range(1, 100000):
                l2, new2 = sim.step()
                ser.append((k, sim.t - t_start, l2, new2))
                u, w, _ = links[l2]
                if new2 == 0:
                    partner[u], partner[w] = w, u
                    continue
                va, vb = (u, w) if sub[u] == "A" else (w, u)
                pa, pb = partner.pop(va, None), partner.pop(vb, None)
                if va == Tp and vb == Tm:
                    outcome = "annihilated with each other"; break
                if va == Tp:
                    if pb is not None and sim.d[pb] == 0:
                        Tp = pb
                    else:
                        outcome = "plus charge annihilated with another charge"; break
                if vb == Tm:
                    if pa is not None and sim.d[pa] == 0:
                        Tm = pa
                    else:
                        outcome = "minus charge annihilated with another charge"; break
                if pa is not None and pb is not None:
                    partner[pa], partner[pb] = pb, pa
                if sim.graph_dist(Tp, Tm) >= 3:
                    outcome = "charges 3 or more bonds apart"; break
            if (not need_sep) or outcome == "charges 3 or more bonds apart":
                break
        sim2_n, sim2_d = sim.n, sim.d
        sim.n, sim.d = snap_n, snap_d
        rows = init_rows(sim, label)
        sim.n, sim.d = sim2_n, sim2_d
        events += [[label, *e] for e in ser]
        info[label] = {"x": -4.0, "seed": 424242, "t_eq": teq, "pair_creations_examined": tries, "frames": len(ser), "outcome": outcome,
                       "rule": "first pair creation after equilibration" if not need_sep else
                               "first pair creation after equilibration whose charges reach 3 bonds apart"}
        write("fig1_events_initial_%s.csv" % label, ["series", "kind", "id", "sublattice", "pos_x", "pos_y", "d", "vertex_a", "vertex_b", "occupied", "wraps"], rows)
    # saturated side x = +4: a dimer from its creation to its removal
    rng = np.random.default_rng(434343)
    sim = Toggle(L, 4.0, rng)
    teq = max(200.0, 50 * G[4.0]["G_tail"])
    while sim.t < teq:
        sim.step()
    while True:
        snap_n, snap_d, t_start = sim.n.copy(), sim.d.copy(), sim.t
        l, new = sim.step()
        if new == 1:
            break
    ser = [(0, sim.t - t_start, l, 1)]
    k = 0
    while True:
        k += 1
        l2, new2 = sim.step()
        ser.append((k, sim.t - t_start, l2, new2))
        if l2 == l and new2 == 0:
            break
    sim.n, sim.d = snap_n, snap_d
    rows = init_rows(sim, "saturated")
    events += [["saturated", *e] for e in ser]
    info["saturated"] = {"x": 4.0, "seed": 434343, "t_eq": teq, "frames": len(ser), "outcome": "the dimer was removed",
                         "rule": "first dimer creation after equilibration, until that dimer is removed"}
    write("fig1_events_initial_saturated.csv", ["series", "kind", "id", "sublattice", "pos_x", "pos_y", "d", "vertex_a", "vertex_b", "occupied", "wraps"], rows)
    write("fig1_events.csv", ["series", "frame", "time", "link_id", "new_occupied"], events)
    LOG["d2"] = {"L": L, "series": info, "seconds": round(time.time() - t0, 2),
                 "note": "the 8 x 8 window is the whole periodic L = 8 system; link ids follow the L = 8 brick lattice"}


# ---------------- D4 ----------------
def exact_interp():
    T = list(csv.DictReader(open(os.path.join(OUT, "fig2_exact_thermo.csv"))))
    x = np.array([float(r["x"]) for r in T]); lr = np.log([float(r["rho_m"]) for r in T])
    return CubicSpline(x, lr)


def d4():
    F = [r for r in load("T2_fits.csv") if r["section"] == "G_P6prime" and r["L"] == 128 and r["x_max"] == -3 and r["estimator"] == "tail"]
    lnA = {r["c"]: r["value"] for r in F}
    sr = exact_interp()
    rows = []
    for x in np.round(np.arange(-12, -1.9999, 0.05), 10):
        rho = float(np.exp(sr(x)))
        pe = {c: float(P_esc(rho, C_SET[c])) for c in ("geo", "1", "2")}
        gp = {c: np.exp(lnA[c]) * rho / pe[c] * np.exp(4 * abs(x) / 3) for c in pe}
        rows.append([x, rho, pe["geo"], pe["1"], pe["2"], gp["geo"], gp["1"], gp["2"], lnA["geo"], lnA["1"], lnA["2"]])
    write("fig3_G_pred.csv", ["x", "rho_exact", "P_esc_cgeo", "P_esc_c1", "P_esc_c2", "G_pred_cgeo", "G_pred_c1", "G_pred_c2",
                              "lnA_cgeo", "lnA_c1", "lnA_c2"], rows)
    # mobility per carrier
    R = load("T2_G_scaling.csv")
    base = {}
    for L in (32, 64, 128):
        P = [r for r in R if r["L"] == L and r["x"] <= -3 and r["eq_ok"] and r["fs_ok"] and r["len_ok"]]
        ax = np.array([-r["x"] for r in P]); q = np.log([r["sigma_M"] / r["rho_m"] for r in P])
        dq = np.array([np.hypot(r["dsigma_M"] / r["sigma_M"], r["drho_m"] / r["rho_m"]) for r in P])
        w = 1 / dq ** 2
        c0 = np.sum(w * (q + 2 * ax / 3)) / np.sum(w); dc0 = np.sum(w) ** -0.5
        base[L] = (c0, dc0, len(P))
    rows = []
    for r in sorted(R, key=lambda r: (r["L"], r["x"])):
        if r["x"] > 0:
            continue
        s = r["sigma_M"] / r["rho_m"]; e = s * np.hypot(r["dsigma_M"] / r["sigma_M"], r["drho_m"] / r["rho_m"])
        c0 = base[r["L"]][0]
        rows.append([int(r["L"]), r["x"], s, e, int(r["eq_ok"] and r["fs_ok"] and r["len_ok"]), c0, np.exp(c0 - 2 * abs(r["x"]) / 3)])
    write("fig3_mobility.csv", ["L", "x", "sigma_over_rho", "err", "ok", "baseline_ln_C", "baseline_P6a"], rows)
    LOG["d4"] = {"lnA_source": "data/T2_fits.csv section G_P6prime, L = 128, x_max = -3, estimator tail",
                 "baseline": {str(L): {"ln_C": v[0], "d_ln_C": v[1], "n": v[2]} for L, v in base.items()},
                 "baseline_rule": "weighted mean of ln(sigma_M/rho_m) + 2|x|/3 over ok points with x <= -3 (slope fixed at -2/3)"}


# ---------------- D5 ----------------
def wfit(x, y, s):
    x, y, s = map(np.asarray, (x, y, s))
    w = 1 / s ** 2
    A = np.vstack([x, np.ones_like(x)]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    p = cov @ (A.T @ (w * y))
    chi2 = np.sum(w * (y - A @ p) ** 2) / (len(x) - 2)
    sc = max(1.0, np.sqrt(chi2))
    return p[0], np.sqrt(cov[0, 0]) * sc, p[1], np.sqrt(cov[1, 1]) * sc, chi2


def d5():
    T1 = load("T1_pyrochlore_tau.csv")
    P6 = load("T1_P6prime.csv")
    sr = exact_interp()
    rows, fits = [], []
    for H in (2.0, 3.0, 4.0, 5.0):
        Q = sorted([r for r in T1 if r["L"] == 16 and r["H"] == H], key=lambda r: -r["T"])
        for r in Q:
            rows.append([H, r["T"], 1 / r["T"], r["tauN_tail"], r["dtauN_tail"], r["rho_m"], int(r["eq_ok"] and r["fs_ok"] and r["len_ok"])])
        U = [r for r in Q if r["eq_ok"] and r["fs_ok"] and r["len_ok"]]
        iT = np.array([1 / r["T"] for r in U]); tau = np.array([r["tauN_tail"] for r in U]); s = np.array([r["dtauN_tail"] for r in U]) / tau
        Ea, dEa, a, da, chi = wfit(iT, np.log(tau), s)
        row = [H, Ea, dEa, a, da, chi]
        Bh = float(barrier_full(H))
        for cn in ("geo", "geo_rhoTM"):
            pr = [p for p in P6 if p["L"] == 16 and p["H"] == H and p["c"] == cn][0]
            if cn == "geo":
                rho = np.array([r["rho_m"] for r in U]); m = np.ones(len(U), bool)
            else:
                xx = np.array([(H - 6) / r["T"] for r in U]); m = xx >= -12
                rho = np.exp(sr(xx[m]))
            u = pr["lnA"] + np.log(rho / P_esc(rho, C_SET["geo"])) + Bh * iT[m]
            sl, _, ic, _, _ = wfit(iT[m], u, s[m])
            row += [sl, ic, pr["lnA"]]
        fits.append(row)
    write("fig4_arrhenius.csv", ["H", "T", "inv_T", "tauN_tail", "dtauN_tail", "rho_m", "used"], rows)
    write("fig4_arrhenius_fits.csv", ["H", "Ea", "dEa", "intercept", "dintercept", "chi2",
                                      "P6prime_slope_cgeo", "P6prime_intercept_cgeo", "P6prime_lnA_cgeo",
                                      "P6prime_slope_rhoTM", "P6prime_intercept_rhoTM", "P6prime_lnA_rhoTM"], fits)
    L12 = {p["H"]: p for p in P6 if p["L"] == 12 and p["c"] == "geo"}
    out = []
    for p in sorted([p for p in P6 if p["L"] == 16 and p["c"] in ("geo", "geo_rhoTM", "1", "2")], key=lambda p: (p["c"], p["H"])):
        q = L12.get(p["H"])
        out.append([p["H"], p["Ea_meas"], p["dEa_meas"], p["Ea_P6prime"], p["c"], int(p["H"] >= 2),
                    q["Ea_meas"] if q else np.nan, q["dEa_meas"] if q else np.nan])
    write("fig4_Ea_vs_H.csv", ["H", "Ea_meas", "dEa_meas", "Ea_P6prime", "c", "in_scope", "Ea_meas_L12", "dEa_meas_L12"], out)
    LOG["d5"] = {"fit": "weighted least squares of ln tau_N,tail vs 1/T on the used points, slope error scaled by max(1, sqrt(chi2/dof)) (as scripts/fit_T1_Ea.py)",
                 "P6prime_line": "best straight line through lnA + ln(rho/P_esc(rho, c_geo)) + (2 Delta_m + E_hop)/T at the used points; "
                                 "rho = measured rho_m (cgeo) or the exact scaling density at x = (H - 6)/T from fig2_exact_thermo.csv (rhoTM, x >= -12)"}


# ---------------- D6 ----------------
def d6():
    T2 = load("T2_G_scaling.csv"); A = load("T3a_tiafm.csv"); B = load("T3b_tiafm_field.csv"); C = load("T3c_square_ice.csv")
    T3F = list(csv.DictReader(open(os.path.join(D, "T3_fits.csv"))))
    rows = []
    for r in sorted([r for r in T2 if r["L"] == 128 and r["x"] < 0], key=lambda r: -r["x"]):
        rows.append(["spin_ice_honeycomb", 128, -r["x"] / 3, "Delta_m/T", r["G_tail"], r["dG_tail"], "G_tail", int(r["eq_ok"] and r["fs_ok"] and r["len_ok"])])
    for r in sorted([r for r in C if r["L"] == 256], key=lambda r: r["Delta_over_T"]):
        rows.append(["square_ice", 256, r["Delta_over_T"], "Delta/T", r["tauN_tail"], r["dtauN_tail"], "tauN_tail", int(r["eq_ok"] and r["fs_ok"] and r["len_ok"])])
    for r in sorted([r for r in B if r["L"] == 192], key=lambda r: r["delta_over_T"]):
        rows.append(["tiafm_neutral", 192, r["delta_over_T"], "delta/T", r["tauM_tail"], r["dtauM_tail"], "tauM_tail", int(r["eq_ok"] and r["len_ok"])])
    for r in sorted([r for r in A if r["L"] == 96], key=lambda r: -r["T"]):
        ok = int(r["eq_ok"] and r["len_ok"])
        rows.append(["tiafm_height", 96, 1 / r["T"], "J/T", r["taulong_tail"], r["dtaulong_tail"], "taulong_tail", ok])
        rows.append(["tiafm_height", 96, 1 / r["T"], "J/T", r["tauloc_int"], r["dtauloc_int"], "tauloc_int", ok])
    write("fig5_classification.csv", ["model", "L", "energy_over_T", "energy_label", "tau", "dtau", "tau_label", "ok"], rows)
    # fits: slope (stored stage-4 value where one exists) and intercept (same weighted fit, recomputed)
    fits = []
    def add(model, label, pts, stored_slope, stored_err, source, pred, note=""):
        e = np.array([p[0] for p in pts]); t = np.array([p[1] for p in pts]); dt = np.array([p[2] for p in pts])
        sl, dsl, ic, dic, chi = wfit(e, np.log(t), dt / t)
        if stored_slope is not None:
            assert abs(sl - stored_slope) < 1e-9 * max(1, abs(sl)), (model, sl, stored_slope)
        fits.append([model, label, len(pts), sl, dsl, ic, dic, chi, pred, source, note])
    q = [(r["Delta_over_T"], r["tauN_tail"], r["dtauN_tail"]) for r in C if r["L"] == 256 and r["eq_ok"] and r["fs_ok"] and r["len_ok"]]
    st = [r for r in T3F if r["model"] == "square ice" and float(r["L"]) == 256 and r["quantity"] == "E_a/Delta from tauN_tail"][0]
    imp = [r for r in T3F if r["model"] == "square ice" and float(r["L"]) == 256 and r["quantity"].startswith("P6' (E_hop=0, g=1/3, c=sq), tauN_tail")][0]
    add("square_ice", "tauN_tail", q, float(st["value"]), float(st["err"]), "data/T3_fits.csv", float(imp["note"].split("=")[1].split(";")[0]),
        "pred = P6'-implied E_a/Delta (g = 1/3, c = 1/sqrt2)")
    q = [(r["delta_over_T"], r["tauM_tail"], r["dtauM_tail"]) for r in B if r["L"] == 192 and r["eq_ok"] and r["len_ok"] and r["delta_over_T"] >= 3]
    st = [r for r in T3F if r["model"] == "TIAFM h=6+delta" and float(r["L"]) == 192 and r["quantity"] == "d ln tau_M_tail / d(delta/T), delta/T >= 3"][0]
    add("tiafm_neutral", "tauM_tail", q, float(st["value"]), float(st["err"]), "data/T3_fits.csv", 0.0, "dilute points delta/T >= 3")
    for lab, qn in (("taulong_tail", "E_a of taulong_tail (slope vs 1/T, units of J)"), ("tauloc_int", "E_a of tauloc_int (slope vs 1/T, units of J)")):
        q = [(1 / r["T"], r[lab], r["d" + lab]) for r in A if r["L"] == 96 and r["eq_ok"] and r["len_ok"]]
        st = [r for r in T3F if r["model"] == "TIAFM h=0" and float(r["L"]) == 96 and r["quantity"] == qn][0]
        add("tiafm_height", lab, q, float(st["value"]), float(st["err"]), "data/T3_fits.csv", 0.0)
    q = [(-r["x"] / 3, r["G_tail"], r["dG_tail"]) for r in T2 if r["L"] == 128 and r["x"] <= -3 and r["eq_ok"] and r["fs_ok"] and r["len_ok"]]
    rho = np.array([r["rho_m"] for r in T2 if r["L"] == 128 and r["x"] <= -3 and r["eq_ok"] and r["fs_ok"] and r["len_ok"]])
    ax = np.array([3 * p[0] for p in q])
    lnA = [r for r in load("T2_fits.csv") if r["section"] == "G_P6prime" and r["L"] == 128 and r["x_max"] == -3 and r["estimator"] == "tail" and r["c"] == "geo"][0]["value"]
    u = lnA + np.log(rho / P_esc(rho)) + 4 * ax / 3
    s_pred = np.polyfit(ax / 3, u, 1)[0]
    add("spin_ice_honeycomb", "G_tail", q, None, None, "new descriptive fit for the figure (stage-4 plateau range x <= -3, L = 128; not used for any verdict)",
        s_pred, "pred = slope of the P6' curve (c_geo) on the same points, in units of Delta_m")
    write("fig5_fits.csv", ["model", "tau_label", "n", "slope", "dslope", "intercept", "dintercept", "chi2", "pred_slope", "source", "note"], fits)
    rows = []
    for r in sorted([r for r in C if r["L"] == 256], key=lambda r: r["Delta_over_T"]):
        s = r["sigma_M"] / r["rho_m"]
        rows.append(["square_ice", 256, r["Delta_over_T"], "Delta/T", s, s * np.hypot(r["dsigma_M"] / r["sigma_M"], r["drho_m"] / r["rho_m"]), int(r["eq_ok"] and r["fs_ok"] and r["len_ok"])])
    for r in sorted([r for r in T2 if r["L"] == 128 and r["x"] < 0], key=lambda r: -r["x"]):
        s = r["sigma_M"] / r["rho_m"]
        rows.append(["spin_ice_honeycomb", 128, -r["x"] / 3, "Delta_m/T", s, s * np.hypot(r["dsigma_M"] / r["sigma_M"], r["drho_m"] / r["rho_m"]), int(r["eq_ok"] and r["fs_ok"] and r["len_ok"])])
    write("fig5_mobility.csv", ["model", "L", "energy_over_T", "energy_label", "sigma_over_rho", "err", "ok"], rows)
    rows = [[r["T"], int(r["L"]), r["taulong_tail"], r["dtaulong_tail"], r["taulong_int"], r["dtaulong_int"], int(r["eq_ok"] and r["len_ok"])]
            for r in sorted(A, key=lambda r: (r["T"], r["L"]))]
    write("fig5_height_size.csv", ["T", "L", "taulong_tail", "dtaulong_tail", "taulong_int", "dtaulong_int", "ok"], rows)


# ---------------- D7 ----------------
def d7():
    Z = load("T4_zeta.csv")
    TF = [r for r in load("T2_tau_full.csv") if r["L"] == 128 and r["ok"]]
    TF.sort(key=lambda r: r["x"])
    sx = np.array([r["x"] for r in TF])
    stf = CubicSpline(sx, np.log([r["tau_full"] for r in TF])); sde = CubicSpline(sx, [r["dtau_full"] / r["tau_full"] for r in TF])
    x = np.array([z["x"] for z in Z]); zg = np.array([z["zeta_per_vertex"] for z in Z]); v = np.array([z["var_nd_per_vertex"] for z in Z])
    S = np.array([z["S"] for z in Z])
    zd = 4 / 9 * v * np.exp(stf(x)); dzd = zd * np.abs(sde(x))
    i0 = int(np.argmin(np.abs(x)))
    sq = np.sqrt(zd)
    cum = np.zeros_like(x)
    for i in range(i0 + 1, len(x)):
        cum[i] = cum[i - 1] + 0.5 * (sq[i] + sq[i - 1]) * (x[i] - x[i - 1])
    for i in range(i0 - 1, -1, -1):
        cum[i] = cum[i + 1] + 0.5 * (sq[i] + sq[i + 1]) * (x[i + 1] - x[i])
    write("fig6_zeta.csv", ["x", "zeta_Gint", "zeta_def", "dzeta_def", "S_per_vertex", "cumL_from0"],
          [[a, b, c, d, e, f] for a, b, c, d, e, f in zip(x, zg, zd, dzd, S, cum)])
    P = json.load(open(os.path.join(D, "T4_plan.json")))
    rows = []
    for name in ("sat", "plat", "pair"):
        xe = P["series"][name]["x_end"]
        m = (x >= min(0, xe) - 1e-9) & (x <= max(0, xe) + 1e-9)
        xs, cs = x[m], cum[m]
        if xe < 0:
            xs, cs = xs[::-1], cs[::-1]
        # append the exact end point if it is not on the grid
        if abs(xs[-1] - xe) > 1e-9:
            ce = cs[-1] + 0.5 * (np.sqrt(4 / 9 * np.interp(xe, x, v) * np.exp(stf(xe))) + sq[m][-1 if xe > 0 else 0]) * abs(xe - xs[-1])
            xs = np.append(xs, xe); cs = np.append(cs, ce)
        Ltot = cs[-1]
        for s in np.linspace(0, 1, 101):
            rows.append([name, s, float(np.interp(s * Ltot, cs, xs)), Ltot])
    write("fig6_protocols.csv", ["series", "s", "x", "L_def_per_vertex"], rows)
    R = [r for r in load("T4_runs_refined.csv") if r["L"] == 128]
    o = {"sat": 0, "plat": 1, "pair": 2}
    rows = []
    for r in sorted(R, key=lambda r: (o[r["series"]], r["protocol"], r["r_equiv"])):
        b = r["dF_used"]
        rows.append([r["series"], r["protocol"], r["r_equiv"], r["tau_tot"], r["Sigma_" + b], r["dSigma_" + b], r["Sigma_pred_Gint"],
                     r["Sigma_pred_def"], r["ratio_def"], r["dratio_def"], r["fdt_" + b]])
    write("fig6_runs.csv", ["series", "protocol", "r", "tau_tot", "Sigma", "dSigma", "Sigma_pred_Gint", "Sigma_pred_def", "ratio_def", "dratio_def", "fdt"], rows)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {"d1": d1, "d2": d2, "d4": d4, "d5": d5, "d6": d6, "d7": d7}
    for k in (steps if which == "all" else [which]):
        steps[k]()
    p = os.path.join(OUT, "stage5_log.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(LOG)
    json.dump(old, open(p, "w"), indent=1, default=float)
