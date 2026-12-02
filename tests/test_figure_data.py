"""Stage-5 checks of figures/data (docs/stage5_data_request.md, D8): row counts, column names, and agreement of the
extracted values with the stage-4 source files."""
import os, csv
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FD = os.path.join(ROOT, "figures", "data")
D = os.path.join(ROOT, "data")


def rd(path):
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        return head, [dict(zip(head, row)) for row in r]


EXPECT = {
    "fig1_snapshot_vertices.csv": (["x", "vertex_id", "sublattice", "pos_x", "pos_y", "d"], 5 * 24 * 24),
    "fig1_snapshot_links.csv": (["x", "link_id", "vertex_a", "vertex_b", "occupied", "wraps"], 5 * 24 * 24 * 3 // 2),
    "fig1_events.csv": (["series", "frame", "time", "link_id", "new_occupied"], None),
    "fig2_exact_thermo.csv": (["x", "S_per_vertex", "rho_m", "n_d", "var_nd_per_vertex", "f_per_vertex", "W_used", "err_S", "err_rho"], 241),
    "fig3_G_pred.csv": (["x", "rho_exact", "P_esc_cgeo", "P_esc_c1", "P_esc_c2", "G_pred_cgeo", "G_pred_c1", "G_pred_c2",
                         "lnA_cgeo", "lnA_c1", "lnA_c2"], 201),
    "fig3_mobility.csv": (["L", "x", "sigma_over_rho", "err", "ok", "baseline_ln_C", "baseline_P6a"], 3 * 15),
    "fig4_arrhenius.csv": (["H", "T", "inv_T", "tauN_tail", "dtauN_tail", "rho_m", "used"], 28),
    "fig4_arrhenius_fits.csv": (["H", "Ea", "dEa", "intercept", "dintercept", "chi2", "P6prime_slope_cgeo", "P6prime_intercept_cgeo",
                                 "P6prime_lnA_cgeo", "P6prime_slope_rhoTM", "P6prime_intercept_rhoTM", "P6prime_lnA_rhoTM"], 4),
    "fig4_Ea_vs_H.csv": (["H", "Ea_meas", "dEa_meas", "Ea_P6prime", "c", "in_scope", "Ea_meas_L12", "dEa_meas_L12"], 4 * 14),
    "fig5_classification.csv": (["model", "L", "energy_over_T", "energy_label", "tau", "dtau", "tau_label", "ok"], 14 + 5 + 8 + 12),
    "fig5_fits.csv": (["model", "tau_label", "n", "slope", "dslope", "intercept", "dintercept", "chi2", "pred_slope", "source", "note"], 5),
    "fig5_mobility.csv": (["model", "L", "energy_over_T", "energy_label", "sigma_over_rho", "err", "ok"], 5 + 14),
    "fig5_height_size.csv": (["T", "L", "taulong_tail", "dtaulong_tail", "taulong_int", "dtaulong_int", "ok"], 18),
    "fig6_zeta.csv": (["x", "zeta_Gint", "zeta_def", "dzeta_def", "S_per_vertex", "cumL_from0"], 1201),
    "fig6_protocols.csv": (["series", "s", "x", "L_def_per_vertex"], 303),
    "fig6_runs.csv": (["series", "protocol", "r", "tau_tot", "Sigma", "dSigma", "Sigma_pred_Gint", "Sigma_pred_def", "ratio_def",
                       "dratio_def", "fdt"], 42),
}


@pytest.mark.parametrize("name", sorted(EXPECT))
def test_columns_and_rows(name):
    head, rows = rd(os.path.join(FD, name))
    cols, n = EXPECT[name]
    assert head == cols
    if n is not None:
        assert len(rows) == n
    assert len(rows) > 0


def test_manifest_lists_every_file():
    text = open(os.path.join(FD, "MANIFEST.md")).read()
    for f in os.listdir(FD):
        if f.endswith(".csv"):
            assert f in text, f


def test_snapshots_are_matchings():
    _, V = rd(os.path.join(FD, "fig1_snapshot_vertices.csv"))
    _, Lk = rd(os.path.join(FD, "fig1_snapshot_links.csv"))
    for x in ("-6", "-3", "0", "3", "6"):
        d = {}
        for r in Lk:
            if r["x"] == x and r["occupied"] == "1":
                for v in (r["vertex_a"], r["vertex_b"]):
                    d[v] = d.get(v, 0) + 1
        assert max(d.values()) == 1
        vd = {r["vertex_id"]: int(r["d"]) for r in V if r["x"] == x}
        assert all(vd[v] == 1 for v in d) and sum(vd.values()) == len(d)


def test_exact_thermo_matches_stage4_at_x0():
    _, F = rd(os.path.join(FD, "fig2_exact_thermo.csv"))
    _, E = rd(os.path.join(D, "exact_thermo.csv"))
    a = [r for r in F if float(r["x"]) == 0.0][0]
    b = [r for r in E if r["W"] == "18" and float(r["x"]) == 0.0][0]
    for k1, k2 in (("f_per_vertex", "f"), ("n_d", "n_d"), ("var_nd_per_vertex", "var_nd"), ("S_per_vertex", "S")):
        assert abs(float(a[k1]) - float(b[k2])) < 1e-6, k1
    for xv in (-6.0, -4.0, 2.0, 6.0):           # other shared grid points
        a = [r for r in F if float(r["x"]) == xv][0]
        b = [r for r in E if r["W"] == ("20" if xv == -6.0 else "18") and float(r["x"]) == xv][0]
        assert abs(float(a["S_per_vertex"]) - float(b["S"])) < 1e-6
    a = [r for r in F if float(r["x"]) == 0.0][0]
    assert abs(float(a["S_per_vertex"]) - 0.58170) < 1e-5 and abs(float(a["rho_m"]) - 0.39949) < 1e-5


def test_G_pred_amplitudes_match_T2_fits():
    _, G = rd(os.path.join(FD, "fig3_G_pred.csv"))
    _, F = rd(os.path.join(D, "T2_fits.csv"))
    for c, col in (("geo", "lnA_cgeo"), ("1", "lnA_c1"), ("2", "lnA_c2")):
        f = [r for r in F if r["section"] == "G_P6prime" and float(r["L"]) == 128 and float(r["x_max"]) == -3
             and r["estimator"] == "tail" and r["c"] == c][0]
        assert all(float(r[col]) == pytest.approx(float(f["value"]), rel=1e-9) for r in G)


def test_classification_values_match_sources():
    _, C = rd(os.path.join(FD, "fig5_classification.csv"))
    _, T2 = rd(os.path.join(D, "T2_G_scaling.csv"))
    _, Sq = rd(os.path.join(D, "T3c_square_ice.csv"))
    _, Tb = rd(os.path.join(D, "T3b_tiafm_field.csv"))
    _, Ta = rd(os.path.join(D, "T3a_tiafm.csv"))
    for r in C:
        e, t = float(r["energy_over_T"]), float(r["tau"])
        if r["model"] == "spin_ice_honeycomb":
            s = [q for q in T2 if float(q["L"]) == 128 and abs(-float(q["x"]) / 3 - e) < 1e-9][0]; v = float(s["G_tail"])
        elif r["model"] == "square_ice":
            s = [q for q in Sq if float(q["L"]) == 256 and float(q["Delta_over_T"]) == e][0]; v = float(s["tauN_tail"])
        elif r["model"] == "tiafm_neutral":
            s = [q for q in Tb if float(q["L"]) == 192 and float(q["delta_over_T"]) == e][0]; v = float(s["tauM_tail"])
        else:
            s = [q for q in Ta if float(q["L"]) == 96 and abs(1 / float(q["T"]) - e) < 1e-9][0]; v = float(s[r["tau_label"]])
        assert t == pytest.approx(v, rel=1e-9)


def test_dissipation_values_match_sources():
    _, R = rd(os.path.join(FD, "fig6_runs.csv"))
    _, S = rd(os.path.join(D, "T4_runs_refined.csv"))
    for r in R:
        s = [q for q in S if q["series"] == r["series"] and q["protocol"] == r["protocol"] and float(q["L"]) == 128
             and float(q["r_equiv"]) == float(r["r"])][0]
        b = s["dF_used"]
        for k1, k2 in (("Sigma", "Sigma_" + b), ("Sigma_pred_Gint", "Sigma_pred_Gint"), ("Sigma_pred_def", "Sigma_pred_def"),
                       ("ratio_def", "ratio_def"), ("fdt", "fdt_" + b)):
            assert float(r[k1]) == pytest.approx(float(s[k2]), rel=1e-9)
    _, Z = rd(os.path.join(FD, "fig6_zeta.csv"))
    _, Z0 = rd(os.path.join(D, "T4_zeta.csv"))
    for a, b in zip(Z, Z0):
        assert float(a["x"]) == pytest.approx(float(b["x"])) and float(a["zeta_Gint"]) == pytest.approx(float(b["zeta_per_vertex"]), rel=1e-9)
    _, P = rd(os.path.join(FD, "fig6_protocols.csv"))
    ends = {r["series"]: float(r["x"]) for r in P if float(r["s"]) == 1.0}
    assert ends["sat"] == pytest.approx(6.0) and ends["plat"] == pytest.approx(-6.0) and ends["pair"] == pytest.approx(3.7180842, abs=1e-6)
