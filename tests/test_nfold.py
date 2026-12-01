"""Stage-4 unit tests: the continuous-time (n-fold way) codes reproduce the stage-3 reference values
(table in docs/stage4_request.md, section 2) and the dynamics of the discrete Glauber codes."""
import os, sys, subprocess
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from corr import run_binary, combine, jackknife, tau_int  # noqa: E402

PY = os.path.join(ROOT, "bin", "pyrochlore_111_nfold")
HC = os.path.join(ROOT, "bin", "honeycomb_md_nfold")


def test_pyrochlore_nfold_magnetisation():
    s, _ = run_binary([PY, 6, 0.3, 6, 200, 2000, 1, 1, 1])          # H = H_c, start saturated
    assert abs(s["m"] - 0.40) < 0.01
    s, _ = run_binary([PY, 3, 0.3, 6, 200, 2000, 1, 2, 0])          # plateau, start kagome ice
    assert abs(s["m"] - 1 / 3) < 0.005
    s, _ = run_binary([PY, 3, 0.3, 6, 2e5, 2e4, 1, 3, 1])           # plateau, start saturated (tau ~ 1e4)
    assert abs(s["m"] - 1 / 3) < 0.005


@pytest.mark.parametrize("x,p_ref,tol", [(0, 0.200, 0.002), (4, 0.0521, 0.0005), (-6, 0.3141, 0.0005)])
def test_honeycomb_nfold_dimer_density(x, p_ref, tol):
    ps = [run_binary([HC, x, 32, 500, 20000, 1, seed, seed % 2])[0]["p"] for seed in range(4)]
    assert abs(np.mean(ps) - p_ref) < tol


def _G(x, tmeas, dt, n):
    tabs = [run_binary([HC, x, 32, tmeas / 10, tmeas, dt, s, s % 2])[1]["M"] for s in range(n)]
    (g,), (dg,) = jackknife(tabs, tau_int)
    return g, dg


def test_G_minus4():
    g, dg = _G(-4, 20000, 0.1, 8)
    assert abs(g - 5.0) < 0.5


@pytest.mark.xfail(strict=True, reason="stage-3 G(0) = 0.665 is a single L = 32 run; an ensemble of the same "
                   "discrete code gives 0.563 +- 0.008 (see docs/stage4_report.md, T0)")
def test_G0_stage3_table():
    g, dg = _G(0, 3000, 0.1, 16)
    assert abs(g - 0.66) < 0.05


def test_G0_matches_discrete_glauber_ensemble():
    """tau_int at x = 0 from the n-fold code (16 replicas) vs 12 runs of the discrete Glauber code (same estimator)."""
    g, dg = _G(0, 3000, 0.1, 16)
    old = []
    for s in range(12):
        out = subprocess.run([os.path.join(ROOT, "bin", "honeycomb_md_glauber"), "0", "32", "3000", "0.1", "40", str(100 + s)],
                             capture_output=True, text=True, check=True).stdout.split("\n")
        a = np.array([list(map(float, l.split())) for l in out[1:] if l])
        old.append(tau_int(a[:, 0], a[:, 1]))
    m, e = np.mean(old), np.std(old, ddof=1) / np.sqrt(len(old))
    assert abs(g - m) < 3 * np.hypot(dg, e)


def test_pyrochlore_nfold_matches_discrete_glauber():
    """C_N(t) and rho_m at H = 3, T = 0.5, L = 6: n-fold vs discrete Glauber (8 runs each)."""
    H, T, L, tm = 3, 0.5, 6, 20000
    new = [run_binary([PY, H, T, L, 2000, tm, 1, s, s % 2]) for s in range(8)]
    t, Cn = combine([tb["N"] for _, tb in new])
    rho_new = np.mean([s["rho"] for s, _ in new])
    Co, rho_old = [], []
    for s in range(8):
        out = subprocess.run([os.path.join(ROOT, "bin", "pyrochlore_111_glauber"), *map(str, [H, T, L, tm, 1, 40, 200 + s])],
                             capture_output=True, text=True, check=True).stdout.split("\n")
        rho_old.append(float(out[0].split()[3]))
        Co.append(np.array([list(map(float, l.split())) for l in out[1:] if l])[:, 2])
    Co = np.mean(Co, axis=0)
    assert abs(rho_new - np.mean(rho_old)) < 0.002
    for lag in (1, 4, 16):
        assert abs(Cn[np.argmin(abs(t - lag))] - Co[lag]) < 0.03
