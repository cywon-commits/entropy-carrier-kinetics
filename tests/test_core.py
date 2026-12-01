"""Unit tests: the code must reproduce the stage-3 exact and analytic values."""
import os, sys, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from husimi import solve, scaling, Ea_prediction  # noqa: E402
from transfer_matrix_honeycomb import entropy_per_vertex  # noqa: E402


def test_entropy_peak_at_Hc():
    S, rho, p = scaling(0.0)
    assert abs(S - np.log(16 / 5) / 4) < 1e-12
    assert abs(rho - 0.4) < 1e-12 and abs(p - 0.2) < 1e-12
    xs = np.linspace(-6, 6, 1201)
    assert abs(xs[np.argmax([scaling(x)[0] for x in xs])]) < 1e-9


def test_plateau_limits():
    S, rho, p = scaling(-60.0)  # approach is slow: S - S_KI ~ rho_m ln(1/rho_m)
    assert abs(S - np.log(4 / 3) / 4) < 1e-6 and abs(p - 1 / 3) < 1e-6


def test_scaling_matches_full_husimi():
    for x in [-6, -2, 0, 2, 6]:
        S, P, _ = solve(6 + 0.1 * x, 0.1)
        assert abs(S - scaling(x)[0]) < 1e-4
        assert abs(P[0] - scaling(x)[1]) < 1e-4


def test_barrier_prediction():
    assert abs(Ea_prediction(3.0) - 22 / 7) < 1e-12
    assert abs(Ea_prediction(0.0) - 2.0) < 1e-12


def test_monomer_dimer_transfer_matrix():
    # W = 8 is within 1e-4 of the converged 0.58170; Bethe gives ln(16/5)/2 = 0.58158
    assert abs(entropy_per_vertex(8, True) - 0.58170) < 2e-4


def _run(binary, *args):
    out = subprocess.run([os.path.join(ROOT, "bin", binary), *map(str, args)],
                         capture_output=True, text=True, check=True).stdout
    return out.split("\n")[0].split()


def test_pyrochlore_equilibrium():
    first = _run("pyrochlore_111_glauber", 6, 0.3, 6, 2000, 2, 4, 1)
    assert abs(float(first[1]) - 0.4) < 0.01        # m(H_c) -> 2/5 of a full moment / 2
    first = _run("pyrochlore_111_glauber", 3, 0.3, 6, 2000, 2, 4, 2)
    assert abs(float(first[1]) - 1 / 3) < 0.01      # kagome-ice plateau


def test_honeycomb_equilibrium():
    first = _run("honeycomb_md_glauber", 0, 32, 2000, 0.5, 4, 1)
    assert abs(float(first[1]) - 0.2) < 0.005
