"""Stage-4 T4 input: exact thermodynamics of the honeycomb monomer-dimer (scaling) model from the strip
transfer matrix (src/tm_monomer_dimer.py): f = ln Z/N_v, n_d = <N_d>/N_v, v = Var(N_d)/N_v and the entropy per
vertex S(x) on x in [-6, 6] (step 0.25) for W = 16, 18, and W = 20 on x in [-6, -3] (step 0.5) as a check.
Writes data/exact_thermo.csv."""
import os, sys, csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from tm_monomer_dimer import thermo  # noqa: E402

JOBS = [(W, float(x)) for W in (16, 18) for x in np.arange(-6, 6.001, 0.25)] + [(20, float(x)) for x in np.arange(-6, -2.999, 0.5)]


def job(a):
    W, x = a
    return (W, x, *thermo(W, x))


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        res = sorted(ex.map(job, sorted(JOBS, key=lambda a: -a[0])), key=lambda r: (r[0], r[1]))
    with open(os.path.join(ROOT, "data", "exact_thermo.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["W", "x", "f", "n_d", "var_nd", "S"]); w.writerows(res)
    print("done", len(res))
