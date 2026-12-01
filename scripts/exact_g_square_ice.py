"""Square-ice monopole exponent g = 2 x_m from the six-vertex transfer matrix (src/tm_six_vertex.py),
W = 4, 6, ..., 18, extrapolated with g(W) = g_inf + a/W^2 (+ b/W^4) on the last points.
Fixed before the T3 square-ice fits.  Writes data/exact_g_square_ice.csv."""
import os, sys, csv
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from tm_six_vertex import gap_exponent  # noqa: E402

rows = []
for W in range(4, 19, 2):
    f, x = gap_exponent(W)
    rows.append([W, f, x, 2 * x]); print(W, f, 2 * x, flush=True)
R = np.array(rows)
W, g = R[:, 0], R[:, 3]
m = W >= 10
c1 = np.polyfit(1 / W[m] ** 2, g[m], 1)
c2 = np.polyfit(1 / W[m] ** 2, g[m], 2)
fW = np.polyfit(1 / W[m] ** 2, R[m, 1], 1)
with open(os.path.join(ROOT, "data", "exact_g_square_ice.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["W", "f_per_vertex", "x_m", "g"]); w.writerows(rows)
    w.writerow(["inf (a/W^2)", fW[1], c1[1] / 2, c1[1]]); w.writerow(["inf (a/W^2 + b/W^4)", "", c2[2] / 2, c2[2]])
print("g_inf", c1[1], c2[2], "f_inf", fW[1], "Lieb", 1.5 * np.log(4 / 3))
