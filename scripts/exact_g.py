"""Stage-4 item 1a: exponent g of the monomer pair correlation at zero monomer density, exactly.

Two test monomers (one A, one B) on the honeycomb dimer model; Z2(r)/Z0 from Kasteleyn determinants
(src/kasteleyn_monomers.py, checked against brute-force enumeration).  Geometry: cylinder of
circumference W columns (l = W sqrt3/2 in bond lengths), H = 2W rows, flux W/6 (isotropic liquid),
monomers in the middle row.  Separations around the cylinder (odd d, log-spaced in [1, W/2 - 1]) and
along the axis (odd k, log-spaced in [1, 0.45 H]).

Fit (fixed before the calculation): ln(Z2/Z0) = const - g ln|(l/pi) sin(pi (dx + i dy)/l)| (the
conformal two-point form on a cylinder), separately for the two directions, on points with Euclidean
distance r >= r_min (r_min = 4 and 8; along the axis also dy <= l).  Size extrapolation of g(W):
g(W) = g_inf + a/W and g_inf + a/W^2.
Writes data/exact_g_pairs.csv, data/exact_g_fits.csv.
"""
import os, sys, csv
import numpy as np
from scipy.sparse.linalg import splu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kasteleyn_monomers import Region, pair_ratio  # noqa: E402

WS = [48, 96, 192, 384]


def oddlog(lo, hi, n=28):
    v = sorted({int(round(x)) | 1 for x in np.geomspace(lo, hi, n)})
    return [d for d in v if lo <= d <= hi]


def main():
    pairs, fits = [], []
    for W in WS:
        H = 2 * W
        reg = Region(H, W, periodic=True, flux=W // 6)
        lu0 = splu(reg.K())
        r0 = W
        c0 = 0 if (r0, 0) in reg.A else 1
        l = W * np.sqrt(3) / 2
        for direction, seps in (("around", oddlog(1, W // 2 - 1)), ("axis", oddlog(1, int(0.9 * H / 2)))):
            for d in seps:
                vert = direction == "axis"
                b = (r0 + d, c0) if vert else (r0, c0 + d)
                dv = Region.pos(b) - Region.pos((r0, c0))
                C = pair_ratio(reg, r0, c0, d, lu0, vertical=vert)
                rc = abs(l / np.pi * np.sin(np.pi * (dv[0] + 1j * dv[1]) / l))
                pairs.append([W, H, direction, d, dv[0], dv[1], float(np.hypot(*dv)), rc, C])
        print("W =", W, "seam", reg.seam, "done", flush=True)
    with open(os.path.join(ROOT, "data", "exact_g_pairs.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["W", "H", "direction", "sep_index", "dx", "dy", "r", "r_conformal", "Z2_over_Z0"]); w.writerows(pairs)
    P = np.array([[p[0], 0 if p[2] == "around" else 1, p[5], p[6], p[7], p[8]] for p in pairs])
    for direction in (0, 1):
        for rmin in (4, 8):
            gs = []
            for W in WS:
                l = W * np.sqrt(3) / 2
                m = (P[:, 0] == W) & (P[:, 1] == direction) & (P[:, 3] >= rmin) & (P[:, 5] > 0)
                if direction == 1:
                    m &= np.abs(P[:, 2]) <= l
                if m.sum() < 3:
                    continue
                c = np.polyfit(np.log(P[m, 4]), np.log(P[m, 5]), 1)
                res = np.log(P[m, 5]) - np.polyval(c, np.log(P[m, 4]))
                gs.append((W, -c[0]))
                fits.append({"direction": "around" if direction == 0 else "axis", "r_min": rmin, "W": W, "n": int(m.sum()),
                             "g": -c[0], "rms_resid": float(np.sqrt(np.mean(res ** 2))), "extrapolation": ""})
            Wv = np.array([x[0] for x in gs], float); gv = np.array([x[1] for x in gs])
            for lab, xx in (("a/W", 1 / Wv), ("a/W^2", 1 / Wv ** 2)):
                c, cov = np.polyfit(xx, gv, 1, cov=True) if len(Wv) > 2 else (np.polyfit(xx, gv, 1), np.zeros((2, 2)))
                fits.append({"direction": "around" if direction == 0 else "axis", "r_min": rmin, "W": np.inf, "n": len(Wv),
                             "g": c[1], "rms_resid": float(np.sqrt(cov[1, 1])), "extrapolation": lab})
    with open(os.path.join(ROOT, "data", "exact_g_fits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(fits[0].keys())); w.writeheader(); w.writerows(fits)
    for r in fits:
        print("%-6s r_min=%d W=%5s n=%3d g=%.5f %s %s" % (r["direction"], r["r_min"], r["W"], r["n"], r["g"],
              ("rms resid %.2e" % r["rms_resid"]) if not r["extrapolation"] else ("+- %.5f" % r["rms_resid"]), r["extrapolation"]))


if __name__ == "__main__":
    main()
