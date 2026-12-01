"""Husimi (Bethe) solution of [111]-field nearest-neighbour spin ice.

Kagome layers with pinned apical spins map to a vertex model on the honeycomb
lattice: vertex = tetrahedron, link = basal (kagome) spin, dimer = basal spin
pointing out of its up tetrahedron.  Units: J = J_eff = 1.

    vertex energies  eps_d = (0, -2J, 0, 6J)   (d = number of dimers)
    dimer cost       mu    = 2H/3
    saturation field H_c   = 6J,   monopole gap Delta_m = (H_c - H)/3

solve(H, T)  : full self-consistent Husimi solution (all d = 0..3)
scaling(x)   : T << J limit, d in {0, 1}; x = (H - H_c)/T  (predictions P2)
"""
import numpy as np
from scipy.optimize import brentq

EPS = np.array([0.0, -2.0, 0.0, 6.0])
HC = 6.0


def solve(H, T):
    """Return (S per pyrochlore spin, vertex distribution P(d), dimer density p)."""
    b = 1.0 / T
    a = np.exp(-b * (EPS - EPS[1]))
    z = np.exp(-b * 2.0 * H / 3.0)
    f = lambda y: y * (a[0] + 2 * a[1] * y + a[2] * y * y) - z * (a[1] + 2 * a[2] * y + a[3] * y * y)
    y = np.exp(brentq(lambda t: f(np.exp(t)), -300, 300))
    C = np.array([1, 3, 3, 1])
    w = a * C * y ** np.arange(4)
    P = w / w.sum()
    p = y * y / (z + y * y)
    pi = P / C
    Hv = -(C * np.where(pi > 0, pi * np.log(pi + 1e-300), 0.0)).sum()
    Hl = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    S = (2 * Hv - 3 * Hl) / 4.0  # per pyrochlore spin; apical spins frozen
    return S, P, p


def scaling(x):
    """Scaling limit. Returns (S per spin, monopole density rho_m, dimer density p)."""
    zeta = np.exp(-2.0 * x / 3.0)
    eta = (-1.0 + np.sqrt(1.0 + 8.0 * zeta)) / 4.0
    p = eta / (1.0 + 3.0 * eta)
    S = (-2 * (1 - 3 * p) * np.log(1 - 3 * p) - 3 * p * np.log(p) + 3 * (1 - p) * np.log(1 - p)) / 4.0
    return S, 1.0 / (1.0 + 3.0 * eta), p


# backward-compatible name used by the figure script
scal = scaling


def Ea_prediction(H, Hc=HC):
    """Relaxation barrier P6: (8/7) Delta_m + min(2 Delta_m, 2H/3); 3D zero-field value 2J at H = 0."""
    H = np.asarray(H, dtype=float)
    Dm = (Hc - H) / 3.0
    E = 8.0 / 7.0 * Dm + np.minimum(2.0 * Dm, 2.0 * H / 3.0)
    return np.where(H == 0, 2.0, E)


if __name__ == "__main__":
    print("Pauling (1/2)ln(3/2)      =", 0.5 * np.log(1.5))
    print("kagome ice, Bethe ln(4/3)/4 =", np.log(4 / 3) / 4, "(exact 0.0808)")
    print("H_c peak, Bethe ln(16/5)/4  =", np.log(16 / 5) / 4)
    for T in [0.3, 0.15, 0.08]:
        for x in [-6, -2, 0, 2, 6]:
            S, P, p = solve(HC + x * T, T)
            Ss, rho, _ = scaling(x)
            print(f"T={T} x={x:+}: S={S:.4f} scaling={Ss:.4f} | rho_m={P[0]:.4f} scaling={rho:.4f} | P(d=2)={P[2]:.1e}")
