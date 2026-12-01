"""Square ice (six-vertex model, all six weights 1): monopole exponent from the conformal gap of the row
transfer matrix on a cylinder of circumference W (stage-4 T3 c: g of square ice, fixed before the fits).

State: W vertical arrows on the bonds crossing a horizontal cut (bit = 1: arrow up).  A row of vertices is
applied vertex by vertex; the horizontal arrow on the wrap bond is enumerated.  Ice rule: two arrows in,
two out.  The number of up arrows n is conserved; a monopole (3 in, 1 out) changes it by 1.

    f      = ln Lambda_0 / W                        (Lieb: (3/2) ln(4/3) = 0.431523)
    x_m(W) = W ln(Lambda_0 / Lambda_1) / (2 pi)    (n = W/2 vs n = W/2 + 1; isotropic lattice, spacing 1)
    g      = 2 x_m                                   (monopole pair correlation ~ r^-g)
"""
import numpy as np
from math import comb
from scipy.sparse.linalg import LinearOperator, eigs


def _row(v, W):
    n = 1 << W
    masks = np.arange(n)
    out = np.zeros(n)
    for hw in (0, 1):                 # horizontal arrow on the wrap bond: 1 = pointing right (+x)
        cur = np.zeros((2, n))        # cur[h, mask]: h = arrow on the bond entering vertex c from the left
        cur[hw] = v
        for c in range(W):
            nxt = np.zeros((2, n))
            bit = 1 << c
            up_in = (masks & bit) != 0                # arrow below vertex points up = into the vertex
            for h in (0, 1):
                a = cur[h]
                n_in0 = up_in.astype(int) + h          # in from below and from the left
                # choose outgoing: above arrow (up = out), right arrow (right = out); in-count must be 2
                for au in (0, 1):
                    for ar in (0, 1):
                        nin = n_in0 + (1 - au) + (1 - ar)
                        sel = nin == 2
                        tgt = (masks[sel] & ~bit) | (bit if au else 0)
                        nxt[ar][tgt] += a[sel]
            cur = nxt
        out += cur[hw]                # the wrap arrow must close consistently
    return out


def sector_operator(W, nup):
    n = 1 << W
    idx = np.array([m for m in range(n) if bin(m).count("1") == nup])
    def mv(x):
        v = np.zeros(n); v[idx] = np.real(np.asarray(x)).ravel()
        return _row(v, W)[idx]
    return LinearOperator((len(idx), len(idx)), matvec=mv, dtype=float)


def lead(W, nup):
    return abs(eigs(sector_operator(W, nup), k=1, which="LM", tol=1e-13)[0][0])


def gap_exponent(W):
    l0, l1 = lead(W, W // 2), lead(W, W // 2 + 1)
    return np.log(l0) / W, W * np.log(l0 / l1) / (2 * np.pi)
