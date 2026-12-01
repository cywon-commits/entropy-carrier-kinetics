"""Exact monomer density of the honeycomb monomer-dimer model (scaling model of T2) by a strip
transfer matrix (stage-4 item 1b).

Model: matchings of the honeycomb (brick) lattice, weight zeta per dimer, monomers weight 1,
zeta = exp(-2x/3) (beta dE(on) = 2x/3 in src/honeycomb_md_nfold.c).  Cylinder of W columns (W even,
periodic), rows as in the brick representation: vertex (r, c) has an up link if (r + c) is even.

Transfer: the state entering row r is the W-bit mask of vertical dimers arriving from row r - 1 (only
at columns with a down link).  The row is processed vertex by vertex; in-bits and out-bits live on
disjoint columns, so one mask carries both.  Each vertex is a monomer, the left end of a horizontal
dimer, the lower end of an up dimer, or already covered (from below, from the left, or by the wrap
bond (W-1, 0), which is enumerated at the start of the row).  One period = two rows (2W vertices).

    f(zeta) = ln Lambda / (2W)       (free energy per vertex, ln Z / N_v)
    rho_m   = 1 - 2 d f / d ln zeta  (monomers per vertex)
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs


def _row(v, W, par, zeta):
    """Apply one row (parity par) to v[mask] -> new v[mask].  Within each update the target masks are
    distinct, so plain fancy-index addition is exact."""
    n = 1 << W
    masks = np.arange(n)
    out = np.zeros(n)
    for wrap in (0, 1):
        cur = np.zeros((2, n))         # cur[h, mask], h = vertex c already covered from the left
        if wrap:
            cur[1] = v * zeta          # wrap bond (W-1, 0) occupied: vertex 0 covered
        else:
            cur[0] = v
        for c in range(W):
            nxt = np.zeros((2, n))
            bit = 1 << c
            hasbit = (masks & bit) != 0
            up = (par + c) % 2 == 0    # up link at this vertex (bit c is then an out-bit, still 0 here)
            last = c == W - 1
            for h in (0, 1):
                a = cur[h]
                cov_left = h == 1 or (wrap and last)
                if h == 1 and wrap and last:
                    continue                                   # double cover
                if up:
                    s0 = ~hasbit                               # states with bit c set carry no weight here
                    m0 = masks[s0]
                    if cov_left:
                        nxt[0][m0] += (a[s0])
                        continue
                    nxt[0][m0] += (a[s0])               # monomer
                    if not last:
                        nxt[1][m0] += (zeta * a[s0])    # horizontal dimer to the right
                    nxt[0][m0 | bit] += (zeta * a[s0])  # up dimer
                else:
                    sb = hasbit                                # covered from below: clear the in-bit
                    if not cov_left:
                        nxt[0][masks[sb] ^ bit] += (a[sb])
                    sf = ~hasbit
                    mf = masks[sf]
                    if cov_left:
                        nxt[0][mf] += (a[sf])
                        continue
                    nxt[0][mf] += (a[sf])               # monomer
                    if not last:
                        nxt[1][mf] += (zeta * a[sf])    # horizontal dimer to the right
            cur = nxt
        out += cur[0]                  # no dangling horizontal dimer at the end of the row
    return out


def transfer(W, zeta):
    def mv(v):
        v = np.real(np.asarray(v)).ravel()
        return _row(_row(v, W, 0, zeta), W, 1, zeta)
    return LinearOperator((1 << W, 1 << W), matvec=mv, dtype=float)


def lead(W, zeta, v0=None, tol=1e-14):
    w, vec = eigs(transfer(W, zeta), k=1, which="LM", v0=v0, tol=tol)
    return abs(w[0]), np.abs(np.real(vec[:, 0]))


def free_energy(W, zeta):
    return np.log(lead(W, zeta)[0]) / (2 * W)


def rho_m(W, x, h=1e-4):
    """Monomer density per vertex at x, from a central difference of f in ln zeta."""
    lz = -2.0 * x / 3.0
    fp = free_energy(W, np.exp(lz + h)); fm = free_energy(W, np.exp(lz - h))
    return 1.0 - 2.0 * (fp - fm) / (2 * h)


def thermo(W, x, h=0.02):
    """f (= ln Z / N_v), n_d = <N_d>/N_v = df/dln zeta, v = Var(N_d)/N_v = d2f/dln zeta^2, and the entropy per
    vertex S = f + (2x/3) n_d, from a five-point stencil in ln zeta (step h)."""
    lz = -2.0 * x / 3.0
    fs = [free_energy(W, np.exp(lz + k * h)) for k in (-2, -1, 0, 1, 2)]
    f = fs[2]
    d1 = (fs[0] - 8 * fs[1] + 8 * fs[3] - fs[4]) / (12 * h)
    d2 = (-fs[0] + 16 * fs[1] - 30 * fs[2] + 16 * fs[3] - fs[4]) / (12 * h * h)
    return f, d1, d2, f + (2.0 * x / 3.0) * d1
