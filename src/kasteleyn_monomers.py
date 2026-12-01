"""Exact monomer-pair correlation of the honeycomb dimer model at zero monomer density (stage-4 item 1a).

Planar brick-wall region (H rows x W columns, open boundaries, W even): vertex (r, c), horizontal
edges (r, c)-(r, c+1), vertical edges (r, c)-(r+1, c) for (r + c) even.  Sublattice A = (r + c) even.
Embedding with bond length a = 1: (c sqrt3/2, 1.5 r + [(r+c) even]/2).
All inner faces are hexagons, so all-positive weights satisfy Kasteleyn's condition and the number
of perfect matchings is Z0 = |det K| (K: A x B bipartite adjacency).

Two test monomers, w in A at (r0, c0) and b in B at (r0, c0 + d) (d odd): matchings of G - {w, b}
are counted by |det K'_{-w,-b}| where K' has the sign of every edge crossed by a dual path from a
face of w to a face of b flipped (Fisher-Stephenson string).  Here the string runs through the row
of hexagons between rows r0 and r0 + 1 and crosses the vertical edges at columns c0+2, ..., c0+d-1.
Then  Z2/Z0 = |det K'_{-w,-b}| / |det K|.   (Checked against brute-force enumeration.)
"""
import numpy as np
from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import splu


class Region:
    def __init__(self, H, W, periodic=False, flux=0, seam=None):
        """periodic: cylinder (columns wrap).  flux: number of vertical dimers crossing every row cut,
        imposed by removing `flux` B vertices of row 0 and `flux` A vertices of row H-1, equally spaced
        (the conserved flux is W/2 minus the number of horizontal dimers per row; flux = W/6 gives
        the isotropic occupation 1/3 of the vertical bonds)."""
        assert W % 2 == 0
        self.H, self.W, self.periodic = H, W, periodic
        self.seam = bool(seam)
        gone = set()
        if flux:
            cb = [c for c in range(W) if c % 2 == 1]                    # B sites of row 0
            ca = [c for c in range(W) if (H - 1 + c) % 2 == 0]          # A sites of row H-1
            step = len(cb) / flux
            gone |= {(0, cb[int(i * step)]) for i in range(flux)}
            gone |= {(H - 1, ca[int(i * step)]) for i in range(flux)}
        self.A, self.B = {}, {}
        for r in range(H):
            for c in range(W):
                if (r, c) in gone:
                    continue
                (self.A if (r + c) % 2 == 0 else self.B)[(r, c)] = None
        self.A = {v: i for i, v in enumerate(sorted(self.A))}
        self.B = {v: i for i, v in enumerate(sorted(self.B))}
        self.edges = []
        V = set(self.A) | set(self.B)
        for r in range(H):
            for c in range(W):
                e = []
                if c + 1 < W:
                    e.append(((r, c), (r, c + 1)))
                elif periodic:
                    e.append(((r, c), (r, 0)))
                if (r + c) % 2 == 0 and r + 1 < H:
                    e.append(((r, c), (r + 1, c)))
                self.edges += [(u, v) for u, v in e if u in V and v in V]
        if periodic and seam is None:
            # the hole face of the annulus must obey Kasteleyn's rule; with the wrong choice the signed
            # sum cancels, and |det K| <= Z always, so the larger |det K| is the correct one
            best = None
            for sm in (False, True):
                self.seam = sm
                try:
                    ld = logabsdet(splu(self.K()))
                except RuntimeError:
                    ld = -np.inf
                if best is None or ld > best[0]:
                    best = (ld, sm)
            self.seam = best[1]

    def K(self, flip=()):
        n = len(self.A)
        M = lil_matrix((n, n))
        fl = set(flip)
        for u, v in self.edges:
            a, b = (u, v) if u in self.A else (v, u)
            sgn = -1.0 if (u, v) in fl or (v, u) in fl else 1.0
            if self.periodic and self.seam and {u[1], v[1]} == {0, self.W - 1} and u[0] == v[0]:
                sgn = -sgn          # seam: the hole face of the cylinder must satisfy Kasteleyn's rule too
            M[self.A[a], self.B[b]] = sgn
        return csc_matrix(M)

    @staticmethod
    def pos(v):
        r, c = v
        return np.array([c * np.sqrt(3) / 2, 1.5 * r + (0.5 if (r + c) % 2 == 0 else 0.0)])

    def string(self, r0, c0, d):
        return [((r0, c), (r0 + 1, c)) for c in range(c0 + 2, c0 + d, 2)]

    def string_v(self, r0, c0, k):
        """dual path from w = (r0, c0) up to b = (r0 + k, c0): horizontal edges (r, c0)-(r, c0+1)."""
        return [((r, c0), (r, (c0 + 1) % self.W)) for r in range(r0 + 1, r0 + k)]


def logabsdet(lu):
    return float(np.sum(np.log(np.abs(lu.U.diagonal()))))


def pair_ratio(reg, r0, c0, d, lu0=None, vertical=False):
    """Z2/Z0 for monomers at (r0, c0) [A] and (r0, c0 + d) [B] (vertical: (r0 + d, c0)):
    |det of K' without row w and column b| / |det K|."""
    w, b = (r0, c0), ((r0 + d, c0) if vertical else (r0, c0 + d))
    assert w in reg.A and b in reg.B
    ld0 = logabsdet(lu0 or splu(reg.K()))
    Kp = reg.K(reg.string_v(r0, c0, d) if vertical else reg.string(r0, c0, d))
    ia, ib = reg.A[w], reg.B[b]
    keep_r = np.r_[0:ia, ia + 1:Kp.shape[0]]; keep_c = np.r_[0:ib, ib + 1:Kp.shape[1]]
    M = Kp[keep_r][:, keep_c].tocsc()
    try:
        ld = logabsdet(splu(M))
    except RuntimeError:
        return 0.0
    return float(np.exp(ld - ld0))


def brute_count(reg, removed=()):
    """Number of perfect matchings of the region with the given vertices removed (small regions only)."""
    verts = sorted(set(reg.A) | set(reg.B))
    rem = set(removed)
    nb = {v: [] for v in verts}
    for u, v in reg.edges:
        nb[u].append(v); nb[v].append(u)
    order = [v for v in verts if v not in rem]
    idx = {v: i for i, v in enumerate(order)}
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def rec(mask):
        if mask == (1 << len(order)) - 1:
            return 1
        i = 0
        while mask >> i & 1:
            i += 1
        v = order[i]
        tot = 0
        for u in nb[v]:
            if u in idx and not mask >> idx[u] & 1:
                tot += rec(mask | (1 << i) | (1 << idx[u]))
        return tot
    return rec(0)
