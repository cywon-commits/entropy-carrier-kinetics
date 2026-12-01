"""Pair-escape factor used in P6' (stage-4 review of T1).

    P_esc(rho) = g / ((R/a)^g - 1),   g = 1/2,   R/a = c rho^(-1/2)

rho is the monopole (monomer) density per honeycomb vertex.  c is fixed from the honeycomb
geometry before T2: bond length a, area per vertex A_v = (3 sqrt 3 / 4) a^2, density of one charge
sign n = rho / (2 A_v); the mean spacing between opposite charges is taken as n^(-1/2) and R is
half of it, so R/a = (1/2) sqrt(2 A_v / rho) / a = sqrt(3 sqrt 3 / 8) rho^(-1/2) = 0.806 rho^(-1/2).
c = 1 and c = 2 are evaluated as well; their difference is quoted as a systematic error.

P6'  : tau_N  = A (rho / P_esc(rho)) exp[(2 Delta_m + E_hop) / T],  E_hop = min(2 Delta_m, 2H/3)
P5'  : rho^2 / P_esc(rho) = B exp(-2 Delta_m / T)          (crossover form of the density)
honeycomb scaling limit: Delta_m / T = |x| / 3 and E_hop = 2 Delta_m (x < 0).
"""
import numpy as np

G_EXP = 0.5
C_GEO = float(np.sqrt(3 * np.sqrt(3) / 8))   # 0.8059
C_SET = {"geo": C_GEO, "1": 1.0, "2": 2.0}


def R_over_a(rho, c=C_GEO):
    return c * np.asarray(rho, dtype=float) ** -0.5


def P_esc(rho, c=C_GEO, g=G_EXP):
    r = R_over_a(rho, c)
    return g / (r ** g - 1.0)


def barrier_full(H, Hc=6.0):
    """2 Delta_m + E_hop for the full model."""
    Dm = (Hc - np.asarray(H, dtype=float)) / 3.0
    return 2 * Dm + np.minimum(2 * Dm, 2 * np.asarray(H, dtype=float) / 3.0)
