"""Transfer matrix for matchings on the honeycomb (brick) lattice; checks prediction P2."""
import numpy as np, itertools, sys
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigs
def hor_matchings(free,W):
    # all sets of horizontal dimers on ring among free sites -> return list of covered masks
    res=[]
    def rec(c,cov,first_used):
        if c>=W: res.append(cov); return
        rec(c+1,cov,first_used)
        if (free>>c)&1 and not (cov>>c)&1:
            d=(c+1)%W
            if (free>>d)&1 and not (cov>>d)&1 and not (d==0 and c!=W-1) :
                if d==0 and W==2: return
                rec(c+2 if d!=0 else W, cov|(1<<c)|(1<<d), first_used)
    rec(0,0,False); return res
def T(W,par,mono):
    n=1<<W; M=lil_matrix((n,n))
    upcols=[c for c in range(W) if (par+c)%2==0]
    for m in range(n):
        free=(~m)&(n-1)
        for cov in set(hor_matchings(free,W)) if False else hor_matchings(free,W):
            rem=free&~cov
            remup=[c for c in upcols if (rem>>c)&1]
            if not mono and any(((rem>>c)&1) and c not in upcols for c in range(W)): continue
            choices=[(0,1)]*len(remup) if mono else [(1,)]*len(remup)
            for ch in itertools.product(*choices):
                nm=0
                for c,u in zip(remup,ch):
                    if u: nm|=1<<c
                M[nm,m]+=1
    return M.tocsr()
def entropy_per_vertex(W, mono):
    """ln(lambda_max)/(2W) for a brick-lattice (honeycomb) cylinder of even width W.
    mono=True: all matchings (monomer-dimer, activities 1) = [111] spin ice at H = H_c, T -> 0.
    mono=False: perfect matchings (kagome ice); converges slowly and oscillates with W."""
    A = T(W, 0, mono) @ T(W, 1, mono)
    lam = abs(eigs(A.astype(float), k=1, which='LM')[0][0])
    return np.log(lam) / (2 * W)


if __name__ == "__main__":
    for mono in [False, True]:
        for W in [4, 6, 8, 10, 12]:
            print("monomer-dimer" if mono else "perfect", W, entropy_per_vertex(W, mono))
