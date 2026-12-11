"""Verify the 3/10 exponent LP and the effect of a cheaper correction evaluator.

Cost exponents (notes/3-10_conditional_case.md eq. (6.1)) with L=N^lam, Y=N^y:
  correction            : c          (= kappa*lam if the evaluator costs L^kappa)
  low-side forest       : 2/3 - y
  base table M^{3/4}    : (3/4)(1-2lam)
  restricted cubic term : 3y - lam - 1/2
Minimise theta = max of the four.
"""
from itertools import product

def theta_of(lam, y, kappa):
    return max(kappa*lam, 2/3-y, 0.75*(1-2*lam), 3*y-lam-0.5)

def grid_min(kappa, lo=0.0, hi=0.8, steps=3):
    lam_lo,lam_hi,y_lo,y_hi = lo,hi,lo,hi
    best=None
    for _ in range(steps*20):
        n=60
        best=None
        for i in range(n+1):
            lam=lam_lo+(lam_hi-lam_lo)*i/n
            for j in range(n+1):
                y=y_lo+(y_hi-y_lo)*j/n
                t=theta_of(lam,y,kappa)
                if best is None or t<best[0]: best=(t,lam,y)
        _,lam,y=best
        dl=(lam_hi-lam_lo)/n; dy=(y_hi-y_lo)/n
        lam_lo,lam_hi=lam-2*dl,lam+2*dl; y_lo,y_hi=y-2*dy,y+2*dy
    return best

print("closed form candidates: theta*(k) = 3k/(8k+2) for k<=1,  3k/(4k+6) for k>=1")
print("%-6s %-10s %-10s %-10s %-10s %-10s"%("kappa","theta*","closed","lam*","y*","Q=1-2y"))
for kappa in (0.25,0.5,8/13,0.75,0.9,1.0,1.25,2.0):
    t,lam,y=grid_min(kappa)
    cf = 3*kappa/(8*kappa+2) if kappa<=1 else 3*kappa/(4*kappa+6)
    print("%-6.4f %-10.6f %-10.6f %-10.6f %-10.6f %-10.6f"%(kappa,t,cf,lam,y,1-2*y))
print()
print("kappa needed for theta = 4/15 :", 8/13, " check 3k/(8k+2) =", 3*(8/13)/(8*(8/13)+2))
t,lam,y=grid_min(8/13)
print("  at kappa=8/13:  lam=%.6f (13/30=%.6f)  y=%.6f (2/5=%.6f)  Q=N^%.6f (1/5=%.2f)  M=N^%.6f"
      %(lam,13/30,y,0.4,1-2*y,0.2,1-2*lam))
print()
print("deterministic sieve substitute: correction cost exponent = max(lam, y)")
def theta_det(lam,y): return max(lam, y, 2/3-y, 0.75*(1-2*lam), 3*y-lam-0.5)
best=None
for i in range(2001):
    for j in range(2001):
        lam=i/2000*0.8; y=j/2000*0.8
        t=theta_det(lam,y)
        if best is None or t<best[0]: best=(t,lam,y)
print("  min theta = %.6f  (1/3 = %.6f)   at lam=%.4f y=%.4f"%(best[0],1/3,best[1],best[2]))
