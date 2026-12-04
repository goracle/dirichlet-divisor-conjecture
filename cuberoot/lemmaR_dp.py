"""Lemma R: continuous chain model that reproduces RightHeadThreshold from four node-level facts.

Along a right chain (q = a2*b2 fixed) the node data are deterministic in (q, p0, n):
    D = p + q + K,  next p = D,  next K = K + 2q,  K0 = sqrt(4 p0 q + 1).
Per node: rho = sqrt(n/D), A = K+2p, B = p+K, T = A rho (branch point), e = T - 2 sqrt(p n),
          Delta = sqrt(4qn + n/D) - 2 sqrt(q n),  y = T - c1,  x5 = c1 + u5 - T.
Facts used (all checked on real nodes, see ROADMAP "Lemma R: the chain model closes"):
  (S) survival  v6 < h :   Delta_{i-1} - Delta_i + e_i  >  2 y_i + x5_{i-1}
  (U) u4 >= 1          :   y_i >= 1
  (X) definition       :   x5_i = ceil(y_i) - y_i   (so x5_i >= 2 - y_i when y_i < 2)
  (W) width v5 >= 11   :   Delta_i >= 10 + x5_i - eta     (eta <= 0.123 observed)
The model propagates the lower bound on x5 along the chain (chain start: x5 free) and reports the
minimum of margin = (A^2-B^2) rho / (2A(2B^2-1)) over nodes that can be wide.  margin >= 1 is
RightHeadThreshold.  Chain starts are roots (p0/q = a1/(a1-1) <= 2) or left children (p0/q < 1).
Usage: python3 lemmaR_dp.py [eta] [q]
"""
import math, sys
import numpy as np

def chain_nodes(q, p0, n, jmax=400):
    K = math.sqrt(4*p0*q + 1); p = p0; out = []
    for _ in range(jmax):
        D = p + q + K; rho = math.sqrt(n/D); A = K + 2*p; B = p + K
        e = (n/D) / (A*rho + 2*math.sqrt(p*n))                         # T - 2 sqrt(pn), stable form
        Delta = (n/D) / (math.sqrt(4*q*n + n/D) + 2*math.sqrt(q*n))
        marg = (A*A - B*B)*rho / (2*A*(2*B*B - 1))
        out.append((D, e, Delta, marg, math.sqrt(D/q)))
        p = D; K = K + 2*q
        if D**3 > n: break
    return out

def run_chain(nodes, q, eta):
    """Yield (s, e, Delta, margin, x5_lower) for nodes that survive (S),(U) and can satisfy (W)."""
    x5lo = 0.0                       # chain start: x5 unconstrained
    for i in range(1, len(nodes)):
        D, e, Delta, marg, s = nodes[i]
        Lam = nodes[i-1][2] - Delta + e
        ymax = (Lam - x5lo) / 2      # (S) with x5_{i-1} >= x5lo
        if ymax <= 1: return         # (U) impossible: chain has ended
        x5lo = max(0.0, 2 - ymax)    # (X): y_i <= ymax
        if D/q >= 50 and Delta >= 10 + x5lo - eta:   # (W)
            yield (s, e, Delta, marg, x5lo)

if __name__ == "__main__":
    eta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.125
    q = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    worst = None
    for u in np.arange(0.02, math.sqrt(2) + 1e-9, 0.02):
        p0 = q*u*u
        if p0 < 1: continue
        for lgI in np.arange(0.5, 6.5, 0.006):
            n = q*(4*q*10**lgI)**2
            for r in run_chain(chain_nodes(q, p0, n), q, eta):
                if worst is None or r[3] < worst[3]: worst = r + (u,)
    print("eta=%.3f q=%d  min margin %.4f at s=%.2f e=%.3f Delta=%.2f x5>=%.3f start u=%.2f"
          % (eta, q, worst[3], worst[0], worst[1], worst[2], worst[4], worst[5]))
