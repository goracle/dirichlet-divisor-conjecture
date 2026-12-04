"""Lemma R two-step window check on exact finite-q chain formulas.
For node i of a right chain (i >= 2), with Lam_j = Delta_{j-1} - Delta_j + e_j, the node facts
(S),(U),(X),(W) (see ROADMAP) imply
  (d) Lam_i + Lam_{i-1}/2 > 4        and      (f) Delta_i + Lam_i/2 + Lam_{i-1}/4 > 13 - eta.
This script reports the minimum RightHeadThreshold margin over nodes with D/q >= 50 that pass both.
Usage: python3 lemmaR_window.py [eta] [q ...]"""
import sys, numpy as np
from lemmaR_dp import chain_nodes
eta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.125
qs = [int(x) for x in sys.argv[2:]] or [1, 5, 100]
for q in qs:
    worst = None
    for u in np.arange(0.05, 1.4143, 0.03):
        p0 = q*u*u
        if p0 < 1: continue
        for lgI in np.arange(0.5, 6.5, 0.004):
            N = chain_nodes(q, p0, q*(4*q*10**lgI)**2)
            for i in range(2, len(N)):
                D, e, De, mg, s = N[i]
                if D/q < 50: continue
                L1 = N[i-2][2] - N[i-1][2] + N[i-1][1]; L2 = N[i-1][2] - De + e
                if L2 + L1/2 <= 4 or De + L2/2 + L1/4 <= 13 - eta: continue
                if worst is None or mg < worst[0]: worst = (mg, s, De)
    print("q=%d eta=%.3f: min margin %.4f at s=%.2f Delta=%.2f" % ((q, eta) + worst))
