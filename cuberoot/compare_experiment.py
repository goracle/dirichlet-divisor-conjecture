#!/usr/bin/env python3
"""Stage 1 experiment: plain Sladkey vs Polymath section 2.1.

Measures, for several n:
  (a) Polymath: blocks / sub-blocks / Euclid steps per dyadic column range, total vs t log n.
  (b) Sladkey:  nodes / leaves per the SAME dyadic column ranges (node column interval midpoint).
  (c) Dictionary: Sladkey leaf (b1+b2) and Polymath q, each divided by Q(x) = x / n^(1/3).
Usage: python3 compare_experiment.py [exponents...]
"""
import sys
import math
import statistics as stt
from plain_sladkey import PlainSladkey
from polymath_blocks import convergent_le, icbrt
from math import isqrt


def polymath_structure(x, c=2):
    r = isqrt(x)
    t = icbrt(x)
    T = c * t
    out = []        # (n0, q, a, k, width, euclid, A)
    A = T
    bins = []
    while A <= r:
        end = min(2 * A, r + 1)
        Q = max(1, A // t)
        n0 = A
        while n0 < end:
            a, q, steps = convergent_le(x, n0 * n0, Q)
            k = max(1, Q // q)
            width = min(k * q, end - n0)
            out.append((n0, q, a, k, width, steps, A))
            n0 += max(width, 1)
        bins.append(A)
        A *= 2
    return T, bins, out


def quantiles(v, qs=(0.1, 0.5, 0.9)):
    v = sorted(v)
    return [v[min(len(v) - 1, int(q * len(v)))] for q in qs]


def run(n, c=2):
    t = n ** (1 / 3)
    T, bins, blocks = polymath_structure(n, c)
    ps = PlainSladkey(n, record=True)
    ps.D()
    nodes = ps.trace.nodes
    print(f"\n=== n = {n:.3e}  t = n^(1/3) = {t:.4g}  ln n = {math.log(n):.2f}  (Polymath T = {c} t)")
    # Polymath totals
    nb = len(blocks)
    nsub = sum(b[3] for b in blocks)
    eu = sum(b[5] for b in blocks)
    print(f"Polymath: blocks={nb} ({nb/(t*math.log(n)):.4f} t ln n, {nb/t:.3f} t)"
          f"  sub-blocks={nsub} ({nsub/t:.3f} t)  euclid={eu} ({eu/nb:.2f}/block)")
    print(f"          mean k=Q//q: {nsub/nb:.3f}   mean q/Q: {stt.mean(b[1]/max(1,b[6]//icbrt(n)) for b in blocks):.3f}")
    # Sladkey totals
    leaves = [nd for nd in nodes if nd.kind != 'branch' and nd.kind != 'empty']
    allnodes = len(nodes)
    print(f"Sladkey : nodes={allnodes} ({allnodes/(t*math.log(n)):.4f} t ln n)  leaves(non-empty)={len(leaves)}"
          f"  fallbacks={sum(1 for nd in nodes if nd.kind.startswith('fallback'))}")
    # per dyadic bin
    print(f"{'A-bin':>12} | {'P blocks':>9} {'P sub':>9} {'P eucl':>8} | {'S nodes':>8} {'S leaves':>8} | "
          f"{'S/P (nodes/blocks)':>18}")
    for A in bins:
        pb = [b for b in blocks if b[6] == A]
        sn = [nd for nd in nodes if A <= (nd.x_lo + nd.x_hi) / 2 < 2 * A]
        sl = [nd for nd in sn if nd.kind != 'branch' and nd.kind != 'empty']
        print(f"{A:>12} | {len(pb):>9} {sum(b[3] for b in pb):>9} {sum(b[5] for b in pb):>8} | "
              f"{len(sn):>8} {len(sl):>8} | {len(sn)/max(1,len(pb)):>18.3f}  (P/t={len(pb)/t:.3f}, S/t={len(sn)/t:.3f})")
    # dictionary: denominators relative to Q(x) = x / t_int
    tin = icbrt(n)
    rho_S, rho_Sfb, rho_P, wid_S = [], [], [], []
    for nd in leaves:
        xm = (nd.x_lo + nd.x_hi) / 2
        if xm < T:
            continue
        Qx = xm / tin
        rho_S.append((nd.b1 + nd.b2) / Qx)
        if nd.kind.startswith('fallback'):
            rho_Sfb.append((nd.b1 + nd.b2) / Qx)
        wid_S.append((nd.x_hi - nd.x_lo) / Qx)
    for b in blocks:
        rho_P.append(b[1] / (b[0] / tin))
    def fmt(v):
        return ' '.join(f"{z:.3f}" for z in quantiles(v)) if v else '-'
    print(f"dictionary (10/50/90 pct):  Sladkey leaf (b1+b2)/Q: {fmt(rho_S)} | fallback only: {fmt(rho_Sfb)}"
          f" | Polymath q/Q: {fmt(rho_P)}")
    print(f"            Sladkey leaf x-width / Q: {fmt(wid_S)} | Polymath block width / Q: "
          f"{fmt([b[4]/(b[0]/tin) for b in blocks])}")
    # per-column density, x/t * (#per column)
    return dict(n=n, t=t, pblocks=nb, snodes=allnodes)


if __name__ == '__main__':
    exps = [float(a) for a in sys.argv[1:]] or [12, 15]
    res = []
    for e in exps:
        res.append(run(int(10 ** e) + 12345))
    print("\nscaling summary: blocks/(t ln n) and nodes/(t ln n)")
    for r in res:
        L = math.log(r['n'])
        print(f"  n=1e{math.log10(r['n']):.0f}: P {r['pblocks']/(r['t']*L):.4f}   S {r['snodes']/(r['t']*L):.4f}")
