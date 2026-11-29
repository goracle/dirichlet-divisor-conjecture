#!/usr/bin/env python3
"""check_right_chain.py -- tests the statements of right_chain_strips.pdf.

Usage (from the directory containing weighted_sladkey.py):
    python3 check_right_chain.py [N] [--dps 60]          # default N = 10**15 + 7

What it checks, at every node of the recursion (exact data from weighted_sladkey.py):
  L1  mu_w = w - U(1)  equals  g_w + phi_q(eps2)                       (Lemma 1)
  L2  right child: eps2 same, g_w' = g_w + eps2 - 1, mu_w' = mu_w - 1  (Lemma 3)
  P1  left child: eps2_L = 1 - fl + F(t4) - F(T), g_w,L = t4 - T       (Prop. 4)
  C1  0 <= Delta F <= 1.30 kappa delta^2   (parent kappa <= 1/25)     (Cor. 5)
  R1  roots: eps2, g_w formulas and window                             (Prop. 7)
  S1  row strip fires  iff  mu_w <= 0   (whenever g_w <= 0 at entry)   (Remark 2)
  V1  survival: right child, non-terminal  =>  K < 0.3226 (q n)^(1/4)  (Lemma 8)
  T1  non-terminal nodes: g_w <= 0                                     (Thm. 9(3))
  T2  non-terminal nodes, lineage X >= 5: eps2_post < 2                (Thm. 9(1))
  T3  lineages X >= 5: <= 1 row strip at non-terminal nodes            (Thm. 9(1))
  T4  row strip at a non-terminal node, X >= 5: mu_w,post > 0          (Thm. 9(2))
  T5  left start with row strip, X >= 5: eps2_L <= 0.0635              (Cor. 6)
Prints, per check: number of tests, number of failures, worst absolute error
(for identities) and a few extremal values.  Not run by the author.
"""
import sys
import argparse
from math import isqrt

from mpmath import mp, mpf, sqrt as msqrt, floor as mfloor

import weighted_sladkey as ws


class Rec(ws.WeightedSladkey):
    """Records the top-level (root) SR calls instead of recursing."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.roots = []

    def SR(self, w, h, a1, b1, c1, a2, b2, c2, depth=0):
        self.roots.append((w, h, a1, b1, c1, a2, b2, c2))
        return 0


def run(n, dps=60):
    mp.dps = dps
    tol = mpf(10) ** (-(dps // 2))
    N = mpf(n)
    stats = {}
    ext = {}

    def chk(name, ok, err=mpf(0)):
        t = stats.setdefault(name, [0, 0, mpf(0)])
        t[0] += 1
        if not ok:
            t[1] += 1
        if abs(err) > t[2]:
            t[2] = abs(err)

    def track(name, val, mode="max"):
        if name not in ext or (mode == "max" and val > ext[name]) or (mode == "min" and val < ext[name]):
            ext[name] = val

    def quant(node):
        w, h, a1, b1, c1, a2, b2, c2 = node
        p, q, K = a1 * b1, a2 * b2, a1 * b2 + a2 * b1
        sq = msqrt(N * q)
        e2 = c2 + 1 - 2 * sq
        gw = w + c1 - K * msqrt(N / q)
        s = c2 + 1
        disc = mpf(s) ** 2 - 4 * q * N
        if disc < 0:
            return None
        rt = msqrt(disc)
        U1 = (K * s - rt) / (2 * q) - c1
        return dict(p=p, q=q, K=K, e2=e2, gw=gw, mu=w - U1,
                    phi=(rt - K * e2) / (2 * q),
                    X=(N / mpf(q) ** 3) ** mpf("0.25"))

    # ---- roots -----------------------------------------------------------
    rec = Rec(n)
    rec.weighted_half_region()
    W = ws.WeightedSladkey(n)
    C2 = W.C2

    def step(node):
        w, h, a1, b1, c1, a2, b2, c2 = node
        if w == 0 or h == 0:
            return None
        row = W.H(w, 1, a1, b1, c1, a2, b2, c2) <= n
        if row:
            c2 += 1
            h -= 1
        if h == 0:
            return None
        col = W.H(1, h, a1, b1, c1, a2, b2, c2) <= n
        if col:
            c1 += 1
            w -= 1
        if w == 0 or h == 0:
            return None
        post = (w, h, a1, b1, c1, a2, b2, c2)
        if w <= C2 or h <= C2:
            return dict(kind="terminal", row=row, col=col, post=post)
        res = W._sr_local(*node, 0)
        if isinstance(res, int):
            return dict(kind="fallback", row=row, col=col, post=post)
        return dict(kind="branch", row=row, col=col, post=post, kids=(res[1], res[2]))

    stack = []
    for r in rec.roots:
        w, h, a1, b1, c1, a2, b2, c2 = r
        qe = quant(r)
        if qe is None:
            chk("R1 roots: U(1) defined", False)
            continue
        s = msqrt(N / a2)
        x4 = isqrt(n // a2)
        dp = s - x4
        fr4 = N / x4 - mfloor(N / x4)
        e2 = 1 - fr4 + a2 * dp ** 2 / x4
        chk("R1 roots: eps2 formula", abs(qe["e2"] - e2) < tol, qe["e2"] - e2)
        chk("R1 roots: g_w = eps2 - 1 - delta'", abs(qe["gw"] - (qe["e2"] - 1 - dp)) < tol,
            qe["gw"] - (qe["e2"] - 1 - dp))
        chk("R1 roots: window 1-fr <= eps2 <= 1-fr+1.002 X^-2 d'^2",
            (1 - fr4 - tol <= qe["e2"] <= 1 - fr4 + mpf("1.002") * qe["X"] ** -2 * dp ** 2 + tol))
        lin = dict(kind="root", X=qe["X"], rows=0)
        stack.append((r, lin, 0))

    # ---- walk the recursion ------------------------------------------------
    while stack:
        node, lin, j = stack.pop()
        info = step(node)
        if info is None:
            continue
        qe = quant(node)
        qp = quant(info["post"])
        if qe is None or qp is None:
            chk("L1/defined: U(1) defined at entry and post-strip", False)
            continue
        K = qe["K"]
        chk("L1 mu_w = g_w + phi_q (entry)", abs(qe["mu"] - (qe["gw"] + qe["phi"])) < tol,
            qe["mu"] - (qe["gw"] + qe["phi"]))
        if qe["gw"] <= tol:
            chk("S1 row strip iff mu_w <= 0 (g_w<=0 at entry)", info["row"] == (qe["mu"] <= tol))
        X = lin["X"]
        nonterm = info["kind"] in ("branch", "fallback")
        if nonterm:
            chk("T1 g_w <= 0 (non-terminal)", qp["gw"] <= tol)
            track("max g_w over non-terminal nodes", qp["gw"], "max")
            if X >= 5:
                chk("T2 eps2_post < 2 (X>=5)", qp["e2"] < 2)
                track("max eps2_post (X>=5)", qp["e2"], "max")
                if info["row"]:
                    lin["rows"] += 1
                    chk("T4 mu_w,post > 0 after row strip (X>=5)", qp["mu"] > 0)
                    track("min mu_w,post after row strip (X>=5)", qp["mu"], "min")
                chk("T3 <= 1 row strip at non-terminal nodes (X>=5)", lin["rows"] <= 1)
                if lin["kind"] == "left" and j == 0 and info["row"]:
                    chk("T5 left start row strip: eps2_L <= 0.0635", qe["e2"] <= mpf("0.0635"))
            if j >= 1:
                ratio = K / (mpf("0.3226") * (N * qe["q"]) ** mpf("0.25"))
                chk("V1 survival: K < 0.3226 (qn)^(1/4)", ratio < 1)
                track("max K / (0.3226 (qn)^(1/4)) over right nodes j>=1", ratio, "max")
        if info["kind"] != "branch":
            continue

        # parent's post-strip data
        w, h, a1, b1, c1, a2, b2, c2 = info["post"]
        p, q = a1 * b1, a2 * b2
        D = p + q + K
        T = (K + 2 * p) * msqrt(N / D)
        t4 = int(mfloor(T))
        kappa = mpf(D) ** mpf("1.5") / msqrt(N)

        def f(t):
            return (K * t - msqrt(mpf(t) ** 2 - 4 * p * N)) / (2 * p)

        def F(t):
            return f(t) + t

        ft4 = f(t4)
        fl = ft4 - mfloor(ft4)
        dF = F(t4) - F(T)
        delta = T - t4
        ch1, ch2 = info["kids"]
        q1 = quant(ch1)
        if q1 is not None:
            pred = 1 - fl + dF
            chk("P1 left child: eps2_L = 1 - fl + F(t4) - F(T)", abs(q1["e2"] - pred) < tol, q1["e2"] - pred)
            chk("P1 left child: g_w,L = t4 - T", abs(q1["gw"] - (t4 - T)) < tol, q1["gw"] - (t4 - T))
            chk("L1 left child: mu_w = g_w + phi", abs(q1["mu"] - (q1["gw"] + q1["phi"])) < tol)
            if kappa <= mpf(1) / 25:
                chk("C1 0 <= Delta F <= 1.30 kappa delta^2",
                    (dF >= -tol) and (dF <= mpf("1.30") * kappa * delta ** 2 + tol))
        q2 = quant(ch2)
        if q2 is not None:
            chk("L2 right child: eps2 unchanged", abs(q2["e2"] - qp["e2"]) < tol, q2["e2"] - qp["e2"])
            chk("L2 right child: g_w' = g_w + eps2 - 1",
                abs(q2["gw"] - (qp["gw"] + qp["e2"] - 1)) < tol, q2["gw"] - (qp["gw"] + qp["e2"] - 1))
            chk("L2 right child: mu_w' = mu_w - 1",
                abs(q2["mu"] - (qp["mu"] - 1)) < tol, q2["mu"] - (qp["mu"] - 1))

        # push children: left child starts a new right lineage; right child continues this one
        Xl = (N / mpf(D) ** 3) ** mpf("0.25")
        stack.append((ch1, dict(kind="left", X=Xl, rows=0), 0))
        stack.append((ch2, lin, j + 1))

    # ---- report --------------------------------------------------------------
    print("n = %d, %d roots" % (n, len(rec.roots)))
    width = max(len(k) for k in stats)
    bad = 0
    for k in sorted(stats):
        t, f_, e = stats[k]
        bad += f_
        print("%-*s  tests=%-8d fails=%-6d worst|err|=%s" % (width, k, t, f_, mp.nstr(e, 5)))
    print()
    for k, v in ext.items():
        print("%-60s %s" % (k, mp.nstr(v, 8)))
    print("\nTOTAL FAILS:", bad)
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int, default=10 ** 15 + 7)
    ap.add_argument("--dps", type=int, default=60)
    args = ap.parse_args()
    sys.exit(1 if run(args.n, args.dps) else 0)
