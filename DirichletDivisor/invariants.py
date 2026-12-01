"""Stage-boundary invariant checks for weighted_sladkey.py (one per Lean obligation)."""
import sys, random
from math import isqrt
from collections import Counter
sys.path.insert(0, "/home/claude/w/cube/cuberoot")
from weighted_sladkey import *

FAIL = Counter(); EX = {}; OK = Counter()
def chk(name, cond, ex=None):
    if cond: OK[name] += 1
    else:
        FAIL[name] += 1
        EX.setdefault(name, ex)
    return cond

class Chk(WeightedSladkey):
    def __init__(s, n, C1=1, C2=10, fuel=None):
        super().__init__(n, C1, C2); s.fuel = fuel; s.maxdepth = 0
    def _sr_local(s, w, h, a1, b1, c1, a2, b2, c2, depth):
        n = s.n
        s.maxdepth = max(s.maxdepth, depth)
        # F6 fuel: node at depth d is evaluated with fuel isqrt(n)-d, must be >0
        chk("F  fuel: depth < isqrt(n)", depth < isqrt(n), (n, depth))
        Hf = lambda u, v: s.H(u, v, a1, b1, c1, a2, b2, c2)
        if w == 0 or h == 0: return 0
        tot = 0
        # --- strip row (Lean: strip lemma)
        if Hf(w, 1) <= n:
            chk("A1 row strip: H(w,1)<=n => whole row under",
                all(Hf(u, 1) <= n for u in range(1, w + 1)), (n, w, h, a1, b1, c1, a2, b2, c2))
            tot += s.weighted_row_v1(w, a1, b1, c1, a2, b2, c2); c2 += 1; h -= 1
        if h == 0: return tot
        Hf = lambda u, v: s.H(u, v, a1, b1, c1, a2, b2, c2)
        if Hf(1, h) <= n:
            chk("A2 col strip: H(1,h)<=n => whole col under",
                all(Hf(1, v) <= n for v in range(1, h + 1)), (n, w, h, a1, b1, c1, a2, b2, c2))
            tot += s.weighted_col_u1(h, a1, b1, c1, a2, b2, c2); c1 += 1; w -= 1
        if w == 0 or h == 0: return tot
        Hf = lambda u, v: s.H(u, v, a1, b1, c1, a2, b2, c2)
        ctx = (n, w, h, a1, b1, c1, a2, b2, c2)
        p_, q_ = a1 * b1, a2 * b2
        chk("E0 OffInv post-strip: 4pn<(c1+1)^2 & 4qn<(c2+1)^2", 4*p_*n < (c1+1)**2 and 4*q_*n < (c2+1)**2, ctx)
        Vs = [s.Vfloor(u, a1, b1, c1, a2, b2, c2) for u in range(1, w + 1)]
        Us = [s.Ufloor(v, a1, b1, c1, a2, b2, c2) for v in range(1, h + 1)]
        chk("E1 max Vfloor at endpoint u in {1,w}", max(Vs) == max(Vs[0], Vs[-1]), ctx)
        chk("E2 max Ufloor at endpoint v in {1,h}", max(Us) == max(Us[0], Us[-1]), ctx)
        chk("E3 Vfloor(1)<=h and Vfloor(w)<=h", Vs[0] <= h and Vs[-1] <= h, ctx)
        chk("E4 Ufloor(1)<=w and Ufloor(h)<=w", Us[0] <= w and Us[-1] <= w, ctx)
        chk("E5 corner (w,h) above hyperbola unless whole box under: H(w,h)>n or all under", Hf(w,h) > n or all(Hf(u,v) <= n for u in range(1,w+1) for v in range(1,h+1)), ctx)
        def floors(kind):
            # B: floor correctness on the post-strip box
            ok_iff = ok_bd = True
            if kind == "V":
                for u in range(1, w + 1):
                    V = s.Vfloor(u, a1, b1, c1, a2, b2, c2)
                    ok_bd &= (max(V, 0) <= h)
                    for v in range(1, h + 1):
                        ok_iff &= ((Hf(u, v) <= n) == (v <= V))
            else:
                for v in range(1, h + 1):
                    U = s.Ufloor(v, a1, b1, c1, a2, b2, c2)
                    ok_bd &= (max(U, 0) <= w)
                    for u in range(1, w + 1):
                        ok_iff &= ((Hf(u, v) <= n) == (u <= U))
            return ok_iff, ok_bd
        def leaf(kind, tag):
            i, b = floors(kind)
            chk(f"B  {tag} {kind}floor iff", i, ctx); chk(f"B  {tag} {kind}floor<=bound", b, ctx)
        if w <= s.C2: leaf("V", "terminal"); return tot + s.weighted_terminal_columns(w, h and a1 or a1, b1, c1, a2, b2, c2) if False else tot + s.weighted_terminal_columns(w, a1, b1, c1, a2, b2, c2)
        if h <= s.C2: leaf("U", "terminal"); return tot + s.weighted_terminal_rows(h, a1, b1, c1, a2, b2, c2)
        a3 = a1 + a2; b3 = b1 + b2; K = a1 * b2 + b1 * a2
        tc = K + 2 * a1 * b1
        u4 = isqrt((tc * tc * n) // (a3 * b3)) - c1
        def fb(reason):
            leaf("V" if w <= h else "U", "fallback:" + reason)
            return tot + s.weighted_fallback(w, h, a1, b1, c1, a2, b2, c2, reason)
        if u4 <= 0: return fb("u4Left")
        if u4 >= w: return fb("u4Right")
        v4 = s.Vfloor(u4, a1, b1, c1, a2, b2, c2); u5 = u4 + 1
        v5 = s.Vfloor(u5, a1, b1, c1, a2, b2, c2)
        if v4 <= 0 or v5 <= 0: return fb("nonposV")
        v6 = u4 + v4; u7 = u5 + v5
        if u7 >= w or v6 >= h: return fb("degenerate")
        # --- C: branch geometry (hypotheses of weightedRegionSpec_eq_polygon_add_children_of_geometry)
        chk("C0 v5<=h", v5 <= h, ctx)
        p_, q_ = a1*b1, a2*b2; K_ = a1*b2 + b1*a2; D_ = a3*b3; T_ = K_ + 2*p_
        chk("H1 hTopBase   n < H(1,h)", n < Hf(1, h), ctx)
        chk("H2 hRightBase n < H(w,1)", n < Hf(w, 1), ctx)
        chk("H3 hLeftCoverVertex  D*(1+c1+u4+c1) <= T*(h+1+c1+c2)", D_*(1+c1+u4+c1) <= T_*(h+1+c1+c2), ctx)
        chk("H4 hRightCoverVertex T*(w+1+c1+c2) <= 2D(u4+1+c1)", T_*(w+1+c1+c2) <= 2*D_*(u4+1+c1), ctx)
        ML = u4+v4+c1+c2; MR = u4+1+v5+c1+c2
        chk("T0 identity T^2-4pD == 1", T_*T_-4*p_*D_ == 1, ctx)
        chk("T1 left poly diag max: (u4+v4+c1+c2)^2 <= 4Dn", ML*ML <= 4*D_*n, ctx)
        chk("T2 right poly diag max: (u4+1+v5+c1+c2)^2 <= 4Dn", MR*MR <= 4*D_*n, ctx)
        # concavity route for cover: endpoints of diagonals u+v=h+1 (u in [1,u4]) and u+v=w+1 (u in [u4+1,w])
        chk("T3 left cover endpoint H(u4,h+1-u4)>n", n < Hf(u4, h+1-u4), ctx)
        chk("T4 right cover endpoint H(u4+1,w-u4)>n", n < Hf(u4+1, w-u4), ctx)
        chk("T5 left cover: h+1-u4 >= 1 and w-u4 >= 1", h+1-u4 >= 1 and w-u4 >= 1, ctx)
        um = max(u4+1, w+1-h)
        chk("H4r restricted to v0<=h: T*(w+1+c1+c2) <= D*((um+c1)+(w+c1)), um=max(u4+1,w+1-h)", T_*(w+1+c1+c2) <= D_*((um+c1)+(w+c1)), ctx)
        chk("H4s endpoint H(um, w+1-um) > n", n < Hf(um, w+1-um), ctx)
        chk("H4b corrected: T*(w+1+c1+c2) <= D*((u4+1+c1)+(w+c1))", T_*(w+1+c1+c2) <= D_*((u4+1+c1)+(w+c1)), ctx)
        chk("H4c: T*(w+1+c1+c2) <= D*(u4+1+c1 + u4+1+c1)  [last step u=u4+1 -> w]", T_*(w+1+c1+c2) <= D_*(2*(u4+1+c1)+1), ctx)
        m_ = u4+v4
        chk("H5b weaker: D*((u4-1+c1)+(u4+c1)) <= T*(m+c1+c2)  [u=u4-1 step only]", u4 < 2 or D_*((u4-1+c1)+(u4+c1)) <= T_*(m_+c1+c2), ctx)
        if not (2*D_*(u4+c1)-D_ <= T_*(u4+v4)+T_*(c1+c2)):
            diag = [Hf(u, m_-u) for u in range(1, u4+1)]
            chk("H5i diag max H over u<=u4 is at u4 (monotone)", diag[-1] == max(diag), ctx)
            chk("H5ii all diag H <= n anyway", max(diag) <= n, ctx)
        chk("H5 hLeftPolyVertex  2D(u4+c1)-D <= T(u4+v4)+T(c1+c2)", 2*D_*(u4+c1)-D_ <= T_*(u4+v4)+T_*(c1+c2), ctx)
        chk("H6 hRightPolyVertex T(u4+1+v5)+T(c1+c2) <= 2D(u4+1+c1)", T_*(u4+1+v5)+T_*(c1+c2) <= 2*D_*(u4+1+c1), ctx)
        cov = True
        for u in range(1, w + 1):
            for v in range(1, h + 1):
                if Hf(u, v) <= n:
                    cov &= ((u <= u4 and u + v <= h) or (u4 < u and v <= v5 and u + v <= w))
        chk("C1 hCover", cov, ctx)
        chk("C2 hPolyLeft", all(Hf(u, v) <= n for u in range(1, u4 + 1) for v in range(1, u4 + v4 - u + 1)), ctx)
        chk("C3 hPolyRight", all(Hf(u, v) <= n for v in range(1, v5 + 1) for u in range(u4 + 1, u4 + 1 + v5 - v + 1)), ctx)
        # radicals real at both children's floors (D: invariant must give disc>=0)
        chk("D0 disc>=0 at u4,u5", (u4 + c1) ** 2 >= 4 * a1 * b1 * n and (u5 + c1) ** 2 >= 4 * a1 * b1 * n, ctx)
        # D: children satisfy the same hypotheses implicitly (checked when visited);
        # child dims nonneg and Farey determinant
        chk("D1 det a1b2-a2b1=1", a1 * b2 - a2 * b1 == 1, ctx)
        return None.__class__ and super()._sr_local.__func__(s, w, h, a1, b1, c1, a2, b2, c2, depth) if False else \
            (tot + s.weighted_N(polygon_N_moments(u4, v4, u5, v5), a1, b1, c1, a2, b2, c2),
             (u4, h - v6, a1, b1, c1, a3, b3, c1 + c2 + v6),
             (w - u7, v5, a3, b3, c1 + c2 + u7, a2, b2, c2))

C2 = int(__import__("os").environ.get("C2", "10"))
def run(n):
    o = Chk(n, 1, C2); v = o.evaluate()
    chk("G  evaluate == hoying_sqrt", v == hoying_sqrt(n), n)
    chk("F2 top regions <= n+1", o.stats.top_regions <= n + 1, n)

if __name__ == "__main__":
    lo, hi, nrand, big = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    for n in range(lo, hi + 1): run(n)
    random.seed(1)
    for _ in range(nrand): run(random.randint(hi, big))
    for k in sorted(OK | FAIL):
        print(f"{'FAIL' if FAIL[k] else 'ok  '} {k:55s} pass={OK[k]} fail={FAIL[k]}")
        if FAIL[k]: print("     first counterexample (n,w,h,a1,b1,c1,a2,b2,c2):", EX[k])
