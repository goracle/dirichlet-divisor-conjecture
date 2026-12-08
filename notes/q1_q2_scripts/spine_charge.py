#!/usr/bin/env python3
"""
Verify the low-side spine charge (notes/4-15_spine_length_charge.md).
Node F=((a1,b1),(a2,b2)), a1 b2 - a2 b1 = 1.  p=a1 b1, q=a2 b2, m=min(p,q),
K=a1 b2 + b1 a2, D=(a1+a2)(b1+b2).  Root F_s=((s+1,1),(s,1)) -> m=s.
Left child  ((a1,b1),(a1+a2,b1+b2)) preserves p; right child ((a1+a2,b1+b2),(a2,b2)) preserves q.

Checks:
 (1) Growth lemma 1.1: along a smaller-product spine, sqrt(other product) grows by
     > sqrt(m) each step (exact integer check).
 (2) Spine length to the certified fallback D<=0.62 t (n=t^3) is < n^{1/6}/sqrt(m).
 (3) Pair-sum bound: sum_{1<=b<=a, ab<=P} 1/sqrt(ab) <= 2 sqrt(P)(1+ (1/2)log P).
 (4) Total low branch count in the idealized forest (keep m<=P and D<=0.62 t) vs the
     predicted upper bound 4 n^{1/6} sqrt(P)(1 + (1/2) log P).
"""
import math

def children(F):
    (a1,b1),(a2,b2)=F
    L=((a1,b1),(a1+a2,b1+b2))   # preserves p=a1 b1
    R=((a1+a2,b1+b2),(a2,b2))   # preserves q=a2 b2
    return L,R
def pqmD(F):
    (a1,b1),(a2,b2)=F
    p=a1*b1; q=a2*b2; K=a1*b2+b1*a2; D=(a1+a2)*(b1+b2)
    return p,q,K,D

# (1) growth lemma on a left spine (p fixed = m)
def check_growth(smax=40, steps=30):
    ok=True
    for s in range(1,smax+1):
        F=((s+1,1),(s,1)); p,q,_,_=pqmD(F); m=min(p,q)
        # follow smaller-product child
        for _ in range(steps):
            p,q,K,D=pqmD(F);
            if p<q: F=children(F)[0]   # left preserves p (smaller)
            else:   F=children(F)[1]
            p2,q2,_,_=pqmD(F)
            other_prev=max(p,q); other_new=max(p2,q2)
            if not (math.isqrt(other_new) >= math.isqrt(other_prev)+math.isqrt(m)):
                # check real-number version to avoid isqrt floor artifacts
                if math.sqrt(other_new) <= math.sqrt(other_prev)+math.sqrt(m)-1e-9:
                    ok=False
    return ok

# (2) spine length vs n^{1/6}/sqrt(m)
def spine_lengths(t, P):
    n=t**3; bound_const=0.62
    rows=[]
    for s in range(1,P+1):
        F=((s+1,1),(s,1)); m=s; length=0
        while True:
            p,q,K,D=pqmD(F)
            if D> bound_const*t: break
            length+=1
            F = children(F)[0] if p<q else children(F)[1]
            if length>10**7: break
        rows.append((s,length, n**(1/6)/math.sqrt(m)))
    return rows

# (3) pair sum
def pair_sum(P):
    s=0.0
    a=1
    while a*1<=P:
        b=1
        while b<=a and a*b<=P:
            s+=1.0/math.sqrt(a*b); b+=1
        a+=1
    return s

# (4) total idealized low branch count
def low_branch_count(t, P):
    n=t**3; cap=0.62*t; cnt=0; stack=[((s+1,1),(s,1)) for s in range(1,P+1)]
    seen=0
    while stack:
        F=stack.pop(); p,q,K,D=pqmD(F)
        if min(p,q)>P or D>cap: continue
        seen+=1
        kids=[]
        for C in children(F):
            pc,qc,_,Dc=pqmD(C)
            if min(pc,qc)<=P and Dc<=cap and pc>0 and qc>0:
                kids.append(C)
        if kids:   # branch node (expands at least one child)
            cnt+=1
            stack.extend(kids)
        if seen>2*10**7: break
    return cnt, seen

if __name__=="__main__":
    print("(1) Growth lemma 1.1 (sqrt(other product) grows by > sqrt(m) per spine step):",
          check_growth())
    print("\n(2) Spine length vs n^{1/6}/sqrt(m)  (t=1000, n=1e9, P=60):")
    rows=spine_lengths(1000,60)
    bad=[r for r in rows if r[1] > r[2]+1e-9]
    for s,length,bnd in rows[:8]:
        print(f"    m={s:>3}: measured spine length={length:>4}  bound n^1/6/sqrt(m)={bnd:>7.2f}")
    print(f"    ... all {len(rows)} spines satisfy length < n^1/6/sqrt(m): {len(bad)==0}")

    print("\n(3) Pair-sum bound  sum_{b<=a,ab<=P} 1/sqrt(ab) <= 2 sqrt(P)(1+(1/2)log P):")
    for P in [100,1000,10000,100000]:
        lhs=pair_sum(P); rhs=2*math.sqrt(P)*(1+0.5*math.log(P))
        print(f"    P={P:>6}: sum={lhs:>9.2f}  bound={rhs:>9.2f}  holds={lhs<=rhs}")

    print("\n(4) Idealized low branch count vs 4 n^{1/6} sqrt(P)(1+(1/2)log P):")
    for (t,P) in [(1000,60),(1000,120),(2154,200)]:   # t=2154 ~ (1e10)^{1/3}
        n=t**3
        cnt,seen=low_branch_count(t,P)
        pred=4*n**(1/6)*math.sqrt(P)*(1+0.5*math.log(P))
        print(f"    t={t} n~1e{round(math.log10(n))} P={P}: branch nodes={cnt} "
              f"(total kept={seen})  predicted upper bound={pred:.0f}  within={cnt<=pred}")
    # exponent at the 3/10 balance
    print("\n  Exponent: n^{1/6} sqrt(P) at P=n^{4/15} = n^{1/6+2/15} = n^{3/10}:",
          abs((1/6+ (4/15)/2) - 3/10)<1e-12)
