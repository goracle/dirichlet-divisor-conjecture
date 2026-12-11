"""Is  Vfloor n u <= Vfloor n (u+1) + 2  true for ALL u with u+c1 <= u4Raw,
or only near the tangent column?"""
import sladkey_model as P
worst=[]
for n in (10**8,10**10,10**12):
    for a,N in P.roots(n):
        r=P.step(n,N)
        if r[0]!='branch': continue
        _,M,u4,v4,v5,_,_=r
        for u in range(1,u4+1):
            d=P.Vfloor(n,M,u)-P.Vfloor(n,M,u+1)
            worst.append((d,n,u,u4,M.w,M.h,M.f.key()))
worst.sort(reverse=True)
print("max drop Vfloor(u)-Vfloor(u+1) over ALL u <= u4 (i.e. u+c1 <= u4Raw):")
for w in worst[:6]: print("   drop=%-8d n=%-13d u=%-6d u4=%-6d w=%-5d h=%-5d F=%s"%w)
print("\nsame statistic restricted to u = u4 (the split column):")
only=[w for w in worst if w[2]==w[3]]
print("   max drop =", max(w[0] for w in only), "  min drop =", min(w[0] for w in only))
