"""Check that the branch partition tiles the sublevel set (validates the model)."""
import sladkey_model as P

def brute(n,N):
    c=0
    for u in range(1,N.w+1):
        for v in range(1,N.h+1):
            if P.H(N,u,v)<=n: c+=1
    return c

def rec(n,N,C=P.C2DEF,depth=0):
    r=P.step(n,N,C)
    if r[0]=='empty': return brute(n,N)
    if r[0] in ('terminal','fallback'):
        M=r[-1]; return brute(n,M) + stripcount(n,N,M)
    _,M,u4,v4,v5,L,R=r
    poly=0
    for u in range(1,M.w+1):
        for v in range(1,M.h+1):
            if (u<=u4 and u+v<=u4+v4) or (u>u4 and v<=v5 and u+v<=u4+1+v5):
                poly+=1
    return poly + rec(n,L,C,depth+1) + rec(n,R,C,depth+1) + stripcount(n,N,M)

def stripcount(n,N,M):
    """points removed by the two strips: those in N but not in M's frame."""
    return brute(n,N) - brute(n,M)

n=1000003
ok=True
for a,N in P.roots(n):
    b=brute(n,N); r=rec(n,N)
    if b!=r:
        ok=False; print('MISMATCH root',a,b,r)
print('partition check at n=%d:'%n, 'OK' if ok else 'FAILED')
