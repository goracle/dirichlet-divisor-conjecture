"""Paired-threshold probe for the Sladkey/Farey recursion.

Faithful reimplementation of cuberoot/weighted_sladkey.py control flow
(_sr_local) with no weights, plus global-coordinate split parameters.
"""
from math import isqrt
import sys

C2DEF = 10

def floor_lin_minus_sqrt(A, disc, den):
    """exact floor((A - sqrt(disc))/den), den>0."""
    if disc < 0:
        disc = 0
    r = isqrt(disc)
    q, rem = divmod(A - r, den)
    if r * r != disc and rem == 0:
        return q - 1
    return q

class F:
    __slots__ = ("a1","b1","a2","b2")
    def __init__(s,a1,b1,a2,b2): s.a1,s.b1,s.a2,s.b2 = a1,b1,a2,b2
    @property
    def p(s): return s.a1*s.b1
    @property
    def q(s): return s.a2*s.b2
    @property
    def K(s): return s.a1*s.b2 + s.a2*s.b1
    @property
    def D(s): return (s.a1+s.a2)*(s.b1+s.b2)
    def left(s):  return F(s.a1,s.b1,s.a1+s.a2,s.b1+s.b2)
    def right(s): return F(s.a1+s.a2,s.b1+s.b2,s.a2,s.b2)
    def key(s): return (s.a1,s.b1,s.a2,s.b2)

class Node:
    __slots__=("w","h","c1","c2","f")
    def __init__(s,w,h,c1,c2,f): s.w,s.h,s.c1,s.c2,s.f=w,h,c1,c2,f

def H(N,u,v):
    t = u + N.c1; s = v + N.c2
    return (N.f.b2*t - N.f.b1*s)*(N.f.a1*s - N.f.a2*t)

def Vfloor(n,N,u):
    t = u + N.c1
    return floor_lin_minus_sqrt(N.f.K*t, t*t - 4*N.f.p*n, 2*N.f.p) - N.c2

def Ufloor(n,N,v):
    s = v + N.c2
    return floor_lin_minus_sqrt(N.f.K*s, s*s - 4*N.f.q*n, 2*N.f.q) - N.c1

def u4raw(n,N):
    tang = N.f.K + 2*N.f.p
    return isqrt(tang*tang*n // N.f.D)

def poststrip(n,N):
    w,h,c1,c2,f = N.w,N.h,N.c1,N.c2,N.f
    M = Node(w,h,c1,c2,f)
    if h>0 and w>0 and H(M,w,1) <= n:
        c2 += 1; h -= 1; M = Node(w,h,c1,c2,f)
    if h>0 and w>0 and H(M,1,h) <= n:
        c1 += 1; w -= 1; M = Node(w,h,c1,c2,f)
    return M

def step(n,N,C=C2DEF):
    """Returns ('empty',), ('terminal',), ('fallback',reason,M), ('branch',M,u4,v4,v5,L,R)."""
    if N.w==0 or N.h==0: return ('empty',)
    M = poststrip(n,N)
    if M.w==0 or M.h==0: return ('empty',)
    if M.w<=C: return ('terminal','cols',M)
    if M.h<=C: return ('terminal','rows',M)
    u4 = u4raw(n,M) - M.c1
    if u4<=0: return ('fallback','u4_left',M)
    if u4>=M.w: return ('fallback','u4_right',M)
    v4 = Vfloor(n,M,u4); v5 = Vfloor(n,M,u4+1)
    if v4<=0 or v5<=0: return ('fallback','nonpos_v',M)
    v6 = u4+v4; u7 = u4+1+v5
    if u7>=M.w or v6>=M.h: return ('fallback','degenerate',M)
    a3 = M.f.a1+M.f.a2; b3 = M.f.b1+M.f.b2
    L = Node(u4, M.h-v6, M.c1, M.c1+M.c2+v6, F(M.f.a1,M.f.b1,a3,b3))
    R = Node(M.w-u7, v5, M.c1+M.c2+u7, M.c2, F(a3,b3,M.f.a2,M.f.b2))
    return ('branch',M,u4,v4,v5,L,R)

def roots(n, C1=1):
    """Yield (root_index a1, Node) exactly as weighted_half_region does."""
    if n==0: return
    x_max = isqrt(n); y_min = n//x_max
    cr = 1
    while cr**3 < 2*n: cr += 1
    x_min = min(C1*cr, x_max)
    a2=1; x2=x_max; y2=y_min; c2=a2*x2+y2
    a1=a2+1
    while True:
        x4 = isqrt(n//a1)
        if x4<=x_min or x4>=x_max: break
        y4 = n//x4; c4 = a1*x4+y4
        x5 = x4+1; y5 = n//x5; c5 = a1*x5+y5
        w = a1*x2+y2-c5; h = a2*x5+y5-c2
        if w>=0 and h>=0:
            yield a1, Node(w,h,c5,c2,F(a1,1,a2,1))
        a2=a1; x2=x4; y2=y4; c2=c4; a1+=1

def global_split(n,N,C=C2DEF):
    """Global-coordinate split params (T, A, B, S) or None if not a branch.
       T = t* (split column), A = t*+sigma4 (left diagonal), B = t*+1+sigma5,
       S = sigma5 (right horizontal)."""
    r = step(n,N,C)
    if r[0]!='branch': return None, r
    _,M,u4,v4,v5,L,R = r
    T = u4 + M.c1
    s4 = v4 + M.c2
    s5 = v5 + M.c2
    return (T, T+s4, T+1+s5, s5, u4, v4, v5, M), r
