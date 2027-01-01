# Li-style block evaluation (arXiv 2609.29949 sec 2,4): S = sum_{k<K} g(k/K) e(phi(k/K)), phi(t)=A sqrt(1+rho t), A=2 sqrt(N a B), rho=K/B.
# phi = V(t) + sum_{j=1..4} q_j t^j with q_j = round(Taylor coeff); block sum = sum_r h_r T_r(K; q_j mod K^j), g e(V) ~ sum h_r t^r.
import sys, time, numpy as np
from mpmath import mp, mpf, sqrt as msqrt, binomial, nint, exp as mexp, pi, mpc
mp.dps=60
R=4
def coeffs(N,a,B,K):
    A=2*msqrt(mpf(N)*a*B); rho=mpf(K)/B
    return A,rho,[int(nint(A*binomial(mpf(1)/2,j)*rho**j)) for j in range(1,R+1)]
def phi(t,A,rho): return A*msqrt(1+rho*t)
def W(z): return z**mpf(-0.75)
_tab={}
def T(K,qbar,r):
    key=(K,qbar,r)
    if key not in _tab:
        k=np.arange(K); t=k/K
        ph=sum(qbar[j-1]*t**j for j in range(1,R+1))   # q mod K^j: integer phase reduced; compute exactly mod 1 via ints
        # exact: q*(k/K)^j mod 1 = ((q mod K^j) * k^j mod K^j)/K^j
        ph=np.zeros(K)
        for j in range(1,R+1):
            ph+=((np.array([(qbar[j-1]*(int(kk)**j))%(K**j) for kk in k],dtype=np.float64))/float(K**j))
        _tab[key]=np.sum(t**r*np.exp(2j*np.pi*ph))
    return _tab[key]
def block(N,a,B,K,D=14):
    A,rho,q=coeffs(N,a,B,K)
    qbar=tuple(q[j-1]%(K**j) for j in range(1,R+1))
    # h: Chebyshev fit of g(t) e(V(t)) on [0,1], V=phi-sum q t^j (mod integer constant)
    nodes=np.cos(np.pi*(np.arange(D*2)+0.5)/(D*2)); ts=(nodes+1)/2
    vals=[]
    for t in ts:
        t=mpf(float(t)); Vt=phi(t,A,rho)-sum(q[j-1]*t**j for j in range(1,R+1))
        vals.append(complex(W(a*(B+K*t))*mexp(2j*pi*Vt)))
    c=np.polynomial.chebyshev.chebfit(nodes,vals,D)
    h=np.polynomial.chebyshev.cheb2poly(c)    # in x=2t-1 ; convert to t
    hp=np.polynomial.polynomial.polyval  # not needed
    # convert polynomial in x to t
    from numpy.polynomial import polynomial as P
    ht=np.zeros(D+1,dtype=complex); base=np.array([1.0+0j])
    lin=np.array([-1.0,2.0])
    for r in range(D+1):
        ht[:len(base)]+=h[r]*base; base=P.polymul(base,lin)
    S=sum(ht[r]*T(K,qbar,r) for r in range(D+1))
    return S,qbar
def brute(N,a,B,K):
    A=2*msqrt(mpf(N)*a*B)
    return complex(sum(W(a*(B+k))*mexp(2j*pi*2*msqrt(mpf(N)*a*(B+k))) for k in range(K)))
if __name__=="__main__":
    N=int(float(sys.argv[1])); K=int(sys.argv[2]); B0=int(float(sys.argv[3])); nb=int(sys.argv[4])
    errs=[]
    for i in range(nb):
        B=B0+i*K*7; a=1
        S,qb=block(N,a,B,K); Sb=brute(N,a,B,K)
        errs.append(abs(S-Sb)/max(abs(Sb),1e-300)*0+abs(S-Sb)); 
        print(f"B={B} |S|={abs(Sb):.3e} err={abs(S-Sb):.2e} rel={abs(S-Sb)/abs(Sb):.2e} keys={len(_tab)}")
