import math
def egcd(a,b):
    if b==0: return (a,1,0)
    g,x,y=egcd(b,a%b); return (g,y,x-(a//b)*y)
def run(N,Qmax_exp=3/40,Dc=1.0):
    P=int(round(N**0.2)); Dstar=Dc*N**(1/3); Qmax=N**Qmax_exp
    out={'terms':0.0,'slices':0,'q3free':0.0,'hiary':0.0,'hiary_noQmax':0.0}
    for a in range(1,P+1):
        for b in range(1,P//a+1):
            if math.gcd(a,b)!=1: continue
            p=a*b
            g,x,y=egcd(a,b); d0=x; c0=-y
            k=max(math.ceil(-c0/a),math.ceil(-d0/b)); c=c0+k*a; d=d0+k*b
            while c*d<=P: c+=a; d+=b
            q=c*d; K=a*d+b*c; cc=math.sqrt(N/p); n=1
            while q*n*n<=Dstar:
                disc=(K*n)**2-4*p*(q*n*n-Dstar); M=(-K*n+math.sqrt(disc))/(2*p)
                if M<1: n+=1; continue
                out['slices']+=1; out['terms']+=M
                L0=K*n; L1=2*p*M+K*n; amp=cc*n*n/2
                def blocks(use_K,use_Q):
                    # geometric grid in L
                    G=60; tot=0.0
                    for i in range(G):
                        La=L0*(L1/L0)**(i/G); Lb=L0*(L1/L0)**((i+1)/G); L=math.sqrt(La*Lb); dL=Lb-La
                        dq=L*(L/amp)**(1/4)           # quartic remainder <=1 : amp*delta^4/L^5<=1
                        w=dq
                        if use_K:  # Q3<=K  (K=delta/(2p)):  amp*delta^3/L^4 <= delta/(2p)  ->delta^2<=L^4/(2p*amp)
                            w=min(w,math.sqrt(L**4/(2*p*amp)))
                        if use_Q:  # Q3<=Qmax
                            w=min(w,L*(L*Qmax/amp)**(1/3))
                        w=max(w,2*p)  # at least one term
                        tot+=dL/w
                    return max(1.0,tot)
                out['q3free']+=blocks(False,False)
                out['hiary_noQmax']+=blocks(True,False)
                out['hiary']+=blocks(True,True)
                n+=1
    return out
Ns=[1e12,1e14,1e16,1e18]; R={}
for N in Ns:
    R[N]=run(N); r=R[N]
    print("N=%.0e slices %d terms %.3e  blocks: cubic-polylog %.3e | +Q3<=K %.3e | +Q3<=N^(3/40) %.3e"%(N,r['slices'],r['terms'],r['q3free'],r['hiary_noQmax'],r['hiary']))
for key in ('terms','q3free','hiary_noQmax','hiary'):
    xs=[R[N][key] for N in Ns]; print(key,"local exponents",[round(math.log10(xs[i+1]/xs[i])/2,4) for i in range(3)])
