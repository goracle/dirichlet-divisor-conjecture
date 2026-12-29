import math, sys
def egcd(a,b):
    if b==0: return (a,1,0)
    g,x,y=egcd(b,a%b); return (g,y,x-(a//b)*y)
def run(N,degs=(2,3,4,5,6,7),Dstar_c=1.0):
    P=int(round(N**0.2)); Dstar=Dstar_c*N**(1/3)
    tot_terms=0.0; nslices=0; blocks={d:0.0 for d in degs}; blocks_direct={d:0.0 for d in degs}
    for a in range(1,P+1):
        for b in range(1,P//a+1):
            if math.gcd(a,b)!=1: continue
            p=a*b
            # find c,d with a d - b c = 1, c,d>=0 minimal
            g,x,y=egcd(a,b)  # a x + b y =1
            d0=x; c0=-y     # a d0 - b c0 = 1
            # shift by k A: (c0+ka, d0+kb); make both >=0 minimal
            k=max(math.ceil(-c0/a),math.ceil(-d0/b)); c=c0+k*a; d=d0+k*b
            # advance until q=cd>P
            while c*d<=P: c+=a; d+=b
            q=c*d; K=a*d+b*c
            cc=math.sqrt(N/p)
            n=1
            while q*n*n<=Dstar:
                # m range: p m^2 + K m n + q n^2 <= Dstar
                disc=(K*n)**2-4*p*(q*n*n-Dstar)
                M=(-K*n+math.sqrt(disc))/(2*p)
                if M<1: n+=1; continue
                nslices+=1; tot_terms+=M
                L0=K*n; L1=2*p*M+K*n
                for dg in degs:
                    e=1.0/(dg+1)
                    amp=cc*n*n/2
                    bl=amp**e*(dg+1)*(L0**(-e)-L1**(-e))  # integral dL/delta
                    bl=max(1.0,bl)
                    blocks[dg]+=bl
                n+=1
    return nslices,tot_terms,blocks
Ns=[1e12,1e14,1e16,1e18]
import statistics
res={}
for N in Ns:
    ns,T,bl=run(N); res[N]=(ns,T,bl)
    print("N=%.0e slices %d (N^{4/15}=%.0f) terms %.3e (N^{1/3}=%.3e) ratio %.3f"%(N,ns,N**(4/15),T,N**(1/3),T/N**(1/3)))
    print("  blocks:",{d:round(v) for d,v in bl.items()})
for d in (2,3,4,5,6,7):
    xs=[res[N][2][d] for N in Ns]
    loc=[round(math.log10(xs[i+1]/xs[i])/2,4) for i in range(len(Ns)-1)]
    print("deg",d,"local exponent of total blocks per 2 decades",loc,"GPT model E_d=%.4f"%(4/15+4/(15*(d+1))))
