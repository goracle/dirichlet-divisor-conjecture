import sys, math, statistics as st
def crt(sig,tau):
    # lam = -1 mod 2sig, = 1 mod 2tau
    m1,m2=2*sig,2*tau; g=math.gcd(m1,m2); 
    # solve lam=-1+m1*k ; -1+m1 k = 1 mod m2 -> m1 k = 2 mod m2
    if 2%g: return None
    mm=m2//g; k=(2//g)*pow(m1//g,-1,mm)%mm if mm>1 else 0
    lam=(-1+m1*k); L=m1*m2//g
    return lam%L, L
def run(fn):
    L=open(fn).read().split('\n'); hdr=[l for l in L if l.startswith('HDR')][0].split(); n0,n1=int(hdr[1]),int(hdr[2]); N=(n0+n1)//2
    W=round(N**(1/3)); out=[]
    for l in L:
        if not l.startswith('CELL'): continue
        w,h,c1,c2,a1,b1,a2,b2,_=map(int,l.split()[1:])
        # primal x-extent of the cell
        xs=[b2*(u+c1)-b1*(v+c2) for u in (0,w) for v in (0,h)]
        xlo,xhi=min(xs),max(xs)
        sig=a1+a2; tau=b1+b2; D=sig*tau
        r=crt(sig,tau)
        if r is None: continue
        lam,Lm=r
        pts=[]
        for U in range(max(1,xlo),xhi+1):
            vlo=-(-(N-W)//U); vhi=(N+W)//U
            for V in range(vlo,vhi+1): pts.append((U,V))
        if len(pts)<2: continue
        js={}
        bad=0
        for U,V in pts:
            S=sig*U+tau*V; T=sig*U-tau*V
            if (T-lam*S)%(2*D)!=0: bad+=1; continue
            j=(T-lam*S)//(2*D); js.setdefault(j,[]).append(S)
        if not js: continue
        out.append((len(pts),len(js),max(js)-min(js)+1,statistics_mean([len(v) for v in js.values()]),max(len(v) for v in js.values()),bad,D,xhi-xlo))
    return N,W,out
def statistics_mean(x): return sum(x)/len(x)
for fn in sys.argv[1:]:
    N,W,o=run(fn)
    print(fn,"N=%.0e W=%d cells %d"%(N,W,len(o)))
    for name,i in (("dual pts/cell",0),("distinct j",1),("j range",2),("mean S per j",3),("max S per j",4),("cong-failures",5),("D",6),("x-extent",7)):
        v=[x[i] for x in o]; print("  %-14s mean %.2f median %.1f max %.1f"%(name,st.mean(v),st.median(v),max(v)))
