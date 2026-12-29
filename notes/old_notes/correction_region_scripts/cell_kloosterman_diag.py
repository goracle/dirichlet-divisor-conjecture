import sys, math, random, cmath
sys.setrecursionlimit(10000)
exec(open('ray.py').read().split("def stats(fn):")[0].replace("rows.append((D,cnt-ecnt,wsum-ewsum,cnt,wsum,w))","rows.append((D,cnt-ecnt,wsum-ewsum,cnt,wsum,w,a1+a2,b1+b2))"))
def analyze(fn,idx,label):
    rows,Nc=run(fn)
    groups={}
    for r in rows:
        D,e,ew,cnt,ws,w,sig,tau=r
        k=tau//sig; rr=tau%sig
        groups.setdefault((sig,k),[]).append((rr,(e if idx==1 else ew)))
    obs=[];nul=[];ms=[]
    random.seed(1)
    for (sig,k),lst in groups.items():
        lst=[(r,e) for r,e in lst if math.gcd(r,sig)==1]
        m=len(lst)
        if m<8 or sig<5: continue
        lst.sort(); rs=[r for r,_ in lst]; es=[e for _,e in lst]
        mu=sum(es)/m; es0=[e-mu for e in es]; nrm=math.sqrt(sum(x*x for x in es0))
        if nrm==0: continue
        inv=[pow(r,-1,sig) for r in rs]
        def maxT(vals):
            best=0
            for u in range(sig):
                for v in range(sig):
                    if u==0 and v==0: continue
                    s=sum(x*cmath.exp(-2j*math.pi*((u*r+v*iv)%sig)/sig) for x,r,iv in zip(vals,rs,inv))
                    a=abs(s)
                    if a>best: best=a
            return best
        o=maxT(es0)/nrm
        ns=[]
        for _ in range(6):
            sh=es0[:]; random.shuffle(sh); ns.append(maxT(sh)/nrm)
        obs.append(o); nul.append(sum(ns)/len(ns)); ms.append(m)
    import statistics as st
    print("%s %s: groups %d (mean size %.1f)  mean max|T|/||E||: observed %.3f  shuffled-null %.3f  ratio obs/null %.3f"%(fn,label,len(obs),st.mean(ms),st.mean(obs),st.mean(nul),st.mean(obs)/st.mean(nul)))
for fn in sys.argv[1:]:
    analyze(fn,2,"weighted")
    analyze(fn,1,"count")
