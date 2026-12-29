import sys, math
def run(fn):
    L=open(fn).read().split('\n'); hdr=[l for l in L if l.startswith('HDR')][0].split(); n0,n1=int(hdr[1]),int(hdr[2]); Nc=(n0+n1)//2
    rows=[]
    for l in L:
        if not l.startswith('CELL'): continue
        w,h,c1,c2,a1,b1,a2,b2,_=map(int,l.split()[1:])
        p=a1*b1;K=a1*b2+a2*b1;q=a2*b2; D=(a1+a2)*(b1+b2)
        cnt=0;wsum=0;ecnt=0.0;ewsum=0.0
        for u in range(1,w+1):
            t=u+c1
            def sm(n):
                d=t*t-4*p*n
                if d<0: return None
                return (K*t-math.sqrt(d))/(2*p)   # real s_-(t,n)
            def smi(n):
                d=t*t-4*p*n
                if d<0: return None
                r=math.isqrt(d); num=K*t-r; fl=num//(2*p)
                if r*r!=d and num%(2*p)==0: fl-=1
                return fl
            f0=smi(n0); f1=smi(n1)
            if f0 is None or f1 is None: continue
            lo=max(f0+1,c2+1); hi=min(f1,c2+h)
            # exact
            for s in range(lo,hi+1):
                x=b2*t-b1*s; y=a1*s-a2*t
                cnt+=1; wsum+=Nc-x*y
            # expected: integral over real s in (max(s0,c2), min(s1,c2+h)] of 1 and of (Nc - xy)
            r0=sm(n0); r1=sm(n1)
            a=max(r0,c2); b=min(r1,c2+h)
            if b>a:
                ecnt+=b-a
                # Nc - x y = Nc - (b2 t - b1 s)(a1 s - a2 t) = Nc + b2 a2 t^2 - (a1 b2 t + a2 b1 t) s + b1 a1 s^2
                F=lambda s: (Nc+q*t*t)*s - K*t*s*s/2 + p*s**3/3
                ewsum+=F(b)-F(a)
        rows.append((D,cnt-ecnt,wsum-ewsum,cnt,wsum,w))
    return rows,Nc
def stats(fn):
    rows,Nc=run(fn)
    import statistics as st
    for name,idx in (("count",1),("weighted",2)):
        e=[r[idx] for r in rows]; sd=st.pstdev(e); mu=st.mean(e)
        print(fn,name,"cells",len(e),"mean e %.3g sd %.3g  frac>0 %.2f"%(mu,sd,sum(1 for x in e if x>0)/len(e)))
        # correlation with cos/sin(2pi*2 sqrt(N D) * g), g=1,2,3
        for g in (1,2):
            c=[math.cos(2*math.pi*2*g*math.sqrt(Nc*r[0])) for r in rows]; s=[math.sin(2*math.pi*2*g*math.sqrt(Nc*r[0])) for r in rows]
            def corr(a,b):
                ma=st.mean(a);mb=st.mean(b); va=sum((x-ma)**2 for x in a); vb=sum((x-mb)**2 for x in b)
                return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(va*vb)
            print("   g=%d corr(e,cos)=%.3f corr(e,sin)=%.3f  (null ~ +-%.3f)"%(g,corr(e,c),corr(e,s),1/math.sqrt(len(e))))
stats(sys.argv[1])
