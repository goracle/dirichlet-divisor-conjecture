import numpy as np, collections, math
D=np.load("data/proc.npy",allow_pickle=True)
def codes(d): return [ (int(a),int(b)) for a,b in zip(d["A"],d["B"])]
def cond_ent(seq_tr,seq_te,m):
    ctx=collections.defaultdict(collections.Counter); uni=collections.Counter(seq_tr)
    for i in range(m,len(seq_tr)): ctx[tuple(seq_tr[i-m:i])][seq_tr[i]]+=1
    tot=0;n=0; V=len(uni)
    for i in range(m,len(seq_te)):
        c=ctx.get(tuple(seq_te[i-m:i])); y=seq_te[i]
        # interpolated: backoff to unigram
        pu=(uni[y]+0.1)/(sum(uni.values())+0.1*(V+1000))
        if c: s=sum(c.values()); p=0.7*c[y]/s*(1)+0.3*pu if s>=1 else pu; p=(c[y]+3*pu)/(s+3)
        else: p=pu
        tot+=-math.log2(p); n+=1
    return tot/n
for e in (16,18,20,21):
    d=[x for x in D if x["e"]==e and x["r"]==0][0]; s=codes(d); h=len(s)//2
    print(e,"unigram-ish/ctx entropies (bits/corner, test half):",[round(cond_ent(s[:h],s[h:],m),3) for m in (0,1,2,3)], "raw log2(dx) mean",round(float(np.mean(np.log2(d['dx']))),2),flush=True)
