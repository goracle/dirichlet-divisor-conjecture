import subprocess, random, sys, json
from concurrent.futures import ThreadPoolExecutor
random.seed(1)
jobs=[]
for e in range(13,22):
    for r in range(2):
        N=int(10**e*random.uniform(1,9.99)); W=8_000_000_000
        jobs.append((e,r,N,int(N**0.5*0.7),min(W,int(N**0.5*0.3))))
def run(j):
    e,r,N,x0,W=j
    f=f"data/N{e}_{r}.txt"
    with open(f,"w") as fh: subprocess.run(["./hullgen",str(N),str(x0),str(W)],stdout=fh)
    n=sum(1 for _ in open(f)); return (e,r,N,x0,W,n)
with ThreadPoolExecutor(18) as ex: res=list(ex.map(run,jobs))
json.dump(res,open("data/meta.json","w"))
for r in res: print(r)
