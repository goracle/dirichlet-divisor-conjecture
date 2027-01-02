import numpy as np, sys, subprocess, re
g=int(sys.argv[1]); src=open("blockagg3.py").read()
body=src[src.index("def make"):src.index("NT=int")]
body=body.replace("def make(n,Nlo,Nhi,seed):\n    r=np.random.default_rng(seed)\n    N=(10**r.uniform(np.log10(Nlo),np.log10(Nhi),n)).astype(np.int64)\n    sq=np.sqrt(N.astype(np.float64)); v0=(sq*r.uniform(0.5,1.0,n)).astype(np.int64)","def make(N,v0):\n    n=len(N); sq=np.sqrt(N.astype(np.float64))")
ns={"np":np,"g":g,"H":4}; exec(body,ns)
r=np.random.default_rng(5); N=(10**r.uniform(16,18.6,64)).astype(np.int64); v0=(np.sqrt(N.astype(np.float64))*r.uniform(0.5,1,64)).astype(np.int64)
F,Y=ns["make"](N,v0)
open("/tmp/claude-1001/nv.txt","w").write("\n".join(f"{a} {b}" for a,b in zip(N,v0)))
out=subprocess.run(["rs/target_stream/release/genf3","verify",str(g),"/tmp/claude-1001/nv.txt"],capture_output=True,text=True).stdout.strip().split("\n")
R=np.array([[float(x) for x in l.split()] for l in out]); 
df=np.abs(R[:,:120]-F); dy=np.abs(R[:,120:]-Y)
print("feature max abs diff",df.max(),"rel-scaled",(df/(np.abs(F)+1e-3)).max(),"target max abs diff",dy.max())
bad=np.argsort(-(df/(np.abs(F)+1e-3)).max(0))[:5]; print("worst feature cols",bad,(df/(np.abs(F)+1e-3)).max(0)[bad])
