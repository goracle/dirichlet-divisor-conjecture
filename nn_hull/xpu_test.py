import torch,time,sys
d=sys.argv[1]; n=int(sys.argv[2])
a=torch.randn(n,1024,device=d); w=torch.randn(1024,1024,device=d)
print("alloc ok",flush=True)
(a@w).sum().item(); print("first matmul ok",flush=True)
t=time.time()
for _ in range(20): c=a@w
(c.sum()).item(); dt=time.time()-t; print(d,"GFLOPS",20*2*n*1024*1024/dt/1e9,flush=True)
