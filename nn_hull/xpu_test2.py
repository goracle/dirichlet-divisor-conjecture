import torch,time
d='xpu'; n=1024
a=torch.randn(n,1024,device=d); w=torch.randn(1024,1024,device=d)
for _ in range(5): c=a@w
torch.xpu.synchronize()
t=time.time()
for _ in range(20): c=a@w
torch.xpu.synchronize(); dt=time.time()-t; print("fp32 GFLOPS",20*2*n*1024*1024/dt/1e9,flush=True)
a=a.half(); w=w.half()
for _ in range(5): c=a@w
torch.xpu.synchronize(); t=time.time()
for _ in range(20): c=a@w
torch.xpu.synchronize(); dt=time.time()-t; print("fp16 GFLOPS",20*2*n*1024*1024/dt/1e9,flush=True)
