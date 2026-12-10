# Check: balanced dual sum regrouped by primitive rays equals the (n,k) sum; count rays.
from math import gcd, sqrt, pi, sin, cos
import cmath
N=10**8; Q=N**(4/15); P=Q; M=N**0.4; h=N**0.3/6; r=6
W=lambda m: (sin(pi*h*sqrt(m/N))/(pi*h*sqrt(m/N)))**r
f=lambda m: m**-1.25*W(m)*cmath.exp(2j*pi*2*sqrt(N*m))
direct=0; nk=0
n=1
while n*n<=M*Q:
    for k in range(max(1,int(n/Q)), int(n*Q)+2):
        m=n*k
        if P<m<=M and n/Q<=k<=n*Q: direct+=f(m); nk+=1
    n+=1
rays=0; byray=0
a=1
while a*a<=M*Q:
    for b in range(max(1,int(a/Q)), int(a*Q)+2):
        if gcd(a,b)!=1 or a*b>M or not(a/Q<=b<=a*Q): continue
        rays+=1; g=1; s=0
        while g*g*a*b<=M:
            m=g*g*a*b
            if m>P: s+=f(m)
            g+=1
        byray+=s
    a+=1
print("N",N,"terms",nk,"primitive rays",rays,"direct",direct,"by rays",byray)
