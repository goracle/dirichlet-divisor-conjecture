/* Section 1: the corrected K-free support condition, and the audit of kb.c's filter. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
typedef __int128 i128; typedef long long i64;
static i128 isq(i128 v){ if(v<0)return 0; i128 r=(i128)sqrtl((long double)v);
  while(r>0&&r*r>v)r--; while((r+1)*(r+1)<=v)r++; return r; }
static i128 g2(i128 a,i128 b){ while(b){i128 t=a%b;a=b;b=t;} return a<0?-a:a; }
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5), n0=Nb-Hw, n1=Nb+Hw+1;
  i128 PS=(Nb+Hw*Hw-1)/(Hw*Hw);
  /* for every p<=P+1, every column t near the cell range, scan the band z-interval and
     compare three predicates:
       AB   : 4p | t^2-z^2            (what kb.c used to generate candidates)
       LCM  : lcm(gcd(A,p),gcd(B,p))=p   (the corrected support condition)
       ROOT : exists r mod p, p|r(r+1), z = (2r+1)t  (mod 2p)   [ground truth] */
  long long nAB=0,nLCM=0,nROOT=0, ab_not_root=0, lcm_xor_root=0, scanned=0;
  int *rs=malloc(sizeof(int)*4100);
  for(i128 p=2;p<=PS+1;p++){
    int nr=0; for(i128 r=0;r<p;r++) if((r*(r+1))%p==0) rs[nr++]=(int)r;
    i128 c1=isq(4*p*n1);                      /* the common offset of this p-group */
    for(i128 u=1;u<=200;u++){                 /* a fixed slab of columns per p */
      i128 t=c1+u, d1=t*t-4*p*n1, d0=t*t-4*p*n0;
      if(d0<=0) continue;
      i128 Z1=d1>0?isq(d1):0; if(d1>0&&Z1*Z1<d1)Z1++;
      i128 Z0=isq(d0);
      for(i128 zz=Z1;zz<=Z0;zz++) for(int sg=0;sg<2;sg++){
        if(sg&&zz==0) continue; i128 z=sg?-zz:zz;
        i128 num=t*t-z*z; if(num<=4*p*n0||num>4*p*n1) continue;
        scanned++;
        int fAB = (num%(4*p))==0;
        int fLCM=0, fROOT=0;
        if(((t+z)%2)==0){
          i128 A=(t+z)/2,B=(t-z)/2;
          i128 gA=g2(A<0?-A:A,p), gB=g2(B<0?-B:B,p);
          i128 l=gA/g2(gA,gB)*gB;
          fLCM = (l==p);
          for(int i=0;i<nr&&!fROOT;i++){
            i128 K=2*(i128)rs[i]+1, dd=(z-K*t)%(2*p); if(dd<0)dd+=2*p;
            if(dd==0) fROOT=1; }
        }
        nAB+=fAB; nLCM+=fLCM; nROOT+=fROOT;
        if(fAB&&!fROOT) ab_not_root++;
        if(fLCM!=fROOT) lcm_xor_root++;
      }
    }
    free(NULL);
  }
  printf("N=%.0e P=%lld  z scanned=%lld\n",Nd,(i64)PS,scanned);
  printf("  pass 4p|t^2-z^2        : %lld\n",nAB);
  printf("  pass lcm(gcds)=p       : %lld\n",nLCM);
  printf("  have an actual root K  : %lld\n",nROOT);
  printf("  AB-filter false positives (pass AB, no root): %lld   (%.1f%% of AB)\n",
    ab_not_root, nAB?100.0*ab_not_root/nAB:0.0);
  printf("  LCM vs ROOT disagreements: %lld   <-- must be 0\n",lcm_xor_root);
  return 0; }
