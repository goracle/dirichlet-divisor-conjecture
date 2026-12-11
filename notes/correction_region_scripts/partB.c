/* PART B: three-direction slicing of the D-frontier cut cells.
   For each cut node (full identity), count occupied lines in
     t = a1x+b1y  (fixed u),  s = a2x+b2y (fixed v),  r = (a1+a2)x+(b1+b2)y = c1+c2+u+v.
   Band in node coords: Vfloor(n0,u) < v <= Vfloor(n1,u), clipped to [1,h]. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef __int128 i128; typedef long long i64;
static i128 isqrt128(i128 v){ if(v<0)return 0; i128 r=(i128)sqrtl((long double)v);
  while(r>0&&r*r>v)r--; while((r+1)*(r+1)<=v)r++; return r; }
static i128 flms(i128 A,i128 disc,i128 den){ if(disc<0)disc=0; i128 r=isqrt128(disc);
  i128 num=A-r,q=num/den,rem=num%den; if(rem<0){q--;rem+=den;}
  if(r*r!=disc&&rem==0)q--; return q; }
typedef struct{ i128 a1,b1,a2,b2; } F;
static i128 Fp(F f){return f.a1*f.b1;} static i128 Fq(F f){return f.a2*f.b2;}
static i128 FK(F f){return f.a1*f.b2+f.a2*f.b1;}
static i128 FD(F f){return (f.a1+f.a2)*(f.b1+f.b2);}
typedef struct{ i128 w,h,c1,c2; F f; } Node;
static i128 Hval(Node*N,i128 u,i128 v){ i128 t=u+N->c1,s=v+N->c2;
  return (N->f.b2*t-N->f.b1*s)*(N->f.a1*s-N->f.a2*t); }
static i128 Vf(i128 n,Node*N,i128 u){ i128 t=u+N->c1;
  return flms(FK(N->f)*t,t*t-4*Fp(N->f)*n,2*Fp(N->f))-N->c2; }
static i128 u4raw(i128 n,Node*N){ i128 g=FK(N->f)+2*Fp(N->f); return isqrt128(g*g*n/FD(N->f)); }
static Node poststrip(i128 n,Node N){ Node M=N;
  if(M.h>0&&M.w>0&&Hval(&M,M.w,1)<=n){M.c2+=1;M.h-=1;}
  if(M.h>0&&M.w>0&&Hval(&M,1,M.h)<=n){M.c1+=1;M.w-=1;} return M; }
#define C2DEF 10
static i128 N0G,N1G,PSTAR;
static long long sumT=0,sumS=0,sumR=0,sumBest=0,maxBest=0,ncut=0,bandpts=0;
static long long maxT=0,maxS=0,maxR=0;
static long long locBranch=0,locTermCols=0,maxLocPerCell=0;
static long long freerun(Node N);
static unsigned char *bs,*br; static long long bscap=0,brcap=0;
/* count occupied lines of one cut node */
static void measure(Node N){
  Node M=poststrip(N1G,N);
  if(M.w<=0||M.h<=0) return;
  ncut++;
  long long Lt=0,Ls=0,Lr=0;
  if(M.h+2>bscap){ bscap=M.h+2; bs=realloc(bs,bscap); }
  if(M.w+M.h+4>brcap){ brcap=M.w+M.h+4; br=realloc(br,brcap); }
  memset(bs,0,M.h+2); memset(br,0,M.w+M.h+4);
  for(i128 u=1;u<=M.w;u++){
    i128 lo=Vf(N0G,&M,u)+1, hi=Vf(N1G,&M,u);
    if(lo<1)lo=1; if(hi>M.h)hi=M.h;
    if(hi<lo) continue;
    Lt++;
    bandpts += (long long)(hi-lo+1);
    for(i128 v=lo;v<=hi;v++){
      if(!bs[(long long)v]){bs[(long long)v]=1;Ls++;}
      long long k=(long long)(u+v);
      if(!br[k]){br[k]=1;Lr++;}
    }
  }
  long long lc=freerun(N); if(lc>maxLocPerCell)maxLocPerCell=lc;
  long long best=Lt; if(Ls<best)best=Ls; if(Lr<best)best=Lr;
  sumT+=Lt; sumS+=Ls; sumR+=Lr; sumBest+=best;
  if(best>maxBest)maxBest=best;
  if(Lt>maxT)maxT=Lt; if(Ls>maxS)maxS=Ls; if(Lr>maxR)maxR=Lr;
}
/* full recursion inside a cut cell, no frontier: counts branch nodes and
   terminal/fallback column work -- i.e. what plain Sladkey costs locally */
static long long freerun(Node N){
  Node M=poststrip(N1G,N);
  if(M.w==0||M.h==0) return 0;
  if(M.w<=C2DEF||M.h<=C2DEF){ long long c=(long long)(M.w<M.h?M.w:M.h); locTermCols+=c; return c; }
  i128 u4=u4raw(N1G,&M)-M.c1;
  if(u4<=0||u4>=M.w){ long long c=(long long)(M.w<M.h?M.w:M.h); locTermCols+=c; return c; }
  i128 v4=Vf(N1G,&M,u4),v5=Vf(N1G,&M,u4+1);
  if(v4<=0||v5<=0){ long long c=(long long)(M.w<M.h?M.w:M.h); locTermCols+=c; return c; }
  i128 v6=u4+v4,u7=u4+1+v5;
  if(u7>=M.w||v6>=M.h){ long long c=(long long)(M.w<M.h?M.w:M.h); locTermCols+=c; return c; }
  locBranch++;
  i128 a3=M.f.a1+M.f.a2,b3=M.f.b1+M.f.b2;
  Node L,R;
  L.w=u4;L.h=M.h-v6;L.c1=M.c1;L.c2=M.c1+M.c2+v6;
  L.f.a1=M.f.a1;L.f.b1=M.f.b1;L.f.a2=a3;L.f.b2=b3;
  R.w=M.w-u7;R.h=v5;R.c1=M.c1+M.c2+u7;R.c2=M.c2;
  R.f.a1=a3;R.f.b1=b3;R.f.a2=M.f.a2;R.f.b2=M.f.b2;
  return 1+freerun(L)+freerun(R);
}
static void walk(Node N){
  Node M=poststrip(N1G,N);
  if(M.w==0||M.h==0)return;
  if(M.w<=C2DEF||M.h<=C2DEF)return;
  i128 u4=u4raw(N1G,&M)-M.c1; if(u4<=0||u4>=M.w)return;
  i128 v4=Vf(N1G,&M,u4),v5=Vf(N1G,&M,u4+1); if(v4<=0||v5<=0)return;
  i128 v6=u4+v4,u7=u4+1+v5; if(u7>=M.w||v6>=M.h)return;
  i128 a3=M.f.a1+M.f.a2,b3=M.f.b1+M.f.b2;
  Node L,R;
  L.w=u4;L.h=M.h-v6;L.c1=M.c1;L.c2=M.c1+M.c2+v6;
  L.f.a1=M.f.a1;L.f.b1=M.f.b1;L.f.a2=a3;L.f.b2=b3;
  R.w=M.w-u7;R.h=v5;R.c1=M.c1+M.c2+u7;R.c2=M.c2;
  R.f.a1=a3;R.f.b1=b3;R.f.a2=M.f.a2;R.f.b2=M.f.b2;
  if(FD(L.f)<=PSTAR) walk(L); else measure(L);
  if(FD(R.f)<=PSTAR) walk(R); else measure(R);
}
static Node roots[4000000]; static int nroots=0;
static void build_roots(i128 n,long long maxsteps){ nroots=0;
  i128 x_max=isqrt128(n),y_min=n/x_max,cr=1; while(cr*cr*cr<2*n)cr++;
  i128 x_min=cr<x_max?cr:x_max;
  i128 a2=1,x2=x_max,y2=y_min,c2=a2*x2+y2,a1=2; long long st=0;
  while(st<maxsteps){ i128 x4=isqrt128(n/a1); if(x4<=x_min||x4>=x_max)break;
    i128 y4=n/x4,c4=a1*x4+y4,x5=x4+1,y5=n/x5,c5=a1*x5+y5;
    i128 w=a1*x2+y2-c5,h=a2*x5+y5-c2;
    if(w>=0&&h>=0&&nroots<4000000){ roots[nroots].w=w;roots[nroots].h=h;
      roots[nroots].c1=c5;roots[nroots].c2=c2;
      roots[nroots].f.a1=a1;roots[nroots].f.b1=1;roots[nroots].f.a2=a2;roots[nroots].f.b2=1;
      nroots++; }
    a2=a1;x2=x4;y2=y4;c2=c4;a1++; st++; } }
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5); N0G=Nb-Hw; N1G=Nb+Hw+1;
  PSTAR=(Nb+Hw*Hw-1)/(Hw*Hw);
  build_roots(N1G,(long long)PSTAR);
  for(int i=0;i<nroots;i++){ if(FD(roots[i].f)<=PSTAR) walk(roots[i]); else measure(roots[i]); }
  double b415=pow(Nd,4.0/15.0), b115=pow(Nd,1.0/15.0);
  printf("N=%.0e P*=%lld cutnodes=%lld bandpts=%lld\n",Nd,(i64)PSTAR,ncut,bandpts);
  printf("   sum L: t=%lld s=%lld r=%lld | S_D(best per node)=%lld\n",sumT,sumS,sumR,sumBest);
  printf("   N^(4/15)=%.0f  S_D/N^(4/15)=%.1f   | max per cell: t=%lld s=%lld r=%lld best=%lld  N^(1/15)=%.1f\n",
    b415,sumBest/b415,maxT,maxS,maxR,maxBest,b115);
  printf("   pts/line(best)=%.2f  avg best L per cell=%.1f\n",
    (double)bandpts/(sumBest?sumBest:1),(double)sumBest/(ncut?ncut:1));
  double Pd=(double)(long long)PSTAR;
  printf("   LOCAL RECURSION inside cut cells: branch=%lld termcols=%lld total=%lld  /N^(1/3)=%.2f\n",
    locBranch,locTermCols,locBranch+locTermCols,(locBranch+locTermCols)/pow(Nd,1.0/3.0));
  printf("   per-cell: avg local cost=%.1f  max=%lld   P^(2/3)=%.1f  P^(1/3)=%.1f (=budget/cell)\n",
    (double)(locBranch+locTermCols)/(ncut?ncut:1),maxLocPerCell,pow(Pd,2.0/3.0),pow(Pd,1.0/3.0));
  return 0; }
