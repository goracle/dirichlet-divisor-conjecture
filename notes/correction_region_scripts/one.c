#include <stdio.h>
#include <stdlib.h>
#include <math.h>
typedef __int128 i128; typedef long long i64;
static i128 isq(i128 v){ if(v<0)return 0; i128 r=(i128)sqrtl((long double)v);
  while(r>0&&r*r>v)r--; while((r+1)*(r+1)<=v)r++; return r; }
static i128 flms(i128 A,i128 disc,i128 den){ if(disc<0)disc=0; i128 r=isq(disc);
  i128 num=A-r,q=num/den,rem=num%den; if(rem<0){q--;rem+=den;}
  if(r*r!=disc&&rem==0)q--; return q; }
typedef struct{ i128 a1,b1,a2,b2; } F;
static i128 Fp(F f){return f.a1*f.b1;} static i128 FK(F f){return f.a1*f.b2+f.a2*f.b1;}
static i128 FD(F f){return (f.a1+f.a2)*(f.b1+f.b2);}
typedef struct{ i128 w,h,c1,c2; F f; } Node;
static i128 Hv(Node*N,i128 u,i128 v){ i128 t=u+N->c1,s=v+N->c2;
  return (N->f.b2*t-N->f.b1*s)*(N->f.a1*s-N->f.a2*t); }
static i128 Vf(i128 n,Node*N,i128 u){ i128 t=u+N->c1;
  return flms(FK(N->f)*t,t*t-4*Fp(N->f)*n,2*Fp(N->f))-N->c2; }
static i128 u4r(i128 n,Node*N){ i128 g=FK(N->f)+2*Fp(N->f); return isq(g*g*n/FD(N->f)); }
static Node pst(i128 n,Node N){ Node M=N;
  if(M.h>0&&M.w>0&&Hv(&M,M.w,1)<=n){M.c2+=1;M.h-=1;}
  if(M.h>0&&M.w>0&&Hv(&M,1,M.h)<=n){M.c1+=1;M.w-=1;} return M; }
#define C2DEF 10
static i128 N0G,N1G,PS; static int want,seen=0;
static void emit(Node M){
  if(seen++!=want) return;
  fprintf(stderr,"CELL p=%lld q=%lld D=%lld w=%lld h=%lld\n",
    (i64)Fp(M.f),(i64)(M.f.a2*M.f.b2),(i64)FD(M.f),(i64)M.w,(i64)M.h);
  for(i128 u=1;u<=M.w;u++){
    i128 lo=Vf(N0G,&M,u)+1, hi=Vf(N1G,&M,u);
    if(lo<1)lo=1; if(hi>M.h)hi=M.h;
    printf("%lld %lld %lld\n",(i64)u,(i64)lo,(i64)hi);
  }
}
static void walk(Node N){
  Node M=pst(N1G,N);
  if(M.w==0||M.h==0)return; if(M.w<=C2DEF||M.h<=C2DEF)return;
  i128 u4=u4r(N1G,&M)-M.c1; if(u4<=0||u4>=M.w)return;
  i128 v4=Vf(N1G,&M,u4),v5=Vf(N1G,&M,u4+1); if(v4<=0||v5<=0)return;
  i128 v6=u4+v4,u7=u4+1+v5; if(u7>=M.w||v6>=M.h)return;
  i128 a3=M.f.a1+M.f.a2,b3=M.f.b1+M.f.b2; Node L,R;
  L.w=u4;L.h=M.h-v6;L.c1=M.c1;L.c2=M.c1+M.c2+v6;
  L.f.a1=M.f.a1;L.f.b1=M.f.b1;L.f.a2=a3;L.f.b2=b3;
  R.w=M.w-u7;R.h=v5;R.c1=M.c1+M.c2+u7;R.c2=M.c2;
  R.f.a1=a3;R.f.b1=b3;R.f.a2=M.f.a2;R.f.b2=M.f.b2;
  if(FD(L.f)<=PS) walk(L); else { Node X=pst(N1G,L); if(X.w>0&&X.h>0) emit(X); }
  if(FD(R.f)<=PS) walk(R); else { Node X=pst(N1G,R); if(X.w>0&&X.h>0) emit(X); }
}
static Node roots[200000]; static int nroots=0;
static void build(i128 n,long long ms){ nroots=0;
  i128 xM=isq(n),ym=n/xM,cr=1; while(cr*cr*cr<2*n)cr++; i128 xm=cr<xM?cr:xM;
  i128 a2=1,x2=xM,y2=ym,c2=a2*x2+y2,a1=2; long long st=0;
  while(st<ms){ i128 x4=isq(n/a1); if(x4<=xm||x4>=xM)break;
    i128 y4=n/x4,c4=a1*x4+y4,x5=x4+1,y5=n/x5,c5=a1*x5+y5;
    i128 w=a1*x2+y2-c5,h=a2*x5+y5-c2;
    if(w>=0&&h>=0&&nroots<200000){ roots[nroots].w=w;roots[nroots].h=h;
      roots[nroots].c1=c5;roots[nroots].c2=c2;
      roots[nroots].f.a1=a1;roots[nroots].f.b1=1;roots[nroots].f.a2=a2;roots[nroots].f.b2=1;
      nroots++; }
    a2=a1;x2=x4;y2=y4;c2=c4;a1++; st++; } }
int main(int argc,char**argv){
  double Nd=atof(argv[1]); want=atoi(argv[2]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5); N0G=Nb-Hw; N1G=Nb+Hw+1;
  PS=(Nb+Hw*Hw-1)/(Hw*Hw);
  build(N1G,(long long)PS);
  for(int i=0;i<nroots;i++){ if(FD(roots[i].f)<=PS) walk(roots[i]);
    else { Node X=pst(N1G,roots[i]); if(X.w>0&&X.h>0) emit(X); } }
  return 0; }
