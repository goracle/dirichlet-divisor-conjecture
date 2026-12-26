/* Parts C and D: reindexing cardinalities and active-root counts. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
typedef __int128 i128; typedef long long i64;
static i128 isqrt128(i128 v){ if(v<0)return 0; i128 r=(i128)sqrtl((long double)v);
  while(r>0&&r*r>v)r--; while((r+1)*(r+1)<=v)r++; return r; }
static i128 flms(i128 A,i128 disc,i128 den){ if(disc<0)disc=0; i128 r=isqrt128(disc);
  i128 num=A-r,q=num/den,rem=num%den; if(rem<0){q--;rem+=den;}
  if(r*r!=disc&&rem==0)q--; return q; }
typedef struct{ i128 a1,b1,a2,b2; } F;
static i128 Fp(F f){return f.a1*f.b1;} static i128 FD(F f){return (f.a1+f.a2)*(f.b1+f.b2);}
static i128 FK(F f){return f.a1*f.b2+f.a2*f.b1;}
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
static i64 *vAB,*vT,*vD,*vK,*vP,*vM,*vX;
static long long nv=0,cap=0;
static void push6(i64 ab,i64 t,i64 dd,i64 k,i64 p,i64 m,i64 xx){
  if(nv==cap){ cap=cap?cap*2:1<<20;
    vAB=realloc(vAB,cap*8); vT=realloc(vT,cap*8); vD=realloc(vD,cap*8);
    vK=realloc(vK,cap*8); vP=realloc(vP,cap*8); vM=realloc(vM,cap*8); vX=realloc(vX,cap*8); }
  vAB[nv]=ab; vT[nv]=t; vD[nv]=dd; vK[nv]=k; vP[nv]=p; vM[nv]=m; vX[nv]=xx; nv++; }
static int cmpi(const void*a,const void*b){ i64 x=*(const i64*)a,y=*(const i64*)b;
  return x<y?-1:(x>y?1:0); }
static long long uniq(i64*v,long long n){ if(!n)return 0; i64*c=malloc(n*8);
  for(long long i=0;i<n;i++)c[i]=v[i]; qsort(c,n,8,cmpi);
  long long u=1; for(long long i=1;i<n;i++) if(c[i]!=c[i-1])u++; free(c); return u; }
static long long ncut=0, shellbad_root=0, shellbad_other=0;
static long long ar_hist[9];   /* active-root count per (t,B) for its own p */
static i128 g_cd(i128 x,i128 y){ while(y){i128 t=x%y;x=y;y=t;} return x<0?-x:x; }
static int isroot=0;
static void measure(Node N){
  Node M=poststrip(N1G,N); if(M.w<=0||M.h<=0) return;
  ncut++;
  i128 a=M.f.a1,b=M.f.b1,c=M.f.a2,d=M.f.b2;
  i128 p=a*b,lam=b*c,k=p+lam;
  if(k*(k+1) > 4*p*PSTAR){ if(isroot) shellbad_root++; else shellbad_other++; }
  for(i128 u=1;u<=M.w;u++){
    i128 lo=Vf(N0G,&M,u)+1, hi=Vf(N1G,&M,u);
    if(lo<1)lo=1; if(hi>M.h)hi=M.h;
    for(i128 v=lo;v<=hi;v++){
      i128 t=u+M.c1,s=v+M.c2;
      i128 x=d*t-b*s,y=a*s-c*t,A=a*x,B=b*y;
      push6((i64)(A*B),(i64)t,(i64)(A-B),(i64)k,(i64)p,(i64)(x*y),(i64)x);
      /* active-root count: how many k' in the window (kappa,kappa+p] have
         B = -k't mod p AND p | k'(k'+1) ?  (this is C_p(t,B)) */
      i128 kap=(isqrt128(1+4*p*PSTAR)-1)/2;
      long long cntk=0;
      for(i128 kk=kap+1; kk<=kap+p; kk++){
        if(((B+kk*t)%p)!=0) continue;
        if((kk*(kk+1))%p!=0) continue;
        cntk++;
      }
      if(cntk>8)cntk=8; ar_hist[cntk]++;
    }
  }
}
static void walk(Node N){
  Node M=poststrip(N1G,N);
  if(M.w==0||M.h==0)return; if(M.w<=C2DEF||M.h<=C2DEF)return;
  i128 u4=u4raw(N1G,&M)-M.c1; if(u4<=0||u4>=M.w)return;
  i128 v4=Vf(N1G,&M,u4),v5=Vf(N1G,&M,u4+1); if(v4<=0||v5<=0)return;
  i128 v6=u4+v4,u7=u4+1+v5; if(u7>=M.w||v6>=M.h)return;
  i128 a3=M.f.a1+M.f.a2,b3=M.f.b1+M.f.b2; Node L,R;
  L.w=u4;L.h=M.h-v6;L.c1=M.c1;L.c2=M.c1+M.c2+v6;
  L.f.a1=M.f.a1;L.f.b1=M.f.b1;L.f.a2=a3;L.f.b2=b3;
  R.w=M.w-u7;R.h=v5;R.c1=M.c1+M.c2+u7;R.c2=M.c2;
  R.f.a1=a3;R.f.b1=b3;R.f.a2=M.f.a2;R.f.b2=M.f.b2;
  isroot=0;
  if(FD(L.f)<=PSTAR) walk(L); else measure(L);
  if(FD(R.f)<=PSTAR) walk(R); else measure(R);
}
static Node roots[4000000]; static int nroots=0;
static void build_roots(i128 n,long long ms){ nroots=0;
  i128 x_max=isqrt128(n),y_min=n/x_max,cr=1; while(cr*cr*cr<2*n)cr++;
  i128 x_min=cr<x_max?cr:x_max;
  i128 a2=1,x2=x_max,y2=y_min,c2=a2*x2+y2,a1=2; long long st=0;
  while(st<ms){ i128 x4=isqrt128(n/a1); if(x4<=x_min||x4>=x_max)break;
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
  for(int i=0;i<nroots;i++){ isroot=1;
    if(FD(roots[i].f)<=PSTAR) walk(roots[i]); else measure(roots[i]); }
  double P=(double)(long long)PSTAR;
  printf("N=%.0e P*=%lld cells=%lld pts=%lld   P^2=%.0f  P^(4/3)=%.0f\n",
    Nd,(i64)PSTAR,ncut,nv,P*P,pow(P,4.0/3.0));
  printf("  PART D distinct values:  AB=%lld  t=A+B=%lld  A-B=%lld  k=%lld  p=%lld  m=xy=%lld  x=%lld\n",
    uniq(vAB,nv),uniq(vT,nv),uniq(vD,nv),uniq(vK,nv),uniq(vP,nv),uniq(vM,nv),uniq(vX,nv));
  printf("  PART C active-root count C_p(t,B) histogram: ");
  for(int i=0;i<9;i++) if(ar_hist[i]) printf("%d:%lld ",i,ar_hist[i]);
  printf("\n  shell violations: roots %lld, non-roots %lld\n",shellbad_root,shellbad_other);
  return 0; }
