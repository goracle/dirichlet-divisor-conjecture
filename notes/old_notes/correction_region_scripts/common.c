/* AUDIT 2: the common-tree (single-tree) route.
   With ONE tree at the top threshold the cut family is weight-independent, so the
   high residual IS band-supported.  The price is that each retained node's branch
   polygon straddles the band, so its band part needs the mediant-strip evaluator.
   Measure  sum over retained nodes of  (Theorem 3.2 slice bound)
      isqrt(4*D*n1) - isqrt(4*D*n0) + 4
   and compare with N^(4/15).  Also report the exact occupied-line count. */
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
static i128 Fp(F f){return f.a1*f.b1;} static i128 Fq(F f){return f.a2*f.b2;}
static i128 FK(F f){return f.a1*f.b2+f.a2*f.b1;}
static i128 FD(F f){return (f.a1+f.a2)*(f.b1+f.b2);}
typedef struct{ i128 w,h,c1,c2; F f; } Node;
static i128 Hval(Node*N,i128 u,i128 v){ i128 t=u+N->c1,s=v+N->c2;
  return (N->f.b2*t-N->f.b1*s)*(N->f.a1*s-N->f.a2*t); }
static i128 Vfloor(i128 n,Node*N,i128 u){ i128 t=u+N->c1;
  return flms(FK(N->f)*t,t*t-4*Fp(N->f)*n,2*Fp(N->f))-N->c2; }
static i128 u4raw(i128 n,Node*N){ i128 g=FK(N->f)+2*Fp(N->f); return isqrt128(g*g*n/FD(N->f)); }
static Node poststrip(i128 n,Node N){ Node M=N;
  if(M.h>0&&M.w>0&&Hval(&M,M.w,1)<=n){M.c2+=1;M.h-=1;}
  if(M.h>0&&M.w>0&&Hval(&M,1,M.h)<=n){M.c1+=1;M.w-=1;} return M; }
#define C2DEF 10
static int step(i128 n,Node N,Node*M,i128*pu4,i128*pv4,i128*pv5,Node*L,Node*R){
  if(N.w==0||N.h==0)return 0; Node m=poststrip(n,N); *M=m;
  if(m.w==0||m.h==0)return 0; if(m.w<=C2DEF||m.h<=C2DEF)return 1;
  i128 u4=u4raw(n,&m)-m.c1; if(u4<=0||u4>=m.w)return 1;
  i128 v4=Vfloor(n,&m,u4),v5=Vfloor(n,&m,u4+1); if(v4<=0||v5<=0)return 1;
  i128 v6=u4+v4,u7=u4+1+v5; if(u7>=m.w||v6>=m.h)return 1;
  i128 a3=m.f.a1+m.f.a2,b3=m.f.b1+m.f.b2;
  L->w=u4;L->h=m.h-v6;L->c1=m.c1;L->c2=m.c1+m.c2+v6;
  L->f.a1=m.f.a1;L->f.b1=m.f.b1;L->f.a2=a3;L->f.b2=b3;
  R->w=m.w-u7;R->h=v5;R->c1=m.c1+m.c2+u7;R->c2=m.c2;
  R->f.a1=a3;R->f.b1=b3;R->f.a2=m.f.a2;R->f.b2=m.f.b2;
  *pu4=u4;*pv4=v4;*pv5=v5; return 2; }
static Node roots[600000]; static int nroots=0;
static void build_roots(i128 n){ nroots=0; if(n==0)return;
  i128 x_max=isqrt128(n),y_min=n/x_max,cr=1; while(cr*cr*cr<2*n)cr++;
  i128 x_min=cr<x_max?cr:x_max;
  i128 a2=1,x2=x_max,y2=y_min,c2=a2*x2+y2,a1=2;
  while(1){ i128 x4=isqrt128(n/a1); if(x4<=x_min||x4>=x_max)break;
    i128 y4=n/x4,c4=a1*x4+y4,x5=x4+1,y5=n/x5,c5=a1*x5+y5;
    i128 w=a1*x2+y2-c5,h=a2*x5+y5-c2;
    if(w>=0&&h>=0&&nroots<600000){ roots[nroots].w=w;roots[nroots].h=h;
      roots[nroots].c1=c5;roots[nroots].c2=c2;
      roots[nroots].f.a1=a1;roots[nroots].f.b1=1;roots[nroots].f.a2=a2;roots[nroots].f.b2=1;
      nroots++; }
    a2=a1;x2=x4;y2=y4;c2=c4;a1++; } }
static long long bound_sum=0, retained=0, maxbound=0, exact_sum=0;
static double sqrtD_sum=0; static long long maxD=0;
static i128 N0G,N1G;
static void walk(i128 n,Node N,i128 Pstar){
  Node M,L,R; i128 u4,v4,v5;
  int tag=step(n,N,&M,&u4,&v4,&v5,&L,&R);
  if(tag!=2) return;
  retained++;
  i128 D=FD(M.f);
  i128 b = isqrt128(4*D*N1G) - isqrt128(4*D*N0G) + 4;
  bound_sum += (long long)b;
  sqrtD_sum += sqrt((double)(long long)D);
  if((long long)D>maxD) maxD=(long long)D;
  if((long long)b>maxbound) maxbound=(long long)b;
  /* exact occupied mediant lines of branchPoly cap band, by r-value scan */
  i128 A=u4+v4+M.c1+M.c2, B=u4+1+v5+M.c1+M.c2;
  i128 top = A>B?A:B;
  i128 lo = isqrt128(4*D*N0G);
  long long occ=0;
  if(getenv("NOEXACT")==NULL) for(i128 r=lo+1;r<=top;r++){
    /* does some lattice point of branchPoly with t+s=r lie in the band? */
    int found=0;
    i128 tmin=M.c1+1, tmax=M.c1+M.w;
    for(i128 t=tmin;t<=tmax && !found;t++){
      i128 s=r-t; if(s<M.c2+1||s>M.c2+M.h) continue;
      i128 u=t-M.c1,v=s-M.c2;
      if(!((u<=u4&&u+v<=u4+v4)||(u>u4&&v<=v5&&u+v<=u4+1+v5))) continue;
      i128 Hv=Hval(&M,u,v);
      if(Hv>N0G&&Hv<=N1G) found=1;
    }
    if(found) occ++;
  }
  exact_sum+=occ;
  i128 lp=Fp(L.f),lq=Fq(L.f),lm=lp<lq?lp:lq;
  i128 rp=Fp(R.f),rq=Fq(R.f),rm=rp<rq?rp:rq;
  if(lm<=Pstar) walk(n,L,Pstar);
  if(rm<=Pstar) walk(n,R,Pstar);
}
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5); N0G=Nb-Hw; N1G=Nb+Hw+1;
  i128 Pstar=(Nb+Hw*Hw-1)/(Hw*Hw);
  build_roots(N1G);
  for(int i=0;i<nroots;i++) walk(N1G,roots[i],Pstar);
  double budget=pow(Nd,4.0/15.0);
  printf("N=%.0e P*=%lld | retained=%lld  SUM Thm3.2 bound=%lld  SUM exact lines=%lld  max per node=%lld\n",
    Nd,(i64)Pstar,retained,bound_sum,exact_sum,maxbound);
  printf("    N^(4/15)=%.0f   bound/budget=%.2f   exact/budget=%.2f   bound per node=%.2f\n",
    budget,bound_sum/budget,exact_sum/budget,(double)bound_sum/(retained?retained:1));
  double need=pow(Nd,11.0/30.0);
  printf("    SUM sqrt(D)=%.0f   N^(11/30)=%.0f   ratio=%.2f   maxD=%lld  0.62*N^(1/3)=%.0f  avg sqrt(D)/sqrt(P*)=%.2f\n",
    sqrtD_sum,need,sqrtD_sum/need,maxD,0.62*pow(Nd,1.0/3.0),
    sqrtD_sum/(retained?retained:1)/sqrt((double)(long long)Pstar));
  return 0; }
