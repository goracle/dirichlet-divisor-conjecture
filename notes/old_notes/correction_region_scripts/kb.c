/* (u,z,K) formulation: repairs, derivations, and the fixed-p batch experiment. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef __int128 i128; typedef long long i64;
static i128 isq(i128 v){ if(v<0)return 0; i128 r=(i128)sqrtl((long double)v);
  while(r>0&&r*r>v)r--; while((r+1)*(r+1)<=v)r++; return r; }
static i128 flms(i128 A,i128 disc,i128 den){ if(disc<0)disc=0; i128 r=isq(disc);
  i128 num=A-r,q=num/den,rem=num%den; if(rem<0){q--;rem+=den;}
  if(r*r!=disc&&rem==0)q--; return q; }
typedef struct{ i128 a1,b1,a2,b2; } F;
static i128 Fp(F f){return f.a1*f.b1;} static i128 Fq(F f){return f.a2*f.b2;}
static i128 FK(F f){return f.a1*f.b2+f.a2*f.b1;}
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
static i128 N0G,N1G,PS;
/* ---- collected cut cells ---- */
typedef struct{ i64 p,q,K,r,k,c1,c2,w,h,D,dK; int isroot; } Cell;
static Cell *CL; static long long nc=0,cap=0;
static void addcell(Node M,int isroot){
  if(nc==cap){cap=cap?cap*2:4096; CL=realloc(CL,cap*sizeof(Cell));}
  i128 a=M.f.a1,b=M.f.b1,c=M.f.a2,d=M.f.b2;
  i128 p=a*b,q=c*d,r=b*c,K=a*d+b*c,k=p+r,D=(a+c)*(b+d);
  CL[nc].p=(i64)p; CL[nc].q=(i64)q; CL[nc].K=(i64)K; CL[nc].r=(i64)r; CL[nc].k=(i64)k;
  CL[nc].c1=(i64)M.c1; CL[nc].c2=(i64)M.c2; CL[nc].w=(i64)M.w; CL[nc].h=(i64)M.h;
  CL[nc].D=(i64)D; CL[nc].dK=(i64)(K*M.c1-2*p*M.c2); CL[nc].isroot=isroot; nc++;
}
static long long shell_bad_root=0, shell_bad_other=0, Tp_bad=0, Tp_ok=0, prange_lo=1LL<<62, prange_hi=0;
static long long pleP=0,pgeP=0;
static int ISROOT=0;
static void note(Node M,int isroot){
  i128 a=M.f.a1,b=M.f.b1,c=M.f.a2,d=M.f.b2;
  i128 p=a*b,r=b*c,k=p+r,D=(a+c)*(b+d);
  if((i64)p<prange_lo)prange_lo=(i64)p; if((i64)p>prange_hi)prange_hi=(i64)p;
  if(p<=PS)pleP++; else pgeP++;
  /* shell */
  if(D>4*PS){ if(isroot)shell_bad_root++; else shell_bad_other++; }
  /* T_p = max(p, kappa_p); k must be the unique class rep in (T_p, T_p+p] */
  i128 kap=(isq(1+4*p*PS)-1)/2;
  i128 Tp = p>kap?p:kap;
  if(k>Tp && k<=Tp+p) Tp_ok++; else { Tp_bad++;
    if(Tp_bad<=4) printf("     T_p FAIL: p=%lld k=%lld kappa=%lld T=%lld D=%lld root=%d\n",
      (i64)p,(i64)k,(i64)kap,(i64)Tp,(i64)D,isroot); }
  addcell(M,isroot);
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
  ISROOT=0;
  if(FD(L.f)<=PS) walk(L); else { Node X=pst(N1G,L); if(X.w>0&&X.h>0) note(X,0); }
  if(FD(R.f)<=PS) walk(R); else { Node X=pst(N1G,R); if(X.w>0&&X.h>0) note(X,0); }
}
static Node roots[4000000]; static int nroots=0;
static void build(i128 n,long long ms){ nroots=0;
  i128 xM=isq(n),ym=n/xM,cr=1; while(cr*cr*cr<2*n)cr++;
  i128 xm=cr<xM?cr:xM;
  i128 a2=1,x2=xM,y2=ym,c2=a2*x2+y2,a1=2; long long st=0;
  while(st<ms){ i128 x4=isq(n/a1); if(x4<=xm||x4>=xM)break;
    i128 y4=n/x4,c4=a1*x4+y4,x5=x4+1,y5=n/x5,c5=a1*x5+y5;
    i128 w=a1*x2+y2-c5,h=a2*x5+y5-c2;
    if(w>=0&&h>=0&&nroots<4000000){ roots[nroots].w=w;roots[nroots].h=h;
      roots[nroots].c1=c5;roots[nroots].c2=c2;
      roots[nroots].f.a1=a1;roots[nroots].f.b1=1;roots[nroots].f.a2=a2;roots[nroots].f.b2=1;
      nroots++; }
    a2=a1;x2=x4;y2=y4;c2=c4;a1++; st++; } }
static int cmpP(const void*A,const void*B){ const Cell*a=A,*b=B;
  if(a->p!=b->p) return a->p<b->p?-1:1;
  if(a->c1!=b->c1) return a->c1<b->c1?-1:1;
  if(a->K!=b->K) return a->K<b->K?-1:1; return 0; }
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5); N0G=Nb-Hw; N1G=Nb+Hw+1;
  PS=(Nb+Hw*Hw-1)/(Hw*Hw);
  build(N1G,(long long)PS);
  for(int i=0;i<nroots;i++){ ISROOT=1;
    if(FD(roots[i].f)<=PS) walk(roots[i]);
    else { Node X=pst(N1G,roots[i]); if(X.w>0&&X.h>0) note(X,1); } }
  printf("N=%.0e P=%lld cells=%lld\n",Nd,(i64)PS,nc);
  printf("  [1A] p range=[%lld,%lld]  p<=P: %lld   p>P: %lld\n",prange_lo,prange_hi,pleP,pgeP);
  printf("  [1A] k in (T_p,T_p+p] with T_p=max(p,kappa_p): %lld ok / %lld FAIL\n",Tp_ok,Tp_bad);
  printf("  [1B] D>4P violations: roots %lld, non-roots %lld\n",shell_bad_root,shell_bad_other);
  /* ---- derivation checks on every cell ---- */
  long long d1=0,d2=0,d3=0,d4=0;
  for(long long i=0;i<nc;i++){
    i128 p=CL[i].p,q=CL[i].q,K=CL[i].K,r=CL[i].r;
    if(K!=2*r+1) d1++;
    if(K*K-1 != 4*p*q) d2++;
    if((K*K-1)%(4*p)!=0) d3++;
    if(K%2==0) d4++;
  }
  printf("  [2] K=2r+1: %lld bad | K^2-1=4pq: %lld bad | K^2=1 mod 4p: %lld bad | K odd: %lld bad\n",d1,d2,d3,d4);
  /* ---- group by p ---- */
  qsort(CL,nc,sizeof(Cell),cmpP);
  long long nP=0, c1_common=0, c1_split=0, maxrootsP=0;
  double mn_dK=1e300,mx_dK=0, mn_ratio=1e300,mx_ratio=0;
  for(long long i=0;i<nc;){
    long long j=i; while(j<nc&&CL[j].p==CL[i].p) j++;
    nP++;
    int same=1; for(long long t=i+1;t<j;t++) if(CL[t].c1!=CL[i].c1) same=0;
    if(same)c1_common++; else c1_split++;
    if(j-i>maxrootsP) maxrootsP=j-i;
    for(long long t=i;t<j;t++){
      double ad=fabs((double)CL[t].dK);
      if(ad<mn_dK)mn_dK=ad; if(ad>mx_dK)mx_dK=ad;
      double den=fabs((double)CL[t].K*(double)CL[t].c1);
      double rr=den>0?ad/den:0; if(rr<mn_ratio)mn_ratio=rr; if(rr>mx_ratio)mx_ratio=rr;
    }
    i=j;
  }
  printf("  [3.1] distinct p=%lld   c1 common within p: %lld groups yes / %lld no   max roots per p=%lld\n",
    nP,c1_common,c1_split,maxrootsP);
  printf("  [3.3] |Delta_K| in [%.3g, %.3g]   |Delta_K|/|K c1| in [%.3g, %.3g]\n",mn_dK,mx_dK,mn_ratio,mx_ratio);

  /* ================= BATCH EXPERIMENT ================= */
  long long direct=0;            /* reference: per-cell enumeration */
  long long batch=0;             /* batch method output */
  long long cellU=0, pU=0;       /* (cell,u) pairs vs (p,u) pairs */
  long long zscanned=0;          /* z values touched by the batch scan */
  long long maxcand=0; double sumcand=0; long long ncand=0;
  long long overlap_pairs=0, maxmult=0;
  long long nest=0, disj=0, partial=0;
  for(long long i=0;i<nc;){
    long long j=i; while(j<nc&&CL[j].p==CL[i].p&&CL[j].c1==CL[i].c1) j++;
    i128 p=CL[i].p, c1=CL[i].c1;
    long long wmax=0; for(long long t=i;t<j;t++){ cellU+=CL[t].w; if(CL[t].w>wmax)wmax=CL[t].w; }
    pU += wmax;
    /* reference count, per cell, using the recursion's own band test */
    for(long long t=i;t<j;t++){
      Node M; M.c1=CL[t].c1; M.c2=CL[t].c2; M.w=CL[t].w; M.h=CL[t].h;
      /* rebuild F from (p,K): r=(K-1)/2, b=gcd(p,r)... use stored q,r and a,b via gcd */
      i128 r=CL[t].r, pp=CL[t].p;
      i128 b=1,a=pp; { i128 g=pp,x=r; while(x){i128 z=g%x;g=x;x=z;} b=g; a=pp/b; }
      i128 c=r/b, d=(r+1)/a;
      M.f.a1=a;M.f.b1=b;M.f.a2=c;M.f.b2=d;
      if(a*d-b*c!=1){ printf("   REBUILD FAIL p=%lld K=%lld\n",(i64)pp,(i64)CL[t].K); continue; }
      for(i128 u=1;u<=M.w;u++){
        i128 lo=Vf(N0G,&M,u)+1, hi=Vf(N1G,&M,u);
        if(lo<1)lo=1; if(hi>M.h)hi=M.h;
        if(hi>=lo) direct += (long long)(hi-lo+1);
      }
    }
    /* batch: one z-scan per (p,u), all roots tested against the common band */
    for(i128 u=1;u<=wmax;u++){
      i128 t=c1+u;
      i128 d1=t*t-4*p*N1G, d0=t*t-4*p*N0G;
      if(d0<=0) continue;
      i128 Z1 = d1>0? isq(d1) : 0;          /* |z| >= ceil(sqrt(d1)) */
      if(d1>0 && Z1*Z1<d1) Z1++;
      i128 Z0 = isq(d0);                     /* |z| <= Z0, strict on the n0 side */
      long long cand=0; long long mult=0;
      for(i128 zz=Z1; zz<=Z0; zz++){
        for(int sg=0;sg<2;sg++){
          i128 z = sg? -zz : zz;
          if(sg&&zz==0) continue;
          zscanned++;
          i128 num=t*t-z*z;
          if(num<=4*p*N0G || num>4*p*N1G) continue;
          if(num % (4*p)) continue;
          /* recover which first-crossing roots of p admit this z */
          long long hits=0;
          for(long long tt=i;tt<j;tt++){
            i128 K=CL[tt].K;
            i128 dd=(z-K*t)%(2*p); if(dd<0)dd+=2*p;
            if(dd) continue;
            hits++;
            /* geometric window of this root, with its own w,h */
            if(u>CL[tt].w) continue;
            i128 U=K*u+CL[tt].dK, L=U-2*p*CL[tt].h;
            if(z>=L && z<U) batch++;
          }
          if(hits>mult) mult=hits;
          if(hits>1) overlap_pairs++;
          if(hits>0) cand++;
        }
      }
      if(mult>maxmult) maxmult=mult;
      if(cand>maxcand) maxcand=cand;
      sumcand+=cand; ncand++;
    }
    /* interval ordering / nesting at u=1 */
    for(long long s1=i;s1<j;s1++) for(long long s2=s1+1;s2<j;s2++){
      i128 U1=CL[s1].K*1+CL[s1].dK, L1=U1-2*p*CL[s1].h;
      i128 U2=CL[s2].K*1+CL[s2].dK, L2=U2-2*p*CL[s2].h;
      if(U1<=L2||U2<=L1) disj++;
      else if((L1<=L2&&U2<=U1)||(L2<=L1&&U1<=U2)) nest++;
      else partial++;
    }
    i=j;
  }
  printf("  [4] direct band pts=%lld   batch recovered=%lld   MISMATCH=%lld\n",
    direct,batch,direct-batch);
  printf("  [4] (cell,u) pairs=%lld   (p,u) pairs=%lld   saving factor=%.3f   z scanned=%lld\n",
    cellU,pU,(double)cellU/(pU?pU:1),zscanned);
  printf("  [3.5] window pairs at u=1: disjoint=%lld nested=%lld partial=%lld\n",disj,nest,partial);
  printf("  [3.6] max roots matching one z (collisions)=%lld  overlap events=%lld\n",maxmult,overlap_pairs);
  printf("  [4] cand per (p,u): max=%lld avg=%.2f\n",maxcand,ncand?sumcand/ncand:0.0);
  return 0; }
