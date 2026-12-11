/* Section 2: is 1_cut(x,y) an exact continued-fraction / semiconvergent predicate? */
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
static i128 N0G,N1G,PS;
static Node roots[400000]; static int nroots=0;
static void build(i128 n,long long ms){ nroots=0;
  i128 xM=isq(n),ym=n/xM,cr=1; while(cr*cr*cr<2*n)cr++;
  i128 xm=cr<xM?cr:xM;
  i128 a2=1,x2=xM,y2=ym,c2=a2*x2+y2,a1=2; long long st=0;
  while(st<ms){ i128 x4=isq(n/a1); if(x4<=xm||x4>=xM)break;
    i128 y4=n/x4,c4=a1*x4+y4,x5=x4+1,y5=n/x5,c5=a1*x5+y5;
    i128 w=a1*x2+y2-c5,h=a2*x5+y5-c2;
    if(w>=0&&h>=0&&nroots<400000){ roots[nroots].w=w;roots[nroots].h=h;
      roots[nroots].c1=c5;roots[nroots].c2=c2;
      roots[nroots].f.a1=a1;roots[nroots].f.b1=1;roots[nroots].f.a2=a2;roots[nroots].f.b2=1;
      nroots++; }
    a2=a1;x2=x4;y2=y4;c2=c4;a1++; st++; } }
/* ---- exact recursion classification ----
   returns 0 not-in-node, 1 absorbed into a branch region (D<=P), 2 lands in a cut cell,
   3 retained leaf (terminal/fallback/degenerate), 4 stripped by poststrip  */
static long long AmT_lo=1LL<<62,AmT_hi=-(1LL<<62),BmT_lo=1LL<<62,BmT_hi=-(1LL<<62);
static long long nAmT=0;
static int classify(Node N,i128 x,i128 y,int *depth,int record){
  for(;;){
    Node M=pst(N1G,N);
    i128 t=M.f.a1*x+M.f.b1*y, s=M.f.a2*x+M.f.b2*y;
    i128 u=t-M.c1, v=s-M.c2;
    if(u<1||u>M.w||v<1||v>M.h) return 4;          /* outside the stripped rectangle */
    if(M.w==0||M.h==0) return 3;
    if(M.w<=C2DEF||M.h<=C2DEF) return 3;
    i128 u4=u4r(N1G,&M)-M.c1; if(u4<=0||u4>=M.w) return 3;
    i128 v4=Vf(N1G,&M,u4), v5=Vf(N1G,&M,u4+1); if(v4<=0||v5<=0) return 3;
    i128 v6=u4+v4, u7=u4+1+v5; if(u7>=M.w||v6>=M.h) return 3;
    i128 a3=M.f.a1+M.f.a2, b3=M.f.b1+M.f.b2;
    i128 r=t+s, A=M.c1+M.c2+v6, B=M.c1+M.c2+u7, Rmax=M.c1+M.c2+M.w;
    if(record){ i128 D=a3*b3, T=isq(4*D*N1G);
      long long da=(long long)(A-T), db=(long long)(B-T);
      if(da<AmT_lo)AmT_lo=da; if(da>AmT_hi)AmT_hi=da;
      if(db<BmT_lo)BmT_lo=db; if(db>BmT_hi)BmT_hi=db; nAmT++; }
    Node L,R;
    L.w=u4;L.h=M.h-v6;L.c1=M.c1;L.c2=M.c1+M.c2+v6;
    L.f.a1=M.f.a1;L.f.b1=M.f.b1;L.f.a2=a3;L.f.b2=b3;
    R.w=M.w-u7;R.h=v5;R.c1=M.c1+M.c2+u7;R.c2=M.c2;
    R.f.a1=a3;R.f.b1=b3;R.f.a2=M.f.a2;R.f.b2=M.f.b2;
    int goL = (u<=u4) && (r>A) && (r<=M.c1+M.c2+M.h);
    int goR = (v<=v5) && (r>B) && (r<=Rmax);
    if(!goL&&!goR) return 1;                       /* branch region */
    Node C = goL?L:R;
    (*depth)++;
    if(FD(C.f)>PS) return 2;                       /* first crossing: the cut cell */
    N=C;
  }
}
/* ---- closed-form Stern-Brocot classification: only a3x vs b3y and r vs isqrt(4Dn1) ---- */
static int cfclass(Node N,i128 x,i128 y,int shift){
  F f=N.f;
  for(;;){
    i128 a3=f.a1+f.a2, b3=f.b1+f.b2, D=a3*b3;
    i128 r=a3*x+b3*y, T=isq(4*D*N1G)+shift;
    if(r<=T) return 1;                             /* absorbed */
    if(a3*x<=b3*y){ f.a2=a3; f.b2=b3; } else { f.a1=a3; f.b1=b3; }
    if((f.a1+f.a2)*(f.b1+f.b2)>PS) return 2;
    if(D>PS) return 2;
  }
}
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5); N0G=Nb-Hw; N1G=Nb+Hw+1;
  PS=(Nb+Hw*Hw-1)/(Hw*Hw);
  build(N1G,(long long)PS);
  long long tot=0,cls[5]={0,0,0,0,0},mm=0,mmcut=0,nearT=0;
  long long nx=0,perx=0,mxperx=0; i128 lastx=-1;
  long long xlo=(long long)isq(N1G/(PS+2)), xhi=(long long)isq(N1G/2)+2;
  for(long long X=xlo;X<=xhi;X++){
    i128 x=X, ylo=N0G/x+1, yhi=N1G/x;
    for(i128 y=ylo;y<=yhi;y++){
      if(x*y<=N0G||x*y>N1G) continue;
      /* find the containing root */
      long long a=(long long)(y/x); int found=-1;
      for(long long c=a-2;c<=a+2&&found<0;c++){
        if(c<2) continue; int idx=(int)(c-2); if(idx<0||idx>=nroots) continue;
        Node *Rn=&roots[idx];
        i128 t=Rn->f.a1*x+Rn->f.b1*y, s=Rn->f.a2*x+Rn->f.b2*y;
        if(t>Rn->c1&&t<=Rn->c1+Rn->w&&s>Rn->c2&&s<=Rn->c2+Rn->h) found=idx;
      }
      if(found<0) continue;
      tot++;
      int dep=0; int k1=classify(roots[found],x,y,&dep,1);
      cls[k1]++;
      if(k1==1||k1==2){
        int k2=cfclass(roots[found],x,y,0);
        int k3=cfclass(roots[found],x,y,1);
        if(k1!=k2){ mm++; if(k2!=k3&&k1==k3) nearT++; }
        if(k1!=k3) mmcut++;
      }
      /* per-x occupancy, for the quotient-block question */
      if(x!=lastx){ lastx=x; nx++; if(perx>mxperx)mxperx=perx; perx=0; }
      perx++;
    }
  }
  printf("N=%.0e P=%lld  forest band points=%lld\n",Nd,(i64)PS,tot);
  printf("  branch-absorbed=%lld  cut-cell=%lld  retained-leaf=%lld  stripped=%lld\n",
    cls[1],cls[2],cls[3],cls[4]);
  printf("  A-isqrt(4Dn1) in [%lld,%lld]   B-isqrt(4Dn1) in [%lld,%lld]  (%lld nodes)\n",
    AmT_lo,AmT_hi,BmT_lo,BmT_hi,nAmT);
  printf("  CF with shift 0: %lld mismatches, of which %lld fixed by shift 1\n",mm,nearT);
  printf("  CF with shift 1: %lld mismatches\n",mmcut);
  printf("  [3C] distinct x in forest range=%lld  band pts/x=%.3f  max pts for one x=%lld\n",
    nx, nx?(double)tot/nx:0.0, mxperx);
  return 0; }
