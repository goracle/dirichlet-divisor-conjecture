/* Part 1-2: intrinsic branch thresholds, exact path test, boundary-layer count. */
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
/* ---- INTRINSIC node data: depends only on the Farey pair and n1 ---- */
typedef struct{ i128 U,V0,V1,thL,thR; } Intr;
static Intr intrinsic(F f,i128 n1){
  Intr I; i128 p=Fp(f),K=FK(f),D=FD(f),g=K+2*p;
  I.U = isq(g*g*n1/D);
  I.V0 = flms(K*I.U,     I.U*I.U        -4*p*n1, 2*p);
  I.V1 = flms(K*(I.U+1),(I.U+1)*(I.U+1)-4*p*n1, 2*p);
  I.thL = I.U   + I.V0;
  I.thR = I.U+1 + I.V1;
  return I; }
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
/* ---- threshold audit over the retained family ---- */
static long long badU=0,badV1=0,badThL=0,badThR=0,nnode=0;
static long long dL[4]={0,0,0,0},dR[4]={0,0,0,0},dLother=0,dRother=0;
static long long capL=0,capR=0;                 /* do the upper caps ever bind? */
static long long layer=0; static double layerpred=0;
static void audit(Node N,int depth){
  Node M=pst(N1G,N);
  if(M.w==0||M.h==0) return; if(M.w<=C2DEF||M.h<=C2DEF) return;
  i128 u4=u4r(N1G,&M)-M.c1; if(u4<=0||u4>=M.w) return;
  i128 v4=Vf(N1G,&M,u4),v5=Vf(N1G,&M,u4+1); if(v4<=0||v5<=0) return;
  i128 v6=u4+v4,u7=u4+1+v5; if(u7>=M.w||v6>=M.h) return;
  i128 A=M.c1+M.c2+v6, B=M.c1+M.c2+u7;
  Intr I=intrinsic(M.f,N1G);
  nnode++;
  if(I.U !=u4+M.c1)  badU++;
  if(I.V1!=v5+M.c2)  badV1++;
  if(I.thL!=A)       badThL++;
  if(I.thR!=B)       badThR++;
  i128 D=FD(M.f), T=isq(4*D*N1G);
  i128 ddL=A-T, ddR=B-T;
  if(ddL>=0&&ddL<=3) dL[(int)ddL]++; else dLother++;
  if(ddR>=0&&ddR<=3) dR[(int)ddR]++; else dRother++;
  /* boundary layer: band points on the single line r = T+1 inside this node */
  i128 l=T+1, lo=l*l-4*D*N1G, hi=l*l-4*D*N0G;
  if(hi>0){ double sl=sqrt((double)(lo>0?lo:0)), sh=sqrt((double)hi);
    layerpred += (sh-sl)/(double)D; }
  i128 a3=M.f.a1+M.f.a2,b3=M.f.b1+M.f.b2;
  i128 Rmx=M.c1+M.c2+M.w, Rmh=M.c1+M.c2+M.h;
  Node L,R;
  L.w=u4;L.h=M.h-v6;L.c1=M.c1;L.c2=M.c1+M.c2+v6;
  L.f.a1=M.f.a1;L.f.b1=M.f.b1;L.f.a2=a3;L.f.b2=b3;
  R.w=M.w-u7;R.h=v5;R.c1=M.c1+M.c2+u7;R.c2=M.c2;
  R.f.a1=a3;R.f.b1=b3;R.f.a2=M.f.a2;R.f.b2=M.f.b2;
  if(Rmh<A+1) capL++;      /* the left upper cap would exclude everything above thL */
  if(Rmx<B+1) capR++;
  if(FD(L.f)<=PS) audit(L,depth+1);
  if(FD(R.f)<=PS) audit(R,depth+1);
}
/* ---- classification: exact recursion vs intrinsic path test ---- */
static int classify(Node N,i128 x,i128 y,int mode,int *sidediff){
  /* mode 0: exact recursion.  mode 1: intrinsic path test (no c1,c2,w,h after the root). */
  for(;;){
    Node M=pst(N1G,N);
    i128 t=M.f.a1*x+M.f.b1*y, s=M.f.a2*x+M.f.b2*y;
    if(mode==0){ i128 u=t-M.c1,v=s-M.c2; if(u<1||u>M.w||v<1||v>M.h) return 4; }
    if(M.w==0||M.h==0) return 3; if(M.w<=C2DEF||M.h<=C2DEF) return 3;
    i128 u4=u4r(N1G,&M)-M.c1; if(u4<=0||u4>=M.w) return 3;
    i128 v4=Vf(N1G,&M,u4),v5=Vf(N1G,&M,u4+1); if(v4<=0||v5<=0) return 3;
    i128 v6=u4+v4,u7=u4+1+v5; if(u7>=M.w||v6>=M.h) return 3;
    i128 a3=M.f.a1+M.f.a2,b3=M.f.b1+M.f.b2, r=t+s;
    int goL,goR;
    if(mode==0){
      i128 A=M.c1+M.c2+v6,B=M.c1+M.c2+u7;
      goL=(t-M.c1<=u4)&&(r>A)&&(r<=M.c1+M.c2+M.h);
      goR=(s-M.c2<=v5)&&(r>B)&&(r<=M.c1+M.c2+M.w);
      /* does the mediant comparison agree with the exact side test t<=U ? */
      if(((t-M.c1<=u4)?1:0) != ((a3*x<=b3*y)?1:0)) (*sidediff)++;
    } else {
      Intr I=intrinsic(M.f,N1G);
      goL=(t<=I.U)   &&(r>I.thL);
      goR=(s<=I.V1)  &&(r>I.thR);
    }
    if(!goL&&!goR) return 1;
    Node C; i128 a3b=a3,b3b=b3;
    if(goL){ C.w=u4;C.h=M.h-v6;C.c1=M.c1;C.c2=M.c1+M.c2+v6;
      C.f.a1=M.f.a1;C.f.b1=M.f.b1;C.f.a2=a3b;C.f.b2=b3b; }
    else   { C.w=M.w-u7;C.h=v5;C.c1=M.c1+M.c2+u7;C.c2=M.c2;
      C.f.a1=a3b;C.f.b1=b3b;C.f.a2=M.f.a2;C.f.b2=M.f.b2; }
    if(FD(C.f)>PS) return 2;
    N=C;
  }
}
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5); N0G=Nb-Hw; N1G=Nb+Hw+1;
  PS=(Nb+Hw*Hw-1)/(Hw*Hw);
  build(N1G,(long long)PS);
  for(int i=0;i<nroots;i++) if(FD(roots[i].f)<=PS) audit(roots[i],0);
  printf("N=%.0e P=%lld Delta=%lld  retained branch nodes=%lld\n",
    Nd,(i64)PS,(i64)(N1G-N0G),nnode);
  printf("  [P1] intrinsic vs traversal:  U bad=%lld  V1 bad=%lld  theta_L bad=%lld  theta_R bad=%lld\n",
    badU,badV1,badThL,badThR);
  printf("  [P1] theta_L - T_F : 0:%lld 1:%lld 2:%lld 3:%lld other:%lld\n",dL[0],dL[1],dL[2],dL[3],dLother);
  printf("  [P1] theta_R - T_F : 0:%lld 1:%lld 2:%lld 3:%lld other:%lld\n",dR[0],dR[1],dR[2],dR[3],dRother);
  printf("  [P1] upper caps that could bind: left=%lld right=%lld\n",capL,capR);
  printf("  [P2] predicted band points on the single line r=T_F+1, summed over nodes = %.1f\n",layerpred);
  /* classify every forest band point both ways */
  long long tot=0,cls[5]={0,0,0,0,0},mm=0,sidediff=0,nlayer=0;
  long long xlo=(long long)isq(N1G/(PS+2)), xhi=(long long)isq(N1G/2)+2;
  for(long long X=xlo;X<=xhi;X++){
    i128 x=X, ylo=N0G/x+1, yhi=N1G/x;
    for(i128 y=ylo;y<=yhi;y++){
      if(x*y<=N0G||x*y>N1G) continue;
      long long a=(long long)(y/x); int found=-1;
      for(long long c=a-2;c<=a+2&&found<0;c++){ if(c<2)continue;
        int idx=(int)(c-2); if(idx<0||idx>=nroots)continue; Node*Rn=&roots[idx];
        i128 t=Rn->f.a1*x+Rn->f.b1*y,s=Rn->f.a2*x+Rn->f.b2*y;
        if(t>Rn->c1&&t<=Rn->c1+Rn->w&&s>Rn->c2&&s<=Rn->c2+Rn->h) found=idx; }
      if(found<0) continue;
      tot++;
      int k1=classify(roots[found],x,y,0,&sidediff);
      cls[k1]++;
      if(k1==1||k1==2){ int sd=0; int k2=classify(roots[found],x,y,1,&sd);
        if(k1!=k2) mm++; }
    }
  }
  printf("  forest band pts=%lld  branch=%lld cut=%lld leaf=%lld stripped=%lld\n",
    tot,cls[1],cls[2],cls[3],cls[4]);
  printf("  [P1] intrinsic path test vs recursion: %lld mismatches\n",mm);
  printf("  [P1] mediant-comparison side test vs exact t<=U: %lld disagreements\n",sidediff);
  return 0; }
