/* Her N=1e6 test case, plus tangent-cap interval coverage and disjointness. */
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
/* trace the full path of a point, printing every node */
static int trace(Node N,i128 x,i128 y,int verbose){
  int step=0;
  for(;;){
    Node M=pst(N1G,N);
    i128 t=M.f.a1*x+M.f.b1*y, s=M.f.a2*x+M.f.b2*y;
    i128 u=t-M.c1,v=s-M.c2;
    if(u<1||u>M.w||v<1||v>M.h) { if(verbose)printf("      step%d stripped/outside\n",step); return 4; }
    if(M.w<=C2DEF||M.h<=C2DEF) { if(verbose)printf("      step%d small leaf\n",step); return 3; }
    i128 u4=u4r(N1G,&M)-M.c1; if(u4<=0||u4>=M.w) return 3;
    i128 v4=Vf(N1G,&M,u4),v5=Vf(N1G,&M,u4+1); if(v4<=0||v5<=0) return 3;
    i128 v6=u4+v4,u7=u4+1+v5; if(u7>=M.w||v6>=M.h) return 3;
    i128 a3=M.f.a1+M.f.a2,b3=M.f.b1+M.f.b2,D=a3*b3,r=t+s;
    i128 A=M.c1+M.c2+v6,B=M.c1+M.c2+u7,T=isq(4*D*N1G);
    i128 U=u4+M.c1,V1=v5+M.c2;
    int goL=(t<=U)&&(r>A)&&(r<=M.c1+M.c2+M.h);
    int goR=(s<=V1)&&(r>B)&&(r<=M.c1+M.c2+M.w);
    if(verbose) printf("      step%d F=((%lld,%lld),(%lld,%lld)) a3b3=(%lld,%lld) D=%lld"
      " r=%lld thL=%lld thR=%lld T=%lld  medcmp=%s  -> %s\n",
      step,(i64)M.f.a1,(i64)M.f.b1,(i64)M.f.a2,(i64)M.f.b2,(i64)a3,(i64)b3,(i64)D,
      (i64)r,(i64)A,(i64)B,(i64)T, a3*x<=b3*y?"left":"right",
      goL?"LEFT":(goR?"RIGHT":"ABSORBED"));
    if(!goL&&!goR) return 1;
    Node C;
    if(goL){ C.w=u4;C.h=M.h-v6;C.c1=M.c1;C.c2=M.c1+M.c2+v6;
      C.f.a1=M.f.a1;C.f.b1=M.f.b1;C.f.a2=a3;C.f.b2=b3; }
    else   { C.w=M.w-u7;C.h=v5;C.c1=M.c1+M.c2+u7;C.c2=M.c2;
      C.f.a1=a3;C.f.b1=b3;C.f.a2=M.f.a2;C.f.b2=M.f.b2; }
    if(FD(C.f)>PS){ if(verbose)printf("      -> CUT CELL (child D=%lld > P)\n",(i64)FD(C.f)); return 2; }
    N=C; step++;
  }
}
static int findroot(i128 x,i128 y){
  long long a=(long long)(y/x);
  for(long long c=a-2;c<=a+2;c++){ if(c<2)continue; int idx=(int)(c-2);
    if(idx<0||idx>=nroots)continue; Node*Rn=&roots[idx];
    i128 t=Rn->f.a1*x+Rn->f.b1*y,s=Rn->f.a2*x+Rn->f.b2*y;
    if(t>Rn->c1&&t<=Rn->c1+Rn->w&&s>Rn->c2&&s<=Rn->c2+Rn->h) return idx; }
  return -1; }
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5); N0G=Nb-Hw; N1G=Nb+Hw+1;
  PS=(Nb+Hw*Hw-1)/(Hw*Hw);
  build(N1G,(long long)PS);
  printf("N=%.0f H=%lld n0=%lld n1=%lld P=%lld roots=%d\n",
    Nd,(i64)Hw,(i64)N0G,(i64)N1G,(i64)PS,nroots);
  if(argc>2){   /* her test case: the 8 points on 5x+2y=6326 */
    i128 pt[8][2]={{616,1623},{618,1618},{620,1613},{622,1608},
                   {642,1558},{644,1553},{646,1548},{648,1543}};
    for(int i=0;i<8;i++){ i128 x=pt[i][0],y=pt[i][1];
      int rt=findroot(x,y);
      printf("  (%lld,%lld) m=%lld y/x=%.4f root=%d\n",
        (i64)x,(i64)y,(i64)(x*y),(double)y/(double)x,rt);
      if(rt<0){ printf("      not in any root rectangle\n"); continue; }
      int k=trace(roots[rt],x,y,1);
      printf("      verdict: %s\n", k==1?"absorbed":k==2?"CUT":k==3?"leaf":"stripped");
    }
    return 0; }
  /* cap coverage in length, and cap disjointness, at one m per decade of the band */
  double caplen=0,rangelen=0; long long ovl=0,npair=0,ncap=0;
  i128 m=(N0G+N1G)/2;
  double Xlo=sqrt((double)m/(double)(PS+2)), Xhi=sqrt((double)m/2.0);
  rangelen=Xhi-Xlo;
  static double lo[2000000],hi[2000000];
  /* walk the retained family and record each node's cap interval on xy=m */
  Node st[4096]; int sp=0;
  for(int i=0;i<nroots;i++) if(FD(roots[i].f)<=PS) st[sp++]=roots[i];
  while(sp>0){ Node N=st[--sp]; Node M=pst(N1G,N);
    if(M.w<=C2DEF||M.h<=C2DEF) continue;
    i128 u4=u4r(N1G,&M)-M.c1; if(u4<=0||u4>=M.w) continue;
    i128 v4=Vf(N1G,&M,u4),v5=Vf(N1G,&M,u4+1); if(v4<=0||v5<=0) continue;
    i128 v6=u4+v4,u7=u4+1+v5; if(u7>=M.w||v6>=M.h) continue;
    i128 a3=M.f.a1+M.f.a2,b3=M.f.b1+M.f.b2,D=a3*b3;
    i128 th=M.c1+M.c2+v6;      /* theta_L; the cap is a3 x + b3 m/x <= th */
    double tt=(double)th, disc=tt*tt-4.0*(double)D*(double)m;
    if(disc>0&&ncap<2000000){ double sq=sqrt(disc);
      lo[ncap]=(tt-sq)/(2.0*(double)a3); hi[ncap]=(tt+sq)/(2.0*(double)a3);
      if(hi[ncap]>Xlo&&lo[ncap]<Xhi){
        double a=lo[ncap]<Xlo?Xlo:lo[ncap], b=hi[ncap]>Xhi?Xhi:hi[ncap];
        caplen+=b-a; ncap++; } }
    Node L,R;
    L.w=u4;L.h=M.h-v6;L.c1=M.c1;L.c2=M.c1+M.c2+v6;
    L.f.a1=M.f.a1;L.f.b1=M.f.b1;L.f.a2=a3;L.f.b2=b3;
    R.w=M.w-u7;R.h=v5;R.c1=M.c1+M.c2+u7;R.c2=M.c2;
    R.f.a1=a3;R.f.b1=b3;R.f.a2=M.f.a2;R.f.b2=M.f.b2;
    if(FD(L.f)<=PS&&sp<4090) st[sp++]=L;
    if(FD(R.f)<=PS&&sp<4090) st[sp++]=R;
  }
  for(long long i=0;i<ncap;i++) for(long long j=i+1;j<ncap;j++){
    npair++; if(lo[j]<hi[i]&&lo[i]<hi[j]) ovl++; }
  printf("  [P3] m=%lld  forest x-range length=%.0f  caps=%lld  total cap length=%.0f (%.2f%%)\n",
    (i64)m,rangelen,ncap,caplen,100.0*caplen/rangelen);
  printf("  [P3] overlapping cap pairs=%lld of %lld\n",ovl,npair);
  return 0; }
