/* Part A validation + Part B offset normal form, over the full D-frontier cut family. */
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
static i128 Vf(i128 n,Node*N,i128 u){ i128 t=u+N->c1;
  return flms(FK(N->f)*t,t*t-4*Fp(N->f)*n,2*Fp(N->f))-N->c2; }
static i128 u4raw(i128 n,Node*N){ i128 g=FK(N->f)+2*Fp(N->f); return isqrt128(g*g*n/FD(N->f)); }
static Node poststrip(i128 n,Node N){ Node M=N;
  if(M.h>0&&M.w>0&&Hval(&M,M.w,1)<=n){M.c2+=1;M.h-=1;}
  if(M.h>0&&M.w>0&&Hval(&M,1,M.h)<=n){M.c1+=1;M.w-=1;} return M; }
#define C2DEF 10
static i128 N0G,N1G,PSTAR;
static double mx_dc1=0,mx_dc2=0,mn_dc1=1e300,mn_dc2=1e300;
static double mn_delta=1e300,mx_delta=0;   /* (2 sqrt(Dn) - (c1+c2)) / w */
static long long ncut=0,bad_disc=0,bad_norm=0,ptsA=0,ptsB=0;
static long long maxcells_per_dir=0;
static long long c1_exact=0,c1_off=0,c2_exact=0,c2_off=0;
static long long clip_lo=0,clip_hi=0,clip_u=0,ncol=0;
static long long w_exact=0,w_off=0,h_exact=0,h_off=0; static long long w_err_max=0,h_err_max=0;
static long long Kp2p=0;
static double bm[8]={0},bc[8]={0}; static const double edges[7]={0.25,0.5,1,2,4,16,64};
static long long cellpts_tmp=0;
static double om_m[6][2]={{0}},om_c[6][2]={{0}};
static int omega(long long p){int c=0;for(long long d=2;d*d<=p;d++)if(p%d==0){c++;while(p%d==0)p/=d;}if(p>1)c++;return c;}
/* group key: (a1,b1) -> count of cut cells; crude hash */
#define HB 1048576
static long long keyA[HB],keyB[HB],cnt[HB];
static void bump(i128 a1,i128 b1){ unsigned long long k=((unsigned long long)(long long)a1*1000003ULL)
  ^ ((unsigned long long)(long long)b1*2654435761ULL); k%=HB;
  while(cnt[k]&&!(keyA[k]==(long long)a1&&keyB[k]==(long long)b1)) k=(k+1)%HB;
  keyA[k]=(long long)a1; keyB[k]=(long long)b1; cnt[k]++;
  if(cnt[k]>maxcells_per_dir) maxcells_per_dir=cnt[k]; }

static void measure(Node N){
  Node M=poststrip(N1G,N);
  if(M.w<=0||M.h<=0) return;
  ncut++;
  i128 p=Fp(M.f),q=Fq(M.f),K=FK(M.f),D=FD(M.f);
  double nn=(double)(long long)N1G;
  /* Part B: offset normal form  c1 = 2 sqrt(p n) + O(1),  c2 = 2 sqrt(q n) + O(1) */
  double d1=(double)(long long)M.c1-2.0*sqrt((double)(long long)p*nn);
  double d2=(double)(long long)M.c2-2.0*sqrt((double)(long long)q*nn);
  if(d1>mx_dc1)mx_dc1=d1; if(d1<mn_dc1)mn_dc1=d1;
  if(d2>mx_dc2)mx_dc2=d2; if(d2<mn_dc2)mn_dc2=d2;
  double del=(2.0*sqrt((double)(long long)D*nn)-(double)(long long)(M.c1+M.c2))
             /(double)(long long)M.w;
  if(del<mn_delta)mn_delta=del; if(del>mx_delta)mx_delta=del;
  bump(M.f.a1,M.f.b1);
  /* exact closed form test: c1 == isqrt(4 p n1) ? */
  if(M.c1==isqrt128(4*p*N1G)) c1_exact++; else c1_off++;
  if(M.c2==isqrt128(4*q*N1G)) c2_exact++; else c2_off++;
  /* candidate: c1+w = isqrt(4 p n1 + n1/q),  c2+h = isqrt(4 q n1 + n1/p) */
  { i128 cw=isqrt128(4*p*N1G + N1G/q), ch=isqrt128(4*q*N1G + N1G/p);
    i128 ew=(M.c1+M.w)-cw, eh=(M.c2+M.h)-ch;
    if(ew==0) w_exact++; else { w_off++; long long a=(long long)(ew<0?-ew:ew); if(a>w_err_max)w_err_max=a; }
    if(eh==0) h_exact++; else { h_off++; long long a=(long long)(eh<0?-eh:eh); if(a>h_err_max)h_err_max=a; }
    /* also verify the algebraic identity (K+2p)^2 = 4pD+1 */
    if((K+2*p)*(K+2*p) != 4*p*FD(M.f)+1) Kp2p++; }
  /* Part A: discriminant positivity throughout the cell, both thresholds */
  for(i128 u=1;u<=M.w;u++){
    i128 t=u+M.c1;
    if(t*t-4*p*N1G<=0) bad_disc++;
  }
  /* Part A: the floor normal form reproduces the band count exactly.
     band at column u:  floor(s_-(t,n0)) + 1 <= s <= floor(s_-(t,n1)), clipped. */
  long long cellmass=0;
  for(i128 u=1;u<=M.w;u++){
    i128 t=u+M.c1;
    i128 f0=flms(K*t,t*t-4*p*N0G,2*p);      /* floor s_-(t,n0) */
    i128 f1=flms(K*t,t*t-4*p*N1G,2*p);      /* floor s_-(t,n1) */
    i128 lo=f0+1, hi=f1;
    if(lo<M.c2+1)lo=M.c2+1; if(hi>M.c2+M.h)hi=M.c2+M.h;
    long long nf = (hi>=lo)? (long long)(hi-lo+1):0;
    ncol++;
    if(f0+1 < M.c2+1 && f1>=M.c2+1) clip_lo++;      /* lower edge binds */
    if(f1 > M.c2+M.h && f0+1<=M.c2+M.h) clip_hi++;  /* upper edge binds */
    ptsA += nf;
    /* direct, via Vfloor in local coords */
    i128 l2=Vf(N0G,&M,u)+1, h2=Vf(N1G,&M,u);
    if(l2<1)l2=1; if(h2>M.h)h2=M.h;
    long long nd=(h2>=l2)?(long long)(h2-l2+1):0;
    ptsB += nd; cellmass += nd;
    if(nf!=nd) bad_norm++;
  }
  { int om=omega((long long)p); if(om>5)om=5; int lt=((long long)M.w<(long long)p); om_m[om][lt]+=cellmass; om_c[om][lt]+=1;
    double r=(double)(long long)M.w/(double)(long long)p; int b=0; while(b<7&&r>=edges[b])b++; bm[b]+=cellmass; bc[b]+=1; }
}
static void walk(Node N){
  Node M=poststrip(N1G,N);
  if(M.w==0||M.h==0)return; if(M.w<=C2DEF||M.h<=C2DEF)return;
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
  for(int i=0;i<nroots;i++){ if(FD(roots[i].f)<=PSTAR) walk(roots[i]); else measure(roots[i]); }
  printf("N=%.0e P*=%lld cutcells=%lld\n",Nd,(i64)PSTAR,ncut);
  printf("  PART A: discriminant t^2-4pn1<=0 anywhere: %lld   floor-normal-form mismatches: %lld  (pts %lld vs %lld)\n",
    bad_disc,bad_norm,ptsA,ptsB);
  printf("  PART B: c1-2sqrt(pn) in [%.2f, %.2f]   c2-2sqrt(qn) in [%.2f, %.2f]\n",
    mn_dc1,mx_dc1,mn_dc2,mx_dc2);
  printf("          (2sqrt(Dn)-(c1+c2))/w in [%.3f, %.3f]\n",mn_delta,mx_delta);
  printf("  PART C: max cut cells sharing one direction (a1,b1) = %lld\n",maxcells_per_dir);
  printf("  CLOSED FORM: c1==isqrt(4 p n1): %lld yes / %lld no    c2==isqrt(4 q n1): %lld yes / %lld no\n",
    c1_exact,c1_off,c2_exact,c2_off);
  printf("  RECTANGLE BINDING (over %lld columns): lower s-edge binds %lld, upper s-edge binds %lld\n",
    ncol,clip_lo,clip_hi);
  printf("  EXTENTS: c1+w==isqrt(4pn+n/q): %lld yes / %lld no (max err %lld)   c2+h==isqrt(4qn+n/p): %lld yes / %lld no (max err %lld)\n",
    w_exact,w_off,w_err_max,h_exact,h_off,h_err_max);
  { const char*lab[8]={"<.25","[.25,.5)","[.5,1)","[1,2)","[2,4)","[4,16)","[16,64)",">=64"}; double tm=0,tc=0; for(int i=0;i<8;i++){tm+=bm[i];tc+=bc[i];}
    for(int i=0;i<8;i++) printf("  w/p %-9s cells %6.2f%%  band-mass %6.2f%%\n",lab[i],100*bc[i]/tc,100*bm[i]/tm); }
  { double tm=0; for(int i=0;i<6;i++)tm+=om_m[i][0]+om_m[i][1];
    for(int i=0;i<6;i++){double m=om_m[i][0]+om_m[i][1],c=om_c[i][0]+om_c[i][1]; if(c>0) printf("  omega(p)=%d: cells %5.0f  mass %6.2f%%  frac_of_mass_with_w<p %6.2f%%\n",i,c,100*m/tm,100*om_m[i][1]/m);} }
  printf("  identity (K+2p)^2 = 4pD+1 violations: %lld\n",Kp2p);
  return 0; }
