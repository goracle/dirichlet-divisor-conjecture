/* What does the 2/5 residual look like? Arc geometry of the cut cells. */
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
static i128 Fp(F f){return f.a1*f.b1;} static i128 Fq(F f){return f.a2*f.b2;} static i128 FK(F f){return f.a1*f.b2+f.a2*f.b1;}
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
/* lower lattice convex hull vertex count of the sequence (u, g(u)), u=1..w */
static i64 *gx,*gy; static long long gcap=0;
static long long hullverts(i128 *val,long long w){
  if(w<=2) return w;
  long long top=0;
  for(long long i=0;i<w;i++){
    while(top>=2){
      long long x1=gx[top-2],y1=gy[top-2],x2=gx[top-1],y2=gy[top-1];
      long long x3=i+1,y3=(long long)val[i];
      /* keep only if (x2,y2) is strictly below the chord (x1,y1)-(x3,y3) */
      __int128 cr=(__int128)(x2-x1)*(y3-y1)-(__int128)(y2-y1)*(x3-x1);
      if(cr<=0) top--; else break;
    }
    gx[top]=i+1; gy[top]=(long long)val[i]; top++;
  }
  return top;
}
static long long ncell=0, totpts=0, totcols=0, tothull=0, straight=0;
static double sag_lo=1e300,sag_hi=0,sag_sum=0;
static long long wmin=1LL<<62,wmax=0; static double wsum=0;
static i128 *buf; static long long bufcap=0;
static FILE *dump=NULL;
static void cell(Node M){
  long long w=(long long)M.w; if(w<1) return;
  if(w+4>bufcap){ bufcap=w+1024; buf=realloc(buf,bufcap*sizeof(i128));
    gx=realloc(gx,bufcap*sizeof(i64)); gy=realloc(gy,bufcap*sizeof(i64)); }
  long long pts=0, cols=0;
  for(long long u=1;u<=w;u++){
    i128 lo=Vf(N0G,&M,u)+1, hi=Vf(N1G,&M,u);
    if(lo<1)lo=1; if(hi>M.h)hi=M.h;
    buf[u-1]=Vf(N1G,&M,u);                 /* the upper band edge: the arc we must sum along */
    if(hi>=lo){ pts+=(long long)(hi-lo+1); cols++; }
  }
  long long hv=hullverts(buf,w);
  /* sagitta: max deviation of the arc from its own chord, in lattice units */
  double y0=(double)buf[0], y1=(double)buf[w-1], sag=0;
  for(long long u=1;u<=w;u++){
    double lin=y0+(y1-y0)*(double)(u-1)/(double)(w-1>0?w-1:1);
    double d=fabs((double)buf[u-1]-lin); if(d>sag)sag=d; }
  ncell++; totpts+=pts; totcols+=cols; tothull+=hv;
  if(sag<1.0) straight++;
  if(sag<sag_lo)sag_lo=sag; if(sag>sag_hi)sag_hi=sag; sag_sum+=sag;
  if(w<wmin)wmin=w; if(w>wmax)wmax=w; wsum+=(double)w;
  if(dump) fprintf(dump,"%lld %lld %lld %lld %lld %.3f %lld\n",
    (i64)Fp(M.f),(i64)Fq(M.f),w,pts,hv,sag,(i64)FD(M.f));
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
  if(FD(L.f)<=PS) walk(L); else { Node X=pst(N1G,L); if(X.w>0&&X.h>0) cell(X); }
  if(FD(R.f)<=PS) walk(R); else { Node X=pst(N1G,R); if(X.w>0&&X.h>0) cell(X); }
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
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5); N0G=Nb-Hw; N1G=Nb+Hw+1;
  PS=(Nb+Hw*Hw-1)/(Hw*Hw);
  if(argc>2) dump=fopen(argv[2],"w");
  build(N1G,(long long)PS);
  for(int i=0;i<nroots;i++){
    if(FD(roots[i].f)<=PS) walk(roots[i]);
    else { Node X=pst(N1G,roots[i]); if(X.w>0&&X.h>0) cell(X); } }
  if(dump) fclose(dump);
  double n13=pow(Nd,1.0/3), n310=pow(Nd,0.3), n415=pow(Nd,4.0/15);
  printf("N=%.0e P=%lld  cut cells=%lld  band pts=%lld  columns=%lld\n",
    Nd,(i64)PS,ncell,totpts,totcols);
  printf("  cell width w: min=%lld max=%lld mean=%.1f      pts/col=%.2f\n",
    wmin,wmax,wsum/ncell,(double)totpts/(double)totcols);
  printf("  arc sagitta (lattice units): min=%.2f max=%.1f mean=%.1f   arcs straight(<1)=%lld\n",
    sag_lo,sag_hi,sag_sum/ncell,straight);
  printf("  HULL VERTICES total=%lld  per cell=%.1f   /N^(1/3)=%.3f  /N^(3/10)=%.3f  /N^(4/15)=%.3f\n",
    tothull,(double)tothull/ncell,tothull/n13,tothull/n310,tothull/n415);
  printf("  for scale: band pts/N^(2/5)=%.2f   P^(2/3)=%.1f  P^(1/3)=%.1f\n",
    totpts/pow(Nd,0.4),pow((double)(i64)PS,2.0/3),pow((double)(i64)PS,1.0/3));
  return 0; }
