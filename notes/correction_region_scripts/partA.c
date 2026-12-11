/* PART A: do all retained (D<=P) nodes actually return .branch?
   Measure the slack in each of the exact branch tests of stepCore. */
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
static i128 N1G,PSTAR;
static i128 min_w,min_h,min_u4,min_wu4,min_v4,min_v5,min_hv6,min_wu7;
static long long nret=0,nbad=0;
static double min_w_ratio=1e300;
static double mn_wD=1e300,mx_wD=0,mn_hD=1e300,mx_hD=0,mn_al=1e300,mx_al=0,mn_be=1e300,mx_be=0;
static void walk(Node N){
  if(N.w==0||N.h==0){ nbad++; printf("   LEAF: empty node, D=%lld\n",(i64)FD(N.f)); return; }
  Node M=poststrip(N1G,N);
  if(M.w==0||M.h==0){ nbad++; printf("   LEAF: empty after strips, D=%lld\n",(i64)FD(N.f)); return; }
  if(M.w<=C2DEF||M.h<=C2DEF){ nbad++;
    printf("   LEAF: terminal w=%lld h=%lld D=%lld\n",(i64)M.w,(i64)M.h,(i64)FD(M.f)); return; }
  i128 u4=u4raw(N1G,&M)-M.c1;
  if(u4<=0||u4>=M.w){ nbad++;
    printf("   LEAF: u4=%lld w=%lld D=%lld\n",(i64)u4,(i64)M.w,(i64)FD(M.f)); return; }
  i128 v4=Vfloor(N1G,&M,u4),v5=Vfloor(N1G,&M,u4+1);
  if(v4<=0||v5<=0){ nbad++; printf("   LEAF: v4=%lld v5=%lld D=%lld\n",(i64)v4,(i64)v5,(i64)FD(M.f)); return; }
  i128 v6=u4+v4,u7=u4+1+v5;
  if(u7>=M.w||v6>=M.h){ nbad++;
    printf("   LEAF: u7=%lld w=%lld v6=%lld h=%lld D=%lld\n",(i64)u7,(i64)M.w,(i64)v6,(i64)M.h,(i64)FD(M.f)); return; }
  nret++;
  if(M.w<min_w)min_w=M.w; if(M.h<min_h)min_h=M.h;
  if(u4<min_u4)min_u4=u4; if(M.w-u4<min_wu4)min_wu4=M.w-u4;
  if(v4<min_v4)min_v4=v4; if(v5<min_v5)min_v5=v5;
  if(M.h-v6<min_hv6)min_hv6=M.h-v6; if(M.w-u7<min_wu7)min_wu7=M.w-u7;
  /* w vs sqrt(n/D)/D : candidate scaling */
  double D=(double)(long long)FD(M.f), nn=(double)(long long)N1G;
  double pred=sqrt(nn)/D;
  double wD=(double)(long long)M.w*pow(D,1.5)/sqrt(nn);
  double hD=(double)(long long)M.h*pow(D,1.5)/sqrt(nn);
  if(wD<mn_wD)mn_wD=wD; if(wD>mx_wD)mx_wD=wD;
  if(hD<mn_hD)mn_hD=hD; if(hD>mx_hD)mx_hD=hD;
  double al=(double)(long long)u4/(double)(long long)M.w;
  double be=(double)(long long)v4/(double)(long long)M.h;
  if(al<mn_al)mn_al=al; if(al>mx_al)mx_al=al;
  if(be<mn_be)mn_be=be; if(be>mx_be)mx_be=be;
  double rr=(double)(long long)M.w/pred; if(rr<min_w_ratio)min_w_ratio=rr;
  i128 a3=M.f.a1+M.f.a2,b3=M.f.b1+M.f.b2;
  Node L,R;
  L.w=u4;L.h=M.h-v6;L.c1=M.c1;L.c2=M.c1+M.c2+v6;
  L.f.a1=M.f.a1;L.f.b1=M.f.b1;L.f.a2=a3;L.f.b2=b3;
  R.w=M.w-u7;R.h=v5;R.c1=M.c1+M.c2+u7;R.c2=M.c2;
  R.f.a1=a3;R.f.b1=b3;R.f.a2=M.f.a2;R.f.b2=M.f.b2;
  if(FD(L.f)<=PSTAR) walk(L);
  if(FD(R.f)<=PSTAR) walk(R);
}
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5); N1G=Nb+Hw+1;
  PSTAR=(Nb+Hw*Hw-1)/(Hw*Hw);
  min_w=min_h=min_u4=min_wu4=min_v4=min_v5=min_hv6=min_wu7=(i128)1<<100;
  build_roots(N1G,(long long)PSTAR);
  for(int i=0;i<nroots;i++) if(FD(roots[i].f)<=PSTAR) walk(roots[i]);
  printf("N=%.0e P*=%lld  retained=%lld  LEAVES(any kind)=%lld\n",Nd,(i64)PSTAR,nret,nbad);
  printf("   min over retained:  w=%lld h=%lld | u4=%lld w-u4=%lld | v4=%lld v5=%lld | h-v6=%lld w-u7=%lld\n",
    (i64)min_w,(i64)min_h,(i64)min_u4,(i64)min_wu4,(i64)min_v4,(i64)min_v5,(i64)min_hv6,(i64)min_wu7);
  printf("   w*D^1.5/sqrt(n) in [%.3f, %.3f]   h*D^1.5/sqrt(n) in [%.3f, %.3f]\n",mn_wD,mx_wD,mn_hD,mx_hD);
  printf("   u4/w in [%.3f, %.3f]   v4/h in [%.3f, %.3f]   min(w,h)/P = %.3f\n",
    mn_al,mx_al,mn_be,mx_be,(double)(long long)(min_w<min_h?min_w:min_h)/(double)(long long)PSTAR);
  return 0; }
