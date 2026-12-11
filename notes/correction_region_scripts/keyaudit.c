/* AUDIT: is (c1,c2) injective over the nodes of the truncated run?
   Collect the full identity (c1,c2,a1,b1,a2,b2) of every cut node and count
   how many distinct (c1,c2) pairs carry more than one full identity. */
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
typedef struct{ i64 c1,c2,a1,b1,a2,b2; } Id;
static Id *ids; static long long ni=0,cap=0;
static void pushid(Node*N){ if(ni==cap){cap=cap?cap*2:1<<20; ids=realloc(ids,cap*sizeof(Id));}
  ids[ni].c1=(i64)N->c1; ids[ni].c2=(i64)N->c2; ids[ni].a1=(i64)N->f.a1;
  ids[ni].b1=(i64)N->f.b1; ids[ni].a2=(i64)N->f.a2; ids[ni].b2=(i64)N->f.b2; ni++; }
static int cmpfull(const void*A,const void*B){ const Id*a=A,*b=B;
  if(a->c1!=b->c1)return a->c1<b->c1?-1:1; if(a->c2!=b->c2)return a->c2<b->c2?-1:1;
  if(a->a1!=b->a1)return a->a1<b->a1?-1:1; if(a->b1!=b->b1)return a->b1<b->b1?-1:1;
  if(a->a2!=b->a2)return a->a2<b->a2?-1:1; if(a->b2!=b->b2)return a->b2<b->b2?-1:1; return 0; }
/* recursive traversal of the truncated run, recording every CUT node */
static void walk(i128 n,Node N,i128 Pstar,long long*retained){
  Node M,L,R; i128 u4,v4,v5;
  int tag=step(n,N,&M,&u4,&v4,&v5,&L,&R);
  if(tag!=2) return;
  (*retained)++;
  i128 lp=Fp(L.f),lq=Fq(L.f),lm=lp<lq?lp:lq;
  i128 rp=Fp(R.f),rq=Fq(R.f),rm=rp<rq?rp:rq;
  if(lm>Pstar) pushid(&L); else walk(n,L,Pstar,retained);
  if(rm>Pstar) pushid(&R); else walk(n,R,Pstar,retained);
}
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
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5), n1=Nb+Hw+1;
  i128 Pstar=(Nb+Hw*Hw-1)/(Hw*Hw);
  build_roots(n1);
  long long retained=0;
  for(int i=0;i<nroots;i++) walk(n1,roots[i],Pstar,&retained);
  qsort(ids,ni,sizeof(Id),cmpfull);
  long long full=ni?1:0;
  for(long long i=1;i<ni;i++) if(cmpfull(&ids[i],&ids[i-1])) full++;
  /* distinct (c1,c2) only */
  long long pair=ni?1:0, collide=0;
  for(long long i=1;i<ni;i++){
    int newpair = (ids[i].c1!=ids[i-1].c1)||(ids[i].c2!=ids[i-1].c2);
    if(newpair) pair++;
    else if(cmpfull(&ids[i],&ids[i-1])) collide++;  /* same (c1,c2), different basis */
  }
  printf("N=%.0e P*=%lld | retained branch nodes=%lld  cut nodes(full id)=%lld  distinct (c1,c2)=%lld  COLLISIONS=%lld\n",
     Nd,(i64)Pstar,retained,full,pair,collide);
  return 0; }
