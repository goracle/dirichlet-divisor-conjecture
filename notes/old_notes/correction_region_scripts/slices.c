/* For the CUT cells only: how many distinct mediant lines (node, r=t+s) does the
   band occupy?  By Lemma 3.1 each such line meets the band in O(1) integer
   intervals and is Faulhaber-summable, so this count is the cost of evaluating
   the cut residual with the thin-slice evaluator.  Compare with N^(4/15). */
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
typedef struct{ i128 xlo,xhi; Node N; } Root;
static Root roots[600000]; static int nroots=0; static i128 x_min_g;
static void build_roots(i128 n){ nroots=0; if(n==0)return;
  i128 x_max=isqrt128(n),y_min=n/x_max,cr=1; while(cr*cr*cr<2*n)cr++;
  i128 x_min=cr<x_max?cr:x_max; x_min_g=x_min;
  i128 a2=1,x2=x_max,y2=y_min,c2=a2*x2+y2,a1=2;
  while(1){ i128 x4=isqrt128(n/a1); if(x4<=x_min||x4>=x_max)break;
    i128 y4=n/x4,c4=a1*x4+y4,x5=x4+1,y5=n/x5,c5=a1*x5+y5;
    i128 w=a1*x2+y2-c5,h=a2*x5+y5-c2;
    if(w>=0&&h>=0&&nroots<600000){ roots[nroots].xlo=x5;roots[nroots].xhi=x2;
      roots[nroots].N.w=w;roots[nroots].N.h=h;roots[nroots].N.c1=c5;roots[nroots].N.c2=c2;
      roots[nroots].N.f.a1=a1;roots[nroots].N.f.b1=1;roots[nroots].N.f.a2=a2;roots[nroots].N.f.b2=1;
      nroots++; }
    a2=a1;x2=x4;y2=y4;c2=c4;a1++; } }
typedef struct{ i64 c1,c2,r; } Key;
static Key *keys; static long long nk=0, cap=0;
static Key *kt,*ks; static long long nt=0,ns=0,capt=0,caps=0;
static void push(i64 c1,i64 c2,i64 r){ if(nk==cap){ cap=cap?cap*2:1<<20;
    keys=realloc(keys,cap*sizeof(Key)); } keys[nk].c1=c1;keys[nk].c2=c2;keys[nk].r=r;nk++; }
static void pusht(i64 c1,i64 c2,i64 r){ if(nt==capt){ capt=capt?capt*2:1<<20;
    kt=realloc(kt,capt*sizeof(Key)); } kt[nt].c1=c1;kt[nt].c2=c2;kt[nt].r=r;nt++; }
static void pushs(i64 c1,i64 c2,i64 r){ if(ns==caps){ caps=caps?caps*2:1<<20;
    ks=realloc(ks,caps*sizeof(Key)); } ks[ns].c1=c1;ks[ns].c2=c2;ks[ns].r=r;ns++; }
static int cmpk(const void*A,const void*B);
static long long uniqcount(Key*a,long long m){ if(!m)return 0; qsort(a,m,sizeof(Key),cmpk);
  long long u=1; for(long long i=1;i<m;i++) if(cmpk(&a[i],&a[i-1])) u++; return u; }
static int cmpk(const void*A,const void*B){ const Key*a=A,*b=B;
  if(a->c1!=b->c1)return a->c1<b->c1?-1:1; if(a->c2!=b->c2)return a->c2<b->c2?-1:1;
  if(a->r!=b->r)return a->r<b->r?-1:1; return 0; }
static int classify(i128 n,i128 x,i128 y,i128 Pstar,i64*oc1,i64*oc2,i64*lt,i64*ls,i64*lr){
  int lo=0,hi=nroots-1,idx=-1;
  while(lo<=hi){int mid=(lo+hi)/2;
    if(roots[mid].xlo<=x&&x<=roots[mid].xhi){idx=mid;break;}
    if(x>roots[mid].xhi)hi=mid-1; else lo=mid+1;}
  if(idx<0)return 0; Node N=roots[idx].N;
  for(int it=0;it<200;it++){
    i128 t=N.f.a1*x+N.f.b1*y,s=N.f.a2*x+N.f.b2*y,u=t-N.c1,v=s-N.c2;
    if(u<1||v<1||u>N.w||v>N.h)return it==0?0:1;
    Node M,L,R; i128 u4,v4,v5; int tag=step(n,N,&M,&u4,&v4,&v5,&L,&R);
    if(tag!=2)return 1;
    u=t-M.c1;v=s-M.c2; if(u<1||v<1||u>M.w||v>M.h)return 1;
    if((u<=u4&&u+v<=u4+v4)||(u>u4&&v<=v5&&u+v<=u4+1+v5))return 1;
    Node ch;
    if(u<=u4&&u+v>u4+v4)ch=L; else if(v<=v5&&u+v>u4+1+v5)ch=R; else return 1;
    i128 cp=Fp(ch.f),cq=Fq(ch.f),mm=cp<cq?cp:cq;
    if(mm>Pstar){ *oc1=(i64)ch.c1; *oc2=(i64)ch.c2;
      i128 a3=ch.f.a1+ch.f.a2,b3=ch.f.b1+ch.f.b2;
      *lt=(i64)(ch.f.a1*x+ch.f.b1*y);      /* fixed t */
      *ls=(i64)(ch.f.a2*x+ch.f.b2*y);      /* fixed s */
      *lr=(i64)(a3*x+b3*y);                /* fixed mediant r */
      return 2; }
    N=ch; }
  return 1; }
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5), n0=Nb-Hw, n1=Nb+Hw+1;
  i128 Pstar=(Nb+Hw*Hw-1)/(Hw*Hw);
  build_roots(n1); i128 A=isqrt128(n1);
  long long high=0;
  for(i128 x=1;x<=A;x++){ i128 ylo=n0/x+1,yhi=n1/x; if(ylo<1)ylo=1;
    for(i128 y=ylo;y<=yhi;y++){ if(x*y<=n0||x*y>n1)continue;
      i64 c1=0,c2=0,lt=0,ls=0,lr=0; int c=classify(n1,x,y,Pstar,&c1,&c2,&lt,&ls,&lr);
      if(c==2){ high++; pusht(c1,c2,lt); pushs(c1,c2,ls);
        /* r = t+s in the CUT node's own chart is chart-dependent; use the
           global invariant a3*x+b3*y of that node, recovered as (x+y)-free
           form: store the mediant-direction value via the node offsets. */
        push(c1,c2,lr); } } }
  long long uniq=uniqcount(keys,nk);
  long long uniqt=uniqcount(kt,nt), uniqs=uniqcount(ks,ns);
  long long nodes=nk?1:0;
  for(long long i=1;i<nk;i++) if(keys[i].c1!=keys[i-1].c1||keys[i].c2!=keys[i-1].c2) nodes++;
  long long best=uniq; if(uniqt<best)best=uniqt; if(uniqs<best)best=uniqs;
  double budget=pow(Nd,4.0/15.0);
  printf("N=%.0e P*=%lld | HIGH pts=%lld cut nodes=%lld | slices: r=%lld t=%lld s=%lld\n",
    Nd,(i64)Pstar,high,nodes,uniq,uniqt,uniqs);
  printf("    N^(4/15)=%.0f  best slices/budget=%.2f  pts per slice: r=%.2f t=%.2f s=%.2f\n",
    budget,best/budget,(double)high/(uniq?uniq:1),(double)high/(uniqt?uniqt:1),
    (double)high/(uniqs?uniqs:1));
  return 0; }
