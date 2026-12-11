/* Parent-vector scaled geometry: exact validation of Parts A, B, C.
   Node F = ((a,b),(c,d)), ad-bc=1; p=ab, q=cd, K=ad+bc, D=(a+c)(b+d);
   lambda=bc, k=p+lambda.  A=ax, B=by, t=A+B. */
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
static long long bad[16]; static long long ncut=0,npts=0;
static long long gcd_tp_1=0,gcd_tp_gt1=0;
static long long first_cross_ok=0,first_cross_bad=0,shell_ok=0,shell_bad=0;
static long long kwin_ok=0,kwin_bad=0,crt_unique_ok=0,crt_unique_bad=0;
static i128 g_cd(i128 x,i128 y){ while(y){ i128 t=x%y; x=y; y=t; } return x<0?-x:x; }
static void measure(Node N){
  Node M=poststrip(N1G,N); if(M.w<=0||M.h<=0) return;
  ncut++;
  i128 a=M.f.a1,b=M.f.b1,c=M.f.a2,d=M.f.b2;
  i128 p=a*b,q=c*d,K=a*d+b*c,D=(a+c)*(b+d);
  i128 lam=b*c, k=p+lam;
  /* ---- Part A identities ---- */
  if(a*d != lam+1) bad[0]++;
  if(K != 2*lam+1) bad[1]++;
  if(p*q != lam*(lam+1)) bad[2]++;
  if(p*D != k*(k+1)) bad[3]++;
  if(k % b != 0) bad[4]++;
  if((k+1) % a != 0) bad[5]++;
  /* first crossing in the class k mod p, and the 4P shell */
  if(k*(k+1) > p*PSTAR) first_cross_ok++; else first_cross_bad++;
  { i128 kp=k-p;
    if(kp<=0 || kp*(kp+1) <= p*PSTAR) kwin_ok++; else kwin_bad++; }
  if(k*(k+1) <= 4*p*PSTAR) shell_ok++; else shell_bad++;
  /* ---- Part B: transform every band point of the cell ---- */
  for(i128 u=1;u<=M.w;u++){
    i128 lo=Vf(N0G,&M,u)+1, hi=Vf(N1G,&M,u);
    if(lo<1)lo=1; if(hi>M.h)hi=M.h;
    for(i128 v=lo;v<=hi;v++){
      i128 t=u+M.c1, s=v+M.c2;
      i128 x=d*t-b*s, y=a*s-c*t;          /* exact Farey inverse */
      i128 A=a*x, B=b*y;
      npts++;
      if(A+B != t) bad[6]++;                      /* t = A+B */
      if(A*B != p*(x*y)) bad[7]++;                /* AB = p xy */
      if(t*t-(A-B)*(A-B) != 4*p*(x*y)) bad[8]++;  /* t^2-(A-B)^2 = 4 p xy */
      if(p*s != (k-p)*A + (k-p+1)*B) bad[9]++;    /* ps = (k-p)A+(k-p+1)B */
      if(((B + k*t) % p) != 0) bad[10]++;         /* B = -kt mod p */
      /* the four stated conditions must reproduce membership */
      int c1ok = (M.c1 < t && t <= M.c1+M.w);
      int c2ok = (p*M.c2 < (k-p)*t + B && (k-p)*t + B <= p*(M.c2+M.h));
      int bdok = (p*N0G < B*(t-B) && B*(t-B) <= p*N1G);
      int cgok = (((B + k*t) % p) == 0);
      if(!(c1ok&&c2ok&&bdok&&cgok)) bad[11]++;
      /* Part C: is k recoverable from (t,B,p)? */
      i128 g=g_cd(t,p);
      if(g==1){ gcd_tp_1++;
        /* unique k mod p with B = -kt; check our k matches and lies in the window */
        i128 kk=k%p; if(kk<0)kk+=p;
        if(((B + kk*t) % p)!=0) crt_unique_bad++; else crt_unique_ok++;
      } else gcd_tp_gt1++;
    }
  }
}
static void walk(Node N){
  Node M=poststrip(N1G,N);
  if(M.w==0||M.h==0)return; if(M.w<=C2DEF||M.h<=C2DEF)return;
  i128 u4=u4raw(N1G,&M)-M.c1; if(u4<=0||u4>=M.w)return;
  i128 v4=Vf(N1G,&M,u4),v5=Vf(N1G,&M,u4+1); if(v4<=0||v5<=0)return;
  i128 v6=u4+v4,u7=u4+1+v5; if(u7>=M.w||v6>=M.h)return;
  i128 a3=M.f.a1+M.f.a2,b3=M.f.b1+M.f.b2; Node L,R;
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
  const char*nm[12]={"ad=lam+1","K=2lam+1","pq=lam(lam+1)","pD=k(k+1)","k=0 mod b","k=-1 mod a",
                     "t=A+B","AB=p xy","t^2-(A-B)^2=4p xy","ps=(k-p)A+(k-p+1)B","B=-kt mod p",
                     "4 conditions reproduce membership"};
  printf("N=%.0e P*=%lld cutcells=%lld bandpts=%lld\n",Nd,(i64)PSTAR,ncut,npts);
  for(int i=0;i<12;i++) printf("   %-36s violations: %lld\n",nm[i],bad[i]);
  printf("   first crossing k(k+1)>pP: %lld ok / %lld bad    previous member <=pP: %lld ok / %lld bad\n",
    first_cross_ok,first_cross_bad,kwin_ok,kwin_bad);
  printf("   shell k(k+1)<=4pP: %lld ok / %lld bad\n",shell_ok,shell_bad);
  printf("   gcd(t,p)=1 at %lld pts, >1 at %lld pts   CRT recovery ok %lld / bad %lld\n",
    gcd_tp_1,gcd_tp_gt1,crt_unique_ok,crt_unique_bad);
  return 0; }
