/* Global lower-hull vertex count of the band's upper edge over the whole forest range,
   compared with the sum of the per-cell counts. Unimodular invariance test. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
typedef __int128 i128; typedef long long i64;
static i128 isq(i128 v){ if(v<0)return 0; i128 r=(i128)sqrtl((long double)v);
  while(r>0&&r*r>v)r--; while((r+1)*(r+1)<=v)r++; return r; }
int main(int argc,char**argv){
  double Nd=atof(argv[1]); i128 Nb=(i128)Nd;
  i128 Hw=(i128)(pow(Nd,0.4)+0.5), n1=Nb+Hw+1;
  i128 PS=(Nb+Hw*Hw-1)/(Hw*Hw);
  i64 xlo=(i64)isq(n1/(PS+2)), xhi=(i64)isq(n1/2);
  long long n=xhi-xlo+1;
  i64 *hx=malloc(sizeof(i64)*1000000), *hy=malloc(sizeof(i64)*1000000);
  long long top=0, verts=0;
  /* y(x) = floor(n1/x) is convex decreasing; take the lower hull of (x, y) */
  for(i64 x=xlo;x<=xhi;x++){
    i64 y=(i64)(n1/(i128)x);
    while(top>=2){
      __int128 cr=(__int128)(hx[top-1]-hx[top-2])*(y-hy[top-2])
                 -(__int128)(hy[top-1]-hy[top-2])*(x-hx[top-2]);
      if(cr<=0) top--; else break; }
    if(top>=1000000-2){ verts+=top-1; hx[0]=hx[top-1]; hy[0]=hy[top-1]; top=1; }
    hx[top]=x; hy[top]=y; top++;
  }
  verts+=top;
  printf("N=%.0e  forest x in [%lld,%lld] (%lld values)  GLOBAL hull vertices=%lld",
    Nd,xlo,xhi,n,verts);
  printf("   /N^(1/3)=%.3f\n",verts/pow(Nd,1.0/3));
  return 0; }
