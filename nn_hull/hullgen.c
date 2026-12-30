// hull walk of lattice points (x, floor(N/x)+1) over x in [x0,x0+W): lower convex hull corners.
// prints: x  y  (N mod x)   -- N given as decimal string, up to ~1e36 (i128)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef long long i64; typedef __int128 i128;
int main(int argc,char**argv){
  i128 N=0; for(char*c=argv[1];*c;c++) N=N*10+(*c-'0');
  i64 x0=atoll(argv[2]), W=atoll(argv[3]);
  i64 cap=1<<20; i64 *hx=malloc(sizeof(i64)*cap); i128 *hy=malloc(sizeof(i128)*cap); i64 n=0; if(!hx||!hy){fprintf(stderr,"alloc fail\n");return 1;}
  for(i64 x=x0;x<x0+W;x++){ i128 y=N/x+1;
    while(n>=2){ i128 cr=(i128)(hx[n-1]-hx[n-2])*(y-hy[n-2])-(hy[n-1]-hy[n-2])*(i128)(x-hx[n-2]); if(cr<=0)n--; else break; }
    if(n>=cap-2){cap*=2;hx=realloc(hx,sizeof(i64)*cap);hy=realloc(hy,sizeof(i128)*cap); if(!hx||!hy){fprintf(stderr,"alloc fail\n");return 1;}} hx[n]=x;hy[n]=y;n++; }
  for(i64 i=0;i<n;i++) printf("%lld %lld %lld\n",hx[i],(i64)(hy[i]-0),(i64)(N%hx[i]));
}
