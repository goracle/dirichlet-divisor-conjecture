#include <stdio.h>
#include <stdlib.h>
typedef long long i64; typedef __int128 i128;
int main(int argc,char**argv){
  i64 N=atoll(argv[1]), x0=atoll(argv[2]), W=atoll(argv[3]);
  i64 *hx=malloc(sizeof(i64)*(W/4+100)), *hy=malloc(sizeof(i64)*(W/4+100)); i64 n=0;
  for(i64 x=x0;x<x0+W;x++){ i64 y=N/x+1;
    while(n>=2){ i128 cr=(i128)(hx[n-1]-hx[n-2])*(y-hy[n-2])-(i128)(hy[n-1]-hy[n-2])*(x-hx[n-2]); if(cr<=0)n--; else break; }
    hx[n]=x;hy[n]=y;n++; }
  for(i64 i=0;i<n;i++) printf("%lld %lld\n",hx[i],hy[i]);
}
