#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static uint64_t st; int main(int c,char**v){ int n=atoi(v[2]),r=atoi(v[3]); void*h=dlopen(v[1],2); void(*f)(const float*,const float*,float*,int,int,int)=dlsym(h,"challenge_gemm"); float*rt=dlsym(h,v[4]); st=atoi(v[5])*7919+1; long N=(long)n*n; float*A=aligned_alloc(64,4*N),*B=aligned_alloc(64,4*N),*C=aligned_alloc(64,4*N); double m=0,s=0,q=0; for(int t=0;t<r;t++){ for(long i=0;i<N;i++){ st=st*6364136223846793005ULL+1442695040888963407ULL; A[i]=(float)(uint32_t)(st>>33)/1073741824.f-1.f; } for(long i=0;i<N;i++){ st=st*6364136223846793005ULL+1442695040888963407ULL; B[i]=(float)(uint32_t)(st>>33)/1073741824.f-1.f; } f(A,B,C,n,n,n); m=fmax(m,*rt); s+=*rt; q+=*rt**rt; } printf("n=%d %d random inputs: mean %.1f sd %.2f largest %.1f\n",n,r,s/r,sqrt(q/r-s*s/r/r),m); }
