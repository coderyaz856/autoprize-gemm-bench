/* bit-identical output of two entries on plain inputs, C at 0, 4, 32 bytes past a line */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int c,char**v){ typedef void(*F)(const float*,const float*,float*,int,int,int); F f=(F)dlsym(dlopen(v[1],RTLD_NOW),"challenge_gemm"),g=(F)dlsym(dlopen(v[2],RTLD_NOW),"challenge_gemm"); int n=atoi(v[3]),bad=0,t=0; size_t z=n*n; float*a=aligned_alloc(64,z*4),*b=aligned_alloc(64,z*4),*p=aligned_alloc(64,z*4+128),*q=aligned_alloc(64,z*4+128);
 int off[4]={0,1,8,3}; for(int r=0;r<400;r++){ float s=r%3==0?1:r%3==1?1000:1e-3f; for(size_t i=0;i<z;i++) a[i]=s*(rand()/1073741824.f-1),b[i]=s*(rand()/1073741824.f-1); int o=off[r&3]; f(a,b,p+o,n,n,n); g(a,b,q+o,n,n,n); t++; bad+=memcmp(p+o,q+o,z*4)!=0; } printf("%d of %d outputs differ\n",bad,t); return bad; }
