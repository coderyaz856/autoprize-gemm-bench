/* memory after 1 call and after many calls: does an entry keep taking memory? */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static long kb(const char*k){ FILE*f=fopen("/proc/self/status","r"); char l[256]; long v=0; while(fgets(l,256,f)) if(!strncmp(l,k,strlen(k))) v=atol(l+strlen(k)+1); fclose(f); return v; }
int main(int c,char**v){ void(*f)(const float*,const float*,float*,int,int,int)=dlsym(dlopen(v[1],RTLD_NOW),"challenge_gemm"); int n=atoi(v[2]),r=atoi(v[3]); if(!n) n=63; size_t z=(size_t)n*n; float*a=aligned_alloc(64,z*4+64&~63),*b=aligned_alloc(64,z*4+64&~63),*q=aligned_alloc(64,z*4+128&~63);
 for(size_t i=0;i<z;i++) a[i]=rand()/1e9f-1,b[i]=rand()/1e9f-1; if(c>4) for(size_t i=0;i<z;i++){ static const float s[7]={1e-3,1e-2,.1,1,10,100,1000}; a[i]*=s[i/n%7]; } for(int i=0;i<3;i++) f(a,b,q+i,n,n,n); long s=kb("VmSize"),m=kb("VmRSS"); for(int i=0;i<r;i++) f(a,b,q+(i&3),n,n,n); printf("%5s VmSize +%ld kB, memory in use %+ld kB after %d more calls\n",v[2],kb("VmSize")-s,kb("VmRSS")-m,r); }
