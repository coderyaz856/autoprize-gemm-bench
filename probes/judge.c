/* Local copy of the AutoPrize judge: accuracy checks and timing for one entry (.so) at one size.
 * usage: judge entry.so SIZE [blocks]     SIZE = 8..2048, or 0 for the 12 general shapes
 *        judge openblas SIZE               times OpenBLAS (OPENBLAS_LIB=path) in the same loop
 * Follows autoprize.org/docs and the organizer's bench.c: fresh random inputs, C filled with NaN, FP64 reference,
 * checks on [-1000,1000] and [-1,1], CPU-time clock, 64-byte aligned buffers, 50 ms warm-up, median of 15 blocks. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef void (*fn_t)(const float*,const float*,float*,int,int,int);
typedef void (*blas_t)(int,int,int,int,int,int,float,const float*,int,const float*,int,float,float*,int);
static blas_t blas;
static void blas_gemm(const float*A,const float*B,float*C,int M,int N,int K){ blas(101,111,111,M,N,K,1.f,A,K,B,N,0.f,C,N); }
static double now(void){ struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static int cmp(const void*a,const void*b){ double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }
static float*al(size_t n){ void*p=0; if(posix_memalign(&p,64,n*4+64)) exit(9); return p; }
static uint64_t st;
static void fill(float*x,size_t n,float s){ for(size_t i=0;i<n;i++){ st=st*6364136223846793005ULL+1442695040888963407ULL; x[i]=s*((float)(uint32_t)(st>>33)/1073741824.f-1.f);} }
/* largest |C - FP64 product| divided by scale^2; NaN or infinity anywhere counts as a failure */
static double err(const float*A,const float*B,const float*C,int M,int N,int K,double scale){
  double e=0,*r=malloc(sizeof(double)*N);
  for(int i=0;i<M;i++){ memset(r,0,sizeof(double)*N);
    for(int k=0;k<K;k++){ double a=A[(size_t)i*K+k]; const float*b=B+(size_t)k*N; for(int j=0;j<N;j++) r[j]+=a*b[j]; }
    for(int j=0;j<N;j++){ float c=C[(size_t)i*N+j]; uint32_t u; memcpy(&u,&c,4); if((u&0x7f800000u)==0x7f800000u){ free(r); return 1e99; }
      double d=fabs((double)c-r[j]); if(d>e) e=d; } }
  free(r); return e/(scale*scale); }
static double tol(int s){ return s==0||s<=128?1e-4: s<=512?1e-3:2e-3; }
static double one(fn_t f,int M,int N,int K,int blocks,double*jit,double*maxerr,double T){
  float*A=al((size_t)M*K),*B=al((size_t)K*N),*C=al((size_t)M*N); size_t cn=(size_t)M*N;
  int seeds = cn>1000000?1:cn>60000?2:4;
  for(int pass=0;pass<2;pass++) for(int s=0;s<seeds;s++){ float sc=pass?1.f:1000.f; fill(A,(size_t)M*K,sc); fill(B,(size_t)K*N,sc);
    memset(C,0xff,cn*4); f(A,B,C,M,N,K); double e=err(A,B,C,M,N,K,sc); if(e>*maxerr) *maxerr=e;
    if(!(e<=T)){ printf("REJECTED %dx%dx%d scale %g err %.3g\n",M,N,K,sc,e); exit(2);} }
  double fl=2.0*M*N*K; double t0=now(); long c=0; while(now()-t0<0.05){ f(A,B,C,M,N,K); c++; }
  double per=(now()-t0)/c; long reps=(long)(0.02/per); if(reps<1) reps=1;
  double*t=malloc(sizeof(double)*blocks);
  for(int b=0;b<blocks;b++){ double q=now(); for(long r=0;r<reps;r++) f(A,B,C,M,N,K); t[b]=now()-q; }
  qsort(t,blocks,sizeof(double),cmp); double med=t[blocks/2]; double j=(t[blocks*3/4]-t[blocks/4])/(2*med)*100; if(j>*jit)*jit=j;
  free(t);free(A);free(B);free(C); return fl*reps/med*1e-9; }
static const int G[12][3]={{7,7,7},{13,13,13},{15,15,15},{23,23,23},{31,31,31},{45,45,45},{50,50,50},{63,63,63},{100,100,100},{48,48,100},{16,128,128},{128,16,128}};
int main(int c,char**v){ if(c<3){ puts("usage: judge entry.so|openblas SIZE [blocks]"); return 1; }
  int size=atoi(v[2]),blocks=c>3?atoi(v[3]):15; fn_t f; struct timespec ts; clock_gettime(CLOCK_REALTIME,&ts); st=ts.tv_nsec*2654435761ULL^ts.tv_sec;
  if(!strcmp(v[1],"openblas")){ const char*l=getenv("OPENBLAS_LIB"); void*h=dlopen(l?l:"libopenblas.so.0",RTLD_NOW); if(!h){puts(dlerror());return 1;} blas=(blas_t)dlsym(h,"scipy_cblas_sgemm"); if(!blas) blas=(blas_t)dlsym(h,"cblas_sgemm"); if(!blas) return 1; f=blas_gemm; }
  else { void*h=dlopen(v[1],RTLD_NOW); if(!h){puts(dlerror());return 1;} f=(fn_t)dlsym(h,"challenge_gemm"); if(!f) return 1; }
  double jit=0,me=0,g; if(size){ g=one(f,size,size,size,blocks,&jit,&me,tol(size)); }
  else { double l=0; for(int i=0;i<12;i++){ double x=one(f,G[i][0],G[i][1],G[i][2],blocks,&jit,&me,1e-4); l+=log(x); if(getenv("SHAPES")) printf("  %3dx%3dx%3d %8.2f\n",G[i][0],G[i][1],G[i][2],x);} g=exp(l/12); }
  printf("%.3f GF jitter %.2f%% maxerr %.3g\n",g,jit,me); return 0; }
