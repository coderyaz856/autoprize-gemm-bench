/* error of the fast path against the ratio (largest sums)/(max|A| max|B|), over many mixes of bias, sign pattern and block pattern */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef void (*DG)(int,int,int,int,int,int,double,const double*,int,const double*,int,double,double*,int); static uint64_t s; static double U(void){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*0x1p-53; }
int main(int c,char**v){ int n=atoi(v[2]),t0=atoi(v[3]),t1=atoi(v[4]); void*h=dlopen(v[1],RTLD_NOW); void(*f)(const float*,const float*,float*,int,int,int)=dlsym(h,"challenge_gemm"); float*rt=dlsym(h,v[5]); DG g=dlsym(dlopen(getenv("OPENBLAS_LIB"),RTLD_NOW),"scipy_cblas_dgemm"); long N=(long)n*n; float*A=aligned_alloc(64,4*N),*B=aligned_alloc(64,4*N),*C=aligned_alloc(64,4*N); double*a=malloc(8*N),*b=malloc(8*N),*r=malloc(8*N);
 for(int t=t0;t<t1;t++){ s=88172645463325252ull+t*104729; for(int i=0;i<50;i++)U(); int pa=t%8,pb=(t/8)%6,noise=t%3; double ba=t<48?U():pow(U(),2),bb=t<48?U():pow(U(),2); int P=2+U()*5;
  for(long i=0;i<N;i++){ int x=i/n,y=i%n; double u=2*U()-1,w=2*U()-1; double sa=pa==0?1:pa==1?(x%P?1:-1):pa==2?((x<n/2)^(y<n/2)?1:-1):pa==3?(y<n/2?1:-1):pa==4?(x<n/2?1:-1):pa==5?((x/(n/4)+y/(n/4))&1?1:-1):pa==6?((x^(x>>7))&1?1:-1):(y&1?1:-1),sb=pb==0?1:pb==1?(y%P?1:-1):pb==2?((x<n/2)^(y<n/2)?1:-1):pb==3?(x<n/2?1:-1):pb==4?((x/(n/4)+y/(n/4))&1?1:-1):(x&1?1:-1);
   A[i]=a[i]=(float)(sa*ba+(1-ba)*u); B[i]=b[i]=(float)(sb*bb+(1-bb)*w); }
  double am=0,bm=0,e=0; for(long i=0;i<N;i++) am=fmax(am,fabs(a[i])),bm=fmax(bm,fabs(b[i])); g(101,111,111,n,n,n,1,a,n,b,n,0,r,n); f(A,B,C,n,n,n); for(long i=0;i<N;i++) e=fmax(e,fabs(C[i]-r[i])); printf("%8.1f %.2e  A pattern %d bias %.2f, B pattern %d bias %.2f\n",*rt,e/am/bm,pa,ba,pb,bb); } }
